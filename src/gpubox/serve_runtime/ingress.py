"""The request path of every Ray app gpubox writes (task-endpoints study 6.2), the same for every task: the route from
the URL path, else from SageMaker's CustomAttributes (routes.route_of), else the primary route; the contract's
allowlist on the exact path as sent, decoded once; the media type, body cap, limits, schema and (where the schema
marks media) no URL to fetch before the model runs, the parse and walks in a worker thread; the route family's error
bodies; and the reply cap. The load runs once, in the replica's constructor (loading.Loaded).
The load and every model call run on one model thread, one at a time (PS4: no async offload, no two threads in one
tokenizer), with torch's threads = the IC's reserved cores (GPUBOX_CPUS, which render sets); Serve's dynamic batching,
where the app turns it on, comes in through `batch`. Every error writes one JSON line to stderr with SageMaker's
InferenceId, so `gpubox logs --request-id` finds it. Stdlib, starlette and jsonschema (numpy, Pillow and soundfile for
media routes, the OpenTelemetry API per request), all in the pinned Ray image; relative imports, since init copies this package into app/gpubox_serve/.
app/deployment.py holds the Ray decorator and `bind()`, and calls Runtime.from_app. With GPUBOX_BUNDLE set (EKS, M4b
ruling 30) the replica checks its code mount is that bundle before it loads (stamp), and every answer says its bundle."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response

from . import media, multipart, remote_code, stamp
from .contract import Contract, RouteSpec, accepts, media_type
from .errors import ContractError, envelope, family_of
from .loading import Loaded
from .routes import RouteError, normalize, route_of
from .validate import SchemaStore

LOG = logging.getLogger("gpubox.request")  # shown only where a handler is set up (trace_logs')
TRACE_LOGS = "GPUBOX_TRACE_LOGS"  # set by [eks] tracing (render.tracing_env)
TRACE_FORMAT = "%(asctime)s %(levelname)s [%(name)s] [trace_id=%(trace_id)s span_id=%(span_id)s] - %(message)s"


class _Stamp(logging.Filter):
    """The active span's ids on every record (0 outside one), as CloudWatch's trace to log correlation reads them."""

    def filter(self, record: logging.LogRecord) -> bool:
        from opentelemetry import trace

        c = trace.get_current_span().get_span_context()
        record.trace_id, record.span_id = (
            (format(c.trace_id, "032x"), format(c.span_id, "016x")) if c.is_valid else ("0", "0")
        )
        return True


def trace_logs() -> None:
    """With TRACE_LOGS: the replica's log lines (the app's own `logging`, Ray's loggers don't propagate) to stderr at
    INFO, in plain text with the request's trace_id= and span_id= (TRACE_FORMAT; human 2026-10-30: no JSON). Only
    here, in a replica: a handler on every Ray process's root printed the dashboard's access line per health probe
    (spike 2026-10-30). Once a process."""
    root = logging.getLogger()
    if not os.environ.get(TRACE_LOGS) or any(isinstance(f, _Stamp) for h in root.handlers for f in h.filters):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_Stamp())
    handler.setFormatter(logging.Formatter(TRACE_FORMAT))
    root.addHandler(handler)
    root.setLevel(logging.INFO)


if TYPE_CHECKING:
    from collections.abc import Callable

    from starlette.requests import Request

MAX_BODY = 6_291_456  # InvokeEndpoint's documented cap, for requests and replies
BINARY = "type=binary"  # how HF's task specs (the vendored schemas) mark a base64 media input: its "comment"
ATTRS_HEADER = "x-amzn-sagemaker-custom-attributes"
INFERENCE_ID_HEADER = "x-amzn-sagemaker-inference-id"  # InvokeEndpoint's InferenceId (spike R: headers_seen)
SAGEMAKER_PATHS = ("/", "/invocations")  # the Ray adapter posts every /invocations to Serve's "/"
THREADS_ENV = "GPUBOX_CPUS"  # the IC's reserved cores (render, Task 15)
QA_LIMITS = (("question", "max_question_length"), ("context", "max_context_length"))
CAUSE_MAX = 300  # the most of a server-side cause an error line carries
ID_MAX = 256  # the most of an InferenceId an error line carries (SageMaker's are at most 64 characters)
SHOWN_MAX = 100  # the most of a refused Content-Type a refusal quotes
TRACEBACK_MAX = 4000  # the most of a model failure's traceback stderr gets (its tail): an exception may quote a body
HERE = Path(__file__).resolve().parent  # the runtime: gpubox.serve_runtime, or an app's gpubox_serve/ copy
STUBS = "stub_"  # the runtime's task stubs, HERE/stub_<name>.py: app code, like the app's own deployment.py


@cache
def _tracer():
    from opentelemetry import trace

    return trace.get_tracer("gpubox.serve_runtime")


def threads_from_env() -> int | None:
    """GPUBOX_CPUS as a positive whole number of threads (render writes the IC's cores, which may be fractional),
    or None when it is unset or isn't one."""
    try:
        n = int(float(os.environ.get(THREADS_ENV, "")))
    except (ValueError, OverflowError):
        return None
    return n if n > 0 else None


def _model_thread(threads: int | None) -> None:
    """The model thread's start (PS4): torch's intra-op threads = the IC's reserved cores, set in this thread."""
    if not threads:
        return
    try:
        import torch

        torch.set_num_threads(threads)
    except Exception as e:  # no torch (an own-code app), or one that refuses: never a dead model thread
        line = {"gpubox": "threads-unset", "threads": threads, "cause": f"{type(e).__name__}: {e}"[:CAUSE_MAX]}
        print(json.dumps(line), file=sys.stderr, flush=True)


def media_fields(schema) -> frozenset[str]:
    """The properties a vendored schema marks as base64 media (BINARY), at any depth: where a JSON body may carry
    media, and so never a URL to fetch (media.refuse_remote)."""
    found: set[str] = set()
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            props = node.get("properties")
            for name, sub in props.items() if isinstance(props, dict) else ():
                if isinstance(sub, dict) and sub.get("comment") == BINARY:
                    found.add(name)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return frozenset(found)


def takes_media(spec: RouteSpec, store: SchemaStore) -> frozenset[str] | None:
    """The JSON fields a route takes media in, failing closed (rulings I2, NI1): those its schema marks (BINARY), on
    a route whose schema marks any or whose media types name an image or audio type; empty where the route takes media
    but no schema marks it (image-feature-extraction), where MEDIA_KEYS hold and a URL is refused in any string
    (refuse_remote's `anywhere`, ruling N-N1). None for a route that takes no media
    (a text route; a custom route's `*`: the app's own code)."""
    fields = media_fields(store.validator(spec.schema).schema) if spec.schema else frozenset()
    return fields if fields or any(m.startswith(("image/", "audio/")) for m in spec.media) else None


@dataclass
class Call:
    """One request as a handler sees it: the route, the raw body and type, the parsed and validated JSON, the form."""

    route: RouteSpec
    body: bytes
    content_type: str
    doc: Any = None
    form: dict = field(default_factory=dict)
    attrs: str = ""
    inference_id: str = ""
    # time.time() as the request reached the replica (Runtime.handle, before its body is read): a deadline counts
    # from it (stubs.started_at: final review RT-3); 0.0 for a call built outside the runtime
    arrived: float = 0.0

    def image(self):
        return media.image_of(self)

    def audio(self, target_sr: int | None = None):
        return media.audio_of(self, target_sr)


@dataclass
class Reply:
    """A handler's answer when it isn't plain JSON with status 200: bytes (of the route's reply type unless
    `content_type` names one), a status, headers."""

    body: Any
    content_type: str | None = None
    status: int = 200
    headers: dict = field(default_factory=dict)


def error(
    family: str,
    status: int,
    code: str,
    message: str,
    *,
    param=None,
    headers=None,
    route: str = "",
    inference_id: str = "",
) -> JSONResponse:
    """The family's error body, and its one line on stderr."""
    h = dict(headers or {})
    if code == "load-failed":
        h["x-should-retry"] = "false"  # retrying can't help (the OpenAI SDK reads it)
    line = {"gpubox": "error", "status": status, "code": code, "route": route, "inference_id": inference_id[:ID_MAX]}
    if status >= 500:  # a server-side cause; a 4xx message may quote the request, so it stays out of the logs
        line["cause"] = message[:CAUSE_MAX]
    print(json.dumps(line), file=sys.stderr, flush=True)
    return JSONResponse(envelope(family, status, code, message, param), status_code=status, headers=h)


def check_limits(spec: RouteSpec, doc) -> None:
    """The route's limits on a schema-valid JSON body: its candidate labels, and the length of its text
    (max_input_length) or of a question and its context. No Ray route has a batch limit (max_client_batch_size: the
    proxy holds the engines')."""
    if not isinstance(doc, dict):
        return
    lim = spec.limits
    params = doc.get("parameters") if isinstance(doc.get("parameters"), dict) else {}
    labels = params.get("candidate_labels")
    if "max_candidate_labels" in lim and isinstance(labels, list) and len(labels) > lim["max_candidate_labels"]:
        raise ContractError(
            400,
            "too-many-labels",
            f"{len(labels)} candidate labels; at most {lim['max_candidate_labels']}",
            param="/parameters/candidate_labels",
        )
    text = doc.get("input") if "input" in doc else doc.get("inputs")
    if "max_input_length" in lim and isinstance(text, str) and len(text) > lim["max_input_length"]:
        raise ContractError(400, "input-too-long", f"{len(text)} characters; at most {lim['max_input_length']}")
    pair = doc.get("inputs")
    if not isinstance(pair, dict):
        return
    for key, name in QA_LIMITS:
        value = pair.get(key)
        if name in lim and isinstance(value, str) and len(value) > lim[name]:
            raise ContractError(
                400,
                "input-too-long",
                f"the {key} has {len(value)} characters; at most {lim[name]}",
                param=f"/inputs/{key}",
            )


async def read_body(request: Request) -> bytes:
    """The request body, refused (413 body-too-large) once it passes MAX_BODY: at once for a Content-Length over it,
    else as soon as the bytes read do, so an oversized body is never held whole."""
    declared = request.headers.get("content-length", "")
    if declared.isascii() and declared.isdigit() and int(declared) > MAX_BODY:
        raise ContractError(413, "body-too-large", f"the request body is {int(declared)} bytes; the cap is {MAX_BODY}")
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY:
            raise ContractError(413, "body-too-large", f"the request body is over the cap of {MAX_BODY} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _plain(value):
    """json.dumps' fallback: an array or tensor (numpy's, torch's) as its tolist(); anything else isn't JSON."""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"{type(value).__name__} isn't JSON: return lists, numbers and strings, a Reply or a Response")


class Runtime:
    def __init__(
        self,
        contract: Contract,
        store: SchemaStore,
        loaded: Loaded | None,
        handlers: dict[str, Callable],
        *,
        executor: ThreadPoolExecutor,
        threads: int | None = None,
        batch: Callable | None = None,
        batched: frozenset = frozenset(),
        media_at: dict[str, frozenset[str]] | None = None,
        app: Path | None = None,
        bundle: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        # loaded None: the code mount isn't GPUBOX_BUNDLE's yet, so nothing loaded (from_app); `bundle`: the mount's
        # digest every answer carries (stamp.HEADER), None without GPUBOX_BUNDLE
        self.contract, self.store, self.loaded, self.handlers = contract, store, loaded, handlers
        self.bundle, self.clock, self.started = bundle, clock, clock()
        self.executor, self.threads, self.batch, self.batched = executor, threads, batch, batched
        self.largest_batch = 1  # the most calls one batch held so far (run_batch says each new largest over one)
        # the app's own code (app/deployment.py): its NotImplementedError is unwritten code (501, _unwritten)
        self.code = (app / "deployment.py").resolve() if app is not None else None
        # The routes that take media (takes_media), each with the JSON fields its schema marks as media (BINARY)
        self.media_at = dict(media_at or {})

    @classmethod
    def from_app(
        cls,
        app_dir: Path,
        *,
        load,
        predict=None,
        handlers=None,
        weights: str = "",
        batch=None,
        threads: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        **load_opts,
    ) -> Runtime:
        """The app's runtime: app/contract.json, the runtime's own vendored schemas (validate.ROOT), and `load(weights)`
        run here, in the replica's constructor, on the model thread (torch's threads = `threads`, default
        GPUBOX_CPUS). `predict(model, call)` answers every route without a handler of its own in `handlers` (route
        path to function, an async one awaited off the model thread; /predict answers as the route it aliases). `batch`: an async callable taking one Call,
        deployment.py's @serve.batch method, which then answers the routes `predict` answers (it calls run itself,
        and may return a ContractError as one call's answer). `load_opts` go to loading.Loaded (attempts,
        backoff_s, restart_after_s, max_restarts, state_dir). A contract naming a schema the runtime doesn't vendor
        is refused here, before the load. With GPUBOX_BUNDLE set, `app_dir` (the mount as imported) must digest to
        it first (stamp.mounted_digest); a mount the kubelet hasn't synced yet loads nothing, and check_health fails
        it STAMP_RESTART_S after `clock` started, so Serve makes a new replica, which reads the mount again."""
        trace_logs()
        want = os.environ.get(stamp.ENV)
        mounted = stamp.mounted_digest(app_dir) if want else None
        if want and mounted != want:
            line = {"gpubox": "bundle-not-mounted", "want": want[:64], "mounted": mounted}
            print(json.dumps(line), file=sys.stderr, flush=True)
        contract, store = Contract.load(app_dir / "contract.json"), SchemaStore()
        media_at = {r.path: fields for r in contract.routes if (fields := takes_media(r, store)) is not None}
        found = dict(handlers or {})
        if predict is not None:
            for r in contract.routes:
                found.setdefault(r.alias_of or r.path, predict)
        n = threads if threads is not None else threads_from_env()
        executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gpubox-model", initializer=_model_thread, initargs=(n,)
        )
        loaded = None
        if not want or mounted == want:
            # code auto_map names in another repo, made local first (spec E2): every app's load goes through here
            local = remote_code.local_weights(weights)
            loaded = Loaded(load, local, run=lambda fn, *a: executor.submit(fn, *a).result(), **load_opts)
        batched = frozenset(k for k, fn in found.items() if fn is predict) if batch is not None else frozenset()
        return cls(
            contract,
            store,
            loaded,
            found,
            executor=executor,
            threads=n,
            batch=batch,
            batched=batched,
            media_at=media_at,
            app=app_dir,
            bundle=(mounted or "syncing") if want else None,
            clock=clock,
        )

    async def run(self, fn, *args):
        """`fn(*args)` on the model thread, awaited: the one place model code runs, one call at a time. A call still
        queued when its request is cancelled never runs."""
        return await asyncio.get_running_loop().run_in_executor(self.executor, partial(fn, *args))

    async def run_batch(self, predict_batch, calls: list):
        """One batch Serve formed (deployment.py's @serve.batch method calls this): `predict_batch(model, calls)` on
        the model thread. Each time a batch of more than one call is the largest yet, one JSON line on stderr says its
        size (Task 16 review M2: how full the copy's batches get), so at most max_batch_size - 1 lines a replica."""
        if len(calls) > self.largest_batch:
            self.largest_batch = len(calls)
            print(json.dumps({"gpubox": "batch", "calls": len(calls)}), file=sys.stderr, flush=True)
        return await self.run(predict_batch, self.loaded.model if self.loaded else None, calls)

    def check_health(self) -> None:
        """Serve's health check (deployment.py's check_health): raises when Serve should replace the replica, as it
        should a replica whose code mount wasn't GPUBOX_BUNDLE's STAMP_RESTART_S after it started (from_app)."""
        if self.loaded is not None:
            self.loaded.check_health()
        elif self.clock() - self.started >= stamp.STAMP_RESTART_S:
            raise RuntimeError(
                f"the code mount isn't {stamp.ENV}'s bundle yet (it reads {self.bundle}); a new replica reads it again"
            )

    def _unwritten(self, e: NotImplementedError) -> bool:
        """Whether app code raised `e` itself (the innermost frame of its traceback is in the app's deployment.py or
        in one of the runtime's stub modules, as the oip-v2 stub's unwritten inference), so 501 says what to write;
        a library's (torch's operator its backend lacks) is the model's failure instead."""
        tb = e.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        if tb is None:
            return False
        where = Path(tb.tb_frame.f_code.co_filename).resolve()
        return where == self.code or (where.parent == HERE and where.name.startswith(STUBS))

    def close(self) -> None:
        """Ends the model thread (queued calls dropped) and lets the model, and a GPU's memory, go."""
        self.executor.shutdown(wait=False, cancel_futures=True)
        if self.loaded is not None:
            self.loaded.model = None

    def _route(self, request: Request) -> str:
        """The route as sent: the URL path as written (the ASGI raw_path, never a path a server already decoded),
        or for SageMaker's own paths the CustomAttributes' route=, else the primary route."""
        raw = request.scope.get("raw_path")
        path = raw.decode("latin-1").split("?", 1)[0] if isinstance(raw, bytes) and raw else request.url.path
        if path in SAGEMAKER_PATHS:
            return route_of(request.headers.get(ATTRS_HEADER)) or self.contract.primary.path
        return path

    async def handle(self, request: Request) -> Response:
        """One request, every route: the answer (_answer), with the replica's bundle digest in stamp.HEADER when
        GPUBOX_BUNDLE is set, so the deploy's smoke knows which code answered (M4b ruling 30). Inside one server span
        (Ray Serve's proxy makes none): recorded where an OpenTelemetry SDK is set up, as the CloudWatch add-on's
        injection on EKS does ([eks] tracing), a no-op elsewhere."""
        from opentelemetry import propagate, trace  # both pinned Ray images have it; the CLI imports this module too

        span_of = _tracer().start_as_current_span(
            self._operation(request),
            context=propagate.extract(request.headers),
            kind=trace.SpanKind.SERVER,
            attributes={"http.method": request.method},
        )
        t0 = time.monotonic()
        with span_of as span:
            response = await self._answer(request)
            span.set_attribute("http.status_code", response.status_code)  # Application Signals' faults and errors
            # one line in the span: with [eks] tracing the root logger's format adds trace_id=, so the trace finds it
            LOG.info(
                "%s %s %d %.1fms",
                request.method,
                self._route(request),
                response.status_code,
                (time.monotonic() - t0) * 1000,
            )
        if self.bundle is not None:
            response.headers[stamp.HEADER] = self.bundle
        return response

    def _operation(self, request: Request) -> str:
        """The span's name, Application Signals' operation: the method and the contract's route, else the method
        alone, so a stray path never makes an operation of its own."""
        try:
            spec = self.contract.route(normalize(self._route(request)))
        except RouteError:
            spec = None
        return f"{request.method} {spec.path}" if spec else request.method

    async def _answer(self, request: Request) -> Response:
        """One request's answer, or the route family's error body (and its line on stderr); 503 loading, on every
        route, from a replica that loaded nothing because its code mount isn't GPUBOX_BUNDLE's yet. Its arrival is
        stamped first (Call.arrived: RT-3), so a deadline counts the wait for the body and the model."""
        arrived, loaded = time.time(), self.loaded
        if loaded is None:
            return JSONResponse({"error": "loading"}, status_code=503)
        raw, iid = self._route(request), request.headers.get(INFERENCE_ID_HEADER, "")
        try:
            path = normalize(raw)
        except RouteError as e:
            return error(family_of(raw), 400, "bad-route", e.detail, inference_id=iid)
        spec = self.contract.route(path)
        if spec is None or spec.proxy_only:  # a proxy-only route is gpubox ui's to translate (D1), never served here
            routes = ", ".join(r.path for r in self.contract.routes if not r.proxy_only)
            return error(
                family_of(path),
                404,
                "unknown-route",
                f"{path} isn't a route of this app; its routes: {routes}",
                route=path,
                inference_id=iid,
            )
        family, at = spec.family, {"route": spec.path, "inference_id": iid}
        if loaded.unwritten is not None:  # study 5: a half-written app says what's missing
            return error(family, 501, "not-implemented", loaded.unwritten, **at)
        if loaded.error is not None:
            return error(family, 500, "load-failed", f"the model failed to load: {loaded.error}", **at)
        try:  # the request's own checks: whatever fails here isn't the model's
            call = await self._read(request, spec)
            call.arrived = arrived
        except ContractError as e:
            return error(family, e.status, e.code, e.message, param=e.param, headers=e.headers, **at)
        except ClientDisconnect:  # the caller is gone mid-body: nobody to answer, nothing to log
            return Response(status_code=400)
        except Exception as e:  # the runtime's own check failed (its contract or schemas): never the model's
            return error(family, 500, "request-check-failed", f"{type(e).__name__}: {e}"[:500], **at)
        try:
            key = spec.alias_of or spec.path
            batch = self.batch if key in self.batched else None
            if batch is not None:
                result = await batch(call)
                if isinstance(result, BaseException):  # predict_batch gives a call's own failure as its item
                    raise result
            else:
                handler = self.handlers.get(key)
                if handler is None:  # study 5: a half-written app says what's missing
                    return error(
                        family, 501, "not-implemented", f"no handler for {spec.path} in app/deployment.py", **at
                    )
                # an async handler (a pipeline's ingress awaiting other deployments) runs here, off the model thread
                is_async = inspect.iscoroutinefunction(handler)
                result = await (handler(loaded.model, call) if is_async else self.run(handler, loaded.model, call))
            # Here, not on the model thread: its queue is FIFO, so a reply encoded there would wait behind every
            # model call queued meanwhile.
            return self._encode(spec, result)
        except ContractError as e:
            return error(family, e.status, e.code, e.message, param=e.param, headers=e.headers, **at)
        except Exception as e:  # the model's own failure: its cause, never a bare 500
            if isinstance(e, NotImplementedError) and self._unwritten(e):  # app code not written yet: what to write
                return error(family, 501, "not-implemented", f"{spec.path}: {e}"[:500], **at)
            loaded.note_failure(e)
            trace = "".join(traceback.format_exception(e))
            shown = trace if len(trace) <= TRACEBACK_MAX else "..." + trace[-TRACEBACK_MAX:]
            print(shown.rstrip("\n"), file=sys.stderr, flush=True)
            return error(family, 500, "predict-failed", f"{type(e).__name__}: {e}"[:500], **at)

    async def _read(self, request: Request, spec: RouteSpec) -> Call:
        """The request as a Call, after the checks that need no model: the media type and the body cap here, then the
        rest in a worker thread (_check)."""
        ctype = request.headers.get("content-type") or "application/json"  # none: the [invoke] default, JSON
        if not accepts(spec, ctype):
            shown = ctype[:SHOWN_MAX]
            raise ContractError(
                415, "unsupported-media-type", f"{spec.path} takes {', '.join(spec.media)}, not {shown}"
            )
        body = await read_body(request)
        call = Call(
            spec,
            body,
            ctype,
            attrs=request.headers.get(ATTRS_HEADER, ""),
            inference_id=request.headers.get(INFERENCE_ID_HEADER, ""),
        )
        await asyncio.to_thread(self._check, call)
        return call

    def _check(self, call: Call) -> None:
        """A worker thread's part of the request (never the event loop's: a 6 MiB body's parse and schema walk take
        seconds, and every other request on the replica would wait; never the model thread's, whose FIFO would queue
        it behind model calls), as the proxy checks off the loop (M1). A form's parts; or JSON: its parse, the
        route's limits first (they read only the body's top, so a huge list is refused at once), the schema, and on a
        route that takes media (media_at) no URL or file name where the media goes."""
        spec, kind = call.route, media_type(call.content_type)
        if kind == "multipart/form-data":
            call.form = multipart.parse(call.body, call.content_type)
        elif kind == "application/json" or kind.endswith("+json"):
            try:
                doc = json.loads(call.body) if call.body else {}
            except (ValueError, RecursionError) as e:
                raise ContractError(400, "bad-json", f"the body isn't usable JSON ({type(e).__name__})") from e
            check_limits(spec, doc)
            self.store.check(spec.schema, doc)
            fields = self.media_at.get(spec.path)
            if fields is not None:  # a route that takes media; with no field marked, a URL is refused anywhere (N-N1)
                media.refuse_remote(doc, media.MEDIA_KEYS + tuple(sorted(fields)), anywhere=not fields)
            call.doc = doc

    def _encode(self, spec: RouteSpec, result) -> Response:
        """A handler's result as the reply: an app's own Response as it is; bytes as the route's reply type (or the
        Reply's); anything else as JSON. 413 response-too-large past MAX_BODY, which InvokeEndpoint can't carry, an
        app's own Response included (a streamed one is the app's to bound)."""
        if isinstance(result, Response):  # an own-code app may answer with a Response of its own
            body = getattr(result, "body", None)
            if isinstance(body, (bytes, bytearray, memoryview)) and len(body) > MAX_BODY:
                raise ContractError(
                    413, "response-too-large", f"the reply is {len(body)} bytes, over the {MAX_BODY}-byte cap"
                )
            return result
        reply = result if isinstance(result, Reply) else Reply(result)
        if isinstance(reply.body, (bytes, bytearray, memoryview)):
            data = bytes(reply.body)
            plain = spec.accept if spec.accept not in {"*/*", "application/json"} else "application/octet-stream"
            ctype = reply.content_type or plain
        else:
            data = json.dumps(reply.body, ensure_ascii=False, allow_nan=False, default=_plain).encode("utf-8")
            ctype = reply.content_type or "application/json"
        if len(data) > MAX_BODY:
            raise ContractError(
                413,
                "response-too-large",
                f"the reply would be {len(data)} bytes, over the {MAX_BODY}-byte cap: send fewer inputs per request",
            )
        return Response(data, status_code=reply.status, media_type=ctype, headers=reply.headers)

"""The `/r/<deployment>/<route>` surface of `gpubox ui` (task-endpoints study 4.4): standard paths on this machine's
loopback, so an OpenAI SDK, LiteLLM, httpx or curl can call a private deployment. The path after /r/<deployment> is
the route, sent as `route=<route>` (none to TEI, whose one route is bound at startup) with the body, Content-Type and
Accept unchanged. The one exception is D1's engine-generic translations (ruling R34): OpenAI `/v1/embeddings` and
Cohere `/v1/rerank` on a TEI deployment become TEI's `/embed` and `/rerank`, and back; direct InvokeEndpoint and
`gpubox invoke` stay TEI-native. Before any AWS call it checks the deployed contract's routes, the size cap, the media
type, the OpenAI `model` name, media URLs, token-ID inputs and batch sizes. It wakes a deployment only under wake = "traffic" (a call at 0 copies wakes one billed instance and its copies), and it
restores the container's own status and body from SageMaker's ModelError. A body with `"stream": true` to a route that
streams (vLLM's) goes through InvokeEndpointWithResponseStream and comes back as text/event-stream, event by event
(streamed); a client that hangs up closes the upstream stream at once. An EKS deployment is called through gpubox ui's
kept loopback port-forward of its Serve port (invoke.eks.open_call), with the person's own kube credentials and no
account: the app's own answer comes back, and its server-sent events as they come for a `"stream": true` body.

Auth is a bearer key in ~/.gpubox/proxy-key (mode 0600), since SDKs send no cookies. Only a loopback peer is answered
(R31: a bearer key over plain HTTP would grant InvokeEndpoint with the operator's session to anyone on the network), on
a Host gpubox ui printed. A request with an Origin header, or a Sec-Fetch-Site other than `none`, is refused, so no web
page can call it; there are no CORS headers. Every call gets a request ID: sent as InferenceId, returned as
x-request-id and in error bodies, and written to the access log that `gpubox logs --request-id` reads."""

from __future__ import annotations

import contextlib
import hmac
import ipaddress
import json
import time
from typing import TYPE_CHECKING
from urllib.parse import unquote

import anyio
import anyio.to_thread
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.invoke import MAX_BODY, STREAM_S, is_json
from gpubox.serve_runtime.contract import Contract, accepts
from gpubox.serve_runtime.errors import OPENAI_FAMILIES, family_of
from gpubox.serve_runtime.routes import RouteError, normalize, with_route
from gpubox.ui.access_log import log_call, logged, new_request_id
from gpubox.ui.answers import ProxyError, answer, error, passthrough
from gpubox.ui.translate import engine_body, translated, translation
from gpubox.ui.web import PROXIED_CSP, host_allowed, log_internal, read_capped

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.invoke.eks import EksCaller
    from gpubox.invoke.request import InvokeRequest
    from gpubox.invoke.stream import Stream
    from gpubox.serve_runtime.contract import RouteSpec
    from gpubox.targets.sagemaker.wake import Wake
    from gpubox.ui.limits import Limits

URL_PARTS = ("image_url", "video_url", "audio_url")
INPUT_KEYS = ("inputs", "input", "documents", "texts")  # where a request's inputs are: the first list (PU-6)
QUOTED_MAX = 100  # the most of a caller's value (a model name) an error repeats
# A call's body may pause this long between bytes (Task 8 re-review N1, fix round 1 M1): an authenticated upload
# that stops sending would otherwise hold a call slot until the client gives up. A slow one that keeps sending goes
# on, as through R31's ssh -L from another machine, where 6 MiB at 1 Mbit/s takes about 50 s.
BODY_IDLE_S = 30.0
BODY_TOTAL_S = 600.0  # and the whole body this long: a trickle can't hold a slot for hours (6 MiB at 100 kbit/s fits)


class _Streamed(StreamingResponse):
    """A StreamingResponse that runs `end` once it is over, however it ends: its last event, or a cancel (the client
    gone) wherever it lands. A cancel in a blocked send leaves the event generator suspended at its yield, where its
    own finally would run only when it is garbage-collected."""

    def __init__(self, content, end: Callable[[], None], **kw):
        super().__init__(content, **kw)
        self._end = end

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._end()


def streamed(
    stream: Stream,
    request_id: str | None,
    slot: contextlib.AbstractContextManager | None,
    *,
    on_end: Callable[[int, str | None], None],
) -> StreamingResponse:
    """A stream's server-sent events out as they come in (Task 11; Task 17's UI stream calls it too: R41). Each event
    is read in a worker thread, one at a time. When the client goes away, Starlette cancels the answer: a read in its
    thread is abandoned, not waited for, and the stream is closed at once (its read side shut first, so that read
    returns: fix round 1, C1), which frees the thread (Review Focus 2). Then the stream's slot in Limits is released
    (`slot`, an entered context) and its end reported (`on_end`, required so no stream goes without its access-log
    line: the bytes sent, and the code of the error it ended with, or None), once. A bug while reading ends the
    stream with one internal-error event in the route's envelope; its traceback goes to gpubox ui's terminal."""
    from gpubox.invoke.stream import error_event

    it = iter(stream)
    progress: dict = {"sent": 0, "over": False, "error": None}

    def end() -> None:
        if progress["over"]:
            return
        progress["over"] = True
        stream.close()
        if slot is not None:
            slot.__exit__(None, None, None)
        on_end(progress["sent"], progress["error"] or stream.failed)

    async def events():
        try:
            while True:
                try:
                    chunk = await anyio.to_thread.run_sync(next, it, None, abandon_on_cancel=True)
                except Exception as e:  # a bug: the caller's last event says so, by its traceback ID
                    tb_id = log_internal(e)
                    message = f"a gpubox bug: traceback {tb_id} is on gpubox ui's terminal"
                    chunk = error_event(stream.family, "internal-error", message, request_id)
                    progress["sent"] += len(chunk)
                    progress["error"] = "internal-error"
                    yield chunk
                    return
                if chunk is None:
                    return
                progress["sent"] += len(chunk)
                yield chunk
        finally:
            end()

    headers = {"content-security-policy": PROXIED_CSP, "x-accel-buffering": "no"}
    if request_id:
        headers["x-request-id"] = request_id
    return _Streamed(events(), end, media_type="text/event-stream", headers=headers)


# ---- the guard's part ------------------------------------------------------------------------------------------


def _raw_path(req: Request) -> str:
    return (req.scope.get("raw_path") or req.url.path.encode()).decode("latin-1")


def _route_part(req: Request) -> str:
    """The route as the client wrote it, before the deployment is known."""
    parts = _raw_path(req).split("/", 3)  # "", "r", "<deployment>", "<route...>"
    return "/" + (parts[3] if len(parts) > 3 else "")


def _family(path: str) -> str:
    """The error family of an answer given before the route is known (a refusal, a route that isn't one): read from
    the path decoded and with its leading slashes as one, so `//v1/...` or `/v1%2F...` still answers as OpenAI's."""
    return family_of("/" + unquote(path).lstrip("/"))


def route_after(req: Request, dep: str) -> str | None:
    """The route: the raw path after /r/<deployment>, so normalize decodes it exactly once. None when /r/ or the
    deployment was itself percent-encoded (the route would start elsewhere than the router read it)."""
    raw, prefix = _raw_path(req), f"/r/{dep}"
    if raw == prefix:
        return "/"
    return raw[len(prefix) :] if raw.startswith(prefix + "/") else None


def loopback_peer(req: Request) -> bool:
    """Whether the connection comes from this machine's loopback (an IPv4-mapped one too)."""
    host = req.client.host if req.client else ""
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def refuse(req: Request, hosts: frozenset[str] | set[str], key: str) -> Response | None:
    """The Guard's check for /r/ (no cookies, no CSRF: a bearer key), or None to let the request through."""
    family = _family(_route_part(req))
    if not loopback_peer(req):
        return error(
            family,
            403,
            "proxy-loopback-only",
            "the /r/ surface answers this machine only; from another one, tunnel to it with ssh -L",
        )
    if not host_allowed(req, hosts):
        return error(family, 403, "bad-host", "this server answers only the hosts it printed")
    if "origin" in req.headers or req.headers.get("sec-fetch-site", "none") != "none":
        return error(
            family, 403, "browser-request", "the /r/ surface is for scripts and SDKs; a web page can't call it"
        )
    scheme, _, token = req.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip().encode(), key.encode()):
        return error(
            family,
            401,
            "unauthorized",
            "send Authorization: Bearer <the key in ~/.gpubox/proxy-key>",
            {"www-authenticate": "Bearer"},
        )
    return None


# ---- the checks before any AWS call ----------------------------------------------------------------------------


def _remote_url(doc: object) -> bool:
    """Whether a media part names anything but an inline data: URL, walked without recursion."""
    todo = [doc]
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            for k, v in node.items():
                if k in URL_PARTS:
                    url = v.get("url") if isinstance(v, dict) else v
                    if isinstance(url, str) and not url.strip().lower().startswith("data:"):
                        return True
                todo.append(v)
        elif isinstance(node, list):
            todo.extend(node)
    return False


def _token_ids(value: object) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(isinstance(i, int) for i in value) or all(
        isinstance(r, list) and r and all(isinstance(i, int) for i in r) for r in value
    )


def _quoted(value: object) -> str:
    text = repr(value)
    return text if len(text) <= QUOTED_MAX else text[:QUOTED_MAX] + "..."


def checked(contract: Contract, path: str, body: bytes, content_type: str) -> tuple[RouteSpec, object | None]:
    """Every check the proxy makes before an AWS call, in order. Raises ProxyError. Returns the route and the parsed
    JSON body (None for a body that isn't JSON)."""
    try:
        exact = normalize(path)
    except RouteError as e:
        raise ProxyError(400, "bad-route", e.detail) from e
    spec = contract.route(exact)
    if spec is None:
        raise ProxyError(
            404, "unknown-route", f"{exact} isn't a route of this deployment; its routes: {', '.join(contract.paths())}"
        )
    if len(body) > MAX_BODY:
        raise ProxyError(413, "body-too-large", f"the request body is {len(body)} bytes; the cap is {MAX_BODY}")
    if not accepts(spec, content_type):
        got = content_type or "no content type"
        raise ProxyError(415, "unsupported-media-type", f"{spec.path} takes {', '.join(spec.media)}, not {got}")
    if not is_json(content_type or "application/json"):
        return spec, None
    try:
        doc = json.loads(body) if body else {}
    except (ValueError, RecursionError) as e:
        raise ProxyError(400, "bad-json", f"the body isn't usable JSON ({type(e).__name__})") from e
    if not isinstance(doc, dict):
        return spec, doc
    model = doc.get("model")
    if spec.family in OPENAI_FAMILIES and contract.models and model is not None and model not in contract.models:
        raise ProxyError(
            404,
            "model-not-found",
            f"model {_quoted(model)} isn't served here; use one of: {', '.join(contract.models)}",
        )
    if _remote_url(doc):
        raise ProxyError(
            400,
            "remote-url",
            "gpubox passes no media URL to a deployment: send media inline as a data: URL (base64), not a URL",
        )
    if spec.shape == "openai.embeddings" and _token_ids(doc.get("input")):
        raise ProxyError(
            400,
            "unsupported-parameter",
            "token-ID input is tokenizer-specific and would be embedded as noise; send text "
            "(LangChain: set check_embedding_ctx_length=False)",
        )
    limit = spec.limits.get("max_client_batch_size")
    if limit:
        n = next((len(doc[k]) for k in INPUT_KEYS if isinstance(doc.get(k), list)), 1)
        if n > limit:
            raise ProxyError(413, "too-many-inputs", f"{n} inputs; {spec.path} takes at most {limit} per request")
    return spec, doc


# ---- answered locally ------------------------------------------------------------------------------------------


def models_list(contract: Contract) -> dict:
    data = [{"id": m, "object": "model", "created": 0, "owned_by": "gpubox"} for m in contract.models]
    return {"object": "list", "data": data}


def discovery(dep: str, contract: Contract, origin: str) -> dict:
    """GET /r/<deployment>/: what this deployment serves through the proxy. `origin` is the Host the caller used (one
    gpubox ui answers: R30), so the URLs connect from where it called."""
    base = f"{origin}/r/{dep}"
    openai = any(r.family in OPENAI_FAMILIES for r in contract.routes)
    streams = contract.engine == "bedrock" or (contract.engine == "vllm" and any(r.stream for r in contract.routes))
    return {
        "v": 1,
        "deployment": dep,
        "task": contract.task,
        "engine": contract.engine,
        "base_url": base,
        **({"openai_base_url": f"{base}/v1", "models": list(contract.models)} if openai else {}),
        "routes": [
            {
                "path": r.path,
                "family": r.family,
                "shape": r.shape,
                "media": list(r.media),
                "accept": r.accept,
                "stream": contract.engine == "bedrock" or (r.stream and contract.engine == "vllm"),
                "limits": r.limits,
                **({"alias_of": r.alias_of} if r.alias_of else {}),
                **({"proxy_only": True} if r.proxy_only else {}),
            }
            for r in contract.routes
        ],
        # a buffered reply's 60 s (SageMaker's), and a stream's life ("stream": true on a route that streams)
        "limits": {"request_bytes": MAX_BODY, "response_s": 60, **({"stream_s": STREAM_S} if streams else {})},
        "auth": "Authorization: Bearer <the key in ~/.gpubox/proxy-key>",
    }


# ---- the route -------------------------------------------------------------------------------------------------


def call_endpoint(dep: str, engine: str, wake: Wake, slot: int | None = None):
    """The call's Endpoint: the deployment's names (a [models] slot's), its engine (what a timeout says) and the wake
    it may act on."""
    from gpubox.invoke.sagemaker import Endpoint
    from gpubox.targets.sagemaker.render import ResourceNames

    n = ResourceNames.of(dep, slot)
    return Endpoint(n.endpoint, n.ic, engine=engine, wake=wake.mode, wake_copies=wake.copies)


async def _read_body(request: Request) -> bytes:
    """The call's body (held to MAX_BODY). One that sends nothing for BODY_IDLE_S, or takes over BODY_TOTAL_S in all,
    is 408 body-timeout, and frees its call slot (Task 8 re-review N1, fix round 1 M1)."""
    body = b""
    with anyio.move_on_after(BODY_TOTAL_S) as scope:
        try:
            body = await read_capped(request, MAX_BODY, idle_s=BODY_IDLE_S)
        except TimeoutError:
            raise ProxyError(
                408, "body-timeout", f"the request body stalled: no bytes for {BODY_IDLE_S:g} s; send it again"
            ) from None
    if scope.cancelled_caught:
        raise ProxyError(
            408, "body-timeout", f"the request body took over {BODY_TOTAL_S:g} s in all; send it again, faster"
        )
    return body


async def eks_call(
    caller: EksCaller, req: InvokeRequest, family: str, streaming: bool, slot: contextlib.ExitStack, seen: dict
):
    """/r/'s call to an EKS deployment (M4b Task 6): through gpubox ui's kept forward (EksCaller: the stopped, pin and
    zero-worker refusals first), the app's own answer back. A body with `"stream": true` (`streaming`, its stream slot
    entered in `slot` by the caller) gets the app's server-sent events back as they come, and the slot is held until
    they end; any other answer is read whole."""
    from gpubox.invoke.stream import Stream

    dep, rid = caller.deployment, req.inference_id or ""  # /r/ always sends its request ID
    if not streaming:  # opened, read and ended in one worker thread
        return passthrough(await run_in_threadpool(caller.call, req, raw=True), rid)
    opened: list = []

    def opening():
        opened.append(caller.stream(req, family))
        return opened[0]

    try:
        got = await run_in_threadpool(opening)
    except BaseException:  # cancelled (the client went away): the thread ran to its end, so end what it opened
        for o in opened:
            if isinstance(o, Stream):
                o.close()
        raise
    if isinstance(got, Stream):
        route, t0 = req.route or "/", seen["t0"]

        def ended(sent: int, error: str | None) -> None:
            log_call(dep, route, rid, t0, seen["bytes_in"], 200, sent, error)

        return streamed(got, rid, slot.pop_all(), on_end=ended)
    return passthrough(got, rid)


def endpoint(sessions, limits: Limits, forwards):
    """The handler for /r/{deployment} and /r/{deployment}/{rest:path}. `sessions` is the app's context.Sessions,
    `forwards` its context.Forwards (EKS)."""

    async def handle(request: Request) -> Response:
        rid, t0 = new_request_id(), time.monotonic()
        seen = {"bytes_in": 0, "t0": t0}
        dep = request.path_params["deployment"]
        path = route_after(request, dep)
        response = await serve(request, dep, path, rid, seen)
        return logged(dep, path or _route_part(request), rid, t0, seen["bytes_in"], response)

    async def serve(request: Request, dep: str, path: str | None, rid: str, seen: dict) -> Response:
        from gpubox.invoke.bedrock import BedrockCaller
        from gpubox.invoke.caller import CALLERS
        from gpubox.invoke.deployed import InvokeTarget
        from gpubox.invoke.eks import EksCaller
        from gpubox.invoke.request import InvokeRequest, check_headers
        from gpubox.invoke.sagemaker import SageMakerCaller
        from gpubox.invoke.stream import Stream
        from gpubox.targets.sagemaker.wake import Wake  # boto3: on use

        family, connected = _family(path or _route_part(request)), False
        local = {"x-request-id": rid, "content-security-policy": PROXIED_CSP}
        try:
            if path is None:
                raise ProxyError(400, "bad-route", "write /r/<deployment>/ as it is, not percent-encoded")
            # what is deployed, from gpubox's own state (off the event loop), and the ?model= slot's contract (part D)
            t = await run_in_threadpool(lambda: InvokeTarget.resolve(dep).at(request.query_params.get("model")))
            contract, target, at = await run_in_threadpool(t.contract), t.cfg.target, t.slot
            if request.method in {"GET", "HEAD"}:
                if path == "/":
                    origin = "http://" + (request.headers.get("host") or "").lower()  # one of the Hosts refuse() let in
                    return JSONResponse(discovery(dep, contract, origin), headers=local)
                if path == "/v1/models" and contract.models:
                    return JSONResponse(models_list(contract), headers=local)
                raise ProxyError(
                    405, "method-not-allowed", "routes take POST; GET serves / and /v1/models", {"allow": "POST"}
                )
            t.pinned("the index has no account for this deployment", "run gpubox deploy again (it records the account)")
            how, slot = None, contextlib.ExitStack()
            with slot, limits.enter(dep, "call"):  # before the body: a burst past the cap reads and parses nothing (M2)
                body = await _read_body(request)
                seen["bytes_in"] = len(body)
                ctype, accept = request.headers.get("content-type") or "application/json", request.headers.get("accept")
                spec, doc = await run_in_threadpool(checked, contract, path, body, ctype)  # parsed off the loop (M1)
                family = spec.family
                check_headers(ctype, None, accept)
                how = translation(contract, spec)
                if how is not None:  # D1: the engine's own route, in its own terms
                    body = await run_in_threadpool(engine_body, how, doc)
                    ctype = accept = "application/json"
                if target == TargetName.EKS and how is not None:  # the Ray app's primary route answers it, read whole
                    req = InvokeRequest(body, content_type=ctype, accept=ctype, route=contract.primary.path)
                    reply = await run_in_threadpool(EksCaller(forwards.pool(), dep).call, req, raw=True)
                    return await run_in_threadpool(translated, contract, spec, reply, doc, rid)
                kind = CALLERS.get(target, SageMakerCaller)
                kind.check(doc)  # Bedrock: a body Converse can't carry is 400 before any AWS call (P1)
                streaming = kind.streams(contract, spec, doc)
                if streaming:  # a stream slot too, before any AWS call (429 when full), held for the stream's life
                    slot.enter_context(limits.enter(dep, "stream"))
                if target == TargetName.EKS:
                    req = InvokeRequest(body, content_type=ctype, accept=accept, inference_id=rid, route=spec.path)
                    return await eks_call(EksCaller(forwards.pool(), dep), req, spec.family, streaming, slot, seen)
                if kind is BedrockCaller:  # B5: Converse on the profile, never InvokeEndpoint
                    rt = await run_in_threadpool(sessions.bedrock, dep, t.cfg.region or "", t.account, streaming)
                    connected = True
                    bedrock = BedrockCaller(rt, dep, contract.models[0])
                    if not streaming:
                        return JSONResponse(await run_in_threadpool(bedrock.converse, doc, rid), headers=local)
                    opened = await run_in_threadpool(bedrock.open, doc, rid)  # AWS-only from here: T2
                else:
                    attrs = None if contract.engine == "tei" else with_route((contract.primary if how else spec).path)
                    clients = await run_in_threadpool(sessions.clients, dep, t.cfg.region or "", t.account)
                    connected = True
                    # read last, after the body (which can take minutes) and the cap, off the loop: a call in flight
                    # when down begins must not start a copy (Wake.of); it also names the engine a timeout says
                    ep = call_endpoint(dep, contract.engine, await run_in_threadpool(Wake.of, dep, at), slot=at)
                    caller = SageMakerCaller(clients, ep)
                    req = InvokeRequest(
                        body, content_type=ctype, custom_attributes=attrs, accept=accept, inference_id=rid
                    )
                    if streaming:
                        opened = await run_in_threadpool(caller.stream, req, spec.family)
                    else:
                        opened = await run_in_threadpool(caller.call_raw, req)
                if isinstance(opened, Stream):  # AWS-only: a stream needs a real endpoint (T2)
                    route, t0 = path, seen["t0"]

                    def ended(sent: int, error: str | None) -> None:
                        log_call(dep, route, rid, t0, seen["bytes_in"], 200, sent, error)

                    return streamed(opened, rid, slot.pop_all(), on_end=ended)  # it releases the stream slot
                reply = opened  # buffered, or a stream the container refused before its first event
            if how is None:
                return passthrough(reply, rid)
            return await run_in_threadpool(translated, contract, spec, reply, doc, rid)  # parsed, rendered off the loop
        except ProxyError as e:
            return error(family, e.status, e.code, e.message, e.headers, rid)
        except GpuboxError as e:
            if connected and e.cls == "preflight":  # the session itself failed: a fresh one next time
                sessions.drop(dep)
            return answer(e, family, rid)
        except ClientDisconnect:  # the client went away mid-upload: nobody to answer
            return Response(status_code=400)
        except Exception as e:  # a bug: the traceback goes to gpubox ui's terminal, under its ID
            tb_id = log_internal(e)
            return error(
                family,
                500,
                "internal-error",
                f"a gpubox bug: traceback {tb_id} is on gpubox ui's terminal",
                request_id=rid,
            )

    return handle

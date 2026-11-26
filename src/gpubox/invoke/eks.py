"""`gpubox invoke` of an EKS deployment (M4 plan Task 6): one POST to the Serve port through a loopback port-forward
with the person's own kube credentials. No key, no extra header: privacy is that nothing has ingress. At zero workers
it opens nothing unless the deployment wakes on traffic (M4b ruling 29), whose call the deploy's approval covers, as
on SageMaker. A call from any pod in the cluster wakes a worker whatever the wake (the head's proxy serves at zero),
and the idle-on card says so. gpubox ui's calls (EksCaller, `open_call`) go the same way, through its kept forwards
(portforward.Forwards: M4b ruling 33)."""

from __future__ import annotations

import contextlib
import json
import socket
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from gpubox import config, state, targets
from gpubox.errors import GpuboxError
from gpubox.invoke import MAX_BODY
from gpubox.invoke.errors import classify, no_capacity_error
from gpubox.invoke.reply import Reply, elapsed_ms, reply_too_large
from gpubox.invoke.stream import Stream
from gpubox.ledger import Ledger
from gpubox.targets.eks import portforward, rayservice, render, sglang
from gpubox.targets.eks.kube import Kube, pin
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.status import active_cluster, counts

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

    from gpubox.invoke.request import InvokeRequest
    from gpubox.serve_runtime.contract import Contract, RouteSpec

READ_S = 70  # SageMaker's 60 s plus its overhead, so one number serves both targets
REPLY_MAX = MAX_BODY  # the most of an app's reply gpubox ui reads, as InvokeEndpoint's own 6 MB reply cap


def at_zero(workers: tuple[int, int] | None, wake: str) -> GpuboxError | None:
    """Why a call must not be sent (pure): no worker desired is zero-copies, none ready (or a cluster not reconciled
    yet: status.counts' None) is waking, as SageMaker's no_capacity_error says it; None with a worker desired and one
    ready (39 of 40 serve while one restarts: spike 2026-11-10), and always with wake = "traffic", whose call wakes one."""
    desired, up = workers if workers is not None else (1, 0)
    if wake == "traffic" or (desired and up):
        return None
    if desired:
        return no_capacity_error(desired)
    return GpuboxError(
        "invoke",
        "zero-copies",
        "the deployment is scaled to zero workers",
        "run `gpubox idle off` (needs consent): it brings a worker back and keeps it",
    )


def ready(dep: str) -> tuple[Kube, dict, list[str]]:
    """Where a call goes, refused before any port-forward: a stopped deployment (no kubectl call), a context moved to
    another cluster (identity-mismatch), and at zero workers zero-copies or waking (at_zero). Under wake = "traffic"
    the RayService isn't read: its call wakes a worker whatever the counts, and a missing one fails the forward. With
    the kube, the ledger header and what a forward reaches: the Serve Service, or each SGLang copy's rank 0."""
    if (state.get_deployment(dep) or {}).get("state") == "stopped":  # no head, no worker: no kubectl call
        raise GpuboxError(
            "invoke",
            "zero-copies",
            f"{dep} is stopped: its head and workers are gone",
            "run `gpubox start` (needs consent)",
        )
    header = Ledger(state.ledger_path(dep)).replay().header or {}
    kube = Kube(header["context"], header["namespace"])
    pin(kube.context, header)
    wake = targets.last_window(dep).get("wake") or config.WAKE_DEFAULT
    workers, heads = None, [render.serve_service(dep)]
    if sglang.deployed(Ledger(state.ledger_path(dep)).replay()):  # EKS step 1: the StatefulSet's pods
        if (d := kube.get(sglang.KIND, render.rayservice_name(dep))) is None:
            raise GpuboxError(
                "invoke",
                "not-deployed",
                f"{render.rayservice_name(dep)} isn't in {kube.namespace}, though gpubox made it",
                f"gpubox down -d {dep}, then deploy it again",
            )
        # A rank that restarted above one node takes every job with it, and nothing else looks at the pods while a
        # job runs: the job's own poll only read the StatefulSet, so a lost rank hung until a person ran `gpubox
        # status` (2026-11-17: 30 min of a p4d pair, then the same fix line). One pods read per call ends it in one
        # poll, and it is the read `gpubox status` already makes. "waking" here would be a lie.
        if (nodes := render.nodes_of(d)) > 1:
            pods = sglang.pods(kube, dep)
            if e := rayservice.pod_failure(pods) or sglang.restarted(pods, nodes):
                raise sglang.with_node_health(e, pods, sglang.node_health(kube), kube.context)
        workers, wake, heads = sglang.workers(d), "start", sglang.heads(dep, d)
    elif wake != "traffic":
        name = render.rayservice_name(dep)
        if (rs := kube.get("rayservice", name)) is None:
            raise GpuboxError(
                "invoke",
                "not-deployed",
                f"{name} isn't in {kube.namespace}, though gpubox made it",
                f"gpubox down -d {dep}, then deploy it again",
            )
        workers = counts((active_cluster(kube, rs) or {}).get("status"), RayServiceView(rs).copy_nodes)
    if err := at_zero(workers, wake):
        raise err
    return kube, header, heads


@dataclass(frozen=True)
class EksCaller:
    """Calls to one EKS deployment through loopback port-forwards (`forwards`: gpubox ui's kept ones, or gpubox
    invoke's own, which it ends): the request's route is the URL path, its Content-Type and Accept the headers."""

    forwards: portforward.Forwards
    deployment: str

    @staticmethod
    def check(_doc: object, /) -> None:
        """Nothing to refuse before the call: the app checks its own input."""

    @staticmethod
    def streams(_contract: Contract, _spec: RouteSpec, doc: object, /) -> bool:
        """A call that asks for a stream: the app decides whether it answers with one (no engine table on EKS)."""
        return isinstance(doc, dict) and doc.get("stream") is True

    def call(self, req: InvokeRequest, *, raw: bool = False) -> Reply:
        """One buffered call (read_call: an SGLang call goes to the copy tries picks). The app's error status is the
        invoke error gpubox invoke and the page say (classify), unless `raw` (/r/ passes the app's answer on)."""
        r = read_call(self.forwards, self.deployment, req.route or "/", req.body, self._headers(req))
        if raw or 200 <= r.status < 300:
            return r
        raise classify(r.status, "ModelError", r.body.decode(errors="replace"), engine="ray")

    def stream(self, req: InvokeRequest, family: str = "openai") -> Stream | Reply:
        """open_call's answer: its server-sent events as they come (Upstream, ended by its close) when the app answers
        200 with them, else read whole (read_whole: the app's own status and bytes)."""
        r, end = open_call(self.forwards, self.deployment, req.route or "/", req.body, self._headers(req))
        if r.status_code == 200 and (r.headers.get("content-type") or "").startswith("text/event-stream"):
            return Upstream(r, end, family, req.inference_id)
        return read_whole(r, end)

    @staticmethod
    def _headers(req: InvokeRequest) -> dict:
        return {"Content-Type": req.content_type, **({"Accept": req.accept} if req.accept else {})}


@contextlib.contextmanager
def _http_errors(read_s: float = READ_S) -> Generator[None, None, None]:
    """httpx's failures as gpubox's: timeout, or unreachable (the port-forward to the Serve service closed)."""
    try:
        yield
    except httpx.TimeoutException:
        raise GpuboxError("invoke", "timeout", f"the app didn't answer in {read_s:g} s", "retry in a minute") from None
    except httpx.TransportError as e:
        raise GpuboxError(
            "invoke",
            "unreachable",
            f"the port-forward to the Serve service closed ({type(e).__name__})",
            "run the call again",
        ) from None


def post(port: int, route: str, body: bytes, headers: dict, *, read_s: float = READ_S) -> httpx.Response:
    # never a proxy from the environment for 127.0.0.1
    with _http_errors(read_s), httpx.Client(trust_env=False, timeout=httpx.Timeout(read_s, connect=10)) as client:
        return client.post(f"http://127.0.0.1:{port}{route}", content=body, headers=headers)


def open_call(
    forwards: portforward.Forwards, dep: str, route: str, body: bytes, headers: dict, *, read_s: float = READ_S
) -> tuple[httpx.Response, Callable[[], None]]:
    """gpubox ui's and gpubox invoke's call (the page's invoke, /r/, a job's ops): ready(), then a POST through the
    kept forward, its answer open for streaming, and the function that ends it (the response, the client and the
    forward's hold). A refused connect ends that forward and tries once more on a new one (its kubectl may have lost
    its pod). Above one SGLang copy the call goes where sglang.tries says, the next try on a busy copy or one that
    can't be reached."""
    kube, header, heads = ready(dep)
    client = httpx.Client(trust_env=False, timeout=httpx.Timeout(read_s, connect=10))  # never an env proxy

    def send(service: str, data: bytes) -> httpx.Response:
        try:
            return _post(service, data)
        except httpx.ConnectError:
            forwards.drop(kube, service, unheld=True)
            return _post(service, data)

    def _post(service: str, data: bytes) -> httpx.Response:
        port = forwards.port(kube, service, header)
        req = client.build_request("POST", f"http://127.0.0.1:{port}{route}", content=data, headers=headers)
        return client.send(req, stream=True)

    def ask(service: str, op: dict) -> int:
        with contextlib.suppress(GpuboxError, httpx.HTTPError):
            a = send(service, json.dumps(op).encode())
            a.close()
            return a.status_code
        return 0

    try:
        with _http_errors(read_s):
            doc = _json(body) if len(heads) > 1 else None
            plan = sglang.tries(doc, heads, ask)
            for n, (service, extra) in enumerate(plan):
                data = json.dumps({**doc, **extra}).encode() if extra and isinstance(doc, dict) else body
                last = n == len(plan) - 1
                try:
                    r = send(service, data)
                except (GpuboxError, httpx.ConnectError):  # never after a timeout: the copy may have taken it
                    if last:
                        raise
                    continue  # a copy's pod gone or not running: the next copy
                if last or r.status_code not in sglang.BUSY:
                    break
                r.close()
    except BaseException:
        client.close()
        raise
    release = forwards.hold(kube, service)

    def end() -> None:
        with contextlib.suppress(Exception):  # a read blocked in another thread returns once the socket is shut
            r.extensions["network_stream"].get_extra_info("socket").shutdown(socket.SHUT_RD)
        r.close()
        client.close()
        release()

    return r, end


def _json(body: bytes) -> object:
    try:
        return json.loads(body)
    except (ValueError, RecursionError):  # not one JSON object: copy 0 answers it
        return None


def read_whole(r: httpx.Response, end: Callable[[], None], t0: float | None = None) -> Reply:
    """An open_call answer read whole (refused reply-too-large past REPLY_MAX), then ended: the app's own status,
    bytes and Content-Type (an error status included, as SageMaker's passthrough restores the container's)."""
    try:
        with _http_errors():
            chunks, size = [], 0
            for chunk in r.iter_bytes():
                chunks.append(chunk)
                size += len(chunk)
                if size > REPLY_MAX:
                    raise reply_too_large(REPLY_MAX)
            content = b"".join(chunks)
    finally:
        end()
    return Reply(r.status_code, content, r.headers.get("content-type", ""), None if t0 is None else elapsed_ms(t0))


def read_call(
    forwards: portforward.Forwards, dep: str, route: str, body: bytes, headers: dict, *, read_s: float = READ_S
) -> Reply:
    """gpubox ui's buffered call (the page's invoke): open_call, its answer read whole (`read_s`: a job held open's
    longer wait)."""
    t0 = time.monotonic()
    return read_whole(*open_call(forwards, dep, route, body, headers, read_s=read_s), t0)


class Upstream(Stream):
    """An open_call answer's server-sent events, whole, as invoke.stream.Stream joins SageMaker's (an OpenAI-family
    stream that ends without `data: [DONE]` ends with a stream-broken event). close() ends the call."""

    def __init__(self, response: httpx.Response, end: Callable[[], None], family: str, request_id: str | None = None):
        super().__init__(response, family, request_id)
        self._end = end

    def __iter__(self) -> Iterator[bytes]:
        return self.joined(self._parts())

    def _parts(self) -> Iterator[bytes]:
        with contextlib.suppress(httpx.TransportError):  # cut mid-stream: joined() says so for an OpenAI family
            yield from self._body.iter_raw()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._end()

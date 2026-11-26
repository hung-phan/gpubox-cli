"""SigV4 calls to a SageMaker inference component (part 2 S3). `gpubox invoke`, the smoke request, the UI's invoke
route and the /r/ proxy share it.

It reads CurrentCopyCount first and never calls InvokeEndpoint at 0 copies: with wake = "traffic" even a refused call
fires the wake alarm and starts billing (M0 (b)); with the default wake = "start" nothing wakes, and the call would
only fail. One classifier maps SageMaker's answers to gpubox errors: 424 ModelError with the app's {"error":"loading"}
body is "still loading" (M0 (d)), SageMaker's 60 s container timeout on an endpoint whose engine is known
(STILL_STARTING) is `timeout` (StillStartingError: the smoke waits on it only from a Ray copy), and 400 "has no
capacity" is zero copies. The proxy's raw path (call_raw) gives a container's own error back as the container sent it
instead (restore).

The stream path (SageMakerCaller.stream, invoke.stream.Stream) is InvokeEndpointWithResponseStream's: its PayloadParts joined
into whole server-sent events (invoke.sse), for the /r/ proxy and `gpubox invoke --stream`.
"""

from __future__ import annotations

import base64
import json
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ConnectTimeoutError, ReadTimeoutError

from gpubox import __version__
from gpubox.errors import GpuboxError
from gpubox.invoke import PROXY_CALLS, PROXY_STREAMS, STREAM_S
from gpubox.invoke.errors import STILL_STARTING, TIMEOUT_FIX, classify, no_capacity_error
from gpubox.invoke.reply import Reply, elapsed_ms, read_capped
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.stream import Stream
from gpubox.invoke.wait import wait_served
from gpubox.targets.aws_session import CREDENTIALS_FIX, NO_CREDENTIALS, scrub
from gpubox.targets.sagemaker.aws import connect, pin
from gpubox.targets.sagemaker.render import STARTUP_S, ResourceNames
from gpubox.targets.sagemaker.wake import Wake, copies, copy_counts, target_max, wants_wake

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.events import PhaseDetail
    from gpubox.invoke.output import Sink
    from gpubox.serve_runtime.contract import Contract, RouteSpec

# One attempt in total (R66): botocore's `max_attempts` counts retries, so `max_attempts: 1` sends a request twice, and a
# retried InvokeEndpoint runs the inference again (spike R).
RUNTIME = Config(
    read_timeout=70,
    connect_timeout=10,
    # One attempt in all (R66): botocore's max_attempts counts retries, so 1 would send an InvokeEndpoint twice.
    retries={"mode": "standard", "total_max_attempts": 1},
    user_agent_extra=f"gpubox/{__version__}",
)
# A stream's first PayloadPart may wait behind a queue and a prefill (spike R: 70 s, where a buffered call gives up at
# 60), and a stream may run STREAM_S (SageMaker's own limit): botocore's read timeout must outlast both. One attempt in
# total too (R66): a retry would run the generation again.
STREAM = Config(
    read_timeout=STREAM_S,
    connect_timeout=10,
    retries={"mode": "standard", "total_max_attempts": 1},
    user_agent_extra=f"gpubox/{__version__}",
)
# The proxy's copy-count read (DescribeInferenceComponent) is in every /r/ call's path: a few tries with short
# timeouts, so a throttled or hanging read doesn't hold a call slot and a worker thread for minutes (M7).
CONTROL = Config(
    connect_timeout=5,
    read_timeout=10,
    retries={"mode": "standard", "total_max_attempts": 3},
    user_agent_extra=f"gpubox/{__version__}",
)
# SageMaker's own busy answers: retrying can help (gpubox.invoke's INVOKE_STATUS and RETRY_AFTER answer them).
BUSY = {"ThrottlingException", "ServiceUnavailable", "ModelNotReadyException"}
# The smoke waits while the app is still loading for as long as the copy may take to start (the IC's startup
# timeouts, render.STARTUP_S): the skeleton loads in a thread, so InService doesn't mean loaded (M0 (d)), and a multi-GB
# model can take minutes. Between tries it backs off, then tries every 30 s.
SMOKE_DEADLINE_S = STARTUP_S


@dataclass(frozen=True)
class Endpoint:
    endpoint: str
    ic: str
    # The deployed engine (ray | vllm | tei), which decides what the still-starting answer is (StillStartingError), so
    # every Endpoint names it (ruling I1); "" (not known) keeps the answers before Task 14: a ModelError, and the
    # container's message restored as a 502.
    engine: str
    # What a call at 0 copies may do (Wake.of: the deployment's approved wake, and "traffic" only while it is whole):
    # "traffic" asks for one billed instance's copies (at_zero); the default wakes nothing (the smokes, status, a
    # start-wake one).
    wake: str = "start"
    wake_copies: int = 1  # what a traffic wake asks for: Wake.copies, never over the Max (at_zero)


def plan_engine(plan: dict) -> str:
    """The engine a plan deploys or wakes (Endpoint.engine): its contract's, which stop and start plans carry
    forward, else its engine doc's family. A plan from before either is a custom Ray app's, as
    DeployedRecord.contract reads that deployment, so its start smoke waits on a still-starting copy as any Ray
    copy's does."""
    return str((plan.get("contract") or {}).get("engine") or (plan.get("engine") or {}).get("family") or "ray")


# The cap read and the wake both go out once, on these short timeouts, so a wake normally lands within WAKE_SPAN_S of
# the server-side cap read that allowed it or fails (the caller's retry reads the cap again): each call waits at most
# its connect plus its read. `gpubox stop` waits that long after capping the target, then undoes a wake that got in
# (lifecycle.late_wake). Not a strict bound: a stall in the caller that no socket timeout covers (a credential refresh
# in the wake's signing, a DNS lookup, a suspended process) can land a wake later, unseen by the stop; `gpubox status`
# shows its copy, and target tracking scales it in (the docs say to check status after a stop with calls in flight).
# One attempt means a throttled cap read isn't retried here: it answers ThrottlingException (cap_failure), and the
# caller retries after a few seconds.
WAKE = Config(
    connect_timeout=3,
    read_timeout=5,
    retries={"mode": "standard", "total_max_attempts": 1},
    user_agent_extra=f"gpubox/{__version__}",
)
WAKE_MARGIN_S = 2  # DNS and signing in the calling thread, which no botocore timeout bounds
WAKE_SPAN_S = 2 * (WAKE.connect_timeout + WAKE.read_timeout) + WAKE_MARGIN_S  # the cap read, then the wake


def wake(sm, ic: str, copies: int) -> None:
    """An explicit wake (PS1: 233.5 s to the first 200, against 437.1 s from today's alarm): one instance's copies asked
    for.
    Called only when wants_wake says so: the cap was read first, because this API doesn't honour it. `sm` is a client
    built with WAKE."""
    sm.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": copies})


def refused_wake(e: ClientError, described: dict | None) -> GpuboxError:
    """A refused wake as the caller is told it (pure, given the one DescribeInferenceComponent reply read after it):
    `waking` when a copy is already asked for (a concurrent call's wake or the alarm won the race) or the IC is
    Updating or Creating (an update in place: any retry serves); the IC's own `ic-failed` when it Failed (as
    lifecycle.settled says it); anything else is the refusal itself, as aws_failure says it, so no cause is swallowed
    behind a 503 that a client retries forever."""
    if described is not None:
        status = described.get("InferenceComponentStatus")
        if status == "Failed":  # first: a failed IC with a copy asked for is not waking, however often it is retried
            reason = scrub(described.get("FailureReason", "")) or "no reason given"
            return GpuboxError(
                "capacity",
                "ic-failed",
                f"the inference component failed: {reason}",
                "gpubox status and gpubox logs show why; if it stays failed, run gpubox down",
            )
        if copy_counts(described)[1] >= 1 or status in {"Updating", "Creating"}:
            return no_capacity_error(1)
    return aws_failure(e)


def cap_failure(e: Exception) -> GpuboxError:
    """A failure of the cap read (pure), which comes before any wake, so nothing was woken: a timeout, connecting or
    reading, says so in the read's own words (Application Auto Scaling's, on WAKE's short timeouts; aws_failure's are
    SageMaker's and RUNTIME's 70 s, with a stream hint). Anything else is aws_failure's: a ThrottlingException, which
    the read's one attempt doesn't retry, is `ThrottlingException`, "retry after a few seconds" (the proxy's 429 with
    Retry-After 5)."""
    if isinstance(e, (ReadTimeoutError, ConnectTimeoutError)):
        return GpuboxError(
            "invoke",
            "timeout",
            "the read of the copy cap (Application Auto Scaling) timed out, so nothing was woken",
            "check your network, then retry in a few seconds",
        )
    return aws_failure(e)


def wake_failure(e: Exception) -> GpuboxError:
    """A failure of the wake call itself: a read timeout means the wake may have gone through and be billing, so it
    says so (aws_failure's words are RUNTIME's: 70 s, and a stream hint); anything else is aws_failure's."""
    if isinstance(e, ReadTimeoutError):
        return GpuboxError(
            "invoke",
            "timeout",
            "SageMaker didn't answer the wake in time, and the wake may still have gone through (a copy may be billing)",
            "run `gpubox status` to see it, then retry in a few seconds",
        )
    return aws_failure(e)


def aws_failure(e: Exception, *, stream: bool = False, engine: str = "") -> GpuboxError:
    """Any botocore failure of the describe or the invoke as a gpubox error; none escapes as exit 1 or a proxy 500.
    `stream`: the stream call's (STREAM's read timeout, not RUNTIME's). `engine`: the endpoint's (classify)."""
    if isinstance(e, ClientError):
        err = e.response.get("Error", {})  # pyrefly: ignore[missing-attribute]  botocore is untyped here, so isinstance does not narrow to ClientError
        code = err.get("Code", "")
        if code != "ModelError" and "Could not find" in err.get("Message", ""):  # a ModelError's is the app's body
            return GpuboxError(
                "invoke", "not-deployed", "this deployment has no inference component", "run gpubox deploy"
            )
        if code in BUSY:
            fix = "retry after a few seconds" if code == "ThrottlingException" else "retry in half a minute"
            return GpuboxError("invoke", code, scrub(err.get("Message", ""))[:500] or code, fix)
        return classify(
            e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0),  # pyrefly: ignore[missing-attribute]  botocore is untyped here, so isinstance does not narrow to ClientError
            code,
            err.get("Message", ""),
            engine=engine,
            stream=stream,
        )
    if isinstance(e, ConnectTimeoutError):  # still `timeout`: the smoke waits and tries again (WAITING)
        return GpuboxError(
            "invoke",
            "timeout",
            "the connection to SageMaker timed out before the call was sent",
            "check your network, then retry",
        )
    if isinstance(e, ReadTimeoutError) and stream:
        return GpuboxError(
            "invoke",
            "timeout",
            f"SageMaker sent no part of the stream within {STREAM_S} s",
            "retry; gpubox logs shows why",
        )
    if isinstance(e, ReadTimeoutError):
        return GpuboxError("invoke", "timeout", "SageMaker didn't answer within 70 s", TIMEOUT_FIX)
    if isinstance(e, NO_CREDENTIALS):  # none, or expired and not refreshable: not the network
        return GpuboxError("invoke", "no-credentials", scrub(f"{type(e).__name__}: {e}"), CREDENTIALS_FIX)
    return GpuboxError("invoke", "aws-unreachable", scrub(f"{type(e).__name__}: {e}"), "check your network, then retry")


def restore(response: dict, *, engine: str = "") -> Reply | None:
    """A container's error as the container sent it: SageMaker wraps every container 4xx and 5xx in a 424 ModelError
    with OriginalStatusCode and OriginalMessage (study 4.4; spikes V and R recorded both keys). None for SageMaker's
    own errors, and, on an endpoint whose `engine` is known, for the still-starting answer (STILL_STARTING:
    SageMaker's container timeout, or the Ray adapter's 504 Request timeout), which is gpubox's `timeout` (classify,
    StillStartingError), answered from the shared tables (R42) as `gpubox invoke` and the UI's invoke route answer
    it. Any other OriginalStatusCode outside 400 to 599 is a 502. LogStreamArn (an ARN) is never returned."""
    error = response.get("Error", {})
    if error.get("Code") != "ModelError" or (engine and STILL_STARTING.search(str(error.get("Message", "")))):
        return None
    status = response.get("OriginalStatusCode")
    status = status if isinstance(status, int) and 400 <= status <= 599 else 502
    text = str(response.get("OriginalMessage", ""))
    try:
        json.loads(text)
        ctype = "application/json"
    except (ValueError, RecursionError):
        ctype = "text/plain; charset=utf-8"
    return Reply(status, text.encode("utf-8"), ctype)


COPIES_TTL_S = 5.0  # a positive copy count is trusted this long; a zero is never cached


@dataclass
class Clients:
    """One deployment's botocore clients for the proxy, built once from its session (context.Sessions builds them
    under its lock: a boto3 Session isn't thread-safe, its clients are; boto3's session guide), with connection pools
    sized to the proxy's caps, and until when a positive copy count is trusted."""

    control: Any  # sagemaker: DescribeInferenceComponent (CONTROL: a read, so it retries, briefly); botocore is untyped
    runtime: Any  # sagemaker-runtime: RUNTIME's timeouts, one attempt
    stream: Any = None  # sagemaker-runtime for InvokeEndpointWithResponseStream: STREAM's timeouts, one attempt
    scaling: Any = None  # application-autoscaling: DescribeScalableTargets, the wake's cap read (WAKE's config)
    waker: Any = None  # sagemaker: the wake's one UpdateInferenceComponentRuntimeConfig (WAKE: one try, short timeouts)
    copies_ok_until: float = 0.0
    copies_ttl_s: float = COPIES_TTL_S  # how long a positive copy count is trusted (bench: its whole run)

    @classmethod
    def of(cls, aws, pool_size: int = PROXY_CALLS + PROXY_STREAMS, copies_ttl_s: float = COPIES_TTL_S) -> Clients:
        pool = Config(max_pool_connections=pool_size)
        return cls(
            control=aws.client("sagemaker", config=CONTROL.merge(pool)),
            runtime=aws.client("sagemaker-runtime", config=RUNTIME.merge(pool)),
            stream=aws.client("sagemaker-runtime", config=STREAM.merge(pool)),
            scaling=aws.client("application-autoscaling", config=WAKE.merge(pool)),
            waker=aws.client("sagemaker", config=WAKE.merge(pool)),
            copies_ttl_s=copies_ttl_s,
        )


@dataclass(frozen=True)
class CopyCount:
    """The copy-count rule for one IC behind its clients: InvokeEndpoint is never called at 0 copies (M0 (b): even a
    refused call wakes it). A positive count is trusted for the clients' copies_ttl_s (Clients.copies_ok_until); a
    zero is never cached, and a no-capacity answer drops the cache (recount)."""

    clients: Clients
    ep: Endpoint

    def at_zero(self, current: int, desired: int) -> GpuboxError:
        """The answer at 0 copies: `waking` after an explicit wake when wants_wake says so, else today's answer. The
        cap is read only for a traffic-wake deployment with nothing asked for, so a start-wake one costs no extra
        call. A cap that can't be read wakes nothing and is the AWS failure to retry. A refused wake is read against
        the IC once (refused_wake)."""
        clients, ep = self.clients, self.ep
        cap = None
        if ep.wake == "traffic" and current == 0 and desired == 0:
            try:
                cap = target_max(clients.scaling, ep.ic)
            except (ClientError, BotoCoreError) as e:
                raise cap_failure(e) from e  # never wake on a guess, and never tell a caller to start what is waking
        if wants_wake(ep.wake, current, desired, cap):
            try:
                # the API doesn't honour the cap: never ask above it
                wake(clients.waker, ep.ic, min(ep.wake_copies, cap or 1))
            except ClientError as e:
                try:
                    found = clients.control.describe_inference_component(InferenceComponentName=ep.ic)
                except (ClientError, BotoCoreError):
                    found = None
                raise refused_wake(e, found) from e
            except BotoCoreError as e:
                raise wake_failure(e) from e
            return no_capacity_error(1)  # waking
        return no_capacity_error(desired)

    def counted(self, current: int, desired: int, now: Callable[[], float] = time.monotonic) -> None:
        """The rule on the numbers: a positive count is trusted for the clients' copies_ttl_s; zero copies (waking or
        scaled to zero) raises, and is never cached. A traffic-wake deployment at zero asks for its copy first
        (at_zero); a start-wake one wakes nothing."""
        if current == 0:
            self.clients.copies_ok_until = 0.0
            raise self.at_zero(current, desired)
        self.clients.copies_ok_until = now() + self.clients.copies_ttl_s

    def ready(self, now: Callable[[], float] = time.monotonic) -> None:
        """At 0 copies, refuse before InvokeEndpoint; under wake = "traffic" ask for one copy first (at_zero).
        DescribeInferenceComponent is read at most once per copies_ttl_s while copies are up (it throttles at
        control-plane rates)."""
        if self.clients.copies_ok_until > now():
            return
        try:
            current, desired = copies(self.clients.control, self.ep.ic)
        except (ClientError, BotoCoreError) as e:
            raise aws_failure(e) from e
        self.counted(current, desired, now)

    def recount(self, failure: GpuboxError) -> GpuboxError:
        """After a no-capacity answer: waking or zero-copies as DesiredCopyCount says, never a cached positive count.
        CurrentCopyCount lags a scale-in, so a count above zero here mustn't reopen the window: the next call would go
        to InvokeEndpoint again, and each refused call fires the wake alarm (M0 (b)). The no-capacity answer stands
        when the count can't be read."""
        self.clients.copies_ok_until = 0.0
        try:
            _, desired = copies(self.clients.control, self.ep.ic)
        except (ClientError, BotoCoreError):
            return failure
        return no_capacity_error(desired)

    def recounted(self, failure: GpuboxError) -> GpuboxError:
        """A call's failure as its caller gets it: a no-capacity answer (zero-copies) drops the copy-count cache and
        says waking or zero-copies as DesiredCopyCount does (recount, M3); any other failure as it is."""
        return self.recount(failure) if failure.code == "zero-copies" else failure


def call(rt, ep: Endpoint, req: InvokeRequest, *, limit: int | None = None) -> Reply:
    """InvokeEndpoint. `limit`: the reply is read to that many bytes at most and refused over it (read_capped). The
    reply's `ms` is the call and its read (elapsed_ms): SageMaker, the network and the container, not the CLI."""
    kw = req.to_kwargs(ep)
    t0 = time.monotonic()
    try:
        r = rt.invoke_endpoint(**kw)
        data = r["Body"].read() if limit is None else read_capped(r["Body"], limit)
        return Reply(
            200,
            data,
            r.get("ContentType", "application/octet-stream"),
            ms=elapsed_ms(t0),
            custom_attributes=r.get("CustomAttributes"),
        )
    except (ClientError, BotoCoreError) as e:
        raise aws_failure(e, engine=ep.engine) from e


@dataclass(frozen=True)
class SageMakerCaller:
    """Calls to one deployment's IC on its clients (context.Sessions.clients, built once under its lock), behind the
    copy-count rule (CopyCount): `gpubox invoke`, the smoke, bench, the page and the /r/ proxy."""

    clients: Clients
    ep: Endpoint

    @classmethod
    def connect(
        cls,
        dep: str,
        *,
        user,
        region: str | None,
        account: str | None = None,
        profile: str | None = None,
        aws=None,
        engine: str = "",
        wake: Wake | None = None,
        slot: int | None = None,
    ) -> SageMakerCaller:
        """`gpubox invoke` and the UI proxy: the operator role (invoke rights, unless `aws` is a held session), pinned
        to the deployment's account; the deployed contract's engine (Endpoint.engine), the wake a call may act on,
        and a [models] slot's IC (part D; None: the one model's)."""
        if aws is None:
            aws = connect(user, region=region, deployment=dep, write=True, profile=profile)
        if account:
            pin(aws, account, aws.region)
        n, wake = ResourceNames.of(dep, slot), wake or Wake()
        ep = Endpoint(n.endpoint, n.ic, engine=engine, wake=wake.mode, wake_copies=wake.copies)
        return cls(Clients.of(aws), ep)

    @staticmethod
    def check(_doc: object, /) -> None:
        """Nothing to refuse before the call: InvokeEndpoint carries any body, and the app checks its own input."""

    @staticmethod
    def streams(contract: Contract, spec: RouteSpec, doc: object, /) -> bool:
        """Whether a call goes out as a stream: `"stream": true` on a route that streams on its engine (vLLM's).
        Elsewhere the body goes through InvokeEndpoint unchanged: Ray answers buffered SSE, TEI ignores the field."""
        return spec.stream and contract.engine == "vllm" and isinstance(doc, dict) and doc.get("stream") is True

    @property
    def copies(self) -> CopyCount:
        return CopyCount(self.clients, self.ep)

    def call(self, req: InvokeRequest) -> Reply:
        """The buffered call of the page, `gpubox invoke` and the smoke (final review PU-1): the cached copy count and
        CONTROL's short timeouts (CopyCount.ready), then InvokeEndpoint with classify's gpubox errors (call). At 0
        copies it fails before InvokeEndpoint (after at_zero's wake under wake = "traffic"), and a no-capacity answer
        drops the cache (recounted)."""
        count = self.copies
        count.ready()
        try:
            return call(self.clients.runtime, self.ep, req)
        except GpuboxError as e:
            told = count.recounted(e)
            if told is e:
                raise
            raise told from e

    def call_raw(self, req: InvokeRequest) -> Reply:
        """The proxy's call: the copy count (cached while copies are up), then InvokeEndpoint with the raw request
        (InvokeRequest.to_kwargs). A container's error comes back as its own status and body (restore); only
        SageMaker's own failures raise. A no-capacity answer (the copies went to 0 inside the cache window) drops the
        cache and caches nothing: the caller gets waking or zero-copies, as DesiredCopyCount says (recount), never
        SageMaker's raw 400."""
        count = self.copies
        count.ready()
        try:
            r = self.clients.runtime.invoke_endpoint(**req.to_kwargs(self.ep, raw=True))
            return Reply(
                200,
                r["Body"].read(),
                r.get("ContentType", "application/octet-stream"),
                custom_attributes=r.get("CustomAttributes"),
            )
        except ClientError as e:
            restored = restore(e.response, engine=self.ep.engine)  # pyrefly: ignore[missing-attribute] botocore is untyped
            if restored is not None:
                return restored
            raise count.recounted(aws_failure(e, engine=self.ep.engine)) from e
        except BotoCoreError as e:
            raise aws_failure(e, engine=self.ep.engine) from e

    def stream(self, req: InvokeRequest, family: str = "openai") -> Stream | Reply:
        """The streaming call, after the zero-copy check (at_zero), on the deployment's stream client (STREAM's
        timeouts), with the raw request. An error before the first event is the container's own status and body
        (restore: spike V's stream error came at the start, as a ModelError), or a gpubox error for SageMaker's own (a
        no-capacity answer recounted, as call_raw does)."""
        count = self.copies
        count.ready()
        kw = req.to_kwargs(self.ep, raw=True)
        started = time.monotonic()  # SageMaker's 8 minutes count from the call, not from its first part (N1)
        try:
            r = self.clients.stream.invoke_endpoint_with_response_stream(**kw)
        except ClientError as e:  # AWS-only: no offline call reaches SageMaker's answer (T2: test_t2_vllm.py)
            restored = restore(e.response, engine=self.ep.engine)  # pyrefly: ignore[missing-attribute] botocore is untyped
            if restored is not None:
                return restored
            raise count.recounted(aws_failure(e, stream=True, engine=self.ep.engine)) from e
        except BotoCoreError as e:
            raise aws_failure(e, stream=True, engine=self.ep.engine) from e
        # AWS-only: a stream needs a real endpoint (T2)
        return Stream(r["Body"], family, req.inference_id, started=started)


def smoke(
    aws,
    ep: Endpoint,
    req: dict,
    *,
    deadline_s: float = SMOKE_DEADLINE_S,
    progress: Callable[[str], None] | None = None,
    limit: str = "",
) -> PhaseDetail:
    """One real request must succeed (spec 4 step 7): the plan's smoke request (the app's default call,
    invoke/defaults.py), sent until the model has loaded (wait_served)."""
    caller = SageMakerCaller(Clients.of(aws), ep)  # once: the copy-count cache and recount span the tries
    request = InvokeRequest.of_smoke(req)

    def send() -> Reply:
        return caller.call(request)

    return wait_served(send, deadline_s=deadline_s, progress=progress, limit=limit)


JOB_WAIT_S = 45  # each status call's long-poll: under the adapter's 50 s and SageMaker's 60 s reply
JOB_DEADLINE_S = 4 * 3600  # the longest gpubox invoke --job waits for one job (opinion)


def resume_fix(jid: str) -> str:
    """The line that fetches job `jid` later."""
    return (
        f'run the same gpubox invoke --job with --data \'{{"id": "{jid}"}}\' (the id alone) in place of the body to '
        "fetch it once it is done (SageMaker and over [eks] nodes: while its copy runs and within an hour of its end); "
        "if its status says failed or job-gone, submit it again"
    )


def run_job(
    send: Callable[[dict], dict],
    body: dict,
    out: Sink,
    *,
    submitted: Callable[[str], object] = lambda _jid: None,
    held: bool = False,
    wait_s: int = JOB_WAIT_S,
    deadline_s: float = JOB_DEADLINE_S,
    now: Callable[[], float] = time.monotonic,
) -> dict:
    """`gpubox invoke --job` over the SGLang adapter's jobs protocol (sglang_adapter.adapter): submit `body` (or, when
    it has an "id" and no "prompt", resume that job), status with a `wait_s` long-poll until the job is done or failed,
    fetch every part, check their bytes against status's, write them to `out` (nothing is written unless every byte
    came) and delete the job (a failed delete is the result's warning: the copy's sweep removes it). `send` is one
    call: the request's JSON in, the reply's JSON out (SageMakerCaller.call). `submitted` hears a new job's ID as soon as the
    submit answers. `held` (SGLang on Ray Serve, research 2026-11-13): the submit is one call held open for the whole
    job, under the body's "id" or a new one, said before the call, so the job stays findable in S3 if the call drops.
    A failed job raises its error (job-failed); Ctrl-C or the deadline, once the job has an ID, raises with the line
    that fetches it later."""
    t0 = now()
    resumed = set(body) == {"id"}  # a body of just the id resumes; a named new job has its other fields
    jid = str(body.get("id") or uuid.uuid4().hex) if resumed or held else str(send({**body, "op": "submit"})["id"])
    try:  # from here an interrupt names the job: its ID is said inside, so no signal lands between the two
        if not resumed:
            submitted(jid)
        if held and not resumed:
            st = send({**body, "op": "submit", "id": jid})
        else:
            st = send({"op": "status", "id": jid, "wait": wait_s})
        while st["status"] == "running":
            if now() - t0 >= deadline_s:
                raise GpuboxError(
                    "invoke",
                    "job-timeout",
                    f"job {jid} is still running after {deadline_s / 3600:g} h, "
                    "and gpubox stopped waiting; it goes on on its copy",
                    resume_fix(jid),
                )
            st = send({"op": "status", "id": jid, "wait": wait_s})
        if st["status"] == "failed":
            raise GpuboxError(
                "invoke",
                "job-failed",
                f"job {jid} failed: {str(st.get('error') or 'no reason')[:500]}",
                "gpubox logs shows why; a job out of GPU memory needs fewer frames, a lower resolution "
                "or a type with more GPU memory; a job that ran through a gpubox stop or a scale-in is lost: send it "
                "again",
            )
        data = b"".join(
            base64.b64decode(send({"op": "fetch", "id": jid, "part": i})["b64"]) for i in range(st["parts"])
        )
    except KeyboardInterrupt:
        raise GpuboxError(
            "invoke",
            "job-interrupted",
            f"gpubox stopped waiting for job {jid}; it goes on on its copy",
            resume_fix(jid),
        ) from None
    if len(data) != st["bytes"]:
        raise GpuboxError(
            "invoke",
            "job-incomplete",
            f"job {jid}'s {st['parts']} parts hold {len(data)} bytes, and its status says {st['bytes']}",
            resume_fix(jid),
        )
    out.write(data)
    result = {
        "id": jid,
        "status": "done",
        "bytes": len(data),
        "output": str(out.path),
        "media_type": st["media_type"],
        "job_s": round(now() - t0, 1),
    }
    try:
        send({"op": "delete", "id": jid})
    except GpuboxError as e:  # the result is written; the copy's sweep removes the job within KEEP_S
        result["warnings"] = [
            {
                "code": "job-not-deleted",
                "message": f"job {jid} is written to {out.path}, and deleting "
                f"it on its copy failed ({e.code}); its copy removes it within an hour",
            }
        ]
    return result

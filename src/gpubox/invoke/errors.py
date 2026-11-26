"""An engine's answer as a gpubox error (classify): still loading, failed to load, still starting, no copies, a
job refused, or the app's own error."""

from __future__ import annotations

import json
import re

from gpubox.errors import GpuboxError
from gpubox.invoke import STREAM_S
from gpubox.targets.aws_session import scrub
from gpubox.targets.sagemaker.aws import MIN_BOOTSTRAP

LOADING = re.compile(r'"error"\s*:\s*"loading"')
# The app's load raised, so it will never load: the skeleton's {"error": "load-failed", "detail"} (Task 2), or the
# contract runtime's in its route family's shape, TEI's {"error", "error_type"} or OpenAI's {"error": {"message",
# "code"}} (Task 14). Its detail is the skeleton's "detail", else the runtime's message without its own prefix.
LOAD_FAILED = re.compile(r'"(?:error|code|error_type)"\s*:\s*"load-failed"')
DETAIL = re.compile(r'"detail"\s*:\s*"((?:[^"\\]|\\.)*)"')
MESSAGE = re.compile(r'"(?:message|error)"\s*:\s*"((?:[^"\\]|\\.)*)"')
LOAD_PREFIX = "the model failed to load: "
# What a Ray copy answers while its constructor still loads (Task 14; R67): a request routed to it waits in Serve's
# queue, then SageMaker gives up after 60 s with its own container timeout (424, OriginalStatusCode 0: spike R2 (iv),
# docs/spikes/te/r.json r2.start_errors), or, with RAYSERVE_BACKEND_TIMEOUT=58 (R68, rendered by Task 15), the Ray
# adapter answers its 504 {"error": "Request timeout"} first (r2.backend_58.start_errors). Both texts are those
# records'; a request that runs past 60 s gets the same answers (r2.slow_70s; spike V's vLLM generations, v.json
# a.timeout_storm). On an endpoint whose engine is known it is the caller's `timeout` (classify), never restored as a
# container's reply (restore); the smoke waits on it only for a Ray copy (StillStartingError). Never widened to every
# 5xx: a crashed app would look like a loading one for the smoke's 30 minutes.
STILL_STARTING = re.compile(
    r'\\?"error\\?"\s*:\s*\\?"Request timeout\\?"\s*\}|timed out while waiting for a response from container'
)
NO_CAPACITY = "has no capacity"
# What `timeout` tells a caller whose buffered call ran past SageMaker's 60 s: a long generation can stream instead.
TIMEOUT_FIX = (
    f'retry; a long generation on a vLLM route can stream instead ("stream": true: a stream may run {STREAM_S} s)'
)


class StillStartingError(GpuboxError):
    """STILL_STARTING on an endpoint whose engine is known: the caller's `timeout` (504 through the shared tables),
    since SageMaker gave up after 60 s. Only a Ray copy answers SageMaker's health check before its app has loaded
    (R67), so only there is it "still loading", and only there does the smoke wait on it (wait_served); a vLLM or TEI
    copy that runs 60 s over the smoke's small request is stuck, and bills while a smoke waits. `stream`: the
    answer to a streaming call, whose caller can't be told to stream instead."""

    def __init__(self, engine: str, *, stream: bool = False):
        if engine == "ray":
            cause = "the app didn't answer within 60 s: it is still loading, or the request runs longer than 60 s"
            fix = "retry in a minute; gpubox logs shows whether it is still loading"
        elif engine == "image":
            cause = "your image didn't answer within 60 s: it is still loading, or the request runs longer than 60 s"
            fix = (
                "retry in a minute; gpubox logs shows whether it is still loading. Your image's /ping should answer "
                "200 only once /invocations can answer, and while it loads /invocations should answer "
                '{"error": "loading"}'
            )
        elif stream:
            cause = "the engine sent no part of the stream within 60 s, SageMaker's limit for its first part"
            fix = "retry; a long queue or prefill holds the first part back (gpubox logs shows why)"
        else:
            cause = "the engine didn't answer within 60 s, SageMaker's limit for a buffered call"
            fix = TIMEOUT_FIX if engine == "vllm" else "retry with fewer inputs per request; gpubox logs shows why"
        super().__init__("invoke", "timeout", cause, fix)
        self.engine = engine


def no_capacity_error(desired: int) -> GpuboxError:
    """No copy to serve: waking while copies are wanted, else zero copies (a start needs consent). Also what a
    no-capacity answer means whatever CurrentCopyCount says (it lags: M3)."""
    if desired > 0:
        return GpuboxError(
            "invoke",
            "waking",
            "the deployment is waking up from zero copies",
            "wait a few minutes; follow it with gpubox status",
        )
    return GpuboxError(
        "invoke", "zero-copies", "the deployment is scaled to zero copies", "run `gpubox start` (needs consent)"
    )


# The SGLang adapter's refusals (sglang_adapter.adapter.Refused) inside a ModelError, by their code
JOB_FIXES = {
    "busy": "wait until a job ends (its status says done or failed), then submit again",
    "job-gone": "submit it again: its copy restarted, or it was deleted, or it ended over an hour ago",
    "not-done": "wait until its status says done",
    "bad-request": "fix the body as the message says, then send it again",
}
JOB_REFUSED = re.compile(r'"error"\s*:\s*"(' + "|".join(JOB_FIXES) + ')"')


# SageMaker's closing sentence on a ModelError, which scrub leaves as two placeholders
AWS_LOG_SENTENCE = re.compile(r"\.?\s*See <url> in account <account> for more information\.?\s*$")
APP_REFUSED = re.compile(r"Received client error \(4\d\d\)")  # SageMaker's words for an app's own 4xx


BODY_REFUSED = "the app refused the request body"  # the cause a 4xx from the app itself carries


def classify(status: int, code: str, message: str, *, engine: str = "", stream: bool = False) -> GpuboxError:
    """SageMaker's answer as a gpubox error. `engine` (the endpoint's, Endpoint.engine) decides the still-starting
    answer: StillStartingError when it is known, else the ModelError it was before Task 14."""
    if LOAD_FAILED.search(message):
        # From the raw text: scrub would eat a closing quote after a URL.
        found = DETAIL.search(message) or MESSAGE.search(message)
        detail = message
        if found:
            try:
                detail = json.loads(f'"{found[1]}"')  # the regex matched JSON-escaped text: \n, \" and so on
            except ValueError:
                detail = found[1]
        return GpuboxError(
            "model-load",
            "load-failed",
            f"the model failed to load: {scrub(detail.removeprefix(LOAD_PREFIX))[:500]}",
            "gpubox logs shows why the model didn't load; fix the app or the model, then deploy again",
        )
    message = scrub(message)  # SageMaker's messages carry ARNs, URLs, names and account IDs; causes never do (spec 6)
    if LOADING.search(message):
        return GpuboxError("invoke", "model-loading", "the model is still loading", "retry in a minute")
    if engine and code == "ModelError" and STILL_STARTING.search(message):
        return StillStartingError(engine, stream=stream)
    if status == 400 and NO_CAPACITY in message:
        return GpuboxError(
            "invoke", "zero-copies", "the deployment has no copies", "run `gpubox start` (needs consent)"
        )
    if code == "ModelError" and engine == "sglang" and (job := JOB_REFUSED.search(message)):
        return GpuboxError("invoke", job[1], f"the copy refused it: {message[:500]}", JOB_FIXES[job[1]])
    if code == "ModelError":
        message = AWS_LOG_SENTENCE.sub("", message)
        # 424 is SageMaker's own status for any container error: the app's is in the message
        if APP_REFUSED.search(message) or (400 <= status < 500 and status != 424):
            return GpuboxError(
                "invoke",
                "ModelError",
                f"{BODY_REFUSED}: {message[:500]}",
                "fix the body as the message says, then send it again",
            )
        return GpuboxError(
            "invoke", "ModelError", f"the app returned an error: {message[:500]}", "check the app's logs: gpubox logs"
        )
    if stream and code in {"AccessDeniedException", "AccessDenied"}:  # merge review IAM-2: invokes don't check (R9)
        return GpuboxError(
            "invoke",
            code,
            message[:500] or code,
            f"the gpubox stack may be older than bootstrap {MIN_BOOTSTRAP}, which first grants streams: gpubox doctor "
            "checks it, and an admin updates it (gpubox bootstrap print)",
        )
    return GpuboxError(
        "invoke", code or f"http-{status}", message[:500] or f"HTTP {status}", "check gpubox status and gpubox logs"
    )

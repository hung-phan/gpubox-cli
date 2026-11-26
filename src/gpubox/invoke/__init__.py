"""Private invocation: `gpubox invoke`, the smoke request and the UI proxy (spec section 6).

What every target's call shares lives here, free of botocore: the payload cap and which bodies are JSON (and so must
parse as JSON before the call). `invoke.sagemaker` holds the SageMaker calls.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gpubox.errors import GpuboxError

MAX_BODY = 6_291_456  # InvokeEndpoint's payload cap; the proxy and gpubox invoke hold every body to it
JSON_TYPE = re.compile(r"application/(?:[\w.-]+\+)?json")
PROXY_CALLS = 32  # concurrent non-streaming calls per deployment through gpubox ui's /r/ (then 429)
PROXY_STREAMS = 16  # concurrent streams per deployment through /r/ (then 429)
# Concurrent streams through /r/ across every deployment (then 429): half of gpubox ui's 128 worker threads, since a
# stream holds one while it waits for its next part, so streams never take the threads calls and the UI need
PROXY_STREAMS_TOTAL = 64
# Concurrent non-streaming calls through /r/ across every deployment (then 429; final review PU-2): a call holds a
# worker thread for up to RUNTIME's 70 s read (a Bedrock call, bedrock.READ_S), so calls and streams together leave
# 16 of the 128 threads to the page
PROXY_CALLS_TOTAL = 48
# Jobs gpubox ui's page runs (a video or image job holds one thread for hours, apart from the 128 worker threads), per
# deployment and across every deployment (then 429); the page keeps as many results (ui.jobs.JobRuns)
PROXY_JOBS = 4
PROXY_JOBS_TOTAL = 8
# How long a stream may wait for a part (its first one waits behind a queue and a prefill), and SageMaker's own limit
# on a stream's life: "60 seconds for regular responses and 8 min for streaming responses. This value can't be
# adjusted." (AWS Marketplace ML service restrictions and limits; the SageMaker inference options page says the same)
STREAM_S = 480
# The one table of the HTTP status each gpubox error answers with, and the one of the Retry-After it carries, for the
# UI's invoke route and the /r/ proxy alike (R42; here, free of botocore, so gpubox ui imports it without loading
# boto3). Any other code: 403 for a preflight error, else 502.
INVOKE_STATUS = {
    "zero-copies": 409,
    "waking": 503,
    "model-loading": 503,
    "body-too-large": 413,
    "bad-body": 422,
    "bad-request": 400,
    "no-jobs": 400,
    "unknown-deployment": 404,
    "not-deployed": 404,
    "unknown-route": 404,
    "unpinned": 409,
    "identity-mismatch": 409,  # a kube context moved to another cluster (EKS)
    "port-forward-failed": 502,
    "cluster-unreachable": 502,
    "bad-config": 409,
    "no-snippets": 501,
    "target-unavailable": 503,
    "timeout": 504,
    "ThrottlingException": 429,
    "ServiceUnavailable": 503,
    "ModelNotReadyException": 503,
}
RETRY_AFTER = {
    "waking": "30",
    "model-loading": "20",
    "ServiceUnavailable": "30",
    "ModelNotReadyException": "30",
    "ThrottlingException": "5",
}


def status_of(e: GpuboxError) -> tuple[int, dict[str, str] | None]:
    """A gpubox error's HTTP status and Retry-After header, for the page's invoke route and /r/ alike (R42)."""
    headers = {"retry-after": RETRY_AFTER[e.code]} if e.code in RETRY_AFTER else None
    return INVOKE_STATUS.get(e.code, 403 if e.cls == "preflight" else 502), headers


def is_json(content_type: str) -> bool:
    """application/json or a +json type: the bodies that must parse as JSON."""
    return bool(JSON_TYPE.fullmatch(content_type.split(";", 1)[0].strip().lower()))

"""/r/'s own answers: a refusal in the route family's error shape (serve_runtime.errors), a gpubox error by the shared
status tables (R42), and the deployment's reply passed through as it came."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from starlette.responses import JSONResponse, Response

from gpubox.escape import shown
from gpubox.invoke import RETRY_AFTER, status_of
from gpubox.serve_runtime.errors import envelope
from gpubox.ui.web import PROXIED_CSP

if TYPE_CHECKING:
    from gpubox.errors import GpuboxError
    from gpubox.invoke.reply import Reply

LOAD_FAILED = re.compile(rb'"(?:error|code|error_type)"\s*:\s*"load-failed"')
# A 503 "loading" body: no gpubox runtime answers it today (a Ray copy loads in its constructor, PU-5), so this only
# reads an own-code app's or an engine's that does
LOADING = re.compile(rb'"(?:error|code|error_type)"\s*:\s*"loading"')
# The reply's CustomAttributes, put back on /r/'s answer under the header the container set them with (a Ray app's
# gpubox-cut=max_time: final re-review RT4-A), escaped
CUSTOM_ATTRIBUTES = "x-amzn-sagemaker-custom-attributes"
LOAD_FAILED_SCAN = 65_536  # a load-failed or loading body is small: only this much of a 500 or 503 is searched
# Retrying can't help (the SDKs read x-should-retry: false; study 4.4): zero copies needs a consented start, a failed
# load a fix and a deploy, a failed inference component a look at its logs, and missing credentials a sign-in.
NO_RETRY = {"zero-copies", "load-failed", "no-credentials", "ic-failed"}


class ProxyError(Exception):
    """A refusal the proxy answers itself, in the route's error family."""

    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, dict(headers or {})


def error(
    family: str, status: int, code: str, message: str, headers: dict | None = None, request_id: str | None = None
) -> JSONResponse:
    """An answer of the proxy's own, in the route family's error shape (serve_runtime.errors). Guard adds
    cache-control: no-store and the other security headers to every answer."""
    h = {**(headers or {}), "content-security-policy": PROXIED_CSP}
    if request_id:
        h["x-request-id"] = request_id  # the OpenAI SDK exposes it as the response's request ID
    if code in NO_RETRY:
        h["x-should-retry"] = "false"
    return JSONResponse(envelope(family, status, code, message, request_id=request_id), status_code=status, headers=h)


def answer(e: GpuboxError, family: str, request_id: str | None = None) -> JSONResponse:
    """A gpubox error as an answer: the shared status and Retry-After tables (R42), the cause and fix scrubbed."""
    from gpubox.targets.aws_session import scrub  # boto3 loads on the first call, not with gpubox ui

    status, headers = status_of(e)
    message = scrub(e.cause) + (f"; {scrub(e.fix)}" if e.fix else "")
    return error(family, status, e.code, message, headers, request_id)


def passthrough(reply: Reply, request_id: str | None = None) -> Response:
    """The deployment's reply as it came: its status, bytes and Content-Type. A reply is data: opened by mistake, it
    runs nothing (the CSP). SageMaker drops the container's headers, so the two the runtime's answers need are put
    back: no retry for a failed load, and the loading 503's Retry-After (M8). SageMaker returns the container's
    CustomAttributes as their own field, which goes back under CUSTOM_ATTRIBUTES, escaped (RT4-A)."""
    headers = {"content-type": reply.content_type, "content-security-policy": PROXIED_CSP}
    if request_id:
        headers["x-request-id"] = request_id
    if reply.custom_attributes:
        headers[CUSTOM_ATTRIBUTES] = shown(reply.custom_attributes)
    if reply.status == 500 and LOAD_FAILED.search(reply.body, 0, LOAD_FAILED_SCAN):
        headers["x-should-retry"] = "false"
    if reply.status == 503 and LOADING.search(reply.body, 0, LOAD_FAILED_SCAN):
        headers["retry-after"] = RETRY_AFTER["model-loading"]
    return Response(reply.body, status_code=reply.status, headers=headers)

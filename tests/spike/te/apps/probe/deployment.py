# ruff: noqa: INP001  an app fixture deployed as a script (the bundle's root), not a package
"""Spike R's probe app (task-endpoints plan Task 4): stdlib, starlette and ray only, so the bundle has no
code/requirements.txt. Its constructor sleeps PROBE_LOAD_S seconds (the constructor-loading pattern, study 6.2).
Routes (route= in CustomAttributes): /echo describes the body and the SageMaker headers it got (multipart parsed with
the stdlib email parser), and which copy answered (`copy`, with its constructor's start and end, `load`); /slow sleeps
{"seconds": n} without blocking the event loop and counts finished and cancelled sleeps; /state returns the counts;
/big answers {"bytes": n} bytes; /fail answers {"status": n}. The constructor writes a GPUBOX-PROBE line to the log
when it starts and when it ends."""

import asyncio
import hashlib
import json
import os
import re
import sys
import time
import uuid
from email.parser import BytesParser
from email.policy import default

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

ROUTE_RE = re.compile(r"(?:^|[,;\s])route=(/[^\s,;]+)")
MARK = "GPUBOX-PROBE"


def form_fields(content_type: str, body: bytes) -> list[dict]:
    msg = BytesParser(policy=default).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode() + body)
    if not msg.is_multipart():
        return []
    return [
        {
            "name": p.get_param("name", header="content-disposition"),
            "filename": p.get_filename(),
            "type": p.get_content_type(),
            "bytes": len(p.get_payload(decode=True) or b""),
        }
        for p in msg.iter_parts()
    ]


@serve.deployment(num_replicas=1, max_ongoing_requests=8)
class Probe:
    def __init__(self):
        self.copy = uuid.uuid4().hex[:8]
        self.load = {"started": time.time()}
        seconds = float(os.environ.get("PROBE_LOAD_S", "0"))
        sys.stderr.write(f"{MARK} copy={self.copy} constructor start, sleeping {seconds} s\n")
        sys.stderr.flush()
        time.sleep(seconds)
        self.load["ready"] = time.time()
        self.slow = {"finished": 0, "cancelled": 0}
        sys.stderr.write(f"{MARK} copy={self.copy} constructor done\n")
        sys.stderr.flush()

    async def __call__(self, request: Request):
        m = ROUTE_RE.search(request.headers.get("x-amzn-sagemaker-custom-attributes", ""))
        route, body = (m.group(1) if m else "/echo"), await request.body()
        ctype = request.headers.get("content-type", "")
        if route == "/echo":
            seen = sorted(k for k in request.headers if k.lower().startswith("x-amzn-sagemaker"))
            return JSONResponse(
                {
                    "content_type": ctype,
                    "bytes": len(body),
                    "headers": seen,
                    "inference_id": request.headers.get("x-amzn-sagemaker-inference-id"),
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "fields": form_fields(ctype, body),
                    "copy": self.copy,
                    "load": self.load,
                }
            )
        if route == "/slow":
            seconds = float(json.loads(body)["seconds"])
            try:
                await asyncio.sleep(seconds)
            except asyncio.CancelledError:  # Serve cancels a request whose caller went away
                self.slow["cancelled"] += 1
                raise
            self.slow["finished"] += 1
            return JSONResponse({"slept": seconds})
        if route == "/state":
            return JSONResponse({**self.slow, "copy": self.copy})
        if route == "/big":
            return Response(b"x" * int(json.loads(body)["bytes"]), media_type="application/octet-stream")
        if route == "/fail":
            status = int(json.loads(body)["status"])
            return JSONResponse({"error": f"probe failure {status}", "error_type": "probe"}, status_code=status)
        return JSONResponse({"error": "unknown-route", "route": route}, status_code=404)


app = Probe.bind()  # pyrefly: ignore[missing-attribute]  @serve.deployment adds .bind at runtime

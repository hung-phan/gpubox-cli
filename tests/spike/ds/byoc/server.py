# ruff: noqa: INP001  copied into the image build context, not a package
"""Spike C's own-image server: stdlib only, SageMaker's contract (`serve`, 8080, GET /ping, POST /invocations).
/invocations echoes what it received; the PROBE body also lists /opt/ml/model and the process view,
and whether the container can reach anything: DNS, a route out, and the container-credentials endpoint (only the
response's keys, RoleArn, Expiration and the 4-character key prefix: never a key or token)."""

import json
import os
import socket
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = "/opt/ml/model"
PORT = int(os.environ.get("PORT", "8080"))
PROBE = b'{"probe": true}'  # the body spike C and the own-image T2 send (they import it)


def listing() -> list[dict]:
    files = sorted(p for p in Path(ROOT).rglob("*") if p.is_file())
    return [
        {"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "readable": os.access(p, os.R_OK)}
        for p in files
    ]


def attempt(fn) -> str:
    try:
        return f"ok: {fn()}"[:200]
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:200]


def credentials() -> dict:
    rel = os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
    if not rel:
        return {"relative_uri": None}
    try:
        with urllib.request.urlopen(f"http://169.254.170.2{rel}", timeout=3) as r:
            d, status = json.loads(r.read()), r.status
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    return {
        "status": status,
        "keys": sorted(d),
        "RoleArn": d.get("RoleArn"),
        "Expiration": d.get("Expiration"),
        "access_key_prefix": (d.get("AccessKeyId") or "")[:4],
    }


def network() -> dict:
    return {
        "dns_sts": attempt(lambda: socket.getaddrinfo("sts.us-east-1.amazonaws.com", 443)[0][4][0]),
        "tcp_1_1_1_1_443": attempt(lambda: socket.create_connection(("1.1.1.1", 443), timeout=3).close()),
        "credentials_endpoint": credentials(),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send(200 if self.path == "/ping" else 404, b"", "text/plain")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path != "/invocations":
            return self._send(404, b"", "text/plain")
        out = {
            "received_bytes": len(body),
            "content_type": self.headers.get("Content-Type"),
            "custom_attributes": self.headers.get("X-Amzn-SageMaker-Custom-Attributes"),
        }
        if body.startswith(PROBE):
            out |= {
                "uid": os.getuid(),
                "argv": sys.argv,
                "model_dir": listing(),
                "model_dir_writable": os.access(ROOT, os.W_OK),
                "env": {k: v for k, v in os.environ.items() if k.startswith(("GPUBOX_", "SAGEMAKER_", "SM_"))},
                "aws_env_names": sorted(k for k in os.environ if k.startswith("AWS_")),
                "network": network(),
            }
        return self._send(200, json.dumps(out).encode(), "application/json")

    def _send(self, code: int, data: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    print(f"byoc server: argv={sys.argv} uid={os.getuid()} port={PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()  # the container's own port

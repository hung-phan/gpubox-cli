# ruff: noqa: INP001  an app bundle deployed as files, not a package
"""Spike B's app: M1a's GLiNER2 template (src/gpubox/templates/apps/gliner2/deployment.py) unchanged for
`route=/predict`, plus a spike-only `route=/probe` that reports, from inside the Serve replica, where the vendored
packages were imported from, PYTHONPATH and sys.path, the `.pth` and exec-bit probes, the env count, and whether the
container has credentials, DNS or any network. The bundle has no code/requirements.txt in variant 1 (vendored tree on
PYTHONPATH); variant 2 adds a generated offline one.
"""

import os
import threading

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "fastino/gliner2-base-v1")
REVISION = os.environ.get("GPUBOX_REVISION", "main")
ROUTES = ("/predict", "/probe")
DEPS = "/opt/ml/additional-model-data-sources/deps"


def _route(custom_attributes: str) -> str:
    parts = dict(p.strip().split("=", 1) for p in custom_attributes.split(";") if "=" in p)
    return parts.get("route", "") or "/predict"


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class Gliner2:
    def __init__(self):
        self.model = None
        self.error: str | None = None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from gliner2 import GLiNER2

            path = WEIGHTS
            if not path:
                from huggingface_hub import snapshot_download

                path = snapshot_download(MODEL_ID, revision=REVISION)
            self.model = GLiNER2.from_pretrained(path)
        except Exception as e:  # surfaced through the load-failed body
            self.error = repr(e)

    async def __call__(self, request: Request):
        route = _route(request.headers.get("x-amzn-sagemaker-custom-attributes", ""))
        if route not in ROUTES:
            return JSONResponse({"error": "unknown-route", "route": route}, status_code=404)
        if route == "/probe":
            return JSONResponse(_probe())
        if self.model is None:
            if self.error is not None:  # it will never load: say so, so nobody waits for it
                return JSONResponse({"error": "load-failed", "detail": self.error}, status_code=500)
            return JSONResponse({"error": "loading"}, status_code=503)
        body = await request.json()
        out = self.model.extract_entities(body["text"], body["labels"], include_confidence=True, include_spans=True)
        entities = [
            {"label": label, "text": e["text"], "start": e["start"], "end": e["end"], "score": e.get("confidence")}
            for label, items in out["entities"].items()
            for e in items
        ]
        threshold = body.get("threshold")
        if threshold is not None:
            entities = [e for e in entities if (e["score"] or 0) >= float(threshold)]
        return JSONResponse({"entities": entities})


def _try(fn) -> str:
    try:
        return f"ok: {fn()}"[:300]
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:300]


def _probe() -> dict:
    """Spike-only: what the replica sees. Never returns credential values, only whether any were obtainable."""
    import importlib
    import importlib.metadata
    import socket
    import subprocess
    import sys
    import urllib.request
    from pathlib import Path

    def where(name: str) -> dict:
        try:
            mod = importlib.import_module(name)
            return {"file": getattr(mod, "__file__", None), "version": importlib.metadata.version(name)}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"[:200]}

    def mode(path: str) -> dict:
        p = Path(path)
        if not p.exists():
            return {"exists": False}
        return {"exists": True, "mode": oct(p.stat().st_mode & 0o777), "x_ok": os.access(p, os.X_OK)}

    def creds() -> str:
        import boto3

        c = boto3.Session().get_credentials()
        return "none" if c is None else f"found via {c.method}"

    def ecs_creds() -> str:
        rel = os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
        if not rel:
            return "no AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"
        with urllib.request.urlopen(f"http://169.254.170.2{rel}", timeout=3) as r:
            return f"HTTP {r.status}"

    def imds() -> str:
        with urllib.request.urlopen("http://169.254.169.254/latest/meta-data/", timeout=3) as r:
            return f"HTTP {r.status}"

    exec_probe = Path(DEPS) / "gpubox_exec_probe.sh"

    def run_exec_probe() -> str:
        return subprocess.run([str(exec_probe)], capture_output=True, text=True, timeout=10, check=True).stdout.strip()

    deps = Path(DEPS)
    return {
        "pythonpath": os.environ.get("PYTHONPATH"),
        "sys_path": sys.path[:10],
        "modules": {n: where(n) for n in ("gliner2", "peft", "accelerate", "psutil", "torch", "transformers")},
        "deps_mount": sorted(p.name for p in deps.iterdir()) if deps.is_dir() else None,
        "pth_probe_env": os.environ.get("GPUBOX_PTH_PROBE"),
        "pth_files_in_deps": sorted(p.name for p in deps.glob("*.pth")) if deps.is_dir() else None,
        "exec_bits": {
            "gpubox_exec_probe.sh": mode(str(exec_probe)),
            "psutil/_psutil_linux.abi3.so": mode(f"{DEPS}/psutil/_psutil_linux.abi3.so"),
            "bin/accelerate": mode(f"{DEPS}/bin/accelerate"),
        },
        "exec_run": _try(run_exec_probe),
        "env_count": {
            "GPUBOX_ENV_N": len([k for k in os.environ if k.startswith("GPUBOX_ENV_")]),
            "GPUBOX_total": len([k for k in os.environ if k.startswith("GPUBOX_")]),
        },
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "aws_env_names": sorted(k for k in os.environ if k.startswith("AWS_")),
        "credentials_chain": _try(creds),
        "ecs_credentials_endpoint": _try(ecs_creds),
        "imds": _try(imds),
        "dns": {
            h: _try(lambda h=h: socket.getaddrinfo(h, 443)[0][4][0])
            for h in ("pypi.org", "sts.us-east-1.amazonaws.com")
        },
        "tcp_1_1_1_1_443": _try(lambda: socket.create_connection(("1.1.1.1", 443), timeout=3).close()),
        "uid": os.getuid(),
        "model_dir_writable": os.access("/opt/ml/model", os.W_OK),
        "requirements_txt_present": Path("/opt/ml/model/code/requirements.txt").exists(),
    }


app = Gliner2.bind()  # pyrefly: ignore[missing-attribute]  ray's @serve.deployment adds .bind at runtime

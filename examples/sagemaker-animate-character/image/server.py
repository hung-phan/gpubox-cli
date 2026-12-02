# ruff: noqa: INP001  copied into the image build context, not a package
"""Wan-Animate-2 behind SageMaker's container contract (`serve`, port 8080, GET /ping, POST /invocations), with
gpubox's long-job protocol for work that outlasts a reply (submit, status, fetch, delete).

The design follows the model's own launcher. `build_object_from_config_file` spawns one worker process per visible GPU,
each loads its shard of the ~50 GB of weights, and the workers then wait on queues. So the load happens once at
container start and every later call is a queue round trip. That load reads tens of gigabytes, which is far longer than
a health check allows, so the HTTP server starts first and answers /ping at once; /invocations reports `loading` until
the workers are up. One job runs at a time, because the queues are the model's only entry.
"""

import base64
import json
import os
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WAN_ROOT = Path(os.environ.get("WAN_ROOT", "/opt/wan"))
ASSETS = Path(os.environ.get("ASSETS", "/opt/animate/assets"))
WEIGHTS = Path(os.environ.get("GPUBOX_WEIGHTS") or "/opt/ml/model")
JOBS = Path("/tmp/animate-jobs")  # noqa: S108  the container's own writable scratch
PART = 3 * 1024 * 1024  # a part's bytes before base64, so each reply stays well under SageMaker's 6 MB
CONFIG = "wan_animate_2_distillation.yaml"  # 10 steps instead of 20: the distilled checkpoint needs no guidance

STATE: dict = {"ready": False, "error": None, "loaded_s": None}
JOBLOCK = threading.Lock()
RUNNING: dict[str, dict] = {}


def config_file() -> Path:
    """The model's own config, with its relative checkpoint paths pointed at the staged weights."""
    text = (WAN_ROOT / "infer" / CONFIG).read_text(encoding="utf-8")
    out = Path("/tmp/animate.yaml")  # noqa: S108
    out.write_text(text.replace("../ckpts/", f"{WEIGHTS}/"), encoding="utf-8")
    return out


def load() -> None:
    import torch
    from core import build_object_from_config_file

    # The launcher spawns one process per visible GPU. With none it spawns none, reports itself ready, and then every
    # job waits forever on a queue nobody reads, so say what is wrong instead.
    if torch.cuda.device_count() == 0:
        raise RuntimeError("no GPU here: name a GPU instance_type in gpubox.toml")
    t0 = time.time()
    STATE["pipeline"] = build_object_from_config_file(str(config_file()))
    STATE["loaded_s"] = round(time.time() - t0, 1)
    STATE["ready"] = True
    print(f"animate: workers ready in {STATE['loaded_s']}s", flush=True)


def reference(body: dict, into: Path) -> Path:
    """The reference image: a name of one that travels in the image, or an inline base64 PNG."""
    inline = body.get("reference_base64")
    if inline:
        path = into / "reference.png"
        path.write_bytes(base64.b64decode(inline, validate=True))
        return path
    name = body.get("reference", "kitten")
    path = ASSETS / f"{name}.png"
    if not path.is_file():
        raise ValueError(f"no reference {name!r} in the image: {sorted(p.stem for p in ASSETS.glob('*.png'))}")
    return path


def generate(job: str, body: dict) -> None:
    out = JOBS / job
    out.mkdir(parents=True, exist_ok=True)
    try:
        refer = reference(body, out)
        video = ASSETS / f"{body.get('template', 'template')}.mp4"
        t0 = time.time()
        result = STATE["pipeline"](
            refer_img_path=str(refer),
            tpl_video_path=str(video),
            output_path=str(out),
            width=int(body.get("width", 640)),
            height=int(body.get("height", 800)),
            fps=int(body.get("fps", 16)),
            seed=int(body.get("seed", -1)),
            clip_len=int(body.get("clip_len", 37)),
            sample_guide_scale=float(body.get("guide_scale", 1.0)),
            step=int(body.get("steps", 10)),
            prompt=body.get("prompt") or ["静态背景"],
            prompt_ref=body.get("prompt_ref") or ["视频中的人在做动作，背景静止"],
        )
        mp4 = found(result, out)
        RUNNING[job] |= {
            "state": "done",
            "took_s": round(time.time() - t0, 1),
            "file": str(mp4),
            "bytes": mp4.stat().st_size,
            "parts": -(-mp4.stat().st_size // PART),
            "result": str(result),
        }
    except Exception as e:
        RUNNING[job] |= {
            "state": "failed",
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-2000:],
        }
        print(f"animate: job {job} failed\n{traceback.format_exc()}", flush=True)


def found(result: object, out: Path) -> Path:
    """The mp4 the pipeline wrote. A worker that raises puts its own message on the queue in the place of a path, and
    a long message is not a filename, so read what the pipeline returned before treating it as one."""
    if isinstance(result, str) and len(result) < 1024 and "\n" not in result and Path(result).is_file():
        return Path(result)
    files = sorted(out.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
    if files:
        return files[-1]
    raise RuntimeError(f"the pipeline wrote no mp4 under {out}, and returned: {str(result)[:1500]}")


def submit(body: dict) -> tuple[int, dict]:
    with JOBLOCK:
        if any(j["state"] == "running" for j in RUNNING.values()):
            return 429, {"error": "a job is already running: one at a time"}
        job = uuid.uuid4().hex[:12]
        RUNNING[job] = {"state": "running", "started": time.time()}
    threading.Thread(target=generate, args=(job, body), daemon=True).start()
    return 200, {"id": job, "state": "running"}


def status(body: dict) -> tuple[int, dict]:
    job = RUNNING.get(body.get("id", ""))
    if job is None:
        return 404, {"error": "no such job"}
    deadline = time.time() + min(float(body.get("wait", 0)), 50)
    while job["state"] == "running" and time.time() < deadline:
        time.sleep(1)
    return 200, {k: v for k, v in job.items() if k != "file"} | {"id": body["id"]}


def fetch(body: dict) -> tuple[int, dict]:
    job = RUNNING.get(body.get("id", ""))
    if job is None:
        return 404, {"error": "no such job"}
    if job["state"] != "done":
        return 409, {"error": f"the job is {job['state']}"}
    part = int(body.get("part", 0))
    if not 0 <= part < job["parts"]:
        return 404, {"error": f"part {part} of {job['parts']}"}
    with Path(job["file"]).open("rb") as f:
        f.seek(part * PART)
        chunk = f.read(PART)
    return 200, {"id": body["id"], "part": part, "parts": job["parts"], "base64": base64.b64encode(chunk).decode()}


def delete(body: dict) -> tuple[int, dict]:
    job = RUNNING.pop(body.get("id", ""), None)
    if job is None:
        return 404, {"error": "no such job"}
    for p in sorted((JOBS / body["id"]).rglob("*"), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()
    return 200, {"id": body["id"], "deleted": True}


def ready(body: dict) -> tuple[int, dict]:
    """Answers 2xx and starts nothing, so the deploy smoke can use it as its example body."""
    return 200, {"ready": True, "loaded_s": STATE["loaded_s"], "jobs": len(RUNNING)}


OPS = {"ready": ready, "submit": submit, "status": status, "fetch": fetch, "delete": delete}


def invocation(body: dict) -> tuple[int, dict]:
    if not STATE["ready"]:
        # 503, not 200: gpubox reads `{"error": "loading"}` only out of a failed reply, so a 200 here would pass the
        # deploy's smoke and report the deployment ready while the weights are still loading.
        return 503, {"error": "loading", "detail": STATE["error"]}
    op = body.get("op", "ready")
    if op not in OPS:
        return 400, {"error": f"unknown op {op!r}", "ops": sorted(OPS)}
    return OPS[op](body)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/ping":  # 200 from the start: the load takes far longer than a health check waits
            return self._send(200, {"ready": STATE["ready"]})
        return self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path != "/invocations":
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(raw or b"{}")
        except ValueError as e:
            return self._send(400, {"error": f"the body is not JSON: {e}"})
        if not isinstance(body, dict):
            return self._send(400, {"error": "the body must be a JSON object"})
        try:
            code, out = invocation(body)
        except Exception as e:
            code, out = 500, {"error": f"{type(e).__name__}: {e}"}
        return self._send(code, out)

    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        print(f"animate: {fmt % args}", flush=True)


if __name__ == "__main__":
    JOBS.mkdir(parents=True, exist_ok=True)
    http = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)  # noqa: S104  the container's own port, as SageMaker needs
    threading.Thread(target=http.serve_forever, daemon=True).start()
    print(f"animate: serving on 8080, weights {WEIGHTS}", flush=True)
    try:
        load()  # the main thread: the model spawns one process per GPU
    except Exception as e:
        STATE["error"] = f"{type(e).__name__}: {e}"
        print(f"animate: load failed\n{traceback.format_exc()}", flush=True)
    while True:
        time.sleep(3600)

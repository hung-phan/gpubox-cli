"""The GPU run's driver (plan Task 3 fix round 1, the human's run of 2026-10-24): a SageMaker training job's entrypoint
in the pinned SGLang DLC (its Python 3.12; the standard library and Pillow only). It starts the DLC's own `serve` with
gpubox's adapter bundle and the env gpubox renders, under coverage as the container tier does, drives the jobs
protocol on 127.0.0.1 against real SGLang on the job's GPU, sends the adapter SIGTERM, and leaves in /opt/ml/model
(the job's model.tar.gz) the coverage data, results.json and the adapter's log. It always exits 0, so the artifacts
upload; tests/integration/aws/test_t2_sglang_gpu.py judges results.json."""

import base64
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

CODE, MODEL, OUT = Path("/opt/ml/input/data/code"), Path("/opt/ml/input/data/model"), Path("/opt/ml/model")
# The job's own /tmp: ROOT/gpubox_sglang is pyproject's [tool.coverage.paths] entry for this run
ROOT, COV, LOG = Path("/tmp/gpubox-code"), Path("/tmp/gpubox-cov"), Path("/tmp/adapter.log")  # noqa: S108
RC = f"""[run]
source = {ROOT}/gpubox_sglang
data_file = {COV}/out/aws-sglang-gpu.coverage
branch = true
parallel = true
sigterm = true
"""
# The env gpubox's render gives this copy (planners.engine_render, which the test writes as env.json), with the job's
# weights path, the coverage start (as the container tier) and the 127.0.0.1 bind every test uses (ruling I10) on top
TEST_ENV = {
    "GPUBOX_SGLANG_BIND": "127.0.0.1",
    "GPUBOX_WEIGHTS": str(MODEL),
    "PYTHONPATH": f"{ROOT}:{COV}/site",
    "COVERAGE_PROCESS_START": f"{COV}/coveragerc",
}


def env() -> dict[str, str]:
    return {**os.environ, **json.loads((CODE / "env.json").read_text(encoding="utf-8")), **TEST_ENV}


# SGLang's own CI request for this model (multimodal_gen/test/single_test_file/test_encoder_fold_srt_2_gpu.py)
IMAGE = {
    "op": "submit",
    "prompt": "a red cube",
    "size": "64x64",
    "num_inference_steps": 2,
    "seed": 0,
    "guidance_scale": 1.0,
}
VIDEO_PORT = 8081  # a second adapter, video, its HTTP half only, on the same SGLang
VIDEO_ONLY = (
    "from gpubox_sglang import adapter\nadapter.serve('127.0.0.1', 8081, adapter.Jobs('video')).serve_forever()"
)
results: dict = {"steps": [], "errors": []}


def call(body: dict | None, port: int = 8080, path: str = "/invocations") -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310  the adapter on 127.0.0.1
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read() or b"{}")


def step(name: str, body: dict | None, port: int = 8080, path: str = "/invocations") -> dict:
    """One call, recorded under `name`: its reply, with its HTTP status as "http"."""
    status, doc = call(body, port, path)
    shown = {k: (v if k != "b64" else len(v)) for k, v in doc.items()}  # a part's base64: its length only
    results["steps"].append({"name": name, "http": status, "body": shown})
    return {"http": status, **doc}


def wait_for(port: int, deadline_s: float, alive) -> bool:
    end = time.monotonic() + deadline_s
    while time.monotonic() < end and alive():
        try:
            if call(None, port, "/ping")[0] == 200:
                return True
        except OSError:
            pass
        time.sleep(3)
    return False


def until_ended(jid: str) -> dict:
    st: dict = {}
    for _ in range(20):
        st = step(f"status {jid} wait 30", {"op": "status", "id": jid, "wait": 30})
        if st.get("status") != "running":
            break
    return st


def drive_image() -> None:
    step("ping", None, path="/ping")
    step("ping op", {})
    job = step("submit", IMAGE)
    jid = job["id"]
    step("fetch before done", {"op": "fetch", "id": jid, "part": 0})
    step("delete before done", {"op": "delete", "id": jid})
    st = until_ended(jid)
    data = b"".join(
        base64.b64decode(step(f"fetch {i}", {"op": "fetch", "id": jid, "part": i})["b64"])
        for i in range(st.get("parts", 0))
    )
    results["png"] = data[:8] == b"\x89PNG\r\n\x1a\n"
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            results["opened"] = [im.format, *im.size]
    except Exception as e:  # recorded: the test judges it
        results["opened"] = f"{type(e).__name__}: {e}"
    step("fetch out of range", {"op": "fetch", "id": jid, "part": st.get("parts", 0)})
    step("delete", {"op": "delete", "id": jid})
    step("status after delete", {"op": "status", "id": jid})
    step("task_type not the model's", {**IMAGE, "task_type": "T2V"})
    bad = step("submit SGLang refuses", {**IMAGE, "extra": {"quality": 5}})  # its request model wants text
    if "id" in bad:
        until_ended(bad["id"])
        step("delete failed", {"op": "delete", "id": bad["id"]})
    first, second = step("busy 1", {**IMAGE, "num_inference_steps": 50}), step("busy 2", IMAGE)
    step("busy 3", IMAGE)  # the cap is 2 per replica: 429 at one replica, accepted at p4d's 8 (not judged)
    for j in (first, second):
        if "id" in j:
            until_ended(j["id"])


def drive_video() -> subprocess.Popen:
    """The video adapter's SGLang paths that a text-to-image model reaches: SGLang refuses a video (no VIDEO output for
    the pipeline), and an ID it doesn't know is job-gone."""
    proc = subprocess.Popen(
        [sys.executable, "-c", VIDEO_ONLY], env=env(), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
    )
    if not wait_for(VIDEO_PORT, 120, lambda: proc.poll() is None):
        results["errors"].append("the video adapter didn't answer /ping")
        return proc
    png = base64.b64encode(Path(CODE, "image.png").read_bytes()).decode()
    step("video ping", {"op": "ping"}, VIDEO_PORT)
    step("video submit SGLang refuses", {"op": "submit", "prompt": "a red cube", "images": [png]}, VIDEO_PORT)
    step("video status unknown", {"op": "status", "id": "not-a-job"}, VIDEO_PORT)
    step("video delete unknown", {"op": "delete", "id": "not-a-job"}, VIDEO_PORT)
    return proc


def main() -> None:
    started = time.monotonic()
    for name, dest in (("bundle.tar.gz", ROOT), ("cov-site.tar.gz", COV / "site")):
        with tarfile.open(CODE / name) as tar:
            tar.extractall(dest, filter="data")
    (COV / "out").mkdir(parents=True, exist_ok=True)
    (COV / "coveragerc").write_text(RC, encoding="utf-8")
    log = LOG.open("w", encoding="utf-8")
    adapter = subprocess.Popen(["/usr/bin/serve"], env=env(), stdout=log, stderr=subprocess.STDOUT)
    video = None
    try:
        ready = wait_for(8080, 1200, lambda: adapter.poll() is None)
        results["ready_s"] = round(time.monotonic() - started, 1)
        if ready:
            drive_image()
            video = drive_video()
        else:
            results["errors"].append(f"the adapter wasn't ready (exit {adapter.poll()})")
    except Exception:  # recorded: the test judges it, and the artifacts still upload
        results["errors"].append(traceback.format_exc()[-3000:])
    finally:
        if video is not None:
            video.send_signal(signal.SIGTERM)  # coverage's sigterm handler saves its data
            video.wait(30)
        if adapter.poll() is None:
            adapter.send_signal(signal.SIGTERM)
            try:
                results["sigterm_exit"] = adapter.wait(60)
            except subprocess.TimeoutExpired:
                adapter.kill()
                results["sigterm_exit"] = "killed after 60 s"
        else:
            results["exit_before_sigterm"] = adapter.returncode
        log.close()
        shutil.copytree(COV / "out", OUT / "coverage", dirs_exist_ok=True)
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        results["log_tail"] = lines[-60:]
        (OUT / "adapter.log").write_text("\n".join(lines[-3000:]) + "\n", encoding="utf-8")
        (OUT / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

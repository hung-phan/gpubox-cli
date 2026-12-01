"""A job app on 127.0.0.1 for the tests of gpubox ui's job page (and any caller of invoke.jobs.JobInvoker): gpubox's
real SGLang adapter HTTP half (sglang_adapter.adapter: its routing, its op and field checks, status, fetch, parts and
its errors), with the one thing that needs a GPU, SGLang itself, replaced by a job that takes `run_s` seconds and
leaves `video` in the adapter's output folder. A prompt of "fail" makes a job that fails. `held` answers a submit as
the Ray Serve app does (sglang_jobs.Ops): held open until the job ends, then its status."""

import contextlib
import threading
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

from gpubox.invoke.errors import classify
from gpubox.invoke.jobs import JobInvoker
from gpubox.sglang_adapter import adapter

MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + bytes(range(256)) * 8


class LocalJobs(adapter.Jobs):
    """The adapter's jobs, each one done `run_s` seconds after its submit (or failed)."""

    def __init__(self, tmp: Path, run_s: float, video: bytes, *, held: bool):
        super().__init__("video", out=tmp / "out", inp=tmp / "in")
        self.run_s, self.video, self.held = run_s, video, held
        self.born: dict[str, float] = {}
        self.failing: set[str] = set()

    def loaded(self) -> dict:
        return {"pipeline": "local", "task_types": ["T2V"], "num_gpus": 0}

    def submit(self, body: dict) -> dict:
        jid = str(body.pop("id", None) or uuid.uuid4().hex)
        adapter.request(body, self.output, self.inp)  # the adapter's own checks of the body
        if body.get("prompt") == "fail":
            self.failing.add(jid)
        self.born[jid] = time.monotonic()
        with self.lock:
            self.table[jid] = {"status": "queued", "inputs": []}
        if not self.held:
            return {"id": jid, "status": "queued"}
        while (st := self.status({"id": jid}))["status"] == "running":
            time.sleep(0.05)
        return st

    def read(self, jid: str) -> tuple[dict, str]:
        if jid not in self.born:
            return adapter.status_of(None, adapter.MEDIA["video"])
        if jid in self.failing:
            job: dict = {"status": "failed", "error": {"message": "CUDA out of memory"}}
        elif time.monotonic() - self.born[jid] < self.run_s:
            job = {"status": "queued"}
        else:
            path = self.out / f"{jid}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.video)
            job = {"status": "completed", "file_path": str(path)}
        return adapter.status_of(job, adapter.MEDIA["video"])

    def delete(self, body: dict) -> dict:
        jid = adapter.job_id(body)
        self.born.pop(jid, None)
        (self.out / f"{jid}.mp4").unlink(missing_ok=True)
        return {"id": jid, "deleted": True}


@dataclass
class JobApp:
    base: str
    jobs: LocalJobs

    def send(self, op: dict) -> dict:
        """One op as the SageMaker path sends it (InvokeEndpoint to the adapter's /invocations), its error as the invoke
        error gpubox says."""
        r = httpx.post(f"{self.base}/invocations", json=op, timeout=60)
        if r.status_code != 200:
            raise classify(r.status_code, "ModelError", r.text, engine="sglang")
        return r.json()

    @contextlib.contextmanager
    def connect(self, _t: object) -> Generator[JobInvoker]:
        """What gpubox ui's JobRuns.connect gives: the job invoker of this app."""
        yield JobInvoker(self.send, self.jobs.held)


@pytest.fixture
def job_app(tmp_path):
    """Starts a job app: `start(run_s=0.0, video=MP4, held=False)` returns it, stopped after the test."""
    servers = []

    def start(run_s: float = 0.0, video: bytes = MP4, *, held: bool = False) -> JobApp:
        jobs = LocalJobs(tmp_path, run_s, video, held=held)
        httpd = adapter.serve("127.0.0.1", 0, jobs)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return JobApp(f"http://127.0.0.1:{httpd.server_address[1]}", jobs)

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()

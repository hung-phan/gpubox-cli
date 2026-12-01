"""The page's job runs: each job of a video or image generation deployment (engine sglang) runs in a thread of its own
through invoke.sagemaker.run_job over the deployment's own call path (invoke.jobs.JobInvoker, as `gpubox invoke
--job`), so a held submit on EKS (Ray Serve) and SageMaker's submit and long-polled status behave as they do there. The
server keeps each run and its result in memory, so a page that reloads resumes it by its job id; restarting gpubox ui
ends the runs it holds, as ending `gpubox invoke --job` does, and the id then resumes through the app's own status."""

from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox import terminal
from gpubox.errors import GpuboxError
from gpubox.invoke import status_of
from gpubox.invoke.jobs import JobInvoker
from gpubox.ui.web import browser_error, log_internal

if TYPE_CHECKING:
    from gpubox.invoke.deployed import InvokeTarget
    from gpubox.ui.context import Forwards, Sessions
    from gpubox.ui.limits import Limits

KEPT = 4  # finished jobs whose result the server keeps for a page that comes back (the oldest go first)


class JobRun:
    """One job as the page sees it: running, then done (its bytes, which run_job writes here as it would to
    --output's file: this is its Sink) or failed (the error as the page's routes answer it). `jid` is None until the
    submit names the job."""

    def __init__(self, dep: str, jid: str | None = None):
        self.dep, self.jid, self.t0 = dep, jid, time.monotonic()
        self.t1: float | None = None
        self.path, self.data, self.media_type = Path("the page"), b"", ""
        self.state = "running"
        self.failure: tuple[dict, int, dict | None] | None = None  # the error, its HTTP status and headers
        self.named = threading.Event()  # set once the job has its ID, or has ended without one

    def write(self, data: bytes) -> None:
        self.data = data

    def doc(self) -> dict:
        """GET .../job/<id>'s answer."""
        doc: dict[str, object] = {
            "v": 1,
            "id": self.jid,
            "status": self.state,
            "elapsed_s": round((self.t1 or time.monotonic()) - self.t0, 1),
        }
        if self.state == "done":
            doc |= {"bytes": len(self.data), "media_type": self.media_type}
        if self.failure:
            doc["error"] = self.failure[0]
        return doc


class JobRuns:
    """gpubox ui's runs, by deployment and job ID, with the sessions and forwards their calls go through. `connect`
    (a deployment's JobInvoker) is what the page's calls use; a test swaps it for a local app's."""

    def __init__(self, sessions: Sessions, forwards: Forwards):
        self.sessions, self.forwards = sessions, forwards
        self.runs: dict[tuple[str, str], JobRun] = {}
        self.lock = threading.Lock()

    def connect(self, t: InvokeTarget) -> contextlib.AbstractContextManager[JobInvoker]:
        return JobInvoker.connect(
            t,
            profile=None,
            pool=self.forwards.pool,
            session=lambda: self.sessions.get(t.deployment, t.cfg.region or "", t.account),
        )

    def get(self, dep: str, jid: str) -> JobRun | None:
        with self.lock:
            return self.runs.get((dep, jid))

    def start(self, t: InvokeTarget, body: dict, limits: Limits) -> JobRun:
        """The run of `body` (a new job, or a body of just its "id" to resume one): the one already held for that ID
        unless it failed, else a new thread in a job slot (ProxyError 429 when full)."""
        resumed = set(body) == {"id"}
        run = JobRun(t.deployment, str(body["id"]) if resumed else None)
        with self.lock:
            if resumed and (old := self.runs.get((run.dep, str(run.jid)))) is not None and old.state != "failed":
                return old
            slot = contextlib.ExitStack()
            slot.enter_context(limits.enter(t.deployment, "job"))  # ProxyError 429 when full
            if resumed:
                self._add(run)
                run.named.set()
        threading.Thread(target=self._work, args=(run, t, body, slot), daemon=True).start()
        return run

    def _add(self, run: JobRun) -> None:
        """Registered under its ID (the lock is held)."""
        self.runs[run.dep, str(run.jid)] = run
        self._trim()

    def _trim(self) -> None:
        """The oldest finished runs beyond KEPT dropped (the lock is held)."""
        finished = sorted((r for r in self.runs.values() if r.t1), key=lambda r: r.t1 or 0.0)
        for old in finished[:-KEPT]:
            del self.runs[old.dep, str(old.jid)]

    def _named(self, run: JobRun, jid: str) -> None:
        run.jid = jid
        with self.lock:
            self._add(run)
        run.named.set()

    def _work(self, run: JobRun, t: InvokeTarget, body: dict, slot: contextlib.ExitStack) -> None:
        from gpubox.invoke.sagemaker import run_job

        failure: tuple[dict, int, dict | None] | None = None
        try:
            with slot, self.connect(t) as invoker:
                result = run_job(
                    invoker.send, body, run, submitted=lambda jid: self._named(run, jid), held=invoker.held
                )
            run.media_type = result["media_type"]
        except GpuboxError as e:
            if e.cls == "preflight":  # the session itself failed (expired, revoked): a fresh one next time
                self.sessions.drop(run.dep)
            failure = (browser_error(e), *status_of(e))
        except Exception as e:  # a bug: its traceback goes to gpubox ui's terminal, under its ID
            log_internal(e)
            failure = (terminal.internal(e)[1], 500, None)
        run.failure, run.t1 = failure, time.monotonic()
        run.state = "failed" if failure else "done"
        with self.lock:
            self._trim()
        run.named.set()  # a job that ended before it had an ID: the POST waiting for one answers its error

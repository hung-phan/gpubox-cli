"""The page's job routes: a video or image generation deployment (engine sglang) takes jobs, not one reply, so the page
submits one (POST /api/d/<id>/job), polls it (GET .../job/<job id>) and fetches the bytes when it is done (GET
.../result). The runs are ui.job_runs'; a page that reloads resumes a job by its id (a POST of just {"id": ...})."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from gpubox.errors import GpuboxError
from gpubox.invoke import MAX_BODY
from gpubox.invoke.jobs import job_doc, require_jobs
from gpubox.ui.answers import ProxyError
from gpubox.ui.playground import invoke_target
from gpubox.ui.web import PROXIED_CSP, browser_error, deny, internal, invoke_error, read_capped

if TYPE_CHECKING:
    from gpubox.ui.context import UiContext
    from gpubox.ui.job_runs import JobRun


@dataclass(frozen=True)
class JobRoutes:
    """The page's job routes, on the app's runs, caps and sessions (`ctx`)."""

    ctx: UiContext

    def routes(self) -> list[Route]:
        return [
            Route("/api/d/{deployment}/job", self.submit, methods=["POST"]),
            Route("/api/d/{deployment}/job/{job}", self.status, methods=["GET"]),
            Route("/api/d/{deployment}/job/{job}/result", self.result, methods=["GET"]),
        ]

    async def submit(self, request: Request) -> Response:
        """POST /api/d/<id>/job: the job's body (a JSON object, or {"id": "<job id>"} to resume one) goes in gpubox
        invoke --job's order, all before any call: what is deployed, that it takes jobs (no-jobs), the cap, a JSON
        object, then a job slot (429 proxy-busy when full). Answers {"id", "status"} once the job has its ID (a new
        job's submit or a resume's id), or the error that ended it first (zero-copies, the app's refusal)."""
        dep = request.path_params["deployment"]
        try:
            t, _ = await run_in_threadpool(invoke_target, dep)
            require_jobs(dep, (await run_in_threadpool(t.contract)).engine)
            doc = await run_in_threadpool(job_doc, await read_capped(request, MAX_BODY))
            run = await run_in_threadpool(self.ctx.jobs.start, t, doc, self.ctx.limits)
            await run_in_threadpool(run.named.wait)
        except ProxyError as e:  # the job slots are full
            busy = browser_error(GpuboxError("invoke", e.code, e.message, ""))
            return JSONResponse({"error": busy}, status_code=e.status, headers=e.headers)
        except GpuboxError as e:
            return invoke_error(e)
        except ClientDisconnect:  # the client went away mid-upload: nobody to answer, and not a bug
            return Response(status_code=400)
        except Exception as e:
            return internal(e)
        if run.jid is None and run.failure:
            error, status, headers = run.failure
            return JSONResponse({"error": error}, status_code=status, headers=headers)
        return JSONResponse(run.doc(), status_code=202)

    def _found(self, request: Request) -> JobRun | None:
        return self.ctx.jobs.get(request.path_params["deployment"], request.path_params["job"])

    @staticmethod
    def _unknown() -> Response:
        return deny(
            404,
            "unknown-job",
            "gpubox ui holds no job by that id (it may have been dropped, or gpubox ui restarted)",
            'send {"id": "<job id>"} to resume it',
        )

    async def status(self, request: Request) -> Response:
        run = self._found(request)
        return self._unknown() if run is None else JSONResponse(run.doc())

    async def result(self, request: Request) -> Response:
        """GET .../result: the job's bytes and media type, under the reply CSP (a model's output is data)."""
        run = self._found(request)
        if run is None:
            return self._unknown()
        if run.state != "done":
            return deny(409, "not-done", f"the job is {run.state}: fetch its result once it is done", "")
        return Response(run.data, media_type=run.media_type, headers={"content-security-policy": PROXIED_CSP})

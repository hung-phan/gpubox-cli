"""gpubox invoke --job's run on an sglang deployment (JobInvoker): its job ops through the deployment's own call path,
SageMaker's InvokeEndpoint or the adapter's port-forward on EKS."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import typer

from gpubox import terminal
from gpubox.config import TargetName, UserConfig
from gpubox.errors import GpuboxError
from gpubox.escape import printable

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from gpubox.invoke.deployed import InvokeTarget
    from gpubox.invoke.output import Output
    from gpubox.targets.eks.portforward import Forwards

FILE_KINDS = ("image", "video", "audio")  # the body's `images`, `videos` and `audios` lists


def require_jobs(dep: str, engine: str | None) -> None:
    """Refused (no-jobs) unless the deployment's engine is sglang: only a video or image generation deployment takes
    jobs. `engine` is None for a target that serves none."""
    if engine != "sglang":
        raise GpuboxError(
            "invoke",
            "no-jobs",
            f"{dep} doesn't take jobs: only a video or image generation deployment (engine sglang) does",
            "drop --job",
        )


def job_doc(body: bytes) -> dict:
    """A job's body as a JSON object within the cap, and its images, videos and audios lists (`gpubox invoke --job` and
    gpubox ui's page): the app checks the rest."""
    from gpubox.invoke.request import check_body

    doc = check_body(body)
    if not isinstance(doc, dict) or not all(isinstance(doc.get(f"{k}s", []), list) for k in FILE_KINDS):
        raise GpuboxError(
            "invoke",
            "bad-body",
            "a job's body is a JSON object, and its images, videos and audios lists",
            'pass {"prompt": "..."} with any other fields, or {"id": "<job id>"} to resume one',
        )
    return doc


@dataclass(frozen=True)
class JobInvoker:
    """One job's calls (`send`: an op in, the adapter's JSON answer out)."""

    send: Callable[[dict], dict]
    held: bool = False  # SGLang on Ray Serve: the submit is held open for the job (run_job's `held`)

    @classmethod
    @contextlib.contextmanager
    def connect(
        cls,
        t: InvokeTarget,
        *,
        profile: str | None,
        pool: Callable[[], Forwards] | None = None,
        session: Callable[[], object] | None = None,
    ) -> Generator[JobInvoker, None, None]:
        """On EKS each op is a POST through loopback port-forwards kept for the whole job, ended with it: on one node to
        the Serve Service, whose submit is held open for the job (sglang.serves_jobs); over [eks] nodes to the adapter
        (a new job to a copy with a free GPU set, its later ops to the copy that holds it: sglang.tries). On SageMaker
        each op is one InvokeEndpoint through SageMakerCaller.call (zero-copies, waking and the adapter's refusals as
        the call's errors), on the operator role pinned to the deployment's account, to the main model's slot.
        `pool` and `session` are gpubox ui's kept port-forwards and operator-role session (called only where the
        target needs them): the call uses them and ends none, where the CLI makes its own."""
        if t.cfg.target == TargetName.EKS:  # its context pins it: no account
            from gpubox.targets.eks import portforward, sglang

            forwards = (
                pool() if pool else portforward.Forwards()
            )  # each op's read_call refuses first (invoke.eks.ready)
            held = sglang.serves_jobs(t.deployment)
            try:
                yield cls(sglang.job_sender(forwards, t.deployment, held=held), held)
            finally:
                if pool is None:
                    forwards.close()
            return
        from gpubox.invoke.request import InvokeRequest
        from gpubox.invoke.sagemaker import SageMakerCaller
        from gpubox.targets.sagemaker.wake import Wake

        slot = t.at(None).slot  # a [models] deployment's main model: slot 0's names
        caller = SageMakerCaller.connect(
            t.deployment,
            user=UserConfig.load(),
            region=t.cfg.region,
            account=t.account,
            profile=profile,
            engine="sglang",
            wake=Wake.of(t.deployment, slot),
            slot=slot,
            aws=session() if session else None,
        )  # AWS-only from here: a job needs a real endpoint (T2)

        def send(op: dict) -> dict:
            return json.loads(caller.call(InvokeRequest(json.dumps(op).encode(), custom_attributes="")).body)

        yield cls(send)

    def run(self, doc: dict, out: Output) -> dict:
        """run_job as gpubox invoke --job runs it (I1): a new job's ID and the line that fetches it on stderr as soon as
        the submit answers, so a run cut short (a tool's timeout, an error, even SIGKILL) leaves the job findable; and
        SIGHUP or SIGTERM end it as Ctrl-C does (job-interrupted, naming the job). Its result, for the caller to say."""
        from gpubox.invoke.sagemaker import resume_fix, run_job

        def submitted(jid: str) -> None:
            typer.echo(
                printable(f"job {jid} submitted; if this command stops before it ends, {resume_fix(jid)}"), err=True
            )

        with terminal.interrupt_on_hangup():
            return run_job(self.send, doc, out, submitted=submitted, held=self.held)

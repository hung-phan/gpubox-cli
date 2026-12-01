"""gpubox invoke --job's run (invoke.jobs.JobInvoker) as the CLI runs it, in a real process: the job's ID on stderr at
once, a signal ending it as Ctrl-C does, and a done job's file and document."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from gpubox.events import validate_doc

REPO = Path(__file__).resolve().parents[3]


# `python -c JOB_CHILD <output> <ends>`: gpubox invoke --job's loop as the CLI runs it (JobInvoker.run, then _print_job, under handle),
# its calls answered as the adapter answers them (sglang_adapter.adapter.Jobs): the job runs until a signal, or with
# <ends> "done" it is done at once, one part
JOB_CHILD = """
import sys, time
from pathlib import Path
import typer
from gpubox.cli.base import Globals, handle
from gpubox.cli.invoke import _print_job
from gpubox.invoke.jobs import JobInvoker
from gpubox.invoke.output import open_output


def send(op):
    if op["op"] == "submit":
        return {"id": "v1", "status": "queued"}
    if sys.argv[2] == "done":
        return {"status": {"id": "v1", "status": "done", "parts": 1, "bytes": 4, "media_type": "video/mp4"},
                "fetch": {"id": "v1", "part": 0, "parts": 1, "media_type": "video/mp4", "b64": "ZnR5cA=="},
                "delete": {"id": "v1", "deleted": True}}[op["op"]]
    time.sleep(0.2)
    return {"id": "v1", "status": "running"}


g = Globals(json_out=True)
try:
    with handle(g, "invoke"):
        result = JobInvoker(send).run({"prompt": "a fox"}, open_output(Path(sys.argv[1]), force=False))
        _print_job(g, "my-app-0a1b2c", result)
except typer.Exit as e:
    sys.exit(e.exit_code)
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_invoke_job_names_its_job_at_once_and_on_a_hangup(gpubox_home, tmp_path, sig):
    """Review I1: the job's ID and the line that fetches it are on stderr as soon as the submit answers (a run cut
    short any way, SIGKILL included, leaves it findable), and SIGTERM or SIGHUP end the wait as Ctrl-C (SIGINT) does:
    the job-interrupted error names the job and its resume line, and no file is written. A real signal to the real
    process."""
    import select

    out = tmp_path / "video.mp4"
    p = subprocess.Popen(
        [sys.executable, "-c", JOB_CHILD, str(out), "runs"],
        cwd=REPO,
        env={**os.environ, "HOME": str(gpubox_home)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    err_pipe = p.stderr
    assert err_pipe is not None
    try:
        assert select.select([err_pipe], [], [], 60)[0], "no line on stderr within 60 s"
        line = err_pipe.readline()
        assert line.startswith(
            "job v1 submitted; if this command stops before it ends, run the same gpubox invoke --job "
            """with --data '{"id": "v1"}'"""
        ), line
        p.send_signal(sig)
        stdout, rest = p.communicate(timeout=60)
    finally:
        p.kill()
    assert stdout, (p.returncode, rest)
    err = json.loads(stdout)["error"]
    assert p.returncode == 15 and err["code"] == "job-interrupted" and "job v1" in err["cause"], stdout
    assert """--data '{"id": "v1"}'""" in err["fix"] and not out.exists()


def test_invoke_job_writes_a_done_job_and_says_so(gpubox_home, tmp_path):
    """The same process with a job that is done at once: the file holds its bytes, stderr says what was written, and
    --json prints the invoke document with `job`."""
    out = tmp_path / "video.mp4"
    r = subprocess.run(
        [sys.executable, "-c", JOB_CHILD, str(out), "done"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(gpubox_home)},
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    assert r.returncode == 0 and out.read_bytes() == b"ftyp", r.stderr
    validate_doc("invoke", doc := json.loads(r.stdout))
    assert doc["job"]["id"] == "v1" and "wrote 4 bytes (video/mp4)" in r.stderr

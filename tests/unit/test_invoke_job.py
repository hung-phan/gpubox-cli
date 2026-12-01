"""gpubox invoke --job's loop over the SGLang adapter's jobs protocol (invoke.sagemaker.run_job, plan Task 5): pure, on
a scripted `send` that answers as the adapter does (sglang_adapter.adapter.Jobs: status, fetch, delete), and the
adapter's refusals inside SageMaker's ModelError (classify). The calls to a real endpoint are the T2's."""

import base64

import pytest

from gpubox.errors import GpuboxError
from gpubox.invoke.errors import JOB_FIXES, classify
from gpubox.invoke.output import open_output
from gpubox.invoke.sagemaker import JOB_WAIT_S, run_job
from gpubox.sglang_adapter.adapter import GONE, PART, WAIT_MAX_S

DATA = bytes(range(256)) * (9 * 2**20 // 256) + b"x"  # 9 MiB + 1: three parts
DONE = {"id": "v1", "status": "done", "parts": 3, "bytes": len(DATA), "media_type": "video/mp4", "inference_time_s": 9}
RUNNING = {"id": "v1", "status": "running"}


def part(i: int) -> dict:
    return {
        "id": "v1",
        "part": i,
        "parts": 3,
        "media_type": "video/mp4",
        "b64": base64.b64encode(DATA[i * PART : (i + 1) * PART]).decode(),
    }


class Script:
    """The adapter's replies in order (an exception is raised as the call's), and every body sent."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def __call__(self, body: dict) -> dict:
        self.sent.append(body)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def status() -> dict:
    return {"op": "status", "id": "v1", "wait": JOB_WAIT_S}


def test_run_job_drives_the_ops(tmp_path):
    send = Script(
        {"id": "v1", "status": "queued"},
        RUNNING,
        RUNNING,
        DONE,
        part(0),
        part(1),
        part(2),
        {"id": "v1", "deleted": True},
    )
    out, heard = open_output(tmp_path / "video.mp4", force=False), []
    got = run_job(send, {"prompt": "a fox in the snow", "num_frames": 25}, out, submitted=heard.append)
    assert (tmp_path / "video.mp4").read_bytes() == DATA and send.replies == [] and heard == ["v1"]
    assert send.sent == [
        {"op": "submit", "prompt": "a fox in the snow", "num_frames": 25},
        status(),
        status(),
        status(),
        *({"op": "fetch", "id": "v1", "part": i} for i in range(3)),
        {"op": "delete", "id": "v1"},
    ]
    assert got == {
        "id": "v1",
        "status": "done",
        "bytes": len(DATA),
        "output": str(tmp_path / "video.mp4"),
        "media_type": "video/mp4",
        "job_s": got["job_s"],
    }
    assert JOB_WAIT_S < WAIT_MAX_S  # the adapter's longest long-poll (50 s), under SageMaker's 60 s


def test_run_job_resumes_from_an_id(tmp_path):
    send, heard = Script(DONE, part(0), part(1), part(2), {"id": "v1", "deleted": True}), []
    run_job(send, {"id": "v1"}, open_output(tmp_path / "video.mp4", force=False), submitted=heard.append)
    assert send.sent[0] == status() and (tmp_path / "video.mp4").read_bytes() == DATA and heard == []


def test_a_failed_delete_after_the_write_is_a_warning(tmp_path):
    """Review M6: the result is on disk, so a delete that fails warns, naming the job (the copy's sweep removes it);
    the run still succeeds."""
    gone = GpuboxError("invoke", "zero-copies", "the deployment has no copies", "run `gpubox start`")
    got = run_job(
        Script(DONE, part(0), part(1), part(2), gone), {"id": "v1"}, open_output(tmp_path / "video.mp4", force=False)
    )
    assert (tmp_path / "video.mp4").read_bytes() == DATA and got["status"] == "done"
    (w,) = got["warnings"]
    assert w["code"] == "job-not-deleted" and "job v1" in w["message"] and "(zero-copies)" in w["message"]


def test_run_job_reports_a_failed_job(tmp_path):
    failed = {"id": "v1", "status": "failed", "error": "CUDA out of memory"}
    with pytest.raises(GpuboxError) as e:
        run_job(Script(failed), {"id": "v1"}, open_output(tmp_path / "video.mp4", force=False))
    assert (e.value.cls, e.value.code) == ("invoke", "job-failed")
    assert "job v1 failed: CUDA out of memory" in e.value.cause and "fewer frames" in e.value.fix
    assert list(tmp_path.iterdir()) == []  # nothing written


def test_run_job_refuses_short_parts(tmp_path):
    short = Script({**DONE, "bytes": len(DATA) + 1}, part(0), part(1), part(2))
    with pytest.raises(GpuboxError) as e:
        run_job(short, {"id": "v1"}, open_output(tmp_path / "video.mp4", force=False))
    assert e.value.code == "job-incomplete" and f"hold {len(DATA)} bytes" in e.value.cause
    assert list(tmp_path.iterdir()) == []


def test_run_job_stops_at_its_deadline(tmp_path):
    clock = iter([0.0, 4 * 3600.0])
    with pytest.raises(GpuboxError) as e:
        run_job(Script(RUNNING), {"id": "v1"}, open_output(tmp_path / "v.mp4", force=False), now=lambda: next(clock))
    assert e.value.code == "job-timeout" and "job v1 is still running after 4 h" in e.value.cause
    assert """--data '{"id": "v1"}'""" in e.value.fix


def test_ctrl_c_names_the_job_and_how_to_fetch_it(tmp_path):
    send = Script({"id": "v1", "status": "queued"}, KeyboardInterrupt())
    with pytest.raises(GpuboxError) as e:
        run_job(send, {"prompt": "x"}, open_output(tmp_path / "v.mp4", force=False))
    assert e.value.code == "job-interrupted" and "job v1" in e.value.cause
    assert """--data '{"id": "v1"}'""" in e.value.fix and list(tmp_path.iterdir()) == []
    with pytest.raises(KeyboardInterrupt):  # no ID yet: nothing to name
        run_job(Script(KeyboardInterrupt()), {"prompt": "x"}, open_output(tmp_path / "v.mp4", force=False))


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (429, "busy", "2 jobs are waiting or running: try again when one ends"),
        (404, "job-gone", GONE),
        (409, "not-done", "the job is running, and SGLang can't stop it: delete it once it ends"),
        (400, "bad-request", "extra.path looks like a path or a URL, which gpubox never passes to SGLang"),
    ],
)
def test_the_adapters_refusals_keep_their_code(status, code, message):
    """The adapter's answer (`{"error", "message"}`) arrives inside SageMaker's ModelError; on an sglang deployment it
    is the call's error, with its own fix, never "check the app's logs"."""
    said = (
        f'Received client error ({status}) from primary with message "{{"error": "{code}", "message": '
        f'"{message}"}}". See the CloudWatch log for more information.'
    )
    e = classify(424, "ModelError", said, engine="sglang")
    assert (e.cls, e.code, e.fix) == ("invoke", code, JOB_FIXES[code]) and message in e.cause
    assert classify(424, "ModelError", said, engine="vllm").code == "ModelError"
    loading = 'Received server error (503) from primary with message "{"error": "loading", "message": "x"}".'
    assert classify(424, "ModelError", loading, engine="sglang").code == "model-loading"

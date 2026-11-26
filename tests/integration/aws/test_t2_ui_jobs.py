"""T2 GPU: gpubox ui's job routes on SageMaker (src/gpubox/ui/jobs.py, ui/job_runs.py), which only EKS had proven
(tests/integration/hyperpod/test_eks_ui.py). Two small SGLang apps on one ml.p4d.24xlarge each, in turn (gpu.lock;
the type's endpoint quota is 1; every GPU test on p4d, human 2026-11-17: the account has no ml.g6.xlarge): an
image leg (a tiny random SD3, SGLang's own CI fixture, with [engine_args] model_id as a user sets it for a repo
SGLang knows by neither name nor family) and a video leg (a tiny Wan 2.1 with head dim 64, which SGLang knows by family;
the 16-wide heads of the tiny-wan2.1-t2v-debug fixture have no FlashAttention kernel, so SGLang falls back to TORCH_SDPA,
which can't run the ring attention that 8 GPUs over 2 heads need: docs/progress.md, 2026-11-17).
On p4d the image leg's plan fills the node (a replica per A100), the video leg's runs one replica over all 8.
Each leg:
1. gpubox init at the pin, then the deploy plan applied, to one copy serving (its smoke is the jobs ping).
2. The real UiServer in this process on 127.0.0.1 with its launch token (t2.proxy / t2.page): the dashboard row for
   SageMaker (playground, logs and its commands).
3. POST /api/d/<id>/job, GET .../job/<jid> polled to done, .../result: the media type, a PNG Pillow opens (or an MP4
   with ftyp), its bytes as the status says; a POST of {"id": jid} answers the same job and the same bytes.
4. Down: the receipt leaves nothing, Describe finds no endpoint, IC or config, then the reaper.

Run alone, with coverage (it ends with the verify sweep):

    GPUBOX_AWS_REGION=us-east-1 AWS_REGION=us-east-1 make coverage-rerun T=tests/integration/aws/test_t2_ui_jobs.py

Timings go to .scratch/runs/ui-jobs-sagemaker.json (git-ignored) and docs/progress.md. Cost: two ml.p4d.24xlarge
endpoints ($25.2513/h, instances.json 2026-10-31) of about 15-20 min each, about $13-17."""

import contextlib
import io
import json
import time

import pytest
from PIL import Image

from tests.harness import testenv
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_fill_node import live_of, said
from tests.integration.aws.test_t2_sglang import down, mp4_ok, png_ok

TYPE = "ml.p4d.24xlarge"
EVIDENCE = testenv.REPO / ".scratch" / "runs" / "ui-jobs-sagemaker.json"
JOB_S = 900  # a tiny model's job: seconds on an A100, minutes at most
LEGS = {
    "image": {
        "model": "yujiepan/stable-diffusion-3-tiny-random",
        "sha": "abcdbb999b2d30c35d03efdce0be981e1efac0a4",
        "fields": {"engine_args": {"model_id": "stable-diffusion-3-medium"}},
        "job": {"prompt": "a red cube", "size": "128x128", "num_inference_steps": 2, "seed": 0, "guidance_scale": 1.0},
        "media": "image/png",
    },
    "video": {
        "model": "Erland/tiny-wan2.1-vsa-t2v-14b-720p-debug",
        "sha": "5cc72d3f273343dca3f02575f85fb186ccd19017",
        "fields": {},
        "job": {"prompt": "a red cube", "size": "256x256", "num_frames": 9, "num_inference_steps": 2, "seed": 0},
        "media": "video/mp4",
    },
}
FOUND: dict = {}


def png_of_size(data: bytes, size: tuple[int, int]) -> bool:
    if not png_ok(data):
        return False
    with Image.open(io.BytesIO(data)) as im:
        return im.size == size


def until_ended(c, path: str) -> dict:
    deadline = time.monotonic() + JOB_S
    while (doc := c.get(path).json())["status"] == "running":
        assert time.monotonic() < deadline, said(doc)
        time.sleep(3)
    return doc


def run_leg(t2, approve_plan, kind: str) -> None:
    leg, admin = LEGS[kind], t2.admin  # never t2 in an assert: its repr names the account
    assert harness.REGION == "us-east-1" == admin.region_name, "this run is us-east-1 only"
    if live_of(admin, TYPE):
        pytest.skip(f"a {TYPE} endpoint is up in the region: its endpoint quota is 1")
    dep, d = t2.init_model(
        kind, leg["model"], instance_type=TYPE, revision=leg["sha"], startup_timeout_s=1800, **leg["fields"]
    )
    found = FOUND.setdefault(kind, {"model": leg["model"], "sha": leg["sha"], "job": leg["job"]})
    doc, downed = None, False
    try:
        doc = harness.plan("deploy", d)
        t0 = time.monotonic()
        harness.deploy(doc, approve_plan)
        found["deploy_s"] = round(time.monotonic() - t0, 1)
        with harness.proxy() as srv:
            c = harness.page(srv)
            # the dashboard's row
            (row,) = [r for r in c.get("/api/deployments").json()["deployments"] if r["id"] == dep]
            assert (row["target"], row["playground"], row["logs"]) == ("sagemaker", True, True), said(row)
            verbs = ("status", "logs --since 1h", "stop", "start", "down")
            assert row["commands"] == [f"gpubox {v} -d {dep}" for v in verbs], said(row["commands"])
            # the job routes
            path = f"/api/d/{dep}/job"
            t0 = time.monotonic()
            r = c.post(path, json=leg["job"], timeout=300)
            assert r.status_code == 202, said(r.text)
            jid = r.json()["id"]
            found["submit_answered_s"] = round(time.monotonic() - t0, 1)
            done = until_ended(c, f"{path}/{jid}")
            assert (done["status"], done["media_type"]) == ("done", leg["media"]), said(done)
            found["job_s"] = round(time.monotonic() - t0, 1)
            got = c.get(f"{path}/{jid}/result")
            assert got.status_code == 200 and got.headers["content-type"] == leg["media"], said(got.headers)
            ok = mp4_ok(got.content) if kind == "video" else png_of_size(got.content, (128, 128))
            assert ok and len(got.content) == done["bytes"] > 1000, said({"bytes": len(got.content), **done})
            found["bytes"] = done["bytes"]
            again = c.post(path, json={"id": jid}, timeout=300)
            assert again.status_code == 202 and again.json()["id"] == jid, said(again.text)
            assert again.json()["status"] == "done", said(again.text)
            assert c.get(f"{path}/{jid}/result").content == got.content
        found["down"] = down(t2, dep, d, doc, approve_plan)
        downed = True
    except BaseException as e:
        found["failed"] = said(repr(e))
        raise
    finally:
        if doc is not None and not downed:  # the deployment down first, whatever failed
            with contextlib.suppress(Exception):
                down(t2, dep, d, doc, approve_plan)
        left = [said(f"{i['kind']} {i['name']}") for i in t2.reap(dep)]
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE.write_text(json.dumps(FOUND, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert left == [], left
    harness.measured(f"ui {kind} job", **{k: v for k, v in found.items() if k.endswith("_s") or k == "bytes"})


@pytest.mark.aws
@pytest.mark.aws_gpu(reason=f"one {TYPE} SGLang endpoint at a time (gpu.lock; its endpoint quota is 1)")
@pytest.mark.aws_instances(2)  # one instance, and the plan's ceiling allows a surge one
def test_the_ui_runs_an_image_job_on_sagemaker(t2, approve_plan):
    run_leg(t2, approve_plan, "image")


@pytest.mark.aws
@pytest.mark.aws_gpu(reason=f"one {TYPE} SGLang endpoint at a time (gpu.lock; its endpoint quota is 1)")
@pytest.mark.aws_instances(2)
def test_the_ui_runs_a_video_job_on_sagemaker(t2, approve_plan):
    run_leg(t2, approve_plan, "video")

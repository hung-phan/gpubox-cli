"""gpubox ui over a live one-node SGLang video app on Ray Serve (test_eks_sglang_copies.py's deploy at [scale] min = max
= 1), on a p4d of the session's plain Auto Mode cluster: the real UiServer in this process on 127.0.0.1 (as
tests/integration/local/test_ui_jobs.py starts it, with its launch token), its calls through loopback port-forwards:
1. GET /api/deployments: the EKS row has the playground, logs and EKS's commands (targets/offers.py).
2. POST /api/d/<id>/job (a short, small job), GET .../job/<jid> polled to done, .../result an mp4; a POST of {"id": jid}
   answers the same job.
3. the page in headless Chromium (tests/harness/browser.py; skipped without it): Send runs a job, its video plays.
4. down. Run alone:

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_TEST_HYPERPOD_GPU=1 GPUBOX_AWS_REGION=us-east-1 \\
        AWS_REGION=us-east-1 uv run --group dev --group spike pytest -n 0 -m hyperpod \\
        tests/integration/hyperpod/test_eks_ui.py --cov --cov-fail-under=0

Timings go to .scratch/runs/eks-ui.json (git-ignored) and docs/progress.md."""

from __future__ import annotations

import json
import time

import pytest

from gpubox.ui.server import UiServer, write_redirect
from tests.harness import browser, hyperpod_frame as hf, testenv
from tests.harness.ui_client import client, post
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import _deploy, _down
from tests.integration.hyperpod.test_eks_sglang import FILES, JOB, MODEL, ON_GPU
from tests.integration.hyperpod.test_eks_sglang_copies import engines, jobs_left
from tests.integration.hyperpod.test_hp_cpu import RULES, drop_association, init, namespace, pod_identity, refresh
from tests.integration.local.test_ui_browser import JOB_PAGE

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]

EVIDENCE = testenv.REPO / ".scratch" / "runs" / "eks-ui.json"
# few steps, H3's shortest clip (4 s) at a short edge of 512 (a multiple of its 32x token grid)
SMALL = {**JOB, "num_inference_steps": 4, "extra": {**JOB["extra"], "target": {"short_edge": 512,
         "aspect_ratio": "16:9", "duration_seconds": 4}}}  # fmt: skip
JOB_S = 1800


@pytest.fixture(scope="module")
def app(auto_frame, tmp_path_factory):
    if not auto_frame.gpu:
        pytest.skip("SGLang on EKS needs a GPU node: GPUBOX_TEST_HYPERPOD_GPU=1")
    gen = namespace(auto_frame, tmp_path_factory.mktemp("eks-ui"), 8, RULES)  # one p4d
    a = next(gen)
    try:
        yield a
    finally:
        record("eks_ui", a.found, EVIDENCE)
        gen.close()


def until_ended(c, path: str) -> dict:
    deadline = time.monotonic() + JOB_S
    while (doc := c.get(path).json())["status"] == "running":
        assert time.monotonic() < deadline, doc
        time.sleep(5)
    return doc


def is_mp4(data: bytes) -> bool:
    return len(data) > 10_000 and data[4:8] == b"ftyp"


def test_the_ui_runs_a_video_job_on_ray_serve(app, tmp_path):
    refresh(app)
    top = {"model_files": FILES, "engine_args": {"model_variant": "FL2VA"}, "preset": "auto", "scale_min": 1}
    top |= {"scale_max": 1}
    d, dep = init(app, "h3ui", MODEL, "--instance-type", hf.AUTO_GPU, top=top, node_selector=ON_GPU)
    pod_identity(app, d)
    found, deployed, rec = app.found, False, {"leftovers": []}
    srv = None
    try:
        t0, deployed = time.monotonic(), True
        _deploy(app, d, dep)
        found["deploy_s"] = round(time.monotonic() - t0, 1)
        refresh(app)
        assert len(engines(app, dep)) == 1
        srv = UiServer(0).start_in_thread()
        c = client(srv)

        # 1. the dashboard's row
        rows = {r["id"]: r for r in c.get("/api/deployments").json()["deployments"]}
        row = rows[dep]
        assert (row["target"], row["playground"], row["logs"]) == ("eks", True, True), row
        verbs = ("status", "logs --since 1h", "stop", "start", "down")
        assert row["commands"] == [f"gpubox {v} -d {dep}" for v in verbs], row["commands"]

        # 2. the job routes
        path = f"/api/d/{dep}/job"
        t0 = time.monotonic()
        r = post(c, srv, path, SMALL)
        assert r.status_code == 202, r.text
        jid = r.json()["id"]
        found["submit_answered_s"] = round(time.monotonic() - t0, 1)
        done = until_ended(c, f"{path}/{jid}")
        assert (done["status"], done["media_type"]) == ("done", "video/mp4"), done
        found["job_s"] = round(time.monotonic() - t0, 1)
        got = c.get(f"{path}/{jid}/result")
        assert got.status_code == 200 and got.headers["content-type"] == "video/mp4" and is_mp4(got.content)
        assert len(got.content) == done["bytes"]
        found["bytes"] = done["bytes"]
        again = post(c, srv, path, {"id": jid})
        assert again.status_code == 202 and again.json()["id"] == jid and again.json()["status"] == "done", again.text
        assert c.get(f"{path}/{jid}/result").content == got.content

        # 3. the page in a real browser, when this machine has Chromium
        if browser.SHELL is not None:
            refresh(app)
            script = JOB_PAGE.replace("30000", str(JOB_S * 1000)).replace(
                '{prompt: "a fox in the snow"}', json.dumps(SMALL)
            )
            base = f"http://127.0.0.1:{srv.launch.port}"
            t0 = time.monotonic()
            page = browser.editor(
                write_redirect(srv.launch.url(), srv.launch.port),
                f"{base}/",
                f"{base}/d/{dep}/playground",
                tmp_path,
                script,
                timeout_s=JOB_S + 60,
            )
            shown = page["done"]
            assert page["running"]["button"] == "Running..." and page["running"]["hash"].startswith("#job="), page
            assert (shown["video"], shown["src"], shown["type"]) == (True, "blob:", "video/mp4"), shown
            assert shown["size"] > 10_000 and shown["status"].startswith("200 OK · video/mp4"), shown
            found["page"] = {"job_s": round(time.monotonic() - t0, 1), "bytes": shown["size"]}
        else:
            found["page"] = "skipped: no Chromium"
    except BaseException:
        found["failed"] = why(app, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        if srv is not None:
            srv.stop()
        if deployed:
            rec = _down(app, d, dep)
            found["down"] = {"leftovers": rec["leftovers"], "deleted": sorted(x["kind"] for x in rec["deleted"])}
            found["jobs_prefix_left"] = len(jobs_left(app, dep))
        drop_association(app, dep)
    assert rec["leftovers"] == [], rec

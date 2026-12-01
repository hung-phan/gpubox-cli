"""EKS step 1 (research 2026-11-11): SGLang diffusion over [eks] nodes = 2 p4d nodes of the session's plain Auto Mode
cluster (the `make test-cluster` frame with GPU on, so its GPU pools launch into GPUBOX_TEST_CAPACITY_RESERVATION
first), through the real CLI as the confined runner in `gpubox-test` only, with MiniMax-H3's FL2VA (text or first frame
to video with audio) pipeline on p4d.24xlarge in S3 mode (bootstrap print --eks's role): plan, deploy (its smoke checks
NCCL took EFA), two timed jobs (the first is cold: warmup is off above one node), stop, start, status, down. One node runs on Ray Serve
since 2026-11-13: test_eks_sglang_copies.py. Run alone:

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_TEST_HYPERPOD_GPU=1 GPUBOX_AWS_REGION=us-east-1 \\
        AWS_REGION=us-east-1 uv run --group dev --group spike pytest -n 0 -m hyperpod \\
        tests/integration/hyperpod/test_eks_sglang.py --cov --cov-fail-under=0

Evidence goes to docs/spikes/bench/eks-sglang.json (scrubbed: no account, ARN or resource ID)."""

from __future__ import annotations

import json
import re
import time

import pytest

from gpubox.targets.eks.hardware import INSTANCE_LABEL
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import _deploy, _down, _plan
from tests.integration.hyperpod.test_hp_cpu import (
    RULES as S3_RULES,
    codes,
    drop_association,
    init,
    namespace,
    pod_identity,
    refresh,
)
from tests.integration.k3d.test_k3d_deploy import get

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]

NS = kh.NAMESPACE
MODEL = "MiniMaxAI/MiniMax-H3"
# The FL2VA variant only: the root model_index.json is a diffusers modular pipeline SGLang 0.5.22 can't load
# ("model_index.json._minimax_h3 must be an object", this tier's first run)
FILES = ("*.json", "*.txt", "FL2VA/*", "LICENSE")
ON_GPU = {INSTANCE_LABEL: hf.AUTO_GPU, "topology.kubernetes.io/zone": hf.AUTO_GPU_ZONE}  # the reservation's zone
RULES = [
    *S3_RULES,
    {"apiGroups": ["apps"], "resources": ["statefulsets"], "verbs": kh._WRITE},
    {"apiGroups": [""], "resources": ["services"], "verbs": kh._WRITE},  # [eks] nodes > 1: the headless Service
    # [eks] nodes > 1 on a gpubox cluster: the plan reads the GPU NodeClass for the cluster's capacity reservations,
    # so its own EFA node group launches into the capacity the cluster was made with (preflight.RIGHTS_POOL)
    {"apiGroups": ["eks.amazonaws.com"], "resources": ["nodeclasses"], "verbs": ["get"]},
]
STEPS = 20
JOB = {  # H3 names its task in `extra` (SGLang: "task is required for MiniMax H3")
    "prompt": "A red fox runs through fresh snow at dawn, cinematic.",
    "seed": 0,
    "extra": {"task": "t2va", "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 15}},
}
STEP = re.compile(r"(\d+(?:\.\d+)?)s/it")  # tqdm's seconds a denoise step in SGLang's log
DENOISE = re.compile(r"DenoisingStage\] finished in ([\d.]+)")  # SGLang's whole denoise stage, seconds
BENCH = testenv.REPO / "docs" / "spikes" / "bench" / "eks-sglang.json"


@pytest.fixture(scope="module")
def app(auto_frame, tmp_path_factory):
    if not auto_frame.gpu:
        pytest.skip("SGLang on EKS needs a GPU node: GPUBOX_TEST_HYPERPOD_GPU=1")
    gen = namespace(auto_frame, tmp_path_factory.mktemp("eks-sglang"), 16, RULES)  # up to two p4d at once
    a = next(gen)
    try:
        yield a
    finally:
        record("eks_sglang", a.found, BENCH)
        gen.close()


def seconds_per_step(log: str) -> list[float]:
    return [float(x) for x in STEP.findall(log)]


def test_sglang_over_two_p4d_on_efa(app):
    """[eks] nodes = 2: the plan's Service and StatefulSet and its EFA line, the deploy's smoke phase reading NCCL on
    EFA (network), two timed jobs, stop, start (the pods and the smoke again) and status, then down."""
    refresh(app)
    d, dep = init(
        app,
        "h3n2",
        MODEL,
        "--instance-type",
        hf.AUTO_GPU,
        top={"model_files": FILES, "engine_args": {"model_variant": "FL2VA"}},
        node_selector=ON_GPU,
        nodes=2,
    )
    pod_identity(app, d)
    found, deployed, rec = app.found.setdefault("two_nodes", {}), False, {"leftovers": []}
    try:
        doc = _plan(app, d)
        assert {"eks-sglang", "eks-sglang-nodes"} <= set(codes(doc)), codes(doc)
        kinds = [r["kind"] for r in doc["requests"] if r["api"] == "kubectl:apply"]
        assert kinds == ["serviceaccount", "configmap", "service", "statefulset"], kinds
        found["nodes_line"] = next(w["message"] for w in doc["warnings"] if w["code"] == "eks-sglang-nodes")
        t0, deployed = time.monotonic(), True
        evs = _deploy(app, d, dep)
        found["deploy_s"] = round(time.monotonic() - t0, 1)
        smoke = next(e for e in evs if e["phase"] == "smoke" and e["status"] == "succeeded")
        assert smoke["detail"].get("network") == "efa", smoke
        found["network"] = smoke["detail"]["network"]
        found["jobs"] = []
        for i in range(2):
            refresh(app)
            out = app.g.tmp / f"h3n2-{i}.mp4"
            body = json.dumps({**JOB, "num_inference_steps": 10})
            job = app.g.cli(
                "invoke", "--dir", str(d), "--job", "--output", str(out), "--data", body, "--json", timeout=3600
            )
            assert job.returncode == 0, job.stdout.decode()[-3000:] + job.stderr.decode()[-3000:]
            result = json.loads(job.stdout)["job"]
            assert out.stat().st_size == result["bytes"] > 0
            found["jobs"].append({"job_s": result["job_s"], "bytes": result["bytes"]})
        log = kh.kubectl(app.cluster, "logs", f"gpubox-{dep}-0", "--tail=4000", namespace=NS).stdout
        found["denoise_s"] = [float(x) for x in DENOISE.findall(log.decode(errors="replace"))]
        refresh(app)
        stop = app.g.pty("stop", "--dir", str(d), timeout=1800)
        assert stop[0] == 0, stop[1][-3000:]
        assert get(app.cluster, "pod", f"--selector=gpubox/deployment={dep}")["items"] == []
        # start again: the StatefulSet back at its replicas, the pods' waits, the smoke and NCCL's network again
        refresh(app)
        t1 = time.monotonic()
        start = app.g.pty("start", "--dir", str(d), timeout=3600)
        assert start[0] == 0, start[1][-3000:]
        found["start_s"] = round(time.monotonic() - t1, 1)
        refresh(app)
        st = json.loads(app.g.cli("status", "--dir", str(d), "--json").stdout)
        assert st["state"] == "serving", st
    except BaseException:
        found["failed"] = why(app, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        if deployed:
            rec = _down(app, d, dep)
            found["down"] = {"leftovers": rec["leftovers"], "deleted": sorted(x["kind"] for x in rec["deleted"])}
        drop_association(app, dep)
    assert rec["leftovers"] == [], rec


def test_the_step_parser_reads_tqdm():
    assert seconds_per_step("50%|##   | 10/20 [02:20<02:20, 14.02s/it]\n 11/20 [02:34, 13.9s/it]") == [14.02, 13.9]

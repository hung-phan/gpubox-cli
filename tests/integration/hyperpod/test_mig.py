"""[eks] partition on a real MIG node (spec 2026-11-09; human: "we can test with hyperpod"). The session's one cluster
is the frame's, made by `gpubox cluster create ... --hyperpod ml.p4d.24xlarge:1 --mig all-3g.20gb`
(GPUBOX_TEST_HYPERPOD_MIG), so HyperPod's GPU Operator has cut each A100 into two 3g.20gb slices. In order: the GPU
node advertises nvidia.com/mig-3g.20gb and no whole GPU; a small vLLM chat model (the tier's MODEL) with
`[eks] partition = "mig-3g.20gb"` plans (the node read counts the slices), deploys in S3 mode on the GPU group, answers
a chat, and its worker pod asked one slice; then down, its Pod Identity association dropped, and nothing of it left.
Frame.down deletes the cluster and runs the reaper.

Run it alone, in its own session (the MIG group has no whole GPU for test_hp_gpu.py):
  GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_HYPERPOD_GPU=1 GPUBOX_TEST_HYPERPOD_MIG=all-3g.20gb GPUBOX_AWS_REGION=us-east-1 \
  AWS_REGION=us-east-1 uv run --group dev --group spike pytest -n 0 -m hyperpod tests/integration/hyperpod/test_mig.py
then `python -m tests.reaper.reap --verify`.

Cost: about 1.5 h of the frame: 1 x ml.p4d.24xlarge ($25.91/h, HyperPod's us-east-1 rate), 2 x ml.m5.2xlarge
($0.461/h each) and the cluster's own (~$0.45/h): about $41."""

from __future__ import annotations

import json

import pytest

from gpubox.targets.eks import render
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.integration.hyperpod.steps import MODEL, _down, _left, _plan, _rayservice
from tests.integration.hyperpod.test_hp_cpu import deployed, drop_association, init, namespace, pod_identity, refresh
from tests.integration.k3d.test_k3d_deploy import get

pytestmark = pytest.mark.network

NS = kh.NAMESPACE
GPU = hf.GROUPS["gpu"]
MIG, SLICE = "mig-3g.20gb", "nvidia.com/mig-3g.20gb"


@pytest.fixture(scope="module")
def hpm(gpu_frame, tmp_path_factory):
    """The MIG session's namespace on the frame's cluster; skipped unless the frame was made with --mig."""
    if testenv.get("GPUBOX_TEST_HYPERPOD_MIG") != "all-3g.20gb":
        pytest.skip("the MIG module runs alone with GPUBOX_TEST_HYPERPOD_MIG=all-3g.20gb (its docstring)")
    gen = namespace(gpu_frame, tmp_path_factory.mktemp("hp-mig"), 0)  # no whole GPU: the slice isn't in the quota
    app = next(gen)
    try:
        yield app
    finally:
        gen.close()


@pytest.fixture(autouse=True)
def fresh_token(hpm):
    refresh(hpm)


def test_1_the_gpu_node_offers_slices_and_no_whole_gpu(hpm):
    (node,) = [
        n for n in hpm.frame._kubectl("get", "nodes")["items"] if n["metadata"]["labels"].get(INSTANCE_LABEL) == GPU
    ]
    alloc = node["status"]["allocatable"]
    assert int(alloc.get(SLICE, "0")) == 16 and int(alloc.get(render.GPU, "0")) == 0, alloc  # 8 A100s, 2 slices each
    assert node["metadata"]["labels"].get("nvidia.com/mig.config") == "all-3g.20gb"


def test_2_a_small_llm_serves_on_one_slice(hpm):
    d, dep = init(hpm, "llm-mig", MODEL, head_memory="20Gi", partition=MIG)
    pod_identity(hpm, d)
    p = hpm.g.cli("plan", "--dir", str(d), "--json", timeout=300)
    assert p.returncode == 0, p.stdout.decode()[-3000:] + p.stderr.decode()[-3000:]
    line = next(w["message"] for w in json.loads(p.stdout)["warnings"] if w["code"] == "eks-partition")
    assert line.startswith(f"partition: {MIG} (3 of 7 compute, 20 GB): 16 on"), line
    rs = _rayservice(_plan(hpm, d))
    worker = rs["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]
    assert (
        worker["nodeSelector"][INSTANCE_LABEL] == GPU and worker["containers"][0]["resources"]["limits"][SLICE] == "1"
    )
    try:
        assert [e for e in deployed(hpm, d, dep, "llm-mig") if e["status"] == "failed"] == []
        chat = {"model": dep, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16}
        inv = hpm.g.cli(
            "invoke", "--route", "/v1/chat/completions", "--data", json.dumps(chat), "--dir", str(d), "--json"
        )
        assert inv.returncode == 0, inv.stdout.decode()[-3000:]
        msg = json.loads(inv.stdout)["body"]["choices"][0]["message"]
        assert msg.get("content") or msg.get("reasoning"), msg
        pods = get(hpm.cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=worker")["items"]
        assert [p["spec"]["containers"][0]["resources"]["requests"].get(SLICE) for p in pods] == ["1"], pods
    finally:
        rec = _down(hpm, d, dep)
        assert rec["leftovers"] == [] and _left(hpm.cluster, dep) == [], rec
        drop_association(hpm, dep)

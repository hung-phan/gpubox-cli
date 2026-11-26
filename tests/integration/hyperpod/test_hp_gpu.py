"""M4c's run 2 (Task 7 Step 8; since M4e `make test-cluster-hyperpod`), only after run 1 passed and the human approved its cost: on
the session's one cluster (human, 2026-10-26), after the CPU module, the cluster `gpubox cluster create --hyperpod ml.g5.xlarge:1` made with its group `ml-g5-xlarge`
beside `cpu` (ml.m5.2xlarge); gpubox is confined to `gpubox-test` with one GPU in its quota. In order: a driver
probe on the GPU node (its GPU, driver and taints), a Ray CUDA app the plan itself places (worker on `gpu`, head on
`cpu`), and a small LLM in S3 mode (its own role) only when the driver is 580 or newer (CUDA
13.0's floor; M4b risk 1); then the nothing-public checks and the re-recorded shapes. Evidence goes to
docs/spikes/hp/frame.json through the conftest's refusing recorder.

Cost: inside the combined run's cap (docs/plans/2026-10-25-m4c-hyperpod.md, ruling 48)."""

from __future__ import annotations

import json
import time

import httpx
import pytest
import yaml

from gpubox import instances
from gpubox.engines import images
from gpubox.targets.eks import hyperpod, portforward, render
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from gpubox.targets.eks.kube import Kube
from tests.harness import hyperpod_frame as hf, kube_harness as kh
from tests.harness.helpers import BLANK_LOAD
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import (
    CUDA_PREDICT,
    DONE,
    DRIVER_MIN,
    HARDENED,
    MODEL,
    _down,
    _left,
    _plan,
    _rayservice,
)
from tests.integration.hyperpod.test_hp_cpu import (
    codes,
    deployed,
    drop_association,
    init,
    kueue_lines_follow,
    namespace,
    nothing_public,
    placed_rooms,
    pod_identity,
    refresh,
    reshape,
)
from tests.integration.k3d.test_k3d_deploy import get

pytestmark = pytest.mark.network

NS = kh.NAMESPACE
CPU, GPU = hf.GROUPS["cpu"], hf.GROUPS["gpu"]
PROBE_S = 1800  # the CUDA image's pull through the endpoints


@pytest.fixture(scope="module")
def hpg(gpu_frame, tmp_path_factory):
    """The GPU rung's namespace (one GPU in its quota) on the session's one cluster, its GPU group added by
    gpu_frame after the CPU module."""
    frame = gpu_frame
    gen = namespace(frame, tmp_path_factory.mktemp("hp-gpu"), instances.gpu_count(GPU))  # the whole GPU node
    app = next(gen)
    try:
        yield app
    finally:
        record("run2_checks", app.found)
        gen.close()


@pytest.fixture(autouse=True)
def fresh_token(hpg):
    refresh(hpg)


@pytest.fixture(scope="module")
def probe(hpg) -> dict:
    """Step 8.1: a run-labelled pod on the ray-cuda digest asking one GPU, with the health affinity and the GPU
    group's type, runs nvidia-smi; its GPU and driver, and the GPU node's taints beside DescribeCluster's. Deleted
    after."""
    name = f"gpu-probe-{hpg.run}"
    one = {"cpu": "100m", "memory": "256Mi", render.GPU: "1"}
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "labels": {kh.OWNER_LABEL: kh.OWNER, kh.RUN_LABEL: hpg.run}},
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "nodeSelector": {"kubernetes.io/arch": "amd64", INSTANCE_LABEL: GPU},
            "affinity": render.HEALTH_AFFINITY,
            "tolerations": [render.GPU_TOLERATION],
            "containers": [
                {
                    "name": "probe",
                    "image": images.in_region(images.engine("ray-cuda"), hf.REGION).uri,
                    "securityContext": HARDENED,
                    "command": ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    "env": [{"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility"}],
                    "resources": {"requests": one, "limits": {k: one[k] for k in ("memory", render.GPU)}},
                }
            ],
        },
    }
    kh.kubectl(hpg.cluster, "create", "--filename=-", namespace=NS, input=json.dumps(pod).encode())
    start = time.monotonic()
    try:
        while (phase := (got := get(hpg.cluster, "pod", name)).get("status", {}).get("phase")) not in DONE:
            assert time.monotonic() - start < PROBE_S, (
                f"the GPU probe is {phase} after {PROBE_S} s: {got.get('status')}"
            )
            time.sleep(10)
        out = kh.kubectl(hpg.cluster, "logs", name, namespace=NS).stdout.decode(errors="replace").strip()
    finally:
        kh.kubectl(
            hpg.cluster,
            "delete",
            f"pod/{name}",
            "--ignore-not-found=true",
            "--wait=true",
            "--timeout=120s",
            namespace=NS,
        )
    assert phase == "Succeeded" and "," in out, out[-2000:]
    gpu_name, driver = (x.strip() for x in out.splitlines()[0].split(",", 1))
    nodes = [
        n for n in hpg.frame._kubectl("get", "nodes")["items"] if n["metadata"]["labels"].get(INSTANCE_LABEL) == GPU
    ]
    described = hpg.frame.s.client("sagemaker").describe_cluster(ClusterName=hpg.frame.name)
    (group,) = [g for g in described["InstanceGroups"] if g["InstanceGroupName"] == hf.GPU_GROUP]
    hpg.found.update(
        probe_s=round(time.monotonic() - start, 1),
        gpu_name=gpu_name,
        driver=driver,
        gpu_node_taints=[n["spec"].get("taints") or [] for n in nodes],
        gpu_group_taints=(group.get("KubernetesConfig") or {}).get("CurrentTaints") or [],
    )
    return {"name": gpu_name, "driver": driver}


def test_1_the_probe_reads_the_gpu_and_its_driver(probe):
    assert "A10G" in probe["name"] and probe["driver"][0].isdigit(), probe


def test_2_the_plan_places_a_ray_cuda_worker_on_gpu_and_the_head_on_cpu(hpg, probe):
    # gpus = 1 and no node_selector: the plan itself picks the group (ruling 42 for real)
    d, dep = init(
        hpg, "cuda", "--blank", edit={"load": BLANK_LOAD, "predict": CUDA_PREDICT}, top={"gpus": 1}, ship="configmap"
    )
    p = hpg.g.cli("plan", "--dir", str(d), "--json", timeout=300)
    assert p.returncode == 0, p.stdout.decode()[-3000:] + p.stderr.decode()[-3000:]
    doc = json.loads(p.stdout)
    static = [w["message"] for w in doc["warnings"] if w["code"] == "hyperpod-static"]
    assert static and "1 GPU" in static[0] and GPU in static[0], doc["warnings"]
    kueue_lines_follow(doc)
    rs = _rayservice(_plan(hpg, d))
    spec = rs["spec"]["rayClusterConfig"]
    assert spec["headGroupSpec"]["template"]["spec"]["nodeSelector"] == {
        **render.AMD64,
        **render.HEAD_POOL,
    }  # gpubox-cpu
    assert spec["workerGroupSpecs"][0]["template"]["spec"]["nodeSelector"][INSTANCE_LABEL] == GPU
    hpg.found["cuda_room"] = placed_rooms(hpg, rs)
    hpg.found["cuda_warnings"] = codes(doc)
    try:
        evs = deployed(hpg, d, dep, "cuda")
        assert [e for e in evs if e["status"] == "failed"] == []
        inv = hpg.g.cli("invoke", "--data", "{}", "--dir", str(d), "--json")
        assert inv.returncode == 0, inv.stdout.decode()[-3000:]
        body = json.loads(inv.stdout)["body"]
        assert body["cuda"] is True and "A10G" in body["device"], body
        hpg.found["ray_cuda_device"] = body["device"]
    finally:
        rec = _down(hpg, d, dep)
        assert rec["leftovers"] == [] and _left(hpg.cluster, dep) == [], rec
    assert rec["usd"] == "unknown" and rec["gpu_hours"] > 0, rec  # ruling 44: an upper bound
    hpg.found["cuda_gpu_hours"] = rec["gpu_hours"]


def test_3_a_small_llm_serves_from_the_s3_cache(hpg, probe):
    if int(probe["driver"].split(".", 1)[0]) < DRIVER_MIN:
        pytest.fail(
            f"the GPU node's driver {probe['driver']} is older than CUDA 13.0's 580 (M4b risk 1): for the human"
        )
    d, dep = init(
        hpg, "llm", MODEL, head_memory="20Gi"
    )  # the frame's 32 GB CPU group: 24 GiB usable, under the LLM default 28
    pod_identity(hpg, d)
    rs = _rayservice(_plan(hpg, d))
    spec = rs["spec"]["rayClusterConfig"]
    llm = yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]["args"]["llm_configs"][0]
    assert spec["workerGroupSpecs"][0]["template"]["spec"]["nodeSelector"][INSTANCE_LABEL] == GPU
    assert llm["engine_kwargs"].get("max_model_len"), llm  # the vLLM sizer's, on ml.g5.xlarge
    hpg.found["llm_max_model_len"] = llm["engine_kwargs"]["max_model_len"]
    hpg.found["llm_room"] = placed_rooms(hpg, rs)
    try:
        evs = deployed(hpg, d, dep, "llm")
        assert [e for e in evs if e["status"] == "failed"] == []
        with portforward.forward(Kube(kh.CONFINED_CONTEXT, NS), render.serve_service(dep)) as port:  # 127.0.0.1
            models = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=30)
        assert models.status_code == 200 and dep in [m["id"] for m in models.json()["data"]], models.text
        chat = {"model": dep, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16}
        inv = hpg.g.cli(
            "invoke", "--route", "/v1/chat/completions", "--data", json.dumps(chat), "--dir", str(d), "--json"
        )
        assert inv.returncode == 0, inv.stdout.decode()[-3000:]
        msg = json.loads(inv.stdout)["body"]["choices"][0]["message"]
        assert msg.get("content") or msg.get("reasoning"), msg  # Qwen3 may spend 16 tokens thinking
    except BaseException:  # try 3's sandbox failure: the pods, their nodes and VPC CNI there, before the down
        hpg.found["llm_failed"] = why(hpg, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        rec = _down(hpg, d, dep)
        assert rec["leftovers"] == [] and _left(hpg.cluster, dep) == [], rec
        drop_association(hpg, dep)


def test_3b_the_llm_benchmark_on_one_a100(hpg, probe):
    """The cross-target LLM benchmark's HyperPod leg (2026-11-02): with GPUBOX_TEST_HYPERPOD_GPU_TYPE=ml.p4d.24xlarge,
    the SageMaker leg's 8B chat model with `gpus = 1`, eight copies held (HyperPod doesn't fill a node by itself: the
    group's other GPUs may be a teammate's), deployed and benchmarked as on EKS. The steps go to
    docs/spikes/bench/xtarget.json ("hyperpod"); then down."""
    from tests.integration.aws.test_t2_bench_llm import MODEL as LLM, record as bench_record

    k = instances.gpu_count(GPU)
    if k < 8:
        pytest.skip(f"the benchmark needs an 8-GPU group (GPUBOX_TEST_HYPERPOD_GPU_TYPE=ml.p4d.24xlarge), not {GPU}")
    d, dep = init(
        hpg, "bench-llm", LLM, top={"gpus": 1, "preset": "auto", "scale_min": k, "scale_max": k}, head_memory="20Gi"
    )
    pod_identity(hpg, d)
    try:
        t0 = time.monotonic()
        assert [e for e in deployed(hpg, d, dep, "bench-llm") if e["status"] == "failed"] == []
        deploy_s = round(time.monotonic() - t0)
        workers = lambda: len(  # noqa: E731
            [
                p
                for p in get(hpg.cluster, "pod", f"--selector=gpubox/deployment={dep}")["items"]
                if p["metadata"]["labels"].get("ray.io/node-type") == "worker"
            ]
        )
        before = workers()
        filed = hpg.g.cli("recommend", "--dir", str(d), "--benchmark", "--json", timeout=600)
        assert filed.returncode == 3, filed.stdout.decode()[-3000:] + filed.stderr.decode()[-3000:]
        code, out = hpg.g.on_pty("approve", "-d", dep, "--command", "benchmark", timeout=3600)
        assert code == 0, out[-3000:]
        steps = json.loads(hpg.g.cli("recommend", "--dir", str(d), "--json").stdout)["benchmark"]["steps"]
        print(f"\nMEASURED xtarget hyperpod {json.dumps(steps)}", flush=True)
        bench_record(
            "hyperpod",
            {
                "instance_type": GPU,
                "engine": "ray-llm",
                "deploy_s": deploy_s,
                "steps": steps,
                "workers": [before, workers()],
            },
        )
        assert steps and steps[0]["ok"] and steps[0].get("tokens_per_s"), steps
    except BaseException:
        hpg.found["bench_llm_failed"] = why(hpg, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        rec = _down(hpg, d, dep)
        assert rec["leftovers"] == [] and _left(hpg.cluster, dep) == [], rec
        drop_association(hpg, dep)


def test_4_nothing_is_public_and_the_shapes_are_recorded(hpg):
    hpg.found["nothing_public"] = nothing_public(hpg.frame)
    shapes = reshape(hpg.frame, "run2")
    found = hyperpod.hyperpod_of(shapes["describe_cluster"], shapes["list_cluster_nodes"]["ClusterNodeSummaries"])
    tol = [render.GPU_TOLERATION]
    assert found.pick_worker(gpu=True, tolerations=tol, fits=lambda _: None, rate=lambda _: None)[0] == GPU
    assert found.pick_head(rate=lambda _: None)[0] == CPU

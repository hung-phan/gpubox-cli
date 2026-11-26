"""GPU workers on the real KubeRay operator (M4b plan Task 7, ruling 34). k3d has no GPU, so these prove what a GPU
render does short of one: the real CRD and API server accept it (a server-side dry run that creates nothing), a GPU
worker the cluster can't place fails pods-scheduled naming the GPU node pool and the [eks] keys, and a PriorityClass
the cluster doesn't have is refused at plan by a read (the harness never creates one). The real GPU run is Task 10's."""

from __future__ import annotations

import dataclasses
import json
import time

import pytest

from gpubox import config, state
from gpubox.config import APP_FILE
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.targets.eks import kube, preflight, render
from gpubox.targets.eks.workload import DeployFlow
from gpubox.targets.eks.workloads import workload_for
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import NS, full_plan, labelled
from tests.integration.k3d.test_k3d_down import down, nothing_left

pytestmark = pytest.mark.network

G6 = {"node.kubernetes.io/instance-type": "g6.xlarge"}


def gpu_app(d, gpus: int | None = 1, selector: dict | None = G6, **eks) -> None:
    """The echo app's gpubox.toml with `gpus` and `selector` (gpus = 1 and a g6.xlarge selector), and `eks`'s [eks]
    keys."""
    cfg = config.load_app(d / APP_FILE)
    assert cfg.eks is not None
    eks = dataclasses.replace(cfg.eks, node_selector=dict(selector or {}), **eks)
    (d / APP_FILE).write_text(config.dump_app(dataclasses.replace(cfg, gpus=gpus, eks=eks)))


def test_a_gpu_render_passes_the_server_dry_run(echo):
    cluster, _home, d, _dep = echo
    gpu_app(d)
    doc = full_plan(d)
    rs = next(r["request"] for r in doc["requests"] if r["kind"] == "rayservice")
    worker = rs["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]
    assert worker["containers"][0]["resources"]["limits"][render.GPU] == "1" and worker["nodeSelector"] == {
        "kubernetes.io/arch": "amd64",
        **G6,
    }
    assert "eks-gpu" in [w["code"] for w in doc["warnings"]]
    k = kube.Kube(cluster.admin_context, NS)
    k.apply([r["request"] for r in doc["requests"] if r["api"] == "kubectl:apply"], dry_run=True)
    assert labelled(cluster) == []  # the dry run created nothing


def test_a_head_still_pulling_the_cuda_image_says_so(echo, approve_plan):
    """Fix round 1, before any test pulls ray-cuda onto the node (the next one does): with no pre-pull, the head is
    still pulling the CUDA image at pods-scheduled's 1 min deadline, and the cause says so, never blaming the
    autoscaler or a NetworkPolicy."""
    cluster, _home, d, dep = echo
    gpu_app(d)
    doc = full_plan(d)
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        DeployFlow(doc, em, kube=kube.Kube(cluster.admin_context, NS), schedule_s=60).run(workload_for(doc))
    print("GPU-HEAD-STARTING", json.dumps({"cause": e.value.cause}))
    assert (e.value.cls, e.value.code) == ("capacity", "unschedulable"), e.value
    assert "the head pod is still starting (ContainerCreating and pulling its image)" in e.value.cause, e.value.cause
    assert "pre-pull" in e.value.fix and "NetworkPolicy" not in e.value.fix, e.value.fix
    down(dep, approve_plan)
    nothing_left(cluster, dep)


def test_a_gpu_worker_waits_for_a_gpu_node_and_says_why(echo, approve_plan):
    cluster, _home, d, dep = echo
    gpu_app(d)
    doc = full_plan(
        d
    )  # rayservice.deploy direct, for its schedule_s: what gpubox approve runs after the consent checks
    # The head runs the CUDA image too (ruling 34), and only a running head's autoscaler asks for the worker: pulled
    # first, so that pods-scheduled's 2 min are the worker's wait for a GPU node, not the head's pull
    kh.k3d_pull(images.engine("ray-cuda").uri)
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    start = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        DeployFlow(doc, em, kube=kube.Kube(cluster.admin_context, NS), schedule_s=120).run(workload_for(doc))
    took = time.monotonic() - start
    print("GPU-UNSCHEDULABLE", json.dumps({"seconds": round(took, 1), "cause": e.value.cause}))
    assert (e.value.cls, e.value.code) == ("capacity", "unschedulable"), e.value
    assert took < 300
    assert "Insufficient nvidia.com/gpu" in e.value.cause or "node affinity/selector" in e.value.cause, e.value.cause
    assert "GPU node pool" in e.value.fix and "[eks] node_selector" in e.value.fix, e.value.fix
    assert "[eks] tolerations" in e.value.fix, e.value.fix
    down(dep, approve_plan)
    nothing_left(cluster, dep)


def test_a_missing_priority_class_is_refused(echo):
    _cluster, _home, d, _dep = echo
    name = "gpubox-test-none"  # k3s's own classes are system-*; the harness never creates one
    gpu_app(d, priority_class_name=name)
    with pytest.raises(GpuboxError) as e:
        full_plan(d)
    assert (e.value.cls, e.value.code) == ("preflight", "priority-class-missing"), e.value
    assert name in e.value.cause and "never creates one" in e.value.fix


def test_a_priority_class_the_cluster_has_lands_on_both_templates_and_an_unreadable_one_warns(
    echo, k3d_ns, monkeypatch
):
    """k3s's own system-cluster-critical (the plan only reads it; nothing is applied), as admin, then as a person
    whose Role is preflight.RIGHTS alone, which holds no PriorityClass read: priority-class-unread."""
    cluster, _home, d, _dep = echo
    _cluster, run_id = k3d_ns
    name = "system-cluster-critical"
    gpu_app(d, gpus=None, selector=None, priority_class_name=name)
    doc = full_plan(d)
    rs = next(r["request"] for r in doc["requests"] if r["kind"] == "rayservice")["spec"]["rayClusterConfig"]
    for group in (rs["headGroupSpec"], rs["workerGroupSpecs"][0]):
        assert group["template"]["spec"]["priorityClassName"] == name
    assert "priority-class-unread" not in [w["code"] for w in doc["warnings"]]
    person = kh.confine(cluster, run_id, rules=kh.rules_of(preflight.RIGHTS))
    monkeypatch.setenv("KUBECONFIG", str(person.confined))
    gpu_app(d, gpus=None, selector=None, priority_class_name=name, context=kh.CONFINED_CONTEXT)
    assert "priority-class-unread" in [w["code"] for w in full_plan(d)["warnings"]]

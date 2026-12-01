"""A HyperPod-shaped render on the real KubeRay operator (M4c Task 3, ruling 43), for $0: the k3d node is labelled as
a HyperPod node (its node-health status and an `ml.` instance type) for this module only, and restored after it. A
render with render.Placement serves on the Schedulable node; the same node marked unhealthy makes pods-scheduled fail
with the health fix; and the LocalQueue read on a cluster without Kueue warns nothing (kubectl's own wording)."""

from __future__ import annotations

import pytest

from gpubox import config, state
from gpubox.config import APP_FILE
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.serve_runtime.contract import dumps as contract_dumps
from gpubox.ship import bundle as bundles
from gpubox.targets.eks import kube, preflight, render, train
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from gpubox.targets.eks.workload import DeployFlow
from gpubox.targets.eks.workloads import workload_for
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import NS, check_smoke, full_plan, get
from tests.integration.k3d.test_k3d_down import down, nothing_left

pytestmark = pytest.mark.network

HEAD_TYPE = "ml.m5.xlarge"


@pytest.fixture(scope="module", autouse=True)
def hyperpod_node(k3d_cluster):
    """The session's k3d node as a healthy HyperPod node of HEAD_TYPE, its own labels back after the module."""
    # the beta label too: the cloud node controller's reconcileNodeLabels copies it over the GA one (k3s's "k3s")
    types = dict.fromkeys((INSTANCE_LABEL, "beta.kubernetes.io/instance-type"), HEAD_TYPE)
    old = kh.label_node(k3d_cluster, kh.K3D_NODE, {render.HEALTH: "Schedulable", **types})
    try:
        yield
    finally:
        kh.label_node(k3d_cluster, kh.K3D_NODE, old)


def hyperpod_plan(d) -> dict:
    """The CLI's plan of the echo app with its RayService rendered for HyperPod by hand (k3d has no HyperPod cluster
    for plan to find), from the same bundle: the ConfigMap the plan made is the render's."""
    doc = full_plan(d)
    by = {r["kind"]: r for r in doc["requests"]}
    image = by["rayservice"]["request"]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]["containers"][
        0
    ]["image"]
    cfg = config.load_app(d / APP_FILE)
    b = bundles.build(d / "app", extra={"contract.json": contract_dumps(doc["contract"])})  # as prepare builds it
    m = render.manifests(cfg, image=image, bundle=b, env=cfg.env, fetch=None, hp=render.Placement(HEAD_TYPE))
    render.lint(m, cfg.deployment, NS)
    assert by["configmap"]["request"] == m[-2]
    by["rayservice"]["request"] = m[-1]
    return doc


def deploy(cluster, doc: dict, **kw) -> dict:
    dep = doc["deployment"]
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    return DeployFlow(doc, em, kube=kube.Kube(cluster.admin_context, NS), **kw).run(workload_for(doc))


def test_a_hyperpod_render_serves_on_the_healthy_node(echo, approve_plan):
    cluster, _home, d, dep = echo
    deploy(cluster, hyperpod_plan(d))
    check_smoke(dep)
    pods = get(cluster, "pod", f"--selector=gpubox/deployment={dep}")["items"]
    roles = sorted(p["metadata"]["labels"]["ray.io/node-type"] for p in pods)
    assert roles == ["head", "worker"], roles
    for p in pods:
        assert p["spec"]["nodeName"] == kh.K3D_NODE and p["spec"]["affinity"] == render.HEALTH_AFFINITY, p["spec"]
    down(dep, approve_plan)
    nothing_left(cluster, dep)


def test_no_schedulable_node_is_unschedulable_with_the_health_fix(echo, approve_plan):
    cluster, _home, d, dep = echo
    old = kh.label_node(cluster, kh.K3D_NODE, {render.HEALTH: "UnschedulablePendingReboot"})
    try:
        with pytest.raises(GpuboxError) as e:
            deploy(cluster, hyperpod_plan(d), schedule_s=60)
    finally:
        kh.label_node(cluster, kh.K3D_NODE, old)
    assert (e.value.cls, e.value.code) == ("capacity", "unschedulable"), e.value
    assert "didn't match Pod's node affinity/selector" in e.value.cause, e.value.cause
    assert e.value.fix.startswith(f"no Schedulable node ({render.HEALTH}) matches"), e.value.fix
    down(dep, approve_plan)
    nothing_left(cluster, dep)


def test_the_kueue_read_on_a_cluster_without_kueue(k3d_ns, monkeypatch):
    """kubectl's real words for a resource type the cluster doesn't serve pin kueue_of's "none"."""
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    assert preflight.kueue_note(kube.Kube(cluster.admin_context, NS)) == ([], "none")


def test_efa_on_a_group_whose_nodes_advertise_none_is_refused(k3d_ns, monkeypatch):
    """[eks] efa on HyperPod (train.check_hp_efa) against the real node read: the healthy HEAD_TYPE node has no
    render.EFA in its allocatable, and a context kubectl can't reach names the read it couldn't make."""
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    for ctx, why in (
        (cluster.admin_context, f"no schedulable {HEAD_TYPE} node advertises"),
        ("gpubox-no-such", "couldn't read"),
    ):
        with pytest.raises(GpuboxError) as e:
            train.check_hp_efa(kube.Kube(ctx, NS), HEAD_TYPE)
        assert e.value.code == "hyperpod-train-no-efa" and why in e.value.cause, e.value

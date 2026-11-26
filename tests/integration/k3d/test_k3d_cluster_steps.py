"""A gpubox-made HyperPod cluster's Kubernetes-only steps on the session's own k3d cluster (M4d Tasks 5 and 6), $0:
gpubox's own ~/.gpubox/kubeconfig is what its kubectl calls read (an empty ~/.kube/config beside it), and the KubeRay
and namespace steps repeat safely. The harness's kubeconfig only (never ~/.kube/config); no other k3d cluster."""

from __future__ import annotations

import json
import sys

import boto3
import pytest

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.targets.cluster import spec, steps
from gpubox.targets.eks import kube
from tests.harness import kube_harness as kh

pytestmark = pytest.mark.network


def test_gpubox_kubeconfig_context_is_used(k3d_ns, tmp_path, monkeypatch):
    cluster, _run = k3d_ns
    home = tmp_path / "home"
    (home / ".kube").mkdir(parents=True)
    (home / ".kube" / "config").write_text("apiVersion: v1\nkind: Config\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("KUBECONFIG", raising=False)
    state.ensure_root()
    kh._private(state.kubeconfig_path(), cluster.kubeconfig.read_bytes())  # the k3d entry, in gpubox's file only
    out = kube.Kube(cluster.admin_context, kh.NAMESPACE).run("get", "ns", kh.NAMESPACE, "--output=name")
    assert out.decode().strip() == f"namespace/{kh.NAMESPACE}"
    assert (home / ".kube" / "config").read_text() == "apiVersion: v1\nkind: Config\n"  # never written


def test_kuberay_and_namespace_steps_repeat(k3d_cluster, tmp_path):
    cluster = k3d_cluster
    kh.refuse_protected_k3d(cluster.cluster_name, cluster.protected)  # the harness's own cluster only
    assert cluster.owned
    chart = steps.kuberay_chart(tmp_path)  # pulled and checked against its pinned sha256
    post = tmp_path / "post-render"  # the product's: the operator pinned to its digest, which k3d pulls itself
    post.write_text(spec.post_render_script(sys.executable))
    post.chmod(0o700)
    broken = tmp_path / "post-render-broken"  # a real helm failure: the post-renderer exits 1, nothing is applied
    broken.write_text("#!/bin/sh\nexit 1\n")
    broken.chmod(0o700)
    with pytest.raises(GpuboxError):  # before any install: no operator pod to name, helm's error stands
        steps.kuberay(cluster.kubeconfig, cluster.admin_context, broken, chart)
    for _ in range(2):  # helm upgrade --install: the second is a no-op upgrade
        steps.kuberay(cluster.kubeconfig, cluster.admin_context, post, chart)
    with pytest.raises(GpuboxError, match="the operator's pods: kuberay-operator"):  # its pods named
        steps.kuberay(cluster.kubeconfig, cluster.admin_context, broken, chart)
    with pytest.raises(GpuboxError) as e:  # no such context: kubectl can't list pods either; helm's error stands
        steps.kuberay(cluster.kubeconfig, "no-such-context", post, chart)
    assert "the operator's pods" not in str(e.value)
    try:
        for _ in range(2):
            steps.namespace(cluster.kubeconfig, cluster.admin_context, steps.ADDON_NS)
        got = steps.kubectl(cluster.kubeconfig, cluster.admin_context, "get", "ns", steps.ADDON_NS, "--output=name")
        assert got.decode().strip() == f"namespace/{steps.ADDON_NS}"
    finally:
        steps.kubectl(
            cluster.kubeconfig,
            cluster.admin_context,
            "delete",
            "ns",
            steps.ADDON_NS,
            "--ignore-not-found",
            "--wait=true",
        )


def test_inference_addon_detected(k3d_cluster, monkeypatch):
    """The CRD alone on the harness's own k3d cluster: present, no operator (version None), then deleted."""
    from pathlib import Path

    from gpubox.targets.eks import hyperpod

    cluster = k3d_cluster
    kh.refuse_protected_k3d(cluster.cluster_name, cluster.protected)
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    crd = Path(__file__).resolve().parents[2] / "fixtures" / "hyperpod" / "inferenceendpointconfigs-crd.yaml"
    assert hyperpod.inference_addon(cluster.admin_context) == {"present": False, "version": None}
    try:
        steps.kubectl(cluster.kubeconfig, cluster.admin_context, "apply", "-f", str(crd))
        assert hyperpod.inference_addon(cluster.admin_context) == {"present": True, "version": None}
    finally:
        steps.kubectl(
            cluster.kubeconfig,
            cluster.admin_context,
            "delete",
            "crd",
            hyperpod.ADDON_CRD,
            "--ignore-not-found",
            "--wait=true",
        )


def test_apply_manifest_repeats(k3d_ns):
    """M4e Task 7: the NodePool step's `kubectl apply`, twice, with a ConfigMap in the test namespace (k3d has no
    NodePool CRD; the real tier applies the NodePool itself)."""
    cluster, run = k3d_ns
    doc = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": f"m4e-apply-{run}", "namespace": kh.NAMESPACE},
        "data": {"k": "v"},
    }
    try:
        for _ in range(2):
            steps.apply_manifest(cluster.kubeconfig, cluster.admin_context, doc)
        got = steps.kubectl(
            cluster.kubeconfig,
            cluster.admin_context,
            "get",
            "configmap",
            doc["metadata"]["name"],
            f"--namespace={kh.NAMESPACE}",
            "--output=jsonpath={.data.k}",
        )
        assert got == b"v"
    finally:
        steps.kubectl(
            cluster.kubeconfig,
            cluster.admin_context,
            "delete",
            "configmap",
            doc["metadata"]["name"],
            f"--namespace={kh.NAMESPACE}",
            "--ignore-not-found",
        )


def test_a_no_gpu_resume_deletes_the_gpu_pools_it_made(k3d_cluster, tmp_path, monkeypatch):
    """--no-gpu on a cluster whose ledger has the GPU pools: the CPU pools applied, each GPU pool deleted and recorded
    deleted. Karpenter's NodePool kind from a schema-free CRD; the harness's own k3d cluster only."""
    from pathlib import Path

    from gpubox.events import Emitter
    from gpubox.ledger import Ledger

    cluster = k3d_cluster
    kh.refuse_protected_k3d(cluster.cluster_name, cluster.protected)
    monkeypatch.setenv("HOME", str(tmp_path))
    crd = Path(__file__).resolve().parents[2] / "fixtures" / "hyperpod" / "nodepools-crd.yaml"
    k = lambda *a: steps.kubectl(cluster.kubeconfig, cluster.admin_context, *a)  # noqa: E731
    k("apply", "-f", str(crd))
    k("wait", "--for=condition=Established", "crd/nodepools.karpenter.sh", "--timeout=60s")
    dep = "k3dpools-3f9a1c"
    led = Ledger(tmp_path / "ledger.ndjson")
    led.append("header", deployment=dep, target="cluster", plan_hash="0" * 64, account="0" * 12, region="us-east-1")
    for name in spec.GPU_POOLS:
        led.append("intent", resource_kind="nodepool", name=name)
        led.append("created", resource_kind="nodepool", name=name)
    try:
        for name in spec.GPU_POOLS:  # the live GPU pools the earlier create made
            steps.apply_manifest(
                cluster.kubeconfig,
                cluster.admin_context,
                {"apiVersion": "karpenter.sh/v1", "kind": "NodePool", "metadata": {"name": name}},
            )
        c = steps.Create(
            boto3.Session(region_name="us-east-1"),
            dep,
            {"region": "us-east-1", "name": "k3d", "hyperpod": None, "gpu": None},
            led,
            Emitter(dep, path=tmp_path / "events", json_out=False, echo=False),
            bucket="b",
            profile=None,
            body="{}",
        )
        c.kubeconfig, c.out = cluster.kubeconfig, {"EksArn": cluster.admin_context}
        c._nodepool()
        got = {x["metadata"]["name"] for x in json.loads(k("get", "nodepools", "-o", "json"))["items"]}
        assert got == {spec.CPU_POOL, spec.CPU_MIXED}, got
        assert not [r for r in led.replay().live() if r.name in spec.GPU_POOLS]
    finally:
        k("delete", "crd", "nodepools.karpenter.sh", "--ignore-not-found", "--wait=true")

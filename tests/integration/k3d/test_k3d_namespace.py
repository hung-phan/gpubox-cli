"""The namespace plan and apply on a gpubox-made cluster (trial 16), against the session's own k3d cluster: a plan on a
cluster gpubox made lists `create namespace` and checks the right to make it, while any other cluster still refuses;
the approved apply makes it, labelled as gpubox's, and a second one finds it there. The namespace here is a throwaway of
its own name (the harness's gpubox-test is the other tests'), deleted at the end after its label is checked."""

from __future__ import annotations

import secrets

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.eks import kube, namespace, preflight

pytestmark = pytest.mark.network


@pytest.fixture
def ns(k3d_ns, monkeypatch):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    name = f"gpubox-test-ns-{secrets.token_hex(3)}"
    k = kube.Kube(cluster.admin_context, name)
    try:
        yield k
    finally:
        if (found := k.get("namespace", name)) is not None:
            assert found["metadata"]["labels"].get("app.kubernetes.io/managed-by") == "gpubox"  # ours: made by make()
            k.delete("namespace", name)


def test_a_missing_namespace_is_a_planned_create_on_a_cluster_gpubox_made_and_a_refusal_elsewhere(ns):
    with pytest.raises(GpuboxError) as e:
        preflight.read(ns)  # any other cluster
    assert e.value.code == "namespace-missing"
    assert f"--context {ns.context} create namespace {ns.namespace}" in e.value.fix and "<" not in e.value.fix
    found, _quotas = preflight.read(ns, made=True)  # the right to make it is checked, and it is no refusal
    assert found is not None
    reqs, notes = namespace.plan(ns, True)
    assert [(r["kind"], r["name"], r["action"], r["api"]) for r in reqs] == [
        ("namespace", ns.namespace, "create", "kubectl:create")
    ]
    assert notes[0]["code"] == "namespace-create" and "cluster delete takes it with the cluster" in notes[0]["message"]
    assert namespace.plan(ns, False) == ([], [])
    assert ns.get("namespace", ns.namespace) is None  # a plan wrote nothing


def test_the_apply_makes_the_namespace_once_labelled_as_gpubox_s(ns):
    reqs, _notes = namespace.plan(ns, True)
    plan = {"namespace": ns.namespace, "requests": reqs}
    assert namespace.make(ns, plan) is True
    made = ns.get("namespace", ns.namespace)
    assert made["metadata"]["labels"]["app.kubernetes.io/managed-by"] == "gpubox"
    assert namespace.make(ns, plan) is False  # there already (a resumed apply, or made since the plan)
    assert namespace.plan(ns, True) == ([], [])  # a plan after it lists nothing
    assert namespace.make(ns, {"namespace": ns.namespace, "requests": []}) is False


def test_a_create_the_server_refuses_is_the_apply_s_failure(k3d_ns, monkeypatch):
    """A create that fails with no namespace after it (here the API server's own refusal of a name Kubernetes doesn't
    allow; plan never lists one) is raised, not taken for a race with another create."""
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    k, name = kube.Kube(cluster.admin_context, "gpubox-test"), "Not_A_Name"
    req = {
        "kind": "namespace",
        "name": name,
        "action": "create",
        "api": namespace.API,
        "request": namespace.manifest(name),
    }
    with pytest.raises(GpuboxError):
        namespace.make(k, {"namespace": name, "requests": [req]})
    assert k.get("namespace", name) is None

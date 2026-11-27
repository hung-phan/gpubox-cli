"""The product runner (gpubox.targets.eks.kube.Kube) against the session's own k3d cluster, through the harness's
kubeconfig (set as KUBECONFIG for these calls only; never ~/.kube/config). ConfigMaps only, so no image is pulled."""

from __future__ import annotations

import pytest

from gpubox.targets.eks import kube
from tests.harness import kube_harness as kh

pytestmark = pytest.mark.network


@pytest.fixture
def k(k3d_ns, monkeypatch):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    return kube.Kube(cluster.admin_context, kh.NAMESPACE)


def cm(value: str) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "t-cm", "labels": {"gpubox/deployment": "t"}},
        "data": {"k": value},
    }


def test_a_missing_rayservice_is_none(k):
    assert k.get("rayservice", "nope") is None


def test_dry_run_creates_nothing_and_apply_is_found_by_selector(k):
    k.apply([cm("1")], dry_run=True)
    assert k.items("configmap", "gpubox/deployment=t") == []
    k.apply([cm("1")])
    assert [i["metadata"]["name"] for i in k.items("configmap", "gpubox/deployment=t")] == ["t-cm"]
    assert k.get("configmap", "t-cm")["data"] == {"k": "1"}


def test_diff_is_false_after_apply_and_true_after_a_change(k):
    k.apply([cm("1")])
    assert k.diff([cm("1")]) is False
    assert k.diff([cm("2")]) is True


def test_delete_says_whether_the_object_was_there(k):
    k.apply([cm("1")])
    assert k.delete("configmap", "t-cm") is True
    assert k.delete("configmap", "t-cm") is False


def test_rights_explain_events_and_forbidden(k):
    assert k.can_i("get", "rayservices.ray.io") is True
    assert k.explains("rayservice.spec") is True
    assert k.explains("rayservice.nope") is False
    assert k.events("ConfigMap", "none") == []


def test_cluster_of_the_k3d_kubeconfig(k3d_cluster, monkeypatch):
    monkeypatch.setenv("KUBECONFIG", str(k3d_cluster.kubeconfig))
    got = kube.cluster_of(k3d_cluster.admin_context)
    assert got["cluster_arn"] == "k3d-gpubox-test"
    assert got["cluster_server"].startswith("https://127.0.0.1:")
    assert len(got["cluster_ca_sha256"]) == 64
    kube.pin(k3d_cluster.admin_context, got)


def test_a_missing_namespace_is_refused_at_plan(k):
    """Trial 15: the plan's reads refuse a namespace the cluster doesn't have, before any approval."""
    from gpubox.targets.eks import preflight

    assert preflight.namespace_missing(k) is None
    e = preflight.namespace_missing(kube.Kube(k.context, "gpubox-test-none"))
    assert e is not None and e.code == "namespace-missing"
    assert f"kubectl --context {k.context} create namespace gpubox-test-none" in e.fix and "`default`" in e.fix


def test_the_identity_probe_stays_gated_and_takes_a_pod_bound_token(k):
    """pod_role.ready's probe (real run 2: eks-auth wants a token with a kubernetes.io/pod claim): the API server
    takes it, the scheduler leaves it gated, so nothing pulls or runs, and a ServiceAccount token binds to it."""
    import base64
    import json

    from gpubox.targets.eks import pod_role

    sa = {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": "gpubox-t-probe"}}
    probe = pod_role.probe_pod("t-probe", "gpubox-t-probe")
    name = probe["metadata"]["name"]
    k.apply([sa])
    k.apply([probe])
    try:
        got = k.get("pod", name)
        assert got["status"]["phase"] == "Pending" and not got["spec"].get("nodeName"), got["status"]
        token = (
            k.run(
                "create",
                "token",
                "gpubox-t-probe",
                f"--audience={pod_role.AUDIENCE}",
                "--duration=600s",
                "--bound-object-kind=Pod",
                f"--bound-object-name={name}",
                f"--bound-object-uid={got['metadata']['uid']}",
            )
            .decode()
            .strip()
        )
        body = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        assert claims["aud"] == [pod_role.AUDIENCE] and claims["kubernetes.io"]["pod"]["name"] == name, claims
    finally:
        k.delete("pod", name)
        k.delete("serviceaccount", "gpubox-t-probe")

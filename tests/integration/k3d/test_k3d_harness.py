"""The harness's namespace lifecycle on the real k3d cluster, in every `make test-k3d` run (Task 1 review, minor 4): a
foreign namespace is refused and left as it is, and a delete held by a finalizer times out naming it, then finishes
without a second DELETE, and the EKS tier's confinement (Task 8, ruling 23) holds on real RBAC. The spike's S9 checks
the UID precondition and the leftover reap."""

from __future__ import annotations

import json
import time

import pytest

from gpubox.targets.eks import kube, preflight
from tests.harness import kube_harness as kh

pytestmark = pytest.mark.network
NS = kh.NAMESPACE


def gone(c: kh.Cluster, seconds: float = 120) -> bool:
    end = time.monotonic() + seconds
    while kh.namespace_doc(c) is not None:
        if time.monotonic() > end:
            return False
        time.sleep(2)
    return True


def test_a_foreign_namespace_is_refused_and_left_as_it_is(k3d_cluster):
    c = k3d_cluster
    foreign = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NS}}  # no harness labels
    uid = json.loads(
        kh._admin(c, "create", "--filename=-", "--output=json", input=json.dumps(foreign).encode()).stdout
    )["metadata"]["uid"]
    try:
        with pytest.raises(kh.Refused, match="isn't the harness's"):
            kh.create_namespace(c, kh.new_run())
        with pytest.raises(kh.Refused, match="left as it is"):
            kh.delete_namespace(c, uid, kh.new_run())
        assert (kh.namespace_doc(c) or {})["metadata"]["uid"] == uid  # untouched
    finally:
        kh.delete_if_uid(c, uid)  # the test made it, so the test deletes it
        assert gone(c)


def test_a_delete_held_by_a_finalizer_times_out_naming_it_then_finishes(k3d_ns):
    c, run = k3d_ns
    uid = (kh.namespace_doc(c) or {})["metadata"]["uid"]
    held = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "held", "finalizers": ["gpubox.test/hold"]}}
    kh.kubectl(c, "create", "--filename=-", namespace=NS, input=json.dumps(held).encode())
    with pytest.raises(RuntimeError, match="still there 10 s after its delete: finalizers"):
        kh.delete_namespace(c, uid, run, deadline_s=10)
    assert (kh.namespace_doc(c) or {})["status"]["phase"] == "Terminating"
    kh.kubectl(
        c, "patch", "configmap", "held", "--type=merge", '--patch={"metadata": {"finalizers": null}}', namespace=NS
    )
    kh.delete_namespace(c, uid, run)  # Terminating already: no second DELETE (a 409), it only waits
    assert kh.namespace_doc(c) is None


def test_the_confinement_holds_the_runner_to_the_namespace_with_gpubox_s_rights(k3d_ns, monkeypatch):
    """confine on our own cluster, as on the shared one: the runner's kubeconfig pins like the admin's, holds every
    right gpubox's plan checks in `gpubox-test` and no write on RBAC, the quota, the policy or Services, reads nothing
    outside it (confine's own self-check), and the harness's admin reads see only its own Role."""
    c, run = k3d_ns
    confined = kh.confine(c, run)
    monkeypatch.setenv("KUBECONFIG", str(c.kubeconfig))
    admin = kube.cluster_of(c.admin_context)
    monkeypatch.setenv("KUBECONFIG", str(confined.confined))
    assert kube.cluster_of(kh.CONFINED_CONTEXT) == admin
    runner = kube.Kube(kh.CONFINED_CONTEXT, NS)
    assert all(runner.can_i(verb, resource) for verb, resource in preflight.RIGHTS)
    for verb, resource in (
        ("create", "roles.rbac.authorization.k8s.io"),
        ("delete", "resourcequotas"),
        ("delete", "networkpolicies.networking.k8s.io"),
        ("create", "services"),
    ):
        assert not runner.can_i(verb, resource), (verb, resource)
    assert kh.admin_names(confined, "roles.rbac.authorization.k8s.io") == [kh.RUNNER]
    assert kh.admin_names(confined, "ingresses.networking.k8s.io") == []
    assert kh.admin_names(confined, "gateways.gateway.networking.k8s.io") in (None, [])
    quota = json.loads(
        kh.kubectl(confined, "get", "resourcequota", "private-only", "--output=json", namespace=NS).stdout
    )
    assert preflight.private_quota([quota]) and quota["spec"]["hard"]["requests.nvidia.com/gpu"] == "0"

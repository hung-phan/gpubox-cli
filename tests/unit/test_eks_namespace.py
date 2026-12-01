"""The namespace a plan on a gpubox-made cluster makes (targets/eks/namespace.py; trial 16): the pure parts. The reads and
the create against a real cluster are tests/integration/k3d/test_k3d_namespace.py's and the cluster tier's."""

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.eks import namespace
from gpubox.targets.eks.kube import Kube
from gpubox.targets.eks.plan.lifecycle import records


def _plan(ns: str = "gpubox-test") -> dict:
    req = {
        "kind": "namespace",
        "name": ns,
        "action": "create",
        "api": "kubectl:create",
        "request": namespace.manifest(ns),
    }
    return {"namespace": ns, "requests": [req]}


def test_the_manifest_is_a_namespace_labelled_as_gpubox_s():
    m = namespace.manifest("gpubox-test")
    assert m == {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {"name": "gpubox-test", "labels": {"app.kubernetes.io/managed-by": "gpubox"}},
    }


def test_another_cluster_s_plan_makes_nothing_and_reads_nothing():
    assert namespace.plan(Kube("ctx", "ns"), False) == ([], [])  # no kubectl call: the cluster isn't gpubox's


def test_the_plan_s_request_is_found_by_its_api_and_a_stop_or_start_leaves_it_out():
    plan = _plan()
    assert namespace.planned(plan) is plan["requests"][0] and namespace.planned({"requests": []}) is None
    rs = {"kind": "rayservice", "name": "x", "action": "create", "api": "kubectl:apply", "request": {}}
    assert [r["kind"] for r in records({"requests": [*plan["requests"], rs]}, "dep")] == ["rayservice"]


@pytest.mark.parametrize(
    "edit",
    [
        {"name": "kube-system"},
        {"action": "delete"},
        {"kind": "serviceaccount"},
        {"request": {**namespace.manifest("gpubox-test"), "metadata": {"name": "gpubox-test", "labels": {"x": "y"}}}},
    ],
)
def test_a_namespace_request_that_isnt_the_plans_own_create_is_refused(edit):
    plan = _plan()
    plan["requests"][0].update(edit)
    with pytest.raises(GpuboxError) as e:
        namespace.lint(plan)
    assert (e.value.cls, e.value.code) == ("preflight", "lint")
    namespace.lint(_plan())
    namespace.lint({"namespace": "x", "requests": []})  # no request: nothing to check

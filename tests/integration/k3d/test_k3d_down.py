"""The EKS down on the real KubeRay operator (M4 plan Task 7, Step 6): deploy, then EksTarget.teardown of an approved
down plan, as gpubox approve runs it. Nothing labelled, no pod and no RayCluster is left, the receipt and the index say
so, and the harness's namespace delete finds nothing to wait for. Review Focus 4 (a killed deploy), a ConfigMap deleted
by hand, and a RayService whose finalizer nobody removes (ruling 17's one exception: the harness scales our own k3d
cluster's KubeRay operator to 0, then back)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox import state, targets
from gpubox.config import UserConfig
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ledger import Ledger, finished
from gpubox.targets.eks import teardown
from gpubox.targets.eks.target import EksTarget, KubeConsent
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import MANAGED, NS, ROOT, create, deploy, full_plan, get, labelled

pytestmark = pytest.mark.network

OPERATOR = ("deployment", "kuberay-operator")


def down_plan(dep: str) -> dict:
    """The full down plan, made the way `gpubox down` makes it: from what is deployed."""
    return targets.make_plan("down", targets.config_for("down", dep), UserConfig.load(), region=None)


def down(dep: str, approve_plan, *, deadline_s: float = teardown.DEADLINE_S) -> dict:
    doc = down_plan(dep)
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    if deadline_s == teardown.DEADLINE_S:  # gpubox approve's own path
        return EksTarget().teardown(doc, approve_plan(doc), em)
    kube = KubeConsent(doc, approve_plan(doc), em).approved()
    return teardown.down(doc, em, kube=kube, deadline_s=deadline_s)


def wait_no_apply(cluster, deadline_s: float = 60) -> None:
    """Until no process is a kubectl apply on this cluster's context (read from /proc, never pgrep)."""
    end = time.monotonic() + deadline_s
    while any(
        applying(pid, cluster.admin_context) for pid in (p.name for p in Path("/proc").iterdir()) if pid.isdigit()
    ):
        assert time.monotonic() < end, "a kubectl apply is still running"
        time.sleep(0.2)


def applying(pid: str, context: str) -> bool:
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    except OSError:  # gone, or not ours to read
        return False
    return Path(argv[0]).name == "kubectl" and f"--context={context}" in argv and "apply" in argv


def nothing_left(cluster, dep: str) -> None:
    assert labelled(cluster) == []
    assert get(cluster, "pod", f"--selector=gpubox/deployment={dep}")["items"] == []
    assert get(cluster, "raycluster")["items"] == []


@pytest.fixture
def deployed(echo, approve_plan):
    cluster, _home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    return cluster, d, dep


def test_down_leaves_nothing(deployed, approve_plan):
    cluster, _d, dep = deployed
    result = down(dep, approve_plan)
    rec = result["receipt"]
    assert (result["command"], result["target"]) == ("down", "eks")
    assert (rec["v"], rec["usd"], rec["leftovers"]) == (1, "unknown", [])
    assert {(x["kind"], x["name"]) for x in rec["deleted"]} == {
        ("rayservice", f"gpubox-{dep}"),
        ("configmap", f"gpubox-{dep}-code"),
    }
    assert json.loads(state.receipt_path(dep).read_text()) == rec
    nothing_left(cluster, dep)
    assert (state.get_deployment(dep) or {})["state"] == "deleted"
    assert finished(Ledger(state.ledger_path(dep)).replay())
    (last,) = [e for e in read_events(state.events_path(dep)) if e["phase"] == "receipt" and e["status"] == "succeeded"]
    assert last["detail"] == {"deleted": 2, "leftovers": 0, "billable": 0}
    again = down(dep, approve_plan)["receipt"]  # a finished generation: the first down's receipt
    assert again["warnings"] == [teardown.ALREADY_DOWN] and again["deleted"] == rec["deleted"]
    assert (state.get_deployment(dep) or {})["state"] == "deleted"


def test_down_after_a_killed_deploy_leaves_nothing(echo, approve_plan, tmp_path):
    """Review Focus 4: the approved apply runs in a child process, SIGKILLed once the RayService's `intent` is in the
    ledger; down deletes both objects, whichever of them the kill left."""
    cluster, _home, d, dep = echo
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(full_plan(d)))
    child = subprocess.Popen(
        [sys.executable, "-m", "tests.integration.k3d.apply_child", str(path)],
        cwd=ROOT,
        env=os.environ.copy(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    ledger, end = Ledger(state.ledger_path(dep)), time.monotonic() + 300
    try:
        while not any(
            r["kind"] == "intent" and r["resource_kind"] == "rayservice"
            for r in (ledger.records() if ledger.path.exists() else [])
        ):
            assert child.poll() is None, child.stderr.read().decode()[-2000:] if child.stderr else ""
            assert time.monotonic() < end, "the child never recorded the RayService's intent"
            time.sleep(0.05)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait(30)
    wait_no_apply(cluster)  # the killed child's own kubectl apply may still be in flight
    assert any(r.name == f"gpubox-{dep}" for r in ledger.replay().live())  # the RayService is in the plan
    rec = down(dep, approve_plan)["receipt"]
    assert rec["leftovers"] == [] and {x["kind"] for x in rec["deleted"]} == {"rayservice", "configmap"}
    nothing_left(cluster, dep)
    assert finished(ledger.replay()) and (state.get_deployment(dep) or {})["state"] == "deleted"


def test_down_after_a_configmap_was_deleted_by_hand(deployed, approve_plan):
    """The code ConfigMap is gone already, so its delete finds nothing and the ledger still ends `deleted`. A
    ConfigMap that carries the deployment's label but isn't the ledger's is reported as a leftover and left alone."""
    cluster, _d, dep = deployed
    kh.kubectl(cluster, "delete", "configmap", f"gpubox-{dep}-code", namespace=NS)
    stranger = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "data": {"theirs": "keep me"},
        "metadata": {"name": f"gpubox-{dep}-stranger", "namespace": NS, "labels": {"gpubox/deployment": dep}},
    }
    create(cluster, stranger)
    # a same-named object that isn't gpubox's (no label): it replaces the code ConfigMap deleted by hand
    foreign = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "data": {"mine": "keep me too"},
        "metadata": {"name": f"gpubox-{dep}-code", "namespace": NS},
    }
    create(cluster, foreign)
    rec = down(dep, approve_plan)["receipt"]
    assert [(x["kind"], x["name"]) for x in rec["deleted"]] == [("rayservice", f"gpubox-{dep}")]
    assert {(x["name"]) for x in rec["leftovers"]} == {f"gpubox-{dep}-stranger", f"gpubox-{dep}-code"}
    assert get(cluster, "configmap", f"gpubox-{dep}-code")["data"] == {"mine": "keep me too"}
    assert get(cluster, "configmap", f"gpubox-{dep}-stranger")["data"] == {"theirs": "keep me"}
    assert (state.get_deployment(dep) or {})["state"] == "deleted"  # non-billable: down exits 0
    assert get(cluster, "rayservice", MANAGED)["items"] == []
    for name in ("stranger", "code"):
        kh.kubectl(cluster, "delete", "configmap", f"gpubox-{dep}-{name}", namespace=NS)


def operator_replicas(cluster, n: int | None = None) -> int:
    """The KubeRay operator Deployment's replicas (scaled to `n` first, when given), as the harness's one admin
    exception on our own k3d cluster (refuse_namespace(..., operator=True))."""
    kind, name = OPERATOR
    if n is not None:
        kh.kubectl(
            cluster,
            "patch",
            kind,
            name,
            "--type=merge",
            f"--patch={json.dumps({'spec': {'replicas': n}})}",
            namespace=kh.OPERATOR_NAMESPACE_K3D,
            operator=True,
        )
    doc = kh.kubectl(cluster, "get", kind, name, "--output=json", namespace=kh.OPERATOR_NAMESPACE_K3D, operator=True)
    return json.loads(doc.stdout)["spec"]["replicas"]


def operator_pods(cluster) -> list[dict]:
    out = kh.kubectl(cluster, "get", "pod", "--output=json", namespace=kh.OPERATOR_NAMESPACE_K3D, operator=True)
    return [p for p in json.loads(out.stdout)["items"] if p["metadata"]["name"].startswith("kuberay-operator-")]


def wait_operator(cluster, up: bool) -> None:
    end = time.monotonic() + 180
    while bool([p for p in operator_pods(cluster) if (p["status"].get("phase") == "Running") or not up]) != up:
        assert time.monotonic() < end, f"the operator didn't {'start' if up else 'stop'} in 3 min"
        time.sleep(2)


def test_a_stuck_finalizer_is_reported_not_waited_forever(deployed, approve_plan):
    """With no operator to remove its finalizer the RayService stays: down says finalizer-stuck within its deadline,
    naming the finalizer, and leaves the deployment down-incomplete. Once the operator is back, a second down finishes,
    so the namespace delete never waits on the finalizer (review I14)."""
    cluster, _d, dep = deployed
    replicas = operator_replicas(cluster)
    try:
        operator_replicas(cluster, 0)
        wait_operator(cluster, up=False)
        start = time.monotonic()
        with pytest.raises(GpuboxError) as e:
            down(dep, approve_plan, deadline_s=60)
        took = time.monotonic() - start
        print("FINALIZER-STUCK", json.dumps({"seconds": round(took, 1)}), e.value.cause)
        assert (e.value.cls, e.value.code) == ("teardown", "finalizer-stuck") and e.value.emitted
        assert "ray.io/rayservice-finalizer" in e.value.cause and "never removes finalizers" in e.value.fix
        assert took < 120
        assert (state.get_deployment(dep) or {})["state"] == "down-incomplete"
        assert get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]["deletionTimestamp"]  # deleting, not removed
        assert not finished(Ledger(state.ledger_path(dep)).replay())
    finally:
        operator_replicas(cluster, replicas)
        wait_operator(cluster, up=True)
    rec = down(dep, approve_plan)["receipt"]
    assert rec["leftovers"] == []
    nothing_left(cluster, dep)
    assert (state.get_deployment(dep) or {})["state"] == "deleted" and finished(Ledger(state.ledger_path(dep)).replay())

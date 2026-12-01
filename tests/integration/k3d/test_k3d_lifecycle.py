"""EKS stop and start on the real KubeRay operator (M4b plan Task 3, ruling 26): stop deletes the RayService as down
does and keeps the code ConfigMap; start creates it again from plan.json's request (idle off's, when idle ran last),
and a start at zero writes nothing and only sends its smoke, which wakes a worker. Each command runs through the CLI
and files its plan (exit 3); the person's approval runs as `gpubox approve` runs it: the consent claim, then the one
apply of the claimed plan (consent.PendingPlan.run_claimed)."""

from __future__ import annotations

import json
import time

import pytest
import yaml

from gpubox import consent, state, targets
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ledger import Ledger
from gpubox.targets.eks import kube, rayservice
from tests.harness import kube_harness as kh
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import deploy, full_plan, get, labelled
from tests.integration.k3d.test_k3d_down import down, nothing_left
from tests.integration.k3d.test_k3d_idle import TO_ZERO_S, approved, filed, indexed, smoke_done, status, until

pytestmark = pytest.mark.network


def gated(home, d, dep: str, command: str) -> dict:
    """`gpubox stop|start` as the agent runs it: exit 3 and a pending plan, which this returns."""
    r = run(home, command, "--dir", str(d), "--json")
    assert r.exit_code == 3, r.stdout + r.stderr
    return [p for p in consent.list_pending() if p["deployment"] == dep and p["plan"]["command"] == command][-1]["plan"]


def claimed(doc: dict) -> dict:
    """The person approves the filed plan as `gpubox approve` does: under the apply lock, the consent claim (its
    `consent succeeded`), then the one apply of the claimed plan."""
    dep = doc["deployment"]
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    lock = consent.ApplyLock(dep).acquire()
    pending = consent.PendingPlan(dep, doc["plan_hash"])
    approval, rec = pending.begin_apply(via="fixture", emitter=em)
    return pending.run_claimed(targets.get("eks"), rec, approval, em, lock, bug=repr)


def ran(dep: str) -> list[str]:
    """The phases that succeeded in the last command's run, from its `plan` on (state events aside); none failed."""
    evs = read_events(state.events_path(dep))
    first = max(i for i, e in enumerate(evs) if e["phase"] == "plan" and e["status"] == "started")
    assert [e for e in evs[first:] if e["status"] == "failed"] == []
    return [e["phase"] for e in evs[first:] if e["status"] == "succeeded" and e["phase"] != "state"]


def detail(dep: str, phase: str) -> dict:
    return [
        e["detail"] for e in read_events(state.events_path(dep)) if e["phase"] == phase and e["status"] == "succeeded"
    ][-1]


def min_replicas(rs: dict) -> int:
    (d,) = yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]["deployments"]
    return d["autoscaling_config"]["min_replicas"]


def invoked(home, d) -> dict:
    r = run(home, "invoke", "--data", '{"x": 1}', "--dir", str(d), "--json")
    return json.loads(r.stdout)


def serving(home, d) -> dict:
    """Status once the start's worker shows ready (its readiness probe can pass a few seconds after the smoke)."""
    got, _ = until(lambda: status(home, d), lambda s: s["state"] == "serving", 120, 5)
    return got


def test_stop_removes_the_cluster_and_start_brings_it_back(echo, approve_plan):
    cluster, home, d, dep = echo
    rs_name, cm_name = f"gpubox-{dep}", f"gpubox-{dep}-code"
    deploy(full_plan(d), approve_plan)
    approved(filed(home, d, dep, "off"))  # so start must create idle off's request (I5)
    code_version = get(cluster, "configmap", cm_name)["metadata"]["resourceVersion"]
    old_uid = get(cluster, "rayservice", rs_name)["metadata"]["uid"]
    # 1. stop: no RayService, RayCluster or pod; the ConfigMap as it was; stopped, and invoke sends nothing
    stop = gated(home, d, dep, "stop")
    assert [w["code"] for w in stop["warnings"]] == ["eks-stop"]  # stop plans carry no one-worker note (43108745)
    assert claimed(stop) == {"command": "stop", "deployment": dep, "target": "eks", "deleted": 1}
    assert ran(dep) == ["plan", "consent", "stop"]
    assert get(cluster, "rayservice")["items"] == [] and get(cluster, "raycluster")["items"] == []
    assert get(cluster, "pod", f"--selector=gpubox/deployment={dep}")["items"] == []
    assert get(cluster, "configmap", cm_name)["metadata"]["resourceVersion"] == code_version
    assert labelled(cluster) == [f"configmap/{cm_name}"]
    assert (status(home, d)["state"], indexed(dep)) == ("stopped", "stopped")
    err = invoked(home, d)["error"]
    assert (err["code"], err["fix"]) == ("zero-copies", "run `gpubox start` (needs consent)")
    # 2. start: a new RayService from idle off's request, its generation recorded, serving, and invoke answers
    start = gated(home, d, dep, "start")
    assert [(r["kind"], r["action"]) for r in start["requests"]][:2] == [
        ("configmap", "none"),
        ("rayservice", "create"),
    ]
    assert claimed(start) == {"command": "start", "deployment": dep, "target": "eks", "idle": "off"}
    assert ran(dep) == ["plan", "consent", "start", "smoke"]
    assert detail(dep, "start")["reused"] is False and 200 <= detail(dep, "smoke")["http_status"] < 300
    live = get(cluster, "rayservice", rs_name)
    assert live["metadata"]["uid"] != old_uid and min_replicas(live) == 1
    assert Ledger(state.ledger_path(dep)).replay().settings[rayservice.GENERATION] == {
        "kind": "rayservice",
        "uid": live["metadata"]["uid"],
        "generation": live["metadata"]["generation"],
    }
    assert get(cluster, "configmap", cm_name)["metadata"]["resourceVersion"] == code_version  # reused, not applied
    # right after the start, with no wait of the test's own: start's smoke phase waited for KubeRay's ready count
    assert invoked(home, d)["body"] == {"payload": {"x": 1}}
    assert status(home, d)["workers"] == {"ready": 1, "desired": 1} and indexed(dep) == "serving"
    # 3. down leaves nothing; its receipt lists the RayService (the last one's delete) and the ConfigMap
    rec = down(dep, approve_plan)["receipt"]
    assert {(x["kind"], x["name"]) for x in rec["deleted"]} == {("rayservice", rs_name), ("configmap", cm_name)}
    assert rec["leftovers"] == []
    nothing_left(cluster, dep)
    print(
        "LIFECYCLE",
        json.dumps(
            {
                "stop_s": detail(dep, "stop")["seconds"],
                "start_s": detail(dep, "start")["seconds"],
                "smoke_s": detail(dep, "smoke")["seconds"],
            }
        ),
    )


def test_down_after_stop_leaves_nothing(echo, approve_plan):
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    claimed(gated(home, d, dep, "stop"))
    again = gated(home, d, dep, "stop")  # nothing left to stop: no request, and it still ends `stopped`
    assert (again["requests"], again["warnings"][0]["code"]) == ([], "already-stopped")
    assert claimed(again)["deleted"] == 0 and indexed(dep) == "stopped"
    rec = down(dep, approve_plan)["receipt"]
    assert {(x["kind"], x["name"]) for x in rec["deleted"]} == {
        ("rayservice", f"gpubox-{dep}"),
        ("configmap", f"gpubox-{dep}-code"),
    }
    assert rec["leftovers"] == [] and indexed(dep) == "deleted"
    nothing_left(cluster, dep)


def test_start_wakes_a_deployment_at_zero(echo, approve_plan):
    """About 18 min: the deploy, then Serve's 900 s, the autoscaler's 60 s and slack until scaled-to-zero. Start
    writes nothing (the RayService's uid and generation stay), and its smoke wakes the worker."""
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    since = time.time() - smoke_done(dep)
    until(lambda: status(home, d), lambda s: s["state"] == "scaled-to-zero", TO_ZERO_S - since, 15)
    before = get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]
    start = gated(home, d, dep, "start")
    assert start["requests"] == [] and [w["code"] for w in start["warnings"]][:2] == ["eks-start-wakes", "eks-idle"]
    assert claimed(start) == {"command": "start", "deployment": dep, "target": "eks", "idle": "on"}
    assert ran(dep) == ["plan", "consent", "start", "smoke"]
    assert detail(dep, "start")["reused"] is True and 200 <= detail(dep, "smoke")["http_status"] < 300
    after = get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]
    assert (after["uid"], after["generation"]) == (before["uid"], before["generation"])
    assert serving(home, d)["state"] == "serving"
    print("WAKE", json.dumps({"smoke_s": detail(dep, "smoke")["seconds"], "attempts": detail(dep, "smoke")["attempt"]}))


def test_the_ready_wait_times_out_naming_the_count(k3d_ns, monkeypatch):
    """Review M3: workers_ready driven on the real API (READY_S lowered): a deployment KubeRay has no cluster for is
    counted 0 of 1, and the timeout says so with the probe fix, as start's smoke phase reports it."""
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    monkeypatch.setattr(rayservice, "READY_S", 3)
    ctx = cluster.admin_context
    plan = {"deployment": "app-a1b2c3", "context": ctx, **kube.cluster_of(ctx)}
    t0 = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        rayservice.workers_ready(kube.Kube(ctx, kh.NAMESPACE), plan)
    assert (e.value.cls, e.value.code) == ("health", "timeout") and time.monotonic() - t0 >= 3
    assert e.value.cause == "KubeRay counted 0 of 1 workers ready 3 s after the smoke passed"
    assert e.value.fix == "kubectl describe the worker pod: its readiness probe says why"

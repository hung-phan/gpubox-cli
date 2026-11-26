"""EKS redeploys on the real KubeRay operator (M4b plan Task 4; rulings 30, 31 and 38): a code edit redeploys in place,
on the same RayCluster, after the kubelet's mount sync, and its smoke passes only on the new code; a new file or a
tolerations change is KubeRay's NewCluster upgrade, which the deploy follows to the switch; a foreign edit is taken back
by a deploy whose card names it; a new cluster the namespace quota has no room for, and an in-place edit of an app
deployed with a runtime copy from before M4b, are refused at plan; a redeploy that fails before its proof leaves no
false foreign edit; and an unchanged deploy at zero workers waits for no pod. Each redeploy files its plan through the
CLI (exit 3) and runs as `gpubox approve` runs it (test_k3d_lifecycle.claimed). The in-place redeploy's seconds go into
docs/spikes/m4/k3d-m4b.json under `redeploy`."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from fractions import Fraction

import pytest
import yaml

from gpubox import config, consent, state
from gpubox.config import APP_FILE
from gpubox.errors import GpuboxError
from gpubox.events import FLOWS, Emitter, read_events
from gpubox.ledger import Ledger
from gpubox.targets.eks import preflight, rayservice, status as eks_status
from gpubox.targets.eks.kube import Kube
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.workload import DeployFlow
from gpubox.targets.eks.workloads import workload_for
from tests.harness import kube_harness as kh
from tests.harness.helpers import write_function
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import NS, create, deploy, full_plan, get, quota
from tests.integration.k3d.test_k3d_down import operator_replicas, wait_operator
from tests.integration.k3d.test_k3d_idle import TO_ZERO_S, filed, indexed, raycluster, status, until
from tests.integration.k3d.test_k3d_lifecycle import claimed, detail, invoked, serving
from tests.integration.k3d.test_spike_m4b import EVIDENCE

pytestmark = pytest.mark.network

TOLERATION = {"key": "gpubox-test", "operator": "Exists", "effect": "NoSchedule"}
OLD_GONE_S = 600


def called(home, d) -> dict:
    """gpubox invoke's body, once status says serving (invoke refuses a worker whose readiness hasn't passed yet)."""
    serving(home, d)
    out = invoked(home, d)
    assert "body" in out, out
    return out["body"]


def predict(d, body: str) -> None:
    src = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(write_function(src, "predict", body))


def redeploy_filed(home, d, dep: str) -> dict:
    """`gpubox deploy` as the agent runs it: exit 3 and a pending plan, which this returns."""
    r = run(home, "deploy", "--dir", str(d), "--json")
    assert r.exit_code == 3, r.stdout + r.stderr
    return [p for p in consent.list_pending() if p["deployment"] == dep and p["plan"]["command"] == "deploy"][-1][
        "plan"
    ]


def ran(dep: str) -> list[str]:
    """test_k3d_lifecycle.ran for a redeploy: the phases that succeeded from its `plan` on, none failed but the first
    deploy's pending plan, which filing the redeploy supersedes."""
    evs = read_events(state.events_path(dep))
    first = max(i for i, e in enumerate(evs) if e["phase"] == "plan" and e["status"] == "started")
    failed = [e for e in evs[first:] if e["status"] == "failed" and (e.get("error") or {}).get("code") != "superseded"]
    assert failed == [], failed
    return [e["phase"] for e in evs[first:] if e["status"] == "succeeded" and e["phase"] != "state"]


def rayservice_of(doc: dict) -> dict:
    (rs,) = [r for r in doc["requests"] if r["kind"] == "rayservice"]
    return rs


def codes(doc: dict) -> list[str]:
    return [w["code"] for w in doc["warnings"]]


def active(cluster, dep: str) -> str:
    return get(cluster, "rayservice", f"gpubox-{dep}")["status"]["activeServiceStatus"]["rayClusterName"]


def clusters(cluster) -> set[str]:
    return {rc["metadata"]["name"] for rc in get(cluster, "raycluster")["items"]}


def record(answer: dict) -> None:
    doc = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {}
    doc["redeploy"] = {"kuberay": kh.KUBERAY_VERSION, **answer}
    EVIDENCE.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def new_cluster(cluster, home, d, dep: str) -> tuple[str, str]:
    """A filed redeploy that is a NewCluster upgrade, approved: (the old cluster's name, the new one's), once the
    deploy followed the switch and KubeRay removed the old cluster."""
    old = raycluster(cluster)["metadata"]["name"]
    doc = redeploy_filed(home, d, dep)
    assert (rayservice_of(doc)["action"], rayservice_of(doc)["flow"]) == ("update", "eks-deploy")
    assert "eks-new-cluster" in codes(doc), codes(doc)
    claimed(doc)
    assert ran(dep) == FLOWS["eks-deploy"]
    new = active(cluster, dep)
    assert new != old
    until(lambda: clusters(cluster), lambda names: names == {new}, OLD_GONE_S, 10)
    assert called(home, d) == {"payload": {"x": 1}}
    return old, new


def test_a_code_edit_redeploys_in_place(echo, approve_plan):
    cluster, home, d, dep = echo
    predict(d, '    return {"v": 1}')
    deploy(full_plan(d), approve_plan)
    assert called(home, d) == {"v": 1}
    rc = raycluster(cluster)["metadata"]
    predict(d, '    return {"v": 2}')
    doc = redeploy_filed(home, d, dep)
    assert [r["action"] for r in doc["requests"][:2]] == ["update", "update"]
    assert rayservice_of(doc)["flow"] == "eks-code-redeploy" and "eks-in-place" in codes(doc), codes(doc)
    seen: list[tuple[str, str | None]] = []
    done = threading.Event()

    def watch() -> None:  # gpubox status's own function, every 5 s, as an agent polls it during the apply
        while not done.wait(5):
            seen.append((eks_status.status(dep)["state"], indexed(dep)))

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    t0 = time.monotonic()
    try:
        claimed(doc)
    finally:
        took = round(time.monotonic() - t0, 1)
        done.set()
        watcher.join(30)
    assert ran(dep) == FLOWS["eks-code-redeploy"]  # no serve-deploy-failed, nothing failed
    assert detail(dep, "apply")["mount_sync_s"] == rayservice.MOUNT_SYNC_S
    same = raycluster(cluster)["metadata"]
    assert (same["name"], same["uid"]) == (rc["name"], rc["uid"])  # in place: no second RayCluster
    assert called(home, d) == {"v": 2}
    assert seen and not any("failed" in pair for pair in seen), seen
    assert indexed(dep) == "serving"
    bound = rayservice.MOUNT_SYNC_S + 60  # the brief's: about the mount sync plus 60 s
    record({"approval_to_ready_s": took, "mount_sync_s": rayservice.MOUNT_SYNC_S, "bound_s": bound})
    print("REDEPLOY-IN-PLACE", json.dumps({"seconds": took, "polls": len(seen)}))
    assert took < bound, took


def test_a_new_file_makes_a_new_cluster(echo, approve_plan):
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    (d / "app" / "extra.py").write_text("X = 1\n")
    new_cluster(cluster, home, d, dep)


def test_deploy_takes_back_a_foreign_edit(echo, approve_plan):
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    live = get(cluster, "rayservice", f"gpubox-{dep}")
    serve = yaml.safe_load(live["spec"]["serveConfigV2"])
    serve["applications"][0]["runtime_env"]["env_vars"]["EDITED"] = "by hand"
    patch = json.dumps({"spec": {"serveConfigV2": yaml.safe_dump(serve, sort_keys=False)}})
    kh.kubectl(cluster, "patch", f"rayservice/gpubox-{dep}", "--type=merge", f"--patch={patch}", namespace=NS)
    doc = redeploy_filed(home, d, dep)
    rs = rayservice_of(doc)
    assert (rs["action"], rs["flow"]) == ("update", "eks-code-redeploy")  # the same cluster: in place (review I2)
    (taken,) = [w for w in doc["warnings"] if w["code"] == "foreign-edit"]
    assert "this deploy overwrites: spec.serveConfigV2;" in taken["message"], taken
    assert "stay as that edit left them" in taken["message"] and "eks-in-place" in codes(doc)
    claimed(doc)
    assert ran(dep) == FLOWS["eks-code-redeploy"]
    assert detail(dep, "apply")["mount_sync_s"] == 0  # the same code: no mount to wait for
    after = get(cluster, "rayservice", f"gpubox-{dep}")
    assert after["spec"]["serveConfigV2"] == rs["request"]["spec"]["serveConfigV2"]  # gpubox's again
    recorded = Ledger(state.ledger_path(dep)).replay().settings[rayservice.GENERATION]
    assert recorded == {
        "kind": "rayservice",
        "uid": after["metadata"]["uid"],
        "generation": after["metadata"]["generation"],
    }
    assert after["metadata"]["generation"] > live["metadata"]["generation"]
    filed(home, d, dep, "off")  # plans with no foreign-edit refusal


def test_a_tolerations_change_makes_a_new_cluster(echo, approve_plan):
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    cfg = config.load_app(d / APP_FILE)
    assert cfg.eks is not None
    (d / APP_FILE).write_text(
        config.dump_app(dataclasses.replace(cfg, eks=dataclasses.replace(cfg.eks, tolerations=[TOLERATION])))
    )
    _old, new = new_cluster(cluster, home, d, dep)
    rc = get(cluster, "raycluster", new)
    (worker,) = rc["spec"]["workerGroupSpecs"]
    assert TOLERATION in worker["template"]["spec"]["tolerations"]
    assert "tolerations" not in rc["spec"]["headGroupSpec"]["template"]["spec"]


def test_a_cluster_change_that_cannot_fit_is_refused_at_plan(echo, approve_plan):
    """The head 2 (render.HEAD_CPU), the autoscaler 0.5 and the worker 2 use 4.5 of the quota's 5 CPUs: no room for a
    second cluster."""
    cluster, _home, d, _dep = echo
    deploy(full_plan(d), approve_plan)
    create(cluster, quota("cpu", {"requests.cpu": "5"}))
    until(
        lambda: (get(cluster, "resourcequota", "cpu").get("status") or {}).get("used") or {},
        lambda used: preflight.parse_quantity(used.get("requests.cpu", "0")) == Fraction(9, 2),
        60,
        2,
    )
    (d / "app" / "extra.py").write_text("X = 1\n")
    with pytest.raises(GpuboxError) as e:
        full_plan(d)
    assert (e.value.cls, e.value.code) == ("preflight", "quota-too-small") and "requests.cpu" in e.value.cause
    assert "an outage" in e.value.fix


def test_a_stale_runtime_copy_refuses_an_in_place_redeploy(echo, approve_plan):
    """A deployment an older gpubox made: its plan.json's bundle record has no gpubox_serve/stamp.py (review M1), so an
    in-place code edit is refused, before any write; an edit of the runtime copy itself is not (its bundle check
    stays)."""
    cluster, _home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    routes = d / "app" / "gpubox_serve" / "routes.py"
    routes.write_text(routes.read_text() + "# the app's own edit\n")
    predict(d, '    return {"v": 2}')
    assert rayservice_of(full_plan(d))["flow"] == "eks-code-redeploy"  # an edited copy with the check: in place
    deployed = state.last_plan(dep) or {}
    for r in deployed["requests"]:
        if r["kind"] == "bundle":
            r["request"]["FileSha256"].pop(deploy_plan.STAMP_FILE)
    state.atomic_write_json(state.plan_path(dep), deployed)
    before = get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]["generation"]
    with pytest.raises(GpuboxError) as e:
        full_plan(d)
    assert (e.value.code, e.value.fix) == ("eks-runtime-stale", deploy_plan.STALE_FIX), e.value
    assert "the deployed bundle's" in e.value.cause
    assert get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]["generation"] == before  # nothing written


def test_a_redeploy_that_fails_before_its_proof_leaves_no_foreign_edit(echo, approve_plan, monkeypatch):
    """Review I1, on test_k3d_force's model: with the KubeRay operator scaled to 0 (our own k3d cluster), an in-place
    redeploy's forced apply lands (gpubox.toml's idle turned off: serveConfigV2 alone, the ConfigMap as it is) and
    Serve's wait times out before prove. The generation that landed is on record already, so once the operator is
    back the next idle and the next deploy plan with no foreign-edit."""
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    cfg = config.load_app(d / APP_FILE)
    (d / APP_FILE).write_text(config.dump_app(dataclasses.replace(cfg, idle="off")))  # [env] is SageMaker's only
    doc = full_plan(d)
    assert ([r["action"] for r in doc["requests"][:2]], rayservice_of(doc)["flow"]) == (
        ["none", "update"],
        "eks-code-redeploy",
    )
    replicas = operator_replicas(cluster)
    monkeypatch.setattr(rayservice, "START_S", 30)
    try:
        operator_replicas(cluster, 0)
        wait_operator(cluster, up=False)
        with pytest.raises(GpuboxError) as e:
            deploy(doc, approve_plan)
        assert (e.value.cls, e.value.code) == ("health", "timeout"), e.value
        live = get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]
        recorded = Ledger(state.ledger_path(dep)).replay().settings[rayservice.GENERATION]
        assert (recorded["uid"], recorded["generation"]) == (live["uid"], live["generation"])  # before the wait
    finally:
        operator_replicas(cluster, replicas)
        wait_operator(cluster, up=True)
    filed(home, d, dep, "off")  # exit 3: no foreign-edit
    assert "foreign-edit" not in codes(full_plan(d))


def test_an_unchanged_deploy_at_zero_waits_for_no_pod(echo, approve_plan):
    """Review I2: 16 minutes after a deploy the worker is gone; an unchanged deploy then skips the pod waits, and its
    smoke wakes the worker, as a start's does at zero."""
    _cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    until(lambda: status(home, d), lambda s: s["state"] == "scaled-to-zero", TO_ZERO_S, 15)
    doc = full_plan(d)
    assert ({r["action"] for r in doc["requests"]}, codes(doc)[-1]) == ({"none"}, "eks-unchanged")
    first = len(read_events(state.events_path(dep)))
    deploy(doc, approve_plan)
    evs = read_events(state.events_path(dep))[first:]  # the first deploy's pending plan is superseded, as in ran()
    assert [e for e in evs if e["status"] == "failed" and (e.get("error") or {}).get("code") != "superseded"] == []
    assert [e["phase"] for e in evs if e["status"] == "succeeded" and e["phase"] != "state"] == [
        "bundle",
        "apply-check",
        "stage-weights",
        "apply",
        "serve-deploy",
        "smoke",
        "ready",
    ]
    assert indexed(dep) == "serving"


def test_a_deploy_that_fails_at_apply_check_leaves_plan_json_and_idle_plans_from_it(echo, approve_plan):
    """Final review I1: a redeploy refused at apply-check (here the live RayService moved since its plan, by an
    approved idle off; rayservice.deploy driven directly, since consent's own re-render would refuse it first) leaves
    plan.json at the last applied plan, so the next idle replays that one's RayService, never the refused plan's
    code."""
    cluster, home, d, dep = echo
    predict(d, '    return {"v": 1}')
    deploy(full_plan(d), approve_plan)
    predict(d, '    return {"v": 2}')
    edit = full_plan(d)
    off = filed(home, d, dep, "off")
    claimed(off)
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        DeployFlow(edit, em, kube=Kube(cluster.admin_context, NS)).run(workload_for(edit))
    assert e.value.code == "plan-changed" and e.value.cause.startswith("the live RayService changed after the plan")
    assert (state.last_plan(dep) or {})["plan_hash"] == off["plan_hash"]
    on = filed(home, d, dep, "on")
    assert (
        RayServiceView(rayservice_of(on)["request"]).served_bundles
        == RayServiceView(rayservice_of(off)["request"]).served_bundles
    )
    assert (
        RayServiceView(rayservice_of(on)["request"]).served_bundles
        != RayServiceView(rayservice_of(edit)["request"]).served_bundles
    )
    assert called(home, d) == {"v": 1}

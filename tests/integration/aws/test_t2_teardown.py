"""T2: `down` after killed deploys (spec 9.3 fault cases 1 and 2), each deploy a child process (deploy_child.py), and
after a resource was deleted by hand (case 4, the last test below).

1. A deploy is SIGKILLed once its endpoint exists, re-run, and resumes from the ledger to a served request (case 2).
2. The deployment is stopped first (0 copies), so a redeploy with changed code (a new bundle and Model) recreates the
   IC (Task 17A's reason zero-copies: a serving IC would be updated in place), and is SIGKILLed while its new IC is
   Creating. `down` doesn't attempt DeleteInferenceComponent (refused while Creating, M0 (f)): it deletes the endpoint
   directly, re-checks the IC until it's gone, and deletes both Models, the old one the redeploy kept and the new one
   (case 1's teardown rule; a crash-looping container stays covered by M0 (f) and the T0 endpoint-first test).

Cost: one ml.c6i.xlarge for about 18 minutes, about $0.06 (case 4: one more for about 15, about $0.05)."""

import json
import signal
import subprocess
import sys
import time

import pytest

from gpubox import state, targets
from gpubox.config import UserConfig
from gpubox.events import read_events
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.ledger import Ledger
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.aws import t2 as harness


def _statuses(dep: str, kind: str, name: str) -> list[str]:
    """The ledger's intent/created/deleted records for one resource, in order."""
    return [
        r["kind"]
        for r in Ledger(state.ledger_path(dep)).records()
        if (r.get("resource_kind"), r.get("name")) == (kind, name)
    ]


class Child:
    """One deploy_child process, its output in a file (a pipe nobody reads could fill and block it)."""

    def __init__(self, t2, app_dir, label: str):
        self.log = t2.tmp / f"{label}.log"
        with self.log.open("wb") as out:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "tests.integration.aws.deploy_child", str(app_dir)],
                cwd=harness.REPO,
                env=t2.env,
                stdout=out,
                stderr=subprocess.STDOUT,
            )

    def tail(self) -> str:
        return self.log.read_text(errors="replace")[-3000:]

    def alive(self) -> bool:
        return self.proc.poll() is None

    def kill(self) -> None:
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait(30)


def _wait(cond, what: str, timeout_s: float, child: Child | None = None, poll_s: float = 3):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if got := cond():
            return got
        if child is not None:
            assert child.alive(), f"the deploy exited before {what}:\n{child.tail()}"
        time.sleep(poll_s)
    raise TimeoutError(f"no {what} within {timeout_s} s")


@pytest.mark.aws
def test_killed_deploys_resume_then_down_takes_a_creating_ic_with_its_endpoint(t2, approve_plan):
    dep, app_dir = t2.init_hero("stuck")
    name, smc, child = f"gpubox-{dep}", t2.admin.client("sagemaker"), None
    try:
        # 1. SIGKILL the deploy once its endpoint exists (the ledger has its `created`), before any IC.
        child = Child(t2, app_dir, "deploy-1")
        _wait(lambda: "created" in _statuses(dep, "endpoint", name), "the endpoint", 2400, child)
        child.kill()
        assert _statuses(dep, "inference-component", name) == []
        # A plan refuses an endpoint that is still changing (preflight busy), so the resume waits for InService.
        _wait(
            lambda: smc.describe_endpoint(EndpointName=name)["EndpointStatus"] == "InService",
            "endpoint InService",
            1800,
        )
        # Re-run: it resumes from the ledger. Nothing the killed run made is made again, and the deployment serves.
        child = Child(t2, app_dir, "deploy-2")
        assert child.proc.wait(2400) == 0, child.tail()
        resumed = (state.last_plan(dep) or {})["requests"]
        made = ("weights", "model-dir", "model", "endpoint-config", "endpoint")
        assert [r["action"] for r in resumed if r["kind"] in made] == ["none"] * len(made), resumed
        assert _statuses(dep, "endpoint", name) == ["intent", "created"]
        assert _statuses(dep, "inference-component", name) == ["intent", "created"]
        reply = SageMakerCaller.connect(
            dep, user=UserConfig.load(), region=harness.REGION, account=harness.ACCOUNT
        ).call(InvokeRequest(json.dumps(harness.HERO_BODY).encode(), route="/predict"))
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in json.loads(reply.body)["entities"])
        harness.assert_scaling_armed(t2.admin, dep)
        # 2. Stopped first (0 copies: stop deletes the window's actions), so the redeploy (new code: a new bundle and
        # Model) recreates the IC under its name (Task 17A's zero-copies; a serving IC would update in place, keeping
        # fault case 1's Creating IC from this run), SIGKILLed once the new IC is created, while it is still Creating.
        stop = harness.plan("stop", app_dir)
        targets.get("sagemaker").apply(stop, approve_plan(stop), harness.emitter(dep))
        code = app_dir / "app" / "deployment.py"
        code.write_text(code.read_text() + "\n# redeployed\n")
        redeploy = harness.plan("deploy", app_dir)  # what the child will plan and apply
        downtime = [w["message"] for w in redeploy["warnings"] if w["code"] == "update-downtime"]
        assert downtime and downtime[0].startswith("no copy is running"), redeploy["warnings"]
        child = Child(t2, app_dir, "redeploy")
        _wait(lambda: _statuses(dep, "inference-component", name).count("created") == 2, "the new IC", 2400, child)
        child.kill()
        assert smc.describe_inference_component(InferenceComponentName=name)["InferenceComponentStatus"] == "Creating"
        # stop deleted the window's actions, and the redeploy (which deregistered the target) was killed before
        # scaling-armed put the window again: down has no window to delete.
        down = harness.plan("down", app_dir)
        assert [r["kind"] for r in down["resources"]] == [
            "inference-component",
            "endpoint",
            "endpoint-config",
            "model",
            "model",
            "log-group",
            "log-group",
            "model-dir",
            "model-dir",
            "weights",
        ]
        models = {r["name"] for r in down["resources"] if r["kind"] == "model"}
        held = t2.held_by_others(dep, harness.ledger_prefixes(dep))  # other holders at down time, read as admin
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        after = t2.held_by_others(dep, harness.ledger_prefixes(dep))
        stuck = [
            e for e in read_events(state.events_path(dep)) if e["phase"] == "down-delete" and e["status"] == "succeeded"
        ]
        assert stuck[-1]["detail"]["stuck_ic"] is True
        # Review Focus 1: the endpoint went first, and only then was the IC confirmed gone (no IC delete first).
        records = Ledger(state.ledger_path(dep)).records()
        since_down = records[max(i for i, r in enumerate(records) if r["kind"] == "plan" and r["command"] == "down") :]
        gone = [(r["resource_kind"], r["name"]) for r in since_down if r["kind"] == "deleted"]
        assert gone[:2] == [("endpoint", name), ("inference-component", name)], gone
        # down keeps what other holders have (the shared hero weights and bundle). Other tests run beside this one
        # (make test-aws is parallel) and deploy the same hero, so a holder can come or go during the minutes down
        # takes: it keeps every blob held before and after it, and none that nobody held (test_t2_deploy.py, which runs
        # alone, checks the exact set).
        kept = {k["name"] for k in rec["kept"]}
        assert held & after <= kept <= held | after, (held, after, rec["kept"])
        assert {w["code"] for w in rec["warnings"]} <= {"sagemaker-lineage"}, rec
        assert {d["name"] for d in rec["deleted"] if d["kind"] == "model"} == models  # the redeploy's old Model too
        assert rec["leftovers"] == [] and rec["usd_upper_bound"] > 0, rec
        assert t2.standing(dep, harness.gone_prefixes(harness.ledger_prefixes(dep), rec)) == []
    finally:
        if child is not None and child.alive():
            child.kill()
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_down_after_a_tagged_resource_was_deleted_by_hand_names_it_gone_and_leaves_nothing(t2):
    """Spec 9.3 fault case 4: the blank app deploys, then target tracking, which gpubox made and tagged, is deleted as
    admin; `gpubox down` exits 0, the receipt has the policy among what it found already gone (planned, so not left,
    but not among what it deleted, while the endpoint, IC and target are), and the reaper finds nothing."""
    dep, d = t2.init_blank("by-hand")
    try:
        code = (d / "app" / "deployment.py").read_text()
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
        (d / "app" / "deployment.py").write_text(code)
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        policy = f"gpubox-{dep}-tt"
        aas = t2.admin.client("application-autoscaling")
        rid, dim = f"inference-component/gpubox-{dep}", "sagemaker:inference-component:DesiredCopyCount"
        aas.delete_scaling_policy(
            PolicyName=policy, ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=dim
        )
        left = aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=dim)
        assert policy not in {p["PolicyName"] for p in left["ScalingPolicies"]}  # deleted by hand
        planned = harness.plan("down", d)
        assert ("scaling-policy", policy) in {(r["kind"], r["name"]) for r in planned["resources"]}, planned[
            "resources"
        ]
        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
        rec = json.loads(state.receipt_path(dep).read_text())
        deleted = {(x["kind"], x["name"]) for x in rec["deleted"]}
        assert ("scaling-policy", policy) not in deleted, rec  # it was already gone: nothing to delete
        assert {"endpoint", "inference-component", "scalable-target"} <= {k for k, _ in deleted}, rec
        assert rec["leftovers"] == [], rec  # (kept: a bundle another blank test also holds may stay, with its reason)
        gone = [
            r for r in Ledger(state.ledger_path(dep)).records() if r.get("name") == policy and r["kind"] == "deleted"
        ]
        assert gone, "the ledger records the policy gone, not left"
    finally:
        assert t2.reap(dep) == []

import dataclasses
import json

import boto3
import pytest

from gpubox import consent, state, targets
from gpubox.config import APP_FILE, AppConfig, InvokeConfig, TargetName, UserConfig, write_app
from gpubox.errors import GpuboxError
from gpubox.events import STATUS_STATES, Emitter, SchemaError, read_events, validate_doc
from gpubox.invoke.defaults import GENERIC_SMOKE
from gpubox.ledger import Ledger, LedgerState
from gpubox.phases import BILLING_NOTE
from gpubox.targets.base import PlanContext
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import lifecycle
from gpubox.targets.sagemaker.aws import OperatorAws, Stack
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU, IDLE_TAIL_GPU, idle_tail_for, plan_lifecycle
from gpubox.targets.sagemaker.logs import advance, new_lines
from gpubox.targets.sagemaker.render import (
    Live,
    ResourceNames,
    deploy_requests,
    lifecycle_requests,
    lint_names,
    reconcile,
    validate,
)
from gpubox.targets.sagemaker.status import (
    ARMED,
    armed_resources,
    busy_state,
    recorded,
    report,
    scaling_of,
    state_of,
    status,
)
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.targets.sagemaker.writer import LedgeredWriter
from gpubox.targets.smoke import smoke_of
from tests.harness.helpers import GLINER2_FIXTURE
from tests.unit.test_sagemaker_render import inputs

DEP = "gliner2-base-v1-3fa9c2"
PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}


def test_stop_caps_the_target_then_sets_zero_copies():
    reqs = lifecycle_requests(DEP, "stop", has_target=True)
    validate(reqs)
    assert [(r["kind"], r["action"]) for r in reqs] == [
        ("scalable-target", "update"),
        ("inference-component", "update"),
    ]
    assert (reqs[0]["request"]["MinCapacity"], reqs[0]["request"]["MaxCapacity"]) == (0, 0)
    assert reqs[1]["request"] == {"InferenceComponentName": f"gpubox-{DEP}", "DesiredRuntimeConfig": {"CopyCount": 0}}


def test_start_lifts_the_cap_and_keeps_scale_to_zero_armed():
    reqs = lifecycle_requests(DEP, "start", has_target=True)
    assert (reqs[0]["request"]["MinCapacity"], reqs[0]["request"]["MaxCapacity"]) == (0, 1)
    assert reqs[1]["request"]["DesiredRuntimeConfig"] == {"CopyCount": 1}
    # around the smoke (N5), and through the idle tail after a smoke that passed (2026-10-17)
    assert [r.get("step") for r in reqs[2:]] == ["hold", "release", "release-at"]
    assert [r["kind"] for r in lifecycle_requests(DEP, "start", has_target=False)] == ["inference-component"]
    with pytest.raises(ValueError):
        lifecycle_requests(DEP, "down", has_target=True)


@pytest.mark.parametrize(
    ("ep", "ic", "cur", "want", "expected"),
    [
        (None, None, 0, 0, "not-deployed"),
        ("Creating", None, 0, 0, "creating"),
        ("InService", "Creating", 0, 1, "creating"),
        ("InService", "InService", 1, 1, "serving"),
        ("InService", "InService", 0, 0, "scaled-to-zero"),
        ("InService", "Updating", 0, 1, "waking"),
        ("InService", "Updating", 1, 0, "updating"),
        ("InService", "Failed", 0, 1, "failed"),
        # Only an InService, Updating or SystemUpdating endpoint serves (fix round 1, item 2).
        ("Updating", "InService", 1, 1, "serving"),
        ("SystemUpdating", "InService", 1, 1, "serving"),
        ("Updating", "InService", 0, 0, "scaled-to-zero"),  # managed instance scaling releasing the instance
        ("OutOfService", "InService", 1, 1, "failed"),
        ("OutOfService", "InService", 0, 0, "failed"),
        ("UpdateRollbackFailed", "InService", 1, 1, "failed"),
        ("Deleting", "InService", 1, 1, "updating"),
        ("RollingBack", "InService", 1, 1, "updating"),
        ("Deleting", None, 0, 0, "updating"),  # a down in progress
        # An IC that is going away is changing, never idle or waking (item 3).
        ("InService", "Deleting", 0, 0, "updating"),
        ("InService", "Deleting", 1, 1, "updating"),
        ("InService", "Deleting", 0, 1, "updating"),
    ],
)
def test_state_of(ep, ic, cur, want, expected):
    assert state_of(ep, ic, cur, want) == expected


def test_an_endpoint_without_its_ic_is_failed():
    """Item 3, and final review item 2: an InService endpoint with no IC (a redeploy killed between its delete and its
    recreate, a deploy killed before create-ic, or a CreateInferenceComponent refused at once) is `failed`, never
    `creating` for good. A create in flight is an apply holding the deployment's lock, which status reports as
    deploying or updating (busy_state), whatever the ledger's IC `intent` says."""
    assert state_of("InService", None, 0, 0) == "failed"
    assert state_of("Creating", None, 0, 0) == "creating"  # a fresh deploy's endpoint: no IC yet by design


def _ledger(*resources: tuple[str, str]) -> Ledger:
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header",
        deployment=DEP,
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    for kind, name in resources:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    return led


CFG = AppConfig(
    deployment=DEP,
    app="test",
    model="fastino/gliner2-base-v1",
    revision="",
    template="gliner2",
    target=TargetName.SAGEMAKER,
    region="us-east-1",
)


def ctx(command: str) -> PlanContext:
    return PlanContext(command=command, app=CFG, user=UserConfig(), region="us-east-1", detection=None)


def test_start_refuses_a_deployment_whose_scale_to_zero_never_armed(gpubox_home):
    n = ResourceNames.of(DEP)
    led = _ledger(("endpoint", n.endpoint), ("inference-component", n.ic))  # stopped before scaling-armed
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx("start"))
    assert (e.value.code, e.value.exit_code) == ("scaling-not-armed", 10) and "gpubox down" in e.value.fix
    assert [r["kind"] for r in plan_lifecycle(ctx("stop")).requests] == ["inference-component"]  # 0 copies is safe
    # A target without its target-tracking policy can't scale an idle copy in either: one copy would bill for good.
    led.append("intent", resource_kind="scalable-target", name=n.resource_id)
    led.append("created", resource_kind="scalable-target", name=n.resource_id)
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx("start"))
    assert e.value.code == "scaling-not-armed"
    assert [r["kind"] for r in plan_lifecycle(ctx("stop")).requests] == ["scalable-target", "inference-component"]


def _deployed() -> Ledger:
    n = ResourceNames.of(DEP)
    return _ledger(
        ("model", f"gpubox-{DEP}-0a1b2c3d"),
        ("endpoint-config", f"gpubox-{DEP}-1b2c3d4e"),
        ("endpoint", n.endpoint),
        ("inference-component", n.ic),
        ("scalable-target", n.resource_id),
        ("scaling-policy", n.tt_policy),
        ("scaling-policy", n.wake_policy),
        ("alarm", n.alarm),
    )


SMOKE = {
    "content_type": "application/json",
    "custom_attributes": "route=/predict",
    "body_base64": "eyJ0ZXh0IjogIkFkYSJ9",
}


def _emitter() -> Emitter:
    return Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)


def _plan(command: str) -> dict:
    """A stop or start plan the way the CLI and the T2 harness make it: from what is deployed (config_for)."""
    return targets.make_plan(command, SageMakerTarget().config_for(command, DEP), UserConfig.load(), region="us-east-1")


def test_stop_and_start_plan_from_the_ledger_and_carry_the_deploys_rate(offline, approve_plan):
    """No AWS call: the ledger says what's live, and the instance type, rate and revision come forward from the deploy
    plan through every later plan (plan.json holds only the last approved one)."""
    stop = _plan("stop")
    assert [(r["kind"], r["action"]) for r in stop["resources"]] == [
        ("scalable-target", "update"),
        ("inference-component", "update"),
    ]
    assert (stop["account"], stop["instance_type"], stop["price_per_hour"]) == ("123456789012", "ml.c6i.xlarge", PRICE)
    assert stop["revision"] == "f" * 40
    # Item 7: the measured idle tail on the stop plan, so the user sees when the instance (and billing) goes.
    assert stop["idle_tail"] == IDLE_TAIL_CPU
    state.atomic_write_json(state.plan_path(DEP), stop)  # what lifecycle.run records before its first call
    start = _plan("start")
    assert (start["instance_type"], start["price_per_hour"], start["revision"]) == ("ml.c6i.xlarge", PRICE, "f" * 40)
    cap = next(r for r in start["requests"] if r["kind"] == "scalable-target")  # after the legacy wake path's deletes
    assert cap["request"]["MaxCapacity"] == 1 and start["idle_tail"] == IDLE_TAIL_CPU
    # The approved start re-renders to the same hash, then goes on to the role step (no credentials here), as a
    # consent failure before any write.
    before = Ledger(state.ledger_path(DEP)).records()
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().apply(start, approve_plan(start), _emitter())
    assert (raised.value.cls, raised.value.code) == ("preflight", "no-credentials")
    assert Ledger(state.ledger_path(DEP)).records() == before


def test_stop_and_start_plan_what_is_deployed_not_what_gpubox_toml_says(offline, approve_plan):
    """Item 1: gpubox.toml edited after the deploy (another model and other [invoke] defaults, not deployed yet)
    changes neither the stop/start plans nor start's smoke, and plan.json after a stop still names what is deployed:
    the stop plan carries the deploy's smoke request to the next start."""
    app = offline
    (app / "examples").mkdir()
    (app / "examples" / "other.json").write_text('{"inputs": "other"}')
    edited = dataclasses.replace(CFG, model="BAAI/bge-small-en-v1.5", template="embeddings")
    edited.invoke = InvokeConfig(custom_attributes="route=/other", example="examples/other.json")
    (app / APP_FILE).unlink()  # write_app is create-only (R2): the edit is a new file
    write_app(app / APP_FILE, edited)
    stop = _plan("stop")
    assert (stop["model"], stop["template"], stop["revision"]) == (CFG.model, CFG.template, "f" * 40)
    assert stop["smoke"] == SMOKE
    state.atomic_write_json(state.plan_path(DEP), stop)  # what lifecycle.run records before its first call
    assert (DeployedRecord(DEP).facts()["model"], DeployedRecord(DEP).facts()["template"]) == (CFG.model, CFG.template)
    start = _plan("start")
    assert (start["model"], start["template"]) == (CFG.model, CFG.template)
    assert smoke_of(start) == SMOKE  # start's smoke is the deployed one, not gpubox.toml's new [invoke]
    # The approval's re-render plans from the same deployed state, so the hash matches and it goes on to the role
    # step (no credentials here); a re-render from gpubox.toml would have stopped it with plan-changed.
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().apply(start, approve_plan(start), _emitter())
    assert raised.value.code == "no-credentials"


def test_stop_and_start_carry_the_deployed_contract_and_the_hash_covers_it(offline, approve_plan):
    """Task 8: the contract the deploy's plan carried is what the proxy enforces after stop and start, so both plans
    carry it forward from plan.json (hashed: the approval's re-render agrees), and DeployedRecord.contract reads it there."""
    from gpubox.contracts import catalog

    contract = catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP,)).to_dict()
    plain = _plan("stop")
    state.atomic_write_json(
        state.plan_path(DEP), {**json.loads(state.plan_path(DEP).read_text()), "contract": contract}
    )
    stop = _plan("stop")
    assert stop["contract"] == contract and stop["plan_hash"] != plain["plan_hash"]
    state.atomic_write_json(state.plan_path(DEP), stop)  # what lifecycle.run records before its first call
    start = _plan("start")
    assert start["contract"] == contract and DeployedRecord(DEP).contract().to_dict() == contract
    with pytest.raises(GpuboxError) as raised:  # the re-render carries it too: past the hash check, at the role step
        SageMakerTarget().apply(start, approve_plan(start), _emitter())
    assert raised.value.code == "no-credentials"


def test_a_malformed_or_moved_gpubox_toml_does_not_block_stop(offline, approve_plan):
    app = offline
    (app / APP_FILE).write_text("deployment = [not toml\n")
    stop = _plan("stop")
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().apply(stop, approve_plan(stop), _emitter())
    assert raised.value.code == "no-credentials"  # past the re-render, at the role step
    (app / APP_FILE).unlink()
    assert _plan("stop")["plan_hash"] == stop["plan_hash"]


def test_a_deploy_from_before_plans_carried_a_smoke_starts_with_its_apps_own_example(offline):
    """A deploy recorded before 2026-10-13 carries no smoke request: start sends the indexed app dir's default call
    (an older app's own playground.json example and route), and the generic `{}` when that dir is gone or broken, so
    nothing about its files blocks a stop or start."""
    import base64
    import shutil

    facts = dict(state.last_plan(DEP) or {})
    facts.pop("smoke")
    state.atomic_write_json(state.plan_path(DEP), facts)
    shutil.copy(GLINER2_FIXTURE / "playground.json", offline / "playground.json")
    start = _plan("start")
    assert start["smoke"]["custom_attributes"] == "route=/predict"
    assert (
        base64.b64decode(start["smoke"]["body_base64"])
        == b'{"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}'
    )
    (offline / "playground.json").write_text("{broken")
    assert _plan("start")["smoke"] == GENERIC_SMOKE
    shutil.rmtree(offline)
    assert _plan("stop")["smoke"] == GENERIC_SMOKE
    assert smoke_of({"command": "start"}) == GENERIC_SMOKE  # a plan with no smoke at all


def test_a_project_flipping_playground_json_never_blocks_a_stop_or_breaks_a_start(offline, approve_plan):
    """Merge review M2: for a deploy from before plans carried a smoke request, the project can rewrite the indexed app
    dir's playground.json. A stop sends nothing, so it carries the generic smoke and never reads the app dir: an agent
    flipping the file between the plan and the approval can't make the approval's re-render plan-changed. A start's
    fallback treats any view it can't use as the generic smoke: examples that aren't a non-empty list (once a
    KeyError, which stopped even the plan), a route that isn't one, a smoke header over the cap."""
    import json
    import shutil

    facts = dict(state.last_plan(DEP) or {})
    facts.pop("smoke")
    state.atomic_write_json(state.plan_path(DEP), facts)
    shutil.copy(GLINER2_FIXTURE / "playground.json", offline / "playground.json")
    stop = _plan("stop")
    assert stop["smoke"] == GENERIC_SMOKE  # never the app dir's
    (offline / "playground.json").write_text(json.dumps({"v": 1, "route": "/other", "examples": [{"x": 1}]}))
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().apply(stop, approve_plan(stop), _emitter())
    assert raised.value.code == "no-credentials"  # past the re-render, at the role step: not plan-changed
    for view in (
        {"v": 1, "route": "/predict", "examples": {"a": 1}},
        {"v": 1, "route": "/predict", "examples": "Ada"},
        {"v": 1, "route": "/predict", "examples": []},
        {"v": 1, "route": "/predict\x1b[2J", "examples": [{"text": "Ada"}]},
        {"v": 1, "route": ["/predict"], "examples": [{"text": "Ada"}]},
        {"v": 1, "route": "/" + "r" * 1100, "examples": [{"text": "Ada"}]},
        [{"route": "/predict"}],
    ):
        (offline / "playground.json").write_text(json.dumps(view))
        assert _plan("start")["smoke"] == GENERIC_SMOKE, view
        assert _plan("stop")["smoke"] == GENERIC_SMOKE, view
    (offline / "playground.json").unlink()  # no view at all: the generic smoke too
    assert _plan("start")["smoke"] == GENERIC_SMOKE


def test_stop_and_start_plans_pass_the_name_lint():
    """Item 8: the names-only part of the linter runs on stop and start plans, so an update can never name a
    resource outside gpubox-* (a mistyped stop on a foreign scalable target or IC)."""
    for command in ("stop", "start"):
        lint_names(lifecycle_requests(DEP, command, has_target=True))
    foreign_ic = lifecycle_requests(DEP, "stop", has_target=False)
    foreign_ic[0]["request"]["InferenceComponentName"] = "someone-elses-ic"
    foreign_target = lifecycle_requests(DEP, "stop", has_target=True)
    foreign_target[0]["request"]["ResourceId"] = "inference-component/someone-elses-ic"
    renamed = lifecycle_requests(DEP, "start", has_target=True)
    renamed[1]["name"] = "prod-ic"
    for bad in (foreign_ic, foreign_target, renamed):
        with pytest.raises(GpuboxError) as e:
            lint_names(bad)
        assert (e.value.cls, e.value.code) == ("preflight", "lint")


def test_stop_caps_the_target_before_it_waits_and_start_checks_scaling_first():
    """Item 4: stop's first write caps the scalable target at 0, before any wait, so a wake in progress (a GPU wake
    from 0 instances measured 882 s in M0 (j), which card.cost.WAKE_S carries as 900 s) can't eat stop's whole
    DEADLINE_S before anything is written. Item 5: start waits for InService, then reads that scale to zero is still
    armed, then lifts the cap and asks for the copy."""

    def order(command: str, *, has_target: bool = True) -> list[tuple[str, str]]:
        plan = {"command": command, "requests": lifecycle_requests(DEP, command, has_target=has_target)}
        return [(step, r.get("kind", "")) for step, r in lifecycle.steps(plan)]

    assert order("stop") == [("cap", "scalable-target"), ("copies", "inference-component"), ("wait", "")]
    assert order("stop", has_target=False) == [("copies", "inference-component"), ("wait", "")]
    assert order("start") == [
        ("settle", ""),
        ("armed", ""),
        ("cap", "scalable-target"),
        ("hold", "scalable-target"),  # a floor-0 start holds its copy before it asks for it (T2 2026-10-25)
        ("copies", "inference-component"),
        ("wait", ""),
    ]
    # With a window (design 3.6): stop deletes it after the copies. Start puts it before it lifts the cap (M-3), and
    # that first window covers the wait and the smoke; it is put again once the smoke passed, so the window counts
    # from then, as a deploy's does (N-3: lifecycle.rewindow, in held_smoke, not a step). A legacy wake path goes
    # before the cap (test_warm_window.test_lifecycle_runs_the_deletes_and_the_window_in_order).
    window = [
        r
        for r in lifecycle_requests(DEP, "start", has_target=True, warm_s=900)
        if r["kind"] == "scheduled-action" and not r.get("step")
    ]
    plan = {"command": "start", "requests": lifecycle_requests(DEP, "start", has_target=True, warm_s=900)}
    steps = lifecycle.steps(plan)
    assert [step for step, _ in steps] == ["settle", "armed", "window", "cap", "hold", "copies", "wait"]
    assert [r for step, r in steps if step == "window"] == [{"requests": window, "first": True}]
    made = [ResourceNames.of(DEP).warm_until]
    stop = {"command": "stop", "requests": lifecycle_requests(DEP, "stop", has_target=True, window_made=made)}
    assert [step for step, _ in lifecycle.steps(stop)] == ["cap", "copies", "delete", "wait"]


def test_a_stop_result_says_when_the_instance_and_its_billing_go():
    stop = {"command": "stop", "deployment": DEP, "idle_tail": IDLE_TAIL_CPU}
    assert lifecycle.outcome(stop, 158.1) == {
        "command": "stop",
        "deployment": DEP,
        "copies": 0,
        "seconds": 158.1,
        "idle_tail": IDLE_TAIL_CPU,
        # 0 copies to 0 instances, from the constant and not re-typed: the measurement rounded up to the minute
        "instance_release_s": IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"],
    }
    assert "instance_release_s" not in lifecycle.outcome({**stop, "idle_tail": "unknown"}, 1.0)
    started = lifecycle.outcome({"command": "start", "deployment": DEP, "idle_tail": IDLE_TAIL_CPU}, 219.3)
    assert (started["copies"], started["idle_tail"]) == (1, IDLE_TAIL_CPU) and "instance_release_s" not in started
    assert idle_tail_for("ml.c6i.xlarge") == IDLE_TAIL_CPU
    assert idle_tail_for("ml.g6.xlarge") == IDLE_TAIL_GPU  # M0 (j), rounded up to the minute
    assert idle_tail_for(None) == "unknown"


def test_deployed_facts_never_read_a_down_plan_as_a_deploy_plan(offline):
    down = {
        "command": "down",
        "model": CFG.model,
        "revision": "f" * 40,
        "template": CFG.template,
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": PRICE,
        "requests": [{"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "delete"}],
    }
    state.atomic_write_json(state.plan_path(DEP), down)
    facts = DeployedRecord(DEP).facts()
    assert facts == {
        "model": CFG.model,
        "revision": "f" * 40,
        "template": CFG.template,
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": PRICE,
    }


@pytest.mark.parametrize(("indexed", "code"), [("deleted", "not-deployed"), ("down-incomplete", "down-incomplete")])
def test_stop_and_start_refuse_a_deployment_that_is_down(offline, indexed, code):
    """After `down`, plan.json holds the down plan and the index says deleted or down-incomplete: stop and start go by
    the index and the ledger, and refuse."""
    state.atomic_write_json(state.plan_path(DEP), {"command": "down", "requests": []})
    state.update_deployment(DEP, state=indexed)
    for command in ("stop", "start"):
        with pytest.raises(GpuboxError) as e:
            plan_lifecycle(ctx(command))
        assert (e.value.cls, e.value.code) == ("preflight", code)
        assert ("gpubox down" if indexed == "down-incomplete" else "gpubox deploy") in e.value.fix


def test_status_of_a_deleted_deployment_makes_no_aws_call(offline):
    state.update_deployment(DEP, state="deleted")
    assert status(DEP) == {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "deleted"}
    assert not state.events_path(DEP).exists()


def test_status_of_a_deleted_deployment_carries_its_receipt(offline):
    """Final review item 11: the human approves `down` on their own TTY or in gpubox ui, so the agent never sees its
    result line; `gpubox status --json` carries the receipt once the deployment is deleted (no AWS call)."""
    from gpubox.targets.sagemaker.receipt import compute

    rec = compute(
        DEP, [], PRICE, instance_type="ml.c6i.xlarge", kept=[{"kind": "bundle", "name": "s3://b/k", "reason": "r"}]
    )
    state.atomic_write_json(state.receipt_path(DEP), rec)
    state.update_deployment(DEP, state="deleted")
    doc = status(DEP)
    assert doc == {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "deleted", "receipt": rec}
    validate_doc("status", doc)


def test_status_reports_copies_instances_and_the_deploys_rate():
    base = {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "serving"}
    header = {"account": "123456789012", "region": "us-east-1"}
    facts = {"instance_type": "ml.c6i.xlarge", "price_per_hour": PRICE}
    ep = {
        "EndpointStatus": "InService",
        "ProductionVariants": [{"VariantName": "AllTraffic", "CurrentInstanceCount": 1, "DesiredInstanceCount": 1}],
    }
    ic = {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 0, "DesiredCopyCount": 0}}
    doc = report(base, header, facts, ep, ic, armed=True)
    assert doc == {
        **base,
        "state": "scaled-to-zero",
        "account": "123456789012",
        "region": "us-east-1",
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": PRICE,
        "endpoint_status": "InService",
        "ic_status": "InService",
        "copies": {"current": 0, "desired": 0},
        "instances": {"current": 1, "desired": 1},
        "scaling_armed": True,
    }
    gone = report(base, header, {}, None, None, armed=False)
    assert (gone["state"], gone["copies"], gone["price_per_hour"]) == (
        "not-deployed",
        {"current": 0, "desired": 0},
        "unknown",
    )
    assert "fix" not in doc
    # Item 3: an InService endpoint without its IC is failed, and says how to resume, unless a create is in flight.
    orphan = report(base, header, facts, ep, None, armed=False)
    assert orphan["state"] == "failed" and "gpubox deploy" in orphan["fix"] and "gpubox down" in orphan["fix"]
    assert "gpubox-" not in orphan["fix"]
    broken = report(base, header, facts, {**ep, "EndpointStatus": "OutOfService"}, ic, armed=True)
    assert broken["state"] == "failed" and "gpubox logs" in broken["fix"]
    # N1: a copy with nothing to release it says it bills around the clock, and what releases it.
    up = {**ic, "RuntimeConfig": {"CurrentCopyCount": 1, "DesiredCopyCount": 1}}
    unarmed = report(base, header, facts, ep, up, armed=False)
    assert (unarmed["state"], unarmed["scaling_armed"]) == ("serving", False)
    assert "bills around the clock" in unarmed["fix"] and f"`gpubox stop -d {DEP}`" in unarmed["fix"]
    assert "arming it failed" not in unarmed["fix"]
    failed_arming = report(base, header, facts, ep, up, armed=False, arming_failed=True)
    assert "arming it failed after the deploy's smoke" in failed_arming["fix"]
    assert "fix" not in report(base, header, facts, ep, up, armed=True)
    # N5: a start's hold its scalable target still has (min copies 1, read from AWS) keeps the copy for good.
    target, policy, alarm = {"MinCapacity": 1, "MaxCapacity": 1}, {"PolicyName": "tt"}, {"AlarmName": "wake"}
    assert scaling_of({"scalable-target": target, "scaling-policy": policy, "alarm": alarm}) == (True, True)
    released: dict[str, dict | None] = {"scalable-target": {**target, "MinCapacity": 0}, "scaling-policy": policy}
    assert scaling_of({**released, "alarm": alarm}) == (True, False)
    assert scaling_of({"scalable-target": None, "scaling-policy": policy, "alarm": None}) == (False, False)
    held = report(base, header, facts, ep, up, armed=True, held=True, hold="held")
    assert "hold on the copy is still in place" in held["fix"] and "bills around the clock" in held["fix"]
    assert "a start ended before releasing it" in held["fix"]
    update = report(base, header, facts, ep, up, armed=True, held=True, hold="held-update")  # Task 17A's own
    assert update["fix"].startswith("an update's hold on the copy") and "an update in place ended" in update["fix"]
    failed = report(base, header, facts, ep, up, armed=True, held=True, hold="release-failed")
    assert "the last attempt to release it failed" in failed["fix"] and "ended before" not in failed["fix"]
    by_hand = report(base, header, facts, ep, up, armed=True, held=True)  # AWS says 1, the ledger records no hold
    assert "set to 1 outside a start" in by_hand["fix"]
    assert f"`gpubox stop -d {DEP}`" in held["fix"] and "`gpubox down`" in held["fix"]
    assert "fix" not in report(base, header, facts, ep, ic, armed=False)  # 0 copies: nothing bills a copy
    # A down that didn't finish stays down-incomplete in the index until gpubox down finishes it.
    assert recorded("down-incomplete", "serving") == "down-incomplete"
    assert recorded("deploying", "serving") == "serving" and recorded("serving", "scaled-to-zero") == "scaled-to-zero"


def test_status_reports_a_running_apply_from_its_lock_never_a_transient_state(offline):
    """Final review item 2(b): while an apply holds the deployment's ApplyLock (a non-blocking probe, held here on
    another descriptor as another process would), status says `deploying`, or `updating` for a redeploy or a stop,
    start or down, and never the not-deployed, failed or serving it reads part way. Without the lock: None, so the
    live answer stands (a stale IC intent with no IC is `failed`)."""
    em = _emitter()
    em.emit("plan", "started", {"command": "deploy"})
    Ledger(state.ledger_path(DEP)).append("setting", key="idle", value="on")  # the first deploy armed scale to zero
    st = Ledger(state.ledger_path(DEP)).replay()
    assert busy_state(DEP, st) is None
    lock = consent.ApplyLock(DEP).acquire()
    try:
        assert consent.ApplyLock.held(DEP)
        fresh = LedgerState()  # a first deploy: no deploy of this ledger generation finished yet
        assert busy_state(DEP, fresh) == "deploying"
        assert busy_state(DEP, st) == "updating"  # this ledger's deploy armed scale to zero: a redeploy
        Ledger(state.ledger_path(DEP)).append("setting", key="idle", value="off")  # warm, fixed, min >= 1, idle off
        assert busy_state(DEP, Ledger(state.ledger_path(DEP)).replay()) == "updating"  # final review lifecycle.2
        em.emit("plan", "started", {"command": "down"})
        assert busy_state(DEP, fresh) == "updating"
    finally:
        lock.release()
    assert not consent.ApplyLock.held(DEP) and busy_state(DEP, st) is None
    assert "deploying" in STATUS_STATES


def test_scale_to_zero_is_armed_with_its_scalable_target_and_target_tracking(offline):
    """Final review item 2(c), and P6 design 3.6 item 1: status' scaling_armed means what stop, start and down mean
    by armed: the scalable target and target tracking (which releases an idle copy) exist. The wake alarm is opt-in
    (wake = "traffic"), so a healthy default deployment, which has none, reads armed."""
    n = ResourceNames.of(DEP)
    assert ARMED == ("scalable-target", "scaling-policy")
    assert armed_resources(DEP) == [("scalable-target", n.resource_id), ("scaling-policy", n.tt_policy)]
    target, policy = {"MinCapacity": 0, "MaxCapacity": 1}, {"PolicyName": "tt"}
    assert scaling_of(dict(zip(ARMED, (target, policy), strict=True))) == (True, False)  # no alarm needed


def test_a_resumed_deploy_records_the_live_scaling_it_reuses(offline):
    """Final review item 2(c): a deploy killed between RegisterScalableTarget's call and its `created` leaves an
    `intent`; the re-run reuses the live target (`none`) and must record it, or stop plans no cap and start refuses
    with scaling-not-armed although scale to zero is armed."""
    n = ResourceNames.of(DEP)
    led = Ledger(state.ledger_path(DEP))
    for kind, name in (("scalable-target", n.resource_id), ("scaling-policy", n.tt_policy)):
        led.append("deleted", resource_kind=kind, name=name)
        led.append("intent", resource_kind=kind, name=name)  # the kill landed after the call, before `created`
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx("start"))
    assert e.value.code == "scaling-not-armed"
    target = {"kind": "scalable-target", "name": n.resource_id, "action": "none"}
    tt = {"kind": "scaling-policy", "name": n.tt_policy, "action": "none"}
    arn = "arn:aws:application-autoscaling:us-east-1:123456789012:scalable-target/0ec1a2b3c4d5e6f7"
    LedgeredWriter(None, led).adopt(target, {"ScalableTargetARN": arn})  # Describe found it
    LedgeredWriter(None, led).adopt(tt, None)  # Describe found nothing: it stays an intent, never `created`
    assert led.replay().resources["scalable-target", n.resource_id].ref == {"arn": arn}
    assert led.replay().resources["scaling-policy", n.tt_policy].status == "intent"
    LedgeredWriter(None, led).adopt(tt, {"PolicyARN": "arn:aws:autoscaling:us-east-1:123456789012:scalingPolicy:x"})
    # once only
    LedgeredWriter(None, led).adopt(tt, {"PolicyARN": "arn:aws:autoscaling:us-east-1:123456789012:scalingPolicy:x"})
    assert [r["kind"] for r in led.records() if r.get("name") == n.tt_policy][-2:] == ["intent", "created"]
    # The legacy wake path's two deletes (G11), then the cap, the window's two puts, the copies, the hold, the release,
    # and the hold's end at the idle tail (2026-10-17).
    assert [r["action"] for r in plan_lifecycle(ctx("start")).requests] == ["delete"] * 2 + ["update"] * 7


def test_a_deploy_with_nothing_to_change_refuses_a_stopped_deployment():
    """Task 3's routing: deploy on a stopped deployment re-plans as all-`none`, which can't serve at 0 copies, so the
    plan refuses and points to gpubox start instead of a deploy that fails at its smoke."""
    reqs = deploy_requests(inputs())
    by = {r["kind"]: r for r in reqs}
    n = ResourceNames.of(inputs().deployment)
    same = Live(
        blobs={by["weights"]["name"], by["bundle"]["name"]},
        models={by["model"]["name"]},
        endpoint_configs={by["endpoint-config"]["name"]},
        endpoint_config=by["endpoint-config"]["name"],
        endpoint_status="InService",
        ic_model=by["model"]["name"],
        ic_status="InService",
        scaling={
            ("scalable-target", n.resource_id),
            ("scaling-policy", n.tt_policy),
            ("scaling-policy", n.wake_policy),
            ("alarm", n.alarm),
        },
    )
    for target_max, code in ((0, "stopped"), (1, "scaled-to-zero")):
        with pytest.raises(GpuboxError) as e:
            reconcile(reqs, dataclasses.replace(same, ic_copies=(0, 0), target_max=target_max))
        assert (e.value.cls, e.value.code) == ("preflight", code) and "gpubox start" in e.value.fix
    serving = reconcile(reqs, dataclasses.replace(same, ic_copies=(1, 1), target_max=1))
    assert {r["action"] for r in serving if not r.get("step")} == {"none"}
    assert [r["step"] for r in serving if r.get("step")] == ["hold", "release", "release-at"]  # the tail (2026-10-17)
    # A real change (a new Model) recreates the IC with one copy, so the deploy can serve: no refusal.
    changed = dataclasses.replace(same, ic_model=f"gpubox-{DEP}-00000000", ic_copies=(0, 0), target_max=0)
    assert ("inference-component", "create") in [(r["kind"], r["action"]) for r in reconcile(reqs, changed)]


def test_log_lines_are_deduped_redacted_and_the_cursor_overlaps():
    seen: dict[str, int] = {}
    token = "hf_" + "a" * 34
    page = [
        {"eventId": "e1", "timestamp": 1_000, "message": "starting\n"},
        {"eventId": "e2", "timestamp": 61_000, "message": f"HF_TOKEN={token}\n"},
    ]
    got = new_lines("ic", page, seen)
    assert [(x["ms"], x["source"]) for x in got] == [(1_000, "ic"), (61_000, "ic")]
    assert got[0]["message"] == "starting" and token not in got[1]["message"]
    assert new_lines("ic", page, seen) == []  # the overlap reads them again: each line comes out once
    cursor = advance(0, got, seen, overlap_ms=30_000)
    assert cursor == 31_000  # 30 s before the newest line, since CloudWatch indexes late
    assert set(seen) == {"e2"}  # lines behind the cursor can't come back, so they're forgotten
    assert advance(cursor, [], seen, overlap_ms=30_000) == cursor  # nothing new: the cursor stays


def test_a_failed_stop_says_the_endpoint_still_bills(offline):
    """A real boto3 session with no credentials: the stop's first Describe fails (no stub, no network). The plan is
    recorded first, the one phase failure says what still bills, and the index keeps its state."""
    doc = targets.make_plan("stop", CFG, UserConfig.load(), region="us-east-1")
    stack = Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        "gpubox-123456789012-us-east-1",
        "0.7-draft",
    )
    aws = OperatorAws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)
    with pytest.raises(GpuboxError) as raised:
        lifecycle.run(doc, _emitter(), aws=aws)
    err = raised.value
    assert (err.code, err.emitted) == ("aws-unreachable", True)
    assert BILLING_NOTE in err.fix and "$0.204/h" in err.fix and "gpubox down" in err.fix
    assert Ledger(state.ledger_path(DEP)).records()[-1] | {"ts": ""} == {
        "v": 1,
        "kind": "plan",
        "ts": "",
        "plan_hash": doc["plan_hash"],
        "command": "stop",
    }
    assert (state.last_plan(DEP) or {})["command"] == "stop"
    assert [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))] == [
        ("stop", "started"),
        ("stop", "failed"),
    ]
    assert (state.get_deployment(DEP) or {})["state"] == "serving"


def test_a_start_killed_between_its_hold_and_its_release_is_released_by_what_comes_next(offline):
    """N5: SIGKILL after the hold's call and before its release. The dead process can't release it, so the record
    does: `scale_hold=held` with no release after it. The dead apply's one event says the copy is held and what
    releases it. The next start's first write, and a stop's, is its cap, which sets min copies 0 before anything
    waits (and records the release); down deregisters the target, taking the hold with it. Status reads it from
    AWS's own MinCapacity (test_status_reports_copies_instances_and_the_deploys_rate), and a deploy that finds it
    releases it after its smoke (test_a_deploy_that_finds_a_starts_hold_releases_it)."""
    from gpubox.targets.sagemaker.apply import HOLD_KEY

    led = Ledger(state.ledger_path(DEP))
    start = _plan("start")
    led.append("plan", plan_hash=start["plan_hash"], command="start")
    em = _emitter()
    em.emit("plan", "started", {"command": "start"})
    em.emit("consent", "succeeded", {"plan_hash": start["plan_hash"], "via": "approve"})
    em.emit("start", "started", {})
    em.emit("start", "succeeded", {"seconds": 200.0, "copies": 1})
    em.emit("smoke", "started", {})
    led.append("setting", key=HOLD_KEY, value="held")  # then the kill, before the release
    assert held(led)
    assert consent.end_dead_apply(DEP)
    last = read_events(state.events_path(DEP))[-1]
    assert (last["phase"], last["status"], last["error"]["code"]) == ("smoke", "failed", "interrupted")
    fix = last["error"]["fix"]
    assert "held its copy" in fix and "bills around the clock" in fix and "`gpubox down`" in fix
    assert f"`gpubox stop -d {DEP}`" in fix and f"`gpubox start -d {DEP}` again" in fix
    for command in ("start", "stop"):
        writes = [r for step, r in lifecycle.steps(_plan(command)) if step in {"cap", "copies"}]
        assert writes[0]["api"] == "application-autoscaling:RegisterScalableTarget", command
        assert writes[0]["request"]["MinCapacity"] == 0, command
    down = _plan("down")
    deregister = [r for r in down["requests"] if r["api"] == "application-autoscaling:DeregisterScalableTarget"]
    assert [r["name"] for r in deregister] == [ResourceNames.of(DEP).resource_id]
    # A start killed before its hold leaves nothing for the dead apply's event to say about one.
    led.append("setting", key=HOLD_KEY, value="released")
    assert "held its copy" not in consent_fix_after_kill()


def test_a_deploy_that_dies_while_it_carries_a_release_says_the_copy_is_held(offline):
    """N-2: a killed start left its hold; the deploy that plans its release dies without a word (SIGKILL, a stopped
    machine) before sending it. The dead apply's one event says the copy is held, in a deploy's words, with what
    releases it; a deploy with no hold to release says nothing of one."""
    from gpubox.targets.sagemaker.apply import HOLD_KEY

    led = Ledger(state.ledger_path(DEP))
    led.append("setting", key=HOLD_KEY, value="held")
    fix = consent_fix_after_kill("deploy")
    assert "the deploy ended before it released" in fix and "bills around the clock" in fix, fix
    assert f"`gpubox stop -d {DEP}`" in fix and f"`gpubox deploy -d {DEP}` again" in fix and "`gpubox down`" in fix
    assert "the start ended" not in fix
    led.append("setting", key=HOLD_KEY, value="released")
    assert "held" not in consent_fix_after_kill("deploy")


def consent_fix_after_kill(command: str = "start") -> str:
    em = _emitter()
    em.emit("plan", "started", {"command": command})
    em.emit("consent", "succeeded", {"plan_hash": "0" * 64, "via": "approve"})
    assert consent.end_dead_apply(DEP)
    return read_events(state.events_path(DEP))[-1]["error"]["fix"]


def test_a_deploy_that_finds_a_starts_hold_releases_it():
    """A deploy with nothing else to change, whose scalable target still has min copies 1 (a start killed between
    its hold and its release): reconcile adds the release (min copies 0, max 1), which smoke_and_arm sends after the
    smoke. An update carries no tags, and the lint lets it."""
    from gpubox.targets.sagemaker.render import RELEASE, lint, step_of

    reqs = deploy_requests(inputs())
    by = {r["kind"]: r for r in reqs if not r.get("step")}
    n = ResourceNames.of(inputs().deployment)
    same = Live(
        blobs={by["weights"]["name"], by["bundle"]["name"]},
        models={by["model"]["name"]},
        endpoint_configs={by["endpoint-config"]["name"]},
        endpoint_config=by["endpoint-config"]["name"],
        endpoint_status="InService",
        ic_model=by["model"]["name"],
        ic_status="InService",
        ic_copies=(1, 1),
        target_max=1,
        target_min=1,
        scaling={
            ("scalable-target", n.resource_id),
            ("scaling-policy", n.tt_policy),
            ("scaling-policy", n.wake_policy),
            ("alarm", n.alarm),
        },
    )
    out = reconcile(reqs, same)
    release = step_of(out, RELEASE)
    assert release is not None and release["action"] == "update" and release["name"] == n.resource_id
    assert release["request"]["MinCapacity"] == by["scalable-target"]["request"]["MinCapacity"]  # the deploy's own
    assert "MaxCapacity" not in release["request"]  # max copies stays as deployed (R2)
    lint(out)
    validate(out)
    # Since 2026-10-17 a floor of 0 carries the hold through the idle tail whatever the live min (render.tail_hold):
    # its release is that one, once; a recreate's new target is held there too, from scaling-armed
    for live in (dataclasses.replace(same, target_min=0), dataclasses.replace(same, ic_model=f"gpubox-{DEP}-00000000")):
        assert [r["step"] for r in reconcile(reqs, live) if r.get("step")] == ["hold", "release", "release-at"]


def test_an_ic_is_settled_once_in_service_with_the_copies_asked_for():
    """The wait before each IC update and after it (M0 (g)): DescribeInferenceComponent answers, decided purely."""

    def described(status: str, current: int, desired: int, **extra) -> dict:
        return {
            "InferenceComponentStatus": status,
            "RuntimeConfig": {"CurrentCopyCount": current, "DesiredCopyCount": desired},
            **extra,
        }

    assert lifecycle.settled(described("InService", 1, 1))
    assert lifecycle.settled(described("InService", 0, 0), copies=0)
    assert not lifecycle.settled(described("InService", 1, 0), copies=0)  # Auto Scaling hasn't drained it yet
    assert not lifecycle.settled(described("Updating", 0, 1))  # refuses updates until it's InService (M0 (h))
    assert not lifecycle.settled(described("InService", 0, 1), copies=1)  # waking: no copy yet
    with pytest.raises(GpuboxError) as e:
        lifecycle.settled(None)
    assert (e.value.cls, e.value.code) == ("preflight", "not-deployed")
    reason = f"Placement failed for arn:aws:sagemaker:us-east-1:123456789012:inference-component/gpubox-{DEP}"
    with pytest.raises(GpuboxError) as e:
        lifecycle.settled(described("Failed", 0, 1, FailureReason=reason))
    assert (e.value.cls, e.value.code) == ("capacity", "ic-failed")
    # Item 6: the fix fits a stop or start (logs, status, down), not a deploy's "another instance type".
    assert "gpubox logs" in e.value.fix and "gpubox down" in e.value.fix and "instance type" not in e.value.fix
    assert "arn:" not in e.value.cause and "123456789012" not in e.value.cause and "gpubox-" not in e.value.cause


def test_every_state_status_reports_validates_and_nothing_else_does():
    """Item 7: the status document's `state` is an enum of what status can say (state_of's answers, plus the index
    states it reports as they are), and a failed deployment's `fix` is declared."""
    eps = (None, "Creating", "InService", "Updating", "SystemUpdating", "Failed", "OutOfService", "Deleting")
    ics = (None, "Creating", "InService", "Updating", "Failed", "Deleting")
    seen = {state_of(ep, ic, cur, want) for ep in eps for ic in ics for cur in (0, 1) for want in (0, 1)}
    assert seen == {"not-deployed", "failed", "creating", "updating", "waking", "scaled-to-zero", "serving"}
    for s in [*sorted(seen), "initialized", "deploying", "down-incomplete", "deleted"]:  # deploying: busy_state
        validate_doc("status", {"v": 1, "deployment": DEP, "target": "sagemaker", "state": s})
    failed = report(
        {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "serving"},
        {"account": "123456789012", "region": "us-east-1"},
        {},
        {"EndpointStatus": "Failed"},
        None,
        False,
    )
    validate_doc("status", failed)
    with pytest.raises(SchemaError):
        validate_doc("status", {**failed, "fix": 3})
    with pytest.raises(SchemaError):
        validate_doc("status", {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "bogus"})


def held(ledger: Ledger) -> bool:
    """What the ledger says: a hold recorded, and no release (or end with its target) after it."""
    return ledger.replay().holds()


def test_consent_shows_that_start_holds_one_copy_through_its_smoke(offline, approve_plan):
    """R3: the plan's resources say which update is the hold and which the release, and the plan text, `plan
    --json`, gpubox approve's card and the consent page each say in a line that start holds one copy through its smoke
    and releases it after (the page's line is tested in test_ui_pages_js.py)."""
    from gpubox.card.view import card_lines
    from gpubox.events import validate_doc
    from gpubox.plan import browser_view, public_view
    from gpubox.targets.sagemaker.card import hold_line

    start = _plan("start")
    validate_doc("plan", public_view(start))
    # A legacy deployment's start: its wake path's two deletes, the cap, the window's two puts, the copies (no step),
    # then the hold, its release when the smoke fails, and its end at the idle tail when it passed (2026-10-17).
    steps = [None] * 6 + ["hold", "release", "release-at"]
    assert [r.get("step") for r in start["resources"]] == steps
    assert [r.get("step") for r in public_view(start)["resources"]] == steps
    assert [r.get("step") for r in browser_view(start)["resources"]] == steps
    line = hold_line(start)
    mins = f"{IDLE_TAIL_CPU['to_zero_copies_s'] / 60:.0f} min"  # the card shows the tail in whole minutes
    assert line is not None and f"holds one copy (min copies 1) through its smoke request and until {mins}" in line
    assert f"  {line}" in card_lines(start, None)[0]
    assert hold_line(_plan("stop")) is None
    release = {
        "command": "deploy",
        "resources": [{"kind": "scalable-target", "name": "x", "action": "update", "step": "release"}],
    }
    assert "a start's hold" in (hold_line(release) or "")


def test_a_hold_aws_refuses_names_the_smoke_and_says_start_again_checking_the_role_when_denied():
    """N5: the hold's own call refused by AWS leaves the copy up and scale to zero armed, so another start can hold it:
    the error says start couldn't hold its copy for the smoke, keeps AWS's code, and its fix is to start again, after
    checking the gpubox role's rights when the refusal was AccessDenied."""
    from botocore.exceptions import ClientError

    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "RegisterScalableTarget")
    err = lifecycle.hold_error(denied, "dep-abc123")
    assert err.code == "AccessDeniedException" and err.cause.startswith("start couldn't hold its copy for the smoke: ")
    assert err.fix == (
        "check the gpubox role's rights (gpubox bootstrap status); then run `gpubox start -d dep-abc123` again"
    )
    busy = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow"}}, "RegisterScalableTarget")
    assert lifecycle.hold_error(busy, "dep-abc123").fix == "run `gpubox start -d dep-abc123` again"

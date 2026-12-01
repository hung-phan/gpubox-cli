"""targets.base's approval pieces: ApprovalCheck.bound() and fresh(), and consent_failures, which every target's
apply runs before any write (each in its own order: the per-target consent tests pin that)."""

import pytest

from gpubox import state, targets
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.targets.base import ApprovalCheck, consent_failures
from tests.harness.helpers import DEP, hashed, sample_doc
from tests.harness.stand_in import PlannedTarget, file_plan


def _approval(plan: dict, plan_hash: str | None = None) -> Approval:
    return Approval(plan["deployment"], plan_hash or plan["plan_hash"], "fixture", "t")


def test_bound_refuses_another_plans_approval_and_an_edited_plan():
    plan = hashed(sample_doc(deployment=DEP))
    ApprovalCheck(plan, _approval(plan)).bound()
    with pytest.raises(GpuboxError, match="the approval is for another plan") as e:
        ApprovalCheck(plan, _approval(plan, "9" * 64)).bound()
    assert e.value.code == "plan-changed"
    edited = {**plan, "region": "us-west-2"}
    with pytest.raises(GpuboxError, match="don't match its hash") as e:
        ApprovalCheck(edited, _approval(edited)).bound()
    assert e.value.code == "plan-changed"


def test_fresh_renders_the_approved_plan_again_and_refuses_another_hash(gpubox_home):
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    t = PlannedTarget()
    targets.register(t)
    try:
        plan = file_plan()["plan"]
        check = ApprovalCheck(plan, _approval(plan))
        assert check.fresh()["plan_hash"] == plan["plan_hash"]
        edited = {"EndpointName": f"gpubox-{DEP}", "EndpointConfigName": f"gpubox-{DEP}-ffffffff"}
        t.fields["requests"] = [{"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "create", "request": edited}]
        with pytest.raises(GpuboxError, match="the plan changed after it was approved") as e:
            check.fresh()
    finally:
        targets.unregister("sagemaker")
    assert e.value.code == "plan-changed"


def test_consent_failures_files_one_consent_failed_event_and_marks_it(gpubox_home):
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    plan = {"plan_hash": "1" * 64}
    with consent_failures(plan, em):
        pass  # nothing refused: no event
    assert read_events(state.events_path(DEP)) == []
    with pytest.raises(GpuboxError) as e, consent_failures(plan, em):
        raise GpuboxError("preflight", "plan-changed", "the approval is for another plan", "plan again")
    assert e.value.emitted
    (ev,) = read_events(state.events_path(DEP))
    assert (ev["phase"], ev["status"], ev["error"]["code"]) == ("consent", "failed", "plan-changed")
    with pytest.raises(KeyError), consent_failures(plan, em):  # a bug is no refusal: it isn't filed
        raise KeyError("x")
    assert len(read_events(state.events_path(DEP))) == 1

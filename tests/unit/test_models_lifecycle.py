"""Part D's stop, start, idle, status, logs and down over a [models] deployment's slots (gpubox-<dep>-m0..m3): pure
plans from a real ledger under a temporary gpubox home, and the pure status and logs helpers. No AWS call."""

import pytest

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.idle import plan_idle
from gpubox.targets.sagemaker.lifecycle import plan_lifecycle
from gpubox.targets.sagemaker.logs import groups_of
from gpubox.targets.sagemaker.status import with_models
from gpubox.targets.sagemaker.teardown import down_requests
from tests.unit.test_sagemaker_lifecycle import DEP, _ledger, ctx

PRICE = {"usd": 32.77, "source": "static us-east-1 rate", "as_of": "2026-10-11"}


def _slots(*slots: int, armed: tuple[int, ...] | None = None) -> Ledger:
    """A [models] deployment's ledger: the m0 endpoint, each slot's IC, and (for `armed`, default all) its target and
    target tracking."""
    rows = [("endpoint", render.ResourceNames.of(DEP, 0).endpoint)]
    for s in slots:
        n = render.ResourceNames.of(DEP, s)
        rows.append(("inference-component", n.ic))
        if s in (slots if armed is None else armed):
            rows += [("scalable-target", n.resource_id), ("scaling-policy", n.tt_policy)]
    return _ledger(*rows)


def test_stop_and_start_plan_every_slots_ic_in_slot_order(gpubox_home):
    _slots(0, 1)
    stop = plan_lifecycle(ctx("stop")).requests
    assert [(r["kind"], r["name"]) for r in stop] == [
        ("scalable-target", f"inference-component/gpubox-{DEP}-m0"),
        ("inference-component", f"gpubox-{DEP}-m0"),
        ("scalable-target", f"inference-component/gpubox-{DEP}-m1"),
        ("inference-component", f"gpubox-{DEP}-m1"),
    ]
    start = plan_lifecycle(ctx("start")).requests
    assert {render.slot_of(DEP, r["name"]) for r in start} == {0, 1}
    render.lint_names(start)
    render.validate(start)


def test_start_needs_every_slot_armed_and_a_ledger_with_no_ic_is_not_deployed(gpubox_home):
    _slots(0, 2, armed=(0,))
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx("start"))
    assert e.value.code == "scaling-not-armed"
    assert len(plan_lifecycle(ctx("stop")).requests) == 3  # m0's target and IC, m2's IC: stop is always safe


def test_a_ledger_with_only_the_endpoint_is_not_deployed(gpubox_home):
    _ledger(("endpoint", render.ResourceNames.of(DEP, 0).endpoint))
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx("stop"))
    assert e.value.code == "not-deployed"


def test_idle_off_raises_every_slots_floor(gpubox_home):
    _slots(0, 1)
    state.atomic_write_json(state.plan_path(DEP), {"instance_type": "ml.p4d.24xlarge", "price_per_hour": PRICE})
    st = DeployedRecord(DEP).ledger()
    got = plan_idle(ctx("idle"), on=False, facts=DeployedRecord(DEP).facts(), armed=True, st=st).requests
    assert [(r["name"], r["request"]["MinCapacity"]) for r in got if r["kind"] == "scalable-target"] == [
        (f"inference-component/gpubox-{DEP}-m0", 1),
        (f"inference-component/gpubox-{DEP}-m1", 1),
    ]


def test_status_has_a_row_per_model_and_the_worst_state():
    doc = {"state": "serving", "endpoint_status": "InService", "copies": {"current": 1, "desired": 1}}
    ics = {
        1: {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 0, "DesiredCopyCount": 0}},
        2: None,  # gone: failed
    }
    out = with_models(doc, ics, [{"name": "embed", "slot": 1}])
    assert [(r["name"], r["slot"], r["state"]) for r in out["models"]] == [
        ("", 0, "serving"),
        ("embed", 1, "scaled-to-zero"),
        ("", 2, "failed"),
    ]
    assert out["state"] == "failed" and "fix" in out
    calm = with_models(doc, {1: ics[1]}, [])
    assert calm["state"] == "scaled-to-zero" and "fix" not in calm


def test_logs_read_the_endpoint_and_each_ic():
    single = groups_of(DEP, {("inference-component", f"gpubox-{DEP}")})
    assert single == list(zip(("endpoint", "ic"), render.ResourceNames.of(DEP).log_groups, strict=True))
    made = {("inference-component", f"gpubox-{DEP}-m0"), ("inference-component", f"gpubox-{DEP}-m2")}
    assert groups_of(DEP, made) == [
        ("endpoint", f"/aws/sagemaker/Endpoints/gpubox-{DEP}-m0"),
        ("ic", f"/aws/sagemaker/InferenceComponents/gpubox-{DEP}-m0"),
        ("ic-m2", f"/aws/sagemaker/InferenceComponents/gpubox-{DEP}-m2"),
    ]


def test_down_deletes_every_ics_log_group_once(gpubox_home):
    _slots(0, 1)
    groups = [r["name"] for r in down_requests(DeployedRecord(DEP).ledger(), DEP) if r["kind"] == "log-group"]
    assert groups == [
        f"/aws/sagemaker/Endpoints/gpubox-{DEP}-m0",
        f"/aws/sagemaker/InferenceComponents/gpubox-{DEP}-m0",
        f"/aws/sagemaker/InferenceComponents/gpubox-{DEP}-m1",
    ]


def test_plain_status_prints_a_line_per_model_only_for_a_models_deployment():
    from gpubox.views import status_lines

    doc = {
        "deployment": DEP,
        "state": "serving",
        "endpoint_status": "InService",
        "copies": {"current": 1, "desired": 1},
        "instances": {"current": 1, "desired": 1},
        "instance_type": "ml.p4d.24xlarge",
    }
    ics: dict[int, dict | None] = {
        1: {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 1, "DesiredCopyCount": 1}}
    }
    out = with_models(doc, ics, [{"name": "embed", "slot": 1, "engine": "tei"}], "vllm")
    assert status_lines(out)[1:3] == ["  main: vllm, serving, 1 of 1 copies", "  embed: tei, serving, 1 of 1 copies"]
    assert status_lines(with_models(doc, ics, []))[1:3] == [
        "  main: serving, 1 of 1 copies",
        "  slot 1: serving, 1 of 1 copies",
    ]
    assert status_lines(doc) == [f"{DEP}: serving, 1 of 1 copies, 1 instances (ml.p4d.24xlarge)"]

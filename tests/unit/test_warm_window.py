"""Design 3.6 and test 10.1-9's window half, pure: what a default deploy renders, the placeholder that keeps the hash
stable, the times apply fills in, start's puts and stop's deletes, down's order, legacy deployments (G11), status's
window warnings, and the consent card's wake line (C14). No stub and no fake service: where a real boto3 session is
used it has no credentials (the offline tier), so its first call stops at signing."""

import dataclasses
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import NoCredentialsError

from gpubox import config, consent, state, targets
from gpubox.card import view as card_view
from gpubox.config import TargetName, UserConfig
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import PHASE_DETAIL, Emitter, read_events, validate_doc
from gpubox.ledger import Ledger
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker import apply, aws as aws_mod, card as sm_card, lifecycle, preflight, render, status
from gpubox.targets.sagemaker.aws import Aws, Stack
from gpubox.targets.sagemaker.lifecycle import plan_lifecycle
from gpubox.targets.sagemaker.target import deployed_config
from gpubox.targets.sagemaker.teardown import STOP_BILLING, down_requests, slot
from gpubox.targets.sagemaker.writer import LedgeredWriter
from tests.harness.helpers import deployed, sample_doc

REPO = Path(__file__).resolve().parents[2]
SHIPPED = (render.WINDOW_ENABLED, render.WAKE_START_HOLDS_AT_ZERO)  # read at import, before any fixture sets them
DEP = "chat-a1b2c3"
T0 = datetime(2026, 10, 12, 10, 0, tzinfo=timezone.utc)  # C2: one fixed test time, and strings that match it
INP = render.Inputs(
    deployment=DEP,
    app="chat",
    model="fastino/gliner2-base-v1",
    revision="f" * 40,
    instance_type="ml.c6i.xlarge",
    engine=images.for_instance("ml.c6i.xlarge"),
    bucket="gpubox-123456789012-us-east-1",
    runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
    weights_files=("model.safetensors",),
    bundle_sha256="a" * 64,
    bundle_files=("app.py",),
    wake="start",
    warm_s=14400,
)
WINDOW = (f"gpubox-{DEP}-warm-until", f"gpubox-{DEP}-warm-until-2")
PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
HOLDS = "wake: start: a call at 0 copies gets 400 and wakes nothing; only an approved gpubox start brings a copy back"
FOUR_HOURS = (
    "warm window 4h, from the end of its smoke request: then it scales in to 0 copies and stays there until an "
    "approved gpubox start"
)


@pytest.fixture(autouse=True)
def s4_s5_passed(monkeypatch):
    """These tests pin the window as it ships with S4's and S5's passes committed. A rerun that fails one of them
    flips its constant back to the fail-safe (Task 0's table); test_the_window_is_off_until_s4_passes pins that half,
    and test_the_consent_card_says_what_a_call_at_zero_copies_does S5's."""
    monkeypatch.setattr(render, "WINDOW_ENABLED", True)
    monkeypatch.setattr(render, "WAKE_START_HOLDS_AT_ZERO", True)


def kinds(reqs):
    return [(r["kind"], r["name"]) for r in reqs]


def offline() -> Aws:
    """A real operator-shaped session with no credentials anywhere (the offline tier): any call stops at signing."""
    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.8")
    return Aws(boto3.Session(region_name="us-east-1"), "1" * 12, "us-east-1", stack, as_operator=True)


def test_the_gates_follow_the_committed_s4_and_s5_evidence():
    """R17, Task 0's table: the window ships on only with S4's committed pass, and the start-wake words say a call at
    0 copies wakes nothing only with S5's (the fail-safe without either is False)."""
    evidence = json.loads((REPO / "docs/spikes/p6/s4s5s8.json").read_text(encoding="utf-8"))
    passed = (evidence["s4"]["passed"] is True, evidence["s5"]["passed"] is True)
    assert passed == SHIPPED
    wake = next(f for f in dataclasses.fields(render.Inputs) if f.name == "wake")
    assert wake.default == config.WAKE_DEFAULT  # M-12: a render's default wake is the evidence-gated default
    assert render.WINDOW_GAP_S == 600
    assert (render.WARM_UNTIL, render.WARM_UNTIL_2) == ("at(${warm-until})", "at(${warm-until-2})")


def test_the_window_is_off_until_s4_passes(monkeypatch):
    monkeypatch.setattr(render, "WINDOW_ENABLED", False)
    assert render.window_requests(DEP, 14400) == []
    reqs = render.deploy_requests(replace(INP, wake="traffic"))
    assert ("alarm", render.ResourceNames.of(DEP).alarm) in kinds(reqs)  # today's wake path, unchanged
    assert not [r for r in reqs if r["kind"] == "scheduled-action" and not r.get("step")]


def test_a_default_deploy_has_no_wake_path_and_two_window_actions():
    reqs = render.deploy_requests(INP)
    n = render.ResourceNames.of(DEP)
    assert ("alarm", n.alarm) not in kinds(reqs) and ("scaling-policy", n.wake_policy) not in kinds(reqs)
    target = next(r for r in reqs if r["kind"] == "scalable-target")["request"]
    assert (target["MinCapacity"], target["MaxCapacity"]) == (0, 1)
    assert ("scaling-policy", n.tt_policy) in kinds(reqs)
    window = [r for r in reqs if r["kind"] == "scheduled-action" and not r.get("step")]
    assert [r["name"] for r in window] == list(WINDOW) == [n.warm_until, n.warm_until_2]
    assert [r["request"]["Schedule"] for r in window] == [render.WARM_UNTIL, render.WARM_UNTIL_2]
    for r in window:
        assert r["action"] == "update" and r["api"] == "application-autoscaling:PutScheduledAction"
        assert r["request"]["ScalableTargetAction"] == {"MinCapacity": 0, "MaxCapacity": 0}
        assert r["request"]["ResourceId"] == f"inference-component/gpubox-{DEP}"
        assert "Tags" not in r["request"] and r["api"] in render.UNTAGGED
    # last but the hold through the idle tail (2026-10-17): the scalable target must exist before an action names it
    assert reqs[-5:-3] == window
    render.validate(reqs)
    render.lint(reqs)  # plan_deploy lints every render: PutScheduledAction takes no Tags, so it is exempt (UNTAGGED)
    assert render.deploy_requests(INP) == reqs  # the same a minute later: the time is filled in at apply


def test_traffic_wake_keeps_the_alarm_and_a_window_of_none_has_no_actions():
    n = render.ResourceNames.of(DEP)
    reqs = render.deploy_requests(replace(INP, wake="traffic"))
    assert ("alarm", n.alarm) in kinds(reqs) and ("scaling-policy", n.wake_policy) in kinds(reqs)
    assert [r["name"] for r in reqs if r["kind"] == "scheduled-action" and not r.get("step")] == list(WINDOW)
    none = render.deploy_requests(replace(INP, wake="traffic", warm_s=None))
    assert not [r for r in none if r["kind"] == "scheduled-action" and not r.get("step")]
    render.lint(reqs)


def test_apply_fills_in_the_window_end_and_its_retry():
    window = render.window_requests(DEP, 3600)
    filled = apply.filled_window(window, T0, 3600)
    assert [r["request"]["Schedule"] for r in filled] == ["at(2026-10-12T11:00:00)", "at(2026-10-12T11:10:00)"]
    assert window[0]["request"]["Schedule"] == render.WARM_UNTIL  # the plan's own request is untouched
    assert apply.window_times(T0, 900) == ("2026-10-12T10:15:00", "2026-10-12T10:25:00")
    # Application Auto Scaling's at() reads UTC: a clock in another zone still writes the UTC wall time.
    assert apply.window_times(T0.astimezone(timezone(timedelta(hours=9))), 900) == apply.window_times(T0, 900)
    render.validate(filled)


def test_start_puts_a_fresh_window_and_stop_deletes_it():
    start = render.lifecycle_requests(DEP, "start", has_target=True, warm_s=14400)
    assert [(r["kind"], r["action"], r.get("step")) for r in start] == [
        ("scheduled-action", "update", None),  # M-3: before the cap lifts max copies to 1, never after
        ("scheduled-action", "update", None),
        ("scalable-target", "update", None),
        ("inference-component", "update", None),
        ("scalable-target", "update", "hold"),  # around the smoke (N5), and through the idle tail (2026-10-17)
        ("scalable-target", "update", "release"),  # at once, when the smoke fails
        ("scheduled-action", "update", "release-at"),  # at done + the idle tail, when it passed
    ]
    assert [r["request"]["Schedule"] for r in start[:2]] == [render.WARM_UNTIL, render.WARM_UNTIL_2]
    stop = render.lifecycle_requests(DEP, "stop", has_target=True, window_made=WINDOW)
    assert [(r["kind"], r["name"], r["action"]) for r in stop[-2:]] == [
        ("scheduled-action", WINDOW[0], "delete"),
        ("scheduled-action", WINDOW[1], "delete"),
    ]
    no_target = render.lifecycle_requests(DEP, "start", has_target=False, warm_s=14400)
    assert [r["kind"] for r in no_target] == ["inference-component"]  # nothing for an action to name
    assert not [
        r
        for r in render.lifecycle_requests(DEP, "start", has_target=True)
        if r["kind"] == "scheduled-action" and not r.get("step")
    ]
    render.validate(start + stop)
    render.lint_names(start + stop)


def test_a_legacy_start_removes_the_wake_path_first():
    n = render.ResourceNames.of(DEP)
    start = render.lifecycle_requests(
        DEP, "start", has_target=True, warm_s=14400, legacy=sorted(render.legacy_wake(DEP))
    )
    assert [(r["kind"], r["action"]) for r in start[:2]] == [("alarm", "delete"), ("scaling-policy", "delete")]
    assert start[0]["name"] == n.alarm and start[1]["name"] == n.wake_policy
    assert render.legacy_wake(DEP) == {("alarm", n.alarm), ("scaling-policy", n.wake_policy)}
    stop = render.lifecycle_requests(DEP, "stop", has_target=True, legacy=sorted(render.legacy_wake(DEP)))
    assert "delete" not in [r["action"] for r in stop]  # only a consented start (or deploy) removes it


def test_lifecycle_runs_the_deletes_and_the_window_in_order():
    """stop caps first, sets 0 copies, then deletes the window. start removes a legacy wake path, puts a first window
    before it lifts the cap (M-3: max copies is never 1 without a window), then asks for the copy. That first window
    covers the wait and the smoke; the window is put again only once the smoke passed (N-3: lifecycle.rewindow, in
    held_smoke), so a load longer than the window can't lose its copy mid-smoke."""

    def order(command: str, **kw) -> list[tuple[str, str]]:
        plan = {"command": command, "requests": render.lifecycle_requests(DEP, command, has_target=True, **kw)}
        out = []
        for step, r in lifecycle.steps(plan):
            kinds_ = r.get("kind") or ",".join(x["kind"] for x in r.get("requests", []))
            out.append((f"{step} (first)" if r.get("first") else step, kinds_))
        return out

    assert order("stop", window_made=WINDOW) == [
        ("cap", "scalable-target"),
        ("copies", "inference-component"),
        ("delete", "scheduled-action"),
        ("delete", "scheduled-action"),
        ("wait", ""),
    ]
    assert order("start", warm_s=14400, legacy=sorted(render.legacy_wake(DEP))) == [
        ("settle", ""),
        ("armed", ""),
        ("delete", "alarm"),
        ("delete", "scaling-policy"),
        ("window (first)", "scheduled-action,scheduled-action"),
        ("cap", "scalable-target"),
        ("hold", "scalable-target"),
        ("copies", "inference-component"),
        ("wait", ""),
    ]
    assert "window" not in [step for step, _ in order("start")]  # no window to put: no step


def test_starts_first_window_outlasts_its_wait_and_the_second_counts_from_the_smoke():
    """M-2: the first window (before the cap) counts from start's deadline, the latest the copy can be up, so it can't
    end a copy that is still waking (a GPU wake from 0 instances took 14.7 min, M0 (j)); past the deadline, from now.
    The second, put once the smoke passed (N-3, lifecycle.rewindow), counts from then."""
    assert lifecycle.first_window_from(1000.0, wall=T0, mono=400.0) == T0 + timedelta(seconds=600)
    assert lifecycle.first_window_from(1000.0, wall=T0, mono=1200.0) == T0


def test_starts_second_window_tries_a_fresh_session_and_names_when_the_first_ends(gpubox_home):
    """N-2: once start's smoke passed, the window is put again with each session in turn, as the hold's release is
    (the apply's, then a fresh one where gpubox can make one): a session that ran out during a long load still gets
    the window set. When every session fails, the error says scale to zero is armed and when the first window,
    put before the copy was asked for, still ends the copy. Offline both sessions stop at signing, and the ledger,
    which records both actions already, gets no record (F-1)."""
    deployed(DEP, wake="start")
    led = Ledger(state.ledger_path(DEP))
    before = led.records()
    plan = {"deployment": DEP, "requests": lifecycle_plan("start"), "warm_s": 14400, "price_per_hour": PRICE}
    fresh: list[str] = []

    def reconnect() -> Aws:
        fresh.append("asked")
        return offline()

    first_end = "2026-10-12T15:00:00.000Z"
    with pytest.raises(GpuboxError) as e:
        lifecycle.rewindow([offline, reconnect], led, plan, first_end)
    assert (e.value.cls, e.value.code) == ("preflight", "scaling-not-armed") and fresh == ["asked"]
    assert e.value.cause.startswith("the smoke passed, but its warm window couldn't be set (NoCredentialsError: ")
    assert "Scale to zero is armed" in e.value.fix and f"still ends it at {first_end}" in e.value.fix
    assert f"`gpubox stop -d {DEP}`" in e.value.fix and "$0.204/h" in e.value.fix
    assert "nothing to end it" not in e.value.fix and "around the clock" not in e.value.fix
    assert led.records() == before
    no_window = {**plan, "requests": [r for r in plan["requests"] if r["kind"] != "scheduled-action"]}
    assert lifecycle.rewindow([reconnect], led, no_window, None) is None and fresh == ["asked"]  # nothing to put


def test_a_default_deploy_over_a_legacy_deployment_deletes_its_wake_path():
    """G11: the fresh render doesn't name the old alarm and policy, so live_state probes them and reconcile deletes them."""
    n = render.ResourceNames.of(DEP)
    fresh = render.deploy_requests(INP)
    model = next(r for r in fresh if r["kind"] == "inference-component")["request"]["Specification"]["ModelName"]
    live = render.Live(
        endpoint_config=next(r for r in fresh if r["kind"] == "endpoint")["request"]["EndpointConfigName"],
        endpoint_status="InService",
        ic_model=model,
        ic_status="InService",
        ic_copies=(1, 1),
        scaling={
            ("scalable-target", n.resource_id),
            ("scaling-policy", n.tt_policy),
            ("scaling-policy", n.wake_policy),
            ("alarm", n.alarm),
        },
    )
    reqs = render.reconcile(fresh, live, wake="start")
    deletes = [(r["kind"], r["name"]) for r in reqs if r["action"] == "delete"]
    assert deletes == [("alarm", n.alarm), ("scaling-policy", n.wake_policy)]
    assert [r["action"] for r in reqs if r["kind"] == "scheduled-action" and not r.get("step")] == [
        "update",
        "update",
    ]  # a fresh window
    assert render.reconcile(fresh, live) == render.reconcile(fresh, live, wake="traffic")  # traffic keeps them
    assert not [r for r in render.reconcile(fresh, live) if r["action"] == "delete"]
    render.validate(reqs)
    render.lint(reqs)


@pytest.mark.parametrize(("wake", "why"), [("traffic", 'warm = "none"'), ("start", 'idle = "off"')])
def test_a_deploy_with_no_window_deletes_a_live_one(wake, why):
    """I-2: a deploy approved with no window (traffic wake with warm = "none", or an always-warm idle = "off") over a
    deployment whose earlier window is still set: the render doesn't name those actions, so plan reads them
    (unrendered, live_state's extra) and reconcile deletes them; else the old action would cap the deployment at 0
    copies at its time, against what the card said. A render with a window never reads the old one: it puts anew."""
    n = render.ResourceNames.of(DEP)
    fresh = render.deploy_requests(replace(INP, wake=wake, warm_s=None))
    assert not [r for r in fresh if r["kind"] == "scheduled-action" and not r.get("step")], why
    window = {("scheduled-action", name) for name in WINDOW}
    assert window <= render.unrendered(DEP, fresh, wake)
    assert not window & render.unrendered(DEP, render.deploy_requests(INP), "start")
    model = next(r for r in fresh if r["kind"] == "inference-component")["request"]["Specification"]["ModelName"]
    wake_path = {("scaling-policy", n.wake_policy), ("alarm", n.alarm)} if wake == "traffic" else set()
    live = render.Live(
        endpoint_config=next(r for r in fresh if r["kind"] == "endpoint")["request"]["EndpointConfigName"],
        endpoint_status="InService",
        ic_model=model,
        ic_status="InService",
        ic_copies=(1, 1),
        scaling={("scalable-target", n.resource_id), ("scaling-policy", n.tt_policy), *window, *wake_path},
    )
    reqs = render.reconcile(fresh, live, wake=wake)
    assert [(r["kind"], r["name"], r["action"]) for r in reqs if r["action"] == "delete"] == [
        ("scheduled-action", WINDOW[0], "delete"),
        ("scheduled-action", WINDOW[1], "delete"),
    ]
    render.validate(reqs)
    render.lint(reqs)


def test_a_start_with_no_window_deletes_the_old_one(gpubox_home):
    """I-2 for start: the last approval set no window (here a start approved with warm = "none"), and the ledger
    records the earlier deploy's window: start deletes it before it lifts the cap, so no old action caps it at 0."""
    deployed(DEP, wake="start")
    Ledger(state.ledger_path(DEP)).append("plan", plan_hash="1" * 64, command="start", wake="traffic", warm_s=None)
    start = lifecycle_plan("start")
    assert [(r["kind"], r["name"], r["action"]) for r in start[:2]] == [
        ("scheduled-action", WINDOW[0], "delete"),
        ("scheduled-action", WINDOW[1], "delete"),
    ]
    assert [r["kind"] for r in start[2:4]] == ["scalable-target", "inference-component"]
    pure = render.lifecycle_requests(DEP, "start", has_target=True, warm_s=None, window_made=WINDOW)
    assert [r["action"] for r in pure if r["kind"] == "scheduled-action" and not r.get("step")] == ["delete", "delete"]
    with_window = render.lifecycle_requests(DEP, "start", has_target=True, warm_s=900, window_made=WINDOW)
    assert [r["action"] for r in with_window if r["kind"] == "scheduled-action" and not r.get("step")] == [
        "update",
        "update",
    ]  # upserts


def test_an_idle_deploy_with_only_a_window_is_still_refused():
    n = render.ResourceNames.of(DEP)
    fresh = render.deploy_requests(INP)
    model = next(r for r in fresh if r["kind"] == "inference-component")["request"]["Specification"]["ModelName"]
    live = render.Live(
        blobs={r["name"] for r in fresh if r["kind"] in {"weights", "bundle"}},
        models={r["name"] for r in fresh if r["kind"] == "model"},
        endpoint_configs={r["name"] for r in fresh if r["kind"] == "endpoint-config"},
        endpoint_config=next(r for r in fresh if r["kind"] == "endpoint")["request"]["EndpointConfigName"],
        endpoint_status="InService",
        ic_model=model,
        ic_status="InService",
        ic_copies=(0, 0),
        scaling={("scalable-target", n.resource_id), ("scaling-policy", n.tt_policy)},
        target_max=0,
    )
    with pytest.raises(GpuboxError) as e:
        render.reconcile(fresh, live, wake="start")
    assert e.value.code == "stopped" and "warm window" in e.value.cause
    assert "gpubox start" in e.value.fix and "fresh warm window" in e.value.fix


def test_plan_reads_no_window_and_probes_the_legacy_wake_path():
    """The window is always put (an upsert), so the plan reads none of it: a request set of window actions alone
    makes no AWS call. The legacy wake path a fresh render doesn't name is read (`extra`): here a real read on a
    session with no credentials, which stops at signing."""
    assert preflight.live_state(offline(), render.window_requests(DEP, 14400)) == render.Live()
    with pytest.raises(NoCredentialsError):
        preflight.live_state(offline(), [], extra=sorted(render.legacy_wake(DEP)))


def test_down_deletes_the_window_after_the_ic_and_before_the_target(gpubox_home):
    """M-11 (amends Task 7's R374): a wake = "start" deployment's down deletes both scheduled actions once the IC and
    its endpoint are gone, then target tracking and the scalable target. A down that stops part way never leaves a
    copy whose window was deleted: under steady traffic it would never idle, and nothing would end it."""
    deployed(DEP, wake="start")
    reqs = down_requests(Ledger(state.ledger_path(DEP)).replay(), DEP)
    kinds_ = [r["kind"] for r in reqs]
    window = [r for r in reqs if r["kind"] == "scheduled-action"]
    assert [r["name"] for r in window] == list(WINDOW) and "alarm" not in kinds_
    assert STOP_BILLING == ("alarm", "wake-policy") and not [r for r in window if slot(r) in STOP_BILLING]
    assert kinds_.index("inference-component") < kinds_.index("endpoint") < kinds_.index("scheduled-action")
    assert kinds_.index("scheduled-action") < kinds_.index("scaling-policy") < kinds_.index("scalable-target")
    assert {r["request"]["ResourceId"] for r in window} == {f"inference-component/gpubox-{DEP}"}
    assert [render.window_resource_id(name) for name in WINDOW] == [f"inference-component/gpubox-{DEP}"] * 2
    render.validate(reqs)


def test_the_wake_choice_and_its_alarm_survive_the_next_deploy(gpubox_home):
    """Q4/R5 across two deploys: the first was approved with "Yes, others will call it" (plan.json's wake is
    traffic). The second deploy's gpubox.toml doesn't name wake, so make_plan carries traffic (deploy_choices from
    last_window, Task 6): its render keeps the wake policy and the alarm, and reconcile against the live first deploy
    deletes neither."""
    deployed(DEP, wake="traffic")
    cfg = config.AppConfig(
        deployment=DEP,
        app="chat",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="",
        target=TargetName.SAGEMAKER,
        region="us-east-1",
    )
    carried = targets.deploy_choices(cfg, targets.last_window(DEP))
    assert carried == {"wake": "traffic"}
    n = render.ResourceNames.of(DEP)
    fresh = render.deploy_requests(replace(INP, **carried))
    assert {("alarm", n.alarm), ("scaling-policy", n.wake_policy)} <= set(kinds(fresh))
    model = next(r for r in fresh if r["kind"] == "inference-component")["request"]["Specification"]["ModelName"]
    live = render.Live(
        endpoint_config=next(r for r in fresh if r["kind"] == "endpoint")["request"]["EndpointConfigName"],
        endpoint_status="InService",
        ic_model=model,
        ic_status="InService",
        ic_copies=(1, 1),
        scaling={
            ("scalable-target", n.resource_id),
            ("scaling-policy", n.tt_policy),
            ("scaling-policy", n.wake_policy),
            ("alarm", n.alarm),
        },
    )
    reqs = render.reconcile(fresh, live, wake=carried["wake"])
    assert [(r["kind"], r["name"]) for r in reqs if r["action"] == "delete"] == []


def lifecycle_plan(command: str) -> list[dict]:
    """A stop or start plan's requests the way make_plan gets them: planned from what is deployed (deployed_config)."""
    ctx = PlanContext(command=command, app=deployed_config(DEP), user=UserConfig(), region="us-east-1", detection=None)
    return plan_lifecycle(ctx).requests


@pytest.mark.parametrize("wake", ["start", "traffic", "legacy"])
def test_stop_and_start_plan_the_window_from_the_ledger(gpubox_home, wake):
    """No AWS call. A start warms with the approved window (the last deploy's or start's, last_window) and removes a
    legacy wake path, which a deployment from before P6 has (G11, design 11.3-4: it moves to the defaults); one that
    chose traffic wake keeps its alarm. A stop deletes the window actions the ledger records, by their exact names."""
    deployed(DEP, wake=wake)
    n = render.ResourceNames.of(DEP)
    start = lifecycle_plan("start")
    puts = [r for r in start if r["kind"] == "scheduled-action" and not r.get("step")]
    assert [(r["name"], r["action"]) for r in puts] == [(WINDOW[0], "update"), (WINDOW[1], "update")]
    deletes = [(r["kind"], r["name"]) for r in start if r["action"] == "delete"]
    assert deletes == ([("alarm", n.alarm), ("scaling-policy", n.wake_policy)] if wake == "legacy" else [])
    window = list(WINDOW) if wake == "start" else []
    stop = lifecycle_plan("stop")
    assert [(r["kind"], r["action"]) for r in stop[:2]] == [
        ("scalable-target", "update"),
        ("inference-component", "update"),
    ]
    assert [(r["name"], r["action"]) for r in stop[2:]] == [(name, "delete") for name in window]
    # A record the ledger holds under another deployment's window name is never deleted by this one's stop.
    led = Ledger(state.ledger_path(DEP))
    led.append("intent", resource_kind="scheduled-action", name=f"gpubox-{DEP}-x-d4e5f6-warm-until")
    assert [r["name"] for r in lifecycle_plan("stop") if r["kind"] == "scheduled-action"] == window


def test_only_a_start_plans_wake_path_deletes_go_with_scaling_armed():
    """A wake = "start" plan's deletes of the alarm and the wake policy are a legacy path's (G11): they run in
    scaling-armed (Arming), not with the IC. A traffic plan's are a recreated IC's, which create-ic runs."""
    n = render.ResourceNames.of(DEP)
    old = [render.delete_request("alarm", n.alarm), render.delete_request("scaling-policy", n.wake_policy)]
    window = render.window_requests(DEP, 900)
    plan = {"deployment": DEP, "wake": "start", "warm_s": 900, "requests": [*old, *window]}
    assert apply.legacy_of(plan) == old and apply.window_of(plan) == window
    assert apply.legacy_of({**plan, "wake": "traffic"}) == []
    assert apply.legacy_of({k: v for k, v in plan.items() if k != "wake"}) == []  # a plan from before P6
    arming = apply.Arming.of(plan)
    assert (arming.legacy, arming.window, arming.warm_s, arming.scaling, arming.reused) == (old, window, 900, [], [])


def test_put_window_records_its_intent_before_the_call(gpubox_home):
    """No window, nothing to put. Otherwise each action's ledger intent goes first (down then finds it whatever the
    call did): here the call stops at signing, so the first action is an intent and the second never started."""
    led = Ledger(state.ledger_path(DEP))
    led.append("header", deployment=DEP, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64)
    assert apply.put_window(offline(), led, [], 14400) is None
    assert apply.put_window(offline(), led, render.window_requests(DEP, 14400), None) is None
    with pytest.raises(NoCredentialsError):
        apply.put_window(offline(), led, render.window_requests(DEP, 14400), 14400, now=T0)
    st = led.replay()
    assert [(k, r.status) for k, r in st.resources.items()] == [(("scheduled-action", WINDOW[0]), "intent")]


def test_putting_a_window_the_ledger_records_adds_no_record(gpubox_home):
    """A redeploy, or a start after the window ended, puts the window again while the ledger records both actions
    `created` (one-time actions stay after they fire, s4s5s8.json). PutScheduledAction is an upsert, so the ledger
    needs no new record, and gets none: a second intent on a live record is refused (Ledger._check). Here the call
    stops at signing, and the ledger is as it was."""
    deployed(DEP, wake="start")
    led = Ledger(state.ledger_path(DEP))
    before = led.records()
    with pytest.raises(NoCredentialsError):
        apply.put_window(offline(), led, render.window_requests(DEP, 14400), 14400, now=T0)
    assert led.records() == before


def test_each_apply_records_the_session_policy_it_ran_under(gpubox_home):
    """M-7: the ledger records, for each apply, a digest of the session policy its own operator session was assumed
    with (aws.policy_digest of what operator_assume sent; "off" without one), so a T2 run checks the apply's own
    session, not one rebuilt after it. A session gpubox didn't assume (no digest) records nothing."""
    assert aws_mod.policy_digest(None) == "off"
    assert aws_mod.policy_digest("{}") == hashlib.sha256(b"{}").hexdigest()
    led = Ledger(state.ledger_path(DEP))
    plan = {
        "command": "deploy",
        "deployment": DEP,
        "target": "sagemaker",
        "account": "1" * 12,
        "region": "us-east-1",
        "plan_hash": "0" * 64,
        "price_per_hour": "unknown",
    }
    session = Aws(boto3.Session(region_name="us-east-1"), "1" * 12, "us-east-1", offline().stack, True)
    session.session_policy = aws_mod.policy_digest("{}")
    LedgeredWriter(session, led).record_plan(plan)
    LedgeredWriter(session, led).record_plan({**plan, "command": "stop", "plan_hash": "1" * 64})
    LedgeredWriter(offline(), led).record_plan({**plan, "command": "start", "plan_hash": "2" * 64})
    assert [r.get("session_policy") for r in led.records()] == [hashlib.sha256(b"{}").hexdigest()] * 2 + [None]


def test_status_warns_when_a_copy_outlives_its_window():
    first, second = T0, T0 + timedelta(minutes=10)

    def codes(now: datetime, copies: int = 1, wake: str = "start") -> list[str]:
        return [w["code"] for w in status.window_warnings(now, first, second, copies, alarm=False, wake=wake)]

    assert codes(T0 - timedelta(minutes=1)) == []
    # S4's action applied 32 s late: inside the slack, a copy still up is no warning yet.
    assert status.WINDOW_SLACK_S >= 60 and codes(T0 + timedelta(seconds=status.WINDOW_SLACK_S)) == []
    late = status.window_warnings(T0 + timedelta(minutes=2), first, second, 1, alarm=False, wake="start")
    assert [w["code"] for w in late] == ["warm-past-window"] and "2026-10-12T10:00:00.000Z" in late[0]["message"]
    stuck = status.window_warnings(T0 + timedelta(minutes=16), first, second, 1, alarm=False, wake="start")
    assert [w["code"] for w in stuck] == ["stuck-past-window"] and "gpubox stop" in stuck[0]["message"]
    assert "2026-10-12T10:00:00.000Z" in stuck[0]["message"]
    assert codes(T0 + timedelta(minutes=16), copies=0) == []
    assert codes(T0 + timedelta(minutes=16), wake="traffic") == ["stuck-past-window"]
    # M-4: a copy whose desired count is already 0 is scaling in (S4: about 50 s after the end), so it isn't news;
    # one still up 5 min past the second action is stuck whatever its desired count says.
    later = T0 + timedelta(minutes=2)
    assert status.window_warnings(later, first, second, 1, alarm=False, wake="start", desired=0) == []
    stuck_in = status.window_warnings(
        T0 + timedelta(minutes=16), first, second, 1, alarm=False, wake="start", desired=0
    )
    assert [w["code"] for w in stuck_in] == ["stuck-past-window"]


def test_status_warns_when_a_copy_has_no_window_to_end_it():
    """M-4: wake = "start", a copy up, and neither window action there (a down that stopped part way, an action
    deleted by hand): nothing ends it under traffic. Not for a deployment approved with no window (idle = "off"), nor
    for a legacy one, which says legacy-wake instead; traffic wake with its window gone is warned too."""

    def codes(copies: int = 1, *, alarm: bool = False, wake: str = "start", windowed: bool = True) -> list[str]:
        out = status.window_warnings(T0, None, None, copies, alarm=alarm, wake=wake, windowed=windowed)
        return [w["code"] for w in out]

    warned = status.window_warnings(T0, None, None, 1, alarm=False, wake="start")
    assert [w["code"] for w in warned] == ["no-window"] and "gpubox stop" in warned[0]["message"]
    assert codes(copies=0) == [] and codes(windowed=False) == []
    assert codes(alarm=True) == ["legacy-wake"]
    assert codes(alarm=True, wake="traffic") == ["no-window"]


@pytest.mark.parametrize(
    ("wake", "want"),
    [
        ("legacy", (config.WAKE_DEFAULT, config.WARM_DEFAULT_S)),
        ("traffic", ("traffic", 14400)),
        ("start", ("start", 14400)),
    ],
)
def test_status_reads_the_approved_wake_and_window(gpubox_home, wake, want):
    """M-5 (C6 in a T0 place): status judges a deployment by what was last approved for a deploy or a start
    (targets.last_window); one from before P6 recorded none, so the defaults, as deployed_config uses them."""
    deployed(DEP, wake=wake)
    assert status.approved(DEP) == want
    legacy = status.window_warnings(T0, None, None, 0, alarm=True, wake="start")
    assert [w["code"] for w in legacy] == ["legacy-wake"]
    assert status.window_warnings(T0, None, None, 0, alarm=True, wake="traffic") == []  # the alarm it chose
    assert status.window_end({"Schedule": "at(2026-10-12T10:00:00)"}) == T0
    assert status.window_end(None) is None
    for odd in ("cron(0 10 * * ? *)", "at(2026-10-12T10:00:00)\n", "at(2026-10-12)", "at(2026-13-45T99:99:99)", ""):
        assert status.window_end({"Schedule": odd}) is None, odd
    assert status.ARMED == ("scalable-target", "scaling-policy")
    n = render.ResourceNames.of(DEP)
    assert status.armed_resources(DEP) == [("scalable-target", n.resource_id), ("scaling-policy", n.tt_policy)]


def test_the_status_doc_carries_the_window_end_and_its_warnings():
    """with_window (pure): the window's end from the first action's Describe, or None without one, and the window
    warnings after any the document already holds. The document stays a valid status document."""
    base = {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "serving"}
    header = {"account": "123456789012", "region": "us-east-1"}
    ic = {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 1, "DesiredCopyCount": 1}}
    ep = {"EndpointStatus": "InService", "ProductionVariants": [{"CurrentInstanceCount": 1, "DesiredInstanceCount": 1}]}
    w1, w2 = {"Schedule": "at(2026-10-12T10:00:00)"}, {"Schedule": "at(2026-10-12T10:10:00)"}
    plain = status.report(base, header, {}, ep, ic, True)
    out = status.with_window(plain, w1, w2, alarm=False, wake="start", now=T0 + timedelta(minutes=2))
    assert out["warm_until"] == "2026-10-12T10:00:00.000Z"
    assert [w["code"] for w in out["warnings"]] == ["warm-past-window"]
    validate_doc("status", out)
    held = {**plain, "warnings": [{"code": "earlier", "message": "m"}]}
    again = status.with_window(held, w1, w2, alarm=False, wake="start", now=T0 + timedelta(minutes=2))
    assert [w["code"] for w in again["warnings"]] == ["earlier", "warm-past-window"]
    quiet = status.with_window(plain, None, None, alarm=False, wake="start", now=T0, windowed=False)  # idle = "off"
    assert quiet["warm_until"] is None and "warnings" not in quiet
    validate_doc("status", quiet)
    gone = status.with_window(plain, None, None, alarm=False, wake="start", now=T0)  # approved with one: it's gone
    assert gone["warm_until"] is None and [w["code"] for w in gone["warnings"]] == ["no-window"]
    validate_doc("status", gone)


def test_a_deploy_on_its_way_to_scaling_armed_is_not_warned_no_window(gpubox_home):
    """N-1: a deploy between its IC's InService and scaling-armed has its copy up and no window yet: scaling-armed puts
    it in a moment. While the apply holds the deployment's lock (busy_state, held here on another descriptor as the
    apply's process would), status doesn't warn no-window; once the lock is gone (an apply that died there), the
    warning stands. window_doc is what status() runs after its reads."""
    Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False).emit("plan", "started", {"command": "deploy"})
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header",
        deployment=DEP,
        target="sagemaker",
        account="1" * 12,
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
        wake="start",
        warm_s=900,
    )
    base = {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "deploying"}
    ic = {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 1, "DesiredCopyCount": 1}}
    ep = {"EndpointStatus": "InService", "ProductionVariants": [{"CurrentInstanceCount": 1, "DesiredInstanceCount": 1}]}
    doc = status.report(base, {"account": "1" * 12, "region": "us-east-1"}, {}, ep, ic, False)  # not armed yet

    def codes(d: dict) -> list[str]:
        return [w["code"] for w in d.get("warnings", [])]

    lock = consent.ApplyLock(DEP).acquire()
    try:
        during, busy = status.window_doc(DEP, led.replay(), doc, None, None, alarm=False, now=T0)
    finally:
        lock.release()
    assert busy == "deploying" and "no-window" not in codes(during) and during["warm_until"] is None
    after, idle = status.window_doc(DEP, led.replay(), doc, None, None, alarm=False, now=T0)
    assert idle is None and codes(after) == ["no-window"]
    validate_doc("status", after)
    # final review lifecycle.1: `gpubox idle off` deleted the window on purpose (approved() reads deploy and start
    # plans only), so an always-on copy with no window is no warning
    led.append("setting", key="idle", value="off")
    off, _ = status.window_doc(DEP, led.replay(), doc, None, None, alarm=False, now=T0)
    assert "no-window" not in codes(off), codes(off)


def test_the_window_end_reaches_the_events(gpubox_home):
    """scaling-armed's and start's detail carry the window's end (the T2 test reads it), a timestamp only: the real
    emitter checks each phase's detail against its schema before it writes the line."""
    assert PHASE_DETAIL["properties"]["warm_until"] == {"type": "string"}
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("scaling-armed", "succeeded", {"reused": False, "warm_until": "2026-10-12T14:00:00.000Z"})
    em.emit("start", "succeeded", {"seconds": 1.0, "copies": 1, "warm_until": "2026-10-12T14:00:00.000Z"})
    assert [e["detail"].get("warm_until") for e in read_events(state.events_path(DEP))] == [
        "2026-10-12T14:00:00.000Z"
    ] * 2


def test_the_consent_card_says_what_a_call_at_zero_copies_does(monkeypatch):
    """C14 (Task 0's S5 branch): with wake = "start" the card says a call at 0 copies wakes nothing only while S5's
    pass is committed (WAKE_START_HOLDS_AT_ZERO); without it, that a call inside the window can bring a copy back and
    the window still ends it. Traffic wake says who can wake it. A stop, a down and a plan with no wake say none."""
    doc = {**sample_doc(), "wake": "start", "warm_s": 14400}

    def card(d: dict) -> list[str]:
        return card_view.card_lines(d, None)[0]

    assert sm_card.wake_line(doc) == f"{HOLDS}; {FOUR_HOURS}"
    assert f"  {HOLDS}; {FOUR_HOURS}" in card(doc)
    monkeypatch.setattr(render, "WAKE_START_HOLDS_AT_ZERO", False)
    s5_failed = "wake: start: inside its window, a call can bring a copy back; the window still ends it"
    assert sm_card.wake_line(doc) == f"{s5_failed}; {FOUR_HOURS}"
    assert not any("wakes nothing" in x for x in card(doc)) and f"  {s5_failed}; {FOUR_HOURS}" in card(doc)
    assert sm_card.wake_line({**doc, "wake": "traffic", "warm_s": None}) == (
        "wake: traffic: anyone who can invoke it, your agent included, can wake it at 0 copies, and each wake "
        "bills; no warm window: nothing scales it in on a schedule"
    )
    assert "warm window 90m, from the end" in (sm_card.wake_line({**doc, "warm_s": 5400}) or "")
    assert "warm window 61 s, from the end" in (sm_card.wake_line({**doc, "warm_s": 61}) or "")  # an odd stored value
    # N-3: a start's window counts from the end of its smoke request, as a deploy's does (lifecycle.rewindow puts it
    # again then; the first window covers the wait and the smoke).
    assert sm_card.wake_line({**doc, "command": "start"}) == sm_card.wake_line(doc) == f"{s5_failed}; {FOUR_HOURS}"
    # M-6: with the window gate at its fail-safe (S4 not passed) no window is put, so the card promises none.
    monkeypatch.setattr(render, "WINDOW_ENABLED", False)
    assert sm_card.wake_line(doc) == f"{s5_failed}; no warm window: nothing scales it in on a schedule"
    for none in ({**doc, "command": "stop"}, {**doc, "command": "down"}, sample_doc(), {**doc, "target": "eks"}):
        assert sm_card.wake_line(none) is None

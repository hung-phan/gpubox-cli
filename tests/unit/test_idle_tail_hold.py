"""The idle tail starts when an apply is done (human, 2026-10-17: "I think we should wait for the deployment to be done
before doing anything. we can just simply check the state."). Target tracking's scale-in alarm counts 15 min of low
concurrency from the IC's first copy, and an update in place, an unchanged deploy and a start keep the IC, so the
redeploy T2's copy (first up at 16:00:35, its redeploy serving at 16:14:14) was at 0 copies when step 3 planned
(the rerun of 2026-10-17), well before the card's "0 copies after 15 min". Every apply that ends serving at a floor
of 0 now keeps min copies 1 and puts one scheduled action that sets it back to the floor at done plus the idle tail
(render.tail_hold, render.release_at). Offline: no AWS call."""

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from gpubox import consent, plan
from gpubox.errors import GpuboxError
from gpubox.events import PhaseDetail, validate_event
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import apply, card as sm_card, idle, render, status
from gpubox.targets.sagemaker.lifecycle import IDLE_ALARM_LAG_S, IDLE_TAIL_CPU, IDLE_TAIL_GPU
from gpubox.targets.sagemaker.render import ScalingBounds
from gpubox.targets.sagemaker.view import SageMakerView
from gpubox.targets.sagemaker.writer import LedgeredWriter
from tests.harness.helpers import DEP
from tests.unit.test_rolling_render import BLANK, V2, serving, surged
from tests.unit.test_sagemaker_render import inputs

DONE = datetime(2026, 10, 17, 16, 14, 14, tzinfo=timezone.utc)
CPU_TAIL, GPU_TAIL = IDLE_TAIL_CPU, IDLE_TAIL_GPU  # the product's own tails, never re-typed here
CPU_S = CPU_TAIL["to_zero_copies_s"]  # the CPU tail to 0 copies, in seconds
COPIES_MIN = f"{CPU_S / 60:.0f} min"  # the card's whole minutes: to 0 copies, then to 0 instances
INSTANCES_MIN = f"{CPU_TAIL['to_zero_instances_s'] / 60:.0f} min"


def steps(reqs: list[dict]) -> dict[str, dict]:
    return {r["step"]: r for r in reqs if r.get("step") in {render.HOLD, render.RELEASE, render.RELEASE_AT}}


def held_through_the_tail(reqs: list[dict], dep: str = DEP) -> None:
    """The three steps of render.tail_hold: min copies 1, its release at once, and its end at done + the tail."""
    got = steps(reqs)
    assert set(got) == {render.HOLD, render.RELEASE, render.RELEASE_AT}, got
    rid = render.ResourceNames.of(dep).resource_id
    assert got[render.HOLD]["request"]["MinCapacity"] >= 1 and got[render.HOLD]["name"] == rid
    assert got[render.RELEASE]["request"]["MinCapacity"] == 0
    end = got[render.RELEASE_AT]
    assert (end["kind"], end["name"], end["action"]) == ("scheduled-action", f"gpubox-{dep}-idle-from", "update")
    assert end["api"] == "application-autoscaling:PutScheduledAction"
    assert end["request"] == {
        "ServiceNamespace": "sagemaker",
        "ScheduledActionName": f"gpubox-{dep}-idle-from",
        "ResourceId": rid,
        "ScalableDimension": render.DIM,
        "Schedule": render.IDLE_FROM,
        "ScalableTargetAction": {"MinCapacity": 0},
    }
    render.validate(reqs)
    render.lint_names(reqs)


def test_every_apply_that_ends_serving_at_a_floor_of_0_holds_its_copy_through_the_idle_tail():
    fresh = render.deploy_requests(inputs())
    held_through_the_tail(fresh)  # a first deploy, and a recreate (the same render)
    # an unchanged deploy over a serving copy: the steps stay `update` while every resource is `none`
    same = serving(render.deploy_requests(dataclasses.replace(BLANK)))
    unchanged = render.reconcile(render.deploy_requests(BLANK), same, wake=BLANK.wake)
    assert {r["action"] for r in unchanged if not r.get("step")} == {"none"}
    held_through_the_tail(unchanged, BLANK.deployment)
    # an update in place: its own hold (kept_min) and release, and the end at the tail
    rolled = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    assert "kept_min" in steps(rolled)[render.HOLD] and render.step_of(rolled, render.ROLLBACK) is not None
    held_through_the_tail(rolled, BLANK.deployment)
    # a start
    held_through_the_tail(render.lifecycle_requests(DEP, "start", has_target=True))


def test_the_hold_s_end_is_the_second_its_at_schedule_names():
    """At() has whole seconds and status reads the end back from the scheduled action, so the end gpubox records (the
    ledger's idle_from, the event's, the result's) is that second, never a false .416 (the CPU run of 2026-10-18:
    status said .000Z, scaling-armed .416Z). Rounded up, so the hold never ends before the tail."""
    at = apply.idle_from_at({"idle_tail": CPU_TAIL}, DONE + timedelta(milliseconds=416))
    filled = apply.filled_release_at(render.release_at(DEP, 0), at)
    assert at == status.window_end(filled["request"]) == DONE + timedelta(seconds=CPU_S + 1)
    assert apply.idle_from_at({"idle_tail": CPU_TAIL}, DONE) == DONE + timedelta(seconds=CPU_S)  # a whole second stays


def test_a_floor_of_1_holds_nothing_past_its_apply():
    """Warm (min copies 1) never scales below its floor, so no end is put; start keeps N5's hold and release."""
    warm = render.deploy_requests(inputs(min_copies=1, max_copies=1))
    assert render.step_of(warm, render.RELEASE_AT) is None and render.step_of(warm, render.HOLD) is None
    start = render.lifecycle_requests(DEP, "start", has_target=True, min_copies=1)
    assert [r.get("step") for r in start if r.get("step")] == [render.HOLD, render.RELEASE]
    assert render.tail_hold(DEP, 1) == []


def test_the_hold_ends_at_done_plus_the_idle_tail_the_card_states():
    assert apply.idle_from_at({"idle_tail": CPU_TAIL}, DONE) == DONE + timedelta(seconds=CPU_S)
    assert apply.idle_from_at({"idle_tail": GPU_TAIL}, DONE) == DONE + timedelta(seconds=GPU_TAIL["to_zero_copies_s"])
    assert apply.idle_from_at({"idle_tail": "unknown"}, DONE) == DONE + timedelta(seconds=CPU_S)  # never too short
    end = render.release_at(DEP, 0)
    filled = apply.filled_release_at(end, apply.idle_from_at({"idle_tail": CPU_TAIL}, DONE))
    assert filled["request"]["Schedule"] == "at(2026-10-17T16:29:14)"  # DONE + the CPU tail, in AAS's at(), UTC
    assert end["request"]["Schedule"] == render.IDLE_FROM  # the plan's own request, which the hash covers
    render.validate([filled])
    # the window's puts never take it: it's a step of its own, with its own time
    assert apply.window_of({"requests": render.deploy_requests(inputs(warm_s=14400))}) == render.window_requests(
        DEP, 14400
    )


def test_a_floor_of_1_a_stop_and_idle_off_delete_a_live_end():
    """Else the end, put by an earlier serving apply, would set min copies to 0 at its time."""
    n = render.ResourceNames.of(DEP)
    warm = render.deploy_requests(inputs(min_copies=1, max_copies=1))
    assert ("scheduled-action", n.idle_from) in render.unrendered(DEP, warm, "start")
    assert ("scheduled-action", n.idle_from) not in render.unrendered(DEP, render.deploy_requests(inputs()), "start")
    stop = render.lifecycle_requests(DEP, "stop", has_target=True, idle_made=[n.idle_from])
    gone = stop[-1]
    assert (gone["kind"], gone["name"], gone["action"]) == ("scheduled-action", n.idle_from, "delete")
    assert gone["request"]["ResourceId"] == n.resource_id == render.window_resource_id(n.idle_from)
    off = idle.idle_requests(DEP, on=False, bounds=(0, 1), warm_s=None, window_made=[n.idle_from])
    assert [(r["kind"], r["action"]) for r in off] == [("scheduled-action", "delete"), ("scalable-target", "update")]
    render.validate(stop + off)


def test_idle_on_from_warm_holds_the_copy_until_its_tail_and_still_says_a_floor_of_0():
    reqs = idle.idle_requests(DEP, on=True, bounds=(1, 1), warm_s=14400, window_made=[], warm=True)
    target = next(r for r in reqs if r["kind"] == "scalable-target")
    assert (target["request"]["MinCapacity"], target["request"]["MaxCapacity"]) == (1, 1)  # held: no copy goes now
    end = render.step_of(reqs, render.RELEASE_AT)
    assert end is not None and end["request"]["ScalableTargetAction"] == {"MinCapacity": 0}
    assert ScalingBounds.from_requests(reqs) == (0, 1)  # the floor it leaves, for the card's price and the ledger
    # from idle on (a copy may be at 0 already), no hold: min copies 1 would wake one
    again = idle.idle_requests(DEP, on=True, bounds=(0, 1), warm_s=14400, window_made=[])
    assert render.step_of(again, render.RELEASE_AT) is None and ScalingBounds.from_requests(again) == (0, 1)


def test_a_deploy_at_0_copies_is_refused_with_nothing_to_change_and_its_card_says_when_its_hold_wakes_a_copy():
    """Review M1: an all-none deploy at 0 copies is still refused (start wakes a copy, with its own card). A deploy
    that changes something there, say the wake (start to traffic: the alarm and its policy), isn't: its hold sets
    min copies 1 before its smoke at 0 copies, which brings a copy up and bills, so the hold says it wakes one
    (`wakes`) and the card says so. At 1 copy the hold only keeps the copy that serves."""
    idle_live = dataclasses.replace(serving(render.deploy_requests(BLANK)), ic_copies=(0, 0))
    with pytest.raises(GpuboxError) as e:
        render.reconcile(render.deploy_requests(BLANK), idle_live, wake=BLANK.wake)
    assert e.value.code == "scaled-to-zero" and "gpubox start" in e.value.fix
    traffic = render.deploy_requests(dataclasses.replace(BLANK, wake="traffic"))
    woken = render.reconcile(traffic, idle_live, wake="traffic")
    assert {r["kind"] for r in woken if r["action"] == "create"} == {"scaling-policy", "alarm"}
    assert apply.serving_target({"requests": woken}) and steps(woken)[render.HOLD].get("wakes") is True
    doc = {"command": "deploy", "idle_tail": CPU_TAIL, "resources": [plan.resource(r) for r in woken]}
    line = sm_card.hold_line(doc) or ""
    assert "0 copies" in line and "wakes one copy" in line and f"{COPIES_MIN} after the deploy is done" in line, line
    import json

    from gpubox.events import PLAN_DOC_SCHEMA

    schema = json.loads(json.dumps(PLAN_DOC_SCHEMA))  # the plan document's resources say `wakes` too
    assert schema["properties"]["resources"]["items"]["properties"]["wakes"] == {"type": "boolean"}
    up = render.reconcile(traffic, serving(render.deploy_requests(BLANK)), wake="traffic")
    assert "wakes" not in steps(up)[render.HOLD]
    assert "wakes" not in (sm_card.hold_line({**doc, "resources": [plan.resource(r) for r in up]}) or "")


def test_a_first_deploys_own_hold_is_pending_only_once_sent_and_an_unchanged_deploy_holds_before_its_smoke():
    """Review I2: a reused target is held before this apply's own hold only when the ledger records one (a killed
    start's, or an earlier apply's whose end is still to come), never for being reused."""
    first = {"deployment": DEP, "requests": render.deploy_requests(inputs()), "idle_tail": CPU_TAIL}
    assert not apply.PendingRelease.of(first).pending and not apply.serving_target(first)
    same = serving(render.deploy_requests(BLANK))
    unchanged = {"deployment": BLANK.deployment, "requests": render.reconcile(render.deploy_requests(BLANK), same)}
    assert not apply.PendingRelease.of(unchanged).pending and apply.serving_target(unchanged)
    assert apply.PendingRelease.of(unchanged, hold="held").pending  # a killed start's, as before
    earlier = apply.PendingRelease.of(first, hold="held-until", until="2026-10-17T16:28:57.000Z")
    assert earlier.what == f"min 1 copy until {COPIES_MIN} after an earlier deploy, start or idle on was done", earlier
    rolled = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    assert not apply.serving_target({"requests": rolled})  # update-ic holds its own, before the update
    # a recreate (at 0 copies, or with no room to roll) deletes the target before it creates it again, at arming: no
    # target to hold before the smoke (the CPU run of 2026-10-18: PutScheduledAction denied on scalable-target/*)
    recreated = render.reconcile(surged(V2), serving(surged()), wake=BLANK.wake)
    assert [r["action"] for r in recreated if r["kind"] == "scalable-target" and not r.get("step")] == [
        "delete",
        "create",
    ]
    assert not apply.serving_target({"requests": recreated})


def test_status_reads_a_hold_that_waits_for_its_end_as_no_stuck_hold():
    end = {"Schedule": "at(2026-10-17T16:28:57)"}
    at = datetime(2026, 10, 17, 16, 28, 57, tzinfo=timezone.utc)
    assert status.hold_state(True, end, at - timedelta(minutes=10)) == (False, "2026-10-17T16:28:57.000Z")
    assert status.hold_state(True, end, at + timedelta(minutes=4)) == (False, "2026-10-17T16:28:57.000Z")
    assert status.hold_state(True, end, at + timedelta(minutes=6)) == (True, None)  # its scale-in missed
    assert status.hold_state(True, None, at) == (True, None)  # min copies 1 and no end: a stuck hold
    assert status.hold_state(False, end, at) == (False, None)
    fix = status.held_fix(DEP, "held-until")
    assert fix.startswith("a deploy's or start's hold on the copy is still in place") and "idle tail" in fix


def test_the_card_counts_the_idle_tail_from_when_the_apply_is_done():
    held = [{"kind": "scheduled-action", "name": "x", "action": "update", "step": "release-at"}]
    for command, done in (("deploy", "the deploy"), ("start", "the start"), ("idle", "`gpubox idle on`")):
        line = sm_card.idle_line({"command": command, "idle_tail": CPU_TAIL, "resources": held})
        assert line == (
            f"idle tail: with no calls, billing stops {INSTANCES_MIN} after {done} is done (the copy goes at "
            f"{COPIES_MIN}, then its instance)"
        )
    # the result of `gpubox idle on` from always-warm says its hold's end
    held_result = {"command": "idle", "idle_tail": CPU_TAIL, "idle_from": "2026-10-17T16:28:57.000Z"}
    assert f"billing stops {INSTANCES_MIN} after `gpubox idle on` is done (the copy goes at {COPIES_MIN}" in (
        sm_card.idle_line(held_result) or ""
    )
    # `gpubox idle on` over a floor of 0 already holds nothing: a copy idle since before goes sooner
    assert sm_card.idle_line({"command": "idle", "idle_tail": CPU_TAIL, "resources": []}) == (
        f"idle tail: with no calls, billing stops within about {INSTANCES_MIN} (the copy goes within about "
        f"{COPIES_MIN}, then its instance)"
    )
    assert (sm_card.idle_line({"command": "stop", "idle_tail": CPU_TAIL}) or "").startswith("billing stops: the copy")

    def card(command: str, reqs: list[dict]) -> str | None:
        return sm_card.hold_line(
            {"command": command, "idle_tail": CPU_TAIL, "resources": [plan.resource(r) for r in reqs]}
        )

    first = card("deploy", render.deploy_requests(inputs()))
    assert first is not None and f"until {COPIES_MIN} after the deploy is done" in first, first
    assert "fails sets it back" in first
    rolled = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    update = card("deploy", rolled)
    assert update is not None and "update in place" in update
    assert f"until {COPIES_MIN} after the deploy is done" in update, update
    start = card("start", render.lifecycle_requests(DEP, "start", has_target=True))
    assert start is not None and f"through its smoke request and until {COPIES_MIN} after the start is done" in start
    warm = card("start", render.lifecycle_requests(DEP, "start", has_target=True, min_copies=1))
    assert warm == sm_card.HOLD_LINES["hold"].format(**sm_card.hold_words({}))  # no tail: N5's words, as before


def test_the_phases_say_when_the_hold_ends():
    for phase in ("scaling-armed", "smoke", "idle"):
        validate_event(
            {
                "v": 1,
                "ts": "2026-10-17T16:14:14.000Z",
                "deployment": DEP,
                "phase": phase,
                "status": "succeeded",
                "detail": {"warm_until": "2026-10-17T20:14:14.000Z", "idle_from": "2026-10-17T16:28:57.000Z"},
            }
        )


def ledger_of(dep: str = DEP):
    """A real ledger for an offline apply (its header only), in the test's private HOME."""
    from gpubox import state
    from gpubox.ledger import Ledger

    ledger = Ledger(state.ledger_path(dep))
    ledger.append(
        "header", deployment=dep, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64
    )
    return ledger


def calls_of(aws) -> list[str]:
    """Every AWS operation a real session with no credentials tries, in order, through botocore's own before-call
    hook (test_smoke_arming's way): each call then stops at signing."""
    calls: list[str] = []
    aws.session.events.register("before-call", lambda **kw: calls.append(kw["model"].name))
    return calls


def test_a_floor_of_1_holds_nothing_and_start_s_end_says_when_it_cant_be_put(gpubox_home):
    """A plan with no end (a floor of 1) only releases, as before, and hold_until_done holds nothing for it;
    lifecycle.tail_end says it couldn't put one (no credentials offline), so start releases at once."""
    from gpubox.targets.sagemaker import lifecycle
    from tests.unit.test_smoke_arming import session

    ledger = ledger_of()
    warm = {"deployment": DEP, "requests": render.deploy_requests(inputs(min_copies=1, max_copies=1))}
    assert apply.end_hold_at_tail([session], ledger, warm, apply.PendingRelease.of(warm), {}) is True
    apply.hold_until_done(session(), ledger, warm, apply.PendingRelease.of(warm), bound_s=60)  # nothing to hold
    first = {"deployment": DEP, "requests": render.deploy_requests(inputs()), "idle_tail": CPU_TAIL}
    at = render.step_of(first["requests"], render.RELEASE_AT)
    assert at is not None and lifecycle.tail_end([session], ledger, first, at)[0] is None


def test_the_tail_hold_is_recorded_once_while_it_lasts(gpubox_home):
    """One record while it lasts: the end put again from done (or start's after its smoke) adds none."""
    from gpubox.ledger import HOLD_KEY

    ledger = ledger_of()
    apply.tail_held(ledger)
    apply.tail_held(ledger)
    assert [r["value"] for r in ledger.records() if r.get("key") == HOLD_KEY] == ["held-until"]
    apply.mark_released(ledger)
    apply.tail_held(ledger)
    assert [r["value"] for r in ledger.records() if r.get("key") == HOLD_KEY] == [
        "held-until",
        "released",
        "held-until",
    ]


# ---- Fix 6 round 1 (the review of aa904c5) -------------------------------------------------------------------------


def test_a_first_deploy_puts_its_end_before_its_hold_so_no_kill_leaves_a_hold_with_none(gpubox_home):
    """Review I1: a first deploy's (or a recreate's) hold goes in scaling-armed. Its end goes first, past the hold's
    longest call, then the hold is recorded (`held-until`, and PendingRelease.held) and only then sent, so a kill, a
    lost answer or a Ctrl-C in the hold's call still leaves an end, and a hold the next command sees. Real sessions, no
    credentials: the end can't be put with either, so the hold is never sent and nothing is recorded as held."""
    from gpubox.ledger import HOLD_KEY
    from tests.unit.test_smoke_arming import session

    ledger, aws = ledger_of(), session()
    calls = calls_of(aws)
    first = {"deployment": DEP, "requests": render.deploy_requests(inputs()), "idle_tail": CPU_TAIL}
    rel, out = apply.PendingRelease.of(first), PhaseDetail()
    apply.end_hold_at_tail([lambda: aws, lambda: aws], ledger, first, rel, out)
    assert calls == ["PutScheduledAction", "PutScheduledAction"], calls  # each session: the end first, then no hold
    st = ledger.replay()
    assert HOLD_KEY not in st.settings and not rel.held and not rel.pending and out == {}, st.settings
    assert st.resources["scheduled-action", f"gpubox-{DEP}-idle-from"].status == "intent"  # before its call


def test_idle_on_from_always_warm_puts_its_end_before_the_target_s_call(gpubox_home):
    """Review I1: `gpubox idle on` from always-warm keeps min copies 1 and ends that hold at done plus the tail. The
    end goes before the target's call, so a kill between them leaves the end (it sets min copies 0 at its time, what
    idle on approved), never min copies 1 with no end. No credentials: the end fails, so the target is never called
    and no hold is recorded."""
    from botocore.exceptions import BotoCoreError

    from gpubox.events import Emitter
    from gpubox.ledger import HOLD_KEY
    from gpubox.phases import Phases
    from tests.unit.test_smoke_arming import PRICE, session

    reqs = idle.idle_requests(DEP, on=True, bounds=(1, 1), warm_s=None, window_made=[], warm=True)
    doc = {
        "deployment": DEP,
        "command": "idle",
        "idle": "on",
        "requests": reqs,
        "price_per_hour": PRICE,
        "idle_tail": CPU_TAIL,
        "warm_s": None,
        "account": "1" * 12,
        "region": "us-east-1",
        "plan_hash": "0" * 64,
    }
    ledger, aws = ledger_of(), session()
    calls = calls_of(aws)
    with pytest.raises((GpuboxError, BotoCoreError)):
        idle.change(doc, ledger, aws, Phases(Emitter(DEP, path=None, json_out=False, echo=False)), {})
    assert calls == ["PutScheduledAction"], calls
    assert HOLD_KEY not in ledger.replay().settings


def names_of(steps: list) -> list[str]:
    return [step[0] for step in steps]


def test_the_hold_is_recorded_after_its_end_and_before_its_call():
    """Review I1, the order apply.hold_steps plans for every hold through the idle tail (hold_until_done's,
    end_hold_at_tail's and idle on's): the end put first, past the hold's longest call, then the hold recorded
    (`held-until`, and PendingRelease.own), and only then the hold's call; a tail hold's end again from done after it.
    No release-at (a floor of 1, idle off): the call alone."""
    first = {"deployment": DEP, "requests": render.deploy_requests(inputs()), "idle_tail": CPU_TAIL}
    hold = render.step_of(first["requests"], render.HOLD)
    assert hold is not None
    assert names_of(apply.hold_steps(first, hold, end_s=60)) == ["end", "held", "hold"]
    assert names_of(apply.tail_steps(first, ended=False)) == ["end", "held", "hold", "end"]
    assert names_of(apply.tail_steps(first, ended=True)) == ["held", "hold", "end"]  # this apply put its end already
    before, *_, done = apply.tail_steps(first, ended=False)
    assert (before[1]["after_s"], done[1]["after_s"]) == (apply.RELEASE_DEADLINE_S, 0)
    reqs = idle.idle_requests(DEP, on=True, bounds=(1, 1), warm_s=None, window_made=[], warm=True)
    target = next(r for r in reqs if r["kind"] == "scalable-target")
    on = apply.hold_steps({"requests": reqs}, target, end_s=apply.RELEASE_DEADLINE_S, from_done=True)
    assert names_of(on) == ["end", "held", "hold", "end"] and on[2][1] is target
    off = idle.idle_requests(DEP, on=False, bounds=(1, 1), warm_s=None, window_made=[], warm=True)
    assert apply.hold_steps({"requests": off}, target, end_s=60, from_done=True) == [("hold", target)]


def test_the_held_step_records_the_hold_and_owns_its_release(gpubox_home):
    """run_hold's `held` step, the one no offline session reaches past the end's put: the ledger records `held-until`
    and the deploy's release is pending from there, in its own words."""
    from gpubox.ledger import HOLD_KEY

    first = {"deployment": DEP, "requests": render.deploy_requests(inputs()), "idle_tail": CPU_TAIL}
    rel, ledger = apply.PendingRelease.of(first), ledger_of()
    assert not rel.held
    assert apply.run_hold(None, ledger, first, [("held", {})], rel)[0] is None
    assert ledger.replay().settings[HOLD_KEY] == "held-until" and rel.held and rel.ended and rel.pending


def test_a_tail_hold_is_over_once_its_end_is_past_and_a_deleted_end_leaves_a_hold_with_none():
    """Review I2: the ledger records the end's time with the hold (setting idle_from, after its put), and
    `held-until` is no hold once that time is past: its scheduled action set min copies back. With no time recorded,
    or once its end was deleted (down, stop, idle off, a floor of 1), it may still keep the copy. Other holds have no
    clock."""
    from gpubox.ledger import HOLD_KEY, IDLE_FROM_KEY, LedgerState

    head = {"kind": "header", "deployment": DEP, "target": "sagemaker", "plan_hash": "0" * 64}
    end, at = "2026-10-17T16:28:57.000Z", datetime(2026, 10, 17, 16, 28, 57, tzinfo=timezone.utc)
    held = [head, {"kind": "setting", "key": HOLD_KEY, "value": "held-until"}]
    timed = [*held, {"kind": "setting", "key": IDLE_FROM_KEY, "value": end}]
    assert LedgerState.fold(timed).hold_end() == at
    assert LedgerState.fold(timed).holds(now=at - timedelta(seconds=1)) and not LedgerState.fold(timed).holds(now=at)
    assert LedgerState.fold(held).holds(now=at + timedelta(days=1)) and LedgerState.fold(held).hold_end() is None
    name = f"gpubox-{DEP}-idle-from"
    gone = [
        *timed,
        *({"kind": k, "resource_kind": "scheduled-action", "name": name} for k in ("intent", "created", "deleted")),
    ]
    assert LedgerState.fold(gone).hold_end() is None and LedgerState.fold(gone).holds(now=at + timedelta(days=1))
    started = [head, {"kind": "setting", "key": HOLD_KEY, "value": "held"}, timed[-1]]
    assert LedgerState.fold(started).holds(now=at + timedelta(days=1)) and LedgerState.fold(started).hold_end() is None
    garbled = [*held, {"kind": "setting", "key": IDLE_FROM_KEY, "value": "at noon"}]  # a hand-edited ledger
    assert LedgerState.fold(garbled).hold_end() is None and LedgerState.fold(garbled).holds(now=at + timedelta(days=1))
    naive = [*held, {"kind": "setting", "key": IDLE_FROM_KEY, "value": "2026-10-17T16:28:57"}]  # read as UTC
    assert LedgerState.fold(naive).hold_end() == at


def test_a_reused_target_s_hold_says_until_when_its_end_releases_it_never_around_the_clock():
    """Review I2: an earlier serving apply's hold, its end still to come, has its own words and its end's time; a
    failure note says the copy may stay up until then, never that it bills around the clock."""
    same = serving(render.deploy_requests(BLANK))
    doc = {
        "deployment": BLANK.deployment,
        "requests": render.reconcile(render.deploy_requests(BLANK), same),
        "idle_tail": CPU_TAIL,
    }
    end = "2026-10-17T16:28:57.000Z"
    rel = apply.PendingRelease.of(doc, hold="held-until", until=end)
    assert rel.pending and rel.until == end
    fix = rel.note(GpuboxError("ship", "upload", "the upload stopped", "retry")).fix
    assert f"may keep it up until {end}" in fix and f"{COPIES_MIN} after an earlier deploy" in fix, fix
    assert "around the clock" not in fix and "may still be in place" not in fix, fix
    started = apply.PendingRelease.of(doc, hold="held").note(GpuboxError("ship", "upload", "c", "retry")).fix
    assert "around the clock" in started and apply.START_HOLD in started  # a killed start's: no end
    own = apply.PendingRelease.of(doc)  # this apply's own hold, once its end is put (hold_until_done)
    assert not own.pending
    own.own("2026-10-17T16:40:00.000Z")
    assert own.pending and own.ended and (own.what, own.until) == (apply.DEPLOY_HOLD, "2026-10-17T16:40:00.000Z")
    own.own()  # recorded again before the hold is sent again (end_hold_at_tail): its end's time stays
    assert own.until == "2026-10-17T16:40:00.000Z"


@pytest.mark.parametrize("recorded", ["no hold", "its end past", "its end to come"])
def test_a_failed_unchanged_redeploy_after_a_serving_deploy_says_no_false_hold(gpubox_home, tmp_path, recorded):
    """Review I2's probe, through apply.deploy: a floor-0 deploy that ended serving leaves `held-until` with its
    end's time. An unchanged redeploy whose bundle phase fails (app/ isn't the approved bundle: plan-changed before
    any AWS call; its endpoint is live, so it bills from its first phase) says no hold once that end is past, or with
    none recorded; while it is still to come, the note says until when, never "around the clock"."""
    from gpubox import events, state
    from gpubox.ledger import HOLD_KEY, Ledger
    from tests.harness.helpers import HERO_SMOKE, PRICE
    from tests.unit.test_smoke_arming import session

    dep, same = BLANK.deployment, serving(render.deploy_requests(BLANK))
    doc = {
        "deployment": dep,
        "command": "deploy",
        "account": "1" * 12,
        "region": "us-east-1",
        "plan_hash": "2" * 64,
        "requests": render.reconcile(render.deploy_requests(BLANK), same, wake=BLANK.wake),
        "price_per_hour": PRICE,
        "idle_tail": CPU_TAIL,
        "smoke": HERO_SMOKE,
    }
    assert apply.serving_target(doc)
    ledger = Ledger(state.ledger_path(dep))
    ledger.append(
        "header", deployment=dep, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64
    )
    for kind in ("intent", "created"):  # a live endpoint: the ledger's generation isn't finished
        ledger.append(kind, resource_kind="endpoint", name=render.ResourceNames.of(dep).endpoint)
    end = events.now_ts(datetime.now(timezone.utc) + timedelta(minutes=-10 if recorded == "its end past" else 10))
    if recorded != "no hold":
        ledger.append("setting", key=HOLD_KEY, value="held-until")
        ledger.append("setting", key="idle_from", value=end)  # ledger.IDLE_FROM_KEY: what put_idle_from records
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "deployment.py").write_text("print('not the approved bundle')\n")
    emit = events.Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        apply.deploy(doc, emit, aws=session(), app_dir=tmp_path)
    assert e.value.code == "plan-changed", e.value
    fix = e.value.fix
    assert "around the clock" not in fix and "may still be in place" not in fix, fix
    assert (f"may keep it up until {end}" in fix) is (recorded == "its end to come"), fix


def test_a_dead_apply_and_an_early_down_say_until_when_a_tail_hold_keeps_the_copy(gpubox_home):
    """Review I2: the dead apply's event (consent.end_dead_apply, terminal.abandoned) and down's early stop
    (teardown.left_billing) read the ledger's hold with its end's time: until then, never around the clock; once it
    is past, no hold at all."""
    from gpubox import terminal
    from gpubox.events import now_ts
    from gpubox.ledger import HOLD_KEY, IDLE_FROM_KEY
    from gpubox.targets.sagemaker import teardown
    from tests.harness.helpers import PRICE

    end = "2026-10-17T16:28:57.000Z"
    for command in ("deploy", "start"):
        fix = terminal.abandoned(command, DEP, held=True, until=end)["fix"]
        assert f"until {end}" in fix and "around the clock" not in fix and f"gpubox stop -d {DEP}" in fix, fix
        assert "around the clock" in terminal.abandoned(command, DEP, held=True)["fix"]  # no end known: as before
    ledger, n = ledger_of(), render.ResourceNames.of(DEP)
    for kind, name in (
        ("endpoint", n.endpoint),
        ("inference-component", n.ic),
        ("scalable-target", n.resource_id),
        ("scheduled-action", n.idle_from),
    ):
        ledger.append("intent", resource_kind=kind, name=name)
        ledger.append("created", resource_kind=kind, name=name)
    ledger.append("setting", key=HOLD_KEY, value="held-until")
    soon = now_ts(datetime.now(timezone.utc) + timedelta(minutes=10))
    ledger.append("setting", key=IDLE_FROM_KEY, value=soon)
    assert consent.held_by_start(DEP) and consent.held_until(DEP) == soon
    left = teardown.left_billing(ledger.replay(), PRICE)
    assert f"until {soon}" in left and "around the clock" not in left, left
    ledger.append("setting", key=IDLE_FROM_KEY, value=now_ts(datetime.now(timezone.utc) - timedelta(minutes=1)))
    assert not consent.held_by_start(DEP) and consent.held_until(DEP) is None
    assert "hold" not in teardown.left_billing(ledger.replay(), PRICE)


def test_a_first_deploy_whose_hold_cant_be_kept_serves_with_a_warning_that_names_it(gpubox_home):
    """Review M4: when no session can put the end and hold the copy, the deploy still serves (scale to zero is
    armed), with nothing held and nothing to release, and its result warns that the copy may go before the tail the
    card states, with why (apply.unheld_warning; deploy adds it to the result's warnings)."""
    from tests.unit.test_smoke_arming import session

    first = {"deployment": DEP, "requests": render.deploy_requests(inputs()), "idle_tail": CPU_TAIL}
    rel = apply.PendingRelease.of(first)
    assert apply.end_hold_at_tail([session], ledger_of(), first, rel, {}) is True
    assert not rel.sent and not rel.held
    [warning] = rel.warnings
    assert warning["code"] == "idle-tail-not-held" and "couldn't be set" in warning["message"], warning
    assert f"before {COPIES_MIN} after the deploy is done" in warning["message"], warning
    first |= {"instance_type": "ml.c6i.xlarge", "price_per_hour": "unknown"}
    assert apply.outcome(first, 1.0, rel.warnings)["warnings"] == [warning]  # the deploy's result warns


def test_a_kept_rollback_over_a_floor_of_1_drops_the_update_s_end(gpubox_home):
    """Review M2: an update in place of an old floor-1 version (idle off or warm) under a floor-0 plan puts the end
    at the plan's floor. When SageMaker keeps the old version (or never got the update), kept_release puts its floor
    back, and the end goes too (kept_end, run by roll on both kept paths), else at its time it would set min copies 0
    under the old floor. Over an old floor of 0 the end is left: it sets the floor the old version has."""
    from tests.unit.test_smoke_arming import session

    warm_live = dataclasses.replace(serving(surged()), target_min=1)
    rolled = {
        "deployment": BLANK.deployment,
        "requests": render.reconcile(surged(V2, instance_ceiling=2), warm_live, wake=BLANK.wake, can_roll=True),
    }
    kept = apply.kept_release(rolled)
    assert kept is not None and kept["request"]["MinCapacity"] == 1
    gone = apply.kept_end(rolled, kept)
    assert gone is not None and (gone["kind"], gone["name"], gone["action"]) == (
        "scheduled-action",
        render.ResourceNames.of(BLANK.deployment).idle_from,
        "delete",
    )
    demo = {
        "requests": render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    }
    assert apply.kept_end(demo, apply.kept_release(demo)) is None
    from gpubox import state
    from gpubox.events import Emitter
    from gpubox.phases import Phases

    aws = session()
    calls = calls_of(aws)
    rel = apply.PendingRelease.of(rolled)
    phases = Phases(Emitter(BLANK.deployment, path=state.events_path(BLANK.deployment), json_out=False, echo=False))
    ledger = ledger_of(BLANK.deployment)
    apply.drop_kept_end(aws, ledger, phases, rolled, kept, rel)  # best effort: no credentials
    assert calls == ["DescribeScheduledActions"], calls  # delete reads it first
    aws = session()
    calls = calls_of(aws)
    sent = apply.PendingRelease.of(rolled)
    sent.held = True  # roll sent its hold
    apply.kept_old(aws, ledger, phases, rolled, kept, sent)
    assert calls == ["RegisterScalableTarget", "DescribeScheduledActions"], calls  # the old floor back, then the end
    # roll's kept paths: from the hold's record on, a failure puts the old floor back (kept_old)
    steps = apply.roll_steps(rolled, {}, [])
    assert [fail for _, _, fail in steps[names_of(steps).index("held") :]] == ["keep-old"] * 3 + ["sending"]


def test_a_floor_1_start_deletes_a_live_end_before_it_lifts_the_cap():
    """Spec gap (review M3): a floor-1 start deletes a live end (`idle_made`), as a floor-1 deploy, a stop and idle
    off do, before its cap lifts min copies to 1, so an earlier end can't set them 0 later. A floor-0 start keeps it:
    its own end replaces it (an upsert)."""
    from gpubox.targets.sagemaker import lifecycle

    n = render.ResourceNames.of(DEP)
    reqs = render.lifecycle_requests(DEP, "start", has_target=True, min_copies=1, idle_made=[n.idle_from])
    render.validate(reqs)
    gone = [r for r in reqs if (r["kind"], r["name"], r["action"]) == ("scheduled-action", n.idle_from, "delete")]
    assert len(gone) == 1 and gone[0]["request"]["ResourceId"] == n.resource_id
    order = [s for s, _ in lifecycle.steps({"command": "start", "requests": reqs})]
    assert order.index("delete") < order.index("cap"), order
    zero = render.lifecycle_requests(DEP, "start", has_target=True, idle_made=[n.idle_from])
    assert not any(r["action"] == "delete" for r in zero)


def test_a_floor_raised_during_a_tail_hold_is_sent_against_the_floor_not_the_hold():
    """Review M6: during a tail hold the live MinCapacity is the hold's 1. A demo to warm deploy then raises the floor
    against the applied 0 (LedgerView.applied_floor, while the ledger records the hold), so the target is updated in
    place, never left to the hold's 1 and the end's delete."""
    demo, warm_in = render.deploy_requests(BLANK), dataclasses.replace(BLANK, min_copies=1)
    held = dataclasses.replace(serving(demo), target_min=1, applied_min=0)
    target = next(
        r
        for r in render.reconcile(render.deploy_requests(warm_in), held, wake=BLANK.wake)
        if r["kind"] == "scalable-target" and not r.get("step")
    )
    assert target["action"] == "update" and target["request"]["MinCapacity"] == 1, target
    # with no hold recorded the live MinCapacity is the floor, as before
    floor = dataclasses.replace(serving(demo), target_min=1)
    same = next(
        r
        for r in render.reconcile(render.deploy_requests(warm_in), floor, wake=BLANK.wake)
        if r["kind"] == "scalable-target" and not r.get("step")
    )
    assert same["action"] == "none"


def test_a_window_that_would_end_before_the_hold_s_end_is_put_again_from_done():
    """Review M7: the deploy's window is put in scaling-armed before the hold. If the hold's calls run long, a short
    window (warm_window = "15m") would end the copy (Min 0 / Max 0) before done plus the tail; then it is put again
    from done, the end's own instant, and the shortest window (WARM_MIN_S) is never shorter than the longest tail."""
    from gpubox import config
    from gpubox.events import now_ts

    end = DONE + timedelta(seconds=CPU_S)
    assert apply.window_ends_first(now_ts(end - timedelta(seconds=20)), end)  # a 15m window put 20 s before done
    assert not apply.window_ends_first(now_ts(end), end)  # a window put from done ends with the tail, not before it
    assert not apply.window_ends_first(None, end)  # no window
    assert (
        max(CPU_TAIL["to_zero_copies_s"], GPU_TAIL["to_zero_copies_s"], apply.HOLD_TAIL_FALLBACK_S)
        <= config.WARM_MIN_S  # the rounded CPU tail is now exactly the shortest window (15 min), never past it
    )
    # apply cannot import lifecycle (lifecycle imports apply), so the fallback is a literal: keep the two equal
    assert IDLE_TAIL_CPU["to_zero_copies_s"] == apply.HOLD_TAIL_FALLBACK_S
    # every tail sits on a 5-minute mark: a measurement rounded up, never the raw run (human, 2026-11-23)
    assert all(v % 300 == 0 for tail in (IDLE_TAIL_CPU, IDLE_TAIL_GPU) for v in tail.values()), "5-minute marks"
    assert IDLE_ALARM_LAG_S % 300 == 0, IDLE_ALARM_LAG_S


def test_status_names_a_missing_end_and_notes_a_copy_still_up_well_past_its_end():
    """Review M8: a held copy with no end at all has its own reason (not "didn't set"). Review I3 (controller ruling):
    with min copies back at the floor, a copy still up more than 10 min after the end gets a soft note, no fix: it
    should have scaled in after the end, it may be serving calls, and if no calls were made `gpubox stop` releases it."""
    fix = status.held_fix(DEP, "held-until", no_end=True)
    assert "isn't there" in fix and "didn't set" not in fix and f"gpubox stop -d {DEP}" in fix, fix
    assert "didn't set" in status.held_fix(DEP, "held-until")
    at = datetime(2026, 10, 17, 16, 28, 57, tzinfo=timezone.utc)
    late = at + timedelta(minutes=11)
    note = status.tail_warnings(late, at, held=False, copies=1, floor=0)
    assert [w["code"] for w in note] == ["past-idle-tail"], note
    message = note[0]["message"]
    assert "should have scaled in after 2026-10-17T16:28:57.000Z" in message and "may be serving calls" in message
    assert "if no calls were made, `gpubox stop` releases it" in message, message
    assert status.tail_warnings(at + timedelta(minutes=9), at, held=False, copies=1, floor=0) == []
    assert status.tail_warnings(late, at, held=True, copies=1, floor=0) == []  # held: the stuck hold's fix says it
    assert status.tail_warnings(late, at, held=False, copies=0, floor=0) == []
    assert status.tail_warnings(late, at, held=False, copies=1, floor=1) == []  # a warm floor's copy
    assert status.tail_warnings(late, None, held=False, copies=1, floor=0) == []


def test_a_floor_0_start_whose_end_cant_be_put_releases_the_early_hold(gpubox_home):
    """Review I1's order in start (held_smoke): the end first, then `held-until`, then the hold's call. Since the T2
    of 2026-10-25 a floor-0 start's early_hold is already in place when held_smoke begins (keep-warm final review I1),
    so when the end's put fails (no credentials) held_smoke still tries the release, and the failure never says scale
    to zero is armed."""
    from gpubox import state
    from gpubox.events import Emitter
    from gpubox.phases import Phases
    from gpubox.targets.sagemaker import lifecycle
    from tests.unit.test_smoke_arming import PRICE, held_ledger, session, start_plan

    aws, ledger = session(), held_ledger()
    calls = calls_of(aws)
    phases = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    phases.on_failure = lambda err: lifecycle.billing(err, PRICE, "start")
    with pytest.raises(GpuboxError) as e:
        lifecycle.held_smoke(aws, ledger, phases, start_plan(), reconnect=None)
    assert calls == ["PutScheduledAction", "RegisterScalableTarget"], calls  # the end's put, then the release
    assert "Scale to zero is armed" not in e.value.fix, e.value.fix


def test_a_second_window_put_that_fails_keeps_the_hold_and_warns_naming_the_window(gpubox_home):
    """Fix 6 re-review N1: review M7's second window put (from done, when the one arming put ends first) is best
    effort. The hold and its end are in place by then, so a put that fails (no credentials offline) keeps them, sends
    no release, and the result warns that the window, named, ends the copy before the tail the card states."""
    from gpubox.events import now_ts
    from tests.unit.test_smoke_arming import session

    first = {
        "deployment": DEP,
        "requests": render.deploy_requests(inputs(warm_s=900)),
        "idle_tail": CPU_TAIL,
        "warm_s": 900,
    }
    rel = apply.PendingRelease.of(first)
    rel.own()
    rel.sent = True  # held on purpose: its end is put
    short = now_ts(DONE + timedelta(seconds=880))
    out, ledger = {"warm_until": short}, ledger_of()
    apply.window_again(session(), ledger, first, rel, out, DONE)
    assert rel.sent and rel.held and out["warm_until"] == short
    [warning] = rel.warnings
    assert warning["code"] == "idle-tail-not-held", warning
    assert f"gpubox-{DEP}-warm-until" in warning["message"] and short in warning["message"], warning
    assert f"{COPIES_MIN} after the deploy is done" in warning["message"], warning
    rel.warnings.clear()  # a window that outlasts the tail isn't put again
    apply.window_again(session(), ledger, first, rel, {"warm_until": now_ts(DONE + timedelta(hours=4))}, DONE)
    assert rel.warnings == []


def test_a_change_on_a_stopped_deployment_is_refused_at_plan_and_points_to_start():
    """Fix 6 re-review N2: a deploy that changes something (the wake, say) on a stopped deployment (0 copies under a
    cap of 0) is refused at plan, as a stopped one with nothing to change is: its hold (min copies 1 over max 0)
    would be refused, so it could never wake the copy its card says. `gpubox start` first, then deploy."""
    stopped = dataclasses.replace(serving(render.deploy_requests(BLANK)), ic_copies=(0, 0), target_max=0)
    traffic = render.deploy_requests(dataclasses.replace(BLANK, wake="traffic"))
    with pytest.raises(GpuboxError) as e:
        render.reconcile(traffic, stopped, wake="traffic")
    assert e.value.code == "stopped" and "gpubox start" in e.value.fix, e.value
    assert "nothing to change" not in e.value.cause, e.value.cause
    with pytest.raises(GpuboxError) as same:  # nothing to change: today's refusal, as it was
        render.reconcile(render.deploy_requests(BLANK), stopped, wake=BLANK.wake)
    assert same.value.code == "stopped" and "nothing to change" in same.value.cause


def test_a_kept_end_whose_delete_fails_is_named_in_the_error(gpubox_home):
    """Fix 6 re-review N3: drop_kept_end's delete is best effort; when it fails (no credentials offline) the update's
    error names the end and says what it does at its time, under the kept floor."""
    from gpubox import state
    from gpubox.events import Emitter
    from gpubox.phases import Phases
    from tests.unit.test_smoke_arming import session

    warm_live = dataclasses.replace(serving(surged()), target_min=1)
    rolled = {
        "deployment": BLANK.deployment,
        "requests": render.reconcile(surged(V2, instance_ceiling=2), warm_live, wake=BLANK.wake, can_roll=True),
    }
    kept = apply.kept_release(rolled)
    phases = Phases(Emitter(BLANK.deployment, path=state.events_path(BLANK.deployment), json_out=False, echo=False))
    phases.on_failure = lambda err: err
    rel = apply.PendingRelease.of(rolled)
    apply.drop_kept_end(session(), ledger_of(BLANK.deployment), phases, rolled, kept, rel)
    err = phases.on_failure(GpuboxError("health", "rolled-back", "SageMaker kept the previous version", "fix it"))
    end = render.ResourceNames.of(BLANK.deployment).idle_from
    assert end in err.fix and "min copies 0" in err.fix and "1" in err.fix, err.fix


def test_deleting_an_end_that_already_fired_ends_its_hold():
    """Fix 6 re-review N4: deleting the end forgets its time (fold). An end deleted after its time had fired, so the
    hold was over: the ledger records it released, never a live hold with no end. Deleted before its time, or at an
    unknown time, the hold may still keep the copy, as before."""
    from gpubox.ledger import HOLD_KEY, IDLE_FROM_KEY, LedgerState

    head = {"kind": "header", "deployment": DEP, "target": "sagemaker", "plan_hash": "0" * 64}
    end, at = "2026-10-17T16:28:57.000Z", datetime(2026, 10, 17, 16, 28, 57, tzinfo=timezone.utc)
    timed = [
        head,
        {"kind": "setting", "key": HOLD_KEY, "value": "held-until"},
        {"kind": "setting", "key": IDLE_FROM_KEY, "value": end},
    ]
    name = f"gpubox-{DEP}-idle-from"

    def deleted(ts: str) -> list[dict]:
        return [*timed, {"kind": "deleted", "resource_kind": "scheduled-action", "name": name, "ts": ts}]

    after = LedgerState.fold(deleted("2026-10-17T17:00:00.000Z"))
    assert after.settings[HOLD_KEY] == "released" and not after.holds(now=at + timedelta(days=1))
    before = LedgerState.fold(deleted("2026-10-17T16:20:00.000Z"))
    assert before.settings[HOLD_KEY] == "held-until" and before.holds(now=at + timedelta(days=1))


def test_a_start_whose_end_cant_be_put_after_its_smoke_warns_as_a_deploy_does(gpubox_home, capsys):
    """Fix 6 re-review concern 3: a start whose smoke passed but whose end no session could put releases at once
    (billing-safe), and its result warns, as a deploy's does (idle-tail-not-held), in the start's words."""
    from gpubox.cli.base import Globals
    from gpubox.cli.lifecycle import _done
    from gpubox.targets.sagemaker import lifecycle
    from tests.unit.test_smoke_arming import session, start_plan

    plan = start_plan()
    at = render.step_of(plan["requests"], render.RELEASE_AT)
    assert at is not None
    until, why = lifecycle.tail_end([session], ledger_of(), plan, at)
    assert until is None and why, why
    warning = apply.unheld_warning(plan, why)
    assert warning["code"] == "idle-tail-not-held" and f"{COPIES_MIN} after the start is done" in warning["message"]
    result = lifecycle.outcome(plan, 12.0, warnings=[warning])
    assert result["warnings"] == [warning] and "warnings" not in lifecycle.outcome(plan, 12.0)
    _done(Globals(), SageMakerView(), result)
    assert f"warning: {warning['message']}" in capsys.readouterr().out


def test_past_idle_tail_is_skipped_for_a_copy_the_ic_brought_up_after_the_end():
    """Fix 6 re-review concern 2: a copy woken by traffic (wake = "traffic") or scaled out after the end modified the
    inference component after it; that copy is serving, not one the end missed, so no past-idle-tail note. The end's
    MinCapacity drop doesn't modify the inference component."""
    at = datetime(2026, 10, 17, 16, 28, 57, tzinfo=timezone.utc)
    late = at + timedelta(minutes=11)
    assert status.tail_warnings(late, at, held=False, copies=1, floor=0, modified=at + timedelta(minutes=5)) == []
    note = status.tail_warnings(late, at, held=False, copies=1, floor=0, modified=at - timedelta(minutes=5))
    assert [w["code"] for w in note] == ["past-idle-tail"], note


# ---- M1b final review --------------------------------------------------------------------------------------------


def schedules_of(aws) -> list[tuple[str, dict]]:
    """calls_of, with each call's API params (botocore's before-parameter-build hook): what gpubox would have sent."""
    sent: list[tuple[str, dict]] = []
    aws.session.events.register("before-parameter-build", lambda **kw: sent.append((kw["model"].name, kw["params"])))
    return sent


def at_of(params: dict) -> datetime:
    return datetime.strptime(params["Schedule"], "at(%Y-%m-%dT%H:%M:%S)").replace(tzinfo=timezone.utc)


def test_a_kept_version_gets_the_plan_s_window_again_from_now(gpubox_home):
    """Final review apply.0: when SageMaker kept the old version (or never got the update) the plan's window stays
    (ruling R1-9), put again from now, best effort: roll put it from the update's longest end (update_bound_s), hours
    past the card's "from the end of its smoke request". No credentials: each call stops at signing, none raises."""
    from gpubox import state
    from gpubox.events import Emitter
    from gpubox.phases import Phases
    from tests.unit.test_smoke_arming import session

    warm_s = 4 * 3600
    reqs = render.reconcile(
        surged(dataclasses.replace(V2, warm_s=warm_s), instance_ceiling=2),
        serving(surged()),
        wake=BLANK.wake,
        can_roll=True,
    )
    plan = {"deployment": BLANK.deployment, "requests": reqs, "warm_s": warm_s}
    assert apply.window_of(plan)
    aws, rel = session(), apply.PendingRelease.of(plan)
    rel.held = True  # roll sent its hold
    sent = schedules_of(aws)
    phases = Phases(Emitter(BLANK.deployment, path=state.events_path(BLANK.deployment), json_out=False, echo=False))
    before = datetime.now(timezone.utc).replace(microsecond=0)
    apply.kept_old(aws, ledger_of(BLANK.deployment), phases, plan, apply.kept_release(plan), rel)
    assert [name for name, _ in sent] == ["RegisterScalableTarget", "PutScheduledAction"], sent
    at = at_of(sent[1][1])
    assert before + timedelta(seconds=warm_s) <= at <= datetime.now(timezone.utc) + timedelta(seconds=warm_s)
    # final re-review: the hold's end failing right after the window's put puts the window again from now too
    steps = [(name, fail) for name, _, fail in apply.roll_steps(plan, {}, [])]
    assert steps[1:3] == [("window", ""), ("end", "rewindow")], steps


def test_a_hold_that_wakes_a_copy_waits_for_it_and_ends_past_that_wait(gpubox_home):
    """Final review apply.1: at 0 copies an unchanged deploy's hold wakes one copy (render.reconcile: `wakes`), which
    Application Auto Scaling brings up in its own activity, so hold_until_done waits for it as raise_floor does, and
    the hold's end goes past that wait too (DEADLINE_S["start"]). No credentials: the end's put is the first call."""
    from botocore.exceptions import BotoCoreError

    from gpubox.targets.sagemaker.lifecycle import DEADLINE_S
    from tests.unit.test_smoke_arming import session

    plan = {"deployment": DEP, "requests": render.deploy_requests(inputs()), "idle_tail": CPU_TAIL}
    hold = render.step_of(plan["requests"], render.HOLD)
    assert hold is not None
    ends, ledger = {}, ledger_of()
    for wakes in (False, True):
        hold["wakes"] = wakes
        aws = session()
        sent = schedules_of(aws)
        before = datetime.now(timezone.utc)
        with pytest.raises(BotoCoreError):  # the put stops at signing
            apply.hold_until_done(aws, ledger, plan, apply.PendingRelease.of(plan), bound_s=60)
        assert [name for name, _ in sent] == ["PutScheduledAction"], sent
        ends[wakes] = (at_of(sent[0][1]) - before).total_seconds()
    assert ends[False] < 60 + CPU_S + 2 and ends[True] >= 60 + DEADLINE_S["start"] + CPU_S - 1, ends
    steps = apply.hold_steps(plan, hold, end_s=60, wait=apply.hold_wait(hold))  # the wait, after the hold's call
    assert steps[-1] == ("settle", {"after_s": DEADLINE_S["start"], "copies": 1, "at_least": True}), steps


def test_the_tail_hold_after_an_update_in_place_is_min_copies_1(gpubox_home):
    """Final review apply.2: an update in place's HOLD keeps the old floor (render._rolled: max(1, kept)), but the
    hold through the idle tail is min copies 1, the card's words; an old floor of 2 never bills through the tail."""
    from tests.unit.test_smoke_arming import session

    floor_2 = dataclasses.replace(serving(surged()), target_min=2, target_max=2)
    plan = {
        "deployment": BLANK.deployment,
        "idle_tail": CPU_TAIL,
        "requests": render.reconcile(
            surged(V2, instance_ceiling=2, max_copies=2), floor_2, wake=BLANK.wake, can_roll=True
        ),
    }
    hold = render.step_of(plan["requests"], render.HOLD)
    assert hold is not None and hold["request"]["MinCapacity"] == 2
    aws, rel = session(), apply.PendingRelease.of(plan)
    rel.ended = True  # roll put the end already
    sent = schedules_of(aws)
    assert not apply.end_hold_at_tail([lambda: aws], ledger_of(BLANK.deployment), plan, rel, {})
    held = [params for name, params in sent if name == "RegisterScalableTarget"]
    assert held and held[0]["MinCapacity"] == 1, sent


def test_a_hold_ends_at_done_plus_the_hold_never_before_the_idle_tail():
    assert apply.idle_from_at({"idle_tail": CPU_TAIL, "hold_s": 3 * 3600}, DONE) == DONE + timedelta(hours=3)
    assert apply.idle_from_at({"idle_tail": CPU_TAIL, "hold_s": 600}, DONE) == DONE + timedelta(seconds=CPU_S)
    assert apply.idle_from_at({"idle_tail": CPU_TAIL, "hold_s": None}, DONE) == DONE + timedelta(seconds=CPU_S)


def test_idle_after_sets_the_tail_the_card_and_the_hold_use():
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for

    tail = idle_tail_for("ml.c6i.xlarge", 3600)
    assert isinstance(tail, dict)
    assert tail["to_zero_copies_s"] == 3600 + IDLE_ALARM_LAG_S
    assert tail["to_zero_instances_s"] - tail["to_zero_copies_s"] == (
        IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"]
    )  # idle_after moves the copy leg only: the instance release keeps the product's own measured gap
    assert "idle_after" in tail["basis"]
    assert idle_tail_for("ml.c6i.xlarge") == IDLE_TAIL_CPU  # as before
    assert idle_tail_for("ml.nope", 3600) == "unknown"
    # audit 2026-11-17: at k > 1 the deploy renders the idle pair (render.idle_periods: 15 one-minute periods) and
    # THAT alarm releases the copy, not target tracking, so the tail is the alarm's. Reading the k = 1 measurement
    # had the card promise billing stopped sooner than it does.
    from gpubox.targets.sagemaker import render

    packed = idle_tail_for("ml.c6i.xlarge", None, 8)
    assert isinstance(packed, dict)
    assert packed["to_zero_copies_s"] == render.IDLE_PERIODS_DEFAULT * 60 + IDLE_ALARM_LAG_S
    assert packed["to_zero_instances_s"] - packed["to_zero_copies_s"] == (
        IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"]
    )  # the same instance release
    assert packed["to_zero_copies_s"] > IDLE_TAIL_CPU["to_zero_copies_s"], (
        "the k > 1 tail is longer than target tracking's, never shorter"
    )
    assert idle_tail_for("ml.c6i.xlarge", 3600, 8) == tail  # an explicit idle_after still wins at any k
    assert idle_tail_for("ml.c6i.xlarge", None, 1) == IDLE_TAIL_CPU


def test_a_start_and_an_idle_plan_carry_the_deployed_idle_after_and_only_start_holds(offline):
    from gpubox import state
    from gpubox.targets.sagemaker.idle import plan_idle
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for, plan_lifecycle
    from gpubox.targets.sagemaker.wake import scaling_armed
    from tests.unit.test_sagemaker_lifecycle import CFG, ctx

    last = state.last_plan(DEP) or {}
    tail = idle_tail_for("ml.c6i.xlarge", 3600)
    state.atomic_write_json(state.plan_path(DEP), {**last, "idle_after_s": 3600})
    start = plan_lifecycle(dataclasses.replace(ctx("start"), app=dataclasses.replace(CFG, hold_s=3 * 3600)))
    assert start.idle_after_s == 3600 and start.idle_tail == tail and start.hold_s == 10800
    stop = plan_lifecycle(dataclasses.replace(ctx("stop"), app=dataclasses.replace(CFG, hold_s=3 * 3600)))
    assert stop.idle_after_s == 3600 and stop.hold_s is None
    st = DeployedRecord(DEP).ledger()
    on = plan_idle(ctx("idle"), on=True, facts=DeployedRecord(DEP).facts(), armed=scaling_armed(st, DEP), st=st)
    assert on.idle_after_s == 3600 and on.idle_tail == tail and on.warnings == []


@pytest.mark.parametrize(("ahead", "on", "warned"), [(1, True, True), (-1, True, False), (1, False, False)])
def test_idle_on_from_a_floor_of_0_warns_it_ends_a_hold_still_to_come(offline, ahead, on, warned):  # review L2
    from gpubox import state
    from gpubox.events import now_ts
    from gpubox.ledger import IDLE_FROM_KEY, Ledger
    from gpubox.targets.sagemaker.idle import plan_idle
    from gpubox.targets.sagemaker.wake import scaling_armed
    from tests.unit.test_sagemaker_lifecycle import ctx

    at = datetime.now(timezone.utc) + timedelta(hours=ahead)
    Ledger(state.ledger_path(DEP)).append("setting", key=IDLE_FROM_KEY, value=now_ts(at))
    st = DeployedRecord(DEP).ledger()
    got = plan_idle(ctx("idle"), on=on, facts=DeployedRecord(DEP).facts(), armed=scaling_armed(st, DEP), st=st)
    assert ("ends-hold" in {w["code"] for w in got.warnings}) is warned


# ---- Task 4: gpubox start --hold ------------------------------------------------------------------------------


def test_start_hold_is_refused_on_a_warm_floor_and_over_the_window(offline):
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.lifecycle import plan_lifecycle
    from tests.unit.test_sagemaker_lifecycle import CFG, ctx

    over = dataclasses.replace(CFG, warm_s=7200, hold_s=3 * 3600)
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(dataclasses.replace(ctx("start"), app=over))
    assert e.value.code == "hold-over-window" and "warm_window" in e.value.fix and "--hold 2h" in e.value.fix
    Ledger(state.ledger_path(DEP)).append("setting", key="min_copies", value=1)  # [scale] min = 1, say
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(dataclasses.replace(ctx("start"), app=dataclasses.replace(CFG, hold_s=3600)))
    assert e.value.code == "hold-on-warm" and "without --hold" in e.value.fix
    assert plan_lifecycle(ctx("start")).hold_s is None  # a plain start of a warm floor stands


def test_start_hold_is_hashed_and_renders_no_alarm_so_idle_after_s_periods_stay(offline):
    from gpubox import state
    from gpubox.targets.sagemaker.lifecycle import plan_lifecycle
    from tests.unit.test_sagemaker_lifecycle import CFG, ctx

    state.atomic_write_json(state.plan_path(DEP), {**(state.last_plan(DEP) or {}), "idle_after_s": 3600})
    tp = plan_lifecycle(dataclasses.replace(ctx("start"), app=dataclasses.replace(CFG, warm_s=4 * 3600, hold_s=10800)))
    assert tp.hold_s == 10800 and render.step_of(tp.requests, render.RELEASE_AT) is not None
    # Task 3 carry: start renders no alarm, so deployed_config needn't carry idle_after_s (the deployed one stays)
    assert all(r["action"] == "delete" for r in tp.requests if r["kind"] == "alarm")  # only a legacy wake's goes


def test_grace_reads_the_hold_of_the_last_deploy_or_start_not_a_later_idle_plan(offline):
    from gpubox import state
    from gpubox.ledger import Ledger

    led = Ledger(state.ledger_path(DEP))
    hold = {"command": "start", "plan_hash": "1" * 64, "wake": "start", "warm_s": 14400, "hold_s": 10800}
    LedgeredWriter(None, led).record_plan(hold)
    assert led.replay().plans[-1]["hold_s"] == 10800
    LedgeredWriter(None, led).record_plan({"command": "idle", "plan_hash": "2" * 64, "idle": "on"})
    # plan.json now holds the idle plan, which carries the deployed facts but no hold
    state.atomic_write_json(state.plan_path(DEP), {**(state.last_plan(DEP) or {}), "command": "idle"})
    assert status.grace_of(DEP) == timedelta(seconds=CPU_S)  # the hold's grace: the CPU's idle tail
    LedgeredWriter(None, led).record_plan({"command": "start", "plan_hash": "3" * 64, "wake": "start", "warm_s": 14400})
    assert status.grace_of(DEP) == status.TAIL_MISSED_AFTER  # a plain start after it holds nothing


def test_idle_on_from_a_warm_floor_of_1_never_warns_it_ends_a_hold(offline):
    """Review minor 3: an always-warm floor (idle off, min copies 1) holds its copy through the tail itself."""
    from gpubox import state
    from gpubox.events import now_ts
    from gpubox.ledger import IDLE_FROM_KEY, Ledger
    from gpubox.targets.sagemaker.idle import plan_idle
    from gpubox.targets.sagemaker.wake import scaling_armed
    from tests.unit.test_sagemaker_lifecycle import ctx

    led = Ledger(state.ledger_path(DEP))
    for key, value in (("idle", "off"), ("min_copies", 1), ("max_copies", 1)):
        led.append("setting", key=key, value=value)
    led.append("setting", key=IDLE_FROM_KEY, value=now_ts(datetime.now(timezone.utc) + timedelta(hours=1)))
    st = DeployedRecord(DEP).ledger()
    got = plan_idle(ctx("idle"), on=True, facts=DeployedRecord(DEP).facts(), armed=scaling_armed(st, DEP), st=st)
    assert got.warnings == [] and render.step_of(got.requests, render.RELEASE_AT) is not None


def test_a_floor_0_start_holds_its_copy_before_it_asks_for_it():
    """T2 2026-10-25 (t2-debug-report.md): the deploy's tail held the idle copy, so target tracking's scale-in alarm
    was in ALARM when the idle-from action set min copies 0, and it stayed in ALARM for 24 min at 0 copies. A start
    in that time asked for a copy at min copies 0 and the alarm set it back to 0 copies while it loaded. A floor-0
    start now sends its hold after the cap and before the copy, as a deploy's waking hold does; a floor-1 start's
    own floor holds the copy, so it has no early hold."""
    from gpubox.targets.sagemaker import lifecycle

    zero = lifecycle.steps({"command": "start", "requests": render.lifecycle_requests(DEP, "start", has_target=True)})
    assert [s for s, _ in zero] == ["settle", "armed", "cap", "hold", "copies", "wait"]
    assert dict(zero)["hold"]["request"]["MinCapacity"] == 1
    one = render.lifecycle_requests(DEP, "start", has_target=True, min_copies=1)
    assert "hold" not in [s for s, _ in lifecycle.steps({"command": "start", "requests": one})]
    # final review I1: held_smoke starts with the hold counted as in place exactly when steps put it early, so a
    # failure before held_smoke's own call releases it instead of noting scale to zero armed
    assert lifecycle.holds_early(render.lifecycle_requests(DEP, "start", has_target=True))
    assert not lifecycle.holds_early(one)


def test_start_s_wait_fails_at_once_when_its_copy_is_taken_back():
    """The same T2: start waited 30 min on "InService, 0 of 0 copies". Once start has asked for its copy, a desired
    count of 0 means something took it back (a scale-in, a scheduled action): a capacity error saying so, not a
    timeout."""
    from gpubox.targets.sagemaker import lifecycle

    def ic(status: str, current: int, desired: int) -> dict:
        return {
            "InferenceComponentStatus": status,
            "RuntimeConfig": {"CurrentCopyCount": current, "DesiredCopyCount": desired},
        }

    for d in (ic("Updating", 0, 0), ic("InService", 0, 0)):
        with pytest.raises(GpuboxError) as e:
            lifecycle.settled(d, 1, at_least=True, asked=True)
        assert (e.value.cls, e.value.code) == ("capacity", "copies-taken")
        assert "set the copies back to 0" in e.value.cause
    assert not lifecycle.settled(ic("Updating", 0, 1), 1, at_least=True, asked=True)
    assert lifecycle.settled(ic("InService", 1, 1), 1, at_least=True, asked=True)
    assert not lifecycle.settled(ic("Updating", 0, 0), 1, at_least=True)  # a hold's wake: AAS asks a moment later

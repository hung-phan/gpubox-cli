"""[scale] preset demo|warm (perf design 2.3), the idle verbs' requests, the bounds start reads from the ledger, and a
redeploy that changes them in place (review E-2, E-3, E-6)."""

import dataclasses

import pytest

from gpubox import config, state
from gpubox.config import load_app_bytes
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.deployed import LedgerView
from gpubox.targets.sagemaker import apply, card as sm_card, idle, render
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from gpubox.targets.sagemaker.plan_warnings import idle_differs
from gpubox.targets.sagemaker.render import ScalingBounds
from gpubox.targets.sagemaker.view import SageMakerView
from tests.harness.helpers import BLANK, ledger, live_of
from tests.unit.test_config_v3 import HEAD, P

DEP = BLANK.deployment


def step_of(reqs, name):
    found = render.step_of(reqs, name)
    assert found is not None
    return found


def test_warm_is_min_one_with_no_window():
    cfg = load_app_bytes((HEAD + '[scale]\npreset = "warm"\n').encode(), P)
    assert (cfg.preset, cfg.idle, cfg.warm_s, config.bounds(cfg)[0]) == ("warm", "off", None, 1)
    reqs = render.deploy_requests(dataclasses.replace(BLANK, min_copies=1, warm_s=None, wake="start"))
    t = next(r for r in reqs if r["kind"] == "scalable-target")["request"]
    assert (t["MinCapacity"], t["MaxCapacity"]) == (1, 1) and ScalingBounds.from_requests(reqs) == (1, 1)
    assert not [r for r in reqs if r["kind"] in {"alarm", "scheduled-action"}]
    # A traffic wake keeps its wake path at min 1: no call meets 0 copies unless the deployment is stopped, whose cap
    # is 0, so the alarm adds nothing, and gpubox idle on has nothing to create.
    traffic = render.deploy_requests(dataclasses.replace(BLANK, min_copies=1, warm_s=None, wake="traffic"))
    assert [r for r in traffic if r["kind"] == "alarm"] and not [r for r in traffic if r["kind"] == "scheduled-action"]


def test_idle_off_is_warm_and_contradictions_are_refused():
    assert load_app_bytes((HEAD + 'idle = "off"\n').encode(), P).preset == "warm"
    with pytest.raises(GpuboxError):
        load_app_bytes((HEAD + 'idle = "off"\n[scale]\npreset = "demo"\n').encode(), P)


def test_start_lifts_and_releases_to_the_deployed_bounds():
    reqs = render.lifecycle_requests(DEP, "start", has_target=True, min_copies=1, max_copies=1)
    lift = next(r for r in reqs if r["kind"] == "scalable-target" and not r.get("step"))["request"]
    assert (lift["MinCapacity"], lift["MaxCapacity"]) == (1, 1)
    assert step_of(reqs, render.HOLD)["request"]["MinCapacity"] == 1
    assert step_of(reqs, render.RELEASE)["request"]["MinCapacity"] == 1  # design:176: never 0 for warm
    demo = render.lifecycle_requests(DEP, "start", has_target=True)
    assert step_of(demo, render.RELEASE)["request"]["MinCapacity"] == 0
    stop = render.lifecycle_requests(DEP, "stop", has_target=True, min_copies=1, max_copies=1)
    cap = next(r for r in stop if r["kind"] == "scalable-target")["request"]
    assert (cap["MinCapacity"], cap["MaxCapacity"]) == (0, 0)  # never Min 1 over a stop's Max 0


def test_a_warm_deploys_ledger_releases_its_start_to_min_one(tmp_path):
    """Review E-3: arm_scaling wrote the constant idle = on, so a warm deployment's start released to min 0."""
    reqs = render.deploy_requests(dataclasses.replace(BLANK, min_copies=1, warm_s=None, wake="start"))
    arming = apply.Arming.of({"deployment": DEP, "requests": reqs, "idle": "off", "warm_s": None})
    assert (arming.idle, arming.bounds, arming.updates) == ("off", (1, 1), [])
    led = ledger(tmp_path / "warm")
    apply.arm_scaling(None, led, [], DEP, idle=arming.idle, bounds=arming.bounds)  # nothing to create: settings only
    st = led.replay()
    assert (st.settings["idle"], LedgerView(st).bounds()) == ("off", (1, 1))
    lo, hi = LedgerView(st).bounds()
    start = render.lifecycle_requests(DEP, "start", has_target=True, min_copies=lo, max_copies=hi)
    assert step_of(start, render.RELEASE)["request"]["MinCapacity"] == 1
    old = ledger(tmp_path / "old").replay()  # a ledger from before M1b: today's bounds
    assert LedgerView(old).bounds() == (render.MIN_COPIES, render.MAX_COPIES)


def test_idle_off_drops_the_window_first_then_sets_min_one_under_the_deployed_max():
    n = render.ResourceNames.of(DEP)
    made = (n.warm_until, n.warm_until_2)
    reqs = idle.idle_requests(DEP, on=False, bounds=(0, 1), warm_s=None, window_made=made)
    kinds = [(r["kind"], r["action"]) for r in reqs]
    assert kinds == [("scheduled-action", "delete")] * 2 + [("scalable-target", "update")]
    t = reqs[-1]["request"]
    assert (t["MinCapacity"], t["MaxCapacity"]) == (1, 1)  # never Min 1 over a Max 0
    assert "Tags" not in t and ScalingBounds.from_requests(reqs) == (1, 1)


def test_idle_on_puts_a_fresh_window_then_min_zero():
    reqs = idle.idle_requests(DEP, on=True, bounds=(1, 1), warm_s=14400, window_made=())
    kinds = [(r["kind"], r["action"]) for r in reqs]
    assert kinds == [("scheduled-action", "update")] * 2 + [("scalable-target", "update")]
    assert ScalingBounds.from_requests(reqs) == (0, 1)
    no_window = idle.idle_requests(DEP, on=True, bounds=(1, 1), warm_s=None, window_made=())
    assert [r["kind"] for r in no_window] == ["scalable-target"]  # a traffic wake approved with warm = "none"


def test_the_idle_verbs_never_lift_a_cap(tmp_path):
    assert idle.stopped(ledger(tmp_path / "a").replay()) is False
    assert idle.stopped(ledger(tmp_path / "b", "stop").replay()) is True
    assert idle.stopped(ledger(tmp_path / "c", "stop", "idle").replay()) is True  # an idle verb doesn't end a stop
    assert idle.stopped(ledger(tmp_path / "d", "stop", "start").replay()) is False
    for on in (True, False):
        assert idle.capped_error(1, on=on) is None
        capped = idle.capped_error(0, on=on)  # stopped elsewhere, or its window ended since the plan
        assert capped is not None and capped.code == "stopped" and "gpubox start" in capped.fix
        gone = idle.capped_error(None, on=on)
        assert gone is not None and gone.code == "not-deployed"


def test_a_redeploy_from_demo_to_warm_raises_min_in_place_and_waits_for_the_copy():
    """Review E-6: reconcile marked every live scaling request none when the Model was unchanged, so the new floor
    never reached AWS, and at 0 copies the deploy was refused idle_error."""
    demo = render.deploy_requests(BLANK)
    warm = render.deploy_requests(dataclasses.replace(BLANK, min_copies=1, warm_s=None))
    out = render.reconcile(warm, live_of(demo, copies=(0, 0)), wake=BLANK.wake)
    t = next(r for r in out if r["kind"] == "scalable-target" and not r.get("step"))
    req = t["request"]
    assert (t["action"], req["MinCapacity"], req["MaxCapacity"], t["wait_copies"]) == ("update", 1, 1, 1)
    assert "Tags" not in req  # an update of a tagged target (render.target_update)
    unchanged = {"model", "endpoint-config", "endpoint", "inference-component"}
    assert {r["action"] for r in out if r["kind"] in unchanged} == {"none"}
    assert apply.Arming.of({"deployment": DEP, "requests": out, "idle": "off", "warm_s": None}).updates == [t]


def test_a_redeploy_to_demo_releases_after_its_smoke_and_a_capped_target_waits_for_start():
    demo = render.deploy_requests(BLANK)
    warm = render.deploy_requests(dataclasses.replace(BLANK, min_copies=1, warm_s=None))
    out = render.reconcile(demo, live_of(warm, bounds=(1, 1)), wake=BLANK.wake)
    assert next(r for r in out if r["kind"] == "scalable-target" and not r.get("step"))["action"] == "none"
    assert step_of(out, render.RELEASE)["request"]["MinCapacity"] == 0  # N5's release, after the smoke
    with pytest.raises(GpuboxError) as e:  # cap 0 (stopped): no update; start lifts it to the deployed bounds
        render.reconcile(warm, live_of(demo, copies=(0, 0), bounds=(0, 0)), wake=BLANK.wake)
    assert e.value.code == "stopped"


def test_a_warm_start_card_does_not_promise_a_release_to_zero():

    reqs = render.lifecycle_requests(DEP, "start", has_target=True, min_copies=1, max_copies=1)
    resources = [{k: r[k] for k in ("kind", "name", "action", "step") if k in r} for r in reqs]
    warm = sm_card.hold_line({"resources": resources, "idle": "off"})
    assert warm is not None and "min copies stays 1" in warm
    demo = sm_card.hold_line({"resources": resources, "idle": "on"})
    assert demo is not None and "back to 0" in demo


def test_idle_differs_compares_gpubox_toml_with_the_applied_setting(gpubox_home):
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
    assert idle_differs(DEP, "off") is None  # nothing applied yet (a ledger from before M1b)
    apply.arm_scaling(None, led, [], DEP, idle="off", bounds=(1, 1))
    assert idle_differs(DEP, "off") is None
    differs = idle_differs(DEP, "on")
    assert differs is not None and differs["code"] == "idle-differs"


# ---- fix round 1 ----------------------------------------------------------------------------------------------


def test_done_says_what_an_idle_verb_set_and_never_needs_a_copy_count(capsys):
    """C1: `gpubox approve` of an idle plan printed _done's line from the result idle.run returns, which has no
    `copies`: a KeyError after the apply had succeeded."""
    from gpubox.cli.base import Globals
    from gpubox.cli.lifecycle import _done

    tail = IDLE_TAIL_CPU  # the product's own tail, so this test never re-types a measured figure
    for verb, bounds in (("off", (1, 1)), ("on", (0, 1))):
        plan = {"deployment": DEP, "idle": verb, "idle_tail": tail}
        _done(Globals(), SageMakerView(), idle.outcome(plan, *bounds))
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(f"{DEP}: idle off done; min copies 1, max copies 1") and "gpubox idle on" in out[0]
    assert out[1].startswith(f"{DEP}: idle on done; min copies 0, max copies 1")
    # an idle on says when billing stops (from a floor of 0, as here, at the latest: 2026-10-17); an idle off doesn't
    assert f"the copy goes within about {IDLE_TAIL_CPU['to_zero_copies_s'] / 60:.0f} min" in out[2]


def test_a_warm_floor_is_not_a_stuck_start_hold():
    """I3: status counted any live MinCapacity above 0 as a start's hold, and told a warm deployment's owner to stop it."""
    from gpubox.targets.sagemaker.status import scaling_of

    found = {"scalable-target": {"MinCapacity": 1}, "scaling-policy": {}, "alarm": None}
    assert scaling_of(found) == (False, True)  # no floor known: the hold of old
    assert scaling_of(found, floor=1) == (False, False)  # the applied floor is 1: this is it, not a hold
    assert scaling_of({**found, "scalable-target": {"MinCapacity": 2}}, floor=1) == (False, True)


def test_a_warm_note_does_not_promise_the_copy_goes():
    """I4: after a failed warm smoke the copy stays up; the note says until what."""
    from gpubox.phases import armed_note

    tail = IDLE_TAIL_CPU  # the product's own tail, so this test never re-types a measured figure
    goes = f"the copy goes within about {tail['to_zero_copies_s'] / 60:.0f} min"
    assert goes in armed_note(tail)  # a failed apply holds nothing (2026-10-17)
    warm = armed_note(tail, bounds=(1, 1))
    assert "goes after" not in warm and "stays up" in warm and "gpubox idle on" in warm and "gpubox stop" in warm
    # final review lifecycle.3: a fixed count of 2 or more has no idle setting (idle.check_bounds refuses idle on)
    fixed = armed_note(tail, bounds=(2, 2))
    assert "2 copies stay up" in fixed and "gpubox idle on" not in fixed and "gpubox stop" in fixed, fixed
    assert "gpubox idle on" in armed_note(tail, bounds=(2, 3))


def test_a_failed_idle_write_says_the_copy_still_bills_and_names_the_fix(gpubox_home):
    """I5: the write half of an idle verb, on a real session with no credentials: the failure carries the billing note
    and the idle verb's fix, not a deploy's."""
    from gpubox.events import Emitter
    from gpubox.phases import BILLING_NOTE, Phases
    from tests.unit.test_smoke_arming import PRICE, session

    reqs = idle.idle_requests(DEP, on=False, bounds=(0, 1), warm_s=None, window_made=())
    plan = {
        "deployment": DEP,
        "command": "idle",
        "idle": "off",
        "requests": reqs,
        "price_per_hour": PRICE,
        "plan_hash": "1" * 64,
        "account": "123456789012",
        "region": "us-east-1",
        "warm_s": None,
    }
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
    phases = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    with pytest.raises(GpuboxError) as e, phases.run("idle") as out:
        idle.change(plan, led, session(), phases, out)
    assert BILLING_NOTE in e.value.fix and "gpubox idle off" in e.value.fix and "gpubox down" in e.value.fix
    assert "deploy again" not in e.value.fix


def test_an_idle_on_result_names_the_window_only_when_there_is_one(capsys):
    from gpubox.cli.base import Globals
    from gpubox.cli.lifecycle import _done

    _done(Globals(), SageMakerView(), idle.outcome({"deployment": DEP, "idle": "on", "warm_s": 14400}, 0, 1))
    # a traffic wake, warm none
    _done(Globals(), SageMakerView(), idle.outcome({"deployment": DEP, "idle": "on", "warm_s": None}, 0, 1))
    with_window, without = capsys.readouterr().out.splitlines()
    assert "fresh warm window" in with_window and "fresh warm window" not in without

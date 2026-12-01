"""N1: a failed smoke never leaves the copy billing silently. A failed smoke arms scale to zero before its failure is
reported, with a fresh session where the apply's own is gone, and when arming fails too the error says the copy bills
around the clock, with the exact fix, and the ledger records it for status.

Real sessions in the offline tier, which has no credentials anywhere: every AWS call stops at signing, so the smoke
and the arming fail as they do when a session or the network is gone. A real ledger and events file in a private
HOME. No stub, no fake service."""

import binascii
import signal

import boto3
import pytest

from gpubox import state
from gpubox.config import UserConfig
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ledger import Ledger
from gpubox.phases import BILLING_NOTE, Phases
from gpubox.targets.sagemaker import lifecycle, render
from gpubox.targets.sagemaker.apply import (
    HOLD_KEY,
    PendingRelease,
    held_error,
    mark_released,
    not_armed_error,
    smoke_and_arm,
)
from gpubox.targets.sagemaker.aws import OperatorAws, Stack, connect_operator
from tests.harness.helpers import DEP, HERO_SMOKE, hashed
from tests.unit.test_sagemaker_render import inputs

PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
TAIL = lifecycle.IDLE_TAIL_CPU  # the product's own CPU tail, so this test never re-types a measured figure


def session() -> OperatorAws:
    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.9.1-draft")
    source = boto3.Session(region_name="us-east-1")
    return OperatorAws(source, "1" * 12, "us-east-1", stack, as_operator=True)


def no_credentials_operator() -> OperatorAws:
    """A fresh operator session where none can be made (no credentials anywhere offline): the one way to the
    operator role for an apply, connect_operator, for an approved plan of this deployment."""
    from gpubox.consent import Approval

    plan = hashed({"deployment": DEP, "region": "us-east-1", "account": "1" * 12})
    return connect_operator(UserConfig(), plan, Approval(DEP, plan["plan_hash"], "approve", "2026-10-13T00:00:00.000Z"))


def deploy_plan(*, scaling: bool = True) -> dict:
    """A deploy plan's request set as render makes it; `scaling=False` keeps none of the scaling creates (arming
    then has nothing to call, as when every scaling resource is already live)."""
    reqs = render.deploy_requests(inputs(deployment=DEP))
    if not scaling:
        reqs = [r for r in reqs if r["kind"] not in render.SCALING_KINDS]
    return {
        "deployment": DEP,
        "command": "deploy",
        "requests": reqs,
        "price_per_hour": PRICE,
        "idle_tail": TAIL,
        "smoke": HERO_SMOKE,
    }


def started(plan: dict) -> tuple[Ledger, Phases]:
    from gpubox.targets.sagemaker.apply import deploy_billing

    ledger = Ledger(state.ledger_path(DEP))
    ledger.append(
        "header", deployment=DEP, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64
    )
    phases = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    deploy_billing(phases, plan, ledger)  # what create-endpoint sets: from here on the endpoint bills
    return ledger, phases


def test_a_failed_smoke_whose_arming_fails_too_says_the_copy_bills_around_the_clock(gpubox_home):
    """The session is gone (here: no credentials at all): the smoke fails, arming with that session fails, and so
    does a fresh session. The smoke's one failed event, and the error, say scale to zero isn't armed, with the exact
    fix; the ledger records it for status."""
    plan = deploy_plan()
    ledger, phases = started(plan)
    fresh: list[str] = []

    def reconnect() -> OperatorAws:
        fresh.append("asked")
        return no_credentials_operator()  # no credentials either

    with pytest.raises(GpuboxError) as e:
        smoke_and_arm(session(), ledger, phases, plan, reconnect=reconnect)
    assert e.value.code == "no-credentials" and e.value.emitted and fresh == ["asked"]
    assert BILLING_NOTE in e.value.fix and "bills around the clock" in e.value.fix
    assert f"`gpubox stop -d {DEP}`" in e.value.fix and f"`gpubox deploy -d {DEP}`" in e.value.fix
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs] == [
        ("smoke", "started"),
        ("scaling-armed", "started"),
        ("smoke", "failed"),
    ]
    assert evs[-1]["error"]["fix"] == e.value.fix  # the event a follow ends on says it too
    assert Ledger(state.ledger_path(DEP)).replay().settings.get("arming") == "failed"


def test_without_a_way_to_a_fresh_session_it_says_so_too(gpubox_home):
    """With no way to a fresh session (reconnect=None, smoke_and_arm's default), the arming tries the apply's own
    session only, and the fix says the same."""
    plan = deploy_plan()
    ledger, phases = started(plan)
    with pytest.raises(GpuboxError) as e:
        smoke_and_arm(session(), ledger, phases, plan, reconnect=None)
    assert "Scale to zero isn't armed" in e.value.fix and f"gpubox stop -d {DEP}" in e.value.fix


def test_a_failed_smoke_still_arms_scale_to_zero_first_and_says_so(gpubox_home):
    """With every scaling resource live already, arming makes no call, so it succeeds offline: the failure's event
    comes after the arming's, and its fix says when the idle copy and its instance go."""
    plan = deploy_plan(scaling=False)
    ledger, phases = started(plan)
    with pytest.raises(GpuboxError) as e:
        smoke_and_arm(session(), ledger, phases, plan, reconnect=None)
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs] == [
        ("smoke", "started"),
        ("scaling-armed", "started"),
        ("scaling-armed", "succeeded"),
        ("smoke", "failed"),
    ]
    copies, instances = (f"{TAIL[k] / 60:.0f} min" for k in ("to_zero_copies_s", "to_zero_instances_s"))
    assert "Scale to zero is armed" in e.value.fix and copies in e.value.fix and instances in e.value.fix
    assert "isn't armed" not in e.value.fix
    assert Ledger(state.ledger_path(DEP)).replay().settings.get("arming") == "armed"


def test_a_fresh_session_is_the_source_profiles_for_the_same_plan(gpubox_home):
    """One role and no second factor (R9): wherever the plan was approved (gpubox ui or gpubox approve), a fresh
    session is the source profile's connect_operator for the same plan (here none: no credentials, which is the
    error the attempt reports)."""
    from gpubox.consent import Approval
    from gpubox.targets.sagemaker.lifecycle import fresh_session

    plan = hashed({"deployment": DEP, "region": "us-east-1", "account": "1" * 12})
    root = gpubox_home / ".gpubox"
    root.mkdir(mode=0o700)
    (root / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    for via in ("ui", "approve"):
        again = fresh_session(plan, Approval(DEP, plan["plan_hash"], via, "2026-10-13T00:00:00.000Z"))
        with pytest.raises(GpuboxError) as e:
            again()
        assert e.value.code == "no-credentials", via


def windowed_plan(*, legacy: bool, scaling: bool = False, window: bool = True) -> dict:
    """A wake = "start" deploy plan with its scaling creates (`scaling`) or with all its scaling live already, a 15 min
    warm window (`window`), and (`legacy`) the deletes of a wake path from before P6 that reconcile adds (G11)."""
    plan = deploy_plan(scaling=scaling)
    n = render.ResourceNames.of(DEP)
    old = [render.delete_request(k, name) for k, name in (("alarm", n.alarm), ("scaling-policy", n.wake_policy))]
    reqs = [*plan["requests"], *(render.window_requests(DEP, 900) if window else []), *(old if legacy else [])]
    return {**plan, "requests": reqs, "wake": "start", "warm_s": 900 if window else None}


@pytest.mark.parametrize("scaling", [True, False])
def test_arming_arms_the_scaling_then_the_window_and_only_then_a_legacy_wake_path(gpubox_home, scaling):
    """I-1 and M-10, here after a failed smoke (N1 arms all the same): the scaling creates go first, then the window,
    and a legacy wake path's deletes only after both. Offline the first call stops at signing, so it shows what runs
    first: with scaling creates, the scalable target's create (no window intent yet); without them, the window's first
    put, whose intent is in the ledger before its call. The legacy delete never runs ahead of either. With the scaling
    armed and only the window failed, the fix says so (M-9), not that the copy bills around the clock."""
    plan = windowed_plan(legacy=True, scaling=scaling)
    ledger, phases = started(plan)
    with pytest.raises(GpuboxError) as e:
        smoke_and_arm(session(), ledger, phases, plan, reconnect=None)
    n = render.ResourceNames.of(DEP)
    intents = [
        (r["resource_kind"], r["name"]) for r in Ledger(state.ledger_path(DEP)).records() if r["kind"] == "intent"
    ]
    assert intents == ([("scalable-target", n.resource_id)] if scaling else [("scheduled-action", n.warm_until)])
    assert Ledger(state.ledger_path(DEP)).replay().settings.get("arming") == "failed"
    if scaling:
        assert "Scale to zero isn't armed" in e.value.fix and "bills around the clock" in e.value.fix
    else:
        assert "Scale to zero is armed, but setting its warm window after the failed smoke failed" in e.value.fix
        assert "bills around the clock" not in e.value.fix and f"`gpubox stop -d {DEP}`" in e.value.fix


def test_a_legacy_wake_path_that_cant_be_deleted_leaves_the_copy_armed(gpubox_home):
    """I-1: scale to zero and the window go first, and a legacy wake path's deletes are best effort after them. Here
    nothing is left to create and no window to put, so the legacy delete is the only call, and it stops at signing:
    arming still succeeds, scaling-armed's detail notes the wake path left (status warns legacy-wake until the next
    consented deploy or start removes it), and the ledger keeps the alarm and its policy live for that. The window's
    put, and the order with real calls, are T2's (test_t2_p6_warm_window)."""
    plan = windowed_plan(legacy=True, window=False)
    ledger, phases = started(plan)
    n = render.ResourceNames.of(DEP)
    old = (("alarm", n.alarm), ("scaling-policy", n.wake_policy))
    for kind, name in old:
        ledger.append("intent", resource_kind=kind, name=name)
        ledger.append("created", resource_kind=kind, name=name)
    with pytest.raises(GpuboxError) as e:
        smoke_and_arm(session(), ledger, phases, plan, reconnect=None)
    armed = [
        x for x in read_events(state.events_path(DEP)) if (x["phase"], x["status"]) == ("scaling-armed", "succeeded")
    ]
    assert [x["detail"] for x in armed] == [{"reused": True, "legacy_wake_left": True}]
    assert "Scale to zero is armed" in e.value.fix and "isn't armed" not in e.value.fix
    st = Ledger(state.ledger_path(DEP)).replay()
    assert st.settings.get("arming") == "armed"
    assert [st.resources[kn].status for kn in old] == ["created", "created"]


def test_a_window_that_couldnt_be_set_says_what_still_ends_the_copy():
    """M-9: target tracking is armed and only the window's put failed: the copy is released when idle, but a copy that
    traffic keeps warm has nothing to end it. The words say that, not "around the clock", after a smoke that passed
    or one that failed."""
    from gpubox.phases import not_armed_note

    why = "AccessDeniedException: scaling-armed: denied"
    err = not_armed_error(DEP, why, PRICE, window_only=True)
    assert (err.cls, err.code) == ("preflight", "scaling-not-armed")
    assert err.cause == f"the smoke passed, but its warm window couldn't be set ({why})"
    assert "Scale to zero is armed, but setting its warm window once the smoke passed failed" in err.fix
    assert "bills around the clock" not in err.fix and "$0.204/h" in err.fix
    note = not_armed_note(DEP, "x", window_only=True)
    assert "traffic keeps warm" in note and f"`gpubox deploy -d {DEP}`" in note and "around the clock" not in note


def test_the_armed_note_without_a_measured_tail():
    from gpubox.phases import armed_note

    assert armed_note("unknown") == "Scale to zero is armed: an idle copy, and then its instance, are released"


def test_a_smoke_that_crashes_arms_scale_to_zero_as_a_failed_one_does(gpubox_home):
    """O-a: not a GpuboxError (here the smoke body isn't base64, so decoding it raises inside smoke()): the copy bills
    all the same, so scale to zero is armed first, and the bug's one failed event says so."""
    plan = {**deploy_plan(scaling=False), "smoke": {**HERO_SMOKE, "body_base64": "a"}}
    ledger, phases = started(plan)
    with pytest.raises(binascii.Error):
        smoke_and_arm(session(), ledger, phases, plan, reconnect=None)
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs] == [
        ("smoke", "started"),
        ("scaling-armed", "started"),
        ("scaling-armed", "succeeded"),
        ("smoke", "failed"),
    ]
    assert evs[-1]["error"]["code"] == "internal-error" and "Scale to zero is armed" in evs[-1]["error"]["fix"]
    assert Ledger(state.ledger_path(DEP)).replay().settings.get("arming") == "armed"


def test_arming_that_fails_after_a_smoke_that_passed_says_the_copy_bills_around_the_clock():
    """O-b: the same fix as after a failed smoke (the copy serves, but nothing releases it), never "fix the app"."""
    err = not_armed_error(DEP, "AccessDeniedException: scaling-armed: denied", PRICE)
    assert (err.cls, err.code) == ("preflight", "scaling-not-armed") and "the smoke passed" in err.cause
    assert "Scale to zero isn't armed: arming it once the smoke passed failed" in err.fix
    assert "bills around the clock" in err.fix and "$0.204/h" in err.fix
    assert f"`gpubox stop -d {DEP}`" in err.fix and f"`gpubox deploy -d {DEP}`" in err.fix
    assert "fix the app" not in err.fix


# ---- N5: start holds the copy it woke through its smoke, then releases it -----------------------------------------


def start_plan(min_copies: int = render.MIN_COPIES) -> dict:
    """A start's plan; at a floor of 0 it holds through the idle tail (render.tail_hold), so its end goes before the
    hold's call (fix 6 round 1): offline that put fails first, and the hold's own call (N5) is reached at a floor of
    1, which keeps N5's hold and release alone."""
    return {
        "deployment": DEP,
        "command": "start",
        "requests": render.lifecycle_requests(DEP, "start", has_target=True, min_copies=min_copies),
        "price_per_hour": PRICE,
        "idle_tail": TAIL,
        "smoke": HERO_SMOKE,
    }


def held_ledger() -> Ledger:
    """A deployed ledger: its scalable target is live, as start needs (plan_lifecycle refuses start without it)."""
    ledger = Ledger(state.ledger_path(DEP))
    ledger.append(
        "header", deployment=DEP, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64
    )
    target = render.ResourceNames.of(DEP).resource_id
    ledger.append("intent", resource_kind="scalable-target", name=target)
    ledger.append("created", resource_kind="scalable-target", name=target)
    return ledger


def test_start_holds_its_copy_through_the_smoke_and_releases_it_after():
    """The hold (min copies 1) and its release (min copies 0, max 1: scale to zero armed as before) are in start's
    plan, so consent covers them, and they run around the smoke, after the steps M0 (h) proved."""
    reqs = render.lifecycle_requests(DEP, "start", has_target=True)
    render.validate(reqs)
    render.lint_names(reqs)
    targets_ = [r for r in reqs if r["kind"] == "scalable-target"]
    assert [(r.get("step"), r["request"]["MinCapacity"], r["request"].get("MaxCapacity")) for r in targets_] == [
        (None, 0, 1),
        ("hold", 1, None),  # max copies stays as the cap set it (R2)
        ("release", 0, None),
    ]
    assert {(r["api"], r["action"]) for r in targets_} == {("application-autoscaling:RegisterScalableTarget", "update")}
    # at a floor of 0 the hold also goes before the copy (T2 2026-10-25: a scale-in alarm took it back otherwise)
    assert [step for step, _ in lifecycle.steps(start_plan())] == ["settle", "armed", "cap", "hold", "copies", "wait"]
    assert [r.get("step") for r in render.lifecycle_requests(DEP, "stop", has_target=True)] == [None, None]


AGAIN = f"`gpubox start -d {DEP}` again"


@pytest.mark.parametrize(
    ("code", "has", "lacks"),
    [
        ("model-loading", ["starting again won't help", f"`gpubox down -d {DEP}`, then `gpubox deploy`"], [AGAIN]),
        ("timeout", ["predict()", f"`gpubox deploy -d {DEP}`"], [AGAIN]),
        ("load-failed", ["the app's own fix"], [AGAIN]),
        ("ModelError", ["the app's own fix", "fix the app", f"`gpubox deploy -d {DEP}`"], [AGAIN]),
        ("no-credentials", ["the app's own fix", AGAIN], ["deploy"]),
        ("aws-unreachable", [AGAIN], ["deploy"]),
        ("waking", [AGAIN], ["deploy"]),
        ("ExpiredToken", [AGAIN], ["deploy"]),
    ],
)
def test_a_failed_start_smoke_names_what_helps_for_its_outcome(code, has, lacks):
    """N5: `gpubox start` again only where another start can pass; the app's own failure needs a changed app, which
    a deploy ships; a load still going at the 30 min can't pass any smoke. The billing note adds no "start again"."""
    fix = lifecycle.start_fix(GpuboxError("invoke", code, "why", "the app's own fix"), DEP)
    assert all(h in fix for h in has) and not any(x in fix for x in lacks), fix
    billed = lifecycle.start_billing(GpuboxError("invoke", code, "why", fix), PRICE).fix
    assert billed.startswith(fix) and BILLING_NOTE in billed and "$0.204/h" in billed and "`gpubox down`" in billed
    assert (AGAIN in billed) == (AGAIN in fix)


def test_a_stop_or_start_that_fails_names_running_it_again_only_where_that_can_work():
    timeout = lifecycle.billing(GpuboxError("capacity", "timeout", "why", lifecycle.WAIT_FIX), PRICE, "start").fix
    assert "run `gpubox start` again, or `gpubox down`" in timeout
    for code in lifecycle.NOT_AGAIN:  # the same refusal again: a failed IC, unarmed scaling, a missing IC
        fix = lifecycle.billing(GpuboxError("capacity", code, "why", "its own fix"), PRICE, "start").fix
        assert "`gpubox start` again" not in fix and fix.endswith("`gpubox down`") and "$0.204/h" in fix


def test_a_start_whose_hold_isnt_released_says_so_and_the_ledger_keeps_it(gpubox_home):
    """The session is gone (no credentials): the hold's call fails, so no smoke is sent, and the release is tried with
    the apply's session, then a fresh one, both failing too. The hold was recorded before its call, so the ledger
    keeps it for the next start, stop or down, and the one failed event says the hold may be in place, what it
    costs and what releases it; another start can hold it, so it says that too. At a floor of 1, where the hold's
    call comes first (a floor of 0 puts its end first: test_idle_tail_hold)."""
    plan = start_plan(min_copies=1)
    ledger = held_ledger()
    phases = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    phases.on_failure = lambda err: lifecycle.billing(err, PRICE, "start")  # what run() sets
    fresh: list[str] = []

    def reconnect() -> OperatorAws:
        fresh.append("asked")
        return no_credentials_operator()

    with pytest.raises(GpuboxError) as e:
        lifecycle.held_smoke(session(), ledger, phases, plan, reconnect=reconnect)
    err = e.value
    assert (err.code, err.emitted, fresh) == ("no-credentials", True, ["asked"])
    assert err.cause.startswith("start couldn't hold its copy for the smoke") and AGAIN in err.fix
    assert "may still be in place: releasing it failed" in err.fix and "bills around the clock" in err.fix
    assert f"`gpubox stop -d {DEP}`" in err.fix and "`gpubox down`" in err.fix and "$0.204/h" in err.fix
    holds = [r["value"] for r in ledger.records() if r["kind"] == "setting" and r["key"] == HOLD_KEY]
    assert holds == ["held", "release-failed"] and held(ledger)  # status says the release failed
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs] == [("smoke", "started"), ("smoke", "failed")]
    assert evs[-1]["error"]["fix"] == err.fix


def test_a_hold_is_released_by_any_call_that_sets_min_copies_zero_and_by_down(gpubox_home):
    """What the next start's or a stop's cap, a release, and down's deregister leave in the ledger: `released` after
    a `held`, and nothing when nothing was held."""
    ledger = held_ledger()
    mark_released(ledger)  # nothing held: nothing written
    assert [r["kind"] for r in ledger.records()] == ["header", "intent", "created"]
    ledger.append("setting", key=HOLD_KEY, value="held")
    assert held(ledger)
    mark_released(ledger)
    assert not held(ledger) and ledger.replay().settings[HOLD_KEY] == "released"
    ledger.append("setting", key=HOLD_KEY, value="held")
    mark_released(ledger)  # what down records once its deregister of the target is done (teardown._down)
    assert not held(ledger)


def test_a_deploy_releases_a_hold_a_killed_start_left_and_says_when_it_cant(gpubox_home):
    """render.reconcile adds the release when the reused scalable target still has min copies 1; smoke_and_arm runs it
    after the smoke, whatever its outcome. Offline the release can't be sent, and the failure says the hold may be in
    place (scale to zero being armed means little while it is)."""
    plan = deploy_plan(scaling=False)
    plan["requests"].append(
        render.target_update(render.ResourceNames.of(DEP).resource_id, min_copies=0, step=render.RELEASE)
    )
    ledger, phases = started(plan)
    ledger.append("setting", key=HOLD_KEY, value="held")  # the killed start's record
    with pytest.raises(GpuboxError) as e:
        smoke_and_arm(session(), ledger, phases, plan, reconnect=None, release=PendingRelease.of(plan, hold="held"))
    assert "may still be in place: releasing it failed" in e.value.fix and f"`gpubox stop -d {DEP}`" in e.value.fix
    assert "Scale to zero is armed" not in e.value.fix
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs][-1] == ("smoke", "failed")


def test_a_hold_that_outlives_a_smoke_that_passed_is_an_error_that_says_so():
    err = held_error(DEP, "ExpiredToken: release: expired", PRICE, after="the smoke passed")
    assert (err.cls, err.code) == ("preflight", "scaling-not-armed") and err.cause.startswith("the smoke passed")
    assert "bills around the clock" in err.fix and f"`gpubox stop -d {DEP}`" in err.fix and "$0.204/h" in err.fix


def held(ledger: Ledger) -> bool:
    """What the ledger says: a hold recorded, and no release (or end with its target) after it."""
    return ledger.replay().holds()


# ---- round 4: a Ctrl-C mid-smoke, the bounds the hold leaves alone ---------------------------------------------


def slow_session(tmp_path, monkeypatch, *, seconds: int) -> OperatorAws:
    """A real session whose credentials come from a credential_process that takes `seconds`, then fails (as an SSO
    helper waiting on a browser does): every AWS call blocks that long at signing, then stops there."""
    config = tmp_path / "slow-config"
    config.write_text(f'[profile slow]\ncredential_process = sh -c "sleep {seconds}; exit 1"\n')
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.9.1-draft")
    source = boto3.Session(profile_name="slow", region_name="us-east-1")
    return OperatorAws(source, "1" * 12, "us-east-1", stack, as_operator=True)


class Interrupt:
    """A real SIGALRM after `seconds`, raised in the main thread as Ctrl-C (SIGTERM and SIGHUP arrive the same way,
    terminal.interrupt_on_hangup)."""

    def __init__(self, seconds: float):
        self.seconds = seconds

    def __enter__(self):
        def ctrl_c(signum, frame):
            raise KeyboardInterrupt

        self.old = signal.signal(signal.SIGALRM, ctrl_c)
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, *exc):
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.old)


def test_a_deploy_interrupted_in_its_smoke_tries_once_to_release_a_hold_and_says_if_it_stays(
    gpubox_home, tmp_path, monkeypatch
):
    """R1: a Ctrl-C (or SIGTERM, SIGHUP) while a deploy's smoke waits, with a killed start's hold to release: one
    try with the apply's own session (an interrupted run stops as soon as it can), and the one interrupted event says
    the hold may still be in place, with what releases it. The smoke waits at signing, so the interrupt lands in it."""
    aws = slow_session(tmp_path, monkeypatch, seconds=3)
    plan = deploy_plan(scaling=False)
    plan["requests"].append(
        render.target_update(render.ResourceNames.of(DEP).resource_id, min_copies=0, step=render.RELEASE)
    )
    ledger, phases = started(plan)
    ledger.append("setting", key=HOLD_KEY, value="held")
    fresh: list[str] = []

    def reconnect() -> OperatorAws:
        fresh.append("asked")
        return aws

    release = PendingRelease.of(plan, hold="held")  # what deploy() reads from the ledger
    with pytest.raises(KeyboardInterrupt), Interrupt(1.0):
        smoke_and_arm(aws, ledger, phases, plan, reconnect=reconnect, release=release)
    assert fresh == []  # one try, with the apply's session
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs] == [("smoke", "started"), ("smoke", "failed")]
    err = evs[-1]["error"]
    assert err["code"] == "interrupted" and "may still be in place: releasing it failed" in err["fix"]
    assert f"`gpubox stop -d {DEP}`" in err["fix"] and BILLING_NOTE in err["fix"]
    assert Ledger(state.ledger_path(DEP)).replay().settings[HOLD_KEY] == "release-failed"


def test_a_start_interrupted_while_it_holds_its_copy_tries_once_to_release_it(gpubox_home, tmp_path, monkeypatch):
    """The same for start: the interrupt lands in the hold's own call (it waits at signing); the release is tried
    once with the apply's session, and the event says the hold may still be in place (at a floor of 1, where the
    hold's call comes first)."""
    aws = slow_session(tmp_path, monkeypatch, seconds=3)
    plan = start_plan(min_copies=1)
    ledger = held_ledger()
    phases = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    phases.on_failure = lambda err: lifecycle.billing(err, PRICE, "start")
    fresh: list[str] = []

    def reconnect() -> OperatorAws:
        fresh.append("asked")
        return aws

    with pytest.raises(KeyboardInterrupt), Interrupt(1.0):
        lifecycle.held_smoke(aws, ledger, phases, plan, reconnect=reconnect)
    assert fresh == []
    err = read_events(state.events_path(DEP))[-1]["error"]
    assert err["code"] == "interrupted" and "may still be in place: releasing it failed" in err["fix"]
    assert ledger.replay().settings[HOLD_KEY] == "release-failed"


def test_the_hold_and_the_release_change_min_copies_only():
    """R2: RegisterScalableTarget on an existing target changes only what it sends, so the hold and the release send
    MinCapacity alone and leave max copies as the deploy (or start's cap) set it. Start's cap and the deploy share one
    default (render.MIN_COPIES, MAX_COPIES); with a max above 1, the cap lifts to it and the hold leaves it."""
    deploy_target = next(r for r in render.deploy_requests(inputs(deployment=DEP)) if r["kind"] == "scalable-target")
    assert (deploy_target["request"]["MinCapacity"], deploy_target["request"]["MaxCapacity"]) == (
        render.MIN_COPIES,
        render.MAX_COPIES,
    )
    reqs = render.lifecycle_requests(DEP, "start", has_target=True, max_copies=3)
    render.validate(reqs)
    cap, hold, release = (r["request"] for r in reqs if r["kind"] == "scalable-target")
    assert (cap["MinCapacity"], cap["MaxCapacity"]) == (0, 3)
    assert (hold["MinCapacity"], release["MinCapacity"]) == (1, render.MIN_COPIES)
    assert "MaxCapacity" not in hold and "MaxCapacity" not in release
    default = render.lifecycle_requests(DEP, "start", has_target=True)[0]["request"]
    assert default["MaxCapacity"] == render.MAX_COPIES


# ---- follow-ups after re-review 4: one release try wherever a Ctrl-C lands, the hold note before the smoke -------


def ctrl_c_at(aws: OperatorAws, call: str, times: int = 1) -> list[str]:
    """A Ctrl-C at the first `times` AWS calls named `call` (`service.Operation`), through botocore's own
    before-call hook on the session, so every client gpubox makes from it has it: the interrupt lands at that call,
    before it's signed (the offline tier has no credentials, so the call would stop there anyway)."""
    fired: list[str] = []

    def handler(**kw) -> None:
        if len(fired) < times:
            fired.append(kw["model"].name)
            raise KeyboardInterrupt

    aws.session.events.register(f"before-call.{call}", handler)
    return fired


def test_a_ctrl_c_while_a_failed_smoke_arms_still_gets_one_release_try(gpubox_home):
    """The smoke fails (no credentials), and a Ctrl-C lands in the arming that follows, at its first create: the
    pending release still gets its one try with the apply's own session (it fails at signing here), and the one
    interrupted event says the hold may still be in place."""
    aws = session()
    plan = deploy_plan()  # arming has the scaling creates to make
    plan["requests"].append(
        render.target_update(render.ResourceNames.of(DEP).resource_id, min_copies=0, step=render.RELEASE)
    )
    ledger, phases = started(plan)
    ledger.append("setting", key=HOLD_KEY, value="held")
    fired = ctrl_c_at(aws, "application-autoscaling.RegisterScalableTarget")  # arming's first create; the release next
    fresh: list[str] = []

    def reconnect() -> OperatorAws:
        fresh.append("asked")
        return aws

    release = PendingRelease.of(plan, hold="held")  # what deploy() reads from the ledger
    with pytest.raises(KeyboardInterrupt):
        smoke_and_arm(aws, ledger, phases, plan, reconnect=reconnect, release=release)
    assert fired == ["RegisterScalableTarget"] and fresh == []
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs] == [
        ("smoke", "started"),
        ("scaling-armed", "started"),
        ("smoke", "failed"),
    ]
    err = evs[-1]["error"]
    assert err["code"] == "interrupted" and "may still be in place: releasing it failed" in err["fix"], err
    assert ledger.replay().settings[HOLD_KEY] == "release-failed"


def test_a_ctrl_c_before_the_smoke_says_a_pending_release_may_leave_the_copy_held(gpubox_home):
    """A deploy that carries a release (a killed start's hold, which the ledger records) and finds its endpoint live
    bills from its first phase: a Ctrl-C in any phase before the smoke says the hold may still be in place too, and a
    failure there says it as well. A deploy with no hold recorded says nothing of one: its own hold through the idle
    tail (fix 6) is pending only once sent (round 1, review I2)."""
    from gpubox.targets.sagemaker.apply import deploy_phases

    plan = deploy_plan(scaling=False)
    for r in plan["requests"]:
        if r["kind"] == "endpoint":
            r["action"] = "none"
    held_plan = {**plan, "requests": [*plan["requests"], render.target_update("x", min_copies=0, step=render.RELEASE)]}
    for doc, says in ((held_plan, True), (plan, False)):
        path = state.events_path(DEP)
        path.unlink(missing_ok=True)
        release = PendingRelease.of(doc, hold="held" if says else None)  # what deploy() reads from the ledger
        phases = deploy_phases(doc, Emitter(DEP, path=path, json_out=False, echo=False), release=release)
        with pytest.raises(KeyboardInterrupt), phases.run("stage-weights"):
            raise KeyboardInterrupt
        stopped = read_events(path)[-1]["error"]["fix"]
        with pytest.raises(GpuboxError) as e, phases.run("bundle"):
            raise GpuboxError("ship", "upload", "the upload stopped", "retry gpubox deploy")
        assert ("the deploy ended before releasing it" in stopped) is says, stopped
        assert ("may still be in place" in e.value.fix) is says and BILLING_NOTE in e.value.fix, e.value.fix


def test_a_raised_floor_is_set_and_waited_for_before_the_smoke_calls_the_endpoint(gpubox_home):
    """I2 (controller ruling): a redeploy that raises the floor in place at 0 copies (demo to warm) sets MinCapacity
    and waits for the copy BEFORE the smoke, else the smoke meets 0 copies and fails zero-copies at once. Real
    session, no credentials: every call stops at signing, and a before-call hook records the order they were made in."""
    import dataclasses

    from tests.harness.helpers import live_of

    demo = render.deploy_requests(inputs(deployment=DEP))
    warm = render.deploy_requests(dataclasses.replace(inputs(deployment=DEP), min_copies=1, warm_s=None))
    plan = {**deploy_plan(), "requests": render.reconcile(warm, live_of(demo, copies=(0, 0))), "idle": "off"}
    aws = session()
    calls: list[str] = []
    aws.session.events.register("before-call", lambda **kw: calls.append(kw["model"].name))
    ledger, phases = started(plan)
    with pytest.raises(GpuboxError) as err:
        smoke_and_arm(aws, ledger, phases, plan, reconnect=None)
    assert calls[0] == "RegisterScalableTarget", calls  # the floor first
    assert not any(c.startswith("InvokeEndpoint") for c in calls)  # the floor failed: the smoke never ran
    # the floor's call failed (no credentials), so arming sends it again, and nothing claims a floor AWS doesn't have
    assert calls.count("RegisterScalableTarget") >= 2, calls
    settings = ledger.replay().settings
    assert "min_copies" not in settings and settings.get("arming") == "failed", settings
    assert "Always on" not in err.value.fix and "min copies 1" not in err.value.fix


def test_the_floor_is_waited_for_before_the_smoke():
    """I2, the wait: the smoke phase's order (apply.smoke_steps) raises the floor before the smoke, after an unchanged
    deploy's hold, and raise_floor's (floor_steps) sends each update, then waits for a raised floor's copies."""
    from gpubox.targets.sagemaker import apply
    from tests.unit.test_rolling_render import BLANK, serving

    first = {"requests": render.deploy_requests(inputs())}
    assert apply.smoke_steps(first) == ["floor", "smoke"]
    same = render.reconcile(render.deploy_requests(BLANK), serving(render.deploy_requests(BLANK)), wake=BLANK.wake)
    assert apply.smoke_steps({"requests": same}) == ["hold", "floor", "smoke"]
    alarm, floor = {"kind": "alarm"}, {"kind": "scalable-target", "wait_copies": 1}
    assert [step for step, _ in apply.floor_steps([alarm, floor])] == ["send", "send", "settle"]

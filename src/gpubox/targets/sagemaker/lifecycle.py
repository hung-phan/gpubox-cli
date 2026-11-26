"""`gpubox stop` and `gpubox start` for SageMaker (spec section 4, Idle), after consent only.

After any copy-count change the IC is Updating and refuses further updates until it's InService again (M0 (g)
and (h)), so every IC update waits for InService first. A call refused only because the IC or its scalable target is
busy (Application Auto Scaling may be changing it too) is retried with apply's one busy-retry. `stop` caps the
scalable target before it waits for anything; `start` checks that scale to zero is still armed before it adds a copy
(steps), then holds that copy for its smoke and releases it after (held_smoke, N5), or, once the smoke passed at a
floor of 0, at done plus the idle tail (human, 2026-10-17). M0 (h) measured stop at 159 s and start at 217 s.
It also plans stop, start, idle and down (plan_lifecycle, plan_down) and holds the idle tails.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, TypeGuard

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import config, instances, state
from gpubox.config import UserConfig
from gpubox.errors import GpuboxError
from gpubox.invoke.defaults import GENERIC_SMOKE
from gpubox.invoke.sagemaker import SMOKE_DEADLINE_S, WAKE_SPAN_S, Endpoint, plan_engine, smoke
from gpubox.ledger import HOLD_KEY, Ledger
from gpubox.phases import (
    BILLING_NOTE,
    Phases,
    Ticker,
    armed_note,
    emit_state,
    from_client_error,
    held_note,
    hourly,
    noted,
)
from gpubox.targets.aws_session import CREDENTIALS_FIX, NO_CREDENTIALS, scrub
from gpubox.targets.base import PlanContext, TargetPlan
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.sagemaker import (
    names_lint,
    render,
)
from gpubox.targets.sagemaker.apply import (
    failure_text,
    held_error,
    idle_from_at,
    mark_released,
    not_armed_error,
    put_idle_from,
    put_window,
    release_hold,
    smoke_progress,
    tail_held,
    unheld_warning,
    window_of,
)
from gpubox.targets.sagemaker.aws import (
    connect_operator,
    role_error,
)
from gpubox.targets.sagemaker.resources import describe
from gpubox.targets.sagemaker.wake import copy_counts
from gpubox.targets.sagemaker.writer import POLL_S, LedgeredWriter, call, retry_busy
from gpubox.targets.smoke import smoke_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.events import PhaseDetail
    from gpubox.targets.sagemaker.aws import OperatorAws

from gpubox.targets.sagemaker.update import MEASURED_ON

# start may wait for a new instance: 6.1 min on CPU (M0 (b)), 27 min for a g6 endpoint (M0 (e)); interfaces 5.9
DEADLINE_S = {"stop": 900, "start": 3600}
# The fixes fit a stop or start that went wrong (a deploy's "another instance type" doesn't); the billing note follows.
IC_FIX = "gpubox status and gpubox logs show why; if it stays failed, run gpubox down"
WAIT_FIX = "gpubox status shows where it is; run the command again once it has settled, or gpubox down"
UNARMED_FIX = "run gpubox deploy to arm it again, then gpubox start; or gpubox down"
NOT_AGAIN = ("ic-failed", "scaling-not-armed", "not-deployed")  # running the command again meets the same refusal
# N5: start holds the copy it woke (min copies 1) while its smoke waits, so the smoke has the startup deadline (the
# hold keeps the copy, so no scale-in window caps it: O3, N6), and releases the hold after it, whatever the outcome.
RELEASE_MARGIN_S = 180  # the hold's own call, retried while Application Auto Scaling is busy
NOTHING_BILLS = {
    "code": "nothing-bills",
    "message": "no endpoint or inference component is left, so nothing bills; the log groups listed are only ones "
    "SageMaker may have made again after the delete (late log delivery)",
}
AGAIN = ("no-credentials", "aws-unreachable", "waking")  # and AGAIN_PREFIXES
AGAIN_PREFIXES = ("Throttling", "ExpiredToken", "RequestExpired")  # AWS codes for a busy API or a session that ended


def start_fix(e: GpuboxError, dep: str) -> str:
    """What actually helps after start's smoke failed (N5, pure). `gpubox start` again only where it works: a
    session or the network that went, or a copy that was still waking. The app's own failure needs the app changed,
    which a deploy ships (a changed app replaces the copy). A load still going at the startup deadline can't finish
    in any smoke: start again would wait the same 30 min."""
    again = f"run `gpubox start -d {dep}` again"
    if e.code == "load-failed":
        return e.fix  # fix the app or the model, then deploy again
    if e.code == "model-loading":
        return (
            "the model was still loading when the smoke's 30 min ran out, so starting again won't help: make load() "
            f"finish sooner (gpubox logs shows what it does), then run `gpubox down -d {dep}`, then `gpubox deploy`"
        )
    if e.code == "timeout":
        return (
            "the app didn't answer the smoke within 70 s on any try: make predict() answer sooner, then run "
            f"`gpubox deploy -d {dep}` (a changed app replaces the copy)"
        )
    if e.code in AGAIN or e.code.startswith(AGAIN_PREFIXES):
        return f"{e.fix}; then {again}"
    return f"{e.fix}; fix the app, then run `gpubox deploy -d {dep}` (a changed app replaces the copy)"


def start_billing(err: GpuboxError, price) -> GpuboxError:
    """start's smoke failed: the endpoint bills, at the rate, and `gpubox down` removes it (its fix says when another
    start helps)."""
    if BILLING_NOTE not in err.fix:
        err.fix = (
            f"{err.fix}. {BILLING_NOTE} at {hourly(price)} while a copy or its instance is up; `gpubox down` removes it"
        )
    return err


def hold_error(e: ClientError | BotoCoreError, dep: str) -> GpuboxError:
    """The hold's own call failed (N5): the copy is up and scale to zero armed, so another start can hold it."""
    if isinstance(e, ClientError):
        err = from_client_error("smoke", e)
        first = (
            "check the gpubox role's rights (gpubox bootstrap status)" if err.code.startswith("AccessDenied") else ""
        )
    else:
        code, first = ("no-credentials", CREDENTIALS_FIX) if isinstance(e, NO_CREDENTIALS) else ("aws-unreachable", "")
        err = GpuboxError("preflight", code, f"{type(e).__name__}: {scrub(str(e))}", "")
    err.cause = f"start couldn't hold its copy for the smoke: {err.cause}"
    err.fix = f"{first + '; then ' if first else ''}run `gpubox start -d {dep}` again"
    return err


def rewindow(sessions, ledger: Ledger, plan: dict, first_until: str | None) -> str | None:
    """N-3: once start's smoke passed, the warm window again, counted from now, as a deploy's counts from its smoke
    (the first window, put before the cap, covered the wait and the smoke). N-2: with each session in turn, as the
    hold's release is (the apply's, then a fresh one where gpubox can make one), so a session that failed during a
    long load still gets it set. Returns the window's end; None without a window. When every session fails, the
    error says scale to zero is armed and when the first window (`first_until`) still ends the copy."""
    reqs = window_of(plan)
    if not reqs:
        return None
    why = "no session to put it with"
    for get in sessions:
        try:
            return put_window(get(), ledger, reqs, plan.get("warm_s"))
        except (GpuboxError, ClientError, BotoCoreError) as e:
            why = failure_text(e, "smoke")
    raise not_armed_error(plan["deployment"], why, plan["price_per_hour"], window_only=True, until=first_until)


def held_smoke(
    aws, ledger: Ledger, phases: Phases, plan: dict, *, reconnect=None, first_until: str | None = None
) -> list[dict]:
    """N5: start holds the copy it woke (min copies 1) for its smoke, then releases it (min copies 0), whatever the
    outcome, so target tracking can't take the copy while its model loads, and scale to zero is armed after exactly
    as before. The hold is recorded before its call (`scale_hold=held`) and the release after (`released`): a start
    killed in between leaves the record, and the next start or stop (whose cap sets min copies 0), down (which
    deregisters the target), a deploy (render.reconcile), status and the dead apply's event all see it. The smoke
    starts once the hold is in place (R4), with the startup deadline. The release tries the apply's session, then a
    fresh one where gpubox can make one (after a Ctrl-C, SIGTERM or SIGHUP, the apply's only). The smoke's one failed
    event carries the fix for its outcome (start_fix), then what still bills and whether the hold was released. Once
    released, the warm window is put again from now (rewindow, with the same sessions); `first_until` is when the
    first one ends. Human, 2026-10-17: a start at a floor of 0 (render.tail_hold) whose smoke passed keeps the hold
    and puts its end at done plus the idle tail (render.release_at), so the copy it woke never scales to zero before
    the tail the card states; the end goes first before the hold too, past the smoke's deadline, so no earlier one
    drops min copies during the smoke and a killed start's hold still ends. A smoke that fails releases at once. Returns
    the result's warnings: idle-tail-not-held when no end could be put after the smoke (re-review concern 3)."""
    dep, n = plan["deployment"], render.ResourceNames.of(plan["deployment"], plan.get("slot"))
    hold, release = render.step_of(plan["requests"], render.HOLD), render.step_of(plan["requests"], render.RELEASE)
    at = render.step_of(plan["requests"], render.RELEASE_AT)
    sessions = [lambda: aws, *([reconnect] if reconnect is not None else [])]
    price = plan["price_per_hour"]

    ends: list[str] = []  # the hold's end once put (fix 6 review I2: a note says until then)

    def notes(released: bool, why: str | None = None) -> None:
        note = (
            armed_note(
                plan.get("idle_tail"),
                bounds=render.ScalingBounds.from_requests(plan["requests"]),
                per_instance=plan.get("per_instance", 1),
            )
            if released
            else held_note(dep, why, until=ends[-1] if ends else None)
        )
        phases.on_failure = lambda err: noted(start_billing(err, price), note)
        phases.on_stop = phases.on_failure

    # a floor-0 start's early_hold already holds the copy (steps), so a failure before held_smoke's own call releases it
    smoking, holding = False, holds_early(plan["requests"])
    notes(released=hold is None)  # from the hold on, a Ctrl-C or a bug says the hold may be in place
    with phases.run("smoke") as out:
        try:
            if hold is not None and release is not None:
                try:
                    if at is None:
                        ledger.append("setting", key=HOLD_KEY, value="held")  # before the call: a kill leaves it
                    else:  # the end first, past the smoke's deadline (the end put once it passed replaces it), then
                        # the record, then the call (fix 6 review I1's order)
                        later = datetime.now(timezone.utc) + timedelta(seconds=SMOKE_DEADLINE_S + RELEASE_MARGIN_S)
                        ends.append(put_idle_from(aws, ledger, at, idle_from_at(plan, later)))
                        tail_held(ledger)
                    holding = True  # from its call on, the hold may be in place (a lost answer, a Ctrl-C)
                    retry_busy(lambda: call(aws, hold), deadline=time.monotonic() + RELEASE_MARGIN_S)
                except (ClientError, BotoCoreError) as e:
                    raise hold_error(e, dep) from e
            smoking = True  # once the hold is in place (its busy retry may have taken minutes: R4)
            out.update(
                smoke(
                    aws,
                    Endpoint(n.endpoint, n.ic, engine=plan_engine(plan)),
                    smoke_of(plan),
                    deadline_s=SMOKE_DEADLINE_S,
                    progress=smoke_progress(phases),
                )
            )
        except BaseException as e:  # whatever the outcome, Ctrl-C and a crash included, the hold is released
            if release is not None and holding:
                # After a Ctrl-C only the apply's session: the process is stopping, so no fresh AssumeRole
                why = release_hold(sessions if isinstance(e, Exception) else sessions[:1], ledger, release)
                notes(released=why is None, why=why)
            elif release is not None:  # its end couldn't be put, so the hold was never sent: nothing to release
                notes(released=True)
            if smoking and isinstance(e, GpuboxError):
                e.fix = start_fix(e, dep)
            raise
        held_until, unheld = (
            tail_end(sessions, ledger, plan, at) if release is not None and at is not None else (None, None)
        )
        if held_until is not None:
            out["idle_from"] = held_until
        elif release is not None and (why := release_hold(sessions, ledger, release)) is not None:
            phases.on_failure = None  # held_error says what bills
            raise held_error(dep, why, price, after="the smoke passed", until=ends[-1] if ends else None)
        out["held"] = release is not None
        notes(released=True)  # the hold is gone: a Ctrl-C or a bug from here on says scale to zero is armed
        try:
            until = rewindow(sessions, ledger, plan, first_until)
        except GpuboxError:
            phases.on_failure = None  # its error says what bills, that scale to zero is armed, and when it ends
            raise
        if until is not None:
            out["warm_until"] = until
    # re-review concern 3: released at once since no end could be put, so the result warns, as a deploy's does
    return [unheld_warning(plan, unheld)] if held_until is None and unheld is not None else []


def tail_end(sessions, ledger: Ledger, plan: dict, at: dict) -> tuple[str | None, str]:
    """A start whose smoke passed: its hold's end at done plus the idle tail (human, 2026-10-17), with each session in
    turn, as the release is; the hold stays (`held-until`). Returns the end's time, and why none, when no session
    could put it (held_smoke then releases at once, as before, and warns)."""
    why = "no session to put it with"
    for get in sessions:
        try:
            until = put_idle_from(get(), ledger, at, idle_from_at(plan, datetime.now(timezone.utc)))
        except (GpuboxError, ClientError, BotoCoreError) as e:
            why = failure_text(e)
            continue
        tail_held(ledger)  # recorded before the hold already: no second record
        return until, why
    return None, why


def settled(
    d: dict | None, copies: int | None = None, *, converged: bool = False, at_least: bool = False, asked: bool = False
) -> TypeGuard[dict]:
    """Whether a DescribeInferenceComponent answer is settled: InService, with `copies` current copies when given
    (pure, T0-tested). A missing IC is preflight/not-deployed; a Failed one capacity/ic-failed, its AWS reason
    scrubbed (causes reach events, spec 6). `converged`: no copy is draining (a traffic stop's wait), and copies asked
    for settle at any status, for late_wake's check: a stop's own drain never asks for one, so only a late wake does,
    and the undo then waits for its copy under UNDO_DEADLINE_S (a copy starting from 0 instances can take most of the
    stop's 900 s), never as a stop timeout (R1). `at_least`: `copies` is a floor, for a waking hold's wait (a wake step
    or target tracking may take the IC above the hold's Min meanwhile); a scale-down or stop wait matches exactly.
    `asked`: start asked for the copies itself, so a desired count of 0 means something took them back (copies-taken)."""
    if d is None:
        raise GpuboxError("preflight", "not-deployed", "the inference component is gone", "run gpubox deploy")
    if d["InferenceComponentStatus"] == "Failed":
        reason = scrub(d.get("FailureReason", "")) or "no reason given"
        raise GpuboxError("capacity", "ic-failed", f"the inference component failed: {reason}", IC_FIX)
    current, desired = copy_counts(d)
    if asked and copies and desired == 0:
        raise GpuboxError(
            "capacity",
            "copies-taken",
            "something set the copies back to 0 while start waited for its copy (a scale-in or a scheduled action)",
            WAIT_FIX,
        )
    if converged and desired > 0:
        return True
    return (
        d["InferenceComponentStatus"] == "InService"
        and (copies is None or (current >= copies if at_least else current == copies))
        and (not converged or current == 0)
    )


def late_wake(plan: dict, d: dict | None) -> bool:
    """Whether a wake got in around a stop's cap write (pure): a traffic-wake deployment whose IC, read after the wake
    span, has copies asked for although the stop capped the target at 0. Nothing else can have asked."""
    return plan.get("wake") == "traffic" and d is not None and copy_counts(d)[1] > 0


# billing() follows it with the rate and "run `gpubox stop` again, or `gpubox down`"
LATE_WAKE_FIX = "a call woke the deployment just as the stop capped it, and gpubox couldn't set that copy back to 0"
LATE_WAKE_UNDONE = "a call woke the deployment just as the stop capped it; gpubox set that copy back to 0"
LATE_WAKE = "late-wake"  # the undo's phase, within stop (events.FLOWS), as rollback-ic is within the smoke
# The undo waits for a copy that may be starting from 0 instances (14.7 min on a GPU, M0 (j)): a start's deadline from
# its own start, not what is left of the stop's.
UNDO_DEADLINE_S = DEADLINE_S["start"]


def final_copies(plan: dict, want: int) -> int | None:
    """The copy count a command's last settle waits for (pure): none for a traffic stop, so a wake landing during that
    settle (the IC Updating with a copy) still settles and meets late_wake's check, instead of timing out. A start's is
    one copy, a floor (run's `at_least`): the IC is InService only once every copy asked for is up, and a scale-in
    before the k-th loads would never match k (final review M1); its hold then asks for k again. A stop's is exact."""
    if plan["command"] == "start":
        return min(want, 1)
    return None if plan["command"] == "stop" and plan.get("wake") == "traffic" else want


def undo_failure(e: Exception) -> GpuboxError:
    """Any failure of the undo as a stop that left a billing copy: LATE_WAKE_FIX is its fix, except for a failed or
    gone IC (NOT_AGAIN codes: stopping again meets the same refusal), which keep their own fix."""
    if isinstance(e, GpuboxError):
        fix = e.fix if e.code in {"ic-failed", "not-deployed"} else LATE_WAKE_FIX
        return GpuboxError(e.cls, e.code, f"{e.cause} (undoing a late wake)", fix)
    return GpuboxError("capacity", "late-wake", f"{scrub(str(e))} (undoing a late wake)", LATE_WAKE_FIX)


def undo_late_wake(aws, ic: str, phases: Phases, progress: Callable[[str], None] | None = None) -> None:
    """Set a late wake's copy back to 0 (the IC refuses updates while Updating, so update_ic waits for InService
    first), and wait for it to settle there, for UNDO_DEADLINE_S from now. Reported on every output, not only a TTY's
    progress lines (R3): its LATE_WAKE phase's `started` event before the wait, `succeeded` with the seconds once the
    copy is back to 0. A failure adds no event of its own: it is raised (undo_failure) into stop's phase, whose one
    `failed` event says it, as rollback-ic's failure is the smoke's."""
    t0 = time.monotonic()
    deadline = t0 + UNDO_DEADLINE_S
    phases.emit.emit(LATE_WAKE, "started", {})
    req = {
        "name": ic,
        "request": {"InferenceComponentName": ic, "DesiredRuntimeConfig": {"CopyCount": 0}},
        "api": "sagemaker:UpdateInferenceComponentRuntimeConfig",
        "kind": "inference-component",
        "action": "update",
    }
    try:
        update_ic(aws, req, deadline, progress)
        settle(aws, ic, deadline, copies=0, progress=progress)
    except (GpuboxError, ClientError, BotoCoreError) as e:
        raise undo_failure(e) from e
    detail: PhaseDetail = {"seconds": round(time.monotonic() - t0, 1), "copies": 0}
    phases.emit.emit(LATE_WAKE, "succeeded", detail)


def settle(
    aws,
    ic: str,
    deadline: float,
    *,
    copies: int | None = None,
    converged: bool = False,
    at_least: bool = False,
    asked: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Describe the IC every POLL_S until it's `settled`, and return that Describe. Passing `deadline` (a
    time.monotonic() value) is a capacity timeout. `progress` gets a line every 2 minutes of waiting."""
    tick = Ticker()
    while True:
        d = describe(aws, "inference-component", ic)
        if settled(d, copies, converged=converged, at_least=at_least, asked=asked):
            return d
        if time.monotonic() > deadline:
            goal = "settle" if copies is None or at_least else f"reach {copies} {'copy' if copies == 1 else 'copies'}"
            raise GpuboxError("capacity", "timeout", f"the inference component didn't {goal} in time", WAIT_FIX)
        if progress is not None and tick():
            current, desired = copy_counts(d or {})
            progress(f"{(d or {}).get('InferenceComponentStatus')}, {current} of {desired} copies")
        time.sleep(POLL_S)


def update_ic(aws, req: dict, deadline: float, progress: Callable[[str], None] | None = None) -> None:
    """UpdateInferenceComponentRuntimeConfig once the IC is InService, retried while the IC or Application Auto
    Scaling's own update is in progress (writer.retry_busy: each retry waits for InService again). Skipped when the IC
    already has that copy count: capping the target at 0 may have scaled it in already."""
    want = req["request"]["DesiredRuntimeConfig"]["CopyCount"]

    def attempt() -> None:
        if copy_counts(settle(aws, req["name"], deadline, progress=progress)) != (want, want):
            call(aws, req)

    retry_busy(attempt, deadline=deadline)


def check_armed(aws, dep: str, slot: int | None = None) -> None:
    """Before start adds a copy: its scalable target and target tracking still exist (read calls), since the ledger
    can't see a policy removed by hand, and a copy with nothing to release it would bill until gpubox down."""
    n = render.ResourceNames.of(dep, slot)
    if describe(aws, "scalable-target", n.resource_id) is None or describe(aws, "scaling-policy", n.tt_policy) is None:
        raise GpuboxError(
            "preflight",
            "scaling-not-armed",
            "scale to zero isn't armed any more (the scalable target or its target tracking is gone), so a copy "
            "would bill with nothing to release it",
            UNARMED_FIX,
        )


def steps(plan: dict) -> list[tuple[str, dict]]:
    """run's order (pure, T0-tested). `stop` caps the scalable target first, before anything waits, so nothing adds
    a copy while it drains, and a wake in progress (a GPU wake from 0 instances took 14.7 min, M0 (j)) can't eat its
    15 min deadline before anything is written; then it sets 0 copies and deletes the warm window. `start` waits for
    InService, reads that scale to zero is still armed, removes a legacy wake path (G11) or an old window it has none
    for (I-2), puts a first window before it lifts the cap (M-3: max copies is never 1 without one), then asks for the
    copy (M0 (h)'s order, plus design 3.6). That first window covers the wait and the smoke; the window is put again
    once the smoke passed, counted from then, as a deploy's is (N-3: rewindow, in held_smoke). Its hold and release
    run around the smoke (held_smoke); at a floor of 0 the hold also goes before the copy ("hold", early_hold)."""
    reqs = plan["requests"]
    cap = [("cap", r) for r in reqs if r["kind"] == "scalable-target" and not r.get("step")]
    copies = [("copies", r) for r in reqs if r["kind"] == "inference-component"]
    deletes = [("delete", r) for r in reqs if r["action"] == "delete"]
    window = window_of(plan)
    if plan["command"] == "stop":
        return [*cap, *copies, *deletes, ("wait", {"at_least": False, "asked": False})]  # 0 copies, exactly
    first = [("window", {"requests": window, "first": True})] if window else []
    hold = render.step_of(reqs, render.HOLD)
    # T2 2026-10-25: at a floor of 0 the copy is held before it's asked for, as a deploy's waking hold is: a scale-in
    # alarm still in ALARM from the last idle tail took it back while it loaded at min copies 0
    early = [("hold", hold)] if hold is not None and holds_early(reqs) else []
    # the last wait settles at one copy or more: InService with no scale-in still waits for all k (final review M1)
    wait = ("wait", {"at_least": True, "asked": True})
    return [("settle", {}), ("armed", {}), *deletes, *first, *cap, *early, *copies, wait]


def holds_early(reqs: list[dict]) -> bool:
    """A start at a floor of 0 (it has a release-at step) holds its copy before it asks for it (steps, early_hold)."""
    return render.step_of(reqs, render.HOLD) is not None and render.step_of(reqs, render.RELEASE_AT) is not None


def first_window_from(deadline: float, *, wall: datetime, mono: float) -> datetime:
    """When start's first window (put before the cap) counts from (pure): its deadline (a time.monotonic() value),
    the latest the copy can be up, as a wall-clock time, so it never ends a copy that is still waking (a GPU wake from
    0 instances took 14.7 min, M0 (j)); `wall` once the deadline has passed. The window put once the copy is up
    replaces it."""
    return wall + timedelta(seconds=max(0.0, deadline - mono))


def running_copies(plan: dict) -> int:
    """The copies the plan's IC update asks for (pure): 0 for a stop; a start's `max(1, min copies)`, so a warm
    deployment's start waits for the copy its floor keeps, not the constant 1."""
    ic = next(
        (r for r in plan.get("requests", []) if r["api"] == "sagemaker:UpdateInferenceComponentRuntimeConfig"), None
    )
    if ic is None:  # a plan with no IC update (a library caller's): a stop's 0, a start's one copy
        return 0 if plan["command"] == "stop" else 1
    return ic["request"]["DesiredRuntimeConfig"]["CopyCount"]


def outcome(plan: dict, seconds: float, *, late_wake_undone: bool = False, warnings: list[dict] | None = None) -> dict:
    """The result (pure). A stop's says when the instance goes: managed instance scaling releases it a measured
    while after 0 copies (M0 (b) on CPU, (j) on GPU: about 12.7 min), and that's when billing stops; and, with
    `late_wake_undone`, that a call's wake got in as it capped the target and was set back to 0 (R3). `warnings`: a
    start's (held_smoke: its copy not held through the idle tail)."""
    tail = plan.get("idle_tail", "unknown")
    out = {
        "command": plan["command"],
        "deployment": plan["deployment"],
        "copies": running_copies(plan),
        "seconds": seconds,
        "idle_tail": tail,
        **({"idle": plan["idle"]} if "idle" in plan else {}),
    }
    if plan["command"] == "stop" and isinstance(tail, dict):
        out["instance_release_s"] = tail["to_zero_instances_s"] - tail["to_zero_copies_s"]
    if late_wake_undone:
        out["late_wake_undone"] = True
    if warnings:
        out["warnings"] = warnings
    return out


def billing(err: GpuboxError, price, command: str) -> GpuboxError:
    """A stop or start that fails leaves the endpoint up: its fix says so, with the rate, and names gpubox down
    (Global Constraints, billing after a failure). Running the command again is named only where it can work."""
    if BILLING_NOTE not in err.fix:
        again = "" if err.code in NOT_AGAIN else f"run `gpubox {command}` again, or "
        err.fix = (
            f"{err.fix}. {BILLING_NOTE} at {hourly(price)} while a copy or its instance is up: {again}`gpubox down`"
        )
    return err


def early_hold(aws, ledger: Ledger, plan: dict, hold: dict, deadline: float) -> None:
    """A floor-0 start's hold before it asks for its copy (steps): its end first, past the wait and the smoke, then
    the record, then the call, held_smoke's order; held_smoke sends it again around the smoke."""
    at = render.step_of(plan["requests"], render.RELEASE_AT) or {}
    later = first_window_from(deadline, wall=datetime.now(timezone.utc), mono=time.monotonic())
    put_idle_from(aws, ledger, at, idle_from_at(plan, later + timedelta(seconds=SMOKE_DEADLINE_S + RELEASE_MARGIN_S)))
    tail_held(ledger)
    retry_busy(lambda: call(aws, hold), deadline=deadline)


def run(plan: dict, emit, *, aws: OperatorAws, reconnect=None) -> dict:
    """stop or start, as steps() orders them; start then holds its copy for the smoke and releases it (held_smoke).
    `reconnect` makes a fresh operator session for the release when the apply's is gone (lifecycle.fresh_session)."""
    dep, command = plan["deployment"], plan["command"]
    ledger = Ledger(state.ledger_path(dep))
    LedgeredWriter(aws, ledger).record_plan(plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    phases, t0 = Phases(emit), time.monotonic()
    phases.on_failure = lambda err: billing(err, plan["price_per_hour"], command)

    def run_slot(sub: dict) -> tuple[bool, list[dict]]:
        """One IC's stop or start (run): whether a late wake was undone, and the start's warnings."""
        n, want = render.ResourceNames.of(dep, sub.get("slot")), running_copies(sub)
        t0 = time.monotonic()
        deadline = t0 + DEADLINE_S[command]

        def progress(line: str) -> None:
            phases.progress(command, f"{line}, {(time.monotonic() - t0) / 60:.0f} min")

        capped_at, undone, held = t0, False, False
        with phases.run(command) as out:
            try:
                for step, r in steps(sub):
                    if step == "settle":  # an IC that is changing refuses updates (M0 (g))
                        settle(aws, n.ic, deadline, progress=progress)
                    elif step == "armed":
                        check_armed(aws, dep, sub.get("slot"))
                    elif step == "cap":
                        retry_busy(lambda r=r: call(aws, r), deadline=deadline)
                        mark_released(ledger)  # min copies 0: a hold a killed start left is gone (N5)
                        capped_at = time.monotonic()
                    elif step == "hold":
                        held = True  # from its call on, the hold may be in place (a lost answer, a Ctrl-C)
                        early_hold(aws, ledger, sub, r, deadline)
                    elif step == "copies":
                        update_ic(aws, r, deadline, progress)
                    elif step == "delete":  # stop's window, or a legacy wake path a start removes (G11)
                        LedgeredWriter(aws, ledger).delete(r)
                    elif step == "window":  # before the cap: it outlasts the wait and the smoke (first_window_from)
                        begin = first_window_from(deadline, wall=datetime.now(timezone.utc), mono=time.monotonic())
                        first_until = put_window(
                            aws, ledger, r["requests"], sub.get("warm_s"), now=begin, deadline=deadline
                        )
                        if first_until is not None:
                            out["warm_until"] = first_until  # the window in force until the smoke passes (rewindow)
                    else:
                        last = final_copies(sub, want)
                        settle(
                            aws,
                            n.ic,
                            deadline,
                            copies=last,
                            converged=last is None,
                            **r,
                            progress=progress,
                        )
            except BaseException as e:  # no copy came up: the early hold goes at once, as a failed smoke's does
                if held:
                    sessions = [
                        lambda: aws,
                        *([reconnect] if reconnect is not None and isinstance(e, Exception) else []),
                    ]
                    release_hold(sessions, ledger, render.step_of(sub["requests"], render.RELEASE) or {})
                raise
            if command == "stop" and sub.get("wake") == "traffic":
                # A call's wake read the cap before this stop's write and may still be in flight: it lands within
                # WAKE_SPAN_S of its read (WAKE), so after that span the IC says whether one got in. Only this race pays
                # the wait; the undo has its own deadline.
                time.sleep(max(0.0, WAKE_SPAN_S - (time.monotonic() - capped_at)))
                if late_wake(sub, describe(aws, "inference-component", n.ic)):
                    progress("a call woke the deployment as it was capped: setting its copy back to 0")
                    undo_late_wake(aws, n.ic, phases, progress)
                    undone = True
            out.update(seconds=round(time.monotonic() - t0, 1), copies=want)
        warnings = []
        if command == "start":
            warnings = held_smoke(aws, ledger, phases, sub, reconnect=reconnect, first_until=out.get("warm_until"))
        return undone, warnings

    undone, warnings = False, []
    # part D: each [models] slot's IC in turn, as a plan of its own (render.slot_plan)
    for s in render.live_slots(dep, [(r["kind"], r["name"]) for r in plan["requests"]]):
        late, warned = run_slot(plan if s is None else render.slot_plan(plan, s))
        undone, warnings = undone or late, warnings + warned
    new = "scaled-to-zero" if command == "stop" else "serving"
    state.update_deployment(dep, state=new)
    emit_state(emit, dep, new)
    return outcome(plan, round(time.monotonic() - t0, 1), late_wake_undone=undone, warnings=warnings)


# How long SageMaker takes to drop an idle copy, then to release its instance (billing stops with the instance).
# Each figure is the measurement rounded UP to a 5-minute mark, never the raw run (human, 2026-11-23): one run on
# one instance type does not justify a figure to the second, 5, 10, 15, 20 and 30 minutes are what a person
# thinks in, and rounding up keeps the card from promising that billing stops sooner than it does. Both
# accelerators measured inside the same marks, so both carry the same pair; each keeps its own run below, and a
# later measurement on another type can part them again. The runs are in docs/spikes/m0/.
IDLE_TAIL_CPU = {"to_zero_copies_s": 900, "to_zero_instances_s": 1800}  # M0 (b) on ml.c6i.xlarge: 883 s, 1644 s


IDLE_TAIL_GPU = {"to_zero_copies_s": 900, "to_zero_instances_s": 1800}  # M0 (j) on ml.g6.xlarge: 762.1 s, 1522.6 s


# Run 4 (2026-10-23): the idle alarm reached ALARM 178 s after its 15 periods, and its policy set 0 copies 19 s
# after the floor dropped, so 197 s. Rounded up to the 5-minute mark, like every tail above, so an explicit
# idle_after (always whole minutes) plus this lag stays on a mark too, and it is never shorter than measured.
# T2-I measures it at k = 1. (Task 0's FILL alarm going OK 145 s after zero is the wake side, not this lag.)
IDLE_ALARM_LAG_S = 300


def idle_tail_for(instance_type: str | None, idle_after_s: int | None = None, per_instance: int = 1) -> dict | str:
    """The idle tail for an allowlisted instance type: how long an idle copy, then its instance, takes to go (billing
    stops with the instance). Measured on MEASURED_ON's types; any other carries a `basis` saying it is an estimate.
    With `idle_after_s` the copy goes that long plus IDLE_ALARM_LAG_S after its last call, then the measured instance
    release. "unknown" without a type.

    `per_instance` is the plan's k. Above 1 the deploy renders the idle pair with render.IDLE_PERIODS_DEFAULT periods
    (render.idle_periods), and that alarm, not target tracking, is what releases the copy — so the tail is the same
    shape as an explicit idle_after's. Without it this returned the k = 1 target-tracking measurement and the card
    promised billing stopped sooner than it does (audit 2026-11-17)."""
    if instance_type not in instances.load():
        return "unknown"
    idle_after_s = idle_after_s or (render.IDLE_PERIODS_DEFAULT * 60 if per_instance > 1 else None)
    acc = "cpu" if instances.load()[instance_type].gpu is None else "gpu"
    tail = IDLE_TAIL_CPU if acc == "cpu" else IDLE_TAIL_GPU
    if idle_after_s is None:
        return (
            tail
            if instance_type == MEASURED_ON[acc]
            else {**tail, "basis": f"estimate, carried over from {MEASURED_ON[acc]}"}
        )
    release = tail["to_zero_instances_s"] - tail["to_zero_copies_s"]
    copies = idle_after_s + IDLE_ALARM_LAG_S
    return {
        "to_zero_copies_s": copies,
        "to_zero_instances_s": copies + release,
        "basis": f"estimate: idle_after plus about {IDLE_ALARM_LAG_S} s, then the measured instance release",
    }


def fresh_session(plan: dict, approval):
    """N1: how a failed smoke (or start's release of its hold) gets a new operator session to arm scale to zero with,
    when the apply's own is gone (it ran out, or the network dropped). It is the same session for the same approved
    plan (connect_operator: its name, tags and session policy), handed out only by SageMakerTarget.apply once
    approve_operator's checks passed."""
    user = UserConfig.load()

    def again():
        try:
            return connect_operator(user, plan, approval)
        except (ClientError, BotoCoreError) as e:
            raise role_error(e) from e

    return again


def plan_down(ctx: PlanContext) -> TargetPlan:
    """From the ledger alone, so `down --plan` works without credentials. The account and region come from the
    ledger header, and the apply pins them. Every request must name exactly this deployment's resources (names_lint):
    a planted or corrupted ledger can't turn one `down` into deletes of another deployment's."""
    from gpubox.targets.sagemaker.teardown import down_requests

    dep = ctx.app.deployment
    st = DeployedRecord(dep).ledger()
    h = st.header or {}  # ledger() refused a ledger with none
    last = state.last_plan(dep) or {}
    reqs = down_requests(st, dep, purge=ctx.app.purge)
    names_lint.check(reqs, dep, account=h["account"], region=h["region"])
    # No live endpoint or inference component (a down that finished, or a deploy that never made one): no instance
    # bills, so the card must not say the teardown "stops" the last plan's rate
    bills = bool({r.resource_kind for r in st.live()} & {"endpoint", "inference-component"})
    return TargetPlan(
        target_fields={"account": h["account"], "region": h["region"]},
        requests=reqs,
        instance_type=last.get("instance_type") if bills else None,
        price_per_hour=last.get("price_per_hour", "unknown") if bills else "unknown",
        idle_tail="unknown",
        warnings=[] if bills else [NOTHING_BILLS],
    )


def plan_lifecycle(ctx: PlanContext) -> TargetPlan:
    """From the index and the ledger alone (no AWS call, like plan_down). A deployment that `down` removed, or that a
    `down` left half deleted, is refused: only gpubox deploy or gpubox down applies to it."""
    dep = ctx.app.deployment
    indexed = (state.get_deployment(dep) or {}).get("state")
    if indexed == "deleted":
        raise GpuboxError(
            "preflight", "not-deployed", f"{dep} was taken down (gpubox down)", "deploy it again first (gpubox deploy)"
        )
    if indexed == "down-incomplete":
        raise GpuboxError(
            "preflight",
            "down-incomplete",
            f"{dep}'s last gpubox down didn't finish, so part of it may be deleted already",
            "run gpubox down again to finish the teardown; it resumes from the ledger",
        )
    record = DeployedRecord(dep)
    st = record.ledger()
    view = LedgerView(st)
    live = {(r.resource_kind, r.name) for r in st.live()}
    slots = render.live_slots(dep, live)  # part D: each [models] slot's IC, else [None]
    if not any(("inference-component", render.ResourceNames.of(dep, s).ic) in live for s in slots):
        raise GpuboxError("preflight", "not-deployed", f"{dep} has no inference component", "run gpubox deploy")
    from gpubox.targets.sagemaker.wake import scaling_armed

    made = {(r.resource_kind, r.name) for r in st.live() if r.status == "created"}
    armed = all(scaling_armed(st, dep, s) for s in slots)  # target tracking releases an idle copy
    if ctx.command == "start" and not armed:  # one copy would bill with nothing to scale it back to zero
        raise GpuboxError(
            "preflight",
            "scaling-not-armed",
            f"{dep}'s scale to zero isn't armed (its deploy stopped before scaling-armed)",
            "run gpubox deploy to finish it, or gpubox down",
        )
    start = ctx.command == "start"
    min_copies = view.bounds()[0]
    if start and ctx.app.hold_s is not None:  # start --hold (Task 4): config's [scale] hold rules, for the deployed app
        if all(view.bounds(s)[0] >= 1 for s in slots):  # F2: a slot at 0 still has a copy to hold
            raise GpuboxError(
                "preflight",
                "hold-on-warm",
                f"{dep} keeps {min_copies} copies warm already",
                "run gpubox start without --hold, or gpubox idle on first",
            )
        if ctx.app.warm_s is not None and ctx.app.hold_s > ctx.app.warm_s:
            raise GpuboxError(
                "preflight",
                "hold-over-window",
                "the hold is longer than the warm window, whose end scales the copy in",
                f"use --hold {config.format_warm(ctx.app.warm_s)} or less, or set "
                "warm_window in gpubox.toml and deploy",
            )
    # shortcut: a k change whose arming failed before its settings writes leaves the old k and bounds here for a start
    # before the next deploy (final review M5); upgrade when arming writes its settings before the risky puts
    per = view.per_instance
    reqs = []
    for s in slots:
        n = render.ResourceNames.of(dep, s)
        # The window actions and the legacy wake path go by their exact names (a record under another name, a sibling
        # deployment's, is never touched), intents included: a call killed before its `created` may still have made
        # it.
        reqs += render.lifecycle_requests(
            dep,
            ctx.command,
            has_target=("scalable-target", n.resource_id) in made,
            min_copies=view.bounds(s)[0],
            max_copies=view.bounds(s)[1],
            warm_s=ctx.app.warm_s if start else None,
            window_made=[name for name in (n.warm_until, n.warm_until_2) if ("scheduled-action", name) in live],
            legacy=sorted(live & render.legacy_wake(dep, s)) if start and ctx.app.wake == "start" else [],
            idle_made=[n.idle_from] if ("scheduled-action", n.idle_from) in live else [],  # the hold's end
            per_instance=per,
            slot=s,
        )
    render.lint_names(reqs)  # updates carry no tags: the names-only lint
    render.validate(reqs)
    facts, h = record.facts(), st.header or {}  # ledger() refused a ledger with none
    return TargetPlan(
        target_fields={"account": h["account"], "region": h["region"]},
        requests=reqs,
        instance_type=facts.get("instance_type"),
        price_per_hour=facts.get("price_per_hour", "unknown"),
        # when the instance, and its billing, goes: after the deployed idle_after, if any
        idle_tail=idle_tail_for(facts.get("instance_type"), facts.get("idle_after_s"), per),
        idle_after_s=facts.get("idle_after_s"),
        hold_s=ctx.app.hold_s if start else None,  # only start --hold holds (Q3); deployed_config leaves it None
        wake=ctx.app.wake,
        warm_s=ctx.app.warm_s if start else None,  # only a start warms a copy up
        # start sends it. A stop sends nothing: it carries the recorded one forward for the next start, or the generic
        # one, and never reads the app dir, so an edit there can't make its approval plan-changed (M2).
        smoke=record.smoke() if start else facts.get("smoke", GENERIC_SMOKE),
        contract=facts.get("contract"),  # what /r/ serves after the stop or start: the deploy's, carried forward
        per_instance=per,
        models=list(facts.get("models") or []),
    )

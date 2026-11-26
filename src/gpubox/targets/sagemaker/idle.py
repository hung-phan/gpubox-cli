"""gpubox idle on|off (design Idle; interfaces 1): the deployed bounds and the warm window, changed through
Application Auto Scaling with no redeploy (perf design 2.3: a runtime change). Consent-gated, planned from the
ledger alone (no AWS call, like stop and start), and the apply reads the live cap first (review E-2)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.events import parse_ts
from gpubox.ledger import IDLE_FROM_KEY
from gpubox.targets.base import PlanContext, TargetPlan
from gpubox.targets.deployed import LedgerView
from gpubox.targets.sagemaker import render

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpubox.events import PhaseDetail
    from gpubox.targets.sagemaker.aws import OperatorAws

LIFECYCLE = ("deploy", "start", "stop")


def stopped(st) -> bool:
    """Whether the ledger's newest deploy, start or stop is a stop (pure): its cap is 0 copies until a start."""
    commands = [r.get("command") for r in (st.header, *st.plans) if r is not None and r.get("command") in LIFECYCLE]
    return bool(commands) and commands[-1] == "stop"


def capped_error(target_max: int | None, *, on: bool) -> GpuboxError | None:
    """The apply's refusal before any write (pure), from the live scalable target's MaxCapacity: 0 after a stop
    (made elsewhere, or since the plan) or once a warm window ended. An idle verb never lifts that cap."""
    verb = f"gpubox idle {'on' if on else 'off'}"
    if target_max is None:
        return GpuboxError("preflight", "not-deployed", "the scalable target is gone", "run gpubox deploy")
    if target_max == 0:
        return GpuboxError(
            "preflight",
            "stopped",
            "this deployment's cap is 0 copies (stopped, or its warm window ended)",
            f"run gpubox start first, then {verb}",
        )
    return None


def idle_requests(
    dep: str,
    *,
    on: bool,
    bounds: tuple[int, int],
    warm_s: int | None,
    window_made: Sequence[str],
    warm: bool = False,
    per_instance: int = 1,
    slot: int | None = None,
) -> list[dict]:
    """`idle on`: a fresh warm window, then min copies 0 under the deployed max. From an always-warm deployment
    (`warm`: its last idle verb or deploy set idle = off, so a copy serves), min copies stays 1 until `idle on` is done
    plus the idle tail, and the hold's end then sets it to 0 (render.release_at; human, 2026-10-17), so the copy never
    scales to zero before the tail the card states. `idle off`: the window's actions and the hold's end deleted first
    (`window_made`: their Min 0 would undo the approval at their time), then min copies at least 1 and max the
    deployed max, at least one instance's copies (`per_instance`; Application Auto Scaling refuses a Min over a
    smaller Max)."""
    rid, (lo, hi) = render.ResourceNames.of(dep, slot).resource_id, bounds
    k = per_instance
    if on:
        window = render.window_requests(dep, warm_s, slot)
        if warm:
            return [
                *window,
                render.target_update(rid, min_copies=k, max_copies=max(k, hi)),
                render.release_at(dep, 0, slot),
            ]
        return [*window, render.target_update(rid, min_copies=0, max_copies=max(k, hi))]
    return [
        *(render.delete_request("scheduled-action", name) for name in window_made),
        render.target_update(rid, min_copies=max(k, lo), max_copies=max(k, hi)),
    ]


def check_bounds(bounds: tuple[int, int], per_instance: int = 1) -> None:
    """A fixed count of 2 or more instances has no idle setting to change (pure): its floor is its count. A fixed
    instance is warm."""
    lo = bounds[0]
    if render.fixed(bounds, per_instance):
        raise GpuboxError(
            "preflight",
            "fixed-count",
            f"this deployment keeps a fixed {lo} copies",
            'change [scale] in gpubox.toml (preset = "auto" with min = 0 scales to zero) and deploy',
        )


def plan_idle(ctx: PlanContext, *, on: bool, facts: dict, armed: bool, st) -> TargetPlan:
    """`facts`: DeployedRecord.facts; `armed`: the scalable target and target tracking exist (wake.scaling_armed);
    `st`: the ledger (DeployedRecord.ledger). The wake and the window are the deployment's last approved ones
    (targets.last_window), never a constant (review E-18). Like a stop, it carries the deployed smoke and contract
    forward: plan.json then holds this plan, and DeployedRecord.facts reads them from it."""
    dep = ctx.app.deployment
    if not facts or not armed:
        raise GpuboxError(
            "preflight", "not-deployed", f"{dep} has no deployed scalable target", "run gpubox deploy first"
        )
    if stopped(st):
        raise GpuboxError(
            "preflight",
            "stopped",
            f"{dep} is stopped (its cap is 0 copies)",
            f"run gpubox start first, then gpubox idle {'on' if on else 'off'}",
        )
    from gpubox import instances, targets
    from gpubox.config import WARM_DEFAULT_S
    from gpubox.invoke.defaults import GENERIC_SMOKE
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for

    last = targets.last_window(dep)
    live = {(r.resource_kind, r.name) for r in st.live()}
    warm_s = (last.get("warm_s") if last.get("idle", "on") == "on" else WARM_DEFAULT_S) if on else None
    per = LedgerView(st).per_instance
    slots = render.live_slots(dep, live)  # part D: every [models] slot's target; one idle state for them all
    for s in slots:
        check_bounds(LedgerView(st).bounds(s), per)  # F2: each slot's own; idle changes every slot
    warm = st.settings.get("idle") == "off"  # an always-warm copy serves: `idle on` holds it through the idle tail
    reqs = []
    for s in slots:
        n = render.ResourceNames.of(dep, s)
        names = (n.warm_until, n.warm_until_2, n.idle_from)  # the window, and the hold's end (2026-10-17)
        window_made = [name for name in names if ("scheduled-action", name) in live]
        reqs += idle_requests(
            dep,
            on=on,
            bounds=LedgerView(st).bounds(s),
            warm_s=warm_s,
            window_made=window_made,
            warm=warm,
            per_instance=per,
            slot=s,
        )
    render.lint_names(reqs)  # updates carry no tags: the names-only lint
    render.validate(reqs)
    held_until = st.settings.get(IDLE_FROM_KEY)  # the hold's end the ledger records (apply.put_idle_from)
    ends_hold = on and not warm and held_until and parse_ts(held_until) > datetime.now(timezone.utc)
    warnings = (
        [
            {
                "code": "ends-hold",
                "message": f"this ends the hold that keeps a copy until {held_until}: min "
                "copies goes to 0 now, so an idle copy scales in within minutes",
            }
        ]
        if ends_hold
        else []
    )
    return TargetPlan(
        target_fields={"account": st.header["account"], "region": st.header["region"]},
        warnings=warnings,
        requests=reqs,
        instance_type=facts.get("instance_type"),
        price_per_hour=facts.get("price_per_hour")
        or (
            instances.price(facts["instance_type"], st.header["region"])
            if instances.offered(facts["instance_type"], st.header["region"])
            else "unknown"
        ),
        idle_tail=idle_tail_for(facts.get("instance_type"), facts.get("idle_after_s"), per),
        idle_after_s=facts.get("idle_after_s"),
        wake=last.get("wake", ctx.app.wake),
        per_instance=per,
        warm_s=warm_s,
        smoke=facts.get("smoke", GENERIC_SMOKE),
        contract=facts.get("contract"),
        # F2: the card prices each model's own copies; without own bounds the plan stays part D's (its hash too)
        models=list(facts.get("models") or []) if any("max_copies" in m for m in facts.get("models") or []) else [],
    )


def run(plan: dict, emit, *, aws: OperatorAws) -> dict:
    """The idle flow's one phase (events.py:105): the live cap read first (capped_error), then the window's deletes or
    its fresh put, then the one RegisterScalableTarget, then the ledger's settings, which start reads."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.phases import Phases
    from gpubox.targets.sagemaker.resources import describe
    from gpubox.targets.sagemaker.writer import LedgeredWriter

    dep, reqs, on = plan["deployment"], plan["requests"], plan["idle"] == "on"
    ledger = Ledger(state.ledger_path(dep))
    found = {render.slot_of(dep, r["name"]) for r in reqs if r["kind"] == "scalable-target"}
    subs = [render.slot_plan(plan, s) for s in sorted(x for x in found if x is not None)] or [plan]  # part D
    phases = Phases(emit)
    with phases.run("idle") as out:
        for sub in subs:  # every cap first: a refusal comes before any write, so no billing note
            target = next(r for r in sub["requests"] if r["kind"] == "scalable-target")
            err = capped_error((describe(aws, "scalable-target", target["name"]) or {}).get("MaxCapacity"), on=on)
            if err is not None:
                raise err
        LedgeredWriter(aws, ledger).record_plan(plan)
        state.atomic_write_json(state.plan_path(dep), plan)
        for sub in subs:
            change(sub, ledger, aws, phases, out)
    return outcome(plan, *render.ScalingBounds.from_requests(reqs), idle_from=out.get("idle_from"))


def change(plan: dict, ledger, aws, phases, out: PhaseDetail) -> None:
    """The idle verb's writes, after its cap check. From the first one a failure says what still bills and names the
    verb to run again (a window not put, or a floor not raised or lowered, leaves an always-on or a windowless copy).
    `idle on` from always-warm (fix 6 review I1, as a deploy's hold): the hold's end first, past the target's longest
    call, then `held-until` recorded, then the target (min copies 1), then the end again from done, and the window
    again from then if it would end first (apply.window_ends_first). A kill in between leaves an end that sets min
    copies 0, what `idle on` approved, never min copies 1 with no end."""
    from gpubox.targets.sagemaker.apply import (
        RELEASE_DEADLINE_S,
        hold_steps,
        idle_from_at,
        mark_released,
        put_window,
        record_bounds,
        run_hold,
        window_ends_first,
        window_of,
    )
    from gpubox.targets.sagemaker.lifecycle import billing
    from gpubox.targets.sagemaker.writer import LedgeredWriter

    reqs = plan["requests"]
    target = next(r for r in reqs if r["kind"] == "scalable-target")
    phases.on_failure = lambda err: billing(err, plan["price_per_hour"], f"idle {plan['idle']}")
    phases.on_stop = phases.on_failure
    for r in reqs:
        if r["action"] == "delete":
            LedgeredWriter(aws, ledger).delete(r)
    window = window_of(plan)
    until = put_window(aws, ledger, window, plan.get("warm_s")) if window else None
    held, done = run_hold(aws, ledger, plan, hold_steps(plan, target, end_s=RELEASE_DEADLINE_S, from_done=True))
    if held is None:
        mark_released(ledger)  # idle off's floor, or idle on's 0: no hold (status reads the floor)
    elif window_ends_first(until, idle_from_at(plan, done)):
        until = put_window(aws, ledger, window, plan.get("warm_s"), now=done)
    lo, hi = render.ScalingBounds.from_requests(reqs)
    ledger.append("setting", key="idle", value=plan["idle"])
    slot = plan.get("slot")
    record_bounds(
        ledger,
        (lo, hi),
        slot,
        own=bool(slot)
        and LedgerView(ledger.replay()).has_own_bounds(slot),  # F2: a slot with its own bounds keeps them
    )
    out.update(min_copies=lo, max_copies=hi)
    if until:
        out["warm_until"] = until
    if held:
        out["idle_from"] = held


def outcome(plan: dict, lo: int, hi: int, *, idle_from: str | None = None) -> dict:
    """The result line's document (pure): what `gpubox approve` prints (the target's view.py ResultView) and the result event holds.
    `idle_from`: when `idle on`'s hold through the idle tail ends (from always-warm; human, 2026-10-17)."""
    return {
        "deployment": plan["deployment"],
        "command": "idle",
        "idle": plan["idle"],
        "min_copies": lo,
        "max_copies": hi,
        "warm_s": plan.get("warm_s"),
        "idle_tail": plan.get("idle_tail"),
        **({"idle_from": idle_from} if idle_from else {}),
    }

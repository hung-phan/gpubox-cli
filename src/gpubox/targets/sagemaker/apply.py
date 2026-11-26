"""The SageMaker deploy flow (spec section 4, interfaces 4 `SageMaker deploy`). It runs after consent only.

Every create is written to the ledger as an `intent` first (fsynced), then `created` with its ARN, so `down` can
always find what exists, and a re-run resumes. Waits poll as the operator role with read-only calls.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, NamedTuple

import typer
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import instances, state
from gpubox.errors import GpuboxError
from gpubox.events import BUNDLE_SKIPPED, WEIGHTS_SKIPPED, now_ts, parse_ts
from gpubox.invoke.sagemaker import SMOKE_DEADLINE_S, Endpoint, plan_engine, smoke
from gpubox.ledger import (
    HOLD_KEY,
    HOLDS,
    IDLE_FROM_KEY,
    TAIL_HOLD,
    Ledger,
)
from gpubox.phases import (
    BILLING_NOTE,
    FIX,
    PLACEMENT,
    Phases,
    Ticker,
    armed_note,
    emit_state,
    from_client_error,
    held_note,
    hourly,
    not_armed_note,
    noted,
    still_billing,
)
from gpubox.serve_runtime.contract import dumps as contract_dumps
from gpubox.ship import bundle as bundles, deps, leases, model_dir
from gpubox.targets.aws_session import scrub
from gpubox.targets.blobs import UPLOAD, blob_step, release_prefixes, stage_one, still_there
from gpubox.targets.deployed import SLOT_BOUNDS
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.logs import StartWatch, fetch, stream_started, tail
from gpubox.targets.sagemaker.resources import describe
from gpubox.targets.sagemaker.wake import copy_counts, scaling_armed
from gpubox.targets.sagemaker.writer import POLL_S, LedgeredWriter, call, retry_busy
from gpubox.targets.smoke import smoke_of

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from gpubox.events import PhaseDetail
    from gpubox.targets.sagemaker.aws import OperatorAws

ENDPOINT_DEADLINE_S = 3600  # M0 (e): a g6 endpoint took 27 min to reach InService (capacity), so wait an hour
IC_MARGIN_S = render.IC_MARGIN_S  # past the IC's own startup timeout (interfaces 5.9): one value with reconcile's
IC_DEADLINE_S = 2 * render.STARTUP_S + IC_MARGIN_S  # both default startup timeouts (ruling R6); a render has its own
START_FAILED_FIX = (
    "the inference component stays Creating while the endpoint's instance bills until you run gpubox down: run it "
    "now (SageMaker refuses to delete an inference component that is still Creating, so down deletes the "
    "endpoint, which stops it); then read the log tail: for an out-of-memory or KV-cache start pick a smaller or "
    "quantized model, or lower [engine_args] max_model_len, and deploy again (for SGLang's NCCL out of memory, "
    'set [engine_args] performance_mode = "auto" or "memory")'
)
PLACEMENT_TRIES, PLACEMENT_BACKOFF_S = 4, 60  # PLACEMENT and BUSY live in phases, which classifies by them
WINDOW_PUT_S = 300  # each window action's PutScheduledAction, retried while Application Auto Scaling is busy


def record_deployed(plan: dict) -> None:
    """A deploy's bundle (or, under the one S3 prefix, model-dir) request, kept where no stop, start or down overwrites it (state.deployed_path; Task 17 review
    M-6): the consent view diffs the next deploy's code against it once plan.json holds a stop or a start."""
    bundle = [r for r in plan["requests"] if r.get("kind") in {"bundle", "model-dir"} and r.get("action") != "delete"]
    state.atomic_write_json(
        state.deployed_path(plan["deployment"]), {"v": 1, "plan_hash": plan["plan_hash"], "requests": bundle}
    )


def wait_endpoint(aws, name: str, phases: Phases, deadline_s: int = ENDPOINT_DEADLINE_S) -> float:
    t0, tick = time.monotonic(), Ticker()
    while True:
        d = describe(aws, "endpoint", name)
        status = d["EndpointStatus"] if d else "missing"
        if status == "InService":
            return round(time.monotonic() - t0, 1)
        if tick():
            phases.progress("create-endpoint", f"{status} for {(time.monotonic() - t0) / 60:.0f} min")
        if status in {"Failed", "missing"}:
            reason = scrub((d or {}).get("FailureReason", "the endpoint disappeared"))
            cls = "capacity" if "capacity" in reason.lower() else "container"
            raise GpuboxError(cls, "endpoint-failed", f"the endpoint failed: {reason}", FIX[cls])
        if time.monotonic() - t0 > deadline_s:
            raise GpuboxError(
                "capacity", "timeout", f"the endpoint wasn't InService after {deadline_s} s", FIX["capacity"]
            )
        time.sleep(POLL_S)


def ic_failure(phase: str, reason: str, logs_tail: str) -> GpuboxError:
    r = reason.lower()
    if any(p in r for p in PLACEMENT):
        cls, code = "capacity", "placement"
    elif "health" in r or "ping" in r:
        cls, code = "health", "health-check"
    elif phase == "container-start" or "container" in r or "image" in r:
        cls, code = "container", "container-start"
    else:
        cls, code = "model-load", "model-load"
    return GpuboxError(
        cls,
        code,
        f"the inference component failed: {scrub(reason) or 'no reason given'}",
        FIX[cls],
        logs_tail=logs_tail,
    )


ic_deadline = render.ic_deadline  # one formula with reconcile's busy fix (final re-review N1)


def start_failed(line: str, logs_tail: str) -> GpuboxError:
    """The start watch's stop (preflight R10): an engine-fatal log line while the IC is Creating. The IC isn't
    deleted (SageMaker refuses that while it is Creating, M0 (f)); the fix names gpubox down."""
    return GpuboxError(
        "container",
        "engine-start-failed",
        f"the engine can't start: {scrub(line)}",
        START_FAILED_FIX,
        logs_tail=logs_tail,
    )


class AttemptClock:
    """The IC deadline runs per create attempt: the startup timeouts apply to each IC, so a GPU placement retry starts
    a new window, while PLACEMENT_TRIES caps the attempts. `now` is a clock (time.monotonic)."""

    def __init__(self, deadline_s: int = IC_DEADLINE_S, now: Callable[[], float] = time.monotonic):
        self.deadline_s, self.now = deadline_s, now
        self.start = now()

    def retry(self) -> None:
        self.start = self.now()

    def overdue(self) -> bool:
        return self.now() - self.start > self.deadline_s


def wait_cause(deadline_s: int, ic: dict, endpoint: dict | None) -> str:
    """The IC wait's timeout cause, with what SageMaker last said (pure): the IC's status and copies, and the
    endpoint's instances (None: its describe failed). A copy that never got an instance (no log line in either group
    for 3900 s, T2 2026-10-17) then reads apart from one that started and never got healthy. Statuses and counts only:
    events carry no names."""
    current, desired = copy_counts(ic)
    seen = f"last seen {ic.get('InferenceComponentStatus')}, {current} of {desired} copies"
    if endpoint is None:
        return (
            f"the inference component wasn't InService after {deadline_s} s ({seen}; the endpoint's instances unread)"
        )
    variant = next(iter(endpoint.get("ProductionVariants") or []), {})
    return (
        f"the inference component wasn't InService after {deadline_s} s ({seen}; the endpoint had "
        f"{variant.get('CurrentInstanceCount', 0)} of {variant.get('DesiredInstanceCount', 0)} instances)"
    )


def now_ms() -> int:
    """Epoch milliseconds, the unit of CloudWatch Logs' creationTime."""
    return int(time.time() * 1000)


def wait_ic(
    aws, ledger: Ledger, ic_req: dict, phases: Phases, *, dep: str, gpu: bool, since_ms: int, engine: str = ""
) -> None:
    """container-start (with GPU placement retries), model-load, ic-in-service. botocore has no IC waiter. `since_ms`
    is when this IC was created: only a log stream from then on means its container started (a recreated IC keeps
    the old one's name and log group). `engine`: the plan's engine family, whose own start failures the watch knows."""
    name, group = ic_req["name"], f"/aws/sagemaker/InferenceComponents/{ic_req['name']}"  # ResourceNames', by the IC
    t0, attempt, tick, clock = time.monotonic(), 1, Ticker(), AttemptClock(ic_deadline(ic_req))
    watch = StartWatch(since_ms, engine=engine)  # the IC's new log lines, once a minute while it starts (R10)

    def status() -> dict:
        d = describe(aws, "inference-component", name)
        if d is None:
            raise GpuboxError("container", "ic-missing", "the inference component disappeared", FIX["container"])
        return d

    def overdue(phase: str, d: dict) -> None:
        if clock.overdue():
            cls = "container" if phase == "container-start" else "model-load"
            endpoint = None
            with contextlib.suppress(ClientError, BotoCoreError):  # the cause's detail never replaces the timeout
                endpoint = describe(aws, "endpoint", ic_req["request"]["EndpointName"])
            raise GpuboxError(
                cls, "timeout", wait_cause(clock.deadline_s, d, endpoint), FIX[cls], logs_tail=tail(aws, dep)
            )
        if not watch.due():
            return
        try:
            batch = fetch(aws, dep, watch.cursor, watch.seen)
        except (ClientError, BotoCoreError):  # an unreadable log never stops the wait: the deadline still does
            return
        line = watch.add(batch)
        if line:
            raise start_failed(line, tail(aws, dep))

    with phases.run("container-start") as out:
        while True:
            d = status()
            if d["InferenceComponentStatus"] == "Failed":
                reason = d.get("FailureReason", "")
                if gpu and any(p in reason.lower() for p in PLACEMENT) and attempt < PLACEMENT_TRIES:
                    # M0 GPU sizing rule. delete() returns only once Describe says "not found"; create_fresh never
                    # adopts the old IC's name, so the retry can't watch the Failed IC it just deleted.
                    LedgeredWriter(aws, ledger).delete(render.delete_request("inference-component", name))
                    time.sleep(PLACEMENT_BACKOFF_S * attempt)
                    since_ms = now_ms()
                    LedgeredWriter(aws, ledger).create_fresh(ic_req)
                    clock.retry()
                    watch = StartWatch(since_ms, engine=engine)  # the new IC's lines only
                    attempt += 1
                    continue
                raise ic_failure("container-start", reason, tail(aws, dep))
            if d["InferenceComponentStatus"] == "InService" or stream_started(aws, group, since_ms):
                break
            overdue("container-start", d)
            if tick():
                phases.progress("container-start", f"waiting for the container, {(time.monotonic() - t0) / 60:.0f} min")
            time.sleep(POLL_S)
        out.update(seconds=round(time.monotonic() - t0, 1), attempt=attempt)
    with phases.run("model-load") as out:
        t_load = time.monotonic()  # each phase's seconds are its own; ic-in-service's are the IC's whole wait (trial 3)
        while (d := status())["InferenceComponentStatus"] != "InService":
            if d["InferenceComponentStatus"] == "Failed":
                raise ic_failure("model-load", d.get("FailureReason", ""), tail(aws, dep))
            overdue("model-load", d)
            if tick():
                phases.progress("model-load", f"loading, {(time.monotonic() - t_load) / 60:.0f} min")
            time.sleep(POLL_S)
        out["seconds"] = round(time.monotonic() - t_load, 1)
    with phases.run("ic-in-service") as out:
        out.update(seconds=round(time.monotonic() - t0, 1), copies=d["RuntimeConfig"].get("CurrentCopyCount", 0))


# Task 17A, zero-downtime updates: the pure parts of update-ic and rollback-ic (spike K, docs/spikes/m1b/rolling.json)
ROLLED_BACK = "gpubox rolled back: the previous version serves again"  # the failed smoke's note after roll_back
BATCH_REFUSED = "Maximum batch size should be greater than or equal to 5%"  # spike K's A_rolling refusal (HTTP 400)


def spec_of(entry: dict) -> dict:
    return entry["request"]["Specification"]


def check_live(described: dict | None, back: dict) -> int:
    """The live IC's desired copies, once it is as the plan read it (pure; Task 17A): at least one copy, and Describe's
    Specification the one the plan's rollback names (render.spec_differs: the whole Specification, so a same-Model
    change since the plan counts too). Else plan-changed: at 0 copies gpubox recreates the IC instead, and a
    Specification that changed since the plan isn't what the rollback restores."""
    current, desired = copy_counts(described) if described else (0, 0)
    if current == 0 or render.spec_differs(spec_of(back), (described or {}).get("Specification")):
        why = "scaled to zero" if described is not None and current == 0 else "changed"
        raise GpuboxError(
            "preflight",
            "plan-changed",
            f"the inference component {why} since the plan, so it can't be updated in place as approved",
            "plan again and approve the new plan",
        )
    return desired


def live_hold(hold: dict, desired: int) -> dict:
    """The update's hold as sent (pure; idle release re-review N1): the approved Min, lowered to the live desired copies
    (at least 1) when a scale-in came between the plan and now, so it never starts an old-version copy that would make
    the update busy. It only lowers, so it stays under the Max the plan capped it at."""
    req = hold["request"]
    return {**hold, "request": {**req, "MinCapacity": min(req["MinCapacity"], max(1, desired))}}


def check_idle(described: dict | None) -> None:
    """Right before a zero-copies recreate deletes the IC (pure; review R1-7): the plan told the human nothing serving
    goes down, and a call may have woken a copy since (staging, the bundle, the Model and the endpoint wait come
    between the apply's fresh check and the delete). One or more live copies is plan-changed, before any delete."""
    if described is not None and copy_counts(described)[0] >= 1:
        raise GpuboxError(
            "preflight",
            "plan-changed",
            "the inference component has a copy again since the plan (a "
            "call woke it), so recreating it now would take a serving copy down",
            "plan again and approve the new plan",
        )


def batch_of(req: dict) -> int:
    """The batch (copies) the plan's rolling policy approved; 1 with no policy (pure)."""
    policy = (req.get("rolling_policy") or {}).get("RollingUpdatePolicy") or {}
    return int(policy.get("MaximumBatchSize", {}).get("Value", 1))


def roll_call(req: dict, desired: int) -> dict:
    """The request an update sends (pure; Task 17A): the plan's, with its rolling policy as DeploymentConfig only at
    more than one batch of desired copies. SageMaker refuses any rolling policy at one batch (spike K; its batch must
    be 5% to 50% of the desired copies), and its default there is blue/green: the surge instance holds up to one
    instance's copies, and the old one empties for IDLE_RELEASE. Over that the batch is half the desired copies, never
    above the approved batch."""
    policy = req.get("rolling_policy")
    if not policy or desired <= batch_of(req):
        return req
    batch = {"Type": "COPY_COUNT", "Value": min(batch_of(req), desired // 2)}
    rolling = {**policy["RollingUpdatePolicy"], "MaximumBatchSize": batch, "RollbackMaximumBatchSize": dict(batch)}
    return {**req, "request": {**req["request"], "DeploymentConfig": {"RollingUpdatePolicy": rolling}}}


def batch_refused(e: ClientError) -> bool:
    """Whether SageMaker refused an update's rolling policy for its batch size (pure; spike K's phases.A_rolling): a
    ValidationException naming the 5%-50% rule, which the live copies falling below two batches since the Describe
    brings."""
    err = e.response.get("Error", {})
    return err.get("Code") == "ValidationException" and BATCH_REFUSED in str(err.get("Message", ""))


def stamped(attempt: Callable[[], object]) -> Callable[[], datetime]:
    """`attempt`, returning the wall-clock time taken right before it ran (pure; review Minor 4). Under retry_busy it
    is the time of the try that returned, the one SageMaker accepted, never a refused one before it: a copy change
    that finished between the two must not read as the update having begun (began)."""

    def run() -> datetime:
        at = datetime.now(timezone.utc)
        attempt()
        return at

    return run


def kept_release(plan: dict) -> dict | None:
    """The release that puts back the min copies the plan read (pure; review R1-9): when SageMaker kept the old
    version, or never got the update (review R1-4), the old version keeps its own floor, not the new plan's. The hold
    carries it (`kept_min`, render._rolled); None for a plan with no update in place's hold (a create's hold through
    the idle tail, render.tail_hold, has no old version to keep)."""
    hold, rel = render.step_of(plan["requests"], render.HOLD), render.step_of(plan["requests"], render.RELEASE)
    if hold is None or render.step_of(plan["requests"], render.ROLLBACK) is None:
        return None
    kept = hold.get("kept_min", ((rel or {}).get("request") or {}).get("MinCapacity", 0))
    return render.target_update(hold["name"], min_copies=kept, step=render.RELEASE)


def kept_end(plan: dict, kept: dict | None) -> dict | None:
    """The delete of the end an update in place put (pure; fix 6 review M2), once the old version keeps its own
    floor (kept_release) of 1 or more: the end sets the new plan's floor at its time, so it would set min copies 0
    under an old floor of 1 (idle off, or warm), against the hold line's "it goes back at once to what it was". None
    over an old floor of 0, where the end sets the floor the old version has, or with no end."""
    at = render.step_of(plan["requests"], render.RELEASE_AT)
    if at is None or kept is None or (kept.get("request") or {}).get("MinCapacity", 0) < 1:
        return None
    return render.delete_request("scheduled-action", at["name"])


def drop_kept_end(aws, ledger: Ledger, phases: Phases, plan: dict, kept: dict | None, release: PendingRelease) -> None:
    """kept_end's delete, best effort after kept_release (the release first: it is the one that bills). A delete that
    fails leaves the end, which the update's error then names, with what it does at its time (fix 6 re-review N3)."""
    req = kept_end(plan, kept)
    if req is None or kept is None:
        return
    try:
        LedgeredWriter(aws, ledger).delete(req)
    except (GpuboxError, ClientError, BotoCoreError) as e:
        at = render.step_of(plan["requests"], render.RELEASE_AT) or {}
        low = at.get("request", {}).get("ScalableTargetAction", {}).get("MinCapacity", 0)
        note = (
            f"the hold's end {req['name']} couldn't be deleted ({failure_text(e)}): at {release.until or 'its time'} "
            f"it sets min copies {low} under the kept floor of {kept['request']['MinCapacity']}, so the copy can "
            "scale to zero; gpubox idle off (needs consent) deletes it and keeps one copy"
        )
        before = phases.on_failure
        phases.on_failure = lambda err: noted(before(err) if before else err, note)
        if phases.on_stop is not None:
            stop = phases.on_stop
            phases.on_stop = lambda err: noted(stop(err), note)
        return
    release.until = None


def kept_old(aws, ledger: Ledger, phases: Phases, plan: dict, kept: dict | None, release: PendingRelease) -> None:
    """roll's kept paths (SageMaker kept the old version, or never got the update): the old floor back (kept_release),
    then drop_kept_end, then the plan's window (ruling R1-9: it stays) put again from now, best effort. roll put it
    from the update's longest end (update_bound_s), up to hours past the card's "from the end of its smoke request"."""
    release.send([lambda: aws], ledger, req=kept)
    drop_kept_end(aws, ledger, phases, plan, kept, release)
    window_from_now(aws, ledger, plan)


def window_from_now(aws, ledger: Ledger, plan: dict) -> None:
    """The plan's window put again from now, best effort: roll put it from the update's longest end (update_bound_s),
    and the update didn't happen."""
    with contextlib.suppress(GpuboxError, ClientError, BotoCoreError):  # a failed put keeps the later end status shows
        put_window(aws, ledger, window_of(plan), plan.get("warm_s"))


def roll_wait_s(sent: dict) -> int:
    """How long an update's wait runs (pure). With a rolling policy, twice its timeout (a rollout, then a rollback).
    Without one there is no SageMaker timeout (spike K), so: the surge instance's launch (render.launch_s: an hour on a
    GPU), then the new copy's whole start (ic_deadline), which SageMaker waits out before it keeps the old copy (600 s
    for 300 s startup timeouts)."""
    config = sent["request"].get("DeploymentConfig")
    if config:
        return 2 * config["RollingUpdatePolicy"]["MaximumExecutionTimeoutInSeconds"]
    return render.launch_s(sent) + render.ic_deadline(sent)


def update_bound_s(req: dict, back: dict) -> int:
    """The longest an update in place runs from its call to scaling-armed (pure): the update's wait, the smoke's
    SMOKE_DEADLINE_S, then the rollback's wait, each at its longest (with the rolling policy where the plan carries
    one). update-ic's first window counts from then, so no window ends while they run (review R1-2)."""

    def longest(r: dict) -> int:
        return max(roll_wait_s(r), roll_wait_s(roll_call(r, batch_of(r) + 1)))

    return longest(req) + SMOKE_DEADLINE_S + longest(back)


def began(described: dict | None, called: datetime) -> bool:
    """Whether SageMaker has begun the update sent at `called` (pure): the IC seen Updating, or its LastModifiedTime
    after the call, so an update done between two polls still counts and the first poll, which may come before
    SageMaker marks the IC Updating, never reads the unchanged IC as done. boto3 gives a datetime; spike K's record a
    string."""
    d = described or {}
    if d.get("InferenceComponentStatus") == "Updating":
        return True
    t = d.get("LastModifiedTime")
    if isinstance(t, str):
        t = datetime.fromisoformat(t)
    return isinstance(t, datetime) and t > called


def roll_outcome(
    described: dict | None,
    endpoint_status: str | None,
    *,
    new: dict,
    old: dict,
    seen_updating: bool,
    elapsed: float = 0.0,
    limit: float = float("inf"),
) -> str:
    """Where an update stands, from the IC's and its endpoint's Describes (pure; spike K), judged on the whole
    Specification (render.spec_differs), never the Model alone: a startup_timeout-only update has `new` and `old` of
    one ModelName (review R1-1). Describe keeps the old Specification until SageMaker is done (v1 for 245 s after v2
    took every call), so nothing counts until the update has begun (`seen_updating`, began). `done`: InService with
    the sent Specification. `rolled-back`: InService with the old one, SageMaker having kept it because the new one
    didn't start (its FailureReason alone means nothing: it stays on an InService IC). `rollback-failed`: the
    endpoint is UpdateRollbackFailed. `failed`: gone, another status, or a third Specification. `timeout`: past
    `limit` s. Else `updating`."""
    if endpoint_status == "UpdateRollbackFailed":
        return "rollback-failed"
    if described is None:
        return "failed"
    status, spec = described.get("InferenceComponentStatus"), described.get("Specification")
    is_new, is_old = not render.spec_differs(new, spec), not render.spec_differs(old, spec)
    if status not in {"Updating", "InService"} or not (is_new or is_old):
        return "failed"
    if status == "InService" and seen_updating:
        return "done" if is_new else "rolled-back"
    return "timeout" if elapsed > limit else "updating"


def roll_error(verdict: str, described: dict | None, *, first: str | None, limit: float, logs_tail: str) -> GpuboxError:
    """An update's error for a verdict that isn't `done` (pure). `rolled-back` is classed from SageMaker's
    FailureReason as an IC failure is (ic_failure), with the new copy's first engine-fatal line when the start watch
    saw one."""
    reason = scrub((described or {}).get("FailureReason") or "") or "no reason given"
    if verdict == "rolled-back":
        cls = ic_failure("container-start", reason, "").cls
        seen = f"; its first fatal log line: {scrub(first)}" if first else ""
        return GpuboxError(
            cls,
            "rolled-back",
            f"the new version didn't start ({reason}{seen}); SageMaker kept the previous version, which still serves",
            FIX[cls],
            logs_tail=logs_tail,
        )
    if verdict == "rollback-failed":
        return GpuboxError(
            "capacity",
            "rollback-failed",
            "the update failed and SageMaker couldn't roll it back: the "
            "endpoint is UpdateRollbackFailed; it still serves, but only AWS Support clears that state",
            "run gpubox down, then gpubox deploy (gpubox logs shows why it failed)",
            logs_tail=logs_tail,
        )
    if verdict == "timeout":
        return GpuboxError(
            "capacity",
            "timeout",
            f"the update wasn't done after {limit:.0f} s; SageMaker may still be "
            "updating it, and the version it reports still serves",
            "wait for it to settle (gpubox status), then plan again; gpubox down removes it",
            logs_tail=logs_tail,
        )
    status = (described or {}).get("InferenceComponentStatus", "gone")
    return GpuboxError(
        "container",
        "update-failed",
        f"the update ended with the inference component {scrub(str(status))} ({reason})",
        FIX["container"],
        logs_tail=logs_tail,
    )


def wake_policy_arn(described: dict | None) -> str:
    """A step policy's ARN (the wake's or the all-at-once scale-in's) from its Describe, for its alarm's action.
    Unreadable is a GpuboxError (never a TypeError that would slip past the smoke-failure path's
    suppress(GpuboxError))."""
    if not described or not described.get("PolicyARN"):
        raise GpuboxError(
            "preflight",
            "scaling-not-armed",
            "a step scaling policy couldn't be read back, so its alarm has no action",
            FIX["preflight"],
        )
    return described["PolicyARN"]


def policy_arns(aws) -> Callable[[str], str]:
    """fill_alarm_actions' `arn_of`: a scaling policy's name to its live ARN (a GpuboxError when it can't be read)."""
    return lambda name: wake_policy_arn(describe(aws, "scaling-policy", name))


def fill_alarm_actions(req: dict, n: render.ResourceNames, arn_of: Callable[[str], str]) -> dict:
    """A PutMetricAlarm row with each policy placeholder (ResourceNames.policy_of) replaced by `arn_of(its policy)`
    (pure); any other row as it is. The plan's own row (hashed) is never changed: a copy is returned."""
    if req.get("api") != "cloudwatch:PutMetricAlarm":
        return req
    actions = [arn_of(p) if (p := n.policy_of(a)) else a for a in req["request"]["AlarmActions"]]
    return {**req, "request": {**req["request"], "AlarmActions": actions}}


def arm_scaling(
    aws,
    ledger: Ledger,
    reqs: list[dict],
    dep: str,
    *,
    idle: str = "on",
    bounds: tuple[int, int] = (render.MIN_COPIES, render.MAX_COPIES),
    updates: Sequence[dict] = (),
    ceiling: int | None = None,
    per_instance: int = 1,
    slot: int | None = None,
    own: bool = False,
) -> None:
    """The scalable target, target tracking, with wake = "traffic" the wake alarm on NoCapacityInvocationFailures, and
    at k > 1 the all-at-once scale-in (render.idle_release); then a redeploy's in-place updates (reconcile: new
    bounds), each an upsert, retried while Application Auto Scaling is busy, waiting for the copy a raised floor brings
    before the smoke. The ledger then records what the plan set (review E-3: start reads them, LedgerView.bounds)."""
    n, arn_of, writer = render.ResourceNames.of(dep, slot), policy_arns(aws), LedgeredWriter(aws, ledger)
    for req in reqs:  # each policy is created before its alarm (render's order)
        writer.create(fill_alarm_actions(req, n, arn_of))
    raise_floor(aws, updates, dep, slot=slot)
    ledger.append("setting", key="idle", value=idle)
    record_bounds(ledger, bounds, slot, own=own)
    ledger.append("setting", key="per_instance", value=per_instance)
    if ceiling is not None:  # the endpoint config's MaxInstanceCount: the next render keeps it while max fits (E-6)
        ledger.append("setting", key="instance_ceiling", value=ceiling)
        if (
            slot is None
        ):  # the receipt prices the ceiling past this base only while an update in place runs; [models] slots: none
            ledger.append("setting", key="instance_base", value=render.instances_for(bounds[1], per_instance))
    ledger.append("setting", key="arming", value="armed")  # clears a failed arming that status reports (N1)


def record_bounds(ledger: Ledger, bounds: tuple[int, int], slot: int | None, *, own: bool) -> None:
    """The (min, max) copies a deploy or idle verb set, for start, idle and status (LedgerView.bounds). A [models]
    slot with its own `scale` (`own`, F2) records them under its own key; any other slot as the main model's, after
    clearing an own key a removed `scale` left (null: the main's again)."""

    if own:
        ledger.append("setting", key=SLOT_BOUNDS.format(slot), value=list(bounds))
        return
    if slot and ledger.replay().settings.get(SLOT_BOUNDS.format(slot)) is not None:
        ledger.append("setting", key=SLOT_BOUNDS.format(slot), value=None)
    ledger.append("setting", key="min_copies", value=bounds[0])
    ledger.append("setting", key="max_copies", value=bounds[1])


AT = "%Y-%m-%dT%H:%M:%S"  # Application Auto Scaling's at() time: no zone, read as UTC (its default time zone)


def window_times(now: datetime, warm_s: int) -> tuple[str, str]:
    """The window's end and its retry WINDOW_GAP_S later, as at() writes them (pure)."""
    first = now.astimezone(timezone.utc) + timedelta(seconds=warm_s)
    second = first + timedelta(seconds=render.WINDOW_GAP_S)
    return first.strftime(AT), second.strftime(AT)


def filled_window(reqs: list[dict], now: datetime, warm_s: int) -> list[dict]:
    """The plan's window requests with the absolute times in place of WARM_UNTIL and WARM_UNTIL_2 (pure). The plan's
    own requests are left as they are: they are what the hash covers."""
    a, b = window_times(now, warm_s)
    times = {render.WARM_UNTIL: f"at({a})", render.WARM_UNTIL_2: f"at({b})"}
    return [{**r, "request": {**r["request"], "Schedule": times[r["request"]["Schedule"]]}} for r in reqs]


def put_window(
    aws,
    ledger: Ledger,
    reqs: list[dict],
    warm_s: int | None,
    *,
    now: datetime | None = None,
    deadline: float | None = None,
) -> str | None:
    """Put the warm window (design 3.6 item 2), its times counted from `now` (the wall clock: when the copy is up).
    Not through create(): PutScheduledAction is an upsert, and a "created and found, so skip" would keep an old
    window. Each action's intent is in the ledger before its call, so stop and down find it whatever the call did; an
    action the ledger has as an intent or `created` already (a redeploy's, or start's second put) gets no new intent,
    which the ledger would refuse over a live record, and one already `created` stays so. Returns the window's end,
    for the phase detail; None when there is no window."""
    if not reqs or warm_s is None:
        return None
    now = now or datetime.now(timezone.utc)
    for r in filled_window(reqs, now, warm_s):
        put_scheduled(aws, ledger, r, deadline=deadline)
    return now_ts(now + timedelta(seconds=warm_s))


def put_scheduled(aws, ledger: Ledger, r: dict, *, deadline: float | None = None) -> None:
    """One PutScheduledAction, an upsert (put_window's and put_idle_from's): its intent in the ledger first unless the
    ledger has it as an intent or `created` already, which the ledger would refuse over a live record; `created`
    after the call, unless it was already."""
    cur = ledger.replay().resources.get(("scheduled-action", r["name"]))
    status = cur.status if cur else None
    if status not in {"intent", "created"}:
        ledger.append("intent", resource_kind="scheduled-action", name=r["name"])
    retry_busy(lambda: call(aws, r), deadline=deadline or time.monotonic() + WINDOW_PUT_S)
    if status != "created":
        ledger.append("created", resource_kind="scheduled-action", name=r["name"])


# A plan with no idle tail of its own (a library caller's) holds for the longer one, the CPU's: never too short.
# A literal because lifecycle imports this module; test_idle_tail_hold pins it to lifecycle.IDLE_TAIL_CPU.
HOLD_TAIL_FALLBACK_S = 900


def idle_from_at(plan: dict, done: datetime) -> datetime:
    """When a serving apply's hold ends (pure; human, 2026-10-17): `done` plus the plan's idle tail to 0 copies, the
    card's "0 copies 15.0 min after the deploy is done", so the copy never scales to zero before it; or the plan's
    hold (gpubox.toml [scale] hold, or start --hold) when that is longer. Whole seconds: at() has no finer time, so the
    ledger, the event and status (which reads the action back) name one instant."""
    tail = plan.get("idle_tail")
    seconds = tail.get("to_zero_copies_s") if isinstance(tail, dict) else None
    seconds = seconds if isinstance(seconds, (int, float)) else HOLD_TAIL_FALLBACK_S
    hold = plan.get("hold_s")
    end = done + timedelta(seconds=max(seconds, hold if isinstance(hold, int) and not isinstance(hold, bool) else 0))
    return end.replace(microsecond=0) + timedelta(seconds=1 if end.microsecond else 0)  # up: never before the tail


def filled_release_at(req: dict, at: datetime) -> dict:
    """The plan's release-at request with its time in place of IDLE_FROM (pure); the plan's own is what the hash
    covers."""
    return {**req, "request": {**req["request"], "Schedule": f"at({at.strftime(AT)})"}}


def put_idle_from(aws, ledger: Ledger, req: dict, at: datetime, *, deadline: float | None = None) -> str:
    """The hold's end (render.release_at), put for `at` (put_scheduled). Its time goes in the ledger once the put
    landed (fix 6 review I2: LedgerState.hold_end), so a hold is over once it is past, and a put that failed never claims a
    later end than AWS has. Returns `at` for the phase detail."""
    put_scheduled(aws, ledger, filled_release_at(req, at), deadline=deadline)
    ledger.append("setting", key=IDLE_FROM_KEY, value=now_ts(at))
    return now_ts(at)


def window_ends_first(warm_until: str | None, end: datetime) -> bool:
    """Whether the warm window scaling-armed put (its end, `warm_until`) would end the copy (Min 0 / Max 0) before the
    hold's end (pure; fix 6 review M7): it was put before the hold, from an earlier instant, so a hold whose calls ran
    long (a busy retry) can leave a short window (warm_window = "15m") ending first. The caller then puts it again from
    done, the end's own instant. Since the tails were rounded to 5-minute marks (2026-11-23) the shortest window,
    WARM_MIN_S (900 s), equals the copy tail rather than outlasting it: a window put from done then ends exactly
    when the tail would have released the copy, which is the same outcome, and the strict < below keeps the hold."""
    return warm_until is not None and parse_ts(warm_until) < end


def tail_minutes(plan: dict) -> str:
    """The idle tail to 0 copies in the card's words (pure): "14.7 min", or "the measured minutes" when unknown."""
    tail = plan.get("idle_tail")
    seconds = tail.get("to_zero_copies_s") if isinstance(tail, dict) else None
    return f"{seconds / 60:.0f} min" if isinstance(seconds, (int, float)) else "the measured minutes"


def done_words(plan: dict) -> str:
    """What the idle tail counts from, in the card's words (pure): the start, or the deploy."""
    return "the start" if plan.get("command") == "start" else "the deploy"


def unheld_warning(plan: dict, why: str) -> dict:
    """The result's warning for a deploy or a start that serves but couldn't hold its copy through the idle tail (fix
    6 review M4, re-review concern 3): scale to zero is armed, so with no traffic the copy may go before the tail the
    card states."""
    tail, done = tail_minutes(plan), done_words(plan)
    return {
        "code": "idle-tail-not-held",
        "message": f"the hold that keeps the copy up until {tail} after {done} is done couldn't be set ({why}), so "
        f"with no traffic it may scale to zero before {tail} after {done} is done; scale to zero is armed",
    }


def window_warning(plan: dict, until: str, why: str) -> dict:
    """The deploy result's warning when the warm window, put before the hold, ends the copy before the hold's end and
    putting it again from done failed (fix 6 re-review N1): the hold stays, and the window, named, ends it first."""
    name, tail = render.ResourceNames.of(plan["deployment"], plan.get("slot")).warm_until, tail_minutes(plan)
    return {
        "code": "idle-tail-not-held",
        "message": f"the warm window ({name}) ends the copy at {until}, before {tail} after {done_words(plan)} is "
        f"done, and putting it again from then failed ({why}); the copy is held until the window ends, and an "
        "unchanged gpubox deploy puts a fresh window",
    }


def window_of(plan: dict) -> list[dict]:
    """The plan's window puts (render.window_requests; none with the gate off or no window). Never the hold's end
    (render.RELEASE_AT), a step of its own."""
    return [
        r for r in plan["requests"] if r["kind"] == "scheduled-action" and r["action"] == "update" and not r.get("step")
    ]


def legacy_of(plan: dict) -> list[dict]:
    """A wake = "start" plan's deletes of a legacy wake path (G11): reconcile and plan_lifecycle add them, and a
    start-wake render never names the alarm or the wake policy itself, so these deletes are the only ones on them. A
    traffic plan's deletes of them are a recreated IC's, which run with the IC."""
    if plan.get("wake") != "start":
        return []
    legacy = render.legacy_wake(plan["deployment"], plan.get("slot"))
    return [r for r in plan["requests"] if r["action"] == "delete" and (r["kind"], r["name"]) in legacy]


def smoke_progress(phases: Phases):
    """The smoke's waits while the model loads, as TTY progress lines (it may wait up to the startup deadline)."""
    return lambda line: phases.progress("smoke", line)


def reuse_holds(plan: dict, fresh: dict) -> None:
    """Before any write (aws.fresh_check, from aws.approve_operator): each shared blob the approved plan reuses
    (`none`) is still there in the apply's own fresh render. The hash binds no blob's create or reuse
    (plan.hashed_requests), so a render that now creates one the approved plan reuses (another deployment's `down`
    removed it after the card) has the same hash; it is still_there's plan-changed here, before plan.json,
    deployed.json, the ledger or a lease is written. A plan that creates a blob staged meanwhile passes: its upload is
    idempotent (blob_step).

    Accepted residual window (round 2, N1): a blob removed in the seconds between this render and blob_step (the
    operator assume and deploy's first writes) is caught there instead, by still_there once its lease is written: it
    still fails closed before any Model bills, but after plan.json, deployed.json, the ledger line and the lease. A
    second S3 read before record_plan would only move that window, not close it (the lease must come before the
    re-check, so another down keeps the blob), so there is none."""
    now = {(r.get("kind"), r.get("name")): r.get("action") for r in fresh.get("requests", []) if isinstance(r, dict)}
    for r in plan.get("requests", []):
        if r.get("kind") in leases.BLOB_KINDS and r.get("action") == "none":
            still_there(r["kind"], now.get((r["kind"], r["name"])) != "create")


INTERRUPTS = (KeyboardInterrupt, typer.Abort)  # Ctrl-C (SIGTERM and SIGHUP arrive as it), or one at a typer prompt
# Whose hold a failure note names (phases.held_note's `what`): start's, an update in place's (Task 17A), or an earlier
# update's that a deploy releases (review Minor 9)
START_HOLD = "min 1 copy, for start's smoke"
UPDATE_HOLD = "min copies at least 1, for the update and its smoke"
EARLIER_UPDATE_HOLD = "min copies at least 1, an earlier update in place's"
DEPLOY_HOLD = "min 1 copy, for the deploy and the idle tail after it"  # human, 2026-10-17


def earlier_tail_hold(plan: dict) -> str:
    """An earlier serving apply's hold, with its own scheduled end (fix 6 review I2), in a failure note's words."""
    return f"min 1 copy until {tail_minutes(plan)} after an earlier deploy, start or idle on was done"


@dataclass
class PendingRelease:
    """N5, R1: the release a deploy carries for the hold a killed start left on the target it reuses
    (render.reconcile; `req` is None without one). Until it's sent, every phase that fails or is interrupted says the
    hold may still be in place (`note`), from the deploy's first billing phase on; `why` is why the last try failed."""

    req: dict | None
    dep: str
    sent: bool = False
    why: str | None = None
    # Task 17A (review R1-12): an update in place's release is pending only once its hold is sent (apply.roll sets it),
    # so a failure before says no hold may be in place; then it says the update's, in its own words
    held: bool = True
    by: str = "the deploy"
    what: str = START_HOLD
    # Fix 6 review I2: when the hold's scheduled end releases it (an earlier apply's, or the one this apply put), so
    # a note says until then, not around the clock; None: no end known
    until: str | None = None
    ended: bool = False  # this apply has put the hold's end already (hold_until_done, roll, end_hold_at_tail)
    # Review M4 and re-review N1: a serving deploy that couldn't hold its copy through the idle tail, or whose window
    # ends it first, warns in its result
    warnings: list[dict] = field(default_factory=list)

    @classmethod
    def of(cls, plan: dict, hold: str | None = None, until: str | None = None) -> PendingRelease:
        """`hold`: the ledger's scale_hold while it records one (LedgerState.holds), else None; `until`: its end's time
        when it is a hold through the idle tail (LedgerState.hold_end). An update in place is held once roll sends its
        hold, or from its first phase over a hold the ledger already records (review I2: that one may keep the copy
        whatever the update does); a deploy releasing an earlier update's hold says it is an update's (review Minor
        9)."""
        reqs = plan.get("requests", [])
        rel = cls(render.step_of(reqs, render.RELEASE), plan["deployment"])
        earlier = {
            "held-update": EARLIER_UPDATE_HOLD,
            TAIL_HOLD: earlier_tail_hold(plan),
        }
        if hold == TAIL_HOLD:
            rel.until = until
        if render.step_of(reqs, render.ROLLBACK) is not None:
            rel.held, rel.by, rel.what = hold is not None, "the update", UPDATE_HOLD
        elif render.step_of(reqs, render.RELEASE_AT) is not None:
            # Human, 2026-10-17: this apply's own hold through the idle tail is pending once sent (hold_until_done,
            # end_hold_at_tail, in their own words). Before that only a hold the ledger records may keep the copy: a
            # killed start's, or an earlier serving apply's while its end is to come (fix 6 review I2: never a reused
            # target's alone, so a failure before the hold says none)
            rel.held = hold is not None
            rel.what = earlier.get(hold, START_HOLD) if hold is not None else DEPLOY_HOLD
        elif hold in earlier:
            rel.what = earlier[hold]
        return rel

    def own(self, until: str | None = None) -> None:
        """This apply's hold through the idle tail, recorded before its call (its end put already, for `until`, or
        for the time `until` already has): pending from here, in its own words."""
        self.held, self.ended, self.what = True, True, DEPLOY_HOLD
        if until is not None:
            self.until = until

    @property
    def pending(self) -> bool:
        return self.req is not None and self.held and not self.sent

    def note(self, err: GpuboxError) -> GpuboxError:
        if not self.pending:
            return err
        return noted(err, held_note(self.dep, self.why, by=self.by, what=self.what, until=self.until))

    def send(self, sessions, ledger: Ledger, req: dict | None = None) -> bool:
        """release_hold with these sessions, once (`req`: kept_release's, in place of the plan's release, when the old
        version keeps its own floor). Whether it's released (or there's none pending)."""
        req = req if req is not None else self.req
        if req is not None and not self.sent and self.held:  # nothing held: nothing to release (2026-10-17)
            self.why = release_hold(sessions, ledger, req)
            self.sent = self.why is None
        return not self.pending

    @contextlib.contextmanager
    def on_interrupt(self, sessions, ledger: Ledger) -> Generator[None, None, None]:
        """R1: a Ctrl-C, SIGTERM or SIGHUP anywhere inside (the smoke, the failed smoke's arming, `scaling-armed`)
        while it's pending: one try with the apply's own session (a fresh one would take another AssumeRole while the
        process is stopping), before the phase's interrupted event goes out, so the event says whether the hold
        stays."""
        try:
            yield
        except INTERRUPTS:
            self.send(sessions[:1], ledger)
            raise


@dataclass(frozen=True)
class Previous:
    """What plan.json and deployed.json held before an update in place rewrote them (review R1-3, R2-5). After
    SageMaker kept the old version (`rolled-back`), or gpubox's rollback after a failed smoke, the old Specification
    serves, so the record of what is deployed is put back: DeployedRecord's facts, contract and smoke, the next
    plan's contract warning and the consent card's code diff then follow the version that serves. The ledger's plan
    record stays the new plan's: its wake and window are what the human approved and what was put."""

    dep: str
    plan: dict | None
    deployed: dict | None

    @classmethod
    def read(cls, dep: str) -> Previous:
        return cls(dep, state.last_plan(dep), state.last_deploy(dep))

    def restore(self) -> None:
        """Each file as it was; one that wasn't there stays as the deploy wrote it."""
        if self.plan is not None:
            state.atomic_write_json(state.plan_path(self.dep), self.plan)
        if self.deployed is not None:
            state.atomic_write_json(state.deployed_path(self.dep), self.deployed)


def deploy_billing(phases: Phases, plan: dict, ledger: Ledger | None, release: PendingRelease | None = None) -> None:
    """From here on the endpoint bills: every failure's fix says so, with the rate, and names gpubox down. A Ctrl-C or
    a bug inside a phase (on_stop) also says when scale to zero isn't armed yet (from the ledger); a phase's own
    failure doesn't, since a failed smoke arms it right after its event. While a release is pending (`release`, or
    the plan's own), both say the hold may still be in place."""
    price, rel = plan["price_per_hour"], release or PendingRelease.of(plan)
    phases.on_failure = lambda err: rel.note(still_billing(err, price))
    phases.on_stop = lambda err: rel.note(
        still_billing(err, price, armed=None if ledger is None else scaling_armed(ledger.replay(), plan["deployment"]))
    )


def deploy_phases(plan: dict, emit, ledger: Ledger | None = None, release: PendingRelease | None = None) -> Phases:
    """The deploy's phases. When the plan finds the endpoint live (a redeploy, a replace, or a resume after a kill), it
    bills already, so every failure from the first phase on says so, with the rate, and names gpubox down. A fresh
    deploy starts saying it once create-endpoint has run (deploy calls deploy_billing there)."""
    phases = Phases(emit)
    phases.alternatives = plan.get("alternatives", [])
    phases.region, phases.family = plan.get("region", ""), plan.get("engine", {}).get("family", "")
    live = {r["action"] for r in plan["requests"] if r["kind"] == "endpoint"} & {"none", "delete"}
    if live:  # a replace's old endpoint bills at its own type's rate, which the plan doesn't carry (d1)
        deploy_billing(phases, {**plan, "price_per_hour": None} if "delete" in live else plan, ledger, release)
    return phases


def failure_text(e: Exception, phase: str = "scaling-armed") -> str:
    """One line on why a call failed, for a note (scrubbed: notes reach events, spec 6)."""
    if isinstance(e, ClientError):
        e = from_client_error(phase, e)
    if isinstance(e, GpuboxError):
        return f"{e.code}: {e.cause}"[:300]
    return f"{type(e).__name__}: {scrub(str(e))}"[:300]


@dataclass(frozen=True)
class Arming:
    """What `scaling-armed` sends, from the plan (pure): the scaling creates, the reused scaling to adopt, the warm
    window to put once the scalable target exists (design 3.6), and a legacy wake path to delete after both (G11)."""

    dep: str
    scaling: list[dict]
    reused: list[dict]
    legacy: list[dict]
    window: list[dict]
    warm_s: int | None
    idle: str = "on"  # the setting the plan applies; the ledger records it (start releases to the bounds)
    bounds: tuple[int, int] = (render.MIN_COPIES, render.MAX_COPIES)
    updates: list[dict] = field(default_factory=list)  # a redeploy's in-place scaling changes (reconcile)
    ceiling: int | None = None  # the plan's endpoint config's MaxInstanceCount; the ledger's instance_ceiling
    per_instance: int = 1  # the copies an instance runs; the ledger records it beside the bounds
    slot: int | None = None  # a [models] slot's (render.slot_plan); None: a single model's
    own: bool = False  # the slot's model has its own `scale` (F2): the ledger keeps its bounds apart

    @classmethod
    def of(cls, plan: dict) -> Arming:
        reqs = plan["requests"]
        config = next((r for r in reqs if r["kind"] == "endpoint-config" and r["action"] != "delete"), None)
        variants = config["request"].get("ProductionVariants") if config else None
        ceiling = (variants[0].get("ManagedInstanceScaling") or {}).get("MaxInstanceCount") if variants else None
        return cls(
            plan["deployment"],
            [r for r in reqs if r["kind"] in render.SCALING_KINDS and r["action"] == "create"],
            [r for r in reqs if r["kind"] in render.SCALING_KINDS and r["action"] == "none"],
            legacy_of(plan),
            window_of(plan),
            plan.get("warm_s"),
            plan.get("idle", "on"),
            render.ScalingBounds.from_requests(reqs),
            [r for r in reqs if r["kind"] in render.SCALING_KINDS and r["action"] == "update" and not r.get("step")],
            ceiling,
            plan.get("per_instance", 1),
            plan.get("slot"),
            any(m.get("slot") == plan.get("slot") and "max_copies" in m for m in plan.get("models") or []),
        )


class NotArmed(NamedTuple):
    """Why arming failed, and whether only the warm window's put did (`window_only`): then target tracking releases
    an idle copy, but nothing ends one that traffic keeps warm (the words differ, phases.not_armed_note)."""

    why: str
    window_only: bool = False


def drop_legacy(aws, ledger: Ledger, legacy: list[dict]) -> bool:
    """Delete a legacy wake path (G11), best effort: each delete is tried, and one that fails stays live in the ledger,
    where status warns legacy-wake until the next consented deploy or start removes it (M-13). Whether all went."""
    left = False
    for r in legacy:
        try:
            LedgeredWriter(aws, ledger).delete(r)
        except (GpuboxError, ClientError, BotoCoreError):
            left = True
    return not left


def arm(sessions, ledger: Ledger, arming: Arming, out: PhaseDetail | None = None) -> NotArmed | None:
    """Arm scale to zero with each session in turn (the apply's, then a fresh one where gpubox can make one): the
    scaling first, then the warm window, whose end goes in `out` (the phase detail), and only then a legacy wake path's
    deletes (a deployment from before P6, G11), best effort: a delete that fails never leaves a copy unarmed (I-1), and
    `out` notes the wake path is left. None once armed; else why not, and the ledger records `arming=failed` for
    status (N1)."""
    why, scaled = "no session to arm it with", False
    for get in sessions:
        try:
            a = get()
            LedgeredWriter(a, ledger).adopt_reused([*arming.reused, *arming.updates])
            arm_scaling(
                a,
                ledger,
                arming.scaling,
                arming.dep,
                idle=arming.idle,
                bounds=arming.bounds,
                updates=arming.updates,
                ceiling=arming.ceiling,
                per_instance=arming.per_instance,
                slot=arming.slot,
                own=arming.own,
            )
            scaled = True
            until = put_window(a, ledger, arming.window, arming.warm_s)
        except (GpuboxError, ClientError, BotoCoreError) as e:
            why = failure_text(e)
            continue
        left = not drop_legacy(a, ledger, arming.legacy)
        if out is not None and until is not None:
            out["warm_until"] = until
        if out is not None and left:
            out["legacy_wake_left"] = True
        return None
    ledger.append("setting", key="arming", value="failed")
    return NotArmed(why, window_only=scaled)


def arm_after_failed_smoke(sessions, ledger: Ledger, phases: Phases, arming: Arming) -> NotArmed | None:
    """N1: arm scale to zero before a failed smoke's failure goes out (arm). The attempt's `scaling-armed` has its
    `started` event, then `succeeded` once armed; a failed attempt adds no second `failed` event, since the smoke's
    failure that follows says it."""
    phases.emit.emit("scaling-armed", "started", {})
    detail: PhaseDetail = {"reused": not arming.scaling}
    failed = arm(sessions, ledger, arming, detail)
    if failed is None:
        phases.emit.emit("scaling-armed", "succeeded", detail)
    return failed


RELEASE_DEADLINE_S = 120  # one RegisterScalableTarget, retried while Application Auto Scaling is busy with the target


def mark_released(ledger: Ledger) -> None:
    """After a call that set the scalable target's min copies to 0 (a release, or stop's and start's cap). Any hold
    recorded, a hold through the idle tail whose end is past too: the record then says it's gone."""
    if ledger.replay().settings.get(HOLD_KEY) in HOLDS:
        ledger.append("setting", key=HOLD_KEY, value="released")


def tail_held(ledger: Ledger) -> None:
    """Before a call that holds min copies 1 until an idle tail's end (`held-until`, human, 2026-10-17): recorded
    once while it lasts, so a hold put again (the end put from done, or start's after its smoke) adds no record."""
    if ledger.replay().settings.get(HOLD_KEY) != TAIL_HOLD:
        ledger.append("setting", key=HOLD_KEY, value=TAIL_HOLD)


def release_hold(sessions, ledger: Ledger, release: dict) -> str | None:
    """N5: set the scalable target's min copies back to 0 (start's release, or a deploy's for a hold a killed start
    left), with each session in turn, so scale to zero is armed exactly as before. None once released (the ledger
    records it); else why not, and the ledger records `release-failed` (status says so)."""
    why = "no session to release it with"
    for get in sessions:
        try:
            a = get()
            retry_busy(lambda a=a: call(a, release), deadline=time.monotonic() + RELEASE_DEADLINE_S)
        except (GpuboxError, ClientError, BotoCoreError) as e:
            why = failure_text(e, "release")
            continue
        mark_released(ledger)
        return None
    ledger.append("setting", key=HOLD_KEY, value="release-failed")
    return why


def send_update(aws, req: dict, desired: int) -> tuple[dict, datetime]:
    """UpdateInferenceComponent as roll_call builds it for `desired` live copies; returns what was sent, and when
    the attempt SageMaker accepted began (stamped: review Minor 4). Should the copies have fallen below 2 since that
    Describe, SageMaker refuses the rolling policy with spike K's batch-size 400 (batch_refused): the update goes once
    more without it, SageMaker's default blue/green (review R1-5)."""
    sent = roll_call(req, desired)
    try:
        called = retry_busy(stamped(lambda: call(aws, sent)), deadline=time.monotonic() + RELEASE_DEADLINE_S)
    except ClientError as e:
        if "DeploymentConfig" not in sent["request"] or not batch_refused(e):
            raise
        sent = roll_call(req, 1)
        called = retry_busy(stamped(lambda: call(aws, sent)), deadline=time.monotonic() + RELEASE_DEADLINE_S)
    return sent, called


def roll(
    aws,
    ledger: Ledger,
    phases: Phases,
    plan: dict,
    req: dict,
    *,
    deletes: list[dict],
    release: PendingRelease,
    previous: Previous | None = None,
) -> None:
    """Task 17A's `update-ic` phase, in this order:
    - the live IC checked against the plan (check_live), before any write; its desired copies cap the hold;
    - the window: an earlier one's deletes (I-2), or the plan's own window put first, counted from the update's
      longest end (update_bound_s), so no window the last deploy left (Min 0 / Max 0, which overrides the hold's
      MinCapacity: spike S4) ends during the update, its smoke or its rollback (review R1-2, R2-6); scaling-armed puts
      it again from the smoke's end;
    - the hold, recorded `held-update` before its call (as start's is: a kill leaves the record);
    - a Describe after the hold (check_live again: the live DesiredCopyCount at call time), then UpdateInferenceComponent
      (send_update: the rolling policy only at 2 or more desired copies);
    - the wait for SageMaker's verdict (roll_wait).
    Any error before SageMaker accepted the update releases the hold to the min copies the plan read (kept_release:
    SageMaker changed nothing, review R1-4), and so does a verdict where SageMaker kept a version; after `rolled-back`
    the record is put back too (`previous`), and after a refusal or any stop before the update was being sent (a
    Ctrl-C too: review Minor 7, N5). A timeout keeps the hold, since SageMaker may still be updating."""
    hold, back = render.step_of(plan["requests"], render.HOLD), render.step_of(plan["requests"], render.ROLLBACK)
    if back is None or hold is None:  # render._rolled renders both: a plan without them isn't an update in place
        raise GpuboxError(
            "preflight",
            "plan-changed",
            "the approved update in place has no rollback or hold request",
            "plan again and approve the new plan",
        )
    unhold = kept_release(plan)
    with phases.run("update-ic") as out:
        live, begin, failing = 0, datetime.now(timezone.utc), ""
        try:
            for step, r, on_fail in roll_steps(plan, req, deletes):
                failing = on_fail  # read by the except below
                if step == "check":  # the live DesiredCopyCount at call time caps the hold and sizes the update
                    live = check_live(describe(aws, "inference-component", req["name"]), back)
                elif step == "delete":
                    LedgeredWriter(aws, ledger).delete(r)
                elif step == "window":
                    begin = datetime.now(timezone.utc) + timedelta(seconds=update_bound_s(req, back))
                    put_window(aws, ledger, window_of(plan), plan.get("warm_s"), now=begin)
                elif step == "end":  # an earlier serving apply's hold end can't drop min copies mid-update (2026-10-17)
                    release.until, release.ended = put_idle_from(aws, ledger, r, idle_from_at(plan, begin)), True
                elif step == "held":
                    ledger.append("setting", key=HOLD_KEY, value="held-update")
                    release.held = True
                elif step == "hold":
                    sent_hold = live_hold(r, live)
                    retry_busy(lambda h=sent_hold: call(aws, h), deadline=time.monotonic() + RELEASE_DEADLINE_S)
                else:
                    sent, called = send_update(aws, r, live)
        except BaseException as e:
            if failing in {"keep-old", "sending"}:  # nothing changed in SageMaker: the old version keeps its floor
                kept_old(aws, ledger, phases, plan, unhold, release)
            if not isinstance(e, (GpuboxError, ClientError, BotoCoreError, *INTERRUPTS)):
                raise
            if failing == "rewindow":
                window_from_now(aws, ledger, plan)
            # Review Minor 7, N5: refused, or stopped (a Ctrl-C too) before the update was being sent, so the old
            # version serves: so does the record of it. A lost connection or a Ctrl-C on the update's own call may
            # come after SageMaker accepted it: those keep the record, and the next plan reads the live IC
            if previous is not None and not (failing == "sending" and isinstance(e, (BotoCoreError, *INTERRUPTS))):
                previous.restore()
            raise
        try:
            out.update(roll_wait(aws, phases, plan, sent, new=spec_of(req), old=spec_of(back), called=called))
        except GpuboxError as e:
            if e.code != "timeout":
                kept_old(aws, ledger, phases, plan, unhold, release)
            if e.code == "rolled-back" and previous is not None:
                previous.restore()
            raise
        out["rolling"] = "DeploymentConfig" in sent["request"]


def roll_steps(plan: dict, req: dict, deletes: list[dict]) -> list[tuple[str, dict, str]]:
    """roll's order (pure), each step with what a failure in it does: the live IC checked first (check_live), an
    earlier window's deletes (I-2), the plan's window put from the update's longest end (update_bound_s), then the
    hold's end, whose failure puts that window again from now (`rewindow`); from the hold's record on, a failure
    puts the old floor back (`keep-old`: kept_old), as does a refusal of the update itself (`sending`, where a lost
    answer keeps the record of what is deployed). The hold is sent at the live copies (live_hold), the IC checked again
    after it, then the update."""
    hold = render.step_of(plan["requests"], render.HOLD) or {}
    at = render.step_of(plan["requests"], render.RELEASE_AT)
    return [
        ("check", {}, ""),
        *[("delete", r, "") for r in deletes],
        ("window", {}, ""),
        *([("end", at, "rewindow")] if at is not None else []),
        ("held", {}, "keep-old"),
        ("hold", hold, "keep-old"),
        ("check", {}, "keep-old"),
        ("update", req, "sending"),
    ]


def roll_wait(
    aws, phases: Phases, plan: dict, sent: dict, *, new: dict, old: dict, called: datetime, phase: str = "update-ic"
) -> PhaseDetail:
    """Poll the IC and its endpoint every POLL_S for SageMaker's verdict (roll_outcome, on the whole Specification),
    at most roll_wait_s from the call; no verdict counts before the update began (began: Updating seen, or modified
    after `called`). A progress line once a minute (Ticker(60)) with the endpoint's instances; the new copy's first
    engine-fatal log line is kept for the error (StartWatch) and never raised on, since SageMaker keeps the old copy
    by itself (spike K: the line came about 5 min before its verdict). The detail: seconds, and the most instances
    seen."""
    dep = plan["deployment"]
    n = render.ResourceNames.of(dep)
    t0, tick, seen, most, first, limit = time.monotonic(), Ticker(60), False, 0, None, roll_wait_s(sent)
    watch = StartWatch(now_ms(), engine=plan_engine(plan))
    while True:
        d = describe(aws, "inference-component", n.ic)
        ep = describe(aws, "endpoint", n.endpoint) or {}
        seen = seen or began(d, called)
        count = next(iter(ep.get("ProductionVariants") or []), {}).get("CurrentInstanceCount") or 0
        most = max(most, count)
        verdict = roll_outcome(
            d,
            ep.get("EndpointStatus"),
            new=new,
            old=old,
            seen_updating=seen,
            elapsed=time.monotonic() - t0,
            limit=limit,
        )
        if verdict != "updating":
            break
        if first is None and watch.due():
            with contextlib.suppress(ClientError, BotoCoreError):  # an unreadable log never stops the wait
                first = watch.add(fetch(aws, dep, watch.cursor, watch.seen))
        if tick():
            phases.progress(phase, f"updating, {count} instance(s), {(time.monotonic() - t0) / 60:.0f} min")
        time.sleep(POLL_S)
    if verdict == "done":
        return {"seconds": round(time.monotonic() - t0, 1), "instances": most}
    raise roll_error(verdict, d, first=first, limit=limit, logs_tail=tail(aws, dep))


def roll_back(aws, ledger: Ledger, phases: Phases, plan: dict) -> str | None:
    """Task 17A: after a failed smoke on an update in place, the plan's rollback (the Specification the plan read,
    render.ROLLBACK) sent as a second update and waited out as the update was (roll_wait, phase rollback-ic), while the
    hold still keeps the copy and update-ic's first window still covers it. None for a plan with none (a create or a
    recreate); else the note the smoke's error carries. Its `started` event, then `succeeded` once the previous version
    is back; a failed attempt adds no `failed` event, since the smoke's failure that follows says it (as
    arm_after_failed_smoke does). `ledger`: the hold's record stays as roll wrote it (the release follows)."""
    back = render.step_of(plan["requests"], render.ROLLBACK)
    if back is None:
        return None
    rolled = next(r for r in plan["requests"] if r["api"] == render.ROLL_API and not r.get("step"))
    phases.emit.emit("rollback-ic", "started", {})
    try:
        d = describe(aws, "inference-component", back["name"])
        sent, called = send_update(aws, back, copy_counts(d)[1] if d else 1)
        detail = roll_wait(
            aws, phases, plan, sent, new=spec_of(back), old=spec_of(rolled), called=called, phase="rollback-ic"
        )
    except (GpuboxError, ClientError, BotoCoreError) as e:
        return (
            f"gpubox's rollback to the previous version failed too ({failure_text(e, 'rollback-ic')}): the new "
            "version still serves"
        )
    detail["rolling"] = "DeploymentConfig" in sent["request"]
    phases.emit.emit("rollback-ic", "succeeded", detail)
    return ROLLED_BACK


def not_armed_error(dep: str, why: str, price, *, window_only: bool = False, until: str | None = None) -> GpuboxError:
    """O-b: scale to zero couldn't be armed after a smoke that passed. The copy serves, but nothing releases it; or
    (`window_only`) target tracking is armed and only the warm window couldn't be set: then `until`, start's first
    window's end, still ends the copy (N-2)."""
    what = "its warm window couldn't be set" if window_only else "scale to zero couldn't be armed"
    note = not_armed_note(dep, why, when="once the smoke passed", window_only=window_only, until=until)
    return GpuboxError(
        "preflight",
        "scaling-not-armed",
        f"the smoke passed, but {what} ({why})",
        f"{note}. {BILLING_NOTE} at {hourly(price)} while the copy is up; `gpubox down` removes it",
    )


def held_error(
    dep: str, why: str, price, *, after: str, what: str = START_HOLD, until: str | None = None
) -> GpuboxError:
    """N5: a hold that couldn't be released once the smoke passed: the copy serves, but target tracking can't release
    it, so it bills around the clock, or until its scheduled end (`until`, fix 6 review I2). `what`: the hold's words
    (an update in place's own, Task 17A)."""
    return GpuboxError(
        "preflight",
        "scaling-not-armed",
        f"{after}, but the hold on its copy (min 1 copy) couldn't be released ({why})",
        f"{held_note(dep, why, what=what, until=until)}. {BILLING_NOTE} at {hourly(price)} while the copy is up",
    )


def raise_floor(
    aws, floor: Sequence[dict], dep: str, progress: Callable[[str], None] | None = None, slot: int | None = None
) -> None:
    """A redeploy's raised floor (render.reconcile's `wait_copies` update, say demo to warm at 0 copies): set it and
    wait for the copy it brings, so the smoke that follows finds one. Each is an upsert, retried while Application Auto
    Scaling is busy. arming.updates keeps it too: arm_scaling sends it again (cheap when it landed) if this call failed, and the ledger records the floor only after that, so it never claims one AWS lacks.
    An update without `wait_copies` (arm_scaling's other in-place updates) is only sent."""
    from gpubox.targets.sagemaker.lifecycle import DEADLINE_S, settle  # lifecycle imports apply

    n = render.ResourceNames.of(dep, slot)
    arn_of = policy_arns(aws)
    for step, req in floor_steps(floor):
        if step == "send":  # an alarm's update (idle_after changed) needs its policy's ARN, like arm_scaling's create
            r = fill_alarm_actions(req, n, arn_of)
            retry_busy(lambda r=r: call(aws, r), deadline=time.monotonic() + RELEASE_DEADLINE_S)
        else:
            settle(aws, n.ic, time.monotonic() + DEADLINE_S["start"], **req, progress=progress)


def floor_steps(floor: Sequence[dict]) -> list[tuple[str, dict]]:
    """raise_floor's order (pure): each update sent, then, for a raised floor (`wait_copies`), the wait for at least
    its copies (a rising floor of k copies a node may overshoot under load), so the smoke after finds one."""
    return [
        step
        for req in floor
        for step in [
            ("send", req),
            *([("settle", {"copies": req["wait_copies"], "at_least": True})] if req.get("wait_copies") else []),
        ]
    ]


def smoke_and_arm(
    aws,
    ledger: Ledger,
    phases: Phases,
    plan: dict,
    *,
    reconnect=None,
    release: PendingRelease | None = None,
    previous: Previous | None = None,
) -> None:
    """The deploy's smoke, then scale to zero armed. The smoke waits at most SMOKE_DEADLINE_S (the role session renews
    itself). A failed smoke, or one that crashed (O-a), arms scale to zero first (arm_after_failed_smoke),
    so its one failed event says whether the copy is released when idle or bills around the clock, with the fix that
    releases it. Arming after a smoke that passed gets the same fresh session and the same fix (O-b). A hold that a
    killed start left on the reused scalable target (render.reconcile adds its release, `release`) is released after
    either, and after a Ctrl-C, SIGTERM or SIGHUP anywhere in these two phases too: one try with the apply's own
    session, as start's is (R1). Until it's released, each phase's failure says the hold may be in place. Arming
    includes the warm window, and a legacy wake path's removal (Arming), on either path. A failed smoke on an update in
    place (Task 17A) sends the plan's rollback first (roll_back), and once the previous version serves again the
    record of what is deployed is put back (`previous`). Human, 2026-10-17: at a floor of 0 an unchanged deploy holds
    its serving copy from before the smoke (hold_until_done), and a deploy whose smoke passed keeps the hold until done
    plus the idle tail (end_hold_at_tail) instead of releasing it; a failed one releases at once."""
    dep, n = plan["deployment"], render.ResourceNames.of(plan["deployment"], plan.get("slot"))
    arming = Arming.of(plan)
    floor = [r for r in arming.updates if r.get("wait_copies")]  # a raised floor in place (render.reconcile, E-6)
    rel, price = release or PendingRelease.of(plan), plan["price_per_hour"]
    sessions = [lambda: aws, *([reconnect] if reconnect is not None else [])]
    req = smoke_of(plan)
    stop = phases.on_stop or phases.on_failure
    phases.on_stop = lambda err: rel.note(stop(err) if stop else err)
    with phases.run("smoke") as out, rel.on_interrupt(sessions, ledger):
        try:
            for step in smoke_steps(plan):
                if step == "hold":
                    hold_until_done(
                        aws,
                        ledger,
                        plan,
                        rel,
                        bound_s=SMOKE_DEADLINE_S + RELEASE_DEADLINE_S + WINDOW_PUT_S,
                        progress=smoke_progress(phases),
                    )
                elif step == "floor":
                    raise_floor(aws, floor, dep, smoke_progress(phases), plan.get("slot"))
                else:
                    out.update(
                        smoke(
                            aws,
                            Endpoint(n.endpoint, n.ic, engine=plan_engine(plan)),
                            req,
                            deadline_s=SMOKE_DEADLINE_S,
                            progress=smoke_progress(phases),
                        )
                    )
        except Exception as e:  # a GpuboxError, or a crash (O-a): either way the copy bills, so arm first
            if isinstance(e, GpuboxError) and e.code == "load-failed" and not e.logs_tail:
                with contextlib.suppress(GpuboxError):  # a session that ran out can't read the logs either
                    e.logs_tail = tail(aws, dep)
            # Task 17A: a failed smoke on an update in place sends the plan's rollback first, while the hold keeps the
            # copy; a crash doesn't (the smoke never judged the new version), nor a Ctrl-C (not an Exception). Once the
            # previous version serves again, so does the record of it (review R1-3)
            back = roll_back(aws, ledger, phases, plan) if isinstance(e, GpuboxError) else None
            if back is not None and isinstance(e, GpuboxError):
                noted(e, back)
                if back == ROLLED_BACK and previous is not None:
                    previous.restore()
            failed = arm_after_failed_smoke(sessions, ledger, phases, arming)
            note = (
                armed_note(plan.get("idle_tail"), bounds=arming.bounds, per_instance=plan.get("per_instance", 1))
                if failed is None
                else not_armed_note(dep, failed.why, window_only=failed.window_only)
            )
            if not rel.send(sessions, ledger) and failed is None:
                note = None  # armed means little while the hold stays: rel.note says the hold; unarmed, both are said
            phases.on_failure = lambda err: rel.note(
                noted(still_billing(err, price), note) if note else still_billing(err, price)
            )
            phases.on_stop = phases.on_failure
            raise
    with phases.run("scaling-armed") as out, rel.on_interrupt(sessions, ledger):
        failed = arm(sessions, ledger, arming, out)
        # review Minor 6: the release before either error, so an arming failure never also keeps the hold (its note
        # comes only if the release failed too: PendingRelease.note, through on_failure). Armed, a deploy at a floor
        # of 0 keeps its copy held until done + the idle tail instead (human, 2026-10-17: end_hold_at_tail)
        released = True
        for step in armed_steps(failed is None):
            if step == "release":
                released = rel.send(sessions, ledger)
            elif step == "tail-hold":
                released = end_hold_at_tail(sessions, ledger, plan, rel, out)
            elif step == "not-armed" and failed is not None:
                raise not_armed_error(dep, failed.why, price, window_only=failed.window_only)
            elif step == "held" and not released:
                raise held_error(
                    dep,
                    rel.why or "no session to release it with",
                    price,
                    after="scale to zero is armed",
                    what=rel.what,
                    until=rel.until,
                )
        out["reused"] = not arming.scaling


def smoke_steps(plan: dict) -> list[str]:
    """The smoke phase's order (pure): an unchanged deploy's copy held from before its smoke (serving_target,
    human 2026-10-17), then a raised floor and its wait (raise_floor: the smoke meets 0 copies otherwise), then the
    smoke."""
    return [*(["hold"] if serving_target(plan) else []), "floor", "smoke"]


def armed_steps(armed: bool) -> list[str]:
    """scaling-armed's order once arm returned (pure). Armed: the hold kept until done plus the idle tail
    (end_hold_at_tail), then held_error when it couldn't be released either. Not armed: the release first (review
    Minor 6: an arming failure never also keeps the hold), then scaling-not-armed."""
    return ["tail-hold", "held"] if armed else ["release", "not-armed"]


def serving_target(plan: dict) -> bool:
    """Whether a deploy holds a copy that already serves before its smoke (pure): a hold through the idle tail
    (render.tail_hold) on a reused scalable target, outside an update in place (roll holds its own before the update).
    A first deploy, or a recreate, has no target until scaling-armed, which holds its new copy there: a recreate's
    target delete comes before its create, so the target is the one request that isn't a delete (render.ScalingBounds's)."""
    reqs = plan["requests"]
    target = next(
        (r for r in reqs if r["kind"] == "scalable-target" and not r.get("step") and r["action"] != "delete"), None
    )
    return (
        target is not None
        and target["action"] != "create"
        and render.step_of(reqs, render.RELEASE_AT) is not None
        and render.step_of(reqs, render.ROLLBACK) is None
    )


def hold_wait(hold: dict) -> tuple[int, int]:
    """How long a deploy's waking hold waits, and for how many copies: the hold's own min copies (pure; (0, 0): it
    wakes nothing)."""
    from gpubox.targets.sagemaker.lifecycle import DEADLINE_S  # lifecycle imports apply

    return (DEADLINE_S["start"], int(hold["request"]["MinCapacity"])) if hold.get("wakes") else (0, 0)


def tail_floor(plan: dict) -> int:
    """The min copies the hold through the idle tail keeps (pure): one instance's, never over the plan's max (after
    arming the target's Max is the plan's)."""
    return min(int(plan.get("per_instance", 1)), render.ScalingBounds.from_requests(plan["requests"])[1])


def hold_steps(
    plan: dict, hold: dict, *, end_s: float | None, wait: tuple[int, int] = (0, 0), from_done: bool = False
) -> list[tuple[str, dict]]:
    """A hold through the idle tail, in order (pure; fix 6 review I1): its end first, `end_s` past now (None: this
    apply put it already), so a kill in the hold's call still leaves an end; then the record (`held-until`); then the
    hold's call; then, for a hold that wakes a copy (hold_wait), the wait for it, `wait` = (seconds, copies), at least
    that many (a wake step may add copies); then (`from_done`) the end again, from done. No release-at: the call alone."""
    at = render.step_of(plan["requests"], render.RELEASE_AT)
    if at is None:
        return [("hold", hold)]
    seconds, copies = wait
    return [
        *([("end", {"req": at, "after_s": end_s + seconds})] if end_s is not None else []),
        ("held", {}),
        ("hold", hold),
        *([("settle", {"after_s": seconds, "copies": copies, "at_least": True})] if seconds else []),
        *([("end", {"req": at, "after_s": 0})] if from_done else []),
    ]


def tail_steps(plan: dict, *, ended: bool) -> list[tuple[str, dict]]:
    """end_hold_at_tail's hold (pure): one instance's copies (tail_floor; an update in place's HOLD keeps the live
    copies), its end first unless this apply put one (`ended`), past the hold's longest call, and again from done."""
    hold = render.step_of(plan["requests"], render.HOLD) or {}
    hold = {**hold, "request": {**hold.get("request", {}), "MinCapacity": tail_floor(plan)}}
    return hold_steps(plan, hold, end_s=None if ended else RELEASE_DEADLINE_S, from_done=True)


def run_hold(
    aws,
    ledger: Ledger,
    plan: dict,
    steps: list[tuple[str, dict]],
    release: PendingRelease | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[str | None, datetime]:
    """Run hold_steps' steps in their order; `release` (None for idle's) follows the end and owns the hold once it is
    recorded. Returns the last end put (None: none) and the time it counts from."""
    from gpubox.targets.sagemaker.lifecycle import settle  # lifecycle imports apply

    until, at = None, datetime.now(timezone.utc)
    for step, r in steps:
        if step == "end":
            at = datetime.now(timezone.utc) + timedelta(seconds=r["after_s"])
            until = put_idle_from(aws, ledger, r["req"], idle_from_at(plan, at))
            if release is not None:
                release.until, release.ended = until, True
        elif step == "held":
            tail_held(ledger)  # before the hold's call: a kill leaves the record
            if release is not None:
                release.own()
        elif step == "hold":
            retry_busy(lambda r=r: call(aws, r), deadline=time.monotonic() + RELEASE_DEADLINE_S)
        else:  # Application Auto Scaling brings the copy up in its own activity: the smoke meets 0 copies otherwise
            ic = render.ResourceNames.of(plan["deployment"], plan.get("slot")).ic
            settle(
                aws, ic, time.monotonic() + r["after_s"], copies=r["copies"], at_least=r["at_least"], progress=progress
            )
    return until, at


def hold_until_done(
    aws,
    ledger: Ledger,
    plan: dict,
    release: PendingRelease,
    *,
    bound_s: float,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Human, 2026-10-17: a copy that serves before the apply is held (min copies: one instance's, capped) from before
    its smoke. The hold's end goes first, past this apply's longest run plus the idle tail, so an end an earlier apply
    put can't drop min copies in the middle of this one, and a killed apply's hold still ends; the hold is recorded
    (`held-until`, and PendingRelease.own) before its call, as start's is. Once the apply is done end_hold_at_tail puts
    the end again, from then. A hold that wakes a copy (render.reconcile at 0 copies: `wakes`) waits for it, as raise_floor does,
    and its end goes past that wait too (final review apply.1)."""
    hold = render.step_of(plan["requests"], render.HOLD)
    if hold is None or render.step_of(plan["requests"], render.RELEASE_AT) is None:
        return
    run_hold(aws, ledger, plan, hold_steps(plan, hold, end_s=bound_s, wait=hold_wait(hold)), release, progress)


def end_hold_at_tail(sessions, ledger: Ledger, plan: dict, release: PendingRelease, out: PhaseDetail) -> bool:
    """Human, 2026-10-17 ("we should wait for the deployment to be done before doing anything"): an apply that ends
    serving at a floor of 0 (render.tail_hold) keeps one instance's copies and puts its end (render.release_at) at done
    plus the idle tail to 0 copies, so no copy scales to zero before the tail the card states, however soon it follows
    the last apply: the scale-in alarm counts from the IC's first copy, and an update in place or an unchanged deploy
    keeps the IC. With each session in turn, as the release is, in this order (fix 6 review I1, as hold_until_done,
    roll and start do):
    - the end first, past the hold's longest call, unless this apply put one already (hold_until_done, roll), so a
      kill, a lost answer or a Ctrl-C in the hold's call still leaves an end;
    - the hold recorded (`held-until`, and PendingRelease.own: a failure from here releases it at once);
    - the hold (one instance's copies, tail_floor: a first deploy's, or a recreate's, is sent only here; arming may
      have set the target's floor again for the others);
    - the end again, from done, which `out` gets (`idle_from`);
    - the warm window again from done too when the one arming put would end first (window_again, review M7), best
      effort once the hold is in place (re-review N1).
    None of it put: released at once (`release`, the plan's RELEASE), as before 2026-10-17, and `release.warnings`
    says why (review M4: the result warns). A plan with no release-at sends only `release`. Whether nothing is still
    held but the hold the end ends."""
    if (
        render.step_of(plan["requests"], render.HOLD) is None
        or render.step_of(plan["requests"], render.RELEASE_AT) is None
    ):
        return release.send(sessions, ledger)
    why = "no session to hold it with"
    for get in sessions:
        try:
            a = get()
            held, done = run_hold(a, ledger, plan, tail_steps(plan, ended=release.ended), release)
            if held is not None:
                out["idle_from"] = held
        except (GpuboxError, ClientError, BotoCoreError) as e:
            why = failure_text(e)
            out.pop("idle_from", None)
            continue
        release.sent = True  # held on purpose: its end is put
        window_again(a, ledger, plan, release, out, done)
        return True
    release.warnings.append(unheld_warning(plan, why))
    return release.send(sessions, ledger)


def window_again(aws, ledger: Ledger, plan: dict, release: PendingRelease, out: PhaseDetail, done: datetime) -> None:
    """Review M7: the warm window again from done when the one arming put would end the copy first (window_ends_first).
    Best effort (fix 6 re-review N1): the hold and its end are in place, so a put that fails keeps them, releases
    nothing, and the result warns, naming the window (window_warning)."""
    until = out.get("warm_until")
    if until is None or not window_ends_first(until, idle_from_at(plan, done)):
        return
    try:
        if (again := put_window(aws, ledger, window_of(plan), plan.get("warm_s"), now=done)) is not None:
            out["warm_until"] = again
    except (GpuboxError, ClientError, BotoCoreError) as e:
        release.warnings.append(window_warning(plan, until, failure_text(e)))


def model_dir_step(r: dict, out: PhaseDetail, *, dep: str, plan: dict, aws, s3, ledger: Ledger, app_dir) -> None:
    """One model-dir request inside the `bundle` phase (Task 15): the bundle is re-made from the planned `Dir` and its
    sha256 checked against the plan's, and the deps file against the sha plan hashed, both before the lease is written
    (so an app/ edited after the approval leaves no model-dir lease). Then record, lease, and build the prefix (the
    manifest last) or reuse it (blob_step, like every shared blob)."""
    q = r["request"]
    extra = {"contract.json": contract_dumps(plan["contract"])} if plan.get("contract") else None
    if job := next((x["request"] for x in plan["requests"] if x["kind"] == "training-job"), None):
        from gpubox.targets.sagemaker.train import launch_extra  # train imports this module

        extra = launch_extra(job["ResourceConfig"]["InstanceCount"])  # a run's code: train/ and its launcher
    b = bundles.build(app_dir / q.get("Dir", "app"), extra=extra)
    if b.sha256 != q["Bundle"]:
        raise GpuboxError(
            "preflight",
            "plan-changed",
            f"{q.get('Dir', 'app')}/ changed after the plan was approved",
            "plan again and approve the new plan",
        )
    hit = deps.verified(q["DepsLock"], q["Deps"]) if r["action"] == "create" and q.get("Deps") else None
    ledger.append("blob", bucket=q["Bucket"], prefix=q["Prefix"], content_hash=b.sha256, role="model-dir")
    leases.LeaseStore(s3, q["Bucket"]).put(q["Lease"], dep, plan["plan_hash"])
    if blob_step("model-dir", r["action"], lambda: describe(aws, "model-dir", r["name"]) is not None) != UPLOAD:
        out["reused"] = True
        return
    digest = q["Prefix"].removeprefix(model_dir.PREFIX).rstrip("/")
    out.update(
        model_dir.ModelDir(s3, q["Bucket"], model_dir.prefix(digest)).build(
            digest=digest,
            bundle=b,
            deps_path=hit.path if hit else None,
            weights_prefix=q.get("Weights"),
            files=q.get("Files") or [],
            run_prefix=q.get("Run"),  # deploy --from-run (Task 11b): the run's output, as the gate read it
            run_files=[(name, etag) for name, etag in q.get("RunFiles") or []],
            extras=[(e["Name"], e["Weights"], e["Files"]) for e in q.get("Extras") or []],
        )
    )


def stage_weights(phases: Phases, plan: dict, reqs: list[dict], *, s3, ledger: Ledger) -> None:
    """The `stage-weights` phase of a deploy or a train: each weights request (`reqs`) leased, then staged or
    reused; with none (no model), one phase whose detail says it was skipped."""
    with phases.run("stage-weights") as out:
        if not reqs:  # a blank app (init --blank): no model, nothing to stage
            out["skipped"] = WEIGHTS_SKIPPED
        for r in reqs:
            out.update(stage_one(r, plan, s3=s3, ledger=ledger))


def bundle_phases(phases: Phases, plan: dict, reqs: list[dict], *, aws, s3, ledger: Ledger, app_dir) -> None:
    """The deploy's `bundle` phase: each bundle request's upload or reuse, or, with none (vLLM and TEI serve the model
    with no app code), one `bundle` phase whose detail says it was skipped, so the flow's phase list stays complete.
    That one makes no AWS call."""
    dep = plan["deployment"]
    if not reqs:
        with phases.run("bundle") as out:
            out["skipped"] = BUNDLE_SKIPPED
    for r in reqs:
        with phases.run("bundle") as out:
            if r["kind"] == "model-dir":  # Task 15: the app's files, deps and weights as one prefix
                model_dir_step(r, out, dep=dep, plan=plan, aws=aws, s3=s3, ledger=ledger, app_dir=app_dir)
                continue
            # The bundle plan hashed: the code dir (app/ unless Dir) and the contract.json plan built from the contract consent approved.
            extra = {"contract.json": contract_dumps(plan["contract"])} if plan.get("contract") else None
            q = r["request"]
            if (plan.get("contract") or {}).get("engine") == "sglang":  # gpubox's own adapter, never the app dir
                b, what = bundles.adapter_bundle(), "gpubox's SGLang adapter"
            else:
                b, what = bundles.build(app_dir / q.get("Dir", "app"), extra=extra), f"{q.get('Dir', 'app')}/"
            if b.sha256 != q["Sha256"]:
                raise GpuboxError(
                    "preflight",
                    "plan-changed",
                    f"{what} changed after the plan was approved",
                    "plan again and approve the new plan",
                )
            ledger.append("blob", bucket=q["Bucket"], prefix=q["Key"], content_hash=b.sha256, role="bundle")
            leases.LeaseStore(s3, q["Bucket"]).put(q["Lease"], dep, plan["plan_hash"])
            if blob_step("bundle", r["action"], lambda r=r: describe(aws, "bundle", r["name"]) is not None) == UPLOAD:
                out.update(bundles.upload(s3, q["Bucket"], b))
            else:
                out["reused"] = True


def ic_deletes(reqs: list[dict], legacy: list[dict]) -> list[dict]:
    """The deletes `create-ic` runs: a plan's delete requests except a legacy wake path's (Arming's) and a model
    prefix's release (run after ready: teardown.run_release)."""
    return [r for r in reqs if r["action"] == "delete" and r not in legacy and r.get("step") != render.RELEASE_PREFIX]


def ic_section(
    aws,
    ledger: Ledger,
    phases: Phases,
    plan: dict,
    *,
    deletes: list[dict],
    replaced: bool,
    zero: bool,
    release: PendingRelease,
    previous: Previous | None,
) -> None:
    """The deploy's IC: updated in place (roll), or its deletes, its create and its wait (create-ic, container-start,
    model-load, ic-in-service); reused, each phase says so."""
    dep = plan["deployment"]
    ic_req = next(
        r
        for r in plan["requests"]
        if r["kind"] == "inference-component" and r["action"] != "delete" and not r.get("step")
    )  # never the rollback
    if ic_req["api"] == render.ROLL_API:  # Task 17A: the serving IC updated in place, no create-ic
        roll(aws, ledger, phases, plan, ic_req, deletes=deletes, release=release, previous=previous)
        return
    with phases.run("create-ic") as out:
        # Review R1-7: a recreate planned at 0 copies told the human nothing serving goes down, so a copy a call
        # woke since the plan is never deleted
        if zero and any(r["kind"] == "inference-component" for r in deletes):
            try:
                check_idle(describe(aws, "inference-component", ic_req["name"]))
            except (GpuboxError, ClientError, BotoCoreError, *INTERRUPTS):  # nothing deleted: the old IC serves
                if previous is not None:
                    previous.restore()
                raise
        # M1a redeploy: scaling first, then the IC (each waits for "not found"); and an earlier window this plan has
        # none for (I-2: render.unrendered)
        writer = LedgeredWriter(aws, ledger)
        for r in deletes:
            writer.delete(r)
        recreated = replaced or any(r["kind"] == "inference-component" for r in deletes)
        ic_since = now_ms()  # streams from before this create belong to an older IC
        if ic_req["action"] == "create":  # a recreated IC reuses gpubox-<id> only once the old one is gone
            (writer.create_fresh if recreated else writer.create)(ic_req)
        writer.adopt_reused([ic_req])
        out.update(recreated=recreated, reused=ic_req["action"] == "none")
    if ic_req["action"] == "create":
        wait_ic(
            aws,
            ledger,
            ic_req,
            phases,
            dep=dep,
            gpu=getattr(instances.load().get(plan["instance_type"]), "gpu", None) is not None,  # unknown: not a GPU
            since_ms=ic_since,
            engine=plan_engine(plan),  # S3: the hashed contract's engine, as the smoke and status read it
        )
    else:
        for phase in ("container-start", "model-load", "ic-in-service"):
            with phases.run(phase) as out:
                out["reused"] = True


def put_log_groups(aws, ledger: Ledger, reqs: list[dict]) -> None:
    """[logs] (spec 2026-11-09): each `create` made with its tags (one SageMaker made first is adopted), then the
    retention put on every `create` and `update` (render.log_group_request)."""
    writer = LedgeredWriter(aws, ledger)
    for r in reqs:
        if r["action"] == "create":
            writer.create(r)
        if r["action"] in {"create", "update"}:
            aws.client("logs").put_retention_policy(logGroupName=r["name"], retentionInDays=r["retention_days"])
    writer.adopt_reused(reqs)


def deploy(plan: dict, emit, *, aws: OperatorAws, app_dir, reconnect=None) -> dict:
    """Run a deploy plan. The bundle is built in memory from app/ (safe reads), and its sha256 must be the plan's
    (R1): an edit to app/ after the approval fails `plan-changed`, and the bytes uploaded are the bytes hashed.
    `reconnect` makes a fresh operator session for arming scale to zero (and a release) after the smoke when the
    apply's is gone (lifecycle.fresh_session, N1)."""
    dep, reqs = plan["deployment"], plan["requests"]
    n = render.ResourceNames.of(dep, 0 if plan.get("models") else None)
    ledger = Ledger(state.ledger_path(dep))
    writer = LedgeredWriter(aws, ledger)
    # Task 17A: what plan.json and deployed.json held before an update in place (or a zero-copies recreate, review
    # Minor 7) rewrites them, put back once the previous version serves again (review R1-3), or still does
    zero = ((plan.get("engine") or {}).get("availability") or {}).get("update_reason") == "zero-copies"
    previous = Previous.read(dep) if render.step_of(reqs, render.ROLLBACK) or zero else None
    writer.record_plan(plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    record_deployed(plan)
    state.update_deployment(dep, account=plan["account"], region=plan["region"], state="deploying")
    st = ledger.replay()  # a hold the ledger records (N5): a killed start's, or an earlier update's (Task 17A)
    hold = st.settings.get(HOLD_KEY) if st.holds() else None  # an earlier serving apply's while its end is to come
    end = st.hold_end()
    release = PendingRelease.of(plan, hold=hold, until=now_ts(end) if end is not None else None)
    phases, s3, t0 = deploy_phases(plan, emit, ledger, release), aws.client("s3"), time.monotonic()
    rel_all: list[PendingRelease] = []
    of = lambda kind: [r for r in reqs if r["kind"] == kind and r["action"] != "delete"]  # noqa: E731
    stage_weights(phases, plan, of("weights"), s3=s3, ledger=ledger)
    bundle_phases(phases, plan, of("bundle") + of("model-dir"), aws=aws, s3=s3, ledger=ledger, app_dir=app_dir)
    for phase, kind in (("create-model", "model"), ("create-endpoint-config", "endpoint-config")):
        with phases.run(phase) as out:
            if kind == "endpoint-config":  # [logs]: before the endpoint, so SageMaker never makes them untagged
                put_log_groups(aws, ledger, of("log-group"))
            todo = [r for r in of(kind) if r["action"] == "create"]
            for r in todo:
                writer.create(r)
            writer.adopt_reused(of(kind))  # a killed run's intent for what it made: `created` once found
            out["reused"] = not todo
            if kind == "model":
                writer.record_images(of(kind))
    legacy = legacy_of(plan)  # a legacy wake path goes in scaling-armed (Arming), not with the IC
    deletes = ic_deletes(reqs, legacy)
    replaced = any(r["kind"] == "endpoint" for r in deletes)  # d1: render._reconcile's replace
    with phases.run("create-endpoint") as out:
        if replaced:  # the old scaling, IC and endpoint, in the plan's order, each waited out to "not found"
            for r in deletes:
                writer.delete(r)
            deletes = []
            out["recreated"] = True  # an existing PHASE_DETAIL key (events.py:202): no schema change
        for r in of("endpoint"):
            if r["action"] == "create":
                (writer.create_fresh if replaced else writer.create)(r)
        writer.adopt_reused(of("endpoint"))
        # From here on the endpoint exists: every failure says it still bills, with the rate, and names gpubox down.
        deploy_billing(phases, plan, ledger, release)
        out["seconds"] = wait_endpoint(aws, n.endpoint, phases)
    # Part D: each [models] slot's IC, smoke and arming in turn, as a plan of its own (render.slot_plan); a removed
    # model's IC and scaling go before the first
    subs = [render.slot_plan(plan, s) for s in render.plan_slots(plan)] if plan.get("models") else [plan]
    kept = {id(r) for sub in subs for r in sub["requests"]}
    for i, sub in enumerate(subs):
        if sub is not plan:
            gone = [r for r in deletes if id(r) not in kept] if i == 0 else []
            deletes = gone + ic_deletes(sub["requests"], legacy_of(sub))
            release = release if i == 0 else PendingRelease.of(sub, hold=hold, until=release.until)
            if any(r.get("idle") for r in sub["requests"]):  # render.reconcile_models': unchanged at 0 copies
                for r in deletes:  # a removed model's, or an old window's: nothing else changes in this slot
                    writer.delete(r)
                continue
        rel_all.append(release)
        ic_section(
            aws, ledger, phases, sub, deletes=deletes, replaced=replaced, zero=zero, release=release, previous=previous
        )
        # The IC is InService and its copy bills: a failed smoke arms scale to zero anyway (it's in the approved
        # request set), so an idle copy is released within the measured tail (883 s to 0 copies, 1644 s to 0
        # instances, M0 (b)); a smoke that passed holds the copy until done plus that tail (end_hold_at_tail, human
        # 2026-10-17).
        smoke_and_arm(aws, ledger, phases, sub, reconnect=reconnect, release=release, previous=previous)
    state.update_deployment(dep, state="serving")
    emit_state(emit, dep, "serving")
    with phases.run("ready") as out:
        out["seconds"] = round(time.monotonic() - t0, 1)
        # review M4, re-review N1: served, but not held through the tail, or a window that ends it first
        warnings = [w for release in rel_all for w in release.warnings]  # each slot's
        warnings += release_prefixes(plan, out, aws=aws, ledger=ledger, reconnect=reconnect)
    return outcome(plan, round(time.monotonic() - t0, 1), warnings)


def outcome(plan: dict, seconds: float, warnings: list[dict]) -> dict:
    """deploy's result (pure): what `gpubox approve` prints (the target's view.py ResultView), with each slot's warnings (review M4)."""
    n = render.ResourceNames.of(plan["deployment"], 0 if plan.get("models") else None)
    lo, hi = render.ScalingBounds.from_requests(plan["requests"])
    return {
        "command": "deploy",
        "deployment": plan["deployment"],
        "min_copies": lo,  # the success line: a floor of 1 or more never scales to zero (final review surface.1)
        "max_copies": hi,
        "endpoint": n.endpoint,
        "inference_component": n.ic,
        "instance_type": plan["instance_type"],
        "price_per_hour": plan["price_per_hour"],
        "seconds": seconds,
        **({"per_instance": k} if (k := plan.get("per_instance", 1)) > 1 else {}),
        **({"warnings": warnings} if warnings else {}),
    }

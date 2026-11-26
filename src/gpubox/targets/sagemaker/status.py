"""`gpubox status` for SageMaker: read-only Describe calls, and a `state` event only when the state changed. With
--serving, also vLLM's serving metrics from one copy that is serving: one InvokeEndpoint request (Task 20)."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from urllib3.exceptions import HTTPError as TransportError

from gpubox import config, consent, engines, instances, state, targets
from gpubox.config import TargetName, UserConfig
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import STATES, Emitter, now_ts, read_events
from gpubox.invoke.reply import reply_too_large
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import CONTROL, RUNTIME, Endpoint, aws_failure, call
from gpubox.ledger import HOLD_KEY, Ledger, LedgerState
from gpubox.phases import emit_state
from gpubox.targets.aws_session import reads
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import connect, pin
from gpubox.targets.sagemaker.lifecycle import idle_tail_for
from gpubox.targets.sagemaker.resources import describe
from gpubox.targets.sagemaker.target import METRICS
from gpubox.targets.sagemaker.teardown import existing_receipt
from gpubox.targets.sagemaker.wake import copy_counts

if TYPE_CHECKING:
    from collections.abc import Callable

SERVES = ("InService", "Updating", "SystemUpdating")  # endpoint states that still serve their IC
BROKEN = ("Failed", "OutOfService", "UpdateRollbackFailed")
CHANGING = ("Deleting", "RollingBack")


def state_of(endpoint_status: str | None, ic_status: str | None, current: int, desired: int) -> str:
    """The deployment's state from its endpoint's and IC's statuses and copies (pure). Only an InService, Updating or
    SystemUpdating endpoint serves. An endpoint with no IC is `failed` (a deploy that stopped before its IC, a create
    refused at once, or a redeploy killed between deleting the old IC and creating the new one), never `creating` for
    good: an apply that is still making one holds the deployment's lock, and status reports busy_state instead."""
    if endpoint_status is None and ic_status is None:
        return "not-deployed"
    if endpoint_status in BROKEN or ic_status == "Failed":
        return "failed"
    if "Creating" in {endpoint_status, ic_status}:
        return "creating"
    if endpoint_status in CHANGING or ic_status == "Deleting":
        return "updating"
    if ic_status is None:
        return "failed"
    if current == 0:
        return "waking" if desired > 0 else "scaled-to-zero"
    if ic_status == "InService" and desired == current and endpoint_status in SERVES:
        return "serving"
    return "updating"


NO_IC_FIX = (
    "the endpoint has no inference component (a deploy stopped before making it, or it was removed): run gpubox "
    "deploy to resume, or gpubox down; the endpoint bills while its instance stands"
)
FAILED_FIX = "gpubox logs shows why; run gpubox down, then gpubox deploy"


def not_armed_fix(dep: str, arming_failed: bool) -> str:
    """A copy with nothing to release it (N1): what it costs and what releases it."""
    why = " (arming it failed after the deploy's smoke)" if arming_failed else ""
    return (
        f"scale to zero isn't armed{why}, so the copy bills around the clock: run `gpubox stop -d {dep}` to release "
        f"it now, or `gpubox deploy -d {dep}` to arm it"
    )


HOLD_REASONS = {
    "held": "a start ended before releasing it",
    "held-update": "an update in place ended before releasing it (a timeout keeps it while SageMaker may still be "
    "updating; once gpubox status shows the inference component InService, plan again or stop)",
    "release-failed": "the last attempt to release it failed",
    "held-until": "its scheduled end after the idle tail didn't set min copies back to 0",
}
# Fix 6 review M8: a hold through the idle tail whose end AWS doesn't have at all (never put, or deleted)
NO_END = "its scheduled end after the idle tail isn't there (never put, or deleted), so nothing sets min copies back"
HOLDERS = {"held-update": "an update's", "held-until": "a deploy's or start's"}


def held_fix(dep: str, hold: str | None = None, *, no_end: bool = False, min_copies: int = 1) -> str:
    """N5: the scalable target still holds a copy (min copies `min_copies`, read from AWS: 1, or an instance's k). `hold` is what the ledger recorded
    (`held`, `held-update` for an update in place's (Task 17A), `held-until` for a serving apply's through the idle
    tail (2026-10-17), or `release-failed`), for whose hold it is and the reason; `no_end`: AWS has no end for a
    `held-until` one (review M8)."""
    reason = HOLD_REASONS.get(hold or "", "its min copies was set to 1 outside a start, or the ledger lost the hold")
    if no_end and hold == "held-until":
        reason = NO_END
    holder = HOLDERS.get(hold or "", "a start's")
    return (
        f"{holder} hold on the copy is still in place (its scalable "
        f"target's min copies is {min_copies}: {reason}), so scale to "
        f"zero can't release the copy and it bills around the clock: run `gpubox stop -d {dep}` to release it now (a "
        "later `gpubox start` warms it up again), or `gpubox down`"
    )


def report(
    doc: dict,
    header: dict,
    facts: dict,
    ep: dict | None,
    ic: dict | None,
    armed: bool,
    arming_failed: bool = False,
    held: bool = False,
    hold: str | None = None,
    no_end: bool = False,
    min_copies: int = 1,
) -> dict:
    """The status document from the Describe answers (pure). The instance type and rate are the deploy's
    (DeployedRecord.facts: with instance pools, the most expensive pool's), or the one pool's that has every instance
    (its own rate), with each pool's count; the account and region the ledger header's. A failed deployment carries a
    `fix`, and so does one whose copy has nothing to release it (scale to zero not armed, the ledger recording a failed arming; or
    `held`, a start's hold its scalable target still has)."""
    current, desired = copy_counts(ic or {})
    variant = ((ep or {}).get("ProductionVariants") or [{}])[0]
    ep_status, ic_status = (ep or {}).get("EndpointStatus"), (ic or {}).get("InferenceComponentStatus")
    now = state_of(ep_status, ic_status, current, desired)
    orphan = ic is None and ep_status not in BROKEN
    fix = {"fix": NO_IC_FIX if orphan else FAILED_FIX} if now == "failed" else {}
    if not fix and not armed and ic is not None and (current or desired):
        fix = {"fix": not_armed_fix(doc["deployment"], arming_failed)}
    if not fix and held and ic is not None:
        fix = {"fix": held_fix(doc["deployment"], hold, no_end=no_end, min_copies=min_copies)}
    pools = {p["InstanceType"]: p.get("CurrentInstanceCount", 0) for p in variant.get("InstancePools") or []}
    itype, price = facts.get("instance_type"), facts.get("price_per_hour", "unknown")
    running = [t for t, n in pools.items() if n]
    if len(running) == 1 and instances.offered(running[0], header["region"]):  # one type runs: price that one
        itype, price = running[0], instances.price(running[0], header["region"])
    return {
        **doc,
        **fix,
        "state": now,
        "account": header["account"],
        "region": header["region"],
        "instance_type": itype,
        "price_per_hour": price,
        **({"instance_pools": pools} if pools else {}),
        "endpoint_status": ep_status,
        "ic_status": ic_status,
        "copies": {"current": current, "desired": desired},
        "instances": {
            "current": variant.get("CurrentInstanceCount", 0),
            "desired": variant.get("DesiredInstanceCount", 0),
        },
        "scaling_armed": armed,
    }


ARMED = ("scalable-target", "scaling-policy")


def armed_resources(dep: str, slot: int | None = None) -> list[tuple[str, str]]:
    """What scale to zero needs (design 3.6 item 1), as stop, start and down mean armed: the scalable target and
    target tracking, which releases an idle copy. The wake alarm is opt-in now (wake = "traffic"), so `scaling_armed`
    keeps its name with this meaning (interfaces 3)."""
    n = render.ResourceNames.of(dep, slot)
    return list(zip(ARMED, (n.resource_id, n.tt_policy), strict=True))


# A window action's Schedule, matched whole, ASCII digits only (\d would take a full-width digit too).
AT = re.compile(r"at\(([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})\)")
WINDOW_SLACK_S = 60  # a scheduled action lands late (S4's: 32 s; PS9: 1-20 s), so a copy just past the end is no news
STUCK_AFTER = timedelta(minutes=5)  # past the second action: the scale-in missed


def window_end(described: dict | None) -> datetime | None:
    """When a window action fires, from its DescribeScheduledActions answer (UTC, Application Auto Scaling's at()
    zone); None without one, or for a Schedule gpubox never writes."""
    m = AT.fullmatch(str((described or {}).get("Schedule", "")))
    if m is None:
        return None
    try:
        return datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:  # shaped like a time, but not one (a 13th month): no window gpubox can read
        return None


def window_warnings(
    now: datetime,
    first: datetime | None,
    second: datetime | None,
    copies: int,
    *,
    alarm: bool,
    wake: str,
    desired: int | None = None,
    windowed: bool = True,
) -> list[dict]:
    """Pure. A wake alarm on a deployment that isn't traffic wake is a legacy one (G11). A copy up with neither window
    action, on a deployment approved with a window (`windowed`), has nothing to end it under traffic (a down that
    stopped part way, an action deleted by hand; M-4). A copy past the window's end whose desired count isn't 0 yet
    (`desired`; 0: it is scaling in, S4's took about 50 s): the second action (WINDOW_GAP_S later) usually scales it
    in; past that, the scale-in missed (an IC that was Updating, design 3.6) and it bills until gpubox stop."""
    out = []
    legacy = alarm and wake != "traffic"
    if legacy:
        out.append(
            {
                "code": "legacy-wake",
                "message": "this deployment still has its wake alarm from before P6, so any call at 0 copies wakes it; "
                "the next consented gpubox deploy or gpubox start removes it and sets a warm window",
            }
        )
    if windowed and copies > 0 and first is None and second is None and not legacy:
        out.append(
            {
                "code": "no-window",
                "message": "a copy is up and billing, but its warm window isn't set, so nothing ends it while traffic "
                "keeps it warm; run gpubox stop, or a consented gpubox deploy or gpubox start sets the window again",
            }
        )
    if copies > 0 and second is not None and now > second + STUCK_AFTER:
        out.append(
            {
                "code": "stuck-past-window",
                "message": f"its warm window ended at {now_ts(first or second)}, but a copy is still up and billing (the "
                "scale-in missed); run gpubox stop",
            }
        )
    elif copies > 0 and first is not None and desired != 0 and now > first + timedelta(seconds=WINDOW_SLACK_S):
        out.append(
            {
                "code": "warm-past-window",
                "message": f"its warm window ended at {now_ts(first)}; the second scheduled action scales it in "
                f"within {render.WINDOW_GAP_S // 60} min",
            }
        )
    return out


def with_window(
    doc: dict, w1: dict | None, w2: dict | None, *, alarm: bool, wake: str, now: datetime, windowed: bool = True
) -> dict:
    """The status document with the window's end (`warm_until`, None without a window) and the window warnings after
    any it holds (pure): `w1` and `w2` are the two actions' Describes, `alarm` whether the wake alarm exists,
    `windowed` whether the last approval set a window (approved)."""
    first, second = window_end(w1), window_end(w2)
    out = {**doc, "warm_until": now_ts(first) if first else None}
    copies = doc["copies"]
    warns = window_warnings(
        now, first, second, copies["current"], alarm=alarm, wake=wake, desired=copies.get("desired"), windowed=windowed
    )
    if warns:
        out["warnings"] = [*doc.get("warnings", []), *warns]
    return out


def approved(dep: str) -> tuple[str, int | None]:
    """The wake and the warm window this deployment was last approved with for a deploy or a start
    (targets.last_window); a deployment from before P6 recorded none, so the defaults (C6), as deployed_config's."""
    last = targets.last_window(dep)
    return last.get("wake", config.WAKE_DEFAULT), last.get("warm_s", config.WARM_DEFAULT_S)


def hold_state(held: bool, end: dict | None, now: datetime) -> tuple[bool, str | None]:
    """A min copies above the floor while a serving apply's hold waits for its idle tail's end (pure; human,
    2026-10-17): the end's scheduled action (render.release_at, its Describe) is still to come, or only just past
    (STUCK_AFTER: its scale-in may still be running), so it isn't a stuck hold. Returns whether the hold is stuck,
    and the end's time while it holds (status's `idle_from`); a hold with no readable end stays a stuck one."""
    at = window_end(end)
    if not held or at is None:
        return held, None
    if now <= at + STUCK_AFTER:
        return False, now_ts(at)
    return True, None


TAIL_MISSED_AFTER = timedelta(minutes=10)  # fix 6 review I3: past the end, the scale-in should have run by then


def grace_for(last: dict) -> timedelta:
    """How long past the hold's end a copy may stay before `past-idle-tail` (pure): TAIL_MISSED_AFTER, as today, unless
    the last plan set idle_after or a hold (review L1); then at least that deployment's idle tail, since a call
    near the end keeps the copy one tail after it."""
    if not (last.get("idle_after_s") or last.get("hold_s")):
        return TAIL_MISSED_AFTER
    tail = idle_tail_for(last.get("instance_type"), last.get("idle_after_s"))
    if not isinstance(tail, dict):
        return TAIL_MISSED_AFTER
    return max(TAIL_MISSED_AFTER, timedelta(seconds=tail["to_zero_copies_s"]))


def grace_of(dep: str) -> timedelta:
    """grace_for over what is deployed (plan.json: its idle_after_s, which every plan carries) and the hold the last
    deploy or start was approved with (targets.last_window), so a later idle or stop plan doesn't drop its grace."""
    return grace_for({**(state.last_plan(dep) or {}), "hold_s": targets.last_window(dep).get("hold_s")})


def tail_warnings(
    now: datetime,
    end: datetime | None,
    *,
    held: bool,
    copies: int,
    floor: int,
    modified: datetime | None = None,
    grace: timedelta = TAIL_MISSED_AFTER,
) -> list[dict]:
    """Fix 6 review I3 (controller ruling): the case the T2s haven't measured yet, the end's scheduled action ran (min
    copies back at the floor, so not `held`) but no scale-in followed. A copy above the floor more than
    `grace` (grace_for) after the end (`end`: its Describe's time, else the ledger's) gets a soft note, not a fix: status
    can't tell an idle copy from one serving calls. None for an inference component `modified` after the end (its
    LastModifiedTime; re-review concern 2): a wake by traffic or a scale-out brought that copy up, and the end's
    MinCapacity drop doesn't modify it. Pure."""
    if held or end is None or copies <= floor or now <= end + grace:
        return []
    if modified is not None and modified > end:
        return []
    return [
        {
            "code": "past-idle-tail",
            "message": f"the copy should have scaled in after {now_ts(end)}, when its idle tail's hold ended; it may "
            "be serving calls; if no calls were made, `gpubox stop` releases it",
        }
    ]


def scaling_of(found: dict[str, dict | None], floor: int = 0) -> tuple[bool, bool]:
    """From the Describes of armed_resources, by kind (pure): whether scale to zero is armed (all of them there), and
    whether a start's hold is still in place (the scalable target's min copies above the applied `floor`: what AWS
    has, whatever the ledger recorded, N5). A warm deployment's floor is 1 (LedgerView.bounds), not a hold."""
    target = found.get("scalable-target") or {}
    return all(d is not None for d in found.values()), (target.get("MinCapacity") or 0) > floor


def busy_state(dep: str, st: LedgerState) -> str | None:
    """While an apply holds the deployment's ApplyLock: `deploying` for a first deploy, else `updating` (a redeploy,
    or a stop, start or down), never the not-deployed, failed or serving it reads part way. None: no apply runs. A
    redeploy is a deploy in a ledger generation whose scale to zero was armed already (setting idle=on, or off for a
    floor of 1 or more: arm_scaling records it for warm, fixed and auto with min >= 1, and so does idle off)."""
    if not consent.ApplyLock.held(dep):
        return None
    plans = [e for e in read_events(state.events_path(dep)) if e["phase"] == "plan" and e["status"] == "started"]
    command = plans[-1]["detail"].get("command") if plans else None
    return "deploying" if command == "deploy" and st.settings.get("idle") not in {"on", "off"} else "updating"


def window_doc(
    dep: str, st: LedgerState, doc: dict, w1: dict | None, w2: dict | None, *, alarm: bool, now: datetime
) -> tuple[dict, str | None]:
    """What status() adds after its reads: the window's end and warnings, judged by the last approval (approved),
    and whether an apply runs (busy_state, probed after the reads, right before anything is written). A deployment
    is `windowed` when it was approved with a window and the gate puts one; not while an apply runs (N-1): a deploy
    between its IC's InService and scaling-armed has its copy up and no window yet, which scaling-armed puts. Nor after
    `gpubox idle off` (setting idle=off), which deleted the window on purpose: approved() reads deploy and start only."""
    wake, warm_s = approved(dep)
    busy = busy_state(dep, st)
    windowed = render.WINDOW_ENABLED and warm_s is not None and busy is None and st.settings.get("idle") != "off"
    return with_window(doc, w1, w2, alarm=alarm, wake=wake, now=now, windowed=windowed), busy


def persist(dep: str, doc: dict, indexed: str) -> None:
    """The only writes `gpubox status` makes: a `state` event when the state changed, and the index."""
    if doc["state"] in STATES:
        emit_state(Emitter(dep, path=state.events_path(dep), json_out=False, echo=False), dep, doc["state"])
    if doc["state"] != indexed:
        state.update_deployment(dep, state=doc["state"])


def recorded(indexed: str, observed: str) -> str:
    """The state status reports and the index keeps: what AWS shows, except that a `down` that didn't finish stays
    down-incomplete until gpubox down finishes it (stop and start refuse it, and its plan.json is the down plan)."""
    return indexed if indexed == "down-incomplete" else observed


# ---- serving metrics (Task 20, R61): `gpubox status --serving` -----------------------------------------------------
#
# vLLM's own /metrics (Prometheus text), reached as gpubox reaches any route (route= in CustomAttributes, R36/R60): one
# InvokeEndpoint request, only with --serving (it is traffic: a status polled with it would keep a copy from scaling to
# zero, and the human pays) and only to a copy that is serving and steady (serving_skip: even a refused call fires the
# wake alarm, M0 (b), and CurrentCopyCount lags a release). SageMaker's detailed observability (on by default since
# 2026-11-09, render.METRICS_CONFIG) publishes to CloudWatch; this reads the copy itself, with no CloudWatch delay.
SERVING_SOURCE = "vLLM /metrics on one copy (one InvokeEndpoint request, counted as traffic)"
SERVING_SINCE = "the copy started"  # Prometheus counters are cumulative: a histogram's mean covers the copy's life
SERVING_CAP = 1 << 20  # the most of the answer gpubox reads; one byte over is refused, unparsed (reply-too-large)
SERVING_BODY = b"{}"  # as spike V reached vLLM's GET-only routes through POST /invocations (v.json a.observe)
# One attempt in total (R66: a retry would be a second request) and a short wait: status mustn't hang on it.
SERVING_RUNTIME = RUNTIME.merge(Config(connect_timeout=5, read_timeout=10))
# key: (metric name, kind), vLLM 0.31.1's own names (the pinned engine, engines.lock.json), from
# https://github.com/vllm-project/vllm/blob/1a3a7a8/vllm/v1/metrics/loggers.py (git blob 7ff1d299, read 2026-10-21;
# PrometheusStatLogger, labels model_name and engine at line 493): vllm:num_requests_waiting line 532 and
# vllm:kv_cache_usage_perc line 614 (gauges; 1 means 100 percent), vllm:time_to_first_token_seconds line 889 and
# vllm:inter_token_latency_seconds line 899 (histograms).
# tests/unit/test_status_serving.py pins them. A histogram is read as its _sum over its _count, summed across label sets
# (several engines or served models), with the count; a gauge-sum as its sum now, a gauge-max as its largest now.
SERVING: dict[str, tuple[str, str]] = {
    "ttft_s": ("vllm:time_to_first_token_seconds", "histogram"),
    "itl_s": ("vllm:inter_token_latency_seconds", "histogram"),
    "waiting": ("vllm:num_requests_waiting", "gauge-sum"),
    "kv_cache_used": ("vllm:kv_cache_usage_perc", "gauge-max"),
}
# serving_skipped's reasons: no request was sent
NOT_VLLM = "not a vLLM deployment"
BUSY = "an apply is running"
NOT_SERVING = "no copy serving"
# A read refused for no capacity: the copy was released between the second describe and the request (I1's residual
# race), and with a wake alarm (wake = "traffic" or a legacy one) that refusal fires it (M0 (b))
WOKEN = frozenset({"zero-copies", "waking"})


def _labels_end(rest: str) -> int | None:
    """The index just past the label set `rest` opens with ('{'), or None when it never closes. A label value is a
    quoted string that may hold '}', ',' or a space, and escapes '"' and '\\' with a backslash (the text format)."""
    quoted = escaped = False
    for i in range(1, len(rest)):
        c = rest[i]
        if escaped:
            escaped = False
        elif quoted and c == "\\":
            escaped = True
        elif c == '"':
            quoted = not quoted
        elif c == "}" and not quoted:
            return i + 1
    return None


def _sample(line: str, wanted: frozenset[str]) -> tuple[str, str, float | None] | None:
    """A sample line of one of `wanted`'s names: (its name, its label set as written, its value, or None when that
    isn't a finite number); None for any other line, and for a label set that never closes. `name{labels} value
    [timestamp]`: the value is the first field after the name and its label set."""
    end = len(line)
    for stop in ("{", " ", "\t"):
        at = line.find(stop)
        if 0 <= at < end:
            end = at
    name = line[:end]
    if name not in wanted:
        return None
    rest, labels = line[end:], ""
    if rest.startswith("{"):
        closed = _labels_end(rest)
        if closed is None:
            return None
        labels, rest = rest[:closed], rest[closed:]
    fields = rest.split()
    try:
        value = float(fields[0]) if fields else math.nan  # a number too large for a float is inf, never an error
    except ValueError:
        value = math.nan
    return name, labels, (value if math.isfinite(value) else None)


def metrics_not_found(image: str = "vllm") -> GpuboxError:
    """`image`: the deployed vLLM image's lock key (images.vllm_key), whose version it names."""
    gauges = " nor ".join(SERVING[k][0] for k in ("waiting", "kv_cache_used"))
    v = engines.VllmCaps.load(image).version
    return GpuboxError(
        "invoke",
        "metrics-not-found",
        f"route=/metrics answered without {gauges}, which vLLM {v} always serves (at 0 when idle)",
        f"check that the deployment runs vLLM {v} and gpubox logs; its metric names may differ",
    )


def serving_doc(text: str, image: str = "vllm") -> dict:
    """The status doc's `serving` from vLLM's /metrics text (pure): SERVING's four families, numbers rounded to 3
    places, `source` and `since` always. Lines are split on "\\n" only (the text format; a "\\r" before it dropped).

    Nothing a container sends can make it fail status (M2). A value counts only when finite; a histogram's `_sum` and
    `_count` only as a pair from the same label set, its count finite, non-negative and whole. A family is left out
    when it had no usable sample (a histogram with count 0), and so is a total that overflows to infinity (never
    printed as Infinity, which isn't JSON). It raises only gpubox errors: metrics-not-found when neither gauge name is
    in the text (a live vLLM always serves both, so a renamed metric never reads as an idle copy: N7), and
    reply-too-large for text over SERVING_CAP characters, unparsed. That guard is for direct callers: read_serving's
    text is already within the cap (read_capped), one character at most per byte. `image`: the deployed vLLM image's
    lock key (images.vllm_key), which the metrics-not-found text names."""
    if len(text) > SERVING_CAP:
        raise reply_too_large(SERVING_CAP)
    names = {
        key: (f"{name}_sum", f"{name}_count") if kind == "histogram" else (name,)
        for key, (name, kind) in SERVING.items()
    }
    wanted = frozenset(n for group in names.values() for n in group)
    found: set[str] = set()  # the names with a sample line, usable or not
    values: dict[str, dict[str, float]] = {}  # name -> label set -> its finite value
    for raw in text.split("\n"):
        line = raw.removesuffix("\r")
        sample = _sample(line, wanted) if line and line[0] != "#" else None
        if sample is not None:
            name, labels, value = sample
            found.add(name)
            if value is not None:
                values.setdefault(name, {})[labels] = value
    if not found & {SERVING["waiting"][0], SERVING["kv_cache_used"][0]}:
        raise metrics_not_found(image)
    doc: dict = {"source": SERVING_SOURCE, "since": SERVING_SINCE}
    for key, (name, kind) in SERVING.items():
        if kind == "histogram":
            sums, counts = values.get(f"{name}_sum", {}), values.get(f"{name}_count", {})
            pairs = [(sums[labels], c) for labels, c in counts.items() if labels in sums and c >= 0 and c.is_integer()]
            total, count = sum(s for s, _ in pairs), sum(c for _, c in pairs)
            if math.isfinite(total) and math.isfinite(count) and count >= 1:
                doc[key] = {"mean": round(total / count, 3), "count": int(count)}
            continue
        got = list(values.get(name, {}).values())
        level = (sum(got) if kind == "gauge-sum" else max(got)) if got else math.nan
        if math.isfinite(level):
            doc[key] = {"now": round(level, 3)}
    return doc


def read_serving(rt, ep: Endpoint) -> str:
    """The one InvokeEndpoint, as gpubox sends any route (invoke.sagemaker.call: CustomAttributes route=/metrics on
    the deployment's IC): its answer's text, read to SERVING_CAP bytes at most and refused over it, so serving_part
    parses (serving_doc) only what is within the cap. A failure is a gpubox error (call's classifier)."""
    reply = call(rt, ep, InvokeRequest(SERVING_BODY, route=METRICS), limit=SERVING_CAP)
    return reply.body.decode("utf-8", errors="replace")  # AWS-only: a real copy answers (Task 12's T2)


def read_serving_of(aws, dep: str, slot: int | None = None) -> str:
    """read_serving on the deployment's endpoint and IC, with status's session (SERVING_RUNTIME's client). It runs
    for a vLLM deployment only (serving_skip), so its endpoint's engine is vLLM's. `slot`: a [models] one's names."""
    n = render.ResourceNames.of(dep, slot)
    ep = Endpoint(n.endpoint, n.ic, engine="vllm")
    return read_serving(aws.client("sagemaker-runtime", config=SERVING_RUNTIME), ep)


def fresh_ic(aws, dep: str, slot: int | None = None) -> dict:
    """The IC described again right before the read (I1), with CONTROL's short timeouts: its copies now, not the ones
    status read before its three scaling describes. A failure is a gpubox error (invoke.sagemaker.aws_failure)."""
    try:
        return aws.client("sagemaker", config=CONTROL).describe_inference_component(
            InferenceComponentName=render.ResourceNames.of(dep, slot).ic
        )
    except (ClientError, BotoCoreError) as e:
        raise aws_failure(e) from e


def serving_skip(family: str | None, state: str, locked: bool, ic: dict | None) -> str | None:
    """Why `status --serving` sends no request, or None to send it (pure). With a wake alarm (wake = "traffic" or a
    legacy one), an InvokeEndpoint refused for no capacity fires it (M0 (b)), and CurrentCopyCount lags a release:
    while target tracking releases an idle copy, the IC reads current 1, desired 0 (`updating`). So the read needs a
    vLLM deployment (checked first: the lasting reason, N2), no apply holding its lock, status's state `serving`, and
    an IC describe that shows InService with CurrentCopyCount and DesiredCopyCount both >= 1 and no scale-in under way
    (desired below current)."""
    if family != "vllm":
        return NOT_VLLM
    if locked:
        return BUSY
    current, desired = copy_counts(ic or {})
    up = (ic or {}).get("InferenceComponentStatus") == "InService" and current >= 1 and desired >= 1
    steady = up and desired >= current  # desired below current: a scale-in (a release) is under way
    return None if state == "serving" and steady else NOT_SERVING


def woken_fix(dep: str) -> str:
    return (
        "the copy was being released as status read it, and SageMaker's refusal fires the wake alarm, so a copy may "
        f"be starting again, and it bills: run `gpubox stop -d {dep}` to release it"
    )


def serving_part(
    asked: bool,
    dep: str,
    *,
    family: str | None,
    state: str,
    locked: bool,
    ic: dict | None,
    describe_ic: Callable[[], dict | None],
    read: Callable[[], str],
    parse: Callable[[str], dict] = serving_doc,
    alarm: bool = True,
) -> dict:
    """What `status --serving` adds, and nothing without it (M3): pure but for describe_ic and read, its two AWS
    calls. The request is sent only when serving_skip passes twice, on status's own IC describe and on describe_ic's,
    made right before it, so a release can race it only across one DescribeInferenceComponent. `serving` is the
    parse of read()'s text (serving_doc); `serving_skipped` says why no request was sent; `serving_error` is a failed
    describe's, read's or parse's code, and status still succeeds. A read refused for no capacity (WOKEN) has fired the
    wake alarm when the deployment has one (`alarm`: wake = "traffic", or a legacy alarm from before P6): `serving_fix`
    says so. With no alarm (wake = "start") the refusal wakes nothing. The bad-metrics net covers the parse alone (Task
    20 re-review, Minor 2): the same errors from the describe or the read are bugs there, and surface."""
    if not asked:
        return {}

    def failed(e: GpuboxError) -> dict:
        woken = alarm and e.code in WOKEN
        return {"serving_error": e.code, **({"serving_fix": woken_fix(dep)} if woken else {})}

    why = serving_skip(family, state, locked, ic)
    try:
        if why is None:
            why = serving_skip(family, state, locked, describe_ic())
        if why is not None:
            return {"serving_skipped": why}
        text = read()
    except GpuboxError as e:
        return failed(e)
    except (TransportError, OSError):  # a connection broken mid-read that botocore didn't wrap
        return {"serving_error": "aws-unreachable"}
    try:
        return {"serving": parse(text)}
    except GpuboxError as e:  # metrics-not-found, reply-too-large
        return failed(e)
    except (ValueError, ArithmeticError):  # serving_doc raises neither (M2): a last net, so status never fails
        return {"serving_error": "bad-metrics"}


# The states a [models] deployment's overall state takes from its models' (with_models): the worst of them first
WORST = ("failed", "not-deployed", "creating", "updating", "waking", "scaled-to-zero", "serving")


def with_models(
    doc: dict,
    ics: dict[int, dict | None],
    models: list[dict],
    engine: str | None = None,
    bounds: dict[int, tuple[int, int]] | None = None,
) -> dict:
    """A [models] deployment's status (pure, part D): a row per model, the main model's first (slot 0, the document's
    own copies, `engine` its engine), and the overall state the worst of theirs. `bounds`: the (min, max) copies of
    each slot with its own `scale` (F2), on its row."""
    bounds = bounds or {}
    names = {m.get("slot"): m.get("name") for m in models}
    engines_of = {m.get("slot"): m.get("engine") for m in models}
    rows = [{"name": "", "slot": 0, "engine": engine, "state": doc["state"], "copies": doc["copies"]}]
    for s, ic in sorted(ics.items()):
        current, desired = copy_counts(ic or {})
        state = state_of(doc["endpoint_status"], (ic or {}).get("InferenceComponentStatus"), current, desired)
        rows.append(
            {
                "name": names.get(s, ""),
                "slot": s,
                "engine": engines_of.get(s),
                "state": state,
                "copies": {"current": current, "desired": desired},
                **({"bounds": list(bounds[s])} if s in bounds else {}),
            }
        )
    worst = min((r["state"] for r in rows), key=lambda x: WORST.index(x) if x in WORST else 0)
    fix = {"fix": FAILED_FIX} if worst == "failed" and "fix" not in doc else {}
    return {**doc, **fix, "state": worst, "models": rows}


def deployed_family(dep: str) -> str | None:
    """The engine family of what is deployed: the last approved plan's contract (carried through stop and start)."""
    return (DeployedRecord(dep).facts().get("contract") or {}).get("engine")


def status(dep: str, *, profile: str | None = None, serving: bool = False) -> dict:
    """`serving`: --serving (serving_part); without it, no InvokeEndpoint and none of its keys."""
    entry = state.get_deployment(dep) or {}
    indexed = entry.get("state", "initialized")
    doc = {"v": 1, "deployment": dep, "target": TargetName.SAGEMAKER, "state": indexed}
    st = Ledger(state.ledger_path(dep)).replay()
    header = st.header
    gone = {"serving_skipped": NOT_SERVING} if serving else {}  # nothing deployed, or removed: no copy, no call
    if indexed == "deleted":  # the person approved down (gpubox approve or gpubox ui): the receipt is for the agent
        receipt = existing_receipt(dep)
        return {**doc, "receipt": receipt, **gone} if receipt is not None else {**doc, **gone}
    if header is None:
        return {**doc, **gone}
    aws = connect(UserConfig.load(), region=header["region"], deployment=dep, write=False, profile=profile)
    pin(aws, header["account"], header["region"])
    slots = render.live_slots(dep, {(r.resource_kind, r.name) for r in st.live()})  # part D: [None], or 0 to 3
    n = render.ResourceNames.of(dep, slots[0])
    with reads("describe this deployment's endpoint, inference component and scaling"):
        ep, ic = describe(aws, "endpoint", n.endpoint), describe(aws, "inference-component", n.ic)

        found = {kind: describe(aws, kind, name) for kind, name in armed_resources(dep, slots[0])}
        extra = {
            s: describe(aws, "inference-component", render.ResourceNames.of(dep, s).ic)
            for s in slots[1:]
            if s is not None
        }
        armed, held = scaling_of(found, LedgerView(st).bounds()[0])
        w1 = describe(aws, "scheduled-action", n.warm_until)
        w2 = describe(aws, "scheduled-action", n.warm_until_2)
        end = describe(aws, "scheduled-action", n.idle_from)  # held or not (fix 6 review I3: tail_warnings)
        alarm = describe(aws, "alarm", n.alarm) is not None
    now = datetime.now(timezone.utc)
    no_end = held and window_end(end) is None  # review M8: no end at all, not one that didn't act
    held_now, idle_from = hold_state(held, end, now)
    arming_failed = st.settings.get("arming") == "failed"
    doc = report(
        doc,
        header,
        DeployedRecord(dep).facts(),
        ep,
        ic,
        armed,
        arming_failed=arming_failed,
        held=held_now,
        hold=st.settings.get(HOLD_KEY),
        no_end=no_end,
        min_copies=(found.get("scalable-target") or {}).get("MinCapacity") or 1,
    )
    if idle_from is not None:  # the hold through the idle tail ends then (2026-10-17)
        doc["idle_from"] = idle_from
    if extra:
        own = {s: LedgerView(st).bounds(s) for s in extra if LedgerView(st).has_own_bounds(s)}
        doc = with_models(doc, extra, DeployedRecord(dep).facts().get("models") or [], deployed_family(dep), own)
    ended = window_end(end) or st.hold_end()  # AWS's end, else the ledger's (a run action may stop being listed)
    late = tail_warnings(
        now,
        ended,
        held=held,
        copies=doc["copies"]["current"],
        floor=LedgerView(st).bounds()[0],
        modified=(ic or {}).get("LastModifiedTime"),
        grace=grace_of(dep),
    )
    if late:
        doc["warnings"] = [*doc.get("warnings", []), *late]
    # after the describes, before window_doc's busy probe (which stays right before the writes); AWS-only: Task 12's T2
    doc |= serving_part(
        serving,
        dep,
        family=deployed_family(dep),
        state=doc["state"],
        locked=consent.ApplyLock.held(dep),
        ic=ic,
        describe_ic=lambda: fresh_ic(aws, dep, slots[0]),
        read=lambda: read_serving_of(aws, dep, slots[0]),
        parse=lambda text: serving_doc(
            text, images.vllm_key(str(DeployedRecord(dep).facts().get("instance_type") or ""))
        ),
        alarm=alarm,
    )
    doc, busy = window_doc(dep, st, doc, w1, w2, alarm=alarm, now=datetime.now(timezone.utc))
    if busy is not None:  # the running apply writes the index and the state events itself
        doc.pop("fix", None)
        return {**doc, "state": busy}
    doc["state"] = recorded(indexed, doc["state"])
    persist(dep, doc, indexed)
    return doc

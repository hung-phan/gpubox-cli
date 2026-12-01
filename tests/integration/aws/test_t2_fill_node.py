"""T2 GPU (fill the node, plan Task 5; the final review's T2 list): k = 8 copies of one model-free Ray app pack onto
one ml.p4d.24xlarge (8 x A100), each on its own GPU, priced and scaled per instance. Unit tests pin every request on
made-up docs (tests/unit/test_fill_node.py); only SageMaker and Application Auto Scaling can answer what this asserts.

The app is `init --blank` on the type (own Ray code, so the model guard has nothing to flag), wake = "traffic", no warm
window, demo preset. Its predict holds the copy 1 s and reports what the copy sees: torch's GPU count, nvidia-smi's
uuids and the two visibility variables. A copy's identity is its one uuid, else NVIDIA_VISIBLE_DEVICES when it names
devices, else CUDA_VISIBLE_DEVICES (plan R6; Ray renumbers a container's one GPU as CUDA_VISIBLE_DEVICES=0).

0. Before any create (read-only): the region's live ml.p4d.24xlarge instances, whoever made them, plus this run's 2
   must fit P4D_CAP (the human, 2026-10-23: up to 8 at once), else the test skips with the count.
1. Plan (read-only): k per instance, Min 0 / Max k, MaxInstanceCount 2 (one, plus the surge instance step 5 needs),
   the AMI and least outstanding requests, CopyCount k of one GPU's IC with BINPACK, the HOLD's Min k, the wake's step
   k, the all-at-once scale-in (a step to exactly 0 copies, its alarm Maximum < 0.001 for 15 min), the type's rate, the
   card's per-wake cost of one instance, availability k copies on 1 instance, the scale line, no
   instance-billed-whole.
2. Deploy: the result's per_instance k; inside the tail hold the target is (k, k), read twice, and the idle-from
   action's Min 0; the all-at-once scale-in's policy, and its alarm acting on its ARN; the ledger's per_instance k and
   instance_ceiling 2; Wake.of (traffic, k); k copies on 1 instance, never 2; status --json copies {k, k}, instances
   {1, 1}; Describe's placement read back; every 200 sees one GPU; the copies' identities and latencies.
3. Scale to zero after a long hold (run 3 fix review I1): `gpubox idle off` holds the k copies (Min k) until the idle
   alarm is in ALARM (no ALARM 25 min after the last call fails at once); `gpubox idle on` then puts a fresh warm
   window and sets Min 0 at its idle tail's end, with no new alarm transition, so only CloudWatch re-invoking the idle
   policy can release them: (0, 0) from the idle policy in one activity, or a failure 5 min after Min 0 (run 2, with
   target tracking alone, took one copy about every 6 min: 8 to 3 in 24 min). Then the instance goes. Recorded: the
   times (the ALARM after the last call, idle on, Min 0, the release), the alarm's state at Min 0 and until the
   instance is gone, every scaling activity, any desired below k, and the per-copy metric's points at 0 copies (a
   FINDING if any); one `gpubox invoke` answers waking and the IC asks for k
   at once (the idle alarm's state then recorded); one raw InvokeEndpoint at 0 copies (a user's own boto3) fires the
   wake alarm, whose step k must never take desired over the Max; it serves again, k copies on 1 instance; the
   identities again. Any copies the all-at-once scale-in sets after the wake fail the test at once (review I2).
4. `stop` to 0 copies and 0 instances, then `start`: copies k, one instance launched for them, the first and k-th
   copy's times, and whether a scale-in pulled desired below k before the k-th loaded (final review Minor 1).
5. An update in place ([env] changes the Model) over the start's k copies: rolling, its HOLD the live desired copies
   (final review Important 1, idle release review I1; any copies the all-at-once scale-in sets meanwhile: a FINDING),
   never refused busy, blue/green (no DeploymentConfig at k live copies) through the
   surge instance (2 at most, then 1 again), BINPACK and k copies after it, and the tail hold Min k.
6. `down`: the receipt prices the ledger's instance_base all the time and the surge instance over the update's span
   (instance_ceiling 2 in all), so its bound lies between base and ceiling x endpoint hours x rate, and covers base
   instances over the time the test saw the endpoint up; both alarms are gone; the
   standing check and the reaper find nothing.

What gpubox controls fails at once. SageMaker's timings, the wake and idle alarms, the identity count, the k copies
after a traffic wake (nothing holds them), Describe's placement readback and the latencies are FINDINGs, asserted only
after down and the reaper. Every FINDING and failure message the test writes goes through aws_session.scrub, and its assertions
compare values with no ARN in them, so no account ID or ARN reaches the log. The evidence (EVIDENCE with
GPUBOX_SPIKE_RECORD=1 once down has run, else .integration/evidence/) has the type, k, every step's times, the
copy-load spreads, the latencies and the IC's states as they changed; no account information.

Cost: one ml.p4d.24xlarge ($25.2513/h, billed whole) up for about 155 min (deploy, idle off until the idle alarm,
idle on's tail and the release to 0 instances, the cold wake, stop to 0 instances, start, the update, down) and the
surge instance for about 28 min of the update: about 3.0 instance hours, about $76; up to about $100 with slow GPU
starts (four instance launches: the deploy, the wake, start and the surge). Wall time about 2.5 h, up to 3.7 h. The
receipt's upper bound is higher (2 instances for every endpoint hour, about $130): it doesn't subtract time below
the ceiling."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import instances, state, targets
from gpubox.card.cost import WAKE_S
from gpubox.card.lines import EngineCard
from gpubox.card.view import ConsentView
from gpubox.config import APP_FILE, load_app
from gpubox.events import parse_ts, read_events
from gpubox.invoke.errors import NO_CAPACITY
from gpubox.invoke.sagemaker import RUNTIME
from gpubox.ledger import Ledger
from gpubox.targets.aws_session import scrub
from gpubox.targets.sagemaker import receipt, render
from gpubox.targets.sagemaker.wake import Wake
from tests.harness import testenv
from tests.harness.helpers import BLANK_LOAD, write_function
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_rolling import Watch, described, model_of, set_env

TYPE = "ml.p4d.24xlarge"  # the human's choice (2026-10-23): 8 x A100, k = 8; the test stack's cap stays as it is
P4D_CAP = 8  # the human, 2026-10-23: up to 8 ml.p4d.24xlarge at once in the test account
RUN_PEAK = 2  # this run's most: one instance, plus the update's surge instance
LIVE = {"InService", "Creating", "Updating", "SystemUpdating", "RollingBack"}  # endpoint statuses that hold instances
BINPACK = render.PACKED  # the placement the plan sends at k > 1
PREDICT = """    import os
    import shutil
    import subprocess
    import time

    import torch

    time.sleep(1)  # hold the copy, so concurrent calls spread over the copies
    smi = shutil.which("nvidia-smi")  # none in the image: the identity falls back to the variables (R6)
    found = subprocess.run([smi, "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True,
                           check=False) if smi else None
    return {"gpus": torch.cuda.device_count(), "uuids": found.stdout.split() if found else [],
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "nvidia_visible": os.environ.get("NVIDIA_VISIBLE_DEVICES", "")}"""
NOT_DEVICES = {"", "all", "none", "void"}  # NVIDIA_VISIBLE_DEVICES values that name no one device
ROUNDS = 3  # bursts of 4k calls at most, until k identities answer
SLOW_P50_S = 2.0  # a 1 s predict slower than this at one call a copy: the k copies share the host's CPU (plan Risk 6)
# the waits' bounds; a launch from 0 instances waits as gpubox's own deploy, start and surge do (3600 s)
TAIL_S, RELEASE_S, SERVE_S, COPIES_S = 45 * 60, 25 * 60, 60 * 60, 15 * 60
ARMED_S = 5 * 60  # the idle alarm in ALARM over min copies 0 this long with copies still asked for: fail at once
WHO = (
    ("idle_policy", "idle"),
    ("tt_policy", "target-tracking"),
    ("guard_policy", "guard"),
    ("wake_policy", "wake"),
    ("idle_from", "hold-end"),
)  # render.ResourceNames fields, and the evidence's word for what ran an activity
QUIET_S = 25 * 60  # the idle alarm's 15 quiet minutes plus margin, from the last call: no ALARM by then fails (M1)
EVIDENCE = harness.REPO / "docs/spikes/te/fill-node.json"  # the tracked evidence: written only with RECORD_SWITCH=1
RECORD_SWITCH = "GPUBOX_SPIKE_RECORD"  # the same switch as test_t2_vllm_tp.py
UNMEASURED = (
    "a model-free app: host CPU and RAM contention across k real models' copies, and a Ray head's memory "
    "monitor reading host-wide use, stay unmeasured (plan Risk 6)"
)


def said(x: object) -> str:
    """A failure message's value, scrubbed (aws_session.scrub: no ARN, account ID, URL or gpubox- name), at most 2000 chars."""
    return scrub(x if isinstance(x, str) else json.dumps(x, default=str))[-2000:]


def finding(findings: list[str], what: str, **numbers: object) -> None:
    """harness.finding's line, scrubbed: printed as it happens, asserted empty only after down and the reaper."""
    line = scrub(f"{what} {json.dumps(numbers, default=str)}")
    print(f"\nFINDING {line}", flush=True)
    findings.append(line)


def one(doc: dict, kind: str) -> dict:
    return next(r for r in doc["requests"] if r["kind"] == kind and not r.get("step"))["request"]


def ic_state(admin, dep: str) -> tuple[int, int, str]:
    """The IC's current and desired copies and its status."""
    d = described(admin, dep)
    rc = d.get("RuntimeConfig") or {}
    return rc.get("CurrentCopyCount", 0), rc.get("DesiredCopyCount", 0), d["InferenceComponentStatus"]


def running_instances(admin, dep: str) -> int:
    d = admin.client("sagemaker").describe_endpoint(EndpointName=render.ResourceNames.of(dep).endpoint)
    return next(iter(d.get("ProductionVariants") or []), {}).get("CurrentInstanceCount") or 0


def live_of(admin, instance_type: str) -> int:
    """The `instance_type` instances the region's live endpoints hold or launch, whoever made them (read-only: each
    variant's count, its type from the endpoint's config). An endpoint deleted meanwhile holds none."""
    sm, n = admin.client("sagemaker"), 0
    for page in sm.get_paginator("list_endpoints").paginate():
        for e in page["Endpoints"]:
            if e["EndpointStatus"] not in LIVE:
                continue
            try:
                d = sm.describe_endpoint(EndpointName=e["EndpointName"])
                config = sm.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") != "ValidationException":  # a throttle undercounts: raise
                    raise
                continue  # deleted since the list
            types = {v["VariantName"]: v for v in config["ProductionVariants"]}
            for v in d.get("ProductionVariants") or []:
                c = types.get(v["VariantName"], {})
                if c.get("InstanceType") == instance_type:
                    held = max(v.get("CurrentInstanceCount") or 0, v.get("DesiredInstanceCount") or 0)
                    n += held or (c.get("InitialInstanceCount") or 0 if e["EndpointStatus"] == "Creating" else 0)
    return n


def bounds_of(admin, dep: str) -> tuple[int, int]:
    found = admin.client("application-autoscaling").describe_scalable_targets(
        ServiceNamespace="sagemaker",
        ResourceIds=[render.ResourceNames.of(dep).resource_id],
        ScalableDimension=render.DIM,
    )["ScalableTargets"]
    bounds = [(t["MinCapacity"], t["MaxCapacity"]) for t in found]  # the bounds alone: a target carries ARNs
    assert len(bounds) == 1, bounds
    return bounds[0]


def wait_for(read, ok, bound_s: float, what: str, poll_s: float = 15) -> float:
    """read() every poll_s until ok(its value): the seconds it took, else a failure naming `what` and the last value."""
    t0 = time.monotonic()
    while not ok(got := read()):
        assert time.monotonic() - t0 < bound_s, said(f"{what}: still {got} after {bound_s} s")
        time.sleep(poll_s)
    return round(time.monotonic() - t0, 1)


def after(watch: Watch, t0: float) -> list[dict]:
    return [s for s in list(watch.states) if s["t"] >= t0]


def first_with(states: list[dict], t0: float, n: int) -> float | None:
    """Seconds from t0 to the first Watch state with n or more current copies (the copy-load spread)."""
    return next((round(s["t"] - t0, 1) for s in states if (s["copies"][0] or 0) >= n), None)


def most(states: list[dict], key: str, i: int = 0) -> int:
    return max(((s[key][i] or 0) for s in states), default=0)


def scaled_in_before_k(states: list[dict], k: int) -> list[tuple[int, int]]:
    """The (current, desired) copies read after a start asked for k and before k served, where desired fell below k
    (pure): a scale-in while the k-th copy loaded (final review Minor 1)."""
    asked, out = False, []
    for s in states:
        current, desired = (x or 0 for x in s["copies"])
        if current >= k:
            break
        asked = asked or desired >= k
        if asked and desired < k:
            out.append((current, desired))
    return out


def burst(dep: str, n: int) -> list[tuple[float, object]]:
    """n InvokeEndpoint calls at once on the IC, as gpubox invokes (the operator role by name, harness.reader), one
    attempt each (RUNTIME): each call's seconds, and its reply for a 200, else its error code."""
    names = render.ResourceNames.of(dep)
    rt = harness.reader(dep).client("sagemaker-runtime", config=RUNTIME.merge(Config(max_pool_connections=n)))

    def call(_: int) -> tuple[float, object]:
        t = time.monotonic()
        try:
            r = rt.invoke_endpoint(
                EndpointName=names.endpoint,
                InferenceComponentName=names.ic,
                ContentType="application/json",
                Body=b"{}",
            )
            return time.monotonic() - t, json.loads(r["Body"].read())
        except ClientError as e:  # a copy's back-pressure 503 is a ModelError
            return time.monotonic() - t, e.response.get("Error", {}).get("Code", "ClientError")
        except BotoCoreError as e:  # a read timeout or a dropped connection: no answer at all
            return time.monotonic() - t, type(e).__name__

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(call, range(n)))


def raw_call(dep: str) -> str:
    """One InvokeEndpoint as a user's own boto3 sends it (no zero-copy check, one attempt): at 0 copies SageMaker
    answers no capacity and counts NoCapacityInvocationFailures, which the wake alarm reads. Its answer, scrubbed."""
    names = render.ResourceNames.of(dep)
    try:
        harness.reader(dep).client("sagemaker-runtime", config=RUNTIME).invoke_endpoint(
            EndpointName=names.endpoint,
            InferenceComponentName=names.ic,
            ContentType="application/json",
            Body=b"{}",
        )
    except ClientError as e:
        return scrub(str(e.response.get("Error", {}).get("Message", "")))
    return "200"


def ran(cause: str, dep: str, key: str) -> bool:
    """Whether an activity's cause names `key`'s policy or action (render.ResourceNames) whole: gpubox-<id>-idle starts
    gpubox-<id>-idle-alarm and gpubox-<id>-idle-from, the hold's end, whose causes a substring would match (M2)."""
    return (
        re.search(rf"{re.escape(str(dataclasses.asdict(render.ResourceNames.of(dep))[key]))}(?![\w-])", cause)
        is not None
    )


def activities(admin, dep: str, since: datetime, policy: str | None = None) -> list[dict]:
    """The IC's scaling activities since `since`, not-scaled ones included; with `policy` (a render.ResourceNames field) only
    the ones it ran."""
    pages = (
        admin.client("application-autoscaling")
        .get_paginator("describe_scaling_activities")
        .paginate(
            ServiceNamespace="sagemaker",
            ResourceId=render.ResourceNames.of(dep).resource_id,
            ScalableDimension=render.DIM,
            IncludeNotScaledActivities=True,
        )
    )
    return [
        a
        for page in pages
        for a in page["ScalingActivities"]
        if a["StartTime"] >= since and (policy is None or ran(a.get("Cause", ""), dep, policy))
    ]


def story(admin, dep: str, since: datetime) -> list[dict]:
    """Every scaling activity on the IC since `since`, oldest first, with no name or ARN (the evidence is tracked):
    its seconds after `since`, what ran it (WHO), the desired copies it set (None for a not-scaled one), its status
    and its not-scaled codes."""
    out = []
    for a in sorted(activities(admin, dep, since), key=lambda a: a["StartTime"]):
        to = re.search(r"desired copy count to (\d+)", a.get("Description", ""))
        reasons = sorted(r["Code"] for r in a.get("NotScaledReasons") or [])
        out.append(
            {
                "t": round((a["StartTime"] - since).total_seconds(), 1),
                "by": next((w for key, w in WHO if ran(a.get("Cause", ""), dep, key)), "other"),
                "to": int(to[1]) if to and not reasons else None,
                "status": a.get("StatusCode"),
                "not_scaled": reasons,
            }
        )
    return out


def wake_alarm(admin, dep: str, since: datetime, alarm: str = "alarm", policy: str = "wake_policy") -> dict:
    """Since `since`: whether the wake alarm went to ALARM (SageMaker counted the call), when first (seconds after
    `since`), how many scaling activities its policy ran, not-scaled ones included (the wake's k is already the Max,
    so its step +k only records one), and their NotScaledReasons codes: AlreadyAtMaxCapacity proves the step never
    took desired over the Max. `alarm` and `policy` (render.ResourceNames fields) read the all-at-once scale-in's pair instead."""
    history = admin.client("cloudwatch").describe_alarm_history(
        AlarmName=dataclasses.asdict(render.ResourceNames.of(dep))[alarm],
        HistoryItemType="StateUpdate",
        StartDate=since,
    )["AlarmHistoryItems"]
    alarmed = [h["Timestamp"] for h in history if "to ALARM" in h["HistorySummary"]]
    ours = activities(admin, dep, since, policy)
    first = round((min(alarmed) - since).total_seconds(), 1) if alarmed else None
    states = sorted((round((h["Timestamp"] - since).total_seconds(), 1), h["HistorySummary"]) for h in history)
    return {
        "alarm": bool(alarmed),
        "first_alarm_s": first,
        "history": states,
        "activities": len(ours),
        "not_scaled": sorted({r["Code"] for a in ours for r in a.get("NotScaledReasons") or []}),
    }


def idle_alarm_state(admin, dep: str) -> str:
    found = admin.client("cloudwatch").describe_alarms(AlarmNames=[render.ResourceNames.of(dep).idle_alarm])[
        "MetricAlarms"
    ]
    return found[0]["StateValue"] if found else "gone"


def per_copy_points(admin, dep: str, start: datetime) -> list[tuple[float, float]]:
    """ConcurrentRequestsPerCopy by InferenceComponentName, the one-minute Maximum the all-at-once scale-in's alarm
    reads, from `start` until now, as (seconds after `start`, value). Points of whole minutes at 0 copies would keep
    that alarm in ALARM there (review I2, case A); AWS documents neither way."""
    query = {
        "Id": "m",
        "MetricStat": {
            "Period": 60,
            "Stat": "Maximum",
            "Metric": {
                "Namespace": "AWS/SageMaker",
                "MetricName": "ConcurrentRequestsPerCopy",
                "Dimensions": [{"Name": "InferenceComponentName", "Value": render.ResourceNames.of(dep).ic}],
            },
        },
    }
    got = admin.client("cloudwatch").get_metric_data(
        MetricDataQueries=[query], StartTime=start, EndTime=datetime.now(timezone.utc)
    )["MetricDataResults"][0]
    return sorted(
        (round((t - start).total_seconds(), 1), v) for t, v in zip(got["Timestamps"], got["Values"], strict=True)
    )


def not_undone(admin, dep: str, since: datetime) -> None:
    """Fails the test at once (pytest.fail, so no FINDING's except catches it; the reaper still runs) when the
    all-at-once scale-in set copies after the wake at `since`: gpubox's own alarm undid it, so the design is wrong
    (review I2). Not-scaled activities don't count."""
    set_copies = [
        (a.get("StatusCode"), a.get("Description", ""))
        for a in activities(admin, dep, since, "idle_policy")
        if not a.get("NotScaledReasons")
    ]
    if set_copies:
        pytest.fail(said(f"the all-at-once scale-in undid the wake (render.idle_release): {set_copies}"))


def identity(reply: dict) -> str:
    """A copy's GPU (plan R6): its one nvidia-smi uuid, else NVIDIA_VISIBLE_DEVICES when it names devices (SageMaker's
    isolation), else CUDA_VISIBLE_DEVICES (Ray renumbers a container's one GPU as 0, so it is the last resort)."""
    uuids = reply.get("uuids") or []
    if len(uuids) == 1:
        return uuids[0]
    nvidia = reply.get("nvidia_visible") or ""
    return nvidia if nvidia.lower() not in NOT_DEVICES else reply.get("cuda_visible") or ""


def own_gpus(dep: str, k: int, findings: list[str], what: str) -> dict:
    """Up to ROUNDS bursts of 4k calls, counting only 200s, until k identities answer: every 200 sees one GPU
    (hard), and fewer than k identities is a FINDING with every distinct reply. Then k calls at once, one a copy, for
    the latencies: a copy runs one call at a time, so the 4k bursts time its queue, not the predict."""
    seen, replies, errors = set(), [], Counter()
    for _ in range(ROUNDS):
        for _s, reply in burst(dep, 4 * k):
            if not isinstance(reply, dict):
                errors[str(reply)] += 1
                continue
            gpus = reply.get("gpus")
            assert gpus == 1, said(f"{what}: a copy sees {gpus} GPUs: {reply}")
            seen.add(identity(reply))
            if reply not in replies:
                replies.append(reply)
        if len(seen) >= k:
            break
    assert replies, said(f"{what}: no 200 in {ROUNDS} bursts of {4 * k} calls: {dict(errors)}")
    if len(seen) < k:
        finding(findings, f"{what}-fewer-gpus-than-copies", k=k, identities=len(seen), replies=replies)
    took = sorted(s for s, reply in burst(dep, k) if isinstance(reply, dict))
    assert took, said(f"{what}: no 200 of {k} calls at once")
    p50, p95 = took[len(took) // 2], took[min(len(took) - 1, len(took) * 95 // 100)]
    if p50 > SLOW_P50_S:
        finding(findings, f"{what}-slow-predict", p50_s=round(p50, 2), k=k, calls=len(took))
    return {
        "identities": len(seen),
        "burst_errors": dict(errors),
        "p50_s": round(p50, 2),
        "p95_s": round(p95, 2),
        "ok_of_k": len(took),
    }


def placement(admin, dep: str, findings: list[str], what: str) -> object:
    """Describe's SchedulingConfig: BINPACK proves SPEC_READ carries it into the rollback, and decides final review
    Minor 6 (whether spec_differs can compare it). Its absence is SageMaker's, so a FINDING."""
    got = (described(admin, dep).get("Specification") or {}).get("SchedulingConfig")
    if (got or {}).get("PlacementStrategy") != "BINPACK":  # Describe may add zone-balance defaults
        finding(findings, f"{what}-placement-not-read-back", got=got)
    return got


def check_status(t2, dep: str, k: int) -> None:
    """status --json's copies and instances (the doc itself names the account: only the compared values print)."""
    r = t2.cli("status", "-d", dep, "--json")
    code = r.returncode  # an assert on r would print its stdout, which names the account
    assert code == 0, said(r.stderr.decode(errors="replace"))
    doc = json.loads(r.stdout)
    got, fix = (doc["copies"], doc["instances"]), str(doc.get("fix", ""))
    assert got == ({"current": k, "desired": k}, {"current": 1, "desired": 1}), said(got)
    assert not fix or f"min copies is {k}" in fix, said(fix)


def check_plan(doc: dict, dep: str, k: int) -> None:
    """Step 1, read-only: k copies on one instance, each one GPU's IC, packed, held and woken k at a time, priced per
    instance, with the surge instance step 5's update needs."""
    target, ic = one(doc, "scalable-target"), one(doc, "inference-component")
    assert doc["per_instance"] == k and (target["MinCapacity"], target["MaxCapacity"]) == (0, k), said(target)
    variant = one(doc, "endpoint-config")["ProductionVariants"][0]
    scaling = variant["ManagedInstanceScaling"]
    assert scaling["MaxInstanceCount"] == 2, said(f"no surge instance (the quotas leave under 2 free?): {scaling}")
    # BINPACK goes beside these in the one request set SageMaker accepts (final review: "accepted alongside")
    assert scaling["Status"] == "ENABLED" and variant.get("InferenceAmiVersion"), said(variant)
    assert variant["RoutingConfig"] == {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"}, said(variant)
    spec = ic["Specification"]
    assert ic["RuntimeConfig"]["CopyCount"] == k, said(ic)
    assert spec["ComputeResourceRequirements"] == render.gpu_ic(TYPE, 1), said(spec)
    assert spec["SchedulingConfig"] == BINPACK, said(spec)
    tracking = [
        r["request"]["TargetTrackingScalingPolicyConfiguration"]
        for r in doc["requests"]
        if r["request"].get("PolicyType") == "TargetTrackingScaling"
    ]
    assert len(tracking) == 2 and all(c.get("DisableScaleIn") is True for c in tracking), said(tracking)  # run 3
    hold = render.step_of(doc["requests"], render.HOLD)
    assert hold is not None and hold["request"]["MinCapacity"] == k, said(hold)
    wake = next(r for r in doc["requests"] if r["name"] == render.ResourceNames.of(dep).wake_policy)["request"]
    assert wake["StepScalingPolicyConfiguration"]["StepAdjustments"][0]["ScalingAdjustment"] == k, said(wake)
    by = {r["name"]: r["request"] for r in doc["requests"]}
    step = by[render.ResourceNames.of(dep).idle_policy]["StepScalingPolicyConfiguration"]
    assert (step["AdjustmentType"], step["StepAdjustments"]) == (
        "ExactCapacity",
        [{"MetricIntervalUpperBound": 0, "ScalingAdjustment": 0}],
    ), said(step)
    alarm = by[render.ResourceNames.of(dep).idle_alarm]
    stat = alarm["Metrics"][0]["MetricStat"]  # FILL(m1, 1) since the idle-wake fix (render.idle_release)
    quiet = [
        stat["Metric"]["MetricName"],
        stat["Stat"],
        stat["Period"],
        alarm["Metrics"][1]["Expression"],
        *(alarm[key] for key in ("EvaluationPeriods", "Threshold", "ComparisonOperator", "TreatMissingData")),
    ]
    assert quiet == [
        "ConcurrentRequestsPerCopy",
        "Maximum",
        60,
        "FILL(m1, 1)",
        15,
        0.001,
        "LessThanThreshold",
        "notBreaching",
    ], said(alarm)
    price = instances.price(TYPE, harness.REGION)
    assert doc["price_per_hour"] == price, said(doc["price_per_hour"])
    cost, tail = ConsentView({"plan": doc}, None).view["first"]["cost"], doc["idle_tail"]
    assert (cost["copies"], cost["instances"]) == ([0, k], [0, 1]), said(cost)
    wake_usd = round(price["usd"] * (WAKE_S["gpu"] + tail["to_zero_instances_s"]) / 3600, 2)
    assert cost["per_wake_usd"] == wake_usd, said(cost)
    a = doc["engine"]["availability"]
    assert (a["copies"], a["instances"]) == (k, 1), said(a)
    scale = next(x for x in EngineCard.of(doc).lines() if x.startswith("scale:"))
    assert f"up to {k} copies on one instance" in scale, said(scale)
    codes = {w["code"] for w in doc["warnings"]}
    assert "instance-billed-whole" not in codes, said(codes)


def record(measured: dict, findings: list[str], watch: Watch, t0: float) -> None:
    """The run's numbers and the Watch's states as they changed (seconds from t0): EVIDENCE with RECORD_SWITCH=1 once
    down has run, else .integration/evidence/ (git-ignored, so a run leaves the tree clean). No account
    information: no name, ARN or account ID."""
    timeline, last = [], None
    for s in list(watch.states):
        now = (s["endpoint"], s["instances"], s["ic"], s["copies"])
        if now != last:
            timeline.append(
                {"t": round(s["t"] - t0, 1), "endpoint": now[0], "instances": now[1], "ic": now[2], "copies": now[3]}
            )
            last = now
    data = {
        "instance_type": TYPE,
        "measured": time.strftime("%Y-%m-%d"),
        **measured,
        "findings": findings,
        "unmeasured": UNMEASURED,
        "timeline": timeline,
    }
    tracked = os.environ.get(RECORD_SWITCH) == "1" and "down" in measured
    path = EVIDENCE if tracked else testenv.local_dir() / "evidence" / EVIDENCE.name
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, default=str)
    # a GPU uuid's last 12 hex digits can all be digits, which the account-info guard reads as an account ID
    path.write_text(re.sub(r"(GPU-[0-9a-f]{8})[0-9a-f-]{28}", r"\1", text) + "\n", encoding="utf-8")


def test_a_copy_names_its_gpu_and_a_dip_below_k_is_found():
    """Offline (the tooling suite): the identity order (R6) and start's scale-in check."""
    assert identity({"uuids": ["GPU-a"], "cuda_visible": "0", "nvidia_visible": "GPU-b"}) == "GPU-a"
    assert identity({"uuids": [], "cuda_visible": "0", "nvidia_visible": "3"}) == "3"  # Ray's 0 is no identity
    for none in ("", "all", "none", "void", "ALL"):
        assert identity({"uuids": ["GPU-a", "GPU-b"], "cuda_visible": "3", "nvidia_visible": none}) == "3"
    assert identity({}) == ""

    def states(*copies):
        return [{"copies": c} for c in copies]

    assert scaled_in_before_k(states((0, 0), (0, 8), (3, 8), (8, 8)), 8) == []
    assert scaled_in_before_k(states((0, 8), (3, 8), (3, 3), (3, 8), (8, 8), (8, 2)), 8) == [(3, 3)]
    assert scaled_in_before_k(states((None, None), (0, 1)), 8) == []  # never asked for k: nothing to miss


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one ml.p4d.24xlarge GPU test at a time (gpu.lock); 2 instances at the update's surge")
@pytest.mark.aws_instances(2)  # RUN_PEAK: the update in place's surge instance beside the serving one
def test_k_copies_pack_one_instance_each_on_its_own_gpu_then_down_leaves_nothing(t2, approve_plan):
    assert TYPE in testenv.TEST_TYPES, testenv.TEST_TYPES
    k = render.per_instance(TYPE, render.gpu_ic(TYPE, 1))
    assert k == instances.gpu_count(TYPE) == 8
    admin = t2.admin  # never t2 in an assert: its repr names the account
    # 0. Before any create: what is up already, a leftover too, plus this run's peak fits the account's p4d cap
    up = live_of(admin, TYPE)
    if up + RUN_PEAK > P4D_CAP:
        pytest.skip(f"{up} {TYPE} instances are up in the region: with this run's {RUN_PEAK} that is over {P4D_CAP}")
    sm, t0 = targets.get("sagemaker"), time.monotonic()
    findings: list[str] = []
    measured: dict = {"k": k, "p4d_up_before": up}  # each step's numbers, for the evidence
    dep, d = t2.init_blank("fill-node", instance_type=TYPE)
    watch = Watch(admin, dep)  # every 5 s: the instances and copies each step reads its timings from
    watch.start()
    try:
        # 1. Plan (read-only)
        code = (d / "app" / "deployment.py").read_text(encoding="utf-8")
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", PREDICT)
        (d / "app" / "deployment.py").write_text(code, encoding="utf-8")
        cfg = load_app(d / APP_FILE)
        cfg.wake, cfg.wake_set, cfg.warm_s = "traffic", True, None  # a call wakes it; no warm window
        harness.rewrite_app(d, cfg)
        doc = harness.plan("deploy", d)
        check_plan(doc, dep, k)

        # 2. Deploy: CreateInferenceComponent took BINPACK beside ManagedInstanceScaling, the AMI and least outstanding
        # requests; right after it returns, inside the idle tail's hold
        t_deploy = time.monotonic()
        result = harness.deploy(doc, approve_plan)
        done, wall_done = time.monotonic(), datetime.now(timezone.utc)
        per = result.get("per_instance")
        assert per == k, said(result)
        held = bounds_of(admin, dep)
        assert held == (k, k), held  # I1: end_hold_at_tail sent tail_floor
        n = render.ResourceNames.of(dep)
        end = admin.client("application-autoscaling").describe_scheduled_actions(
            ServiceNamespace="sagemaker",
            ResourceId=n.resource_id,
            ScalableDimension=render.DIM,
            ScheduledActionNames=[n.idle_from],
        )["ScheduledActions"]
        ends = [a["ScalableTargetAction"] for a in end]  # the action alone: it carries its ARN
        assert ends == [{"MinCapacity": 0}], said(ends)
        pols = {
            p["PolicyName"]: p
            for p in admin.client("application-autoscaling").describe_scaling_policies(
                ServiceNamespace="sagemaker", ResourceId=n.resource_id, ScalableDimension=render.DIM
            )["ScalingPolicies"]
        }
        idle = pols.get(n.idle_policy) or {}
        exact = (idle.get("StepScalingPolicyConfiguration") or {}).get("AdjustmentType")
        assert exact == "ExactCapacity", said(sorted(pols))
        off = [
            (pols.get(p) or {}).get("TargetTrackingScalingPolicyConfiguration", {}).get("DisableScaleIn")
            for p in (n.tt_policy, n.guard_policy)
        ]
        assert off == [True, True], off  # run 3: target tracking only scales out at k > 1
        alarms = admin.client("cloudwatch").describe_alarms(AlarmNames=[n.idle_alarm])["MetricAlarms"]
        acts = [a["AlarmActions"] == [idle["PolicyARN"]] for a in alarms]
        assert acts == [True], acts  # booleans only: the actions are ARNs
        settings = Ledger(state.ledger_path(dep)).replay().settings
        recorded = (settings.get("per_instance"), settings.get("instance_ceiling"))
        assert recorded == (k, 2), recorded
        woken = Wake.of(dep)
        assert woken == Wake("traffic", k), woken
        loaded = wait_for(lambda: ic_state(admin, dep)[:2], lambda c: c == (k, k), COPIES_S, "k copies deployed")
        assert running_instances(admin, dep) == 1
        check_status(t2, dep, k)
        states = after(watch, t_deploy)
        assert most(states, "instances") == 1, "the deploy's k copies took a second instance"
        measured["deploy"] = {
            "seconds": round(done - t_deploy, 1),
            "k_after_return_s": loaded,
            "placement": placement(admin, dep, findings, "deploy"),
            "first_copy_s": first_with(states, t_deploy, 1),
            "kth_copy_s": first_with(states, t_deploy, k),
        } | own_gpus(dep, k, findings, "deploy")
        later = bounds_of(admin, dep)  # still inside the hold (the plan's tail to 0 copies): Min k holds
        assert later == (k, k), (later, round(time.monotonic() - done, 1))
        quiet = time.monotonic()  # the last call is done: the all-at-once scale-in's 15 quiet minutes count from here

        # 3. Scale to zero after a long hold (run 3 fix review I1): `idle off` holds the k copies (Min k) while the idle
        # alarm goes to ALARM; `idle on` then sets Min 0 at its idle tail's end with no new alarm transition, so only
        # CloudWatch re-invoking the idle policy can release them; then the instance; then one call wakes k copies
        rc, out = t2.pty("idle", "off", "--dir", str(d), timeout=900)
        assert rc == 0, said(out)
        assert (warm := bounds_of(admin, dep)) == (k, k), warm

        def alarm_state() -> str:
            if time.monotonic() - quiet > QUIET_S:  # M1: with target tracking's scale-in off, nothing else releases
                pytest.fail(
                    said(
                        f"the idle alarm hasn't gone to ALARM {QUIET_S} s after the last call: "
                        f"{wake_alarm(admin, dep, wall_done, 'idle_alarm', 'idle_policy')}"
                    )
                )
            return idle_alarm_state(admin, dep)

        wait_for(alarm_state, lambda a: a == "ALARM", QUIET_S + 120, "the idle alarm's ALARM")
        alarmed = round(time.monotonic() - quiet, 1)
        t_on, wall_on = time.monotonic(), datetime.now(timezone.utc)
        rc, out = t2.pty("idle", "on", "--dir", str(d), timeout=900)
        assert rc == 0, said(out)
        min0: list[tuple[float, str]] = []  # when idle on's hold end set Min 0, and the idle alarm's state then
        armed: list[float] = []  # since when the idle alarm is in ALARM over min copies 0, copies still asked for

        def to_zero() -> tuple[int, int, str]:
            got, low, state_now = ic_state(admin, dep), bounds_of(admin, dep)[0], idle_alarm_state(admin, dep)
            if low == 0 and not min0:
                min0.append((time.monotonic(), state_now))
            if got[1] and low == 0 and state_now == "ALARM":
                armed[:] = armed or [time.monotonic()]
                if time.monotonic() - armed[0] > ARMED_S:  # a wrong design costs minutes, not TAIL_S
                    pytest.fail(
                        said(
                            f"the idle alarm is in ALARM over min copies 0 and {got[:2]} copies are still "
                            f"asked for after {ARMED_S} s: {story(admin, dep, wall_done)}"
                        )
                    )
            else:
                armed.clear()
            return got

        wait_for(to_zero, lambda s: s == (0, 0, "InService"), TAIL_S, "the scale to zero")
        zero, wall_zero = time.monotonic(), datetime.now(timezone.utc)
        dropped = wake_alarm(admin, dep, wall_done, "idle_alarm", "idle_policy")
        on_s = round((wall_on - wall_done).total_seconds(), 1)
        if min0 and min0[0][1] != "ALARM":  # the alarm left ALARM before Min 0: this run didn't test the re-invocation
            finding(findings, "idle-alarm-not-in-alarm-at-min-0", state=min0[0][1], **dropped)
        if [h for h in dropped["history"] if h[0] >= on_s and "to ALARM" in h[1]]:  # a fresh transition released it
            finding(findings, "idle-release-by-a-new-transition", history=dropped["history"])
        tale = story(admin, dep, wall_done)  # the hold's end, the release, and anything else that scaled
        releases = [a["to"] for a in tale if a["by"] == "idle" and a["to"] is not None and a["status"] == "Successful"]
        assert releases == [0], said(tale)  # (0, 0) came from the idle policy, in one activity (run 3's fix)
        tracked_in = [
            a for a in tale if a["by"] in {"target-tracking", "guard"} and a["to"] is not None and a["to"] < k
        ]
        if tracked_in:
            finding(findings, "target-tracking-scaled-in", activities=tracked_in)  # DisableScaleIn at k > 1
        alarm_states: list[tuple[float, str]] = []  # the idle alarm's state while the instance goes (review I2, B)

        def instance_count() -> int:
            state_now = idle_alarm_state(admin, dep)
            if not alarm_states or alarm_states[-1][1] != state_now:
                alarm_states.append((round(time.monotonic() - zero, 1), state_now))
            return running_instances(admin, dep)

        wait_for(instance_count, lambda i: i == 0, RELEASE_S, "the idle instance's release")
        points = per_copy_points(admin, dep, wall_zero)  # whole minutes after (0, 0): at 0 copies
        if at_zero := [p for p in points if p[0] >= 0]:
            finding(findings, "per-copy-metric-at-zero-copies", points=at_zero)
        part = sorted({s["copies"][0] for s in after(watch, done) if 0 < (s["copies"][0] or 0) < k})
        # desired 1 to k-1 after idle on: a scale-in other than the all-at-once one (none since run 3's fix)
        between = sorted({s["copies"][1] for s in after(watch, t_on) if 0 < (s["copies"][1] or 0) < k})
        measured["tail"] = {
            "to_zero_copies_s": round(zero - done, 1),
            "to_zero_instances_s": round(time.monotonic() - done, 1),
            "idle_alarm_after_last_call_s": alarmed,
            "idle_on_after_done_s": on_s,
            "min_0_after_idle_on_s": round(min0[0][0] - t_on, 1) if min0 else None,
            "idle_alarm_at_min_0": min0[0][1] if min0 else None,
            "release_after_min_0_s": round(zero - min0[0][0], 1) if min0 else None,
            "idle_release": dropped,
            "idle_alarm_after_zero": alarm_states,
            "per_copy_points": points,
            "desired_between": between,
            "story": tale,
            "planned": doc["idle_tail"],
            "part_filled": part,
        }
        at_wake = idle_alarm_state(admin, dep)  # ALARM here with points at 0 copies would undo the wake (I2)
        t_wake, wall_wake = time.monotonic(), datetime.now(timezone.utc)
        r = t2.cli("invoke", "--dir", str(d), "--data", "{}", "--json")
        rc, text = r.returncode, scrub((r.stdout + r.stderr).decode(errors="replace"))[-2000:]
        assert rc != 0 and "waking" in text, text
        asked = wait_for(lambda: ic_state(admin, dep)[1], lambda c: c == k, 60, "the wake's CopyCount", poll_s=5)
        # gpubox invoke never calls InvokeEndpoint at 0 copies: a user's own call does, so the wake alarm can fire
        if NO_CAPACITY not in (answer := raw_call(dep)):
            finding(findings, "wake-raw-call-not-no-capacity", answer=answer)

        def serves() -> int:
            not_undone(admin, dep, wall_wake)  # fail fast: never wait out SERVE_S on a wake the release keeps undoing
            return t2.cli("invoke", "--dir", str(d), "--data", "{}", "--json").returncode

        wait_for(serves, lambda c: c == 0, SERVE_S, "the woken deployment's first 200", poll_s=20)
        first_200 = round(time.monotonic() - t_wake, 1)
        fired = wake_alarm(admin, dep, wall_wake)
        if not fired["alarm"]:  # SageMaker didn't count the raw call: desired <= Max below tests nothing
            finding(findings, "wake-alarm-never-alarmed", **fired)
        if not fired["activities"]:  # the alarm's step left no activity, not even a not-scaled one
            finding(findings, "wake-alarm-no-activity", **fired)

        def woken() -> tuple[int, int]:
            not_undone(admin, dep, wall_wake)
            return ic_state(admin, dep)[:2]

        try:  # nothing holds a traffic wake's copies; target tracking can't scale in at k > 1, so fewer is SageMaker's
            wait_for(woken, lambda c: c == (k, k), COPIES_S, "k copies woken")
        except AssertionError:
            finding(findings, "wake-under-k-copies", k=k, reached=ic_state(admin, dep)[:2])
        not_undone(admin, dep, wall_wake)
        assert running_instances(admin, dep) == 1
        woke = after(watch, t_wake)
        assert most(woke, "copies", 1) <= k  # the alarm's step k on top of the wake's k never asks over the Max
        assert most(woke, "instances") == 1, "the wake's k copies took a second instance"
        measured["wake"] = {
            "desired_k_s": asked,
            "first_200_s": first_200,
            "first_copy_s": first_with(woke, t_wake, 1),
            "kth_copy_s": first_with(woke, t_wake, k),
            "raw_call": answer,
            "idle_alarm_at_wake": at_wake,
            **fired,
        } | own_gpus(dep, k, findings, "wake")

        # 4. stop to 0 copies and 0 instances (from any copy count), then start: one instance launched for k copies
        stop = harness.plan("stop", d)
        stopped = sm.apply(stop, approve_plan(stop), harness.emitter(dep))
        assert stopped["copies"] == 0, said(stopped)
        released = wait_for(lambda: running_instances(admin, dep), lambda i: i == 0, RELEASE_S, "the stop's release")
        start = harness.plan("start", d)
        per = start.get("per_instance")
        assert per == k, per
        t_start = time.monotonic()
        started = sm.apply(start, approve_plan(start), harness.emitter(dep))
        returned = ic_state(admin, dep)[:2]
        assert started["copies"] == k, said(started)
        wait_for(lambda: ic_state(admin, dep)[:2], lambda c: c == (k, k), COPIES_S, "k copies started")
        assert running_instances(admin, dep) == 1
        ran = after(watch, t_start)
        assert most(ran, "instances") == 1, "the start's k copies took a second instance"
        # start settles at one copy in service and its hold asks for k (3d22671): a scale-in before the k-th loaded
        # is SageMaker's timing (final review Minor 1)
        if missed := scaled_in_before_k(ran, k):
            finding(findings, "start-scaled-in-before-k", k=k, copies=missed)
        check_status(t2, dep, k)
        measured["start"] = {
            "stop_to_zero_instances_s": released,
            "seconds": started["seconds"],
            "copies_at_return": returned,
            "first_copy_s": first_with(ran, t_start, 1),
            "kth_copy_s": first_with(ran, t_start, k),
            "scaled_in_before_k": missed,
        }

        # 5. An update in place over the start's k copies (an [env] change makes a new Model)
        set_env(d, VERSION="2")
        live = ic_state(admin, dep)
        v2 = harness.plan("deploy", d)
        retargeted = [r["kind"] for r in v2["requests"] if r["kind"] == "scaling-policy" and r["action"] == "update"]
        assert retargeted == [], retargeted  # plan read DisableScaleIn on the live policies (preflight.live_state)
        mode = v2["engine"]["availability"].get("update")
        assert mode == "rolling", said(v2["engine"]["availability"])  # live_per == k
        hold = render.step_of(v2["requests"], render.HOLD)
        hold_min = None if hold is None else hold["request"]["MinCapacity"]
        # the live desired copies, never over the Max (idle release review I1): nothing scales in what serves
        assert hold_min == min(max(1, live[1]), k), (hold_min, live)
        since = len(read_events(state.events_path(dep)))
        t_up, wall_up = time.monotonic(), datetime.now(timezone.utc)
        harness.deploy(v2, approve_plan)  # a busy refusal of UpdateInferenceComponent fails it here
        wall_updated = datetime.now(timezone.utc)  # the update and its smoke are over; a later release is legitimate
        held = bounds_of(admin, dep)
        assert held == (k, k), held  # the tail hold: Min k after the update
        detail = next(
            e["detail"]
            for e in read_events(state.events_path(dep))[since:]
            if e["phase"] == "update-ic" and e["status"] == "succeeded"
        )
        rolling = detail.get("rolling")
        assert rolling is False, said(detail)  # k live copies: blue/green, no DeploymentConfig
        model, want = described(admin, dep)["Specification"]["ModelName"], model_of(v2)  # the plan carries ARNs
        assert model == want, said("the IC doesn't run the update's Model")
        wait_for(lambda: ic_state(admin, dep)[:2], lambda c: c == (k, k), COPIES_S, "k copies updated")
        updated = round(time.monotonic() - t_up, 1)
        harness.wait_in_service(admin, dep, instances=1, timeout_s=RELEASE_S)  # the surge instance released
        peak = most(after(watch, t_up), "instances")
        assert peak <= RUN_PEAK, peak
        if peak != RUN_PEAK:
            finding(findings, "update-without-the-surge-instance", most_instances=peak)
        measured["update"] = {
            "live_copies_at_plan": live[:2],
            "hold_min": hold_min,
            "rolling": rolling,
            "seconds": updated,
            "most_instances": peak,
            "to_one_instance_s": round(time.monotonic() - t_up, 1),
            "placement": placement(admin, dep, findings, "update"),
            "idle_release": wake_alarm(admin, dep, wall_up, "idle_alarm", "idle_policy"),
        }
        cut = [
            a.get("Description", "")
            for a in activities(admin, dep, wall_up, "idle_policy")
            if not a.get("NotScaledReasons") and a["StartTime"] <= wall_updated
        ]
        if cut:  # the update's hold (the live copies) should keep it from setting any (review I1, re-review N2)
            finding(findings, "idle-release-during-update", activities=cut)

        # 6. down: the receipt prices the most instances an endpoint config allowed, at least over what this test saw
        settings = Ledger(state.ledger_path(dep)).replay().settings
        ceiling, base = settings["instance_ceiling"], settings["instance_base"]
        down = harness.plan("down", d)
        seen_up = time.monotonic() - done  # the endpoint stood from the deploy's return until this down
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        leftovers = [said(i) for i in rec["leftovers"]]
        assert leftovers == [], leftovers
        got = (rec["instances"], rec["update_instances"], ceiling)
        assert got == (base, RUN_PEAK - base, RUN_PEAK) and rec["update_hours"] > 0, got  # the update ran the surge
        spans = [
            ((parse_ts(w["to"]) - parse_ts(w["from"])).total_seconds() / 3600, w["price_per_hour"]["usd"])
            for w in rec["windows"]
        ]
        bound, usd = rec["usd_upper_bound"], instances.price(TYPE, harness.REGION)["usd"]
        cost = sum(h * rate for h, rate in spans)
        assert receipt._up(base * cost) <= bound <= receipt._up(ceiling * cost), said(rec)
        assert rec["endpoint_hours"] * 3600 >= seen_up and bound >= base * seen_up / 3600 * usd, (bound, seen_up)
        standing = [
            said(f"{i['kind']} {i['name']}")
            for i in t2.standing(dep, harness.gone_prefixes(harness.ledger_prefixes(dep), rec))
        ]
        assert standing == [], standing
        left_alarms = admin.client("cloudwatch").describe_alarms(AlarmNames=[n.alarm, n.idle_alarm])
        assert left_alarms["MetricAlarms"] == [], said([a["AlarmName"] for a in left_alarms["MetricAlarms"]])
        measured["down"] = {key: rec[key] for key in ("instances", "endpoint_hours", "usd_upper_bound")}
    finally:
        watch.stop()
        left = [said(f"{i['kind']} {i['name']}") for i in t2.reap(dep)]  # before the record: nothing may delay it
        record(measured, findings, watch, t0)
        assert left == [], left
    # after down, its receipt, the standing check and the reaper: the cleanup always ran first
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)

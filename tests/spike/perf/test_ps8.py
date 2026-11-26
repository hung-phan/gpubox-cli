"""PS8 (how `auto` behaves) and PS9 (scheduled warm windows), on one gpubox-shaped GLiNER2 IC endpoint on
ml.c6i.xlarge with MaxInstanceCount 3. The app is the template (no knob), which serves one request at a time, so a
copy's in-flight count is its queue. Every Application Auto Scaling object is real: a tagged scalable target,
target tracking on ConcurrentRequestsPerCopyHighResolution (target 2), an InvocationsPerCopy guard policy and
scheduled actions.

Phases (closed-loop concurrency 3: one copy then carries 3 in flight, above the target 2, so target tracking wants
ceil(3 / 2) = 2 copies; two copies carry 1.5 each, so 2 is the steady state and a 3rd copy is an overshoot):
- P0, spend guard: MaxCapacity 1 under load (bench's default pin, design 6.4). No second copy or instance may appear.
- P1: MaxCapacity 3, ScaleOutCooldown 60 s. Time until the second copy serves; whether a 3rd is added while the first
  new instance launches (ML review finding 11); then the load stops and scale-in is timed.
- P2: the same scale-out with ScaleOutCooldown 360 s.
- P3, guard: with 2 copies, the load switches to fast requests (`{"probe": "host"}`) at a paced rate that keeps
  InvocationsPerCopy just under the guard's target while concurrency collapses (AWS's case: requests become short,
  [as-fast]). The guard should hold 2 copies after the concurrency policy's scale-in alarm fires. Control: the guard
  policy is deleted and the same load continues; concurrency alone should then scale in.
- PS9: min 0, copies drained to 0, then a scheduled action sets min 1 a few minutes ahead and another sets min 0
  four minutes later. Both must apply (the first wakes the copy).
"""

import json
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from tests.spike import sm
from tests.spike.perf import common as c

CPU = sm.CPU_INSTANCE
TARGET = 2.0
LOAD_C = 3
GUARD_PER_MIN = 600.0  # InvocationsPerCopy target (per copy per minute) for the guard policy
BODY = {"text": c.EXAMPLES[1]["text"], "labels": c.EXAMPLES[1]["labels"]}


class Loader:
    """Background load that records each reply's time, status and serving host."""

    def __init__(self, run, ep: str, ic: str) -> None:
        self.rt = run.session.client(
            "sagemaker-runtime",
            config=Config(
                max_pool_connections=64, retries={"total_max_attempts": 1, "mode": "standard"}, read_timeout=75
            ),
        )
        self.ep, self.ic = ep, ic
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.replies: list[tuple[float, int, str | None]] = []
        self.threads: list[threading.Thread] = []

    def _one(self, body: dict) -> None:
        payload = json.dumps({**body, "nonce": f"{time.time():.6f}"}).encode()
        try:
            r = self.rt.invoke_endpoint(
                EndpointName=self.ep, InferenceComponentName=self.ic, Body=payload, ContentType="application/json"
            )
            host = json.loads(r["Body"].read()).get("host")
            rec = (time.time(), 200, host)
        except ClientError as e:
            rec = (time.time(), e.response["ResponseMetadata"]["HTTPStatusCode"], None)
        except BotoCoreError:
            rec = (time.time(), 0, None)
        with self.lock:
            self.replies.append(rec)

    def closed(self, concurrency: int, body: dict) -> "Loader":
        def worker() -> None:
            while not self.stop.is_set():
                self._one(body)

        self.threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
        for t in self.threads:
            t.start()
        return self

    def paced(self, rps: float, body: dict) -> "Loader":
        from concurrent.futures import ThreadPoolExecutor

        def sched() -> None:
            with ThreadPoolExecutor(64) as pool:
                t0, i = time.monotonic(), 0
                while not self.stop.is_set():
                    due = t0 + i / rps
                    wait = due - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    pool.submit(self._one, body)
                    i += 1

        self.threads = [threading.Thread(target=sched, daemon=True)]
        self.threads[0].start()
        return self

    def halt(self) -> None:
        self.stop.set()
        for t in self.threads:
            t.join(120)

    def hosts_since(self, since: float) -> Counter:
        with self.lock:
            return Counter(h for t, s, h in self.replies if t >= since and s == 200 and h)

    def summary(self, since: float = 0.0) -> dict:
        with self.lock:
            rows = [r for r in self.replies if r[0] >= since]
        codes = Counter(r[1] for r in rows)
        span = (rows[-1][0] - rows[0][0]) if len(rows) > 1 else 0
        return {"replies": len(rows), "codes": dict(codes), "rps": round(len(rows) / span, 2) if span else None}


class Monitor:
    """Samples the IC, the endpoint and the policies' alarms every 10 s, recording changes."""

    def __init__(self, run, ep: str, ic: str, ledger) -> None:
        self.run, self.ep, self.ic, self.ledger = run, ep, ic, ledger
        self.t0 = time.time()
        self.events: list[dict] = []
        self.alarm_names: list[str] = []
        self.last: dict = {}

    def policy_alarms(self) -> dict[str, str]:
        """Each policy alarm's name -> "<policy suffix>:<High|Low>" (e.g. "tt:Low", "guard:High")."""
        aas = self.run.session.client("application-autoscaling")
        pols = aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=f"inference-component/{self.ic}")
        out = {}
        for p in pols["ScalingPolicies"]:
            short = p["PolicyName"].rsplit("-", 1)[-1]
            for a in p.get("Alarms", []):
                side = "High" if "AlarmHigh" in a["AlarmName"] else "Low" if "AlarmLow" in a["AlarmName"] else "?"
                out[a["AlarmName"]] = f"{short}:{side}"
        return out

    def tick(self) -> dict:
        st = c.ic_state(self.run, self.ic)
        n = c.instances(self.run, self.ep)
        self.ledger.sample(self.ep, n)
        cw = self.run.session.client("cloudwatch")
        names = self.policy_alarms()
        states = {}
        if names:
            for a in cw.describe_alarms(AlarmNames=list(names)[:100])["MetricAlarms"]:
                states[names[a["AlarmName"]]] = a["StateValue"]
        cur = {"ic": st["status"], "current": st["current"], "desired": st["desired"], "instances": n, "alarms": states}
        if cur != self.last:
            self.events.append({"t": round(time.time() - self.t0, 1), "wall": round(time.time(), 1), **cur})
            self.last = cur
        return cur

    def run_for(self, seconds: float, until=None) -> dict:
        end = time.time() + seconds
        cur = self.tick()
        while time.time() < end:
            if until and until(cur):
                break
            time.sleep(10)
            cur = self.tick()
        return cur


def register(run, ic: str, lo: int, hi: int) -> None:
    """Register (tagged) the first time; later calls only move min and max (AAS refuses Tags on an existing target)."""
    aas, rid = run.session.client("application-autoscaling"), f"inference-component/{ic}"
    kw: dict[str, Any] = {
        "ServiceNamespace": "sagemaker",
        "ResourceId": rid,
        "ScalableDimension": c.DIM,
        "MinCapacity": lo,
        "MaxCapacity": hi,
    }
    if not aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid])["ScalableTargets"]:
        kw["Tags"] = {t["Key"]: t["Value"] for t in run.tags()}
    aas.register_scalable_target(**kw)
    if ("scalable-target", rid) not in run.created:
        run.record("scalable-target", rid)


def put_tt(run, ic: str, name: str, metric: str, target: float, out_cd: int, in_cd: int = 300) -> dict:
    aas = run.session.client("application-autoscaling")
    r = aas.put_scaling_policy(
        PolicyName=run.name(name),
        ServiceNamespace="sagemaker",
        ResourceId=f"inference-component/{ic}",
        ScalableDimension=c.DIM,
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": target,
            "ScaleInCooldown": in_cd,
            "ScaleOutCooldown": out_cd,
            "PredefinedMetricSpecification": {"PredefinedMetricType": metric},
        },
    )
    alarms = [a["AlarmName"] for a in r.get("Alarms", [])]
    cw = run.session.client("cloudwatch")
    config = [
        {
            k: a.get(k)
            for k in (
                "AlarmName",
                "MetricName",
                "Statistic",
                "ExtendedStatistic",
                "Period",
                "EvaluationPeriods",
                "DatapointsToAlarm",
                "Threshold",
                "ComparisonOperator",
            )
        }
        | {"metrics": a.get("Metrics")}
        for a in cw.describe_alarms(AlarmNames=alarms)["MetricAlarms"]
    ]
    return {"policy": run.name(name), "arn": r["PolicyARN"], "alarms": config}


def phase_metrics(run, ic: str, start: float, end: float) -> dict:
    return {
        "concurrent_per_copy_max_10s": c.metric_series(run, "ConcurrentRequestsPerCopy", ic, start, end, 10, "Maximum"),
        "invocations_per_copy_60s": c.metric_series(run, "InvocationsPerCopy", ic, start, end, 60, "Sum"),
    }


def first_t(events: list[dict], pred, since: float) -> float | None:
    return next((round(e["wall"] - since, 1) for e in events if e["wall"] >= since and pred(e)), None)


def scale_out(run, ep, ic, mon: Monitor, ledger, label: str, out_cd: int, deadline_s: float = 1800) -> dict:
    """Load at concurrency 3 from one copy; follow until 2 copies serve for 5 min (or the deadline)."""
    put = put_tt(run, ic, "tt", "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution", TARGET, out_cd)
    t0 = time.time()
    ld = Loader(run, ep, ic).closed(LOAD_C, BODY)
    serving2 = None
    try:
        end = t0 + deadline_s
        while time.time() < end:
            mon.tick()
            if serving2 is None and len(ld.hosts_since(time.time() - 30)) >= 2:
                serving2 = round(time.time() - t0, 1)
            if serving2 is not None and time.time() - t0 - serving2 >= 300:
                break
            time.sleep(10)
    finally:
        load_summary = ld.summary(t0)
        hosts = dict(ld.hosts_since(t0))
        ld.halt()
    t_end = time.time()
    ev = mon.events
    return {
        "label": label,
        "scale_out_cooldown_s": out_cd,
        "policy": put,
        "t0": t0,
        "desired_2_s": first_t(ev, lambda e: (e["desired"] or 0) >= 2, t0),
        "instances_2_s": first_t(ev, lambda e: e["instances"] >= 2, t0),
        "copies_2_s": first_t(ev, lambda e: (e["current"] or 0) >= 2, t0),
        "second_copy_serving_s": serving2,
        "desired_3_s": first_t(ev, lambda e: (e["desired"] or 0) >= 3, t0),
        "max_desired": max((e["desired"] or 0) for e in ev if e["wall"] >= t0),
        "max_instances": max(e["instances"] for e in ev if e["wall"] >= t0),
        "load": load_summary,
        "hosts": hosts,
        "activities": c.scaling_activities(run, ic, t0),
        "metrics": phase_metrics(run, ic, t0 - 30, t_end + 30),
        "t_end": t_end,
    }


def scale_in(run, ic, mon: Monitor, label: str, to: int, deadline_s: float = 2400) -> dict:
    t0 = time.time()
    mon.run_for(deadline_s, until=lambda cur: (cur["desired"] or 0) <= to and (cur["current"] or 0) <= to)
    t1 = time.time()
    copies_s = round(t1 - t0, 1)
    mon.run_for(deadline_s, until=lambda cur: cur["instances"] <= to)
    return {
        "label": label,
        "t0": t0,
        "copies_back_s": copies_s,
        "instances_back_s": round(time.time() - t0, 1),
        "activities": c.scaling_activities(run, ic, t0),
    }


@pytest.mark.aws
@pytest.mark.aws_instances(3)  # MaxInstanceCount 3: three of the account's instance slots
def test_ps8_auto_and_ps9_scheduled():
    run = c.new_run("ps8")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {"status": "error", "run": run.run_id, "account": "<test-account>", "instance": CPU}
    result.update(target=TARGET, load_concurrency=LOAD_C, guard_per_min=GUARD_PER_MIN, max_instance_count=3)
    ep = ic = model = None
    mon = None
    try:
        c.guard(1.0, "PS8 + PS9 (about 2 h, up to 3 c6i instances)")
        weights = c.stage_weights(run, *c.GLINER2)
        bundle = c.upload_app(run, c.APPS / "gliner2")
        model = c.gliner2_model(run, "model", bundle, weights)
        cfg = c.endpoint_config(run, "cfg", CPU, max_instances=3)
        ep = c.endpoint(run, ledger, cfg, CPU)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        c.check_weights(run, weights)
        ic = c.create_ic(run, ep, model, **c.CPU_IC)
        result["ic_s"] = sm.wait_ic(run, ic, 2400)["seconds"]
        c.first_ok(run, ep, ic, BODY)
        mon = Monitor(run, ep, ic, ledger)
        # P0: spend guard (MaxCapacity 1) under the same load.
        register(run, ic, 1, 1)
        p0 = put_tt(run, ic, "tt", "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution", TARGET, 60)
        t0 = time.time()
        ld = Loader(run, ep, ic).closed(LOAD_C, BODY)
        mon.run_for(300)
        ld.halt()
        result["p0_spend_guard"] = {
            "policy": p0,
            "load": ld.summary(t0),
            "max_desired": max((e["desired"] or 0) for e in mon.events if e["wall"] >= t0),
            "max_instances": max(e["instances"] for e in mon.events if e["wall"] >= t0),
            "activities": c.scaling_activities(run, ic, t0),
            "metrics": phase_metrics(run, ic, t0 - 30, time.time() + 30),
        }
        rps1 = ld.summary(t0)["rps"] or 1.0
        result["one_copy_rps_at_c3"] = rps1
        mon.run_for(120)
        # P1: cooldown 60 s, then stop and time the scale-in.
        register(run, ic, 1, 3)
        c.guard(0.2, "PS8 P1")
        result["p1"] = scale_out(run, ep, ic, mon, ledger, "cooldown-60", 60)
        result["p1_scale_in"] = scale_in(run, ic, mon, "after P1", 1)
        # P2: cooldown 360 s.
        c.guard(0.15, "PS8 P2")
        result["p2"] = scale_out(run, ep, ic, mon, ledger, "cooldown-360", 360)
        # P3: guard. Fast requests keep InvocationsPerCopy at 95% of the guard target while concurrency collapses.
        copies = c.ic_state(run, ic)["current"] or 1
        rate = round(0.95 * GUARD_PER_MIN * copies / 60, 2)
        guard_pol = put_tt(run, ic, "guard", "SageMakerInferenceComponentInvocationsPerCopy", GUARD_PER_MIN, 60)
        t3 = time.time()
        ld = Loader(run, ep, ic).paced(rate, {"probe": "host"})
        try:
            mon.run_for(22 * 60)
            held = c.ic_state(run, ic)
            t_ctrl = time.time()
            run.session.client("application-autoscaling").delete_scaling_policy(
                PolicyName=run.name("guard"),
                ServiceNamespace="sagemaker",
                ResourceId=f"inference-component/{ic}",
                ScalableDimension=c.DIM,
            )
            mon.run_for(10 * 60, until=lambda cur: (cur["desired"] or 0) < copies)
        finally:
            fast = ld.summary(t3)
            ld.halt()
        ev = mon.events
        drop = first_t(ev, lambda e: (e["desired"] or 0) < copies, t3)
        result["p3_guard"] = {
            "copies_at_start": copies,
            "paced_rps": rate,
            "guard_policy": guard_pol,
            "load": fast,
            "copies_after_22_min_with_guard": held,
            "guard_held_22_min": drop is None or drop >= t_ctrl - t3,
            "scale_in_with_guard_s": drop if drop is not None and drop < t_ctrl - t3 else None,
            "control_scale_in_after_guard_deleted_s": first_t(ev, lambda e: (e["desired"] or 0) < copies, t_ctrl),
            "concurrency_low_alarm_first_alarm_s": first_t(ev, lambda e: e["alarms"].get("tt:Low") == "ALARM", t3),
            "guard_low_alarm_first_alarm_s": first_t(ev, lambda e: e["alarms"].get("guard:Low") == "ALARM", t3),
            "activities": c.scaling_activities(run, ic, t3),
            "metrics": phase_metrics(run, ic, t3 - 30, time.time() + 30),
        }
        # PS9: scheduled warm window on the InService IC.
        result["ps9"] = scheduled_window(run, ep, ic, mon)
        result["events"] = mon.events
        result["status"] = "complete"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        if mon:
            result["events"] = mon.events
        try:
            if ep:
                result["teardown_left"] = c.teardown_endpoint(
                    run, ep, [ic] if ic else [], [model] if model else [], ledger
                )
        finally:
            result["leftovers"] = sm.teardown(run)
            ledger.finish()
            result["cost"] = ledger.totals()
            ps9 = result.pop("ps9", None)
            c.write_evidence("ps8", "auto", result)
            if ps9 is not None:
                c.write_evidence("ps9", "scheduled", {"status": result["status"], "run": run.run_id, **ps9})
    assert result["leftovers"] == [], result["leftovers"]


def scheduled_window(run, ep: str, ic: str, mon: Monitor) -> dict:
    aas = run.session.client("application-autoscaling")
    rid = f"inference-component/{ic}"
    for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid)["ScalingPolicies"]:
        aas.delete_scaling_policy(
            PolicyName=p["PolicyName"], ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=c.DIM
        )
    register(run, ic, 0, 1)
    out: dict[str, Any] = {"drain_s": c.drain(run, ic)}
    out["instances_at_zero_copies"] = c.instances(run, ep)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    warm_at, cool_at = now + timedelta(minutes=3), now + timedelta(minutes=7)
    for name, at, lo in (("warm", warm_at, 1), ("cool", cool_at, 0)):
        aas.put_scheduled_action(
            ServiceNamespace="sagemaker",
            ScheduledActionName=run.name(name),
            ResourceId=rid,
            ScalableDimension=c.DIM,
            Schedule=f"at({at.strftime('%Y-%m-%dT%H:%M:%S')})",
            ScalableTargetAction={"MinCapacity": lo, "MaxCapacity": 1},
        )
    out["scheduled"] = [
        {k: str(a.get(k)) for k in ("ScheduledActionName", "Schedule", "ScalableTargetAction", "CreationTime")}
        for a in aas.describe_scheduled_actions(ServiceNamespace="sagemaker", ResourceId=rid)["ScheduledActions"]
    ]
    t_warm, t_cool = warm_at.timestamp(), cool_at.timestamp()
    target_log, first_200 = [], None
    while time.time() < t_cool + 150:
        mon.tick()
        t = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid])["ScalableTargets"][0]
        row = {"min": t["MinCapacity"], "max": t["MaxCapacity"]}
        if not target_log or target_log[-1][1:] != [row["min"], row["max"]]:
            target_log.append([round(time.time() - t_warm, 1), row["min"], row["max"]])
        if first_200 is None and time.time() > t_warm:
            code, _ = c.invoke_json(run, ep, ic, BODY)
            if code == 200:
                first_200 = round(time.time() - t_warm, 1)
        time.sleep(10)
    out.update(
        warm_at=warm_at.isoformat(),
        cool_at=cool_at.isoformat(),
        target_min_max_log_s_after_warm=target_log,
        first_200_after_warm_s=first_200,
        copies_events=[e for e in mon.events if e["wall"] >= t_warm - 60],
        activities=c.scaling_activities(run, ic, t_warm - 60),
    )
    out["warm_applied"] = any(row[1] == 1 and row[0] >= -15 for row in target_log)
    out["cool_applied"] = any(row[1] == 0 and row[0] >= (t_cool - t_warm) - 15 for row in target_log)
    return out

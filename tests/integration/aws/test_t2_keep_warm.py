"""T2 (keep warm, Task 7, 2026-10-24) on 1 x ml.c6i.xlarge each, us-east-1, the two in parallel (one slot each).
T2-H: `[scale] hold = "25m"` keeps one copy past the 15 min idle tail; its -idle-from action sets MinCapacity 0 at
done + 25 min, and target tracking's own scale-in at k = 1 then releases the idle copy (review M2: the seconds are
recorded). `gpubox start --hold 20m` does the same from a start. A plain `gpubox start` holds only through the idle
tail, never the deployed hold (Q3). T2-I: `[scale] idle_after = "20m"`, wake = "traffic" (Task 0's F2). The live alarm
is put back to the plain form main rendered before F2, and a redeploy upgrades it in place to the FILL alarm with the
idle policy's real ARN (Task 2's carry: k > 1 is out of reach on a CPU type, so the upgrade goes through idle_after's
k = 1 pair); a redeploy to "25m" updates its periods. A call inside the hold keeps the copy 22 min past it, which
target tracking's tail would have released; it is gone within 33 min of the call (the lag past 25 min is recorded for
IDLE_ALARM_LAG_S, 240). Then the wake from 0 copies stands. Both write docs/spikes/te/keep-warm.json, also on a failure.
Every wait is bounded by BUDGET_S of instance time; reap runs on every path, Ctrl-C included."""

import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from gpubox import ids
from gpubox.config import APP_FILE, load_app
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.lifecycle import IDLE_ALARM_LAG_S, IDLE_TAIL_CPU
from tests.harness import testenv
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.aws import t2 as harness

RECORD = Path(__file__).parents[3] / "docs/spikes/te/keep-warm.json"
INSTANCE = "ml.c6i.xlarge"
# read at import: the t2 fixture clears AWS_REGION for gpubox's children (they read ~/.gpubox/config.toml's region)
REGIONS = (os.environ.get("GPUBOX_AWS_REGION"), os.environ.get("AWS_REGION"))
BUDGET_S = 130 * 60  # every wait stops here: down starts within about 135 min of instance time (about $0.46 at most)
BODY = '{"x": 1}'


def _ic(sm, dep: str) -> dict:
    return sm.describe_inference_component(InferenceComponentName=ids.endpoint_name(dep))


def _copies(sm, dep: str) -> tuple[int, int]:
    rc = _ic(sm, dep)["RuntimeConfig"]
    return rc.get("CurrentCopyCount", 0), rc.get("DesiredCopyCount", 0)


def _settled_at_zero(sm, dep: str) -> bool:
    """0 copies and InService, not still Updating from the scale-in, so a start or a wake isn't refused."""
    return _ic(sm, dep)["InferenceComponentStatus"] == "InService" and _copies(sm, dep) == (0, 0)


def _left(deadline: float) -> float:
    return max(60.0, deadline - time.monotonic())


def _until(pred, limit_s: float, deadline: float, every_s: float = 10) -> float:
    """Seconds until `pred()`, polled; fails past `limit_s` or the test's budget."""
    start = time.monotonic()
    while not pred():
        assert time.monotonic() - start < limit_s, f"not within {limit_s} s"
        assert time.monotonic() < deadline, "the test's instance-time budget ran out"
        time.sleep(every_s)
    return time.monotonic() - start


def _sleep_to(t: float, deadline: float) -> None:
    assert t < deadline, "the test's instance-time budget would run out"
    time.sleep(max(0.0, t - time.monotonic()))


def _hold_end(aas, dep: str) -> float:
    """The -idle-from action's at() time as a Unix time (Application Auto Scaling reads at() as UTC)."""
    n = render.ResourceNames.of(dep)
    found = aas.describe_scheduled_actions(
        ServiceNamespace="sagemaker",
        ResourceId=n.resource_id,
        ScalableDimension=render.DIM,
        ScheduledActionNames=[n.idle_from],
    )
    (action,) = found["ScheduledActions"]
    assert action["ScalableTargetAction"] == {"MinCapacity": 0}, action
    return (
        datetime.fromisoformat(action["Schedule"].removeprefix("at(").removesuffix(")"))
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def _record(key: str, value: dict) -> None:
    """Merge one test's record into RECORD; the two run in parallel, so under a lock."""
    with (testenv.locks_dir() / "keep-warm-record.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        doc = json.loads(RECORD.read_text()) if RECORD.exists() else {}
        RECORD.write_text(json.dumps({**doc, key: value}, indent=1) + "\n")


def _blank(t2, name: str, **fields):
    dep, d = t2.init_blank(name, instance_type=INSTANCE)
    code = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
    )
    cfg = load_app(d / APP_FILE)
    for k, v in fields.items():
        setattr(cfg, k, v)
    harness.rewrite_app(d, cfg)
    return dep, d, cfg


@pytest.fixture(autouse=True)
def _us_east_1(t2):
    assert REGIONS == ("us-east-1", "us-east-1") and harness.REGION == "us-east-1", REGIONS
    assert t2.admin.region_name == "us-east-1"


@pytest.mark.aws
def test_a_hold_keeps_the_copy_past_the_idle_tail_and_a_plain_start_does_not_hold(t2):
    wall, deadline = time.monotonic(), time.monotonic() + BUDGET_S
    dep, d, cfg = _blank(t2, "keephold", hold_s=25 * 60, warm_s=4 * 3600)
    assert cfg.instance_type == INSTANCE and cfg.idle_after_s is None  # k = 1, target tracking's own scale-in
    sm, aas = t2.admin.client("sagemaker"), t2.admin.client("application-autoscaling")
    rec: dict = {}
    try:
        rc, out = t2.pty("deploy", "--dir", str(d), timeout=30 * 60)
        assert rc == 0, out[-2000:]
        end = _hold_end(aas, dep)
        rec["deploy_hold_s"] = round(end - time.time(), 1)  # from deploy's return to the hold's end
        assert 20 * 60 <= rec["deploy_hold_s"] <= 26 * 60, rec
        _sleep_to(time.monotonic() + 20 * 60, deadline)  # past the 15 min tail a demo copy would have gone after
        assert _copies(sm, dep) == (1, 1)
        _sleep_to(time.monotonic() + max(0.0, end - time.time()), deadline)
        # idle the whole hold: target tracking's scale-in alarm (k = 1, no idle_after) is in ALARM already
        rec["deploy_release_s"] = round(_until(lambda: _copies(sm, dep)[0] == 0, 10 * 60, deadline), 1)
        _until(lambda: _settled_at_zero(sm, dep), 10 * 60, deadline, every_s=15)
        rc, out = t2.pty("start", "--hold", "20m", "--dir", str(d), timeout=min(30 * 60, _left(deadline)))
        assert rc == 0, out[-2000:]
        end = _hold_end(aas, dep)
        rec["start_hold_s"] = round(end - time.time(), 1)
        assert 16 * 60 <= rec["start_hold_s"] <= 21 * 60, rec
        _sleep_to(time.monotonic() + rec["start_hold_s"] - 3 * 60, deadline)  # 15 min tail long past
        assert _copies(sm, dep) == (1, 1)
        _sleep_to(time.monotonic() + max(0.0, end - time.time()), deadline)
        rec["start_release_s"] = round(_until(lambda: _copies(sm, dep)[0] == 0, 10 * 60, deadline), 1)
        _until(lambda: _settled_at_zero(sm, dep), 10 * 60, deadline, every_s=15)
        # Q3: a plain start holds through the idle tail (15 min) only, never gpubox.toml's hold of 25 min
        rc, out = t2.pty("start", "--dir", str(d), timeout=min(30 * 60, _left(deadline)))
        assert rc == 0, out[-2000:]
        rec["plain_start_hold_s"] = round(_hold_end(aas, dep) - time.time(), 1)
        assert rec["plain_start_hold_s"] <= IDLE_TAIL_CPU["to_zero_copies_s"] + 60, rec  # the tail, not the 25 min hold
        rc, out = t2.pty("down", "--dir", str(d), timeout=_left(deadline))
        assert rc == 0, out[-2000:]
        assert rec["deploy_release_s"] <= 5 * 60 and rec["start_release_s"] <= 5 * 60, rec
        print(
            f"k=1 target-tracking release after the hold's end: deploy {rec['deploy_release_s']:.0f} s, start "
            f"{rec['start_release_s']:.0f} s"
        )
    finally:
        try:
            rec["wall_s"] = round(time.monotonic() - wall)
            _record("hold", rec)
        finally:
            assert t2.reap(dep) == []


def _make_plain(t2, dep: str, cfg, arn: str) -> None:
    """The live idle alarm as main rendered it before F2 (Task 0's plain form): a gap is missing data, notBreaching."""
    n = render.ResourceNames.of(dep)
    target = {"ServiceNamespace": "sagemaker", "ResourceId": n.resource_id, "ScalableDimension": render.DIM}
    req = {**render.idle_release(n, target, ids.aws_tags(cfg.app, dep), cfg.idle_after_s // 60)[1]["request"]}
    stat = req.pop("Metrics")[0]["MetricStat"]
    req |= {**stat["Metric"], "Period": stat["Period"], "Statistic": stat["Stat"], "AlarmActions": [arn]}
    t2.admin.client("cloudwatch").put_metric_alarm(**req)


@pytest.mark.aws
def test_idle_after_keeps_the_copy_that_long_after_a_call_and_a_wake_from_zero_stands(t2):
    wall, deadline = time.monotonic(), time.monotonic() + BUDGET_S
    dep, d, cfg = _blank(t2, "keepidle", idle_after_s=20 * 60, wake="traffic", wake_set=True, warm_s=None)
    sm, cw = t2.admin.client("sagemaker"), t2.admin.client("cloudwatch")
    aas, n = t2.admin.client("application-autoscaling"), render.ResourceNames.of(dep)
    target = {"ServiceNamespace": "sagemaker", "ResourceId": n.resource_id, "ScalableDimension": render.DIM}

    def alarm() -> dict:
        return cw.describe_alarms(AlarmNames=[n.idle_alarm])["MetricAlarms"][0]

    def arn() -> str:
        (policy,) = aas.describe_scaling_policies(PolicyNames=[n.idle_policy], **target)["ScalingPolicies"]
        return policy["PolicyARN"]

    def redeploy(minutes: int) -> None:
        cfg.idle_after_s = minutes * 60
        harness.rewrite_app(d, cfg)
        reqs = harness.plan("deploy", d)["requests"]  # an alarm update only: no IC roll, so no surge instance
        assert [r["action"] for r in reqs if r["name"] == n.idle_alarm] == ["update"], reqs
        assert {r["action"] for r in reqs if r["kind"] in {"endpoint", "inference-component"}} == {"none"}, reqs
        rc, out = t2.pty("deploy", "--dir", str(d), timeout=min(20 * 60, _left(deadline)))
        assert rc == 0, out[-2000:]
        a = alarm()
        assert (bool(a.get("Metrics")), a["EvaluationPeriods"], a["AlarmActions"]) == (True, minutes, [arn()]), a

    rec: dict = {}
    try:
        rc, out = t2.pty("deploy", "--dir", str(d), timeout=30 * 60)
        assert rc == 0, out[-2000:]
        a = alarm()
        assert (bool(a.get("Metrics")), a["EvaluationPeriods"], a["AlarmActions"]) == (True, 20, [arn()]), a
        tt = aas.describe_scaling_policies(PolicyNames=[n.tt_policy], **target)["ScalingPolicies"][0]
        assert tt["TargetTrackingScalingPolicyConfiguration"].get("DisableScaleIn") is True, tt
        _make_plain(t2, dep, cfg, arn())
        assert not alarm().get("Metrics")
        redeploy(20)  # plain to FILL at the same periods (preflight reads -1): Task 2's carry, at k = 1
        rec["plain_to_fill"] = "updated in place: Metrics, 20 periods, the idle policy's ARN"
        redeploy(25)  # review I2: idle_after changed while serving
        rec["periods_changed"] = "updated in place: 25 periods, the idle policy's ARN"
        end = _hold_end(aas, dep)
        rec["hold_s"] = round(end - time.time(), 1)  # idle_after 25 min + IDLE_ALARM_LAG_S
        _sleep_to(time.monotonic() + rec["hold_s"] - 4 * 60, deadline)  # inside the hold
        r = t2.cli("invoke", "--dir", str(d), "--data", BODY, "--json")
        assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
        called = time.monotonic()
        _sleep_to(called + 22 * 60, deadline)  # past the hold and target tracking's 15 min tail: idle_after keeps it
        assert _copies(sm, dep) == (1, 1)
        gone = 22 * 60 + _until(lambda: _copies(sm, dep)[0] == 0, 11 * 60, deadline)  # by call + 33 min
        rec["gone_after_call_s"] = round(gone, 1)
        rec["lag_s"] = round(gone - 25 * 60, 1)  # past idle_after, the measurement IDLE_ALARM_LAG_S rounds up
        # the explicit wake at 0 copies, within a minute of settling: the stale-ALARM moment (Task 0)
        _until(lambda: _settled_at_zero(sm, dep), 5 * 60, deadline, every_s=5)
        rec["alarm_at_zero"] = alarm()["StateValue"]
        r = t2.cli("invoke", "--dir", str(d), "--data", BODY, "--json")
        said = (r.stdout + r.stderr).decode(errors="replace")
        rec["wake_invoke"] = said[-300:]
        assert r.returncode != 0 and "waking" in said, said[-2000:]
        woke, wants = time.monotonic(), []
        while time.monotonic() - woke < 20 * 60:  # landed within about 5-10 min, then 10 min more
            assert time.monotonic() < deadline, "the test's instance-time budget ran out"
            cur, want = _copies(sm, dep)
            wants.append(want)
            if cur == 1 and "landed_s" not in rec:
                rec["landed_s"] = round(time.monotonic() - woke, 1)
            if "landed_s" in rec and time.monotonic() - woke > rec["landed_s"] + 10 * 60:
                break
            time.sleep(15)
        rec["undone"] = 0 in wants
        assert "landed_s" in rec and not rec["undone"], rec  # the idle alarm didn't undo the wake
        rc, out = t2.pty("down", "--dir", str(d), timeout=_left(deadline))
        assert rc == 0, out[-2000:]
        assert rec["gone_after_call_s"] > 25 * 60, rec  # never before idle_after
        print(f"idle_after lag past 25 min: {rec['lag_s']:.0f} s (IDLE_ALARM_LAG_S is {IDLE_ALARM_LAG_S})")
    finally:
        try:
            rec["wall_s"] = round(time.monotonic() - wall)
            _record("idle_after", rec)
        finally:
            assert t2.reap(dep) == []

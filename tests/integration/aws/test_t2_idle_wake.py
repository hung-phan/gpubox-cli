"""Task 0 (keep warm, 2026-10-24, review I1): one ml.c6i.xlarge, us-east-1, wake = "traffic", warm_window = "none",
k = 1, about 60-75 min (at most about 100), about $0.25-0.35. gpubox renders no idle pair at k = 1 yet, so the test puts
render.idle_release's pair (15 periods) itself, with target tracking's DisableScaleIn, as idle_after would. Then twice:
wait for 0 copies, wake within 60 s with `gpubox invoke` (the explicit wake), and record for 15 min the idle alarm's
state and the copies. Cycle "plain" uses the alarm as rendered; cycle "fill" swaps it for a metric-math alarm on
FILL(m1, 1), put while cycle 1's woken copy is still short of 15 idle periods (or, if that wake was undone, before a
`gpubox start`), so cycle 2's 0 comes from the FILL alarm. Undone: desired copies back to 0 before a copy served the
15 min. The pair is deleted before down (the reaper takes a left alarm by its test-* app tag, and the policy with the
scalable target); reap must be empty. The record goes to docs/spikes/te/idle-wake.json, also when a step failed."""

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import pytest

from gpubox import ids
from gpubox.config import APP_FILE, load_app
from gpubox.targets.sagemaker import render
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.aws import t2 as harness

RECORD = Path(__file__).parents[3] / "docs/spikes/te/idle-wake.json"
OBSERVE_S = 15 * 60
# cycle 1: the deploy's 15 min tail hold, then the ALARM's next minute; cycle 2: about 4-20 min
ZERO_WITHIN_S = 30 * 60
BUDGET_S = 95 * 60  # every wait stops here, so down starts within about 100 min of instance time
POLL_S = 15
BODY = '{"x": 1}'


def _ic(sm, n) -> tuple[int, int]:
    rc = sm.describe_inference_component(InferenceComponentName=n.ic)["RuntimeConfig"]
    return rc.get("CurrentCopyCount", 0), rc.get("DesiredCopyCount", 0)


def _settled_at_zero(sm, n) -> bool:
    """0 copies and InService, not still Updating from the scale-in, so the wake isn't refused (the explicit-wake T2's
    wait)."""
    ic = sm.describe_inference_component(InferenceComponentName=n.ic)
    rc = ic["RuntimeConfig"]
    return (
        ic["InferenceComponentStatus"] == "InService"
        and rc.get("CurrentCopyCount", 0) == rc.get("DesiredCopyCount", 0) == 0
    )


def _put_pair(aas, cw, n, tags, *, fill: bool) -> None:
    target = {"ServiceNamespace": "sagemaker", "ResourceId": n.resource_id, "ScalableDimension": render.DIM}
    policy, alarm = render.idle_release(n, target, tags)
    arn = aas.put_scaling_policy(**policy["request"])["PolicyARN"]
    req = {**alarm["request"], "AlarmActions": [arn]}  # render's FILL alarm since Task 2 (F2)
    if not fill:  # the plain alarm main rendered before F2: a gap is missing data, notBreaching
        stat = req.pop("Metrics")[0]["MetricStat"]
        req |= {**stat["Metric"], "Period": stat["Period"], "Statistic": stat["Stat"]}
    cw.put_metric_alarm(**req)
    tt = aas.describe_scaling_policies(
        ServiceNamespace="sagemaker",
        PolicyNames=[n.tt_policy],
        ResourceId=n.resource_id,
        ScalableDimension=render.DIM,
    )["ScalingPolicies"][0]
    cfg = {**tt["TargetTrackingScalingPolicyConfiguration"], "DisableScaleIn": True}
    aas.put_scaling_policy(
        PolicyName=n.tt_policy,
        **target,
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration=cfg,
    )


def _alarm(cw, n) -> tuple[str, str]:
    a = cw.describe_alarms(AlarmNames=[n.idle_alarm])["MetricAlarms"][0]
    return a["StateValue"], "fill" if a.get("Metrics") else "plain"


def _cycle(t2, d, n, sm, cw, deadline: float) -> dict:
    t0 = time.monotonic()
    while not _settled_at_zero(sm, n):
        assert time.monotonic() - t0 < ZERO_WITHIN_S, f"never reached 0 copies in {ZERO_WITHIN_S} s"
        assert time.monotonic() < deadline, "the test's instance-time budget ran out"
        time.sleep(POLL_S)
    zero, at_zero = time.monotonic(), list(_alarm(cw, n))
    r = t2.cli("invoke", "--dir", str(d), "--data", BODY, "--json")  # at 0 copies, wake = "traffic": the explicit wake
    said = (r.stdout + r.stderr).decode(errors="replace")
    out: dict[str, Any] = {"zero_at_s": round(zero - t0, 1), "alarm_at_zero": at_zero, "invoke": said[-300:]}
    out |= {"alarm": [], "copies": [], "undone": False, "ok_after_zero_s": None}
    while time.monotonic() - zero < OBSERVE_S:
        s = round(time.monotonic() - zero, 1)
        state, _ = _alarm(cw, n)
        cur, want = _ic(sm, n)
        out["alarm"].append([s, state])
        out["copies"].append([s, cur, want])
        if state == "OK" and out["ok_after_zero_s"] is None:
            out["ok_after_zero_s"] = s
        if want == 0 and any(w >= 1 for _, _, w in out["copies"]):
            out["undone"] = True
        time.sleep(POLL_S)
    assert any(w >= 1 for _, _, w in out["copies"]), f"the wake never landed: {said[-500:]}"
    return out


@pytest.mark.aws
def test_a_wake_from_zero_under_the_idle_alarm(t2):
    assert harness.REGION == "us-east-1"
    deadline = time.monotonic() + BUDGET_S
    dep, d = t2.init_blank("idlewake")
    code = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
    )
    cfg = load_app(d / APP_FILE)
    cfg.wake, cfg.wake_set, cfg.warm_s = "traffic", True, None
    harness.rewrite_app(d, cfg)
    aas, cw, sm = (t2.admin.client(s) for s in ("application-autoscaling", "cloudwatch", "sagemaker"))
    n, record = render.ResourceNames.of(dep), {}
    target = {"ServiceNamespace": "sagemaker", "ResourceId": n.resource_id, "ScalableDimension": render.DIM}
    try:
        rc, out = t2.pty("deploy", "--dir", str(d), timeout=30 * 60)
        assert rc == 0, out[-2000:]
        tags = ids.aws_tags(cfg.app, dep)
        _put_pair(aas, cw, n, tags, fill=False)
        record["plain"] = _cycle(t2, d, n, sm, cw, deadline)
        _put_pair(aas, cw, n, tags, fill=True)  # an upsert of the same alarm name, before the woken copy idles out
        started = _settled_at_zero(sm, n)
        if started:  # cycle 1's wake was undone: an idle copy for the FILL alarm to take to 0
            rc, out = t2.pty("start", "--dir", str(d), timeout=max(60.0, min(20 * 60, deadline - time.monotonic())))
            assert rc == 0, out[-2000:]
        record["fill"] = _cycle(t2, d, n, sm, cw, deadline)
        record["fill"]["started"] = started
    finally:
        if record:
            RECORD.write_text(json.dumps(record, indent=1) + "\n")
        try:
            cw.delete_alarms(AlarmNames=[n.idle_alarm])
            with contextlib.suppress(aas.exceptions.ObjectNotFoundException):
                aas.delete_scaling_policy(PolicyName=n.idle_policy, **target)
            t2.pty("down", "--dir", str(d))
        finally:
            assert t2.reap(dep) == []
    assert record["fill"]["alarm_at_zero"][1] == "fill", record["fill"]["alarm_at_zero"]
    assert record["fill"]["ok_after_zero_s"] is not None, "FILL never let the alarm go OK at 0 copies"

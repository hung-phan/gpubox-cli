"""PS1 path (e), added from PS1's own finding: after an alarm-driven wake, the wake alarm stays in ALARM (with
TreatMissingData=missing no new datapoint ever returns it to OK), and Application Auto Scaling ran the +1 step from a
stale ALARM twice in PS1's runs. M0 measured the idle tail only before any wake. This checks whether render.py's
scale-to-zero still reaches 0 copies, and stays there, after one alarm wake.

GLiNER2 on c6i.xlarge in PS1 (d)'s single-prefix layout (a fast copy start), render.py's policies: target tracking 5.0
on high-resolution concurrency (scale-in cooldown 300 s), the +1 step policy and the 60 s wake alarm. Drain, reset the
alarm (prepare_wake), wake through the alarm, then send nothing and watch copies, the alarm and the activities for up
to 32 min after the first 200 (target tracking's scale-in alarm needs 15 min of low datapoints).
"""

import time
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.perf import common as c
from tests.spike.perf.test_ps1_cpu import BODY
from tests.spike.perf.test_ps1_cpu_cache import stage_single_prefix

CPU = sm.CPU_INSTANCE


@pytest.mark.aws
def test_ps1_scale_to_zero_after_an_alarm_wake():
    run = c.new_run("ps1i")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {"status": "error", "run": run.run_id, "account": "<test-account>", "instance": CPU}
    ep = ic = model = None
    try:
        c.guard(0.2, "PS1 (e) idle after wake")
        uri = stage_single_prefix(run)
        repo, sha, _ = c.GLINER2
        model = sm.create_model(
            run,
            "model",
            sm.image("ray-cpu"),
            env={
                "GPUBOX_MODEL_ID": repo,
                "GPUBOX_REVISION": sha,
                "GPUBOX_WEIGHTS": "/opt/ml/model/weights",
                **c.RAY_ENV,
            },
            data={"S3Uri": uri, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        cfg = c.endpoint_config(run, "cfg", CPU)
        ep = c.endpoint(run, ledger, cfg, CPU)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        ic = c.create_ic(run, ep, model, data_cache=True, **c.CPU_IC)
        result["ic_s"] = sm.wait_ic(run, ic, 2400)["seconds"]
        c.first_ok(run, ep, ic, BODY)
        arm = sm.arm_scale_to_zero(run, ic)
        alarm = arm["alarm"]
        result["prepare"] = c.prepare_wake(run, ep, ic, alarm, "warm", 0.0, ledger)
        w = c.wake(run, ep, ic, BODY, path="alarm", interval=5.0, deadline_s=1800, alarm=alarm, ledger=ledger)
        result["wake"] = {k: w.get(k) for k in ("first_200_s", "events", "alarm", "scaling", "codes")}
        result["wake"]["phases"] = c.phases(w)
        t1 = time.time()
        cw = run.session.client("cloudwatch")
        timeline: list[dict] = []
        last: dict = {}
        zero_since = None
        while time.time() - t1 < 32 * 60:
            st = c.ic_state(run, ic)
            a = cw.describe_alarms(AlarmNames=[alarm])["MetricAlarms"][0]["StateValue"]
            cur = {"desired": st["desired"], "current": st["current"], "status": st["status"], "wake_alarm": a}
            if cur != last:
                timeline.append({"t": round(time.time() - t1, 1), **cur})
                last = cur
            if st["current"] == 0 and st["desired"] == 0:
                zero_since = zero_since or time.time()
                if time.time() - zero_since >= 360:
                    break
            else:
                zero_since = None
            time.sleep(15)
        result["idle"] = {
            "timeline_s_after_first_200": timeline,
            "reached_zero_s": next((e["t"] for e in timeline if e["desired"] == 0), None),
            "back_to_one_after_zero_s": next(
                (
                    e["t"]
                    for i, e in enumerate(timeline)
                    if (e["desired"] or 0) >= 1 and any(p["desired"] == 0 for p in timeline[:i])
                ),
                None,
            ),
            "stayed_at_zero_6_min": zero_since is not None and time.time() - zero_since >= 360,
            "activities": c.scaling_activities(run, ic, t1),
            "alarm_history": c.alarm_transitions(run, alarm, t1),
        }
        result["status"] = "complete"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        try:
            if ep:
                result["teardown_left"] = c.teardown_endpoint(
                    run, ep, [ic] if ic else [], [model] if model else [], ledger
                )
        finally:
            result["leftovers"] = sm.teardown(run)
            ledger.finish()
            result["cost"] = ledger.totals()
            c.write_evidence("ps1", "cpu-idle-after-alarm-wake", result)
    assert result["leftovers"] == [], result["leftovers"]

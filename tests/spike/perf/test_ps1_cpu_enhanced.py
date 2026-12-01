"""PS1 path (c): the same GLiNER2 IC as test_ps1_cpu.py, on a second endpoint config with
`MetricsConfig {EnableEnhancedMetrics: true, MetricPublishFrequencyInSeconds: 10}`, and the wake alarm on
NoCapacityInvocationFailures at a 10 s period (a high-resolution alarm). Wakes from 0 copies with the instance still
running, then from 0 instances. Records whether it works, the metric's real period (10 s datapoints or not), the
dimensions it is published under, and the alarm's price class."""

import time
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.perf import common as c
from tests.spike.perf.test_ps1_cpu import BODY, run_cycles

CPU = sm.CPU_INSTANCE
METRICS = {"EnableEnhancedMetrics": True, "MetricPublishFrequencyInSeconds": 10}
CYCLES = [("warm", "alarm", 2.0, 1800), ("cold", "alarm", 5.0, 3000)]
ALARM_PRICE = "high-resolution alarm: $0.30 per alarm-month against $0.10 standard ([cw-price], fetched 2026-10-12)"


def high_res_alarm(run, ic: str, step_policy_arn: str) -> dict:
    """Replace render.py's 60 s wake alarm (same name) with a 10 s-period one."""
    alarm = run.name("wake-alarm")
    run.session.client("cloudwatch").put_metric_alarm(
        AlarmName=alarm,
        MetricName="NoCapacityInvocationFailures",
        Namespace="AWS/SageMaker",
        Dimensions=[{"Name": "InferenceComponentName", "Value": ic}],
        Statistic="Sum",
        Period=10,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        TreatMissingData="missing",
        AlarmActions=[step_policy_arn],
        Tags=run.tags(),
    )
    a = run.session.client("cloudwatch").describe_alarms(AlarmNames=[alarm])["MetricAlarms"][0]
    return {"alarm": alarm, "period": a["Period"], "evaluation_periods": a["EvaluationPeriods"]}


def dimension_sets(run, ic: str) -> list:
    cw, out = run.session.client("cloudwatch"), []
    for page in cw.get_paginator("list_metrics").paginate(
        Namespace="AWS/SageMaker",
        MetricName="NoCapacityInvocationFailures",
        Dimensions=[{"Name": "InferenceComponentName", "Value": ic}],
    ):
        out += [sorted(d["Name"] for d in m["Dimensions"]) for m in page["Metrics"]]
    return out


@pytest.mark.aws
def test_ps1_cpu_enhanced_metrics_10s_alarm():
    run = c.new_run("ps1e")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {"status": "error", "run": run.run_id, "account": "<test-account>", "instance": CPU}
    result.update(metrics_config_requested=METRICS, alarm_price=ALARM_PRICE)
    ep = ic = model = None
    try:
        c.guard(0.35, "PS1 CPU enhanced")
        weights = c.stage_weights(run, *c.GLINER2)
        bundle = c.upload_app(run, c.APPS / "gliner2")
        model = c.gliner2_model(run, "model", bundle, weights)
        cfg = c.endpoint_config(run, "cfg", CPU, metrics=METRICS)
        smc = run.session.client("sagemaker")
        result["metrics_config"] = smc.describe_endpoint_config(EndpointConfigName=cfg).get("MetricsConfig")
        ep = c.endpoint(run, ledger, cfg, CPU)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        c.check_weights(run, weights)
        ic = c.create_ic(run, ep, model, **c.CPU_IC)
        result["ic_s"] = sm.wait_ic(run, ic, 2400)["seconds"]
        result["first_ok_after_inservice"] = c.first_ok(run, ep, ic, BODY)
        arm = sm.arm_scale_to_zero(run, ic)
        result["alarm"] = high_res_alarm(run, ic, arm["policy_step"])
        result["wakes"] = run_cycles(run, ep, ic, arm["alarm"], ledger, CYCLES, BODY)
        time.sleep(60)
        result["dimension_sets"] = dimension_sets(run, ic)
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
            c.write_evidence("ps1", "cpu-enhanced", result)
    assert result["leftovers"] == [], result["leftovers"]

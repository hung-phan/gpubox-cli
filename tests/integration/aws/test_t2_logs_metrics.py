"""T2 (spec 2026-11-09): [logs] retention_days and the endpoint metrics, on 1 x ml.c6i.xlarge. A blank app with
[logs] retention_days = 7 deploys; both of its log groups (the endpoint's and the IC's) exist before SageMaker writes
to them, keep 7 days and carry the deployment's tags; DescribeEndpointConfig's MetricsConfig has enhanced metrics and
detailed observability on; CloudWatch lists an enhanced metric (CPUUtilization in /aws/sagemaker/Endpoints with the
InstanceId dimension, which only enhanced metrics add); `down` then leaves nothing, both log groups included.

Run (the test account in .env, the bootstrap stack at 0.16.0-draft or later):
    GPUBOX_T2=1 uv run pytest -m aws tests/integration/aws/test_t2_logs_metrics.py -p no:cacheprovider
then `python -m tests.reaper.reap --verify`.
Cost: about 20 min of one ml.c6i.xlarge (about $0.07), plus CloudWatch's metrics for that time (cents)."""

import time

import pytest

from gpubox import ids
from gpubox.config import APP_FILE, load_app
from gpubox.targets.sagemaker import render
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.aws import t2 as harness

DAYS = 7
METRIC_WAIT_S = 900  # enhanced metrics publish each minute once the endpoint is InService; margin for CloudWatch's lag


def _groups(logs, dep: str) -> dict[str, dict]:
    out = {}
    for name in render.ResourceNames.of(dep).log_groups:
        found = logs.describe_log_groups(logGroupNamePrefix=name)["logGroups"]
        out |= {g["logGroupName"]: g for g in found if g["logGroupName"] == name}
    return out


def _instance_metric(cw, endpoint: str) -> list[dict]:
    """MemoryUtilization metrics of `endpoint` that carry InstanceId (enhanced metrics' own dimension). Not
    CPUUtilization: on an IC endpoint SageMaker gives InstanceId to MemoryUtilization and CPUUtilizationNormalized
    only (the 2026-11-09 run's ListMetrics)."""
    pages = cw.get_paginator("list_metrics").paginate(
        Namespace="/aws/sagemaker/Endpoints",
        MetricName="MemoryUtilization",
        Dimensions=[{"Name": "EndpointName", "Value": endpoint}],
    )
    return [m for p in pages for m in p["Metrics"] if any(d["Name"] == "InstanceId" for d in m["Dimensions"])]


@pytest.mark.aws
def test_log_groups_keep_the_retention_and_tags_and_the_endpoint_publishes_enhanced_metrics(t2):
    dep, d = t2.init_blank("logs-metrics")
    code = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
    )
    try:
        cfg = load_app(d / APP_FILE)
        cfg.log_retention_days = DAYS
        harness.rewrite_app(d, cfg)
        plan = harness.plan("deploy", d)
        made = [r for r in plan["resources"] if r["kind"] == "log-group"]
        assert [(r["action"], r.get("retention_days")) for r in made] == [("create", DAYS)] * 2, made
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]

        logs, sm, cw = (t2.admin.client(s) for s in ("logs", "sagemaker", "cloudwatch"))
        groups = _groups(logs, dep)
        assert set(groups) == set(render.ResourceNames.of(dep).log_groups), groups
        want = {t["Key"]: t["Value"] for t in ids.aws_tags(cfg.app, dep)}
        for name, g in groups.items():
            assert g.get("retentionInDays") == DAYS, g
            assert logs.list_tags_log_group(logGroupName=name)["tags"] == want, name

        endpoint = render.ResourceNames.of(dep).endpoint
        config = sm.describe_endpoint_config(
            EndpointConfigName=sm.describe_endpoint(EndpointName=endpoint)["EndpointConfigName"]
        )
        metrics = config.get("MetricsConfig", {})
        harness.measured("logs-metrics", metrics_config=metrics)
        assert metrics.get("EnableEnhancedMetrics") is True and metrics.get("EnableDetailedObservability") is True

        deadline, found = time.monotonic() + METRIC_WAIT_S, []
        while not found and time.monotonic() < deadline:
            found = _instance_metric(cw, endpoint)
            if not found:
                time.sleep(30)
        assert found, f"no MemoryUtilization with InstanceId for {endpoint} in {METRIC_WAIT_S} s"

        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
        assert _groups(logs, dep) == {}
        assert t2.standing(dep) == []
    finally:
        assert t2.reap(dep) == []

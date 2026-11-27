"""T2 (scope map B1, PS8-shaped): `preset = "auto"` with max 2 on ml.c6i.xlarge, about 50-55 min, about $0.40. A blank
app whose call takes a second, deployed with `[scale] preset = "auto"`, `max = 2`, `target = 2`. The card names
`0..2 copies`, the scalable target reads 0..2 and the guard policy exists. A load of 8 concurrent invokes for 8 min
brings a second copy within 10 min (PS8 measured 414 s); the load stops; `down` leaves nothing. It holds two instance
slots (aws_instances(2)); after the load it waits up to 30 min for 0 copies with the guard live, and fails with the
scaling activities and the alarm states if they stay up. It asserts no account-wide counts, so it is not
aws_exclusive."""

import json
import threading
import time

import pytest
from botocore.exceptions import ClientError

from gpubox.card.view import ConsentView
from gpubox.config import APP_FILE, load_app
from tests.harness.helpers import BLANK_LOAD, write_function
from tests.integration.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"
LOAD_S = 8 * 60
SCALE_IN_S = 30 * 60
SECOND_COPY_S = 10 * 60  # PS8: 414 s
CONCURRENCY = 8
SLOW_PREDICT = '    import time\n\n    time.sleep(1.0)\n    return {"payload": call.doc}'


def _evidence(aas, cloudwatch, rid: str, dep: str) -> str:
    """Read-only: the IC's recent scaling activities and each policy's alarm names and states (no account IDs)."""
    acts = aas.describe_scaling_activities(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
    lines = [f"activity: {a.get('StatusCode')} {a.get('Description', '')[:120]}" for a in acts["ScalingActivities"][:8]]
    policies = aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
    for p in policies["ScalingPolicies"]:
        names = [a["AlarmName"] for a in p.get("Alarms", [])]
        found = cloudwatch.describe_alarms(AlarmNames=names)["MetricAlarms"] if names else []
        lines += [
            f"policy {p['PolicyName'].removeprefix(f'gpubox-{dep}-')}: alarm {a['AlarmName']} {a['StateValue']}"
            for a in found
        ]
    return "\n".join(lines)


def _copies(sm, ic: str) -> int:
    return sm.describe_inference_component(InferenceComponentName=ic)["RuntimeConfig"].get("CurrentCopyCount", 0)


@pytest.mark.aws
@pytest.mark.aws_instances(2)
def test_auto_serves_a_second_copy_under_load_then_down_leaves_nothing(t2):
    dep, d = t2.init_blank("auto")
    stop, errors, served = threading.Event(), [], []
    threads: list[threading.Thread] = []
    try:
        code = (d / "app" / "deployment.py").read_text()
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", SLOW_PREDICT)
        (d / "app" / "deployment.py").write_text(code)
        cfg = load_app(d / APP_FILE)
        cfg.preset, cfg.scale_max, cfg.scale_target = "auto", 2, 2.0
        harness.rewrite_app(d, cfg)  # create-only write_app (R2): the edit replaces init's file
        doc = harness.plan("deploy", d)
        assert doc["wake"] == "start"
        card = " ".join(ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None).summary_lines())
        assert "0..2 copies" in card, card[-1000:]
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        rid = f"inference-component/gpubox-{dep}"
        aas, sm = t2.admin.client("application-autoscaling"), t2.admin.client("sagemaker")
        found = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=DIM)
        target = found["ScalableTargets"][0]
        # min 1 until 14.7 min after the deploy is done, then 0 (its end: human, 2026-10-17)
        assert (target["MinCapacity"], target["MaxCapacity"]) == (1, 2), target
        policies = aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
        assert {p["PolicyName"] for p in policies["ScalingPolicies"]} >= {f"gpubox-{dep}-tt", f"gpubox-{dep}-guard"}
        runtime = t2.admin.client("sagemaker-runtime")

        def load() -> None:
            while not stop.is_set():
                try:
                    runtime.invoke_endpoint(
                        EndpointName=f"gpubox-{dep}",
                        InferenceComponentName=f"gpubox-{dep}",
                        ContentType="application/json",
                        CustomAttributes="route=/predict",
                        Body=json.dumps({"n": 1}),
                    )
                    served.append(time.time())
                except ClientError as e:
                    errors.append(e.response["Error"]["Code"])
                    stop.wait(2)

        started = time.time()
        threads = [threading.Thread(target=load, daemon=True) for _ in range(CONCURRENCY)]
        for t in threads:
            t.start()
        second_at = None
        while time.time() < started + max(LOAD_S, SECOND_COPY_S):
            if second_at is None and _copies(sm, f"gpubox-{dep}") >= 2:
                second_at = time.time() - started
            if second_at is not None and time.time() >= started + LOAD_S:
                break
            time.sleep(15)
        stop.set()
        for t in threads:
            t.join(120)
        assert served, errors[:5]
        assert second_at is not None and second_at <= SECOND_COPY_S, (second_at, errors[:5])
        # With the guard live, copies must still fall to min 0 once the load stops. The target-tracking low alarm alone
        # needs 900 s below its threshold (ps8.json: 90 periods of 10 s), and PS8 P1 took 942.6 s with no guard, so the
        # bound is 30 min from the load stopping (about 15 min more than a 15 min wait, budgeted in Task 20).
        stopped_at = time.time()
        while time.time() < stopped_at + SCALE_IN_S and _copies(sm, f"gpubox-{dep}") > 0:
            time.sleep(30)
        left = _copies(sm, f"gpubox-{dep}")
        if left:
            raise AssertionError(
                f"FINDING: copies didn't reach 0 within 30 min with the guard live ({left} left).\n"
                + _evidence(aas, t2.admin.client("cloudwatch"), rid, dep)
            )
        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
    finally:
        stop.set()
        assert t2.reap(dep) == []

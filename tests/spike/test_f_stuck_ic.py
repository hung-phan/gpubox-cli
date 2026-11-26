import json
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from tests.reaper import reap
from tests.spike import sm

OUT = Path("docs/spikes/m0/f.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])


def _err(e: ClientError) -> str:
    return e.response["Error"]["Code"] + ": " + e.response["Error"].get("Message", "")[:300]


@pytest.mark.aws
def test_f_stuck_ic_teardown():
    run = sm.new_run("f")
    result: dict[str, Any] = {"passed": False}
    smc, aas = run.session.client("sagemaker"), run.session.client("application-autoscaling")
    try:
        weights = sm.stage(run, *BGE)
        model = sm.create_model(
            run,
            "model",
            sm.image("tei-cpu"),
            env={"HF_MODEL_ID": "/opt/ml/model/does-not-exist"},
            data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=2048, startup_s=600)
        time.sleep(300)
        result["ic_status_while_looping"] = smc.describe_inference_component(InferenceComponentName=ic)[
            "InferenceComponentStatus"
        ]
        rid = f"inference-component/{ic}"
        try:
            aas.register_scalable_target(
                ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM, MinCapacity=0, MaxCapacity=1
            )
            run.record("scalable-target", rid)
            aas.put_scheduled_action(
                ServiceNamespace="sagemaker",
                ScheduledActionName=run.name("zero"),
                ResourceId=rid,
                ScalableDimension=sm.DIM,
                Schedule="rate(1 minute)",
                ScalableTargetAction={"MinCapacity": 0, "MaxCapacity": 0},
            )
            time.sleep(180)
            d = smc.describe_inference_component(InferenceComponentName=ic)
            result["scheduled_action_on_creating"] = {
                "status": d["InferenceComponentStatus"],
                "desired": d["RuntimeConfig"].get("DesiredCopyCount"),
                "current": d["RuntimeConfig"].get("CurrentCopyCount"),
            }
        except ClientError as e:
            result["scheduled_action_on_creating"] = _err(e)
        t0 = time.time()
        try:
            smc.delete_inference_component(InferenceComponentName=ic)
            result["delete_ic_while_creating"] = "accepted"
        except ClientError as e:
            result["delete_ic_while_creating"] = _err(e)
            try:
                smc.delete_endpoint(EndpointName=ep)
                result["delete_endpoint_while_creating"] = "accepted"
            except ClientError as e2:
                result["delete_endpoint_while_creating"] = _err(e2)
        left = sm.teardown(run)
        result["teardown_s"] = round(time.time() - t0, 1)
        result["orphans"] = reap.find(run.session, run.run_id)
        assert left == [] and result["orphans"] == []
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

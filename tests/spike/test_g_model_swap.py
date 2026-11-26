import json
import time
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/g.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])


def _settle(smc, ic, deadline_s=1800) -> None:
    """Wait for an IC to finish an update: it must leave InService (or already be updating) and come back."""
    time.sleep(15)
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if smc.describe_inference_component(InferenceComponentName=ic)["InferenceComponentStatus"] == "InService":
            return
        time.sleep(15)
    raise TimeoutError(f"{ic} not InService after {deadline_s}s")


@pytest.mark.aws
def test_g_swap_model_at_zero_copies():
    run = sm.new_run("g")
    result: dict[str, Any] = {"passed": False}
    smc = run.session.client("sagemaker")
    try:
        data = {"S3Uri": sm.stage(run, *BGE), "S3DataType": "S3Prefix", "CompressionType": "None"}
        m1 = sm.create_model(run, "m1", sm.image("tei-cpu"), env={"HF_MODEL_ID": "/opt/ml/model"}, data=data)
        m2 = sm.create_model(
            run, "m2", sm.image("tei-cpu"), env={"HF_MODEL_ID": "/opt/ml/model", "MAX_BATCH_TOKENS": "8192"}, data=data
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, m1, cpus=2, memory_mb=2048, startup_s=900)
        sm.wait_ic(run, ic, deadline_s=1500)
        t0 = time.time()
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 0})
        while sm.ic_copies(run, ic) > 0 and time.time() - t0 < 1800:
            time.sleep(20)
        _settle(smc, ic)
        result["to_zero_s"] = round(time.time() - t0, 1)
        t1 = time.time()
        smc.update_inference_component(
            InferenceComponentName=ic,
            Specification={
                "ModelName": m2,
                "ComputeResourceRequirements": {"NumberOfCpuCoresRequired": 2, "MinMemoryRequiredInMb": 2048},
            },
        )
        _settle(smc, ic)
        result["swap_s"] = round(time.time() - t1, 1)
        result["model_after"] = smc.describe_inference_component(InferenceComponentName=ic)["Specification"][
            "ModelName"
        ]
        assert result["model_after"] == m2
        t2, code, body = time.time(), 0, b""
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        while time.time() - t2 < 1800:
            code, body, _ = sm.invoke(run, ep, ic, {"inputs": "after swap"})
            if code == 200:
                break
            time.sleep(20)
        assert code == 200, body[:300]
        result["wake_s"] = round(time.time() - t2, 1)
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

import json
import time
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/b.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])


def _instances(run, ep):
    v = run.session.client("sagemaker").describe_endpoint(EndpointName=ep)["ProductionVariants"][0]
    return v.get("CurrentInstanceCount", 0)


@pytest.mark.aws
def test_b_cpu_ic_scales_to_zero_and_wakes():
    run = sm.new_run("b")
    result: dict[str, Any] = {"passed": False}
    try:
        weights = sm.stage(run, *BGE)
        model = sm.create_model(
            run,
            "model",
            sm.image("tei-cpu"),
            env={"HF_MODEL_ID": "/opt/ml/model"},
            data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=2048, startup_s=900)
        sm.wait_ic(run, ic, deadline_s=1500)
        assert sm.invoke(run, ep, ic, {"inputs": "hello"})[0] == 200
        sm.arm_scale_to_zero(run, ic)
        t0 = time.time()
        while sm.ic_copies(run, ic) > 0 and time.time() - t0 < 3600:
            time.sleep(30)
        result["idle_to_zero_copies_s"] = round(time.time() - t0, 1)
        assert sm.ic_copies(run, ic) == 0, "copies never reached 0 within 60 min"
        while _instances(run, ep) > 0 and time.time() - t0 < 5400:
            time.sleep(30)
        result["idle_to_zero_instances_s"] = round(time.time() - t0, 1)
        code, body, _ = sm.invoke(run, ep, ic, {"inputs": "wake up"})
        result.update(no_capacity_status=code, no_capacity_message=body.decode(errors="replace")[:300])
        t1 = time.time()
        while time.time() - t1 < 1800:
            code, body, _ = sm.invoke(run, ep, ic, {"inputs": "are you awake"})
            if code == 200:
                break
            time.sleep(30)
        assert code == 200, body[:300]
        result["wake_s"] = round(time.time() - t1, 1)
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

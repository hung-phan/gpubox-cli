import json
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/c.json")
AMIS = ["al2023-ami-sagemaker-inference-gpu-4-1", "al2-ami-sagemaker-inference-gpu-3-1"]
QWEN = ("Qwen/Qwen3-0.6B", "main", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="a GPU endpoint: one at a time anywhere (gpu.lock)")
def test_c_vllm_ami_choice():
    if not sm.gpu_quota_ok(sm.session(read_only=True)):
        OUT.write_text(
            json.dumps({"status": "blocked", "reason": "ml.g6.xlarge endpoint quota"}) + "\n", encoding="utf-8"
        )
        pytest.skip("blocked: ml.g6.xlarge quota")
    result: dict[str, Any] = {"status": "failed", "account": sm.ACCOUNT, "ami_used": None, "attempts": []}
    try:
        for ami in AMIS:
            run = sm.new_run("c")
            attempt: dict[str, Any] = {"ami": ami}
            try:
                weights = sm.stage(run, *QWEN)
                model = sm.create_model(
                    run,
                    "model",
                    sm.image("vllm"),
                    env={
                        "SM_VLLM_MODEL": "/opt/ml/model",
                        "SM_VLLM_HOST": "0.0.0.0",
                        "SM_VLLM_MAX_MODEL_LEN": "8192",
                        "SM_VLLM_SERVED_MODEL_NAME": "qwen3-0.6b",
                    },
                    data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
                )
                ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.GPU_INSTANCE, ami=ami))
                sm.wait_endpoint(run, ep)
                ic, attempt["placement"] = sm.create_ic_placed(run, ep, model, cpus=1, memory_mb=512, gpus=1)
                attempt["ic_s"] = attempt["placement"][-1]["seconds"]
                req = {"model": "qwen3-0.6b", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}
                code, resp, _ = sm.invoke(run, ep, ic, req)
                attempt["invoke"] = code
                assert code == 200, resp[:300]
                result.update(status="passed", ami_used=ami)
                break
            except Exception as e:
                attempt["error"] = f"{type(e).__name__}: {e}"[:1500]
            finally:
                attempt["leftovers"] = sm.teardown(run)
                result["attempts"].append(attempt)
    finally:
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert all(a["leftovers"] == [] for a in result["attempts"])
    assert result["status"] == "passed", result

import json
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

APP = Path(__file__).with_name("apps") / "sd15"
OUT = Path("docs/spikes/m0/e.json")
SD15 = (
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "main",
    ["model_index.json", "*/config.json", "*/*.fp16.safetensors", "tokenizer/*", "scheduler/*", "feature_extractor/*"],
)
AMI = "al2-ami-sagemaker-inference-gpu-3-1"


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="a GPU endpoint: one at a time anywhere (gpu.lock)")
def test_e_sd15_on_ray_cuda_gpu31():
    if not sm.gpu_quota_ok(sm.session(read_only=True)):
        OUT.write_text(
            json.dumps({"status": "blocked", "reason": "ml.g6.xlarge endpoint quota"}) + "\n", encoding="utf-8"
        )
        pytest.skip("blocked: ml.g6.xlarge quota")
    run = sm.new_run("e")
    result: dict[str, Any] = {"status": "failed", "account": sm.ACCOUNT, "ami_used": AMI}
    try:
        weights = sm.stage(run, *SD15)
        bundle = sm.upload_bundle(run, APP)
        model = sm.create_model(
            run,
            "model",
            sm.image("ray-cuda"),
            data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
            extra=[
                {
                    "ChannelName": "weights",
                    "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
                }
            ],
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.GPU_INSTANCE, ami=AMI))
        sm.wait_endpoint(run, ep)
        ic, result["placement"] = sm.create_ic_placed(run, ep, model, cpus=1, memory_mb=512, gpus=1)
        result["ic_s"] = result["placement"][-1]["seconds"]
        code, body, _ = sm.invoke(run, ep, ic, {"inputs": "a lighthouse at dusk, watercolor", "steps": 15})
        assert code == 200 and body[:8] == b"\x89PNG\r\n\x1a\n", body[:300]
        result.update(status="passed", png_bytes=len(body))
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

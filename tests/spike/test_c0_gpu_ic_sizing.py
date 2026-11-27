"""M0 (c0): which IC ComputeResourceRequirements fit on one ml.g6.xlarge (the schedulable pool is smaller than the host)."""

import json
import time
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/c0-sizing.json")
QWEN = ("Qwen/Qwen3-0.6B", "main", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
TRIES = [(None, 512), (None, 256), (1, 512), (None, 1024), (1, 1024), (2, 1024), (None, 2048)]


def _try(run, smc, ep, model, cpus, mem, n) -> dict:
    name = run.name(f"ic{n}")
    req = {"MinMemoryRequiredInMb": mem, "NumberOfAcceleratorDevicesRequired": 1}
    if cpus:
        req["NumberOfCpuCoresRequired"] = cpus
    smc.create_inference_component(
        InferenceComponentName=name,
        EndpointName=ep,
        VariantName="AllTraffic",
        Specification={
            "ModelName": model,
            "ComputeResourceRequirements": req,
            "StartupParameters": {
                "ModelDataDownloadTimeoutInSeconds": 600,
                "ContainerStartupHealthCheckTimeoutInSeconds": 600,
            },
        },
        RuntimeConfig={"CopyCount": 1},
        Tags=run.tags(),
    )
    run.record("inference-component", name)
    t0, status, reason = time.time(), "Creating", ""
    while time.time() - t0 < 900:
        d = smc.describe_inference_component(InferenceComponentName=name)
        status, reason = d["InferenceComponentStatus"], d.get("FailureReason", "")
        if status in {"InService", "Failed"}:  # a placed copy stays Creating until the container is healthy
            break
        time.sleep(10)
    out = {
        "cpus": cpus,
        "memory_mb": mem,
        "status": status,
        "reason": reason[:300],
        "seconds": round(time.time() - t0, 1),
    }
    smc.delete_inference_component(InferenceComponentName=name)
    while True:
        try:
            smc.describe_inference_component(InferenceComponentName=name)
            time.sleep(10)
        except smc.exceptions.ClientError:
            break
    return out


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="a GPU endpoint: one at a time anywhere (gpu.lock)")
def test_c0_gpu_ic_sizing():
    if not sm.gpu_quota_ok(sm.session(read_only=True)):
        pytest.skip("blocked: ml.g6.xlarge quota")
    run = sm.new_run("c0")
    result: dict[str, Any] = {"account": sm.ACCOUNT, "instance": sm.GPU_INSTANCE, "tries": []}
    smc = run.session.client("sagemaker")
    try:
        weights = sm.stage(run, *QWEN)
        model = sm.create_model(
            run,
            "model",
            sm.image("vllm"),
            env={
                "SM_VLLM_MODEL": "/opt/ml/model",
                "SM_VLLM_HOST": "0.0.0.0",
                "SM_VLLM_MAX_MODEL_LEN": "4096",
                "SM_VLLM_SERVED_MODEL_NAME": "qwen3-0.6b",
            },
            data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        ep = sm.create_endpoint(
            run, sm.create_endpoint_config(run, sm.GPU_INSTANCE, ami="al2-ami-sagemaker-inference-gpu-3-1")
        )
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        for n, (cpus, mem) in enumerate(TRIES):
            r = _try(run, smc, ep, model, cpus, mem, n)
            result["tries"].append(r)
            OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

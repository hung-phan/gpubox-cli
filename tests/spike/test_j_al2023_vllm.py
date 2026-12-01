"""(j) AWS's AL2023 vLLM image (vllm:server-sagemaker-cuda-v2.6) on an ml.g6.xlarge IC (hosting research spike 1;
human chose to run it, 2026-10-11). Checks placement, /ping honesty, chat and completions with no route=, streaming
through InvokeEndpointWithResponseStream, and the scale-to-zero GPU wake measured from zero instances."""

import json
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm

OUT = Path("docs/spikes/m0/j.json")
AMI = "al2023-ami-sagemaker-inference-gpu-4-1"
QWEN = ("Qwen/Qwen3-0.6B", "main", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
CHAT = {"model": "qwen3-0.6b", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}
COMPLETION = {"model": "qwen3-0.6b", "prompt": "The capital of France is", "max_tokens": 8}


def _instances(run, ep) -> int:
    d = run.session.client("sagemaker").describe_endpoint(EndpointName=ep)
    return sum(v.get("CurrentInstanceCount", 0) for v in d.get("ProductionVariants", []))


def _stream(run, ep, ic, body) -> dict:
    rt, t0 = run.session.client("sagemaker-runtime"), time.time()
    try:
        r = rt.invoke_endpoint_with_response_stream(
            EndpointName=ep, InferenceComponentName=ic, Body=json.dumps(body).encode(), ContentType="application/json"
        )
    except ClientError as e:
        return {"error": f"{e.response['Error']['Code']}: {e.response['Error'].get('Message', '')[:300]}"}
    chunks, first, raw = 0, None, b""
    for event in r["Body"]:
        part = event.get("PayloadPart", {}).get("Bytes", b"")
        if part:
            chunks += 1
            first = first if first is not None else round(time.time() - t0, 2)
            raw += part
    return {
        "chunks": chunks,
        "first_chunk_s": first,
        "total_s": round(time.time() - t0, 2),
        "sse": raw.startswith(b"data:"),
        "done": b"[DONE]" in raw,
        "head": raw[:200].decode(errors="replace"),
    }


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="a GPU endpoint: one at a time anywhere (gpu.lock)")
def test_j_al2023_vllm_on_ic():
    if not sm.gpu_quota_ok(sm.session(read_only=True)):
        OUT.write_text(
            json.dumps({"status": "blocked", "reason": "ml.g6.xlarge endpoint quota"}) + "\n", encoding="utf-8"
        )
        pytest.skip("blocked: ml.g6.xlarge quota")
    run = sm.new_run("j")
    result: dict[str, Any] = {"status": "failed", "account": sm.ACCOUNT, "image": sm.image("vllm-al2023"), "ami": AMI}
    try:
        weights = sm.stage(run, *QWEN)
        model = sm.create_model(
            run,
            "model",
            sm.image("vllm-al2023"),
            env={
                "SM_VLLM_MODEL": "/opt/ml/model",
                "SM_VLLM_MAX_MODEL_LEN": "8192",
                "SM_VLLM_SERVED_MODEL_NAME": "qwen3-0.6b",
            },
            data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.GPU_INSTANCE, ami=AMI))
        result["endpoint_s"] = sm.wait_endpoint(run, ep, deadline_s=3600)
        ic, result["placement"] = sm.create_ic_placed(run, ep, model, cpus=1, memory_mb=512, gpus=1)
        result["ic_s"] = result["placement"][-1]["seconds"]
        # /ping honesty: if the IC is InService only after the model is ready, the first request succeeds at once.
        t0, tries = time.time(), 0
        while time.time() - t0 < 900:
            tries += 1
            code, body, _ = sm.invoke(run, ep, ic, CHAT)
            if code == 200:
                break
            time.sleep(5)
        result.update(first_ok_after_ready_s=round(time.time() - t0, 1), tries_to_first_ok=tries)
        assert code == 200, body[:300]
        result["chat"] = {"status": code, "has_choices": "choices" in json.loads(body)}
        code, body, _ = sm.invoke(run, ep, ic, COMPLETION)  # no route=: /invocations dispatches by body shape
        out = json.loads(body) if code == 200 else {}
        result["completions"] = {
            "status": code,
            "text": (out.get("choices") or [{}])[0].get("text", "")[:80],
            "object": out.get("object"),
        }
        assert code == 200 and out.get("object") == "text_completion", body[:300]
        result["stream"] = _stream(run, ep, ic, {**CHAT, "max_tokens": 64, "stream": True})
        assert result["stream"].get("chunks", 0) > 1, result["stream"]
        # The GPU wake from zero instances (the spec's ~9 min was an estimate).
        sm.arm_scale_to_zero(run, ic)
        t1 = time.time()
        while sm.ic_copies(run, ic) > 0 and time.time() - t1 < 3600:
            time.sleep(30)
        result["idle_to_zero_copies_s"] = round(time.time() - t1, 1)
        assert sm.ic_copies(run, ic) == 0, "copies never reached 0 within 60 min"
        while _instances(run, ep) > 0 and time.time() - t1 < 5400:
            time.sleep(30)
        result["idle_to_zero_instances_s"] = round(time.time() - t1, 1)
        assert _instances(run, ep) == 0, "instance never released within 90 min"
        code, body, _ = sm.invoke(run, ep, ic, CHAT)
        result.update(no_capacity_status=code, no_capacity_message=body.decode(errors="replace")[:200])
        t2 = time.time()
        while time.time() - t2 < 3600:
            code, body, _ = sm.invoke(run, ep, ic, CHAT)
            if code == 200:
                break
            time.sleep(30)
        assert code == 200, body[:300]
        result["wake_s"] = round(time.time() - t2, 1)
        result["status"] = "passed"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

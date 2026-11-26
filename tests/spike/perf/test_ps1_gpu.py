"""PS1 (GPU half), PS2 and PS3 (GPU IC): Qwen3-0.6B on AWS's AL2023 vLLM image (`vllm:server-sagemaker-cuda-v2.6`,
the M0 (j) pin) on ml.g6.xlarge with al2023-ami-sagemaker-inference-gpu-4-1, as a gpubox-shaped IC (1 core + 512 MB
+ 1 GPU, DataCacheConfig on, scale-to-zero policies and wake alarm as render.py arms them).

Wakes, each measured from the first 400 "no capacity" to the first 200:
1. (b) explicit UpdateInferenceComponentRuntimeConfig from 0 copies with the instance still running (ML review 12).
2. (b) explicit from 0 instances.
3. (a) today's alarm path from 0 instances.
2 and 3 are PS2's two wakes from 0 instances; detailed observability's lifecycle gauges give each copy's model
download, GPU load and container start (read through CloudWatch PromQL, read-only).

PS3: a stdlib probe (tests/spike/perf/apps/probe/gpubox_probe.py) is staged next to the weights and added to vLLM with
`SM_VLLM_MIDDLEWARE` (an append flag; the image adds its own SageMaker route middleware after it). It answers
/invocations when CustomAttributes carry `gpubox-probe=...` and logs its facts once at import.

The account has an on-demand quota of 1 g6.xlarge endpoint instance: one GPU endpoint at a time, long deadlines.
"""

import time
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.perf import common as c

GPU = sm.GPU_INSTANCE
ENV = {
    "SM_VLLM_MODEL": "/opt/ml/model",
    "SM_VLLM_MAX_MODEL_LEN": "8192",
    "SM_VLLM_SERVED_MODEL_NAME": "qwen3-0.6b",
    "SM_VLLM_MIDDLEWARE": "gpubox_probe.ProbeMiddleware",
    "PYTHONPATH": "/usr/local/bin:/opt/ml/model",  # the image's own PYTHONPATH, plus the staged probe
}
RATE = c.RATES[GPU]


def _probe(run, ep, ic, mode: str) -> dict:
    code, out = c.invoke_json(run, ep, ic, c.CHAT, attrs=f"gpubox-probe={mode}")
    return {"status": code, "facts": out}


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="a GPU endpoint: one at a time anywhere (gpu.lock)")
def test_ps1_gpu_wakes_ps2_breakdown_ps3_probe():
    ro = sm.session(read_only=True)
    if not sm.gpu_quota_ok(ro):
        c.write_evidence("ps1", "gpu", {"status": "blocked", "reason": "ml.g6.xlarge endpoint quota in use"})
        pytest.skip("blocked: ml.g6.xlarge quota")
    run = c.new_run("ps1g")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {
        "status": "error",
        "run": run.run_id,
        "account": "<test-account>",
        "instance": GPU,
        "image": sm.image("vllm-al2023"),
        "ami": c.GPU_AMI,
        "model": {"repo": c.QWEN[0], "sha": c.QWEN[1]},
        "client": c.client_context(),
        "wakes": [],
    }
    smc = run.session.client("sagemaker")
    ep = ic = model = None
    t_start = time.time()
    try:
        c.guard(2.4, "PS1 GPU (about 75 min of g6.xlarge, plus any capacity wait)")
        probe_src = c.PROBE.read_bytes()
        weights = c.stage_weights(run, *c.QWEN, extra={"gpubox_probe.py": probe_src})
        result["weights"] = {"uri": weights, "files": c.check_weights(run, weights)}
        model = sm.create_model(
            run,
            "model",
            sm.image("vllm-al2023"),
            env=ENV,
            data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        cfg = c.endpoint_config(run, "cfg", GPU, ami=c.GPU_AMI)
        result["metrics_config"] = smc.describe_endpoint_config(EndpointConfigName=cfg).get("MetricsConfig")
        ep = c.endpoint(run, ledger, cfg, GPU)
        result["endpoint_s"] = sm.wait_endpoint(run, ep, deadline_s=3600)
        c.check_weights(run, weights)
        try:
            ic, result["placement"] = c.create_ic_placed(run, ep, model, data_cache=True, **c.GPU_IC)
            result["data_cache"] = "accepted"
        except Exception as e:
            if "DataCache" not in str(e) and "Caching" not in str(e):
                raise
            result["data_cache"] = f"refused: {str(e)[:300]}"
            ic, result["placement"] = c.create_ic_placed(run, ep, model, suffix="nc", **c.GPU_IC)
        result["ic"] = ic
        result["ic_s"] = result["placement"][-1]["seconds"]
        result["ic_spec"] = smc.describe_inference_component(InferenceComponentName=ic)["Specification"]
        first = c.first_ok(run, ep, ic, c.CHAT, deadline_s=900)
        result["first_ok_after_inservice_s"] = first["first_ok_s"]
        ps3: dict[str, Any] = {"probe": _probe(run, ep, ic, "1"), "burn": _probe(run, ep, ic, "burn")}
        result["ps3"] = ps3
        ps3["import_log"] = [
            ln["message"][:4000] for ln in c.find_log_lines(run, c.ic_log_group(ic), "GPUBOX-PS3-PROBE", limit=5)
        ]
        arm = sm.arm_scale_to_zero(run, ic)
        result["scaling"] = {
            "policy": "render.py shape: TT 5.0 on ConcurrentRequestsPerCopyHighResolution + step wake",
            **arm,
        }
        cycles = [("warm", "explicit", 3.0, 1800), ("cold", "explicit", 5.0, 3000), ("cold", "alarm", 10.0, 3000)]
        last_400 = 0.0  # no 400 yet: the first drain needn't wait
        for state, path, interval, deadline in cycles:
            c.guard(RATE * (deadline + 1800) / 3600 * 0.5, f"PS1 GPU {state} {path} wake")
            rec: dict[str, Any] = {
                "state": state,
                "path": path,
                **c.prepare_wake(run, ep, ic, arm["alarm"], state, last_400, ledger),
            }
            rec["instances_before"] = c.instances(run, ep)
            w = c.wake(
                run,
                ep,
                ic,
                c.CHAT,
                path=path,
                interval=interval,
                deadline_s=deadline,
                alarm=arm["alarm"],
                ledger=ledger,
            )
            rec.update(w)
            rec["phases"] = c.phases(w)
            last_400 = w["t0"] + w["first_200_s"]
            result["wakes"].append(rec)
            c.write_raw(f"ps1-gpu-wake-{state}-{path}", rec)
        result["log_streams"] = c.log_streams(run, c.ic_log_group(ic))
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
            if ic:
                time.sleep(90)  # the lifecycle gauges publish a minute or so after each event
                try:
                    result["ps2"] = {
                        "lifecycle": c.lifecycle(ro, ic, t_start - 120, time.time() + 60),
                        "endpoint_ops": c.endpoint_ops(ro, ep, t_start - 120, time.time() + 60),
                    }
                except Exception as e:
                    result["ps2"] = {"error": f"{type(e).__name__}: {e}"[:500]}
            c.write_evidence("ps1", "gpu", result)
            c.write_raw("ps1-gpu-full", result)
            if ic:
                status = result["status"]
                c.write_evidence("ps3", "gpu", {"status": status, "run": run.run_id, "ic": ic, **result.get("ps3", {})})
                ps2 = {"status": status, "run": run.run_id, "ic": ic, **result.get("ps2", {})}
                ps2["wakes"] = [
                    {k: w.get(k) for k in ("state", "path", "t0", "phases", "events")} for w in result["wakes"]
                ]
                ps2["ic_create"] = {"t0": t_start, "ic_s": result.get("ic_s"), "endpoint_s": result.get("endpoint_s")}
                ps2["log_streams"] = result.get("log_streams")
                c.write_evidence("ps2", "gpu", ps2)
    assert result["leftovers"] == [], result["leftovers"]

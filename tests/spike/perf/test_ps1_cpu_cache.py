"""PS1 path (d), added from PS1's own breakdown: the CPU wake is dominated by model download (about 145 s for the 834 MB
weights channel on every copy start, detailed observability's lifecycle gauges), and render.py can't cache it because
CreateInferenceComponent refuses DataCacheConfig with AdditionalModelDataSources (M0 (a), Task 8). Design 5.2 lists
"For Ray: research staging the bundle and the weights in one prefix" as the way out.

This test does exactly that: the GLiNER2 app files and the weights go into one uncompressed S3Prefix under spike/<run>/,
used as the Model's primary ModelDataSource (/opt/ml/model, the Ray DLC reads config.yaml from there), with
GPUBOX_WEIGHTS=/opt/ml/model/weights and DataCacheConfig {EnableCaching: true} on the IC. Explicit wakes (b) from
0 copies with the instance running (twice), then from 0 instances. Lifecycle gauges per copy are read back.
"""

import io
import time
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.perf import common as c
from tests.spike.perf.test_ps1_cpu import BODY, run_cycles

CPU = sm.CPU_INSTANCE
CYCLES = [("warm", "explicit", 2.0, 1200), ("warm", "explicit", 2.0, 1200), ("cold", "explicit", 5.0, 2400)]


def stage_single_prefix(run) -> str:
    """App files at the prefix root (plus the PS3 probe), weights under weights/."""
    from huggingface_hub import snapshot_download

    b, s3 = c.bucket(run), run.session.client("s3")
    prefix = f"{run.prefix}model/"
    run.record("s3-prefix", f"s3://{b}/{run.prefix}")
    app = c.APPS / "gliner2"
    for p in sorted(app.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            s3.upload_file(str(p), b, prefix + p.relative_to(app).as_posix())
    s3.upload_file(str(c.PROBE), b, prefix + c.PROBE.name)
    repo, sha, allow = c.GLINER2
    local = Path(snapshot_download(repo, revision=sha, allow_patterns=allow))
    files = sorted(p for p in local.rglob("*") if p.is_file() and ".cache" not in p.relative_to(local).parts)
    if not any(p.suffix == ".safetensors" for p in files):
        raise RuntimeError("no weights to stage")
    for p in files:
        s3.upload_file(str(p), b, prefix + "weights/" + p.relative_to(local).as_posix())
    s3.upload_fileobj(io.BytesIO(b"single-prefix layout for PS1 (d)\n"), b, prefix + "weights/.gpubox-staged")
    return f"s3://{b}/{prefix}"


@pytest.mark.aws
def test_ps1_cpu_single_prefix_data_cache():
    run = c.new_run("ps1d")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {"status": "error", "run": run.run_id, "account": "<test-account>", "instance": CPU}
    result["layout"] = "one S3Prefix: app files at the root, weights/ below; DataCacheConfig on the IC"
    ep = ic = model = None
    t_start = time.time()
    try:
        c.guard(0.3, "PS1 CPU (d)")
        uri = stage_single_prefix(run)
        repo, sha, _ = c.GLINER2
        model = sm.create_model(
            run,
            "model",
            sm.image("ray-cpu"),
            env={
                "GPUBOX_MODEL_ID": repo,
                "GPUBOX_REVISION": sha,
                "GPUBOX_WEIGHTS": "/opt/ml/model/weights",
                **c.RAY_ENV,
            },
            data={"S3Uri": uri, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        cfg = c.endpoint_config(run, "cfg", CPU)
        ep = c.endpoint(run, ledger, cfg, CPU)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        try:
            ic = c.create_ic(run, ep, model, data_cache=True, **c.CPU_IC)
            result["data_cache"] = "accepted"
        except Exception as e:
            result["data_cache"] = f"refused: {str(e)[:300]}"
            raise
        result["ic_s"] = sm.wait_ic(run, ic, 2400)["seconds"]
        result["ic_spec"] = run.session.client("sagemaker").describe_inference_component(InferenceComponentName=ic)[
            "Specification"
        ]
        result["first_ok_after_inservice"] = c.first_ok(run, ep, ic, BODY)
        arm = sm.arm_scale_to_zero(run, ic)
        result["wakes"] = run_cycles(run, ep, ic, arm["alarm"], ledger, CYCLES, BODY)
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
                time.sleep(90)
                try:
                    result["lifecycle"] = c.lifecycle(sm.session(read_only=True), ic, t_start - 120, time.time() + 60)
                except Exception as e:
                    result["lifecycle"] = {"error": f"{type(e).__name__}: {e}"[:300]}
            c.write_evidence("ps1", "cpu-single-prefix-cache", result)
    assert result["leftovers"] == [], result["leftovers"]

import json
import time
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

APP = Path(__file__).with_name("apps") / "gliner2"
OUT = Path("docs/spikes/m0/d.json")
A_JSON = Path("docs/spikes/m0/a.json")
MOUNT = "/opt/ml/additional-model-data-sources/weights"


@pytest.mark.aws
def test_d_additional_model_data_sources_on_ic():
    if not (A_JSON.exists() and json.loads(A_JSON.read_text(encoding="utf-8")).get("passed")):
        OUT.write_text(json.dumps({"status": "blocked", "reason": "(a) did not pass"}) + "\n", encoding="utf-8")
        pytest.skip("blocked: (a) did not pass")
    run = sm.new_run("d")
    result: dict[str, Any] = {"passed": False, "mount_path_used": MOUNT}
    try:
        weights = sm.stage(run, "fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")
        bundle = sm.upload_bundle(run, APP)
        model = sm.create_model(
            run,
            "model",
            sm.image("ray-cpu"),
            env={"GPUBOX_WEIGHTS": MOUNT, "GPUBOX_LOAD_DELAY": "180"},
            data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
            extra=[
                {
                    "ChannelName": "weights",
                    "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
                }
            ],
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=4096, startup_s=1800)
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
        code, body, loading = 0, b"", []
        for _ in range(60):
            code, body, err = sm.invoke(
                run, ep, ic, {"text": "Grace Hopper worked at IBM.", "labels": ["person", "company"]}
            )
            if code == 200:
                break
            if not loading:
                loading.append(
                    {
                        "status": code,
                        "error": err.get("Code") if isinstance(err, dict) else None,
                        "body": body.decode(errors="replace")[:300],
                    }
                )
            time.sleep(10)
        result["loading_503"] = loading[0] if loading else None
        assert code == 200, body[:500]
        assert json.loads(body)["entities"], body[:500]
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

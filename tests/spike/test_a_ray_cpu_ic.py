import json
import time
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

APP = Path(__file__).with_name("apps") / "gliner2"
OUT = Path("docs/spikes/m0/a.json")
BODY = {"text": "Ada Lovelace joined Acme in London.", "labels": ["person", "company", "location"]}


@pytest.mark.aws
def test_a_ray_dlc_on_ic_gliner2_cpu():
    run = sm.new_run("a")
    result: dict[str, Any] = {"passed": False, "run_id": None}
    result["run_id"] = run.run_id
    try:
        bundle = sm.upload_bundle(run, APP)
        model = sm.create_model(
            run,
            "model",
            sm.image("ray-cpu"),
            data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=4096, startup_s=1800)
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
        t0, seen_503, code, body = time.time(), False, 0, b""
        while time.time() - t0 < 900:
            code, body, _ = sm.invoke(run, ep, ic, BODY, attrs="route=/predict")
            if code == 200:
                break
            seen_503 = seen_503 or b"loading" in body
            time.sleep(10)
        assert code == 200, body[:500]
        out = json.loads(body)
        result.update(
            first_ok_s=round(time.time() - t0, 1),
            loading_503_seen=seen_503,
            custom_attributes_forwarded=out.get("custom_attributes") == "route=/predict",
            sample=out["entities"][:3],
        )
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in out["entities"]), out
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

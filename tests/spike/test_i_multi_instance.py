"""(i) Ray Serve on SageMaker across instances: each IC copy is its own single-node Ray; SageMaker adds an instance
when copies don't fit, and its router spreads requests over the copies (human question, 2026-10-11)."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm

APP = Path(__file__).with_name("apps") / "gliner2"
OUT = Path("docs/spikes/m0/i.json")
BODY = {"text": "Ada Lovelace joined Acme in London.", "labels": ["person", "company", "location"]}


def _instances(run, ep) -> int:
    d = run.session.client("sagemaker").describe_endpoint(EndpointName=ep)
    return sum(v.get("CurrentInstanceCount", 0) for v in d.get("ProductionVariants", []))


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # MaxInstanceCount 2: two of the account's instance slots
def test_i_two_instances_two_copies():
    run = sm.new_run("i")
    result: dict[str, Any] = {"passed": False, "account": sm.ACCOUNT}
    smc = run.session.client("sagemaker")
    try:
        bundle = sm.upload_bundle(run, APP)
        model = sm.create_model(
            run,
            "model",
            sm.image("ray-cpu"),
            data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE, max_instances=2))
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        # 2 cores + 4096 MB per copy: two copies can't share one ml.c6i.xlarge (4 vCPU / 8 GiB, smaller schedulable pool).
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=4096, startup_s=1800)
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
        t0 = time.time()
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 2})
        while time.time() - t0 < 2400 and not (sm.ic_copies(run, ic) == 2 and _instances(run, ep) == 2):
            time.sleep(15)
        sm.settle_ic(run, ic)
        result.update(
            scale_out_s=round(time.time() - t0, 1), instances=_instances(run, ep), copies=sm.ic_copies(run, ic)
        )
        assert result["instances"] == 2 and result["copies"] == 2, result
        t1, ok = time.time(), 0  # the new copy may still be loading the model (424 "loading", M0 (d))
        while time.time() - t1 < 900 and ok < 8:
            ok = ok + 1 if sm.invoke(run, ep, ic, BODY, attrs="route=/predict")[0] == 200 else 0
            time.sleep(2)
        result["predict_ok_after_s"] = round(time.time() - t1, 1)
        assert ok >= 8, "predict never answered 8 times in a row on both copies"
        with ThreadPoolExecutor(8) as pool:
            replies = list(pool.map(lambda _: sm.invoke(run, ep, ic, {"probe": "host"}), range(48)))
        hosts = [json.loads(body)["host"] for code, body, _ in replies if code == 200]
        result.update(requests=len(replies), ok=len(hosts), hosts={h: hosts.count(h) for h in sorted(set(hosts))})
        assert len(hosts) == len(replies), replies[:3]
        assert len(result["hosts"]) == 2, result["hosts"]
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

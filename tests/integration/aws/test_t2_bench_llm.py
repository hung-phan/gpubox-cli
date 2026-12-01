"""The cross-target LLM benchmark's SageMaker leg (plan 2026-11-01-llm-benchmark-across-targets, task 4): one 8B
chat model on one GPU of GPUBOX_AWS_LLM_INSTANCE (ml.p4d.24xlarge for the comparison), deployed as a person deploys
it, then `gpubox recommend --benchmark` approved and applied: streamed 256-token calls at 1, 4, 16 and 64 in flight.
The steps, the deploy's seconds and the plan's engine settings go to docs/spikes/bench/xtarget.json ("sagemaker"),
then down and the verify sweep. Deployed with a 1 h hold, as a person benchmarking would: without it, the default idle tail's release lands inside
the run and the benchmark is refused (2026-11-01, first try). Cost: about 1 h 15 min of the instance (p4d: about $32)."""

from __future__ import annotations

import json
import time

import pytest

from gpubox import targets
from gpubox.config import APP_FILE, load_app
from tests.integration.aws import t2 as harness
from tests.spike.perf.common import redact

MODEL = "Qwen/Qwen3-8B"  # a test fixture: an 8B dense chat model in BF16, one A100 40 GB holds it
EVIDENCE = harness.REPO / "docs" / "spikes" / "bench" / "xtarget.json"


def record(target: str, result: dict) -> None:
    doc = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {}
    doc[target] = redact(result)
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one GPU endpoint (GPUBOX_AWS_LLM_INSTANCE)")
def test_the_llm_benchmark_on_one_sagemaker_gpu(t2, approve_plan):
    prefixes: tuple[str, ...] = ()
    dep = ""
    llm = harness.llm_instance()
    try:
        dep, app_dir = t2.init_model("bench-llm", MODEL, instance_type=llm)
        cfg = load_app(app_dir / APP_FILE)
        cfg.gpus = 1  # one GPU of the instance, as on the other targets
        cfg.hold_s = 3600  # [scale] hold = "1h": the default idle tail ends inside the LLM run's 2360 s (refused)
        harness.rewrite_app(app_dir, cfg)
        doc = harness.plan("deploy", app_dir)
        assert doc["engine"]["family"] == "vllm" and doc["engine"].get("gpus", {"reserved": 1})["reserved"] == 1
        prefixes = harness.blob_prefixes(doc)
        t0 = time.monotonic()
        harness.deploy(doc, approve_plan)
        deploy_s = round(time.monotonic() - t0)
        filed = t2.cli("recommend", "--dir", str(app_dir), "--benchmark", "--json")
        assert filed.returncode == 3, filed.stdout.decode()[-2000:] + filed.stderr.decode()[-2000:]
        plan = harness.plan("benchmark", app_dir)
        res = targets.get("sagemaker").apply(plan, approve_plan(plan), harness.emitter(dep))
        steps = res["steps"]
        print(f"\nMEASURED xtarget sagemaker {json.dumps(steps)}", flush=True)
        record(
            "sagemaker",
            {
                "instance_type": llm,
                "engine": doc["engine"].get("image", doc["engine"]["family"]),
                "engine_args": doc["engine"].get("engine_args"),
                "max_model_len": doc["engine"].get("max_model_len"),
                "deploy_s": deploy_s,
                "steps": steps,
            },
        )
        assert steps and steps[0]["ok"] and steps[0].get("tokens_per_s"), steps
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    finally:
        if dep:
            assert t2.reap(dep) == []

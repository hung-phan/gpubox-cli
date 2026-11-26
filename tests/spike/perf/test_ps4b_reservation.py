"""PS4b, added from PS3's answer: the IC's CPU reservation is a hard cgroup cap (2 cores reserved gave
cpu.cfs_quota_us 200000 / cfs_period_us 100000, and 4 spinning processes got 1.97 cores in total), and Ray sees only
2 CPUs. So on ml.c6i.xlarge (4 vCPUs, 1 copy per instance) the template uses half the instance it pays for.

This reserves more cores for one copy (4, then 3 if 4 doesn't place), sets torch threads (and Ray `num_cpus`) to the
reservation, and runs PS4's bench for each shape in PS4B_SHAPES (batch:offload pairs) on one endpoint, one IC at a time:
the probe (cgroup quota, Ray CPUs, a CPU burn), output equivalence against PS4's baseline on the 24 texts, the 1-16
sweep and the open-loop step.
"""

import json
import os
import time
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.perf import common as c
from tests.spike.perf.test_ps4 import bench, compare, outputs

CPU = sm.CPU_INSTANCE
# PS4's two leading shapes, with threads = the reservation: no batching (PS4's latency-bounded pick) and batch 8 (its
# throughput pick). Offload is off: it lost in every PS4 pairing.
SHAPES = [s.split(":") for s in os.environ.get("PS4B_SHAPES", "0:0,8:0").split(",")]
CORES = (4, 3)


@pytest.mark.aws
def test_ps4b_bigger_cpu_reservation():
    run = c.new_run("ps4b")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {"status": "error", "run": run.run_id, "account": "<test-account>", "instance": CPU}
    result.update(shapes=SHAPES, memory_mb=c.CPU_IC["memory_mb"], attempts=[], benches={})
    smc = run.session.client("sagemaker")
    ep = None
    ics: list[str] = []
    models: list[str] = []
    base_file = c.RAW / "ps4-t1-b0-a0-summary.json"
    ref = json.loads(base_file.read_text(encoding="utf-8"))["outputs_c1"] if base_file.exists() else None
    try:
        c.guard(0.2, "PS4b")
        weights = c.stage_weights(run, *c.GLINER2)
        bundle = c.upload_app(run, c.APPS / "gliner2")
        cfg = c.endpoint_config(run, "cfg", CPU)
        ep = c.endpoint(run, ledger, cfg, CPU)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        cores_ok: int | None = None
        for k, (batch, offload) in enumerate(SHAPES):
            c.guard(0.07, f"PS4b shape {batch}:{offload}")
            for cores in (cores_ok,) if cores_ok else CORES:
                env = {"GPUBOX_THREADS": str(cores), "GPUBOX_NUM_CPUS": str(cores), "GPUBOX_OFFLOAD": offload}
                if batch != "0":
                    env["GPUBOX_BATCH"] = batch
                model = c.gliner2_model(run, f"m{k}r{cores}", bundle, weights, env)
                models.append(model)
                ic = c.create_ic(run, ep, model, cpus=cores, memory_mb=c.CPU_IC["memory_mb"], suffix=f"s{k}r{cores}")
                ics.append(ic)
                try:
                    t0 = time.time()
                    sm.wait_ic(run, ic, 2400)
                    result["attempts"].append({"cores": cores, "placed": True, "ic_s": round(time.time() - t0, 1)})
                    cores_ok = cores
                    break
                except RuntimeError as e:
                    result["attempts"].append({"cores": cores, "placed": False, "error": str(e)[:400]})
                    smc.delete_inference_component(InferenceComponentName=ic)
                    c.wait_for(lambda ic=ic: c._gone_ic(smc, ic), 900, 10, f"{ic} deleted")
            if cores_ok is None:
                raise RuntimeError(f"no bigger reservation placed: {result['attempts']}")
            ic = ics[-1]
            c.first_ok(run, ep, ic, {"text": "Ada Lovelace joined Acme.", "labels": ["person"]})
            code, facts = c.invoke_json(run, ep, ic, {"probe": "ps3-burn"})
            facts = facts if isinstance(facts, dict) else {"raw": facts}
            label = f"r{cores_ok}-t{cores_ok}-b{batch}-a{offload}"
            v = bench(run, ep, ic, label, ref=[])
            got = v.pop("outputs_c8")
            v["equivalence"] = compare(ref, got) if ref else compare(outputs(run, ep, ic, 1), got)
            v["equivalence_ref"] = "PS4 baseline t1-b0-a0 at concurrency 1" if ref else "this shape at concurrency 1"
            v["probe_full"] = {
                "status": code,
                **{x: facts.get(x) for x in ("cgroup", "ray_cluster_resources", "burn", "replica")},
            }
            result["benches"][label] = v
            result["cores"] = cores_ok
            smc.delete_inference_component(InferenceComponentName=ic)
            c.wait_for(lambda ic=ic: c._gone_ic(smc, ic), 900, 10, f"{ic} deleted")
        result["status"] = "complete"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        try:
            if ep:
                result["teardown_left"] = c.teardown_endpoint(run, ep, ics, models, ledger)
        finally:
            result["leftovers"] = sm.teardown(run)
            ledger.finish()
            result["cost"] = ledger.totals()
            c.write_evidence("ps4", "reservation", result)
    assert result["leftovers"] == [], result["leftovers"]

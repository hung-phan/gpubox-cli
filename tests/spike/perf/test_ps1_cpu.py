"""PS1 (CPU half, paths (a) and (b)) and PS3 (CPU IC): GLiNER2 on the Ray CPU DLC, ml.c6i.xlarge, as a gpubox-shaped
IC (2 cores + 4096 MB, weights as an AdditionalModelDataSources channel, render.py's scale-to-zero policies and wake
alarm). The app is tests/spike/perf/apps/gliner2 with no knob set, which behaves exactly like the template.

Wakes, each from the first 400 "no capacity" to the first 200, polling every 2-5 s:
1. (b) explicit UpdateInferenceComponentRuntimeConfig, from 0 copies with the instance still running.
2. (a) today's alarm (60 s period), from 0 copies with the instance still running.
3. (b) explicit, from 0 instances.
4. (a) alarm, from 0 instances.
Path (c), enhanced metrics with a 10 s alarm on a second endpoint config, is test_ps1_cpu_enhanced.py.

PS3: the probe inside the replica (nproc, affinity, cgroup cpu.max and memory.max, torch threads, OMP_NUM_THREADS,
ray.cluster_resources()), a CPU burn of 4 spinning processes, and 8 concurrent requests to show whether the
template serves one request at a time.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.perf import common as c

CPU = sm.CPU_INSTANCE
BODY = {"text": c.EXAMPLES[0]["text"], "labels": c.EXAMPLES[0]["labels"]}
CYCLES = [
    ("warm", "explicit", 2.0, 1200),
    ("warm", "alarm", 5.0, 1800),
    ("cold", "explicit", 5.0, 2400),
    ("cold", "alarm", 5.0, 3000),
]


def concurrency_check(run, ep, ic, n: int = 8) -> dict:
    """n requests at once against one copy: a serial app answers them one after another (latencies step up)."""
    single = []
    for _ in range(5):
        t0 = time.perf_counter()
        c.invoke_json(run, ep, ic, BODY)
        single.append(round(time.perf_counter() - t0, 3))

    def one(_):
        t0 = time.perf_counter()
        code, _out = c.invoke_json(run, ep, ic, BODY)
        return code, round(time.perf_counter() - t0, 3)

    with ThreadPoolExecutor(n) as pool:
        res = list(pool.map(one, range(n)))
    lat = sorted(r[1] for r in res)
    return {
        "single_s": single,
        "concurrent_n": n,
        "concurrent_codes": [r[0] for r in res],
        "concurrent_latencies_sorted_s": lat,
        "max_over_single_median": round(lat[-1] / sorted(single)[2], 2),
    }


def ps3_probe(run, ep, ic) -> dict:
    out: dict[str, Any] = {}
    for kind in ("ps3", "ps3-burn"):
        code, facts = c.invoke_json(run, ep, ic, {"probe": kind})
        out[kind] = {"status": code, "facts": facts}
    out["import_log"] = [
        ln["message"][:4000] for ln in c.find_log_lines(run, c.ic_log_group(ic), "GPUBOX-PS3-PROBE", limit=5)
    ]
    return out


def run_cycles(run, ep, ic, alarm, ledger, cycles, body) -> list[dict]:
    wakes, last_400 = [], 0.0
    for state, path, interval, deadline in cycles:
        c.guard(c.RATES[CPU] * deadline / 3600, f"PS1 CPU {state} {path}")
        rec: dict[str, Any] = {
            "state": state,
            "path": path,
            **c.prepare_wake(run, ep, ic, alarm, state, last_400, ledger),
        }
        rec["instances_before"] = c.instances(run, ep)
        w = c.wake(run, ep, ic, body, path=path, interval=interval, deadline_s=deadline, alarm=alarm, ledger=ledger)
        rec.update(w)
        rec["phases"] = c.phases(w)
        start = w["t0"] - 60
        rec["no_capacity_metric_10s"] = c.metric_series(
            run, "NoCapacityInvocationFailures", ic, start, time.time() + 60, 10, "Sum"
        )
        last_400 = w["t0"] + w["first_200_s"]
        wakes.append(rec)
        c.write_raw(f"{run.run_id}-wake-{state}-{path}", rec)
    return wakes


@pytest.mark.aws
def test_ps1_cpu_alarm_and_explicit_wakes_ps3_probe():
    run = c.new_run("ps1c")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {"status": "error", "run": run.run_id, "account": "<test-account>", "instance": CPU}
    result.update(image=sm.image("ray-cpu"), app="tests/spike/perf/apps/gliner2 (no knobs: the template's behavior)")
    result["client"] = c.client_context()
    ep = ic = model = None
    try:
        c.guard(0.5, "PS1 CPU standard")
        weights = c.stage_weights(run, *c.GLINER2)
        bundle = c.upload_app(run, c.APPS / "gliner2")
        model = c.gliner2_model(run, "model", bundle, weights)
        cfg = c.endpoint_config(run, "cfg", CPU)
        ep = c.endpoint(run, ledger, cfg, CPU)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        c.check_weights(run, weights)
        ic = c.create_ic(run, ep, model, **c.CPU_IC)
        result["ic_s"] = sm.wait_ic(run, ic, 2400)["seconds"]
        result["first_ok_after_inservice"] = c.first_ok(run, ep, ic, BODY)
        result["ps3"] = ps3_probe(run, ep, ic)
        result["serial_check"] = concurrency_check(run, ep, ic)
        arm = sm.arm_scale_to_zero(run, ic)
        result["scaling"] = {"shape": "render.py: TT 5.0 high-res concurrency + step wake on a 60 s alarm", **arm}
        result["wakes"] = run_cycles(run, ep, ic, arm["alarm"], ledger, CYCLES, BODY)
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
            c.write_evidence("ps1", "cpu", result)
            if "ps3" in result:
                ps3 = {"status": result["status"], "run": run.run_id, "ic": ic, **result["ps3"]}
                ps3["serial_check"] = result.get("serial_check")
                c.write_evidence("ps3", "cpu", ps3)
    assert result["leftovers"] == [], result["leftovers"]

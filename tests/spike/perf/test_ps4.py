"""PS4: the best GLiNER2 template defaults on ml.c6i.xlarge (2 cores + 4096 MB reserved, as render.py does).

Variants are tests/spike/perf/apps/gliner2 with env knobs: threads {1, 2, 4} x batching {off, 8} x async offload
{off, on}. `t1-b0-a0` sets no knob, which is exactly today's template. Ray `num_cpus` is min(threads, 2), always
schedulable inside the 2-core reservation; torch's thread count is set explicitly, so it doesn't depend on Ray's
OMP_NUM_THREADS. c7i (and with it bf16 + AMX) is skipped: the account's ml.c7i.xlarge endpoint quota is 0.

Each variant gets its own endpoint, benched one at a time (the next one provisions meanwhile, so benches never
overlap on the client), then deleted at once:
1. Probe: torch threads in the event loop and in a worker thread, Ray's CPU count.
2. Outputs: the 24 fixed texts at concurrency 8 (so batching variants batch them) against the baseline's outputs at
   concurrency 1. Entities and spans must be equal and scores within 1e-4.
3. RTT baseline: 20 fast `{"probe": "host"}` requests at concurrency 1 (the client is in another Region).
4. Closed-loop sweep at concurrency 1, 2, 4, 8 and 16 (warmup 20; at least 200 kept requests and 45 s per step).
5. Open-loop Poisson step at the knee's rps (at least 200 requests and 60 s), latency from each scheduled send.
6. Server-side ModelLatency per step from CloudWatch.

The default is the variant with the best rps whose p95 stays within 2x its own single-request latency (p50 at
concurrency 1). That variant is then recreated and swept three more times to measure run-to-run noise.
"""

import itertools
import json
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.perf import common as c, load

CPU = sm.CPU_INSTANCE
LEVELS = (1, 2, 4, 8, 16)
SCORE_TOL = 1e-4


def _knobs(threads: int, batch: int, offload: int) -> dict:
    if (threads, batch, offload) == (1, 0, 0):
        return {}  # today's template: no knob at all
    env = {"GPUBOX_THREADS": str(threads), "GPUBOX_NUM_CPUS": str(min(threads, 2))}
    if batch:
        env["GPUBOX_BATCH"] = str(batch)
    if offload:
        env["GPUBOX_OFFLOAD"] = "1"
    return env


VARIANTS = [(f"t{t}-b{b}-a{a}", _knobs(t, b, a)) for t, b, a in itertools.product((1, 2, 4), (0, 8), (0, 1))]


def entity_key(es: list[dict]) -> list[tuple]:
    return sorted((e["label"], e["text"], e["start"], e["end"]) for e in es)


def compare(ref: list[list[dict]], got: list[list[dict]]) -> dict:
    mismatched, max_diff, n = [], 0.0, 0
    for i, (a, b) in enumerate(zip(ref, got, strict=True)):
        if entity_key(a) != entity_key(b):
            mismatched.append(i)
            continue
        sa = sorted(a, key=lambda e: (e["label"], e["start"], e["end"]))
        sb = sorted(b, key=lambda e: (e["label"], e["start"], e["end"]))
        for x, y in zip(sa, sb, strict=True):
            n += 1
            max_diff = max(max_diff, abs((x["score"] or 0) - (y["score"] or 0)))
    return {
        "texts": len(ref),
        "entities": n,
        "mismatched_texts": mismatched,
        "max_score_diff": max_diff,
        "equal": not mismatched and max_diff <= SCORE_TOL,
    }


def outputs(run, ep, ic, concurrency: int) -> list[list[dict]]:
    bodies = [dict(e, nonce=f"eq{i}") for i, e in enumerate(c.EXAMPLES)]

    def one(b):
        code, out = c.invoke_json(run, ep, ic, b)
        if code != 200:
            raise RuntimeError(f"equivalence request failed: {code} {str(out)[:200]}")
        return out["entities"]

    with ThreadPoolExecutor(concurrency) as pool:
        return list(pool.map(one, bodies))


def server_metrics(run, ic: str, steps: list[dict]) -> list[dict]:
    """CloudWatch's view of each step's window: ModelLatency p50/p95 (microseconds) and ConcurrentRequestsPerCopy."""
    out = []
    for st in steps:
        a, b = st["wall_start"], st["wall_end"]
        out.append(
            {
                "concurrency": st["concurrency"],
                "model_latency_p50_us": c.metric_series(run, "ModelLatency", ic, a - 60, b + 60, 60, "p50"),
                "model_latency_p95_us": c.metric_series(run, "ModelLatency", ic, a - 60, b + 60, 60, "p95"),
                "overhead_latency_avg_us": c.metric_series(run, "OverheadLatency", ic, a - 60, b + 60, 60, "Average"),
                "concurrent_per_copy_max": c.metric_series(
                    run, "ConcurrentRequestsPerCopy", ic, a - 60, b + 60, 10, "Maximum"
                ),
            }
        )
    return out


def best_under(steps: list[dict], slo_s: float) -> dict | None:
    ok = [s for s in steps if s["p95"] is not None and s["p95"] <= slo_s and (s["error_rate"] or 0) <= 0.01]
    return max(ok, key=lambda s: s["rps"] or 0) if ok else None


def bench(run, ep: str, ic: str, label: str, ref: list | None) -> dict:
    out: dict[str, Any] = {"label": label}
    code, facts = c.invoke_json(run, ep, ic, {"probe": "ps3"})
    facts = facts if isinstance(facts, dict) else {"raw": facts}
    out["probe"] = {
        "status": code,
        **{
            k: facts.get(k)
            for k in (
                "torch_threads_event_loop",
                "torch_threads_worker_thread",
                "ray_cluster_resources",
                "replica",
                "env",
                "cgroup",
            )
        },
    }
    out["outputs_c8"] = outputs(run, ep, ic, 8)
    if ref is None:
        out["outputs_c1"] = outputs(run, ep, ic, 1)
    host = load.aws_sender(run.session, ep, ic, pool=8)
    rtt = load.closed_loop(
        host, lambda: json.dumps({"probe": "host"}).encode(), 1, min_requests=20, min_seconds=0, max_seconds=60
    )
    out["rtt_probe_s"] = sorted(round(s.latency, 4) for s in rtt if s.kind == "ok")
    send = load.aws_sender(run.session, ep, ic, pool=64)
    bodies = load.Bodies(c.EXAMPLES)
    steps, samples = load.sweep(send, bodies, LEVELS)
    out["distinct_requests"] = bodies.distinct()
    out["steps"] = steps
    single = steps[0]["p50"]
    out["single_request_p50_s"] = single
    out["slo_s"] = round(2 * single, 4) if single else None
    out["knee"] = load.knee(steps, slo_s=out["slo_s"])
    best = best_under(steps, out["slo_s"]) if out["slo_s"] else None
    out["best_under_slo"] = {k: best[k] for k in ("concurrency", "rps", "p50", "p95")} if best else None
    knee_step = next((s for s in steps if s["concurrency"] == out["knee"]["knee"]), steps[0])
    rps = knee_step["rps"] or 1.0
    ol, meta = load.measured(
        lambda: load.open_loop(
            send, bodies, rps, min_requests=223, min_seconds=60, seed=zlib.crc32(label.encode()) % 1000
        )
    )
    out["open_loop"] = {"rps_target": rps, "at_concurrency": knee_step["concurrency"], **load.summarize(ol), **meta}
    out["raw"] = c.write_raw(
        f"ps4-{label}",
        {"steps": {str(k): load.raw(v) for k, v in samples.items()}, "open_loop": load.raw(ol), "rtt": load.raw(rtt)},
    )
    time.sleep(60)  # let the last minute's CloudWatch datapoints land
    out["server"] = server_metrics(run, ic, [*steps, {"concurrency": "open", **meta}])
    return out


class Lane:
    """Provision one variant's endpoint in the background while the previous one benches."""

    def __init__(self, run, ledger, bundle: str, weights: str, cfg: str) -> None:
        self.run, self.ledger, self.bundle, self.weights, self.cfg = run, ledger, bundle, weights, cfg
        self.pool = ThreadPoolExecutor(1)
        self.live: dict[str, dict] = {}

    def provision(self, k: int, label: str, env: dict) -> Future:
        def go() -> dict:
            c.guard(0.07, f"PS4 variant {label}")
            model = c.gliner2_model(self.run, f"m{k}", self.bundle, self.weights, env)
            ep = c.endpoint(self.run, self.ledger, self.cfg, CPU, suffix=f"v{k}")
            self.live[ep] = {"models": [model], "ics": []}
            t0 = time.time()
            sm.wait_endpoint(self.run, ep)
            c.check_weights(self.run, self.weights)
            ic = c.create_ic(self.run, ep, model, suffix=f"v{k}", **c.CPU_IC)
            self.live[ep]["ics"].append(ic)
            ic_s = sm.wait_ic(self.run, ic, 2400)["seconds"]
            first = c.first_ok(self.run, ep, ic, {"text": "Ada Lovelace joined Acme.", "labels": ["person"]})
            return {"ep": ep, "ic": ic, "model": model, "env": env, "provision_s": round(time.time() - t0, 1)} | {
                "ic_s": ic_s,
                "first_ok_s": first["first_ok_s"],
            }

        return self.pool.submit(go)

    def drop(self, ep: str) -> list:
        live = self.live.pop(ep, None)
        if not live:
            return []
        return c.teardown_endpoint(self.run, ep, live["ics"], live["models"], self.ledger)

    def drop_all(self) -> list:
        left = []
        for ep in list(self.live):
            left += self.drop(ep)
        return left


@pytest.mark.aws
def test_ps4_gliner2_variants():
    run = c.new_run("ps4")
    ledger = c.Ledger(run)
    ledger.watch()
    result: dict[str, Any] = {"status": "error", "run": run.run_id, "account": "<test-account>", "instance": CPU}
    result.update(
        image=sm.image("ray-cpu"),
        gliner2="gliner2[local]==2.1.0, fastino/gliner2-base-v1@" + c.GLINER2[1],
        reservation=c.CPU_IC,
        skipped={"c7i_and_bf16": "ml.c7i.xlarge endpoint quota is 0 in the test account (AMX is c7i-only)"},
        client=c.client_context(),
        variants={},
    )
    lane = None
    try:
        weights = c.stage_weights(run, *c.GLINER2)
        bundle = c.upload_app(run, c.APPS / "gliner2")
        cfg = c.endpoint_config(run, "cfg", CPU)
        lane = Lane(run, ledger, bundle, weights, cfg)
        ref = None
        nxt = lane.provision(0, *VARIANTS[0])
        for k, (label, _env) in enumerate(VARIANTS):
            got = nxt.result()
            if k + 1 < len(VARIANTS):
                nxt = lane.provision(k + 1, *VARIANTS[k + 1])
            try:
                v = {**got, **bench(run, got["ep"], got["ic"], label, ref)}
            finally:
                v_left = lane.drop(got["ep"])
            v["teardown_left"] = v_left
            if ref is None:
                ref = v["outputs_c1"]
                v["equivalence_c1_vs_c8"] = compare(ref, v["outputs_c8"])
            v["equivalence"] = compare(ref, v["outputs_c8"])
            result["variants"][label] = v
            c.write_raw(f"ps4-{label}-summary", v)
        chosen = choose(result["variants"])
        result["choice"] = chosen
        label = chosen["label"]
        env = dict(VARIANTS)[label]
        got = lane.provision(len(VARIANTS), label, env).result()
        try:
            result["noise"] = noise(run, got["ep"], got["ic"], label)
        finally:
            result["noise_teardown_left"] = lane.drop(got["ep"])
        result["status"] = "complete"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        try:
            if lane:
                result["drop_all_left"] = lane.drop_all()
                lane.pool.shutdown(wait=False, cancel_futures=True)
        finally:
            result["leftovers"] = sm.teardown(run)
            ledger.finish()
            result["cost"] = ledger.totals()
            for v in result["variants"].values():
                v.pop("outputs_c8", None)
                v.pop("outputs_c1", None)
            c.write_evidence("ps4", "gliner2", result)
    assert result["leftovers"] == [], result["leftovers"]


def choose(variants: dict) -> dict:
    """Best rps with p95 within 2x the variant's own single-request latency; outputs must match the baseline."""
    rows: list[dict[str, Any]] = []
    best_single = min((v["single_request_p50_s"] for v in variants.values() if v["single_request_p50_s"]), default=None)
    for label, v in variants.items():
        common_best = best_under(v["steps"], 2 * best_single) if best_single else None
        rows.append(
            {
                "label": label,
                "equal_outputs": v["equivalence"]["equal"],
                "single_p50_s": v["single_request_p50_s"],
                "best_under_own_slo": v["best_under_slo"],
                "best_under_common_slo": {k: common_best[k] for k in ("concurrency", "rps", "p95")}
                if common_best
                else None,
                "knee": v["knee"],
                "open_loop_p95_s": v["open_loop"]["p95"],
            }
        )
    eligible: list[dict[str, Any]] = [r for r in rows if r["equal_outputs"] and r["best_under_own_slo"]]
    if not eligible:
        raise RuntimeError(f"no variant has equal outputs and a step within its SLO: {rows}")
    pick = max(eligible, key=lambda r: (r["best_under_own_slo"] or {}).get("rps") or 0)
    return {"label": pick["label"], "common_slo_s": round(2 * best_single, 4) if best_single else None, "table": rows}


def noise(run, ep: str, ic: str, label: str) -> dict:
    """The 1-16 sweep three times on one copy: run-to-run rps spread per step."""
    send = load.aws_sender(run.session, ep, ic, pool=64)
    sweeps = []
    for i in range(3):
        steps, samples = load.sweep(send, load.Bodies(c.EXAMPLES), LEVELS, warmup=20 if i == 0 else 0)
        sweeps.append(steps)
        c.write_raw(f"ps4-noise-{label}-{i}", {str(k): load.raw(v) for k, v in samples.items()})
    spread = {}
    for j, lvl in enumerate(LEVELS):
        rps = [s[j]["rps"] for s in sweeps]
        p95 = [s[j]["p95"] for s in sweeps]
        lo, hi = min(rps), max(rps)
        spread[str(lvl)] = {
            "rps": rps,
            "p95": p95,
            "rps_range_pct": round(100 * (hi - lo) / lo, 1) if lo else None,
        }
    return {"label": label, "sweeps": sweeps, "spread": spread}

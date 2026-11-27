"""T0 checks for the perf-spike harness: pure statistics, the stop rule, arrival schedules, nonce bodies, and the
PS3 probe on this host (a real Starlette app for the middleware). No AWS calls."""

import importlib.util
import itertools
import json
import os
import statistics

from tests.spike.perf import load
from tests.spike.perf.common import EXAMPLES, PROBE


def _probe():
    os.environ["GPUBOX_PROBE_LOG"] = "0"
    spec = importlib.util.spec_from_file_location("gpubox_probe", PROBE)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _samples(latencies, kind="ok", at=0):
    return [
        load.Sample(float(at + i), float(at + i), float(at + i) + lat, 200 if kind == "ok" else 500, kind)
        for i, lat in enumerate(latencies)
    ]


def test_pct_is_nearest_rank():
    vals = sorted(range(1, 101))
    assert load.pct(vals, 0.5) == 50
    assert load.pct(vals, 0.95) == 95
    assert load.pct(vals, 0.99) == 99
    assert load.pct([7.0], 0.95) == 7.0


def test_summarize_applies_the_sample_size_rules():
    small = load.summarize(_samples([0.1] * 150))  # 135 kept: p50 yes, p95 no
    assert small["kept"] == 135
    assert small["p50"] == 0.1
    assert small["p95"] is None
    assert small["p99"] is None
    big = load.summarize(_samples([0.1] * 1200))  # 1080 kept: every percentile
    assert big["p95"] == 0.1
    assert big["p99"] == 0.1


def test_summarize_discards_the_first_tenth_and_counts_errors():
    samples = _samples([5.0] * 30 + [0.1] * 270) + _samples([0.2] * 3, kind="5xx", at=1000)
    out = load.summarize(samples)
    assert out["sent"] == 303
    assert out["kept"] == 273  # the 30 slow warm-up requests were the first tenth
    assert out["errors"] == {"5xx": 3}
    assert out["max"] == 0.1
    assert out["error_rate"] < 0.02


def test_knee_stops_at_flat_rps():
    steps = [
        {"concurrency": 1, "rps": 4.0, "p95": 0.3, "error_rate": 0.0},
        {"concurrency": 2, "rps": 7.5, "p95": 0.3, "error_rate": 0.0},
        {"concurrency": 4, "rps": 7.7, "p95": 0.6, "error_rate": 0.0},
    ]
    assert load.knee(steps) == {"knee": 2, "stop_reason": "flat rps", "stopped_at": 4}


def test_knee_stops_at_the_slo_and_at_errors():
    steps = [
        {"concurrency": 1, "rps": 4.0, "p95": 0.3, "error_rate": 0.0},
        {"concurrency": 2, "rps": 8.0, "p95": 0.7, "error_rate": 0.0},
    ]
    assert load.knee(steps, slo_s=0.6)["knee"] == 1
    steps[1]["error_rate"] = 0.05
    assert load.knee(steps)["stop_reason"] == "errors"
    assert load.knee(steps[:1])["stop_reason"] == "end of sweep"


def test_poisson_arrivals_have_the_asked_rate():
    offs = load.arrivals(20.0, 4000, seed=1)
    gaps = [b - a for a, b in itertools.pairwise(offs)]
    assert abs(statistics.mean(gaps) - 0.05) < 0.005
    assert load.arrivals(10.0, 3, seed=0, paced=True) == [0.0, 0.1, 0.2]


def test_bodies_are_unique_and_keep_the_example():
    bodies = load.Bodies(EXAMPLES)
    seen = [json.loads(bodies()) for _ in range(2 * len(EXAMPLES))]
    assert len({b["nonce"] for b in seen}) == len(seen)
    assert seen[0]["text"] == EXAMPLES[0]["text"]
    assert seen[len(EXAMPLES)]["labels"] == EXAMPLES[0]["labels"]
    chat = load.Bodies([{"messages": [{"role": "user", "content": "hi"}]}], mode="prefix")
    assert json.loads(chat())["messages"][0]["content"].endswith("] hi")


def test_classify_matches_the_design_classes():
    assert load.classify(400, "Inference Component has no capacity to process this request") == "no-capacity"
    assert load.classify(424, "") == "loading"
    assert load.classify(429, "") == "throttled"
    assert load.classify(503, "") == "5xx"
    assert load.classify(0, "") == "timeout"


def test_examples_cover_the_equivalence_set():
    assert len(EXAMPLES) >= 20
    assert all(e["text"] and e["labels"] for e in EXAMPLES)


def test_probe_collects_cpu_facts_here():
    facts = _probe().collect()
    assert facts["os_cpu_count"] >= 1
    assert facts["sched_getaffinity"]
    assert facts["nproc_all"].isdigit()
    assert "processes" in facts


def test_probe_middleware_answers_only_probe_requests():
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    async def invocations(request):  # noqa: RUF029  Starlette handlers are async
        return JSONResponse({"served": True})

    app = Starlette(routes=[Route("/invocations", invocations, methods=["POST"])])
    app.add_middleware(_probe().ProbeMiddleware)
    client = TestClient(app)
    assert client.post("/invocations", json={}).json() == {"served": True}
    probed = client.post("/invocations", json={}, headers={"X-Amzn-SageMaker-Custom-Attributes": "gpubox-probe=1"})
    assert probed.status_code == 200
    assert "sched_getaffinity" in probed.json()


def test_redact_hides_account_ids_but_keeps_public_registries():
    from tests.spike.perf.common import redact

    acct = "1234" * 3
    out = redact(
        {
            "bucket": f"s3://gpubox-{acct}-us-east-1/weights/x",
            "arn": f"arn:aws:iam::{acct}:role/gpubox",
            "image": "763104351884.dkr.ecr.us-east-1.amazonaws.com/ray@sha256:abc",
            "count": 123412341234,
            "nested": [{acct: f"id {acct}"}],
        }
    )
    assert out["bucket"] == "s3://gpubox-<account-id>-us-east-1/weights/x"
    assert out["arn"] == "arn:aws:iam::<account-id>:role/gpubox"
    assert out["image"].startswith("763104351884.")
    assert out["count"] == 123412341234
    assert out["nested"] == [{"<account-id>": "id <account-id>"}]


def test_cut_redacts_before_it_cuts():
    """A clip that ends inside an account ID keeps none of its digits (spike R's r.json kept 8 of 12 when it cut
    first)."""
    from tests.spike.perf.common import redact_cut

    message = "Received client error (400) ... in account " + "1234" * 3 + " for more information."
    clip = len(message) - len(" for more information.") - 4  # ends 4 digits short of the ID's end
    assert redact_cut(message, clip).endswith("in account <account")
    assert redact_cut(message, 9999).endswith("in account <account-id> for more information.")
    assert redact_cut(ValueError("x" * 10), 5) == "xxxxx"

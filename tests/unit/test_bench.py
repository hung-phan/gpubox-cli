"""gpubox.bench (recommend --benchmark): the load loop the T2s measure REF_IPS with, lifted into product code, and
the sweep around it with the perf prototype's rules (tests/spike/perf/load.py), against a real HTTP server on
loopback (no AWS, no stub). The cost bound, the serving refusal and the plan are Task 2's, below."""

import http.client
import http.server
import json
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import ClassVar

import httpx
import pytest

from gpubox import bench, bench_client, consent, state, targets
from gpubox.card import lines as card_text, view as card_view
from gpubox.card.cost import WAKE_S
from gpubox.config import UserConfig
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, SchemaError, now_ts, read_events, until_terminal, validate_doc
from gpubox.invoke.reply import Reply
from gpubox.invoke.sagemaker import CONTROL, RUNTIME
from gpubox.ledger import Ledger
from gpubox.plan import HASHED, plan_hash
from gpubox.targets.eks import render
from gpubox.targets.eks.plan import lifecycle as deployed_plan
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU, IDLE_TAIL_GPU
from tests.harness.helpers import DEP, HERO, deployed


class _Served(http.server.BaseHTTPRequestHandler):
    """Each POST waits `delay`, counts the calls in flight (the most at once is `peak`) and answers 200, or 503 from
    the `fail_from`th call on. A fresh subclass per test (the `server` fixture) holds the counters."""

    lock: ClassVar[threading.Lock]
    calls = inflight = peak = 0
    delay, fail_from = 0.02, 10**9

    def do_POST(self):
        cls = type(self)
        with cls.lock:
            cls.calls += 1
            n = cls.calls
            cls.inflight += 1
            cls.peak = max(cls.peak, cls.inflight)
        time.sleep(cls.delay)
        with cls.lock:
            cls.inflight -= 1
        self.send_response(503 if n >= cls.fail_from else 200)
        self.send_header("content-length", "0")
        self.end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002  BaseHTTPRequestHandler's own parameter name
        pass


@pytest.fixture
def server():
    handler = type("Handler", (_Served,), {"lock": threading.Lock()})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)  # loopback only (working rules)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with httpx.Client(trust_env=False, timeout=30) as c:
            url = f"http://127.0.0.1:{srv.server_address[1]}/"
            yield handler, lambda: c.post(url).status_code
    finally:
        srv.shutdown()
        srv.server_close()


def _answered(post):
    """A sweep call on the server: OK with a reply's 10 ms, or a ModelError."""
    return lambda: (bench.OK, 10) if post() == 200 else ("ModelError", None)


def test_load_keeps_its_workers_in_flight_and_stops_at_its_call_cap(server):
    """Review focus 2: rounds of 4, 4, then the 2 the cap leaves; never more in flight than workers."""
    h, post = server
    h.delay = 0.2
    results, took = bench.load(post, workers=4, seconds=30, max_calls=10)
    assert results == [200] * 10 and h.calls == 10 and 1 < h.peak <= 4
    assert 0.6 <= took < 30  # three rounds


def test_load_finishes_the_round_it_started_past_its_time(server):
    """Review focus 3: a call longer than the step: one round, finished after the deadline, then no more."""
    h, post = server
    h.delay = 0.3
    results, took = bench.load(post, workers=2, seconds=0.1, max_calls=100)
    assert len(results) == h.calls == 2 and took >= 0.3


def test_load_ends_after_the_round_with_a_stopping_call(server):
    """Review focus 1: calls 5 and 6 (round 3) answer 503, so round 3 is the last."""
    h, post = server
    h.fail_from = 5
    results, _ = bench.load(post, workers=2, seconds=30, max_calls=100, stop=lambda r: r != 200)
    assert h.calls == 6 and sorted(results) == [200] * 4 + [503] * 2


def test_a_call_that_raises_ends_load_with_its_error():
    """bench.run's warm-up is load at 1 in flight: its first failure raises, as gpubox invoke would."""

    def refused():
        raise GpuboxError("invoke", "zero-copies", "the deployment is scaled to zero copies", "run `gpubox start`")

    with pytest.raises(GpuboxError) as e:
        bench.load(refused, workers=1, seconds=30, max_calls=bench.WARMUP)
    assert e.value.code == "zero-copies"


def test_summary_counts_failures_by_code_and_reports_a_percentile_only_from_enough_calls():
    """load.pct's nearest rank and load.summarize's sample sizes: a p50 from 100 answered calls, a p95 from 200."""
    ok = [(bench.OK, ms) for ms in range(1, 201)]  # 200 answered calls of 1 to 200 ms
    failed = [("ModelError", 400), ("timeout", 1500), ("ModelError", None)]  # None: no ms, as before outcome timed it
    # in flight: every call's ms, answered and failed, over the step's time: (20,100 + 1,900 ms) / 2 s
    assert bench.summary(4, ok + failed, 2.0) == {
        "concurrency": 4,
        "calls": 203,
        "ok": 200,
        "failed": {"ModelError": 2, "timeout": 1},
        "seconds": 2.0,
        "rps": 100.0,
        "p50_ms": 100,
        "p95_ms": 190,
        "in_flight": 11.0,
    }
    few = bench.summary(1, ok[:199], 1.0)
    assert (few["p50_ms"], few["p95_ms"]) == (100, None)  # 199 answered: no p95
    assert bench.summary(1, ok[:99], 1.0)["p50_ms"] is None  # 99: no p50 either
    none = bench.summary(1, [("zero-copies", None)], 0.1)
    assert (none["ok"], none["p50_ms"], none["p95_ms"], none["rps"], none["in_flight"]) == (0, None, None, 0.0, 0.0)
    assert bench.summary(1, [], 0.0)["in_flight"] == 0.0
    assert bench.pct([250], 95) == 250


def test_the_sweep_doubles_its_calls_in_flight_and_ends_at_its_first_failed_call(server):
    """1 then 2 make 10 calls each (calls 1-20); at 4 calls 21-24 answer and every call from 25 fails, so the sweep
    ends there and 8 in flight never runs. The loop is closed: the first failure stops the step, but a worker may
    already have sent its next call, so the step holds 1 to 4 failed calls (27 or 28 in all, 2026-11-03)."""
    h, post = server
    h.delay, h.fail_from = 0.01, 25
    steps = bench.sweep(_answered(post), step_s=30, max_calls=10)
    assert [s["concurrency"] for s in steps] == [1, 2, 4]
    assert [(s["calls"], s["ok"], s["failed"]) for s in steps[:2]] == [(10, 10, {}), (10, 10, {})]
    last = steps[2]
    assert last["ok"] == 4 and 1 <= last["failed"]["ModelError"] <= 4 and set(last["failed"]) == {"ModelError"}
    assert last["calls"] == 4 + last["failed"]["ModelError"] and h.calls == 20 + last["calls"]
    assert all(s["rps"] > 0 and s["p50_ms"] is None for s in steps)  # under 100 answered calls each


def test_the_steps_share_one_deadline_so_a_slow_round_shortens_the_next(server):
    """Review focus 3: three steps of 0.5 s share 1.5 s. A 1.0 s call runs step 1 to 1.0 s; step 2 gets the 0.5 s
    left (one round of 2, to 2.0 s); step 4 never starts. Without the shared deadline it would (7 calls)."""
    h, post = server
    h.delay = 1.0  # long steps: -n auto contention is small next to them
    steps = bench.sweep(_answered(post), steps=(1, 2, 4), step_s=0.5, max_calls=100)
    assert [s["concurrency"] for s in steps] == [1, 2] and h.calls == 3


def _raises(exc: BaseException):
    def send():
        raise exc

    return send


def test_a_calls_outcome_is_its_replys_ms_or_its_gpubox_code():
    assert bench.outcome(lambda: Reply(200, b"[]", "application/json", ms=37)) == (bench.OK, 37)

    def slow_failure():
        time.sleep(0.05)
        raise GpuboxError("invoke", "timeout", "c", "f")

    code, ms = bench.outcome(slow_failure)  # a failed call keeps its time, for the step's in_flight
    assert code == "timeout" and 50 <= ms < 5000
    with pytest.raises(ValueError):  # a bug is not a measurement
        bench.outcome(_raises(ValueError("a bug")))


def test_the_longest_run_is_its_starting_time_and_two_of_the_longest_call():
    """MAX_S: the warm-up and the sweep each start calls for their time, then finish the calls in flight."""
    read = CONTROL.retries["total_max_attempts"] * (CONTROL.connect_timeout + CONTROL.read_timeout)  # 3 x 15 s
    call = 2 * read + RUNTIME.connect_timeout + RUNTIME.read_timeout  # ready's read, InvokeEndpoint, recount's read
    assert call <= bench.CALL_MAX_S <= call + 10  # with retry backoff's few seconds
    longest = (len(bench.STEPS) + 1) * bench.STEP_S + 2 * bench.CALL_MAX_S
    assert longest == bench.MAX_S == 435


NOW = datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc)


def test_the_bound_counts_the_idle_tail_and_each_copy_the_load_may_add():
    """R8: the arithmetic alone, on example seconds (a 1200 s tail, a 300 s start), so it stays fixed while
    lifecycle.IDLE_TAIL_* and cost.WAKE_S are tuned: $0.204/h (ml.c6i.xlarge) x (435 s + 1200 s) = $0.0926, rounded
    up to the cent; with max 3 copies, two more each with their start; then ml.p4d.24xlarge's rate.
    What a real deployment gets is in test_cost_of_reads_what_is_deployed_from_this_machine_only."""
    assert bench.usd_up_to(0.204, 1, 1200, 300) == 0.10
    assert bench.usd_up_to(0.204, 3, 1200, 300) == 0.32
    assert bench.usd_up_to(25.2513, 1, 1200, 300) == 11.47


def test_cost_of_reads_what_is_deployed_from_this_machine_only(gpubox_home):
    """No AWS call (the offline tier has no credentials): the ledger, plan.json and the index. Review focus 6."""
    assert bench.cost_of(DEP) is None  # nothing deployed
    deployed(DEP)  # tests.harness.helpers: ml.c6i.xlarge at $0.204/h, 0..1 copies
    cpu_tail = IDLE_TAIL_CPU["to_zero_instances_s"]  # from the source: the figure a CPU deployment really gets
    assert bench.cost_of(DEP) == {
        "instance_type": "ml.c6i.xlarge",
        "max_s": 435,
        # the inputs it read, not the arithmetic (that is test_the_bound_counts...): one copy, the CPU tail and wake
        "usd_up_to": bench.usd_up_to(0.204, 1, cpu_tail, WAKE_S["cpu"]),
        "cost_evidence": "estimate",
        "cost_basis": f"$0.204/h x (at most 435 s of load + the {cpu_tail} s idle tail "
        "its calls restart); instance time only, not SageMaker's per-GB data processing",
    }
    Ledger(state.ledger_path(DEP)).append("setting", key="max_copies", value=3)  # an auto deployment, max 3
    auto = bench.cost_of(DEP)
    assert auto is not None and auto["usd_up_to"] == bench.usd_up_to(0.204, 3, cpu_tail, WAKE_S["cpu"])
    assert "plus 2 more copies target tracking may add" in auto["cost_basis"]
    state.atomic_write_json(state.plan_path(DEP), {**(state.last_plan(DEP) or {}), "price_per_hour": "unknown"})
    unknown = bench.cost_of(DEP)
    assert unknown is not None and (unknown["usd_up_to"], unknown["cost_evidence"]) == (None, "unknown")
    state.update_deployment(DEP, state="deleted")  # gpubox down took it
    assert bench.cost_of(DEP) is None


@pytest.mark.parametrize(
    ("seen", "fix"),
    [
        ({"state": "scaled-to-zero"}, "a benchmark never wakes it: run gpubox start"),
        ({"state": "waking"}, bench.WAIT_FIX),
        ({"state": "deploying"}, bench.WAIT_FIX),  # an apply holds the lock (status.busy_state)
        ({"state": "updating"}, bench.WAIT_FIX),
        ({"state": "not-deployed"}, "deploy it (gpubox deploy)"),
        ({"state": "down-incomplete"}, "gpubox down"),
        ({"state": "failed", "fix": "gpubox logs shows why; run gpubox down, then gpubox deploy"}, "gpubox logs"),
    ],
)
def test_a_deployment_that_isnt_serving_is_refused_with_its_fix(seen, fix):
    e = bench.refusal({"deployment": DEP, **seen}, NOW)
    assert e is not None and (e.cls, e.code, e.exit_code) == ("preflight", "not-serving", 10)
    assert seen["state"] in e.cause and "never wakes" in e.cause and fix in e.fix


def test_a_serving_deployment_is_measured_unless_its_window_ends_inside_the_run():
    """Review focus 1: the warm window's end takes the copy whatever the traffic (MinCapacity and MaxCapacity 0)."""
    serving = {"deployment": DEP, "state": "serving"}
    assert bench.refusal({**serving, "warm_until": None}, NOW) is None  # no window (wake = "traffic", idle off)
    assert bench.refusal({**serving, "warm_until": now_ts(NOW + timedelta(seconds=bench.MAX_S + 60))}, NOW) is None
    e = bench.refusal({**serving, "warm_until": now_ts(NOW + timedelta(seconds=bench.MAX_S - 60))}, NOW)
    assert e is not None and (e.code, e.fix) == ("not-serving", bench.WINDOW_FIX) and "warm window" in e.cause


def test_an_idle_tails_release_inside_the_run_is_refused_too():
    """The idle_from release takes the copy to zero mid-run; on wake = "traffic" the refused calls would wake one."""
    serving = {"deployment": DEP, "state": "serving"}
    assert bench.refusal({**serving, "idle_from": now_ts(NOW + timedelta(seconds=bench.MAX_S + 60))}, NOW) is None
    e = bench.refusal({**serving, "idle_from": now_ts(NOW + timedelta(seconds=bench.MAX_S - 60))}, NOW)
    assert e is not None and (e.code, e.fix) == ("not-serving", bench.RELEASE_FIX) and "idle tail" in e.cause


def _plan(home) -> dict:
    """A benchmark plan of what tests.harness.helpers.deployed left, made as the CLI's gate makes it (targets.make_plan from
    what is deployed, no AWS call), with the [aws] config UserConfig.load reads."""
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\nstack = "gpubox"\n')
    return targets.make_plan("benchmark", targets.config_for("benchmark", DEP), UserConfig.load(), region="us-east-1")


def test_a_benchmark_plan_changes_nothing_and_its_hash_binds_what_its_card_shows(gpubox_home):
    """R1, review focus 4: no request; the hashed block holds what it runs on, the caps and the bound. A fresh render
    of the same files is the same plan (targets.rerender, as gpubox approve, gpubox ui and _approved render it), a
    sixth gated command's record passes check_record, and another max copies is another plan (plan-changed)."""
    deployed(DEP)
    doc = _plan(gpubox_home)
    assert (doc["command"], doc["requests"], doc["resources"]) == ("benchmark", [], [])
    caps = {"warmup": 20, "steps": [1, 2, 4, 8], "step_s": 15.0, "max_calls": 300}
    assert doc["benchmark"] == {
        **(bench.cost_of(DEP) or {}),
        "model": HERO,
        "revision": "f" * 40,
        "engine": "ray",
        "copies": [0, 1],
        **caps,
        "llm_route": None,
    }  # no contract: ray
    assert "benchmark" in HASHED
    assert plan_hash({**doc, "benchmark": {**doc["benchmark"], "max_calls": 301}}) != doc["plan_hash"]
    rec = consent.write_pending(doc)
    assert consent.PendingPlan(DEP, doc["plan_hash"]).check_record(rec) is None
    assert targets.rerender(rec)["plan_hash"] == doc["plan_hash"]
    Ledger(state.ledger_path(DEP)).append("setting", key="max_copies", value=3)
    assert _plan(gpubox_home)["plan_hash"] != doc["plan_hash"]


def test_a_benchmark_of_a_taken_down_deployment_is_not_deployed(gpubox_home):
    deployed(DEP)
    state.update_deployment(DEP, state="deleted")
    with pytest.raises(GpuboxError) as e:
        _plan(gpubox_home)
    assert e.value.code == "not-deployed"


def test_a_benchmarks_card_shows_what_it_runs_on_its_caps_and_its_bound(gpubox_home):
    """The card both approving surfaces print (card_view.card_lines, ConsentView.card): the benchmark note, the idle
    tail counted from the benchmark's end, the smoke request every call sends, no wake line, and the bound again in the
    recap right above the prompt."""
    deployed(DEP)
    doc = _plan(gpubox_home)
    lines, recap = card_view.card_lines(doc, state.last_plan(DEP), state.last_deploy(DEP))
    note = card_text.bench_line(doc)
    # the bound as the card prints it: one copy at the CPU tail and wake the product carries (bench.usd_up_to)
    bound = f"${bench.usd_up_to(0.204, 1, IDLE_TAIL_CPU['to_zero_instances_s'], WAKE_S['cpu']):.2f}"
    assert note is not None and any(note in x for x in lines), lines
    assert note.startswith(
        "benchmark: ray on ml.c6i.xlarge as deployed (0..1 copies), only while it serves; up to 20 warm-up calls, "
        "then 1, 2, 4, 8 calls in flight, 15 s or 300 calls each, at most 435 s of load; it creates, changes and "
        f"deletes no AWS resource and never wakes a copy; it can cost up to about {bound} [estimate: $0.204/h x"
    )
    text = "\n".join(lines)
    assert f"gpubox recommend --benchmark {DEP}" in text and "after the benchmark is done" in text
    assert "smoke request:" in text and "wake:" not in text
    want = f"ml.c6i.xlarge at $0.204/h, up to about {bound} (estimate); 0 deletes; plan {doc['plan_hash'][:12]}"
    assert recap.endswith(want), recap
    assert card_text.bench_line({**doc, "command": "stop"}) is None


STEP = {
    "concurrency": 1,
    "calls": 3,
    "ok": 2,
    "failed": {"ModelError": 1},
    "seconds": 15.0,
    "rps": 0.13,
    "p50_ms": None,
    "p95_ms": None,
}
RUN = {
    "at": "2026-10-19T12:00:00.000Z",
    "engine": "ray",
    "copies": 1,
    "evidence": "measured",
    "basis": "b",
    "steps": [STEP],
}


def test_the_last_run_is_shown_only_while_what_it_ran_on_is_deployed(gpubox_home):
    """R9, review focus 8: benchmark.json holds what the run ran on (save, as bench.run writes it); last_run drops a
    run of another type, engine or copies' bounds (not shown stale) and a file it can't read."""
    deployed(DEP)
    assert bench.last_run(DEP) is None  # no run yet
    bench.save(DEP, bench.as_deployed(DEP), RUN)
    assert bench.last_run(DEP) == RUN and tuple(RUN) == bench.MEASURED
    Ledger(state.ledger_path(DEP)).append("setting", key="max_copies", value=3)  # an idle verb or a redeploy since
    assert bench.last_run(DEP) is None
    state.benchmark_path(DEP).write_text("{not json")
    assert bench.last_run(DEP) is None


def test_what_a_run_saves_is_what_last_run_compares(gpubox_home):
    """The plan's block holds every ON key, and run's own `on` (ran_on) equals as_deployed, so a real run is shown."""
    deployed(DEP)
    block = _plan(gpubox_home)["benchmark"]
    assert set(bench.ON) <= set(block)
    assert bench.ran_on(block) == bench.as_deployed(DEP)
    bench.save(DEP, bench.ran_on(block), RUN)
    assert bench.last_run(DEP) == RUN


def test_a_run_of_another_model_or_revision_is_hidden(gpubox_home):
    """Same engine and type, another model or revision deployed since: the old numbers are not this deployment's."""
    deployed(DEP)
    bench.save(DEP, bench.as_deployed(DEP), RUN)
    plan = state.last_plan(DEP) or {}
    for field in ("model", "revision"):
        state.atomic_write_json(state.plan_path(DEP), {**plan, field: "other/" + field})
        assert bench.last_run(DEP) is None, field
        state.atomic_write_json(state.plan_path(DEP), plan)
        assert bench.last_run(DEP) == RUN


def test_a_linked_or_oversized_run_file_is_ignored(gpubox_home, tmp_path):
    """M9: benchmark.json is read through no link, as a regular file, capped; plain recommend never crashes or hangs."""
    deployed(DEP)
    bench.save(DEP, bench.as_deployed(DEP), RUN)
    real = tmp_path / "real.json"
    state.benchmark_path(DEP).rename(real)
    state.benchmark_path(DEP).symlink_to(real)
    assert bench.last_run(DEP) is None
    state.benchmark_path(DEP).unlink()
    state.benchmark_path(DEP).write_text(" " * (1 << 21))
    assert bench.last_run(DEP) is None


def test_a_follow_ends_at_the_benchmark_phase(gpubox_home):
    """gpubox events --follow (until_terminal) ends when the approved run's phase ends; its detail passes the phase
    schema (the emitter validates every event it writes)."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "benchmark"})
    em.emit("benchmark", "started", {})
    em.emit("benchmark", "succeeded", {"copies": 1})
    check = until_terminal()
    assert [check(e) for e in read_events(state.events_path(DEP))] == [False, False, True]


def test_a_runs_lines_label_every_measured_number():
    """Review focus 7: a percentile from too few answered calls is n/a. gpubox approve prints these lines after the
    run (lifecycle._done), and plain recommend under its bound (Task 4)."""
    step = {
        "concurrency": 1,
        "calls": 300,
        "ok": 300,
        "failed": {},
        "seconds": 15.1,
        "rps": 19.87,
        "p50_ms": 48,
        "p95_ms": 61,
    }
    # a run from before in_flight has none (step, none); a newer one prints it (worse)
    worse = {
        **step,
        "concurrency": 2,
        "calls": 150,
        "ok": 148,
        "failed": {"ModelError": 2},
        "rps": 9.8,
        "p95_ms": None,
        "in_flight": 1.9,
    }
    none = {
        **step,
        "concurrency": 4,
        "calls": 40,
        "ok": 0,
        "failed": {"timeout": 40},
        "rps": 0.0,
        "p50_ms": None,
        "p95_ms": None,
    }
    b = {**RUN, "instance_type": "ml.c6i.xlarge", "engine": "tei", "basis": "closed loop", "steps": [step, worse, none]}
    assert bench.run_lines(b) == [
        "measured on ml.c6i.xlarge as deployed (tei, 1 copy) at 2026-10-19T12:00:00.000Z [measured: closed loop]:",
        "  concurrency 1: 19.87 req/s, p50 48 ms, p95 61 ms (300 of 300 calls answered in 15.1 s)",
        (
            "  concurrency 2: 9.8 req/s, p50 48 ms, p95 n/a (148 of 150 calls answered in 15.1 s, 1.9 in flight; "
            "failed: ModelError x2)"
        ),
        "  concurrency 4: 0.0 req/s, no call answered (0 of 40 calls answered in 15.1 s; failed: timeout x40)",
    ]


def test_a_benchmark_plan_whose_smoke_has_no_body_is_refused_before_any_call(gpubox_home):
    """N2: the smoke request carrying only its summary is refused in _approved, before the operator assume (no
    credentials here, so reaching it would say no-credentials) and so before any describe or call."""
    from gpubox.consent import Approval
    from gpubox.targets.sagemaker.aws import approve_operator
    from gpubox.targets.sagemaker.target import SageMakerTarget

    deployed(DEP)
    doc = targets.make_plan(
        "benchmark", SageMakerTarget().config_for("benchmark", DEP), UserConfig.load(), region="us-east-1"
    )
    del doc["smoke"]["body_base64"]
    doc["plan_hash"] = plan_hash(doc)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        approve_operator(doc, Approval(DEP, doc["plan_hash"], "fixture", "t"), em)
    assert (e.value.code, "no body" in e.value.cause) == ("plan-changed", True)


COST = {
    "instance_type": "ml.c6i.xlarge",
    "max_s": 435,
    "usd_up_to": 0.12,
    "cost_evidence": "estimate",
    "cost_basis": "b",
}


def test_the_recommend_document_takes_a_benchmark_and_refuses_half_of_one():
    base = {"v": 1, "deployment": DEP, "goal": "balanced", "rows": []}
    measured = {**COST, **RUN}
    validate_doc("recommend", {**base, "benchmark": COST})
    validate_doc("recommend", {**base, "benchmark": measured})
    validate_doc("recommend", {**base, "benchmark": {**COST, "usd_up_to": None, "cost_evidence": "unknown"}})
    for broken in (
        {**COST, "steps": [STEP]},  # steps without when and on what they ran (dependentRequired)
        {**measured, "evidence": "estimate"},  # a run is labelled measured
        {**measured, "at": "yesterday"},  # when it ran is gpubox's timestamp
        {**measured, "steps": [{**STEP, "failed": {"ModelError": 0}}]},  # a failed code counts at least one call
    ):
        with pytest.raises(SchemaError):
            validate_doc("recommend", {**base, "benchmark": broken})


def test_an_idle_release_long_past_is_no_release_at_apply_time():
    """Carried from Task 3's re-review: bench.run reads idle_from as status does (status.hold_state), so a leftover
    action that fired long ago on a serving copy doesn't refuse every benchmark."""

    def at(when):
        return {"Schedule": f"at({when.strftime('%Y-%m-%dT%H:%M:%S')})"}

    soon, long_ago = NOW + timedelta(seconds=60), NOW - timedelta(days=30)
    assert bench.idle_release(at(soon), NOW) == now_ts(soon)
    assert bench.idle_release(at(long_ago), NOW) is None
    assert bench.idle_release(None, NOW) is None
    seen = {"deployment": DEP, "state": "serving", "idle_from": bench.idle_release(at(long_ago), NOW)}
    assert bench.refusal(seen, NOW) is None


def test_a_packed_instance_prices_one_instance_not_its_copies(gpubox_home):
    gpu_tail = IDLE_TAIL_GPU["to_zero_instances_s"]  # ml.p4d.24xlarge's, from the source
    # at one instance the bound counts no start, whatever the wake takes: the count is instances, never copies
    assert bench.usd_up_to(25.2513, 1, gpu_tail, WAKE_S["gpu"]) == bench.usd_up_to(25.2513, 1, gpu_tail, 0)
    deployed(DEP)
    ledger = Ledger(state.ledger_path(DEP))
    ledger.append("setting", key="max_copies", value=8)
    ledger.append("setting", key="per_instance", value=8)
    packed = bench.cost_of(DEP)
    one = bench.usd_up_to(0.204, 1, IDLE_TAIL_CPU["to_zero_instances_s"], WAKE_S["cpu"])  # the one instance it is on
    assert packed is not None and packed["usd_up_to"] == one and "more" not in packed["cost_basis"]
    ledger.append("setting", key="max_copies", value=24)
    three = bench.cost_of(DEP)
    assert three is not None and "plus 2 more instances target tracking may add" in three["cost_basis"]
    ledger.append("setting", key="max_copies", value=16)
    two = bench.cost_of(DEP)
    assert two is not None and "plus 1 more instance target tracking" in two["cost_basis"]


# ---- a generative LLM's streamed load (plan 2026-11-01 Task 1), over HTTP as EKS sends it ----------------------------


class _Chat(http.server.BaseHTTPRequestHandler):
    """An OpenAI-shaped chat server on loopback: a POST streams `tokens` one-token deltas, then a usage event and
    [DONE] (vLLM's shape with stream_options include_usage); `status` answers before any event instead, and `broken`
    ends with an error event. It keeps each request's prompt. A fresh subclass per test (the `chat` fixture)."""

    lock: ClassVar[threading.Lock]
    prompts: ClassVar[list]
    tokens, status, broken, garbage, delay, fail_from = bench.MAX_TOKENS, 200, False, False, 0.0, 10**9
    calls = 0
    apps: ClassVar[dict | None] = None  # the head's Serve API's applications, for bench_client.watch

    def do_GET(self):
        body = json.dumps({"applications": type(self).apps}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        cls = type(self)
        doc = json.loads(self.rfile.read(int(self.headers["content-length"])))
        time.sleep(cls.delay)
        with cls.lock:
            cls.calls += 1
            failing = cls.calls >= cls.fail_from
        if self.path != "/v1/chat/completions":  # the smoke route: a whole JSON reply
            self.send_response(503 if failing else cls.status)
            self.send_header("content-length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        with cls.lock:
            cls.prompts.append(doc)
        if cls.status != 200:
            self.send_response(cls.status)
            self.send_header("content-length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()  # HTTP/1.0: the stream ends when the connection closes

        def event(d) -> None:
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")

        event({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
        if cls.garbage:
            self.wfile.write(b"data: not json\n\n")
            return
        for _ in range(cls.tokens):
            event({"choices": [{"index": 0, "delta": {"content": " a"}}]})
        if cls.broken:
            event({"error": {"message": "engine died", "code": 500}})
            return
        event({"choices": [], "usage": {"prompt_tokens": 520, "completion_tokens": cls.tokens}})
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format: str, *args) -> None:  # noqa: A002  BaseHTTPRequestHandler's own parameter name
        pass


@pytest.fixture
def chat():
    handler = type("Handler", (_Chat,), {"lock": threading.Lock(), "prompts": []})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)  # loopback only (working rules)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield handler, srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def rs(tmp_path) -> dict:
    """A real rendered RayService (tests.unit.test_eks_idle's deploy)."""
    from tests.unit.test_eks_idle import CFG, IMAGE, built

    found = render.manifests(CFG, image=IMAGE, bundle=built(tmp_path), env={}, fetch=None)
    return next(m for m in found if m["kind"] == "RayService")


def _client(port: int, rs: dict, *, models: list[str] | None = None, **caps) -> dict:
    """bench_client's argument as client_pod writes it, aimed at the loopback server instead of the Serve service."""
    from tests.unit.test_eks_idle import CFG

    b = {**bench.caps(models is not None), "llm_route": "/v1/chat/completions" if models is not None else None, **caps}
    smoke = {"body_base64": "e30=", "custom_attributes": "route=/predict"}
    pod = bench.client_pod(CFG.deployment, "ns", rs, smoke, b, models)
    return {**json.loads(pod["spec"]["containers"][0]["command"][-1]), "host": "127.0.0.1", "port": port}


def _call(port: int, cfg: dict) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        return bench_client.call(conn, cfg)
    finally:
        conn.close()


def test_an_llm_call_streams_a_salted_fixed_length_completion_and_times_its_tokens(chat, rs):
    h, port = chat
    cfg = _client(port, rs, models=["app-x"])
    rec = _call(port, cfg)
    assert (rec["code"], rec["tokens"]) == (bench.OK, bench.MAX_TOKENS) and 0 <= rec["ttft"] <= rec["last"] <= rec[
        "ms"
    ] + 1
    code, ms, ttft, itl, tokens, gap = bench.call_result(rec, True)
    assert (code, tokens, ms) == (bench.OK, bench.MAX_TOKENS, rec["ms"]) and 0 <= ttft <= ms and itl >= 0
    # The gap is a real pause between two pieces of text, so it is at most the whole decode and at least nothing.
    assert rec["gap_p95"] == gap and 0 <= gap <= rec["last"] - rec["ttft"] + 1
    _call(port, cfg)
    a, b = h.prompts
    assert (a["model"], a["max_tokens"], a["ignore_eos"], a["stream"], a["stream_options"]) == (
        "app-x",
        256,
        True,
        True,
        {"include_usage": True},
    )
    first, second = a["messages"][0]["content"], b["messages"][0]["content"]
    assert first != second and first.split(" ", 1)[1] == second.split(" ", 1)[1] == bench.PROMPT  # salted first
    assert 450 <= len(bench.PROMPT.split()) <= 512
    assert "model" not in json.loads(bench.llm_request([]))


@pytest.mark.parametrize(
    ("setting", "code"),
    [
        ({"tokens": 10}, "short-output"),
        ({"broken": True}, "stream-error"),
        ({"garbage": True}, "stream-broken"),
        ({"status": 400}, "ModelError"),
    ],
)
def test_a_short_broken_or_refused_llm_reply_is_a_failed_call_with_its_code(chat, rs, setting, code):
    h, port = chat
    for k, v in setting.items():
        setattr(h, k, v)
    got = bench.call_result(_call(port, _client(port, rs, models=["app-x"])), True)
    assert got[0] == code, got


def test_the_smoke_request_goes_whole_when_the_contract_isnt_an_llms(chat, rs):
    h, port = chat
    cfg = _client(port, rs)
    assert cfg["path"] == "/predict" and cfg["llm"] is None
    assert bench.call_result(_call(port, cfg), False)[0] == bench.OK and h.prompts == []
    h.status = 503
    assert bench.call_result(_call(port, cfg), False)[0] == "ModelError"


def test_a_call_to_nothing_or_too_slow_fails_with_its_code(chat, rs):
    h, port = chat
    with socket.socket() as s:  # a loopback port nothing listens on
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    assert bench.call_result(_call(closed, _client(closed, rs)), False)[0] == "unreachable"
    h.status, h.delay = 200, 1.0
    cfg = {**_client(port, rs), "path": "/slow"}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.2)
    try:
        assert bench_client.call(conn, cfg)["code"] == "timeout"
    finally:
        conn.close()


def test_an_llm_sweep_reports_tokens_per_second_ttft_and_itl_per_step(chat, rs, capfd):
    _h, port = chat
    cfg = _client(port, rs, models=["app-x"], warmup=2, steps=[1, 2], step_s=0.3, max_calls=6)
    assert bench_client.main([json.dumps(cfg)]) == 0
    steps = bench.in_cluster("a line the image printed\n[]\n" + capfd.readouterr().out, llm=True)
    assert [s["concurrency"] for s in steps] == [1, 2] and all(s["ok"] == s["calls"] > 0 for s in steps)
    assert all(s["tokens_per_s"] > 0 and s["ttft_p50_ms"] is None and s["itl_p50_ms"] is None for s in steps)
    validate_doc(
        "recommend",
        {"v": 1, "deployment": DEP, "goal": "balanced", "rows": [], "benchmark": {**COST, **RUN, "steps": steps}},
    )


def test_each_in_cluster_step_runs_its_own_step_s_whatever_the_one_before_drained(chat, rs, capfd):
    """Spike 2026-11-10: one deadline for every step let a step's drain cut the next ones short. A 1 s call against
    0.4 s steps drains 0.6 s each; under one 1.2 s deadline the third step never started."""
    h, port = chat
    h.delay = 1.0
    cfg = _client(port, rs, warmup=1, steps=[1, 2, 3], step_s=0.4, max_calls=10)
    assert bench_client.main([json.dumps(cfg)]) == 0
    took = [d for line in capfd.readouterr().out.splitlines() if "took" in (d := json.loads(line))]
    assert [d["step"] for d in took] == [1, 2, 3] and all(d["took"] >= 1.0 for d in took), took


def test_the_in_cluster_sweep_ends_at_its_first_failed_call_and_a_failed_warm_up_raises(chat, rs, capfd):
    h, port = chat
    h.fail_from = 4  # the 4th call on answers 503: in the sweep's first step, after 2 warm-up calls
    cfg = _client(port, rs, warmup=2, steps=[1, 2], step_s=5, max_calls=10)
    assert bench_client.main([json.dumps(cfg)]) == 0
    steps = bench.in_cluster(capfd.readouterr().out, llm=False)
    assert len(steps) == 1 and (steps[0]["ok"], steps[0]["failed"]) == (1, {"ModelError": 1}), steps
    h.fail_from = 0
    assert bench_client.main([json.dumps(cfg)]) == 1
    with pytest.raises(GpuboxError) as e:
        bench.in_cluster(capfd.readouterr().out, llm=False)
    assert e.value.code == "ModelError"
    with pytest.raises(GpuboxError) as e:
        bench.in_cluster(json.dumps({"warmup": {"code": "timeout", "ms": 70000}}), llm=False)
    assert e.value.code == "timeout"
    with pytest.raises(GpuboxError) as e:
        bench.in_cluster(json.dumps({"step": 1, "ms": 3}), llm=False)
    assert e.value.code == "benchmark-broken"


def test_an_llm_steps_percentiles_need_as_many_answered_calls_as_its_request_latencys():
    ok = [(bench.OK, 1000 + i, 100 + i, 10.0 + i / 10, 256) for i in range(bench.MIN_P50)]
    got = bench.summary(1, [*ok, ("short-output", None)], 10.0, llm=True)
    assert (got["tokens_per_s"], got["failed"]) == (2560.0, {"short-output": 1})
    assert (got["ttft_p50_ms"], got["ttft_p95_ms"], got["itl_p50_ms"], got["p50_ms"]) == (149, None, 14.9, 1049)
    many = bench.summary(4, ok * 2, 10.0, llm=True)
    assert many["ttft_p95_ms"] == 194 and many["p95_ms"] == 1094
    none = bench.summary(1, [("timeout", None)], 0.0, llm=True)
    assert (none["tokens_per_s"], none["ttft_p50_ms"]) == (0.0, None)
    assert "tokens_per_s" not in bench.summary(1, ok, 10.0)


def test_an_llm_runs_lines_label_its_token_numbers():
    step = {
        "concurrency": 1,
        "calls": 100,
        "ok": 100,
        "failed": {},
        "seconds": 290.0,
        "rps": 0.34,
        "p50_ms": 2900,
        "p95_ms": None,
        "tokens_per_s": 88.3,
        "ttft_p50_ms": 41,
        "ttft_p95_ms": None,
        "itl_p50_ms": 11.2,
        "itl_gap_p95_ms": 48.6,
    }
    b = {**RUN, "instance_type": "ml.g6.xlarge", "engine": "vllm", "basis": "closed loop", "steps": [step]}
    assert bench.run_lines(b)[1] == (
        "  concurrency 1: 0.34 req/s, 88.3 output tok/s, TTFT p50 41 ms, TTFT p95 n/a, ITL p50 11.2 ms, gap p95 "
        "48.6 ms, request p50 2900 ms, p95 n/a (100 of 100 calls answered in 290.0 s)"
    )
    # An older run has no gap at all, and its line says nothing about one rather than printing n/a.
    old = {k: v for k, v in step.items() if k != "itl_gap_p95_ms"}
    assert "gap" not in bench.run_lines({**b, "steps": [old]})[1]


def test_an_llms_caps_are_wider_and_longer_and_its_contract_names_its_route():
    from gpubox.contracts import catalog

    assert bench.caps(False) == {
        "warmup": 20,
        "steps": [1, 2, 4, 8],
        "step_s": 15.0,
        "max_calls": 300,
        "max_s": bench.MAX_S,
    }
    llm = bench.caps(True)
    assert (llm["steps"], llm["max_s"]) == ([1, 4, 16, 64], 5 * bench.LLM_STEP_S + 2 * bench.CALL_MAX_S)
    load = catalog.load()
    assert bench.llm_route(load.contract("chat", "vllm", deployment=DEP)) == "/v1/chat/completions"
    assert bench.llm_route(load.contract("completion", "vllm", deployment=DEP)) is None
    assert bench.llm_route(load.contract("embeddings", "tei", deployment=DEP)) is None
    said = bench.basis({**llm, "llm_route": "/v1/chat/completions"}, "InvokeEndpoint", "the network")
    assert "256 output tokens (ignore_eos)" in said and "1, 4, 16, 64 calls in flight" in said


# ---- EKS (plan 2026-11-01 Task 2): the plan from this machine's files, no kubectl call --------------------------


def _eks(tmp_path, contract: dict | None = None):
    from gpubox.ledger import HEADER_TARGET_FIELDS
    from tests.unit.test_eks_idle import DEP as EDEP, deployed as eks_deployed

    eks_deployed(tmp_path)
    state.update_deployment(EDEP, target="eks", state="serving")
    if contract is not None:
        state.atomic_write_json(state.plan_path(EDEP), {**(state.last_plan(EDEP) or {}), "contract": contract})
    doc = targets.make_plan("benchmark", targets.config_for("benchmark", EDEP), UserConfig.load(), region=None)
    assert {k: doc[k] for k in HEADER_TARGET_FIELDS["eks"]} == {k: doc[k] for k in HEADER_TARGET_FIELDS["eks"]}
    return EDEP, doc


def test_an_eks_benchmark_plan_bills_only_the_deployments_own_time_and_changes_nothing(gpubox_home, tmp_path):
    dep, doc = _eks(tmp_path)
    assert (doc["target"], doc["command"], doc["context"]) == ("eks", "benchmark", "ctx")
    (req,) = doc["requests"]  # the client pod, and nothing else
    pod, name = req["request"], f"gpubox-{dep}-bench"
    assert (req["kind"], req["name"], req["action"], doc["resources"]) == (
        "pod",
        name,
        "create",
        [{"kind": "pod", "name": name, "action": "create"}],
    )
    rs = deployed_plan.deployed_request(state.last_plan(dep) or {}) or {}
    head = rs["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    spec, (c,) = pod["spec"], pod["spec"]["containers"]
    assert (c["image"], spec["nodeSelector"], spec.get("tolerations")) == (
        head["containers"][0]["image"],
        head["nodeSelector"],
        head.get("tolerations"),
    )  # the head's image and placement
    assert (spec["restartPolicy"], spec["automountServiceAccountToken"], "ports" in c, "limits" in c["resources"]) == (
        "Never",
        False,
        False,
        True,
    )
    assert render.GPU not in json.dumps(c["resources"]) and spec["activeDeadlineSeconds"] == 435 + bench.POD_START_S
    assert c["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    labels = pod["metadata"]["labels"]
    assert labels["gpubox/benchmark"] == dep and "gpubox/deployment" not in labels  # status reads those as Ray's pods
    assert pod["metadata"]["annotations"] == {"karpenter.sh/do-not-disrupt": "true"}  # no consolidation mid-run
    cfg = json.loads(c["command"][-1])
    assert (cfg["host"], cfg["port"], cfg["llm"], cfg["steps"]) == (f"gpubox-{dep}-serve-svc", 8000, None, [1, 2, 4, 8])
    assert c["command"][:3] == ["python", "-I", "-c"] and "import gpubox" not in c["command"][3]
    b = doc["benchmark"]
    assert (b["engine"], b["copies"], b["llm_route"], b["usd_up_to"], b["max_s"]) == ("ray", [0, 1], None, None, 435)
    assert b["instance_type"] == "its node pool's node" and b == {**b, **bench.as_deployed(dep)}
    note = card_text.bench_line(doc) or ""
    assert "1, 2, 4, 8 calls in flight, 15 s or 300 calls each, at most 435 s of load" in note
    assert "one short-lived pod in the namespace" in note and "deletes it at the end" in note
    assert "an unknown amount [unknown: it bills only the deployment's own running time: its workers' nodes" in note
    rec = consent.write_pending(doc)
    assert targets.rerender(rec)["plan_hash"] == doc["plan_hash"]  # as gpubox approve renders it again


def test_an_eks_llms_plan_streams_its_chat_route_on_the_wider_steps(gpubox_home, tmp_path):
    from gpubox.contracts import catalog
    from tests.unit.test_eks_idle import DEP as EDEP

    chat = catalog.load().contract("chat", "vllm", deployment=EDEP, models=(EDEP,)).to_dict()
    _dep, doc = _eks(tmp_path, chat)
    assert (doc["benchmark"]["llm_route"], doc["benchmark"]["steps"]) == ("/v1/chat/completions", [1, 4, 16, 64])
    note = card_text.bench_line(doc) or ""
    assert "then 1, 4, 16, 64 calls in flight, each a streamed chat completion of 256 output tokens" in note
    llm = json.loads(doc["requests"][0]["request"]["spec"]["containers"][0]["command"][-1])["llm"]
    assert llm["messages"][0]["content"] == f" {bench.PROMPT}" and llm["max_tokens"] == bench.MAX_TOKENS  # unsalted


def test_a_stopped_eks_deployment_isnt_benchmarked(gpubox_home, tmp_path):
    from tests.unit.test_eks_idle import DEP as EDEP

    _eks(tmp_path)
    state.update_deployment(EDEP, state="stopped")
    stop = {k: v for k, v in (state.last_plan(EDEP) or {}).items() if k != "requests"}  # a stop's plan.json
    state.atomic_write_json(state.plan_path(EDEP), stop)
    assert bench.eks_deployed(EDEP)[:2] == ("its node pool's node", [0, 1])
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("benchmark", targets.config_for("benchmark", EDEP), UserConfig.load(), region=None)
    assert e.value.code == "not-serving"


# ---- the ingress ratio's benchmark (human 2026-11-10): wide steps from several client processes -----------------


def test_an_eks_llms_sweep_widens_with_its_copies_up_to_where_the_ingress_limits():
    one = bench.caps(True)
    assert bench.caps(True, 1) == one and "worker_calls" not in one and bench.caps(False, 40) == bench.caps(False)
    wide = bench.caps(True, 40)  # the spike's 40 copies: up to 64 a copy, doubling past 64
    assert (wide["steps"], wide["worker_calls"]) == ([1, 4, 16, 64, 128, 256, 512, 1024, 2048], bench.WORKER_CALLS)
    assert wide["max_s"] == 10 * bench.LLM_STEP_S + 7 * bench.CALL_MAX_S  # a drain's allowance for each wide step
    assert (bench.caps(True, 2)["steps"][-1], bench.caps(True, 64)["steps"][-1]) == (128, 4096)
    assert [bench.client_processes(c["steps"]) for c in (one, wide, bench.caps(True, 64))] == [1, 8, 16]
    said = bench.basis({**wide, "llm_route": "/v1/chat/completions"}, "the Serve service", "in a pod")
    assert (
        "64, 128, 256, 512, 1024, 2048 calls in flight" in said
        and "300 calls each (at least 16 a call in flight)" in said
    )
    assert bench.wide_calls(one) == ""


def test_a_wide_client_pod_has_a_cpu_a_process_and_reads_no_serve_api_for_a_ray_app(rs):
    from tests.unit.test_eks_idle import CFG

    b = {**bench.caps(True, 40), "llm_route": "/v1/chat/completions"}
    (c,) = bench.client_pod(CFG.deployment, "ns", rs, {}, b, ["app-x"])["spec"]["containers"]
    assert c["resources"] == {"requests": {"cpu": "8", "memory": "8Gi"}, "limits": {"memory": "8Gi"}}
    cfg = json.loads(c["command"][-1])
    assert (cfg["procs"], cfg["worker_calls"], cfg["serve_api"], cfg["ingress_max"]) == (8, 16, None, None)
    (small,) = bench.client_pod(CFG.deployment, "ns", rs, {}, {**bench.caps(True), "llm_route": None}, None)["spec"][
        "containers"
    ]
    assert small["resources"]["requests"] == {"cpu": "2", "memory": "2Gi"}  # as before: one process


# the loopback server's thread is this process's; the pod forks from one thread (its warm-up's threads ended)
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_several_client_processes_share_each_step_and_read_the_ingress_replicas(chat, rs, capfd):
    """Two processes (forked after the warm-up) split each step's calls in flight and its calls cap, start and end it
    together, and process 0 reads the most OpenAiIngress replicas RUNNING from the head's Serve API."""
    h, port = chat
    h.apps = {
        "llm": {
            "deployments": {
                "OpenAiIngress": {"replicas": [{"state": "RUNNING"}, {"state": "RUNNING"}, {"state": "STARTING"}]},
                "LLMServer:app-x": {"replicas": [{"state": "RUNNING"}] * 3},
            }
        }
    }
    cfg = {
        **_client(port, rs, models=["app-x"], warmup=1, steps=[1, 3], step_s=5, max_calls=4),
        "procs": 2,
        "worker_calls": 2,
        "serve_api": f"http://127.0.0.1:{port}/api/serve/applications/",
        "ingress_max": 2,
    }
    assert bench_client.main([json.dumps(cfg)]) == 0
    steps = bench.in_cluster(capfd.readouterr().out, llm=True)
    # step 1: one call in flight on process 0, 4 calls; step 3: 2 + 1 in flight, max(4, 3 x 2) = 6 calls as 4 + 2
    assert [(s["concurrency"], s["calls"], s["ok"]) for s in steps] == [(1, 4, 4), (3, 6, 6)]
    assert all((s["ingress_replicas"], s["ingress_max"]) == (2, 2) for s in steps)
    validate_doc(
        "recommend",
        {"v": 1, "deployment": DEP, "goal": "balanced", "rows": [], "benchmark": {**COST, **RUN, "steps": steps}},
    )
    h.apps = None  # an unreadable Serve API: the step's ingress is unknown, not 0
    assert bench_client.main([json.dumps({**cfg, "steps": [1]})]) == 0
    (step,) = bench.in_cluster(capfd.readouterr().out, llm=True)
    assert (step["ingress_replicas"], step["ingress_max"]) == (None, 2)


def test_recommend_shows_each_steps_ingress_replicas_and_when_they_are_at_their_max():
    step = {
        "concurrency": 2048,
        "calls": 9000,
        "ok": 9000,
        "failed": {},
        "seconds": 70.0,
        "rps": 128.6,
        "p50_ms": 8900,
        "p95_ms": 10300,
        "tokens_per_s": 44489.5,
        "ttft_p50_ms": 476,
        "ttft_p95_ms": 853,
        "itl_p50_ms": 32.3,
        "ingress_replicas": 5,
        "ingress_max": 5,
    }
    b = {**RUN, "instance_type": "p4d.24xlarge", "engine": "vllm", "basis": "closed loop"}
    lines = bench.run_lines({**b, "steps": [step, {**step, "ingress_replicas": 3}, {**step, "ingress_replicas": None}]})
    assert lines[1].endswith("(9000 of 9000 calls answered in 70.0 s, ingress 5 of 5 replicas (at its max))")
    assert lines[2].endswith(", ingress 3 of 5 replicas)") and lines[3].endswith(", ingress n/a)")

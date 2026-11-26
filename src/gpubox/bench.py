"""`gpubox recommend --benchmark` (product-decisions, "AWS Inference Recommender as an opt-in benchmark"; plan
2026-10-19-recommend-benchmark): gpubox's own client-side load against the user's deployment as deployed. The load
is the closed-loop method the T2s measure engine_env.REF_IPS with (tests/harness/engines_local.inputs_per_second runs
`load`): `workers` calls kept in flight, each worker sending its next call when its last one ends. The statistics are
the perf spikes' prototype's (tests/spike/perf/load.py: pct, summarize's sample sizes, sweep's warm-up)."""

from __future__ import annotations

import itertools
import json
import math
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.events import parse_ts
from gpubox.targets.base import TargetPlan
from gpubox.targets.deployed import DeployedRecord, LedgerView

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from gpubox.invoke.reply import Reply
    from gpubox.invoke.stream import Stream
    from gpubox.ledger import LedgerState
    from gpubox.serve_runtime.contract import Contract
    from gpubox.targets.base import PlanContext
    from gpubox.targets.sagemaker.aws import OperatorAws

T = TypeVar("T")
N = TypeVar("N", int, float)
OK = "ok"  # a call's outcome when it answered; otherwise its gpubox error code (outcome)
STEPS = (1, 2, 4, 8)  # the sweep's calls in flight, doubling (perf design 6.2)
STEP_S = 15.0  # how long each step, and the warm-up, starts calls; the steps share len(STEPS) x STEP_S (sweep)
MAX_CALLS = 300  # the most calls one step makes
WARMUP = 20  # calls one at a time before the sweep, not counted (perf design 6.2), for at most STEP_S
MIN_P50, MIN_P95 = 100, 200  # the answered calls a step's p50 and p95 need (perf design 6.2; load.py's)
# One call's worst case: ready's copy-count read and, after a no-capacity answer, recount's (invoke.sagemaker.CONTROL:
# 3 tries of 5 + 10 s), InvokeEndpoint (RUNTIME: 10 + 70 s), and retry backoff's few seconds
CALL_MAX_S = 180
# The longest a benchmark runs: the warm-up and the sweep each start calls for their time, then finish those in flight
MAX_S = int((len(STEPS) + 1) * STEP_S + 2 * CALL_MAX_S)
# A generative LLM's run (plan 2026-11-01, Method): wider steps, and longer ones, since a call of MAX_TOKENS takes
# seconds at 1 in flight and a p50 needs MIN_P50 of them
LLM_STEPS, LLM_STEP_S = (1, 4, 16, 64), 400.0  # 1 in flight: ~110 calls of 3.6 s on an A100 (82 in 300 s)
# EKS (human 2026-11-10: benchmark the ingress ratio): past 64, the steps double up to COPY_CALLS a copy of [scale]
# max, where the ingress limits a many-copy app (spike 2026-11-10: 256 to 4096 at 40 copies), and each such step's
# calls are at least WORKER_CALLS a call in flight, so max_calls never ends one before it is loaded
COPY_CALLS, WORKER_CALLS = 64, 16
PROC_CALLS = 256  # the calls in flight one client process drives: about 1 core (spike 2026-11-10); Python's GIL caps it
MAX_TOKENS = 256  # every LLM call's output, with ignore_eos, so every call does the same work
WORDS = (
    "time year people way day man thing woman life child world school state family student group country "
    "problem hand part place case week company system program question work number night point home water room "
    "mother area money story fact month lot right study book eye job word business issue side kind head house "
    "service friend father power hour game line end member law car city name team minute idea body back parent "
    "face level office door health person art war history party result change morning reason girl moment air "
    "teacher force"
)
PROMPT = " ".join(itertools.islice(itertools.cycle(WORDS.split()), 500))  # ~512 tokens with the chat template


def load(
    call: Callable[[], T],
    *,
    workers: int,
    seconds: float,
    max_calls: int,
    stop: Callable[[T], bool] | None = None,
) -> tuple[list[T], float]:
    """`workers` calls in flight, each worker starting its next call as soon as its last one ends (a closed loop, as
    `vllm bench serve --max-concurrency` keeps it; rounds that wait for their slowest call let an LLM's prefills all
    land together, then decode alone: 2026-11-02, 13.7 ms a token in rounds against 26 ms kept full), until `seconds`
    have passed or `max_calls` calls were started (a call that started finishes): each call's result, and the time it
    all took. A result `stop` takes stops every worker after its call; a call that raises ends it with that error."""
    out: list[T] = []
    lock, done = threading.Lock(), threading.Event()
    start = time.monotonic()
    started = 0

    def worker() -> None:
        nonlocal started
        while not done.is_set() and time.monotonic() - start < seconds:
            with lock:
                if started >= max_calls:
                    return
                started += 1
            try:
                r = call()
            except BaseException:
                done.set()
                raise
            with lock:
                out.append(r)
            if stop is not None and stop(r):
                done.set()

    with ThreadPoolExecutor(workers) as pool:
        for f in [pool.submit(worker) for _ in range(workers)]:
            f.result()
    return out, time.monotonic() - start


def pct(ordered: Sequence[N], q: int) -> N:
    """load.pct's nearest rank of a sorted, non-empty list, with an integer rank (no float ceil)."""
    return ordered[-(-q * len(ordered) // 100) - 1]


def summary(concurrency: int, results: Sequence[tuple], took: float, *, llm: bool = False) -> dict:
    """One step: the calls, the answered ones' rate and p50/p95 (each only from enough answered calls, else None),
    the failed ones by gpubox code, and the calls in flight it achieved (every call's ms over the step's time: under
    `concurrency` when the client or the endpoint held calls back). An LLM's step (`llm`: streamed's tuples) adds the
    output tokens per second of all its answered calls, their time to the first token's p50/p95, inter-token
    latency's p50 and the median of their 95th-percentile gaps between pieces of text, by the same rules. That last
    one is what shows a server holding pieces back and sending them together, which the average inter-token latency
    cannot (bench_client.stream)."""
    ms = sorted(r[1] for r in results if r[0] == OK and r[1] is not None)
    out = {
        "concurrency": concurrency,
        "calls": len(results),
        "ok": len(ms),
        "failed": dict(Counter(r[0] for r in results if r[0] != OK)),
        "seconds": round(took, 1),
        "rps": round(len(ms) / took, 2) if took > 0 else 0.0,
        "p50_ms": pct(ms, 50) if len(ms) >= MIN_P50 else None,
        "p95_ms": pct(ms, 95) if len(ms) >= MIN_P95 else None,
        "in_flight": round(sum(r[1] for r in results if r[1] is not None) / 1000 / took, 1) if took > 0 else 0.0,
    }
    if llm:
        ok = [r for r in results if r[0] == OK]
        ttft, itl = sorted(r[2] for r in ok), sorted(r[3] for r in ok)
        # A one-token reply has no gap, and an older run's tuple carries none: both leave it out of the median.
        gaps = sorted(g for r in ok if (g := r[5] if len(r) > 5 else None) is not None)
        out |= {
            "tokens_per_s": round(sum(r[4] for r in ok) / took, 1) if took > 0 else 0.0,
            "ttft_p50_ms": pct(ttft, 50) if len(ok) >= MIN_P50 else None,
            "ttft_p95_ms": pct(ttft, 95) if len(ok) >= MIN_P95 else None,
            "itl_p50_ms": pct(itl, 50) if len(ok) >= MIN_P50 else None,
            "itl_gap_p95_ms": pct(gaps, 50) if len(gaps) >= MIN_P50 else None,
        }
    return out


def sweep(
    call: Callable[[], tuple],
    *,
    steps: tuple[int, ...] = STEPS,
    step_s: float = STEP_S,
    max_calls: int = MAX_CALLS,
    llm: bool = False,
) -> list[dict]:
    """The closed-loop sweep: each step's calls in flight in turn, for `step_s` each, all inside one deadline (so a
    slow round shortens the steps after it, and MAX_S holds). It ends after the first round with a failed call: that
    step is past what the deployment serves without errors, and a zero-copies answer must end it at once (it never
    wakes). `call` returns outcome's pair."""
    end = time.monotonic() + len(steps) * step_s
    out: list[dict] = []
    for c in steps:
        left = min(step_s, end - time.monotonic())
        if left <= 0:
            break
        results, took = load(call, workers=c, seconds=left, max_calls=max_calls, stop=lambda r: r[0] != OK)
        out.append(summary(c, results, took, llm=llm))
        if out[-1]["failed"]:
            break
    return out


def outcome(send: Callable[[], Reply | tuple]) -> tuple:
    """One call for the sweep: OK and the reply's ms (InvokeEndpoint and its read, as gpubox invoke reports it, not
    ready's copy-count read), or streamed's tuple, else its gpubox error's code and the ms it took. SageMakerCaller.call turns
    every transport failure into one (call, ready); anything else is a bug and raises."""
    t0 = time.monotonic()
    try:
        got = send()
    except GpuboxError as e:
        return e.code, round((time.monotonic() - t0) * 1000)
    return got if isinstance(got, tuple) else (OK, got.ms)


def llm_route(contract: Contract) -> str | None:
    """The streamed OpenAI chat route of a generative LLM's contract, which its benchmark calls; None for any other."""
    return next((r.path for r in contract.routes if r.shape == "openai.chat" and r.stream), None)


def caps(llm: bool, copies: int = 1) -> dict:
    """A run's caps, as its plan carries them (hashed) and its card shows them; `max_s` as MAX_S is, with one more
    call's drain for each wide step. `copies`: an EKS LLM's most (COPY_CALLS); 1 adds no wide step."""
    steps, step_s = (LLM_STEPS, LLM_STEP_S) if llm else (STEPS, STEP_S)
    wide = [c for k in range(1, 7) if (c := LLM_STEPS[-1] * 2**k) <= COPY_CALLS * copies] if llm else []
    return {
        "warmup": WARMUP,
        "steps": [*steps, *wide],
        "step_s": step_s,
        "max_calls": MAX_CALLS,
        "max_s": int((len(steps) + len(wide) + 1) * step_s + (2 + len(wide)) * CALL_MAX_S),
        **({"worker_calls": WORKER_CALLS} if wide else {}),
    }


def llm_request(models: Sequence[str], salt: str | None = None) -> bytes:
    """One LLM call's body: a streamed chat completion of exactly MAX_TOKENS (ignore_eos) with usage in its last
    event, from PROMPT behind a fresh salt, so no call's prefix is cached from another's (`salt` "": none, for
    bench_client, which salts each call itself)."""
    doc = {
        **({"model": models[0]} if models else {}),
        "messages": [{"role": "user", "content": f"{uuid.uuid4().hex if salt is None else salt} {PROMPT}"}],
        "max_tokens": MAX_TOKENS,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return json.dumps(doc).encode()


def streamed(stream: Stream, t0: float) -> tuple[str, int, int, float, int, float | None]:
    """A streamed reply read whole (`t0`: just before its request): OK, its ms to the last event, to the first token,
    its inter-token latency ((last token - first) / (tokens - 1), in ms), its usage.completion_tokens and the
    95th-percentile gap between one piece of text and the next (bench_client.stream says why that is not the same
    number). An error event raises its gpubox error; a reply of other than MAX_TOKENS raises short-output: it isn't
    comparable work."""
    from gpubox.invoke.sse import data_of
    from gpubox.invoke.stream import DONE

    first = last = None
    gaps: list[float] = []
    tokens = 0
    try:
        for event in stream:
            data = data_of(event)
            if data is None or data == DONE:
                continue
            try:
                doc = json.loads(data)
            except ValueError:
                doc = None
            if not isinstance(doc, dict):
                raise GpuboxError(
                    "invoke",
                    "stream-broken",
                    "an event of the stream isn't a JSON object",
                    "check the deployment with gpubox invoke --stream",
                )
            if "error" in doc:
                raise GpuboxError(
                    "invoke",
                    stream.failed or "stream-error",
                    "the stream ended with an error event",
                    "gpubox logs shows the engine's side",
                )
            if any(v for c in doc.get("choices") or [] for k, v in (c.get("delta") or {}).items() if k != "role"):
                now = time.monotonic()
                if last is not None:
                    gaps.append((now - last) * 1000)
                last = now
                first = first or last
            tokens = (doc.get("usage") or {}).get("completion_tokens") or tokens
    finally:
        stream.close()
    if tokens != MAX_TOKENS or first is None or last is None:
        raise GpuboxError(
            "invoke",
            "short-output",
            f"a reply had {tokens} output tokens, not {MAX_TOKENS}",
            "the engine must honour max_tokens with ignore_eos (vLLM does)",
        )
    ms = round((time.monotonic() - t0) * 1000)
    gap = round(pct(sorted(gaps), 95), 1) if gaps else None
    return OK, ms, round((first - t0) * 1000), round((last - first) * 1000 / (tokens - 1), 1), tokens, gap


WAIT_FIX = "wait until gpubox status says serving, then benchmark again"
RELEASE_FIX = "wait for the idle tail's release, then run gpubox start (it files a plan for approval) and benchmark"
WINDOW_FIX = "run gpubox start for a fresh warm window (it files a plan for approval), then benchmark"
FIXES = {  # not-serving's fix for a state status reports without a fix of its own (status gives `failed` its own)
    "scaled-to-zero": "a benchmark never wakes it: run gpubox start (it files a plan for approval), then benchmark",
    "not-deployed": "deploy it (gpubox deploy), then benchmark",
    "down-incomplete": "finish the teardown with gpubox down; there is nothing to benchmark",
}


def usd_up_to(usd: float, max_instances: int, tail_s: int, start_s: int, max_s: int = MAX_S) -> float:
    """The most a benchmark adds to the bill, in dollars rounded up to the cent (an estimate from measured times, R8):
    the instance it finds serving, for `max_s` plus the idle tail its calls restart (`tail_s`, to zero instances: billing
    stops with the instance), and each instance target tracking may add under the load (`max_instances` - 1), for its start
    (`start_s`) too. It errs high: an always-warm copy adds nothing."""
    run = max_s + tail_s
    # $ x s / 3600, in cents; the inner round drops float noise, so a bound stays a bound (receipt._up)
    return math.ceil(round(usd * (run + (max_instances - 1) * (start_s + run)) / 36, 6)) / 100


def cost_clause(b: dict) -> str:
    """The cost as a card says it, from a `benchmark` block (cost_of's keys): the one place the amount, its evidence
    and its basis are worded (card.lines.bench_line)."""
    usd = f"up to about ${b['usd_up_to']:.2f}" if b["usd_up_to"] is not None else "an unknown amount"
    return f"{usd} [{b['cost_evidence']}: {b['cost_basis']}]"


def on_eks(dep: str) -> bool:
    from gpubox import state

    return (state.get_deployment(dep) or {}).get("target") == "eks"


def eks_deployed(dep: str) -> tuple[str, list[int], int]:
    """An EKS deployment's worker instance type (its node selector's, else the node pool's choice), its Serve
    replicas' (min, max) and its idle tail to zero workers, from plan.json's RayService request (no kubectl call)."""
    from gpubox import state
    from gpubox.targets.eks.card import idle_tail
    from gpubox.targets.eks.plan.lifecycle import deployed_request
    from gpubox.targets.eks.rayservice_view import RayServiceView

    rs = deployed_request(state.last_plan(dep) or {})
    if rs is None:  # shortcut: a stop's plan.json has no RayService request; plan_benchmark refuses a stopped one
        return "its node pool's node", [0, 1], idle_tail()["to_zero_copies_s"]
    view = RayServiceView(rs)
    lo, hi = view.scale.get("min_replicas", 0), view.max_workers // view.copy_nodes
    return view.worker_type or "its node pool's node", [lo, hi], idle_tail(rs)["to_zero_copies_s"]


def cost_of(dep: str) -> dict | None:
    """What a benchmark can cost for what is deployed. No AWS call: the ledger (max copies), plan.json's carried
    fields (the type and its rate) and the measured idle tail and start. None when nothing is deployed (no ledger,
    or `down` took it: what targets.config_for("invoke") refuses). On EKS gpubox has no node rates: the amount is
    unknown, and the basis says what bills."""
    from gpubox import instances, state
    from gpubox.card.cost import WAKE_S
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker import render
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for

    st, facts = Ledger(state.ledger_path(dep)).replay(), DeployedRecord(dep).facts()
    if st.header is None or (state.get_deployment(dep) or {}).get("state") == "deleted":
        return None
    llm = llm_route(DeployedRecord(dep).contract()) is not None
    if on_eks(dep):
        itype, (_lo, hi), idle = eks_deployed(dep)
        max_s = caps(llm, hi)["max_s"]
        return {
            "instance_type": itype,
            "max_s": max_s,
            "usd_up_to": None,
            "cost_evidence": "unknown",
            "cost_basis": f"it bills only the deployment's own running time: its workers' nodes at their EC2 "
            f"rates, for at most {max_s} s of load + the {idle} s idle tail its calls restart, and any of its up "
            f"to {hi} workers Ray Serve adds under the load; gpubox has no EKS node rates",
        }
    max_s = caps(llm)["max_s"]
    itype = facts.get("instance_type") or "unknown"  # a plan.json without it: idle_tail_for says unknown too
    price, tail = facts.get("price_per_hour"), idle_tail_for(itype)
    usd = price.get("usd") if isinstance(price, dict) else None
    out = {"instance_type": itype, "max_s": max_s}
    if not isinstance(usd, (int, float)) or not isinstance(tail, dict):
        return {
            **out,
            "usd_up_to": None,
            "cost_evidence": "unknown",
            "cost_basis": f"no recorded rate or idle tail for {itype}",
        }
    per = LedgerView(st).per_instance
    copies, idle = max(1, render.instances_for(LedgerView(st).bounds()[1], per)), tail["to_zero_instances_s"]
    one, many = ("copy", "copies") if per == 1 else ("instance", "instances")
    start = WAKE_S["cpu" if instances.load()[itype].gpu is None else "gpu"]
    more = (
        f", plus {copies - 1} more {one if copies == 2 else many} target tracking may add under the load, "
        f"each with its ~{start} s start"
        if copies > 1
        else ""
    )
    return {
        **out,
        "usd_up_to": usd_up_to(float(usd), copies, idle, start, max_s),
        "cost_evidence": "estimate",
        "cost_basis": f"${usd}/h x (at most {max_s} s of load + the {idle} s idle tail its calls restart){more}; "
        "instance time only, not SageMaker's per-GB data processing",
    }


def refusal(seen: dict, now: datetime, max_s: int = MAX_S) -> GpuboxError | None:
    """Why a benchmark doesn't run on the state read (pure; `seen`: status's document at filing, bench.run's own read
    at apply), or None: gpubox measures a copy that is serving, never one scaled to zero, waking, being deployed or
    changing (R7), nor one whose warm window ends inside the run (its end takes the copy whatever the traffic: the
    run would end in zero-copies)."""
    dep, st = seen["deployment"], seen["state"]
    for key, what, fix in (
        ("warm_until", "warm window", WINDOW_FIX),
        ("idle_from", "idle tail's release", RELEASE_FIX),
    ):
        at = seen.get(key)
        if st == "serving" and at and parse_ts(at) < now + timedelta(seconds=max_s):
            return GpuboxError(
                "preflight",
                "not-serving",
                f"{dep}'s {what} ends at {at}, inside the {max_s} s a benchmark can take, and its end takes the copy",
                fix,
            )
    if st == "serving":
        return None
    return GpuboxError(
        "preflight",
        "not-serving",
        f"{dep} is {st}, not serving: a benchmark measures a deployment while it serves and never wakes one",
        FIXES.get(st) or seen.get("fix") or WAIT_FIX,  # FIXES first: scaled to zero always says gpubox start
    )


def idle_release(described: dict | None, now: datetime) -> str | None:
    """The idle tail's release time as gpubox status reads it (its hold_state: an action more than STUCK_AFTER past is
    a leftover that already fired, not a release to come), or None; bench.run's `idle_from`."""
    from gpubox.targets.sagemaker.status import hold_state

    # held=True: bench.run has no status `held`; tail_hold then ignores a release more than STUCK_AFTER past and
    # refusal ignores one past now+MAX_S, so a stale action never refuses for long.
    return hold_state(True, described, now)[1]


ON = ("model", "revision", "instance_type", "engine", "copies")  # as_deployed's keys, what last_run compares


def ran_on(block: dict) -> dict:
    """The `on` a run saves: the ON keys of the plan's benchmark block (plan_benchmark carries them from as_deployed)."""
    return {k: block[k] for k in ON}


def as_deployed(dep: str) -> dict:
    """What a benchmark runs on, from this machine's files only: the model and revision, the instance type and the
    copies' bounds as deployed (plan.json's carried fields, the ledger's settings) and the deployed contract's engine,
    as gpubox invoke reads it. (plan.json records no code digest, so a code-only redeploy keeps the run.)
    The plan hashes it and its card shows it (plan_benchmark)."""
    from gpubox import state
    from gpubox.ledger import Ledger

    facts = DeployedRecord(dep).facts()
    itype, copies, _ = eks_deployed(dep) if on_eks(dep) else (None, None, None)
    return {
        "model": facts.get("model") or "",
        "revision": facts.get("revision") or "",
        "instance_type": itype or facts.get("instance_type") or "unknown",
        "engine": DeployedRecord(dep).contract().engine,
        "copies": copies or list(LedgerView(Ledger(state.ledger_path(dep)).replay()).bounds()),
    }


def plan_benchmark(ctx: PlanContext, *, st: LedgerState) -> TargetPlan:
    """A benchmark's plan (SageMakerTarget.plan), from the ledger and plan.json alone, like a stop's: no AWS call. It
    has no request: it creates, changes and deletes no AWS resource. Its hashed `benchmark` block is what the card
    shows (card.lines.bench_line): what it runs on (as_deployed), its caps, and the most it can cost (cost_of). Every
    call sends the deployed smoke request, which the plan carries (hashed) and the card's smoke line sums up (R10).
    `st`: the ledger (DeployedRecord.ledger, which refuses not-deployed without one). A generative LLM's (llm_route)
    streams llm_request instead, at caps(True); on EKS (EksTarget.plan) its target fields are the ledger header's pin,
    and its one request is the client pod the run creates and deletes (client_pod)."""
    from gpubox import state
    from gpubox.ledger import HEADER_TARGET_FIELDS
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for

    dep = ctx.app.deployment
    cost = cost_of(dep)
    if (
        cost is None or st.header is None
    ):  # gpubox down took it (DeployedRecord.ledger refused a ledger without a header)
        raise GpuboxError(
            "preflight", "not-deployed", f"{dep} was taken down (gpubox down)", "deploy it again (gpubox deploy)"
        )
    facts, route = DeployedRecord(dep).facts(), llm_route(DeployedRecord(dep).contract())
    on = as_deployed(dep)
    block = {**cost, **on, **caps(route is not None, on["copies"][1] if on_eks(dep) else 1), "llm_route": route}
    if on_eks(dep):
        from gpubox.targets.eks.card import idle_tail
        from gpubox.targets.eks.plan.lifecycle import deployed_request

        if (state.get_deployment(dep) or {}).get("state") == "stopped":
            raise GpuboxError(
                "preflight",
                "not-serving",
                f"{dep} is stopped: its head and workers are gone",
                "run gpubox start (it files a plan for approval), then benchmark",
            )
        rs = deployed_request(state.last_plan(dep) or {})
        if rs is None:  # a deployment gpubox planned but never applied a RayService for
            raise GpuboxError("preflight", "not-serving", f"{dep} has no RayService deployed", WAIT_FIX)
        models = ((facts.get("contract") or {}).get("models") or []) if route else None
        pod = client_pod(dep, st.header["namespace"], rs, facts.get("smoke") or {}, block, models)
        return TargetPlan(
            target_fields={k: st.header[k] for k in HEADER_TARGET_FIELDS["eks"]},
            requests=[
                {
                    "kind": "pod",
                    "name": pod["metadata"]["name"],
                    "action": "create",
                    "api": "kubectl:apply",
                    "request": pod,
                }
            ],
            instance_type=None,
            price_per_hour="unknown",
            idle_tail=idle_tail(rs),
            smoke=facts.get("smoke"),
            contract=facts.get("contract"),
            benchmark=block,
        )
    return TargetPlan(
        target_fields={"account": st.header["account"], "region": st.header["region"]},
        requests=[],
        instance_type=facts.get("instance_type"),
        price_per_hour=facts.get("price_per_hour", "unknown"),
        idle_tail=idle_tail_for(facts.get("instance_type")),
        smoke=DeployedRecord(dep).smoke(),
        contract=facts.get("contract"),
        benchmark=block,
        per_instance=LedgerView(st).per_instance,
    )


MEASURED = ("at", "engine", "copies", "evidence", "basis", "steps")  # what plain recommend shows of the last run


def run(plan: dict, emit, *, aws: OperatorAws) -> dict:
    """The approved benchmark (SageMakerTarget.apply, after aws.approve_operator: the approval, a fresh render's hash, and the
    operator session pinned to the plan's account and region): its one phase, `benchmark`. First the state again
    (R7), from the describes gpubox status makes, judged by status's own state_of and window_end: anything but
    serving, or a warm window ending inside the run, is refused before any call (status() itself would read this
    apply's own lock as `updating`). Then the warm-up and the sweep, every call through SageMakerCaller.call with wake "start"
    and the plan's smoke request, on clients of this session, as an apply's smoke builds them: at 0 copies a call is
    refused before InvokeEndpoint (at_zero), so nothing wakes, and the sweep ends at its first failed call. The run
    goes to benchmark.json (save); plan.json and the ledger stay as they are, since nothing changed."""
    from gpubox.events import now_ts
    from gpubox.invoke.errors import classify
    from gpubox.invoke.reply import Reply
    from gpubox.invoke.request import InvokeRequest, route_attributes
    from gpubox.invoke.sagemaker import Clients, Endpoint, SageMakerCaller
    from gpubox.phases import Phases
    from gpubox.targets.sagemaker.render import ResourceNames
    from gpubox.targets.sagemaker.resources import describe
    from gpubox.targets.sagemaker.status import state_of, window_end
    from gpubox.targets.sagemaker.wake import copy_counts

    dep, smoke, b = plan["deployment"], plan["smoke"], plan["benchmark"]
    multi = bool(DeployedRecord(dep).facts().get("models"))  # part D: the bench runs on the main model's IC, slot 0
    n, request = ResourceNames.of(dep, 0 if multi else None), InvokeRequest.of_smoke(smoke)
    with Phases(emit).run("benchmark") as out:
        ep = describe(aws, "endpoint", n.endpoint) or {}
        ic = describe(aws, "inference-component", n.ic) or {}
        current, desired = copy_counts(ic)
        end = window_end(describe(aws, "scheduled-action", n.warm_until))
        now = datetime.now(timezone.utc)
        seen = {
            "deployment": dep,
            "state": state_of(ep.get("EndpointStatus"), ic.get("InferenceComponentStatus"), current, desired),
            "warm_until": now_ts(end) if end else None,
            "idle_from": idle_release(describe(aws, "scheduled-action", n.idle_from), now),
        }
        why = refusal(seen, now, b["max_s"])
        if why is not None:
            raise why  # before any call: only the reads ran
        # a connection per call in flight; the copy count read once for the run (the refusal checked the window), so
        # no step's calls wait on DescribeInferenceComponent, and a no-capacity answer still drops it (recount)
        clients, at = Clients.of(aws, pool_size=max(b["steps"]), copies_ttl_s=b["max_s"]), now_ts()
        caller = SageMakerCaller(clients, Endpoint(n.endpoint, n.ic, engine=b["engine"]))  # wake "start" always
        models, route = (plan.get("contract") or {}).get("models") or [], b.get("llm_route")

        def send() -> Reply | tuple:
            if route is None:
                return caller.call(request)
            caller.copies.ready()  # the cached copy count first, so t0 times the stream alone
            t0 = time.monotonic()
            opened = caller.stream(InvokeRequest(llm_request(models), custom_attributes=route_attributes(route)))
            if isinstance(opened, Reply):  # the container refused it before the first event
                raise classify(
                    opened.status, "ModelError", opened.body.decode("utf-8", errors="replace"), engine=b["engine"]
                )
            return streamed(opened, t0)

        measured = {
            "at": at,
            "engine": b["engine"],
            "copies": current,
            "evidence": "measured",
            "basis": basis(
                b,
                "InvokeEndpoint",
                f"on the approving machine (the network to {plan['region']} and SageMaker's routing in it)",
            ),
            "steps": swept(send, b),
        }
        save(dep, ran_on(b), measured)
        out["copies"] = current
    return {"deployment": dep, "command": "benchmark", "instance_type": b["instance_type"], **measured}


def basis(b: dict, through: str, where: str) -> str:
    """A run's `basis`, from its plan's block: the load, its caps, and what its client-side latency has in it."""
    load = (
        f"a streamed chat completion of {MAX_TOKENS} output tokens (ignore_eos) every call, from a ~512-token prompt "
        f"salted per call so no prefix is cached; a reply of other than {MAX_TOKENS} tokens failed (short-output); "
        "per step its answered calls' output tokens per second, time to the first token (p50, p95), inter-token "
        "latency ((last token - first) / (tokens - 1), p50) and the median of their 95th-percentile gaps between "
        "pieces of text, which shows pieces held back and sent together where the average cannot"
        if b.get("llm_route")
        else "the deploy's smoke request, the same request every call (an engine's prefix cache or the app's own cache "
        "may answer repeats faster than real traffic)"
    )
    return (
        f"closed loop through {through} with {load}: {', '.join(map(str, b['steps']))} calls in flight, "
        f"{b['step_s']:g} s or {b['max_calls']} calls each{wide_calls(b)} inside {len(b['steps']) * b['step_s']:g} s, after up to "
        f"{b['warmup']} warm-up calls; the latency is each reply's, client-side {where}, a p50 from {MIN_P50} "
        f"answered calls and a p95 from {MIN_P95}, else null; the sweep ends at its first failed call"
    )


def wide_calls(b: dict) -> str:
    """The wide steps' calls cap, as a card and a run's basis word it after max_calls ("" without wide steps)."""
    return f" (at least {b['worker_calls']} a call in flight)" if b.get("worker_calls") else ""


def client_processes(steps: list[int]) -> int:
    """The client pod's processes, and its CPUs: one per PROC_CALLS calls in flight at the widest step."""
    return -(-max(steps) // PROC_CALLS)


def swept(send: Callable[[], Reply | tuple], b: dict) -> list[dict]:
    """The warm-up (uncounted; its first failure raises), then the sweep, at the plan's caps."""
    load(send, workers=1, seconds=b["step_s"], max_calls=b["warmup"])
    return sweep(
        lambda: outcome(send),
        steps=tuple(b["steps"]),
        step_s=b["step_s"],
        max_calls=b["max_calls"],
        llm=b.get("llm_route") is not None,
    )


POD_START_S = 600  # the client pod's start: scheduling, maybe a new CPU node, and the head image's pull
CLIENT = Path(__file__).with_name("bench_client.py")


def client_pod(dep: str, namespace: str, rs: dict, smoke: dict, b: dict, models: list[str] | None) -> dict:
    """The pod an EKS run measures from (pure; product-decisions 2026-11-02: through `kubectl port-forward` a streamed
    LLM capped at ~2700 tok/s, inside the cluster the same copies gave 4130): bench_client at the Serve service's
    in-cluster name, with the plan's caps and the smoke request, or (`models`: an LLM's) llm_request unsalted. The
    deployed head's image and placement (its CPU pool, never a GPU node), CPU only, no token, no ports, and a deadline
    so a killed run's pod stops by itself. Labelled gpubox/benchmark, not gpubox/deployment: status, logs and down read
    that label's pods as the deployment's Ray pods."""
    import yaml

    from gpubox.invoke.eks import READ_S
    from gpubox.serve_runtime.routes import route_of
    from gpubox.targets.eks import render

    head = rs["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]
    spec, labels = head["spec"], head["metadata"]["labels"]
    procs, app = client_processes(b["steps"]), yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]
    ingress = (app.get("args") or {}).get("ingress_deployment_config")  # an LLM's (render.ingress_config)
    cfg = {
        "host": render.serve_service(dep),
        "port": render.SERVE_PORT,
        "path": b.get("llm_route") or route_of(smoke.get("custom_attributes")) or "/",  # the smoke's, as post_smoke's
        "headers": {
            "Content-Type": smoke.get("content_type", "application/json"),
            **({"Accept": smoke["accept"]} if smoke.get("accept") else {}),
        },
        "body": smoke.get("body_base64", ""),
        "llm": None if models is None else json.loads(llm_request(models, salt="")),
        "read_s": READ_S,
        **{k: b[k] for k in ("warmup", "steps", "step_s", "max_calls")},
        "worker_calls": b.get("worker_calls", 0),
        "procs": procs,
        # an LLM's: the head's Serve API (KubeRay's head Service, its dashboard port), read for the ingress's replicas
        "serve_api": f"http://{render.rayservice_name(dep)}-head-svc:8265/api/serve/applications/" if ingress else None,
        "ingress_max": ingress["autoscaling_config"]["max_replicas"] if ingress else None,
    }
    client = {
        "name": "client",
        "image": spec["containers"][0]["image"],
        "command": ["python", "-I", "-c", CLIENT.read_text(encoding="utf-8"), json.dumps(cfg)],
        "resources": {
            "requests": {"cpu": str(max(2, procs)), "memory": f"{max(2, procs)}Gi"},
            "limits": {"memory": f"{max(2, procs)}Gi"},
        },
        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
    }
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": f"gpubox-{dep}-bench",
            "namespace": namespace,
            "labels": {**{k: v for k, v in labels.items() if k != "gpubox/deployment"}, "gpubox/benchmark": dep},
            # Karpenter's consolidation evicted it mid-run (spike 2026-11-09: "Underutilized", invoke/timeout)
            "annotations": dict([render.DO_NOT_DISRUPT]),
        },
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "enableServiceLinks": False,
            "activeDeadlineSeconds": b["max_s"] + POD_START_S,
            "containers": [client],
            **{k: spec[k] for k in ("nodeSelector", "tolerations", "affinity") if k in spec},
        },
    }


def call_result(doc: dict, llm: bool) -> tuple:
    """One bench_client call record as outcome's tuple (a failed status by classify, as gpubox invoke reads one)."""
    from gpubox.invoke.errors import classify

    code, ms = doc["code"], doc["ms"]
    if code == "http":
        return classify(doc["status"], "ModelError", doc.get("text", ""), engine="ray").code, ms
    if code != OK:
        return code, ms
    if not llm:
        return OK, ms
    return (
        OK,
        ms,
        round(doc["ttft"]),
        round((doc["last"] - doc["ttft"]) / (doc["tokens"] - 1), 1),
        doc["tokens"],
        doc.get("gap_p95"),
    )


def in_cluster(log: str, *, llm: bool) -> list[dict]:
    """The steps from bench_client's output (pure): each step's calls through summary, as sweep makes them. A failed
    warm-up call raises its error, as swept's warm-up does; a line that isn't a JSON object (the image's own) is
    skipped; a record of another shape is a broken run."""
    from gpubox.invoke.errors import classify

    calls: dict[int, list[tuple]] = {}
    out: list[dict] = []
    for line in log.splitlines():
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if not isinstance(doc, dict):
            continue
        try:
            if (w := doc.get("warmup")) is not None:
                if w["code"] == "http":
                    raise classify(w["status"], "ModelError", w.get("text", ""), engine="ray")
                raise GpuboxError(
                    "invoke",
                    w["code"],
                    f"a warm-up call failed ({w['code']}) from inside the cluster",
                    "check the deployment with gpubox invoke, then benchmark again",
                )
            if "took" in doc:
                out.append(summary(doc["step"], calls.pop(doc["step"], []), doc["took"], llm=llm))
                if doc.get("ingress_max"):  # an LLM's: the most OpenAiIngress replicas RUNNING in the step
                    out[-1] |= {k: doc[k] for k in ("ingress_replicas", "ingress_max")}
            else:
                calls.setdefault(doc["step"], []).append(call_result(doc, llm))
        except (KeyError, TypeError, ZeroDivisionError):
            raise GpuboxError(
                "invoke",
                "benchmark-broken",
                f"the benchmark pod printed a record gpubox can't read: {line[:200]}",
                "rerun; if it repeats, this is a gpubox bug: report it",
            ) from None
    return out


def run_eks(plan: dict, emit, *, kube) -> dict:
    """The approved benchmark of an EKS deployment (EksTarget.apply, after KubeConsent.approved: the approval, the context's pin
    and a fresh render's hash), as run's: the state again from status's own reads (state_of, with no lock: status()
    would read this apply's as `updating`), refused unless serving; then the plan's client pod (client_pod) runs the
    warm-up and the sweep inside the namespace, gpubox reads its log (in_cluster), and deletes it on every exit."""
    from gpubox.events import now_ts
    from gpubox.phases import Phases
    from gpubox.targets.eks import render
    from gpubox.targets.eks.plan_view import EksPlan, Kind
    from gpubox.targets.eks.rayservice import pod_failure
    from gpubox.targets.eks.rayservice_view import RayServiceView
    from gpubox.targets.eks.status import active_cluster, counts, state_of

    dep, b = plan["deployment"], plan["benchmark"]
    pod = EksPlan(plan).request(Kind.POD)["request"]
    name = pod["metadata"]["name"]
    with Phases(emit).run("benchmark") as out:
        rs = kube.get("rayservice", render.rayservice_name(dep))
        pods = kube.items("pods", f"gpubox/deployment={dep}")
        workers = counts((active_cluster(kube, rs) or {}).get("status"), RayServiceView(rs).copy_nodes if rs else 1)
        st = state_of(rs, pods, render.app_names([rs]) if rs else [], busy=None, counts=workers)
        if (why := refusal({"deployment": dep, "state": st}, datetime.now(timezone.utc), b["max_s"])) is not None:
            raise why  # before any call: only the reads ran
        at, copies = now_ts(), workers[1] if workers else 1  # serving: workers ready
        deadline, start = b["max_s"] + POD_START_S, time.monotonic()
        try:
            kube.run("delete", "--ignore-not-found", "--", "pod", name, timeout=120)  # a killed run's, waited out
            kube.run(
                "create", "--filename=-", input=json.dumps(pod).encode()
            )  # create, not apply: only create on pods (apply needs patch)
            while True:
                got = kube.get("pod", name)
                phase = ((got or {}).get("status") or {}).get("phase")
                if phase in {"Succeeded", "Failed"}:
                    break
                if got is None or time.monotonic() - start > deadline:
                    raise GpuboxError(
                        "invoke",
                        "timeout",
                        f"the benchmark pod {name} didn't finish in {deadline} s ({phase or 'gone'})",
                        f"kubectl describe pod {name} says why (the namespace's CPU nodes?); then benchmark again",
                    )
                if e := pod_failure([got], pull_s=time.monotonic() - start):
                    raise e
                time.sleep(5)
            log = kube.run("logs", "--", name).decode("utf-8", "replace")
            steps = in_cluster(log, llm=b.get("llm_route") is not None)  # a failed warm-up raises its error here
            if phase != "Succeeded" or not steps:
                raise GpuboxError(
                    "invoke",
                    "benchmark-broken",
                    f"the benchmark pod {name} ended {phase} with {len(steps)} steps",
                    f"kubectl logs {name} says why; then benchmark again",
                )
        finally:
            kube.delete("pod", name)
        where = "in a pod in the deployment's namespace (the cluster network in it)"
        measured = {
            "at": at,
            "engine": b["engine"],
            "copies": copies,
            "evidence": "measured",
            "basis": basis(b, "the Serve service", where),
            "steps": steps,
        }
        save(dep, ran_on(b), measured)
        out["copies"] = copies
    return {"deployment": dep, "command": "benchmark", "instance_type": b["instance_type"], **measured}


def save(dep: str, on: dict, measured: dict) -> None:
    """The last run, for plain recommend (R9): state.benchmark_path, written atomically as receipt.json is, with what
    it ran on (`on`: as_deployed's keys, from the approved plan) and what it measured (MEASURED's keys)."""
    from gpubox import state

    state.atomic_write_json(state.benchmark_path(dep), {"on": on, **measured})


def last_run(dep: str) -> dict | None:
    """The last run's MEASURED keys, or None: no run yet, a file it can't read (read as down's receipt is,
    teardown.existing_receipt), or a run on another model, revision, type, engine or copies' bounds than what is deployed now
    (as_deployed): dropped, not shown stale (R9)."""
    from gpubox import capped, state

    try:
        got = json.loads(capped.read_small(state.benchmark_path(dep), 1 << 20))  # M9: no link, regular file, capped
    except (GpuboxError, OSError, ValueError):
        return None
    # shortcut: a hand-edited file with these keys but wrong types fails recommend's schema check (an error, never a
    # wrong number); check the block here if that ever happens
    if not isinstance(got, dict) or got.get("on") != as_deployed(dep) or not all(k in got for k in MEASURED):
        return None
    return {k: got[k] for k in MEASURED}


def run_lines(b: dict) -> list[str]:
    """A benchmark run's lines (bench.run's result, or plain recommend's `benchmark` block with a run): what it ran on
    and when, then each step with every number beside its label, a percentile from too few answered calls n/a. Every
    field is escaped (escape.shown)."""

    def s(v) -> str:
        return shown(str(v))

    copies = f"{s(b['copies'])} cop{'y' if b['copies'] == 1 else 'ies'}"
    head = (
        f"measured on {s(b['instance_type'])} as deployed ({s(b['engine'])}, {copies}) at {s(b['at'])} "
        f"[{s(b['evidence'])}: {s(b['basis'])}]:"
    )
    out = [head]
    for st in b["steps"]:
        pcts = {"p50": st["p50_ms"], "p95": st["p95_ms"]}  # None: too few answered calls (bench.MIN_P50, MIN_P95)
        said = ", ".join(f"{k} {s(v)} ms" if v is not None else f"{k} n/a" for k, v in pcts.items())
        lat = said if st["ok"] else "no call answered"
        if "tokens_per_s" in st:  # a generative LLM's step (bench.summary)
            llm = {
                "TTFT p50": st["ttft_p50_ms"],
                "TTFT p95": st["ttft_p95_ms"],
                "ITL p50": st["itl_p50_ms"],
                # by key, not by value: a run from before gpubox measured gaps says nothing about them, where a null
                # would read as "too few answered calls" like every other n/a on this line
                **({"gap p95": st["itl_gap_p95_ms"]} if "itl_gap_p95_ms" in st else {}),
            }
            lat = (
                f"{s(st['tokens_per_s'])} output tok/s, "
                + ", ".join(f"{k} {s(v)} ms" if v is not None else f"{k} n/a" for k, v in llm.items())
                + f", request {lat}"
            )
        failed = "; failed: " + ", ".join(f"{s(k)} x{s(v)}" for k, v in st["failed"].items()) if st["failed"] else ""
        flight = f", {s(st['in_flight'])} in flight" if "in_flight" in st else ""  # runs before it have none
        if "ingress_max" in st:  # an EKS LLM's: at its max while tok/s stops rising, the ingress limits it
            n, most = st["ingress_replicas"], st["ingress_max"]
            at = " (at its max)" if n == most else ""
            flight += f", ingress {s(n)} of {s(most)} replicas{at}" if n is not None else ", ingress n/a"
        out.append(
            f"  concurrency {s(st['concurrency'])}: {s(st['rps'])} req/s, {lat} ({s(st['ok'])} of "
            f"{s(st['calls'])} calls answered in {s(st['seconds'])} s{flight}{failed})"
        )
    return out

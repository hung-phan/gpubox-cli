"""A `gpubox bench` prototype for the performance spikes (design 6.2 and 6.3). Stdlib plus boto3.

It runs a closed-loop concurrency sweep and an open-loop Poisson step against one inference component through
`InvokeEndpoint` with `InferenceComponentName`. Retries are off and the connection pool covers the concurrency
(AWS's load-testing practice). Bodies are nonce-salted, so no cache can serve a repeat.

Statistics (6.2 and ML review finding 13):
- The first 10% of each step, in send order, is discarded.
- p50 needs at least 100 kept successes, p95 at least 200 and p99 at least 1000; otherwise the value is None ("n/a").
- No means. Every latency is measured from the scheduled send time, which is the actual send time in closed loop
  and the Poisson arrival time in open loop (wrk2's fix for coordinated omission).

The stop rule (6.2): the first step whose error rate exceeds the limit, whose p95 exceeds the SLO, or whose rps
gains less than 5% over the previous step ends the sweep; the knee is the last good step.
"""

from __future__ import annotations

import json
import math
import random
import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

DISCARD = 0.1
MIN_P50, MIN_P95, MIN_P99 = 100, 200, 1000
Sender = Callable[[bytes], tuple[int, str]]


@dataclass(frozen=True)
class Sample:
    sched: float  # when the request was due (open loop) or sent (closed loop), time.monotonic()
    start: float
    end: float
    status: int
    kind: str  # ok | no-capacity | loading | throttled | 5xx | 4xx | timeout | error

    @property
    def latency(self) -> float:
        return self.end - self.sched


def classify(status: int, message: str) -> str:
    """The design's error classes (6.3): 400 no capacity, 424 loading, 429, 5xx and timeouts."""
    if status == 200:
        return "ok"
    if status == 400 and "capacity" in message.lower():
        return "no-capacity"
    if status == 424:
        return "loading"
    if status == 429:
        return "throttled"
    if status >= 500:
        return "5xx"
    if status == 0:
        return "timeout"
    return "4xx" if 400 <= status < 500 else "error"


def aws_sender(
    session, endpoint: str, ic: str, *, attrs: str | None = None, pool: int = 64, timeout_s: int = 75
) -> Sender:
    """One shared runtime client (thread-safe), no retries, a pool of `pool` connections."""
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError

    rt = session.client(
        "sagemaker-runtime",
        config=Config(
            max_pool_connections=pool,
            retries={"total_max_attempts": 1, "mode": "standard"},
            read_timeout=timeout_s,
            connect_timeout=10,
            tcp_keepalive=True,
        ),
    )
    base = {"EndpointName": endpoint, "InferenceComponentName": ic, "ContentType": "application/json"}
    if attrs:
        base["CustomAttributes"] = attrs

    def send(body: bytes) -> tuple[int, str]:
        try:
            rt.invoke_endpoint(Body=body, **base)["Body"].read()
            return 200, "ok"
        except ClientError as e:
            status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            return status, classify(status, e.response.get("Error", {}).get("Message", ""))
        except BotoCoreError:
            return 0, "timeout"

    return send


class Bodies:
    """Cycle through example bodies, salting each request with a fresh nonce (6.2: caches must not flatter).

    mode "field" adds a top-level "nonce" key the app ignores (GLiNER2: its output is unchanged); mode "prefix"
    prepends the nonce to the first chat message or prompt (LLMs with a prefix cache)."""

    def __init__(self, examples: Sequence[dict], mode: str = "field") -> None:
        if not examples:
            raise ValueError("no examples")
        self.examples, self.mode, self.i, self.lock = list(examples), mode, 0, threading.Lock()

    def distinct(self) -> int:
        return len(self.examples)

    def __call__(self) -> bytes:
        with self.lock:
            ex = self.examples[self.i % len(self.examples)]
            self.i += 1
        nonce = secrets.token_hex(6)
        body = dict(ex)
        if self.mode == "field":
            body["nonce"] = nonce
        elif "messages" in body:
            msgs = [dict(m) for m in body["messages"]]
            msgs[0]["content"] = f"[{nonce}] {msgs[0]['content']}"
            body["messages"] = msgs
        else:
            body["prompt"] = f"[{nonce}] {body['prompt']}"
        return json.dumps(body).encode()


def closed_loop(
    send: Sender,
    next_body: Callable[[], bytes],
    concurrency: int,
    *,
    min_requests: int,
    min_seconds: float,
    max_seconds: float,
) -> list[Sample]:
    """`concurrency` workers, each sending its next request when the previous one returns."""
    samples: list[Sample] = []
    lock, stop = threading.Lock(), threading.Event()
    t0 = time.monotonic()

    def worker() -> None:
        while not stop.is_set():
            body = next_body()
            s = time.monotonic()
            status, kind = send(body)
            e = time.monotonic()
            with lock:
                samples.append(Sample(s, s, e, status, kind))
                n = len(samples)
            elapsed = e - t0
            if (n >= min_requests and elapsed >= min_seconds) or elapsed >= max_seconds:
                stop.set()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(max_seconds + 180)
    with lock:
        return list(samples)


def arrivals(rps: float, n: int, seed: int, paced: bool = False) -> list[float]:
    """Send offsets in seconds: Poisson arrivals (exponential gaps) at `rps`, or evenly paced ones."""
    if rps <= 0 or n <= 0:
        raise ValueError("rps and n must be positive")
    if paced:
        return [i / rps for i in range(n)]
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rps)
    return out


def open_loop(
    send: Sender,
    next_body: Callable[[], bytes],
    rps: float,
    *,
    min_requests: int,
    min_seconds: float,
    seed: int = 0,
    paced: bool = False,
    pool: int = 256,
) -> list[Sample]:
    """Send on a fixed schedule whatever the replies do; latency counts from each request's due time."""
    n = max(min_requests, math.ceil(rps * min_seconds))
    offsets = arrivals(rps, n, seed, paced)
    samples: list[Sample] = []
    lock = threading.Lock()

    def one(due: float) -> None:
        s = time.monotonic()
        status, kind = send(next_body())
        e = time.monotonic()
        with lock:
            samples.append(Sample(due, s, e, status, kind))

    t0 = time.monotonic() + 0.5
    with ThreadPoolExecutor(pool) as ex:
        for off in offsets:
            due = t0 + off
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            ex.submit(one, due)
    with lock:
        return list(samples)


def pct(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an ascending list."""
    if not sorted_values:
        raise ValueError("empty")
    k = max(0, math.ceil(q * len(sorted_values)) - 1)
    return sorted_values[min(k, len(sorted_values) - 1)]


def summarize(samples: Sequence[Sample], discard: float = DISCARD) -> dict:
    """One step's numbers after the sample-size rules. Latencies in seconds, rps in successes per second."""
    ordered = sorted(samples, key=lambda s: s.sched)
    kept = ordered[int(len(ordered) * discard) :]
    lat = sorted(s.latency for s in kept if s.kind == "ok")
    errors = Counter(s.kind for s in kept if s.kind != "ok")
    window = (max(s.end for s in kept) - min(s.sched for s in kept)) if kept else 0.0
    ok = len(lat)
    return {
        "sent": len(ordered),
        "kept": len(kept),
        "ok": ok,
        "errors": dict(errors),
        "error_rate": round((len(kept) - ok) / len(kept), 4) if kept else None,
        "window_s": round(window, 2),
        "rps": round(ok / window, 3) if window > 0 else None,
        "p50": round(pct(lat, 0.50), 4) if ok >= MIN_P50 else None,
        "p95": round(pct(lat, 0.95), 4) if ok >= MIN_P95 else None,
        "p99": round(pct(lat, 0.99), 4) if ok >= MIN_P99 else None,
        "max": round(lat[-1], 4) if lat else None,
    }


def knee(
    steps: Sequence[dict], *, slo_s: float | None = None, max_error_rate: float = 0.01, min_gain: float = 0.05
) -> dict:
    """Apply the stop rule to a sweep, in order. Returns the knee step's concurrency and why the sweep stopped."""
    good: dict | None = None
    for i, st in enumerate(steps):
        reason = None
        if st["error_rate"] is None or st["error_rate"] > max_error_rate:
            reason = "errors"
        elif slo_s is not None and st["p95"] is not None and st["p95"] > slo_s:
            reason = "slo"
        elif i > 0 and (st["rps"] or 0) < (steps[i - 1]["rps"] or 0) * (1 + min_gain):
            reason = "flat rps"
        if reason:
            return {
                "knee": good["concurrency"] if good else None,
                "stop_reason": reason,
                "stopped_at": st["concurrency"],
            }
        good = st
    return {"knee": good["concurrency"] if good else None, "stop_reason": "end of sweep", "stopped_at": None}


def raw(samples: Sequence[Sample]) -> list[list]:
    """Compact per-request record: [due offset s, latency s, status, kind], in send order."""
    if not samples:
        return []
    ordered = sorted(samples, key=lambda s: s.sched)
    t0 = ordered[0].sched
    return [[round(s.sched - t0, 3), round(s.latency, 4), s.status, s.kind] for s in ordered]


def measured(fn: Callable[[], list[Sample]]) -> tuple[list[Sample], dict]:
    """Run a step and report the wall-clock window (for CloudWatch) and the client's CPU use in cores."""
    w0, c0, t0 = time.time(), time.process_time(), time.monotonic()
    samples = fn()
    wall = time.monotonic() - t0
    return samples, {
        "wall_start": round(w0, 3),
        "wall_end": round(time.time(), 3),
        "client_cpu_cores": round((time.process_time() - c0) / wall, 3) if wall > 0 else None,
    }


def sweep(
    send: Sender,
    next_body: Callable[[], bytes],
    levels: Sequence[int] = (1, 2, 4, 8, 16),
    *,
    min_kept: int = MIN_P95,
    min_seconds: float = 45.0,
    max_seconds: float = 300.0,
    warmup: int = 20,
) -> tuple[list[dict], dict[int, list[Sample]]]:
    """Warm up (20 requests at concurrency 1, not recorded), then one closed-loop step per level."""
    if warmup:
        closed_loop(send, next_body, 1, min_requests=warmup, min_seconds=0, max_seconds=max_seconds)
    need = math.ceil(min_kept / (1 - DISCARD))
    steps, samples_by = [], {}
    for c in levels:
        samples, meta = measured(
            lambda c=c: closed_loop(
                send, next_body, c, min_requests=need, min_seconds=min_seconds, max_seconds=max_seconds
            )
        )
        steps.append({"concurrency": c, **summarize(samples), **meta})
        samples_by[c] = samples
    return steps, samples_by

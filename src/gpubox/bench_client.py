"""`gpubox recommend --benchmark`'s load from inside an EKS cluster (bench.run_eks runs this file in a short-lived pod
as `python -I -c`, with bench.client_pod's JSON as its argument). Standard library only: the pod runs the deployment's
own head image, with no gpubox in it. It drives bench.sweep's closed loop (bench.load's semantics) at the Serve service
and prints each call as one JSON line, and each step's time; gpubox rebuilds the steps from them (bench.in_cluster), so
the statistics stay in bench.py. Through `kubectl port-forward` a streamed LLM capped at ~2700 tok/s (2026-11-02)."""

import base64
import http.client
import json
import multiprocessing
import os
import sys
import threading
import time
import urllib.request
import uuid


def emit(doc):
    os.write(1, (json.dumps(doc) + "\n").encode())  # one write a line: the processes share stdout


def stream(r, t0, want):
    """A streamed reply read whole, as bench.streamed reads one: its record, or its failure's code.

    `gap_p95` is this call's 95th-percentile pause between one piece of text arriving and the next, which `ttft` and
    `last` cannot show: a server that holds pieces back and sends them together (Ray Serve LLM coalesces for up to
    50 ms by default) takes the same total time, so the average gap is unchanged, while the reader sees several
    pieces at once and then nothing. That is what a person sees as stutter."""
    first = last = None
    gaps = []
    tokens = 0
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        try:
            doc = json.loads(line[5:].strip())
        except ValueError:
            doc = None
        if not isinstance(doc, dict):
            return {"code": "stream-broken"}
        if "error" in doc:
            return {"code": "stream-error"}
        if any(v for c in doc.get("choices") or [] for k, v in (c.get("delta") or {}).items() if k != "role"):
            now = time.monotonic()
            if last is not None:
                gaps.append((now - last) * 1000)
            last = now
            first = first or last
        tokens = (doc.get("usage") or {}).get("completion_tokens") or tokens
    if tokens != want or first is None or last is None:
        return {"code": "short-output", "tokens": tokens}
    return {
        "code": "ok",
        "ttft": round((first - t0) * 1000, 3),
        "last": round((last - t0) * 1000, 3),
        "tokens": tokens,
        "gap_p95": round(sorted(gaps)[-(-95 * len(gaps) // 100) - 1], 3) if gaps else None,  # bench.pct's rank
    }


def call(conn, cfg):
    """One call's record: `code` ok, http (a failed status, with its text), timeout, unreachable or a stream's
    failure, and its ms; an LLM's ok adds ttft and last (ms to its first and last token) and its tokens."""
    llm = cfg["llm"]
    if llm is None:
        body = base64.b64decode(cfg["body"])
    else:  # bench.llm_request's body, salted per call so no prefix is cached
        msg = {**llm["messages"][0], "content": uuid.uuid4().hex + llm["messages"][0]["content"]}
        body = json.dumps({**llm, "messages": [msg]}).encode()
    t0 = time.monotonic()
    try:
        conn.request("POST", cfg["path"], body=body, headers=cfg["headers"])
        r = conn.getresponse()
        if not 200 <= r.status < 300:
            rec = {"code": "http", "status": r.status, "text": r.read().decode("utf-8", "replace")[:2000]}
        elif llm is None:
            r.read()
            rec = {"code": "ok"}
        else:
            rec = stream(r, t0, llm["max_tokens"])
            if rec["code"] != "ok":
                conn.close()  # the rest of a stream it stopped reading
    except TimeoutError:
        conn.close()
        rec = {"code": "timeout"}
    except (OSError, http.client.HTTPException) as e:
        conn.close()
        rec = {"code": "unreachable", "text": type(e).__name__}
    return {**rec, "ms": round((time.monotonic() - t0) * 1000)}


def load(cfg, step, workers, seconds, max_calls, done):
    """bench.load: `workers` calls in flight, each worker sending its next call when its last one ends, until `seconds`
    pass or `max_calls` started; a failed call sets `done` (every process's), which stops every worker after its
    call. Each call is printed with its `step` (the warm-up, step None, prints only its failure)."""
    lock = threading.Lock()
    start, started = time.monotonic(), [0]

    def worker():
        conn = http.client.HTTPConnection(cfg["host"], cfg["port"], timeout=cfg["read_s"])
        try:
            while not done.is_set() and time.monotonic() - start < seconds:
                with lock:
                    if started[0] >= max_calls:
                        return
                    started[0] += 1
                rec = call(conn, cfg)
                if rec["code"] != "ok":
                    done.set()
                if step is not None:
                    emit({"step": step, **rec})
                elif rec["code"] != "ok":
                    emit({"warmup": rec})
        finally:
            conn.close()

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def watch(cfg, stop, seen):
    """An LLM's OpenAiIngress replicas RUNNING, from the head's Serve API, each 10 s of the step and once at its end
    (`stop`), never at its start (the step before's would count); a failed read adds none."""
    while True:
        end = stop.wait(10)
        try:
            with urllib.request.urlopen(cfg["serve_api"], timeout=5) as r:  # noqa: S310  client_pod writes this http:// URL
                apps = json.load(r)["applications"]
            seen.append(
                sum(
                    x["state"] == "RUNNING"
                    for a in apps.values()
                    for name, d in a["deployments"].items()
                    if name.startswith("OpenAiIngress")
                    for x in d["replicas"]
                )
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        if end:
            return


def part(cfg, me, gate, done):
    """Process `me`'s part of bench.sweep's steps (of cfg's procs: one Python process drives about bench.PROC_CALLS
    calls in flight on one core): its share of each step's calls in flight and of its calls cap (max_calls, or
    worker_calls a call in flight if more), every process starting the step at once and ending it together (`gate`,
    the spike's start barrier, 2026-11-10), so the shares overlap exactly. Each step runs its own step_s from its own
    start (one deadline for every step let a step's drain cut the next ones short). Process 0 prints each step's
    `took`, from the gate to the last share's end, and an LLM's most ingress replicas RUNNING in it; after a step
    with a failed call (`done`) no process starts another."""
    n = cfg["procs"]
    for c in cfg["steps"]:
        share = c // n + (me < c % n)
        gate.wait()
        t0, stop, seen = time.monotonic(), threading.Event(), []
        watcher = threading.Thread(target=watch, args=(cfg, stop, seen)) if me == 0 and cfg["serve_api"] else None
        if watcher:
            watcher.start()
        if share:
            load(cfg, c, share, cfg["step_s"], -(-max(cfg["max_calls"], c * cfg["worker_calls"]) * share // c), done)
        gate.wait()
        if me == 0:
            took = time.monotonic() - t0
            if watcher:
                stop.set()
                watcher.join()
            most = {"ingress_replicas": max(seen, default=None), "ingress_max": cfg["ingress_max"]} if watcher else {}
            emit({"step": c, "took": took, **most})
        if done.is_set():
            break


def main(argv):
    """The warm-up (uncounted; its first failure ends the run, exit 1), then the sweep (part) in cfg's procs
    processes: this one and procs - 1 forked after the warm-up (`python -I -c` has no main module to spawn from). A
    process that dies breaks the gate in at most step_s plus two calls' read_s, and the run fails. Each drain is at
    most one call's read_s (70 s), inside bench.caps' allowance of one CALL_MAX_S a step and two more."""
    cfg = json.loads(argv[0])
    warm = threading.Event()
    load(cfg, None, 1, cfg["step_s"], cfg["warmup"], warm)
    if warm.is_set():
        return 1
    mp = multiprocessing.get_context("fork")
    gate, done = mp.Barrier(cfg["procs"], timeout=cfg["step_s"] + 2 * cfg["read_s"]), mp.Event()
    kids = [mp.Process(target=part, args=(cfg, me, gate, done), daemon=True) for me in range(1, cfg["procs"])]
    for k in kids:
        k.start()
    part(cfg, 0, gate, done)
    for k in kids:
        k.join()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

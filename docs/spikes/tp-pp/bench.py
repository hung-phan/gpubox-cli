"""Spike bench: CLIENTS threads stream fixed-length chat calls to a local port-forward for SECONDS, then print one JSON
line: requests, errors, output tokens/s overall, p50/p95 latency, p50/p95 time to first token, p50 decode tok/s a call.
usage: bench.py <port> <clients> <seconds> <label> [max_tokens]"""
import json, os, statistics, sys, threading, time, urllib.request

port, clients, seconds, label = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
out_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 512
body = json.dumps({"model": os.environ["MODEL"], "messages": [{"role": "user", "content": "Write a long, detailed essay about distributed systems."}],
                   "max_tokens": out_tokens, "ignore_eos": True, "stream": True,
                   "stream_options": {"include_usage": True}}).encode()
done, errs, lock = [], [], threading.Lock()
stop = time.monotonic() + seconds


def call():
    t0 = time.monotonic(); first = None; tokens = 0
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if first is None and any((c.get("delta") or {}).get("content") for c in ev.get("choices", [])):
                first = time.monotonic()
            if ev.get("usage"):
                tokens = ev["usage"]["completion_tokens"]
    t1 = time.monotonic()
    return {"lat": t1 - t0, "ttft": (first or t1) - t0, "tokens": tokens, "end": t1,
            "decode": tokens / max(t1 - (first or t0), 1e-6)}


def run():
    while time.monotonic() < stop:
        try:
            r = call()
            with lock:
                done.append(r)
        except Exception as e:
            with lock:
                errs.append(str(e)[:120])
            time.sleep(2)


start = time.monotonic()
ts = [threading.Thread(target=run, daemon=True) for _ in range(clients)]
[t.start() for t in ts]
[t.join() for t in ts]
wall = max([r["end"] for r in done], default=time.monotonic()) - start


def pct(xs, p):
    return round(statistics.quantiles(xs, n=100)[p - 1], 2) if len(xs) > 1 else (round(xs[0], 2) if xs else None)


print(json.dumps({"label": label, "clients": clients, "requests": len(done), "errors": len(errs),
                  "last_err": errs[-1] if errs else "", "out_tok_s": round(sum(r["tokens"] for r in done) / wall, 1),
                  "lat_p50": pct([r["lat"] for r in done], 50), "lat_p95": pct([r["lat"] for r in done], 95),
                  "ttft_p50": pct([r["ttft"] for r in done], 50), "ttft_p95": pct([r["ttft"] for r in done], 95),
                  "decode_p50": pct([r["decode"] for r in done], 50)}), flush=True)

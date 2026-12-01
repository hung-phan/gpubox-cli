"""Spike R's helpers (task-endpoints plan Task 4): the calls it makes to the probe app through InvokeEndpoint and
InvokeEndpointWithResponseStream (SigV4 only: nothing public), the sequential watch of a loading copy, and the pure
functions that turn what was recorded into r.json's summaries and decision lines. The pure ones have offline
self-tests on the real run's record (test_r_offline.py); the AWS ones run only in the spike. Reuses spike V's helpers
(tests/spike/te/v.py): the multipart builder, the ModelError record, the cost and the CloudWatch reader."""

from __future__ import annotations

import json
import time
from typing import Any

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from tests.spike.perf.common import redact_cut
from tests.spike.te import v

# One call is never retried: botocore's `max_attempts` counts retries (1 means two attempts, which V's RT allows), so
# this sets the total. A retry would re-run /slow and re-queue behind a loading constructor. The read timeout is past
# SageMaker's 60 s and 8 min, so r.json records SageMaker's answers, not the client's own timeout.
RT = Config(read_timeout=600, connect_timeout=10, retries={"total_max_attempts": 1, "mode": "standard"})
PROMISE = 6_291_456  # InvokeEndpoint's documented payload cap: gpubox's promise for requests and replies (plan L32)
KEEP_BODY = 4096  # a 200's body is kept (for /echo, /state) only up to this; /big answers are measured, not kept
SLOW_200_S = 5.0  # a 200 slower than this waited (in Serve's queue, behind a loading constructor)
WAV = bytes(range(256)) * 40  # R1's file part: every byte value, CR and LF included, 10,240 bytes


def runtime(run):
    return run.session.client("sagemaker-runtime", config=RT)


def multipart() -> tuple[bytes, str]:
    """R1's form: a text field and a binary file part, as an OpenAI transcription upload sends them."""
    return v.multipart({"model": "x"}, ("a.wav", WAV, "audio/wav"))


def expected_fields() -> list[dict]:
    """What the probe's form_fields must find in `multipart()` if the body arrives unchanged."""
    return [
        {"name": "model", "filename": None, "type": "text/plain", "bytes": 1},
        {"name": "file", "filename": "a.wav", "type": "audio/wav", "bytes": len(WAV)},
    ]


# ---- AWS: one call each, recorded ----------------------------------------------------------------------------------


def invoke(rt, ep, ic, body: bytes, attrs: str, ctype="application/json", inference_id=None) -> dict:
    """One InvokeEndpoint: a 200's size (and its body when small), or the error as botocore returned it."""
    t0, extra = time.time(), ({"InferenceId": inference_id} if inference_id else {})
    try:
        r = rt.invoke_endpoint(
            EndpointName=ep, InferenceComponentName=ic, Body=body, ContentType=ctype, CustomAttributes=attrs, **extra
        )
        data = r["Body"].read()
        out = {"status": 200, "s": round(time.time() - t0, 2), "bytes": len(data)}
        return {**out, "body": data.decode(errors="replace")} if len(data) <= KEEP_BODY else out
    except ClientError as e:
        return {"s": round(time.time() - t0, 2), **v.error_record(e.response)}
    except BotoCoreError as e:  # a read timeout or a dropped connection: the client's view, recorded as such
        return {
            "status": None,
            "s": round(time.time() - t0, 2),
            "error": type(e).__name__,
            "detail": redact_cut(e, 300),
        }


def stream_error(e: Exception) -> dict:
    """An error while reading an event stream (EventStreamError: ModelStreamError, InternalStreamFailure) or the
    connection under it: its type, code and text (an event-stream error has no HTTP status of its own)."""
    err = (getattr(e, "response", None) or {}).get("Error", {})
    return {"error_at": "stream", "type": type(e).__name__, "code": err.get("Code"), "detail": redact_cut(e, 300)}


def part_sizes(sizes: list[int]) -> dict:
    return {"min": min(sizes), "max": max(sizes), "first": sizes[:5]} if sizes else {}


def invoke_stream(rt, ep, ic, body: bytes, attrs: str) -> dict:
    """One InvokeEndpointWithResponseStream: the PayloadParts' count, sizes and total, or where and how it failed."""
    t0 = time.time()
    try:
        r = rt.invoke_endpoint_with_response_stream(
            EndpointName=ep,
            InferenceComponentName=ic,
            Body=body,
            ContentType="application/json",
            CustomAttributes=attrs,
        )
    except ClientError as e:
        return {"error_at": "start", "s": round(time.time() - t0, 2), **v.error_record(e.response)}
    except BotoCoreError as e:
        return {"status": None, "error_at": "start", "s": round(time.time() - t0, 2), "error": type(e).__name__}
    sizes: list[int] = []
    first = None
    try:
        for event in r["Body"]:
            if b := event.get("PayloadPart", {}).get("Bytes", b""):
                first = first if first is not None else round(time.time() - t0, 2)
                sizes.append(len(b))
    except Exception as e:  # EventStreamError, or urllib3's own error under the event stream (botocore doesn't wrap it)
        return {
            "status": 200,
            **stream_error(e),
            "parts": len(sizes),
            "bytes": sum(sizes),
            "s": round(time.time() - t0, 2),
        }
    return {
        "status": 200,
        "s": round(time.time() - t0, 2),
        "first_part_s": first,
        "parts": len(sizes),
        "bytes": sum(sizes),
        "part_bytes": part_sizes(sizes),
    }


def wait_in_service(run, ic: str, deadline_s: int = 1800, poll_s: float = 3) -> dict:
    """sm.wait_ic with a 3 s poll: when the IC turned InService, by this machine's clock (`epoch`), to set against the
    copy's own constructor times."""
    from tests.spike import sm

    smc, t0 = run.session.client("sagemaker"), time.time()
    while time.time() - t0 < deadline_s:
        d = smc.describe_inference_component(InferenceComponentName=ic)
        if d["InferenceComponentStatus"] == "InService":
            return {
                "seconds": round(time.time() - t0, 1),
                "epoch": time.time(),
                "copies": d["RuntimeConfig"]["CurrentCopyCount"],
            }
        if d["InferenceComponentStatus"] == "Failed":
            raise RuntimeError(f"IC failed: {d.get('FailureReason')}\n{sm.tail_logs(run, ic)}")
        time.sleep(poll_s)
    raise TimeoutError(f"IC {ic} not InService after {deadline_s}s\n{sm.tail_logs(run, ic)}")


def copies_now(smc, ic: str) -> int:
    return smc.describe_inference_component(InferenceComponentName=ic)["RuntimeConfig"]["CurrentCopyCount"]


def entry(t: float, got: dict, copies: int | None = None) -> dict:
    """One watch call, as the timeline keeps it: a 200 names the copy that answered and its constructor times; any
    other answer keeps its whole record."""
    rec: dict[str, Any] = {"t": round(t, 1), "status": got["status"], "s": got["s"]}
    if copies is not None:
        rec["copies"] = copies
    if got["status"] == 200:
        try:
            doc = json.loads(got.get("body", ""))
            rec["copy"], rec["load"] = doc.get("copy"), doc.get("load")
        except ValueError:
            rec["body"] = redact_cut(got.get("body", ""), 200)
    else:
        rec["error"] = got
    return rec


def watch(run, ep, ic, seconds: float, *, copies_target: int | None = None, after_s: float = 0, cap_s: float = 0):
    """Call /echo every 2 s, one call at a time, for `seconds`: what a caller sees while a copy loads. With
    `copies_target`, read the IC's CurrentCopyCount at each call too, and go on until `after_s` past the call that
    first saw it (at least `seconds`, at most `cap_s`). Returns the timeline and when the target was first seen."""
    rt, smc, t0 = runtime(run), run.session.client("sagemaker"), time.time()
    calls: list[dict] = []
    reached = None
    while True:
        now = time.time() - t0
        if copies_target is None and now >= seconds:
            break
        if copies_target is not None and (
            now >= cap_s or (reached is not None and now >= max(seconds, reached + after_s))
        ):
            break
        copies = copies_now(smc, ic) if copies_target is not None else None
        if copies_target is not None and reached is None and copies is not None and copies >= copies_target:
            reached = now
        calls.append(entry(now, invoke(rt, ep, ic, b"{}", "route=/echo"), copies))
        time.sleep(2)
    return {"t0_epoch": t0, "copies_reached_s": None if reached is None else round(reached, 1), "timeline": calls}


def probe_log(run, ic: str) -> dict:
    """From the IC's CloudWatch log: the probe's constructor marks, the entrypoint's Ray Serve lines and the adapter's
    proxy timeouts (every copy's stream, oldest first), and each copy's first health check the adapter passed (one per
    log stream: FilterLogEvents doesn't order events across streams). Times are the log's (ms since the epoch)."""
    pattern = (
        '?"GPUBOX-PROBE" ?"Ray Serve is ready" ?"Waiting for Ray Serve" ?"Starting Ray Serve" ?"Timeout proxying" '
        '?"proxy timeout"'
    )
    lines = sorted(v.log_events(run, ic, pattern, limit=200), key=lambda e: e["timestamp"])
    logs, group = run.session.client("logs"), f"/aws/sagemaker/InferenceComponents/{ic}"
    try:
        streams = [s["logStreamName"] for s in logs.describe_log_streams(logGroupName=group)["logStreams"]]
    except ClientError as e:
        if e.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        streams = []
    first = []
    for i, name in enumerate(streams):
        got = logs.filter_log_events(logGroupName=group, logStreamNames=[name], filterPattern='"Health check passed"')
        if got["events"]:
            first.append({"stream": i, "t": min(e["timestamp"] for e in got["events"])})
    return {
        "lines": [{"t": e["timestamp"], "message": redact_cut(e["message"].rstrip(), 300)} for e in lines],
        "first_health_check": first,
    }


# ---- pure: what the record says ------------------------------------------------------------------------------------


def error_kind(rec: dict) -> str:
    """The key of an error in `first_errors`: its status, and the container's own status when SageMaker gave one
    (424/0 is SageMaker's container timeout, 424/504 the adapter's), or the client error's name."""
    if rec.get("status") is None:
        return str(rec.get("error"))
    orig = rec.get("original_status")
    return f"{rec['status']}/{orig}" if orig is not None else str(rec["status"])


def summarize(watched: dict) -> dict:
    """A watch's record: how many calls, how many weren't 200 (and their share), the statuses, how many 200s waited
    (slower than SLOW_200_S), the first error of each kind as botocore returned it, and each copy's constructor times."""
    calls = watched["timeline"]
    errors = [c["error"] for c in calls if c["status"] != 200]
    first: dict[str, dict] = {}
    for e in errors:
        first.setdefault(error_kind(e), e)
    loads = {c["copy"]: c["load"] for c in calls if c.get("copy")}
    return {
        "calls": len(calls),
        "non_200": len(errors),
        "share": round(len(errors) / len(calls), 3) if calls else None,
        "statuses": sorted({error_kind(c["error"]) if c["status"] != 200 else "200" for c in calls}),
        "slow_200": sum(1 for c in calls if c["status"] == 200 and c["s"] > SLOW_200_S),
        "first_errors": first,
        "copies_seen": loads,
        **watched,
    }


def loading_gap(summary: dict, in_service_epoch: float, before: set[str] | frozenset[str] = frozenset()) -> dict:
    """For each copy the watch saw that wasn't in `before`: how long its constructor ran on after the copy was put in
    service (`in_service_epoch`, this machine's clock; the copy's times are the container's)."""
    return {
        copy: round(load["ready"] - in_service_epoch, 1)
        for copy, load in summary["copies_seen"].items()
        if copy not in before and load and "ready" in load
    }


def largest_ok(sizes: dict, api: str) -> int | None:
    ok = [int(n) for n, got in sizes.items() if got[api].get("status") == 200 and "error_at" not in got[api]]
    return max(ok) if ok else None


def response_cap(sizes: dict, promise: int = PROMISE) -> dict:
    """R2 (iii): the largest size that came back 200 on each API, and the cap gpubox promises: PROMISE, unless both
    APIs failed at or below it, then the largest size that passed on either."""
    largest = {api: largest_ok(sizes, api) for api in ("invoke", "stream")}
    held = any(n is not None and n >= promise for n in largest.values())
    passing = [n for n in largest.values() if n is not None]
    return {
        "largest_200": largest,
        "promise_held": held,
        "cap": promise if held else (max(passing) if passing else None),
    }


def multipart_passes(r1: dict) -> bool:
    return (
        bool(r1.get("same_bytes") and r1.get("same_sha256") and r1.get("same_content_type"))
        and r1.get("fields") == expected_fields()
    )


def abandoned(slow: dict) -> str:
    """What happened to /slow's sleeps once their callers had their answer: `cancelled`, `ran-to-end` or `mixed`
    (app_state counts the copy's finished and cancelled sleeps)."""
    state = slow.get("app_state") or {}
    fin, can = state.get("finished", 0), state.get("cancelled", 0)
    if can and not fin:
        return "cancelled"
    if fin and not can:
        return "ran-to-end"
    return "mixed" if fin or can else "unknown"


def loading_answers(*summaries: dict) -> list[dict]:
    """What a request that waited on a loading copy got: each distinct error, by kind, with its time and text."""
    out, seen = [], set()
    for s in summaries:
        for kind, e in s.get("first_errors", {}).items():
            if kind not in seen:
                seen.add(kind)
                out.append(
                    {
                        "kind": kind,
                        "status": e.get("status"),
                        "code": e.get("code"),
                        "original_status": e.get("original_status"),
                        "s": e.get("s"),
                        "message": redact_cut(e.get("message", e.get("error", "")), 200),
                    }
                )
    return out


def inference_id_reached(rec: dict) -> bool:
    """The app echoed the InferenceId that was sent: a value, and the same one (two missing values aren't a match)."""
    return rec.get("sent") is not None and rec.get("echoed") == rec["sent"]


def decisions(result: dict) -> dict:
    """The decision lines Tasks 8, 14 and 15 read, computed from the record."""
    r1, r2 = result.get("r1", {}), result.get("r2", {})
    b58 = r2.get("backend_58", {})
    stream70 = r2.get("slow_70s", {}).get("stream", {})
    return {
        "multipart_passes": multipart_passes(r1),
        "response_cap": response_cap(r2["sizes"]) if "sizes" in r2 else None,
        "buffered_parts": r2.get("one_part", {}).get("parts"),
        "stream_past_60s": stream70.get("status") == 200 and "error_at" not in stream70 and stream70.get("s", 0) > 60,
        "loading_answers": loading_answers(*(r2[k] for k in ("start_errors", "scale_out_errors") if k in r2)),
        "loading_answers_backend_58": loading_answers(b58["start_errors"]) if "start_errors" in b58 else None,
        "abandoned": {
            "default_timeout": abandoned(r2["slow_70s"]) if "slow_70s" in r2 else None,
            "backend_58": abandoned(b58["slow_70s"]) if "slow_70s" in b58 else None,
        },
        "scale_out_errors": r2["scale_out_errors"]["non_200"] > 0 if "scale_out_errors" in r2 else None,
        "inference_id_reaches_container": inference_id_reached(r2["inference_id"]) if "inference_id" in r2 else None,
    }

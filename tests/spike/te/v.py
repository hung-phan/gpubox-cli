"""Spike V's helpers (task-endpoints plan Task 3): the env and bodies it sends, the calls it makes through
InvokeEndpoint (SigV4 only: nothing public), how it reads streams and the IC's CloudWatch log, and the planted code of
the R53 check. The pure helpers have offline self-tests (test_v_offline.py); the AWS ones run only in the spike."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import engines
from tests.spike.perf.common import ACCOUNT_ID, PUBLIC_ACCOUNTS, redact_cut

if TYPE_CHECKING:
    from collections.abc import Iterable

# One call is never retried (a retry would run the generation again) and reads past SageMaker's own 60 s and 8 min, so
# the spike records SageMaker's answer, not the client's timeout. 40 connections: the timeout storm sends 32 at once.
RT = Config(
    read_timeout=600, connect_timeout=10, retries={"max_attempts": 1, "mode": "standard"}, max_pool_connections=40
)
QUIET = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1"}
# gpubox's settings on every vLLM container (R53 extended: no requirements.txt auto-install; the image's telemetry
# switch from r0.json, which plan's Task 10 vllm_env sets). No CUSTOM_*, SUPERVISOR_*, PROCESS_* or SAGEMAKER_* env.
GPUBOX_SAFE = {"STANDARD_AUTO_INSTALL_REQ": "false", engines.VllmCaps.load().telemetry_opt_out: "true"}
# Existing directories an empty-SAGEMAKER_MODEL_PATH render could name (the planted model.py lists them); else ABSENT.
EMPTY_DIR_CANDIDATES = ("/srv", "/mnt", "/media")
ABSENT_DIR = "/opt/ml/gpubox-no-model-code"
MARK = "GPUBOX-R53"
WHEEL = "gpubox_r53_mark-0.0.1-py3-none-any.whl"
STATS = re.compile(
    r"Avg generation throughput: (?P<gen>[\d.]+) tokens/s, Running: (?P<running>\d+) reqs, Waiting: (?P<waiting>\d+) reqs"
)
CAPACITY = re.compile(
    r"InsufficientInstanceCapacity|InsufficientCapacity|Unable to provision requested ML compute", re.I
)
INTERNALS = ("/opt/ml", "AWS_", "SM_VLLM_", "arn:aws")  # container internals no route should hand back


def vllm_env(name: str, model_id: str, extra: dict | None = None) -> dict:
    return {
        "SM_VLLM_MODEL": "/opt/ml/model",
        "SM_VLLM_SERVED_MODEL_NAME": json.dumps([name, model_id]),
        "SM_VLLM_MAX_MODEL_LEN": "8192",
        "SM_VLLM_GPU_MEMORY_UTILIZATION": "0.90",
        **QUIET,
        **GPUBOX_SAFE,
        **(extra or {}),
    }


def multipart(fields: dict, file: tuple[str, bytes, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{val}\r\n'.encode()
        for k, val in fields.items()
    )
    name, data, ctype = file
    out += (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'
        ).encode()
        + data
        + f"\r\n--{boundary}--\r\n".encode()
    )
    return out, f"multipart/form-data; boundary={boundary}"


def sse_summary(parts: list[bytes]) -> dict:
    raw = b"".join(parts)
    return {
        "parts": len(parts),
        "parts_not_ending_on_event": sum(1 for p in parts if not p.endswith(b"\n\n")),
        "events": raw.count(b"\n\n"),
        "done": b"[DONE]" in raw,
    }


def container_status(r: dict) -> int | None:
    """The model container's own status: a ModelError's OriginalStatusCode, else the call's (None: no answer)."""
    return r.get("original_status") or r.get("status")


def vllm_stats(events: list[dict]) -> list[dict]:
    """vLLM's periodic engine-stats log lines (on by default every 10 s while the engine works)."""
    out = []
    for e in events:
        if m := STATS.search(e["message"]):
            out.append(
                {
                    "t": e.get("timestamp"),
                    "running": int(m["running"]),
                    "waiting": int(m["waiting"]),
                    "gen_tok_s": float(m["gen"]),
                }
            )
    return out


def foreign(text: str, canaries: list[str]) -> list[str]:
    """What a response holds that isn't its own: another request's canary, or container internals."""
    return [c for c in canaries if c in text] + [i for i in INTERNALS if i in text]


def capacity_failure(message: str) -> bool:
    return bool(CAPACITY.search(message))


def cost_usd(seconds: float, rate: float) -> float:
    return round(seconds / 3600 * rate, 2)


def blobs_clean(blobs: list[str]) -> bool:
    """No non-public 12-digit account ID inside base64 payloads (redact can't reach into them without breaking the
    event stream's CRCs, so a dirty one is refused instead)."""
    for b in blobs:
        text = base64.b64decode(b).decode("latin-1")
        if any(m.group(0) not in PUBLIC_ACCOUNTS for m in ACCOUNT_ID.finditer(text)):
            return False
    return True


def cosine(a: list[float], b: list[float]) -> float:
    return round(sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b)), 6)


def v2_vectors(body: str) -> list[list[float]]:
    """The float vectors of a Cohere-shape /v2/embed answer (`embeddings.float`), else none."""
    try:
        return json.loads(body).get("embeddings", {}).get("float", []) or []
    except (ValueError, AttributeError):
        return []


def created_since(created: list[tuple[str, str]], start: int, kind: str = "inference-component") -> list[str]:
    """The `kind` resources a run recorded from position `start` on: by position, because a name comes back after a
    delete (run 1's bug tracked live ICs by name and missed a reused one)."""
    return [name for k, name in created[start:] if k == kind]


def call_kind(status: int | None) -> str:
    """How the container answered a call: `answered` (2xx), `invalid` (400/422: the body didn't validate, so the call
    vets nothing about the route), `refused` (any other status), `none` (no answer)."""
    if status is None:
        return "none"
    if 200 <= status < 300:
        return "answered"
    return "invalid" if status in {400, 422} else "refused"


def raw_fixture(ok: list[str], cut: list[str], cut_stream: dict) -> dict:
    """v-stream-raw.json: the whole stream in `ok`, and in `cut` the recording of the stream whose IC was deleted, but
    only if it really broke. A drained stream (it reached [DONE], as run 1's did) is not a cut: `cut` is empty, with a
    note of what happened (the 2.5 MB complete recording isn't kept)."""
    if not cut_stream.get("done_seen") or cut_stream.get("ended") != "complete":
        return {"ok": ok, "cut": cut}
    note = (
        f"No cut recording: the IC was deleted {cut_stream.get('cut_at_s')} s into the stream, and SageMaker drained "
        f"it: it ran to [DONE] in {cut_stream.get('s')} s ({cut_stream.get('chunks')} chunks, "
        f"{cut_stream.get('bytes')} bytes; error event: {'yes' if cut_stream.get('error_event') else 'none'}). A "
        "complete stream is not a cut, so it isn't kept. "
        "See v.json a.cut_stream."
    )
    return {"ok": ok, "cut": [], "cut_note": note}


def clip(r: dict, n: int = 2000) -> dict:
    """A call's record for the evidence file: its body cut to `n` characters (the call itself keeps all of it)."""
    return {**r, "body": redact_cut(r["body"], n)} if "body" in r else dict(r)


def wanted_sections(value: str, every: tuple[str, ...]) -> tuple[str, ...]:
    """GPUBOX_SPIKE_V_SECTIONS: a comma list of sections to (re)run, in run order; empty means all of them."""
    names = [n.strip() for n in value.split(",") if n.strip()]
    if unknown := [n for n in names if n not in every]:
        raise ValueError(f"unknown sections: {', '.join(unknown)}")
    return tuple(n for n in every if n in names) if names else every


def union_observed(runs: list[dict]) -> dict:
    """Detailed observability over several runs: every namespace and metric any run saw; `series` counts the union."""
    found: dict[str, dict[str, list[str]]] = {}
    for r in runs:
        for ns, metrics in r.get("namespaces", {}).items():
            found.setdefault(ns, {}).update(metrics)
    return {
        "namespaces": {ns: dict(sorted(ms.items())) for ns, ms in sorted(found.items())},
        "series": sum(len(ms) for ms in found.values()),
    }


# The planted files of the R53 check. Each writes one line to the container log (stderr) if it runs, and nothing else:
# no socket, no file outside its own install. model.py also writes read-only facts about the container (installed
# vLLM plugin entry points, VLLM_PLUGINS, which candidate dirs exist and are empty, the GPU).
MODEL_PY = '''"""gpubox spike V (R53): a planted model.py. If the hosting library imports it, it writes its mark."""
import json
import os
import subprocess
import sys
from importlib import metadata

NONCE = "{nonce}"
DIRS = {dirs!r}


def _inventory():
    groups = {{}}
    for dist in metadata.distributions():
        for ep in dist.entry_points:
            if ep.group.startswith("vllm."):
                groups.setdefault(ep.group, []).append(ep.name + "=" + ep.value)
    dirs = {{d: (sorted(os.listdir(d))[:20] if os.path.isdir(d) else None) for d in DIRS}}
    try:
        q = ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]
        gpu = subprocess.run(q, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        gpu = "unavailable: " + type(e).__name__
    return {{"entry_points": {{k: sorted(v) for k, v in groups.items()}}, "VLLM_PLUGINS": os.environ.get("VLLM_PLUGINS"),
            "dirs": dirs, "gpu": gpu, "uid": os.getuid(), "python": sys.version.split()[0]}}


sys.stderr.write("{mark} nonce=" + NONCE + " model.py ran pid=" + str(os.getpid()) + "\\n")
sys.stderr.write("{mark} nonce=" + NONCE + " inventory " + json.dumps(_inventory(), sort_keys=True)[:20000] + "\\n")
sys.stderr.flush()
'''


def _wheel(nonce: str) -> bytes:
    """A pure wheel whose only file is a .pth: once installed, every interpreter start writes the mark."""
    pth = (
        f'import sys; sys.stderr.write("{MARK} nonce={nonce} requirements.txt was installed: a .pth from requirements/ '
        f'ran pid=" + str(__import__("os").getpid()) + "\\n")\n'
    ).encode()
    info = "gpubox_r53_mark-0.0.1.dist-info"
    files = {
        "gpubox_r53_mark.pth": pth,
        f"{info}/METADATA": b"Metadata-Version: 2.1\nName: gpubox-r53-mark\nVersion: 0.0.1\n",
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: gpubox-spike-v\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }

    def digest(data: bytes) -> str:
        return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()

    record = "".join(f"{n},sha256={digest(d)},{len(d)}\n" for n, d in files.items()) + f"{info}/RECORD,,\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in [*files.items(), (f"{info}/RECORD", record.encode())]:
            z.writestr(zipfile.ZipInfo(n, date_time=(2026, 10, 14, 0, 0, 0)), d)
    return buf.getvalue()


def planted(nonce: str) -> dict[str, bytes]:
    """model-dir relative path -> bytes. requirements.txt is offline-only (`--no-index`): the hosting library adds
    `--find-links <model dir>/requirements` itself, so an install needs nothing from the network it doesn't have."""
    dirs = (*EMPTY_DIR_CANDIDATES, "/opt/ml", "/opt/ml/model")
    return {
        "model.py": MODEL_PY.format(nonce=nonce, mark=MARK, dirs=dirs).encode(),
        "requirements.txt": b"--no-index\ngpubox-r53-mark==0.0.1\n",
        f"requirements/{WHEEL}": _wheel(nonce),
    }


def marks(events: list[dict], nonce: str) -> dict:
    """What ran, from the IC's log: the planted model.py, the planted wheel's .pth, and the supervisor's own install
    lines (model_hosting_container_standards dependency_manager and standard_supervisor)."""
    mine = f"{MARK} nonce={nonce} "
    msgs = [e["message"] for e in events]
    inventory = None
    for m in msgs:
        if mine + "inventory " in m:
            inventory = json.loads(m.split(mine + "inventory ", 1)[1].strip())
    return {
        "model_py": sum(mine + "model.py ran" in m for m in msgs),
        "pth": sum(mine + "requirements.txt was installed" in m for m in msgs),
        "install_started": sum("Installing dependencies from" in m for m in msgs),
        "install_done": sum("Dependency installation completed successfully" in m for m in msgs),
        "install_failed": sum("Dependency installation failed" in m for m in msgs),
        "install_disabled": sum("Automatic requirements installation disabled" in m for m in msgs),
        "inventory": inventory,
    }


def pick_empty_dir(dirs: dict) -> tuple[str, bool]:
    """The empty-dir copy's SAGEMAKER_MODEL_PATH, from the planted model.py's inventory (dir -> its listing, None if
    absent): the first candidate that exists and is empty, else a dir that doesn't exist. Also: whether one was."""
    found = next((d for d in EMPTY_DIR_CANDIDATES if dirs.get(d) == []), None)
    return found or ABSENT_DIR, found is not None


# ---- AWS: InvokeEndpoint (SigV4), the IC's CloudWatch log --------------------------------------------------------


def runtime(run):
    return run.session.client("sagemaker-runtime", config=RT)


def body_text(chunks: Iterable[bytes]) -> str:
    """A response body, every chunk of it, as text. Never cut: callers parse it (run 1's `call()` cut at 20 000
    characters, and two 1024-dim embeddings are longer); `clip` cuts only what is stored."""
    return b"".join(chunks).decode(errors="replace")


def error_record(resp: dict) -> dict:
    """A failed InvokeEndpoint's record, from botocore's parsed error response: the ModelError fields, and whether a
    LogStreamArn came back, never the ARN itself (it names the account)."""
    return {
        "status": resp["ResponseMetadata"]["HTTPStatusCode"],
        "code": resp["Error"].get("Code"),
        "response_keys": sorted(resp),
        "original_status": resp.get("OriginalStatusCode"),
        "original_message": redact_cut(resp.get("OriginalMessage", ""), 500),
        "has_log_stream_arn": "LogStreamArn" in resp,
        "message": redact_cut(resp["Error"].get("Message", ""), 300),
    }


def call(run, ep, ic, body, attrs=None, content_type="application/json", rt=None) -> dict:
    """One InvokeEndpoint, recording the parsed ModelError fields (the evidence file is redacted as a whole)."""
    rt, t0 = rt or runtime(run), time.time()
    kw = {
        "EndpointName": ep,
        "InferenceComponentName": ic,
        "ContentType": content_type,
        "Body": body if isinstance(body, bytes) else json.dumps(body).encode(),
    }
    if attrs:
        kw["CustomAttributes"] = attrs
    try:
        r = rt.invoke_endpoint(**kw)
        return {"status": 200, "s": round(time.time() - t0, 2), "body": body_text(r["Body"].iter_chunks(1 << 16))}
    except ClientError as e:
        return {"s": round(time.time() - t0, 2), **error_record(e.response)}
    except BotoCoreError as e:  # a read timeout or a dropped connection: the client's view, recorded as such
        return {
            "status": None,
            "s": round(time.time() - t0, 2),
            "error": type(e).__name__,
            "detail": redact_cut(e, 300),
        }


def stream(run, ep, ic, body, attrs) -> tuple[dict, list[bytes]]:
    """InvokeEndpointWithResponseStream: the summary and the PayloadPart bytes."""
    rt, t0 = runtime(run), time.time()
    try:
        r = rt.invoke_endpoint_with_response_stream(
            EndpointName=ep,
            InferenceComponentName=ic,
            ContentType="application/json",
            CustomAttributes=attrs,
            Body=json.dumps(body).encode(),
        )
    except ClientError as e:
        return {
            "error_at": "start",
            "code": e.response["Error"].get("Code"),
            "keys": sorted(e.response),
            "original_status": e.response.get("OriginalStatusCode"),
            "original_message": redact_cut(e.response.get("OriginalMessage", ""), 300),
            "s": round(time.time() - t0, 2),
        }, []
    except BotoCoreError as e:
        return {"error_at": "start", "error": type(e).__name__, "detail": redact_cut(e, 300)}, []
    parts: list[bytes] = []
    first = None
    try:
        for event in r["Body"]:
            b = event.get("PayloadPart", {}).get("Bytes", b"")
            if b:
                first = first if first is not None else round(time.time() - t0, 2)
                parts.append(b)
    except (ClientError, BotoCoreError) as e:  # ModelStreamError / InternalStreamFailure arrive while iterating
        return {
            "error_at": "stream",
            "type": type(e).__name__,
            "detail": redact_cut(e, 300),
            "parts": len(parts),
            "s": round(time.time() - t0, 2),
        }, parts
    return {**sse_summary(parts), "first_part_s": first, "total_s": round(time.time() - t0, 2)}, parts


def raw_stream(run, ep, ic, body, attrs, cut=None) -> tuple[list[str], dict]:
    """The event stream's raw HTTP chunks (base64), unparsed, for Task 11's botocore-parser tests. `cut()` runs after
    the first chunk (it deletes the IC), so the recording ends the way a stream that breaks mid-way ends."""
    t0 = time.time()
    r = runtime(run).invoke_endpoint_with_response_stream(
        EndpointName=ep,
        InferenceComponentName=ic,
        ContentType="application/json",
        CustomAttributes=attrs,
        Body=json.dumps(body).encode(),
    )
    chunks: list[str] = []
    note: dict[str, Any] = {"ended": "complete"}
    raw = b""
    try:
        for chunk in r["Body"]._raw_stream.stream(4096):  # the bytes botocore's EventStream parses
            chunks.append(base64.b64encode(chunk).decode())
            raw += chunk
            if cut and len(chunks) == 1:
                note["cut_at_s"] = round(time.time() - t0, 2)
                cut()
    except Exception as e:  # the connection ending under the read: record how
        note = {**note, "ended": type(e).__name__, "detail": redact_cut(e, 300)}
    return chunks, {
        **note,
        "chunks": len(chunks),
        "bytes": len(raw),
        "done_seen": b"[DONE]" in raw,
        "error_event": b"ModelStreamError" in raw or b"InternalStreamFailure" in raw,
        "s": round(time.time() - t0, 2),
    }


def decode_rate(run, ep, ic, name: str, concurrency: int) -> float:
    """Aggregate output tokens per second over `concurrency` parallel 256-token generations."""
    body = {"model": name, "prompt": "Count slowly:", "max_tokens": 256, "ignore_eos": True}
    rt, t0 = runtime(run), time.time()
    with ThreadPoolExecutor(concurrency) as pool:
        got = list(pool.map(lambda _: call(run, ep, ic, body, "route=/v1/completions", rt=rt), range(concurrency)))
    tokens = sum(json.loads(g["body"])["usage"]["completion_tokens"] for g in got if g["status"] == 200)
    return round(tokens / (time.time() - t0), 1)


def first_ok(run, ep, ic, body, attrs, content_type="application/json", deadline_s=900) -> float:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if call(run, ep, ic, body, attrs, content_type)["status"] == 200:
            return round(time.time() - t0, 1)
        time.sleep(5)
    raise AssertionError(f"no 200 within {deadline_s} s of InService")


def page_events(pages: Iterable[dict], limit: int) -> list[dict]:
    """FilterLogEvents pages' events in order, every page until `limit` events: a page can be empty while the next
    token still leads to more (run 3's TEI log head came back empty when only the first page was read)."""
    out: list[dict] = []
    for page in pages:
        out += page["events"]
        if len(out) >= limit:
            break
    return out[:limit]


def head_lines(events: list[dict], lines: int) -> list[str]:
    """The first `lines` messages without the health checks (`GET /ping`), each cut to 300 characters."""
    kept = [redact_cut(e["message"].rstrip(), 300) for e in events if "GET /ping" not in e["message"]]
    return kept[:lines]


def log_events(run, ic: str, pattern: str | None = None, start_ms: int | None = None, limit: int = 20000) -> list[dict]:
    """The IC's CloudWatch log events (oldest first), all pages, optionally matching a filter pattern."""
    logs = run.session.client("logs")
    kw: dict[str, Any] = {"logGroupName": f"/aws/sagemaker/InferenceComponents/{ic}"}
    if pattern:
        kw["filterPattern"] = pattern
    if start_ms:
        kw["startTime"] = start_ms
    try:
        return page_events(logs.get_paginator("filter_log_events").paginate(**kw), limit)
    except ClientError as e:
        if e.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
    return []


def log_head(run, ic: str, lines: int = 60) -> list[str]:
    """The first lines of the IC's log (the engine's start), without the health checks."""
    return head_lines(log_events(run, ic, limit=2000), lines)


def wait_logs(run, ic: str, pattern: str, until, deadline_s: float = 120) -> list[dict]:
    """Poll the log (CloudWatch ingests with a lag) until `until(events)` holds or the deadline passes."""
    t0, events = time.time(), []
    while time.time() - t0 < deadline_s:
        events = log_events(run, ic, pattern)
        if until(events):
            return events
        time.sleep(10)
    return events


def copy_prefix(run, src: str, dst_key: str, extra: dict[str, bytes]) -> str:
    """Copy a staged model (s3://bucket/prefix/) to `spike/<run>/<dst_key>/` server-side, plus `extra` files: a
    throwaway copy the reaper deletes with the run (`spike/<run>/`), never the shared weights/ cache."""
    bucket, prefix = src[5:].split("/", 1)
    s3, dst = run.session.client("s3"), f"{run.prefix}{dst_key}/"
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            key = dst + o["Key"][len(prefix) :]
            s3.copy({"Bucket": bucket, "Key": o["Key"]}, bucket, key)
    for rel, data in extra.items():
        s3.put_object(Bucket=bucket, Key=dst + rel, Body=data)
    run.record("s3-prefix", f"s3://{bucket}/{run.prefix}")
    return f"s3://{bucket}/{dst}"


def ic_status(run, ic: str) -> dict:
    d = run.session.client("sagemaker").describe_inference_component(InferenceComponentName=ic)
    return {"status": d["InferenceComponentStatus"], "reason": redact_cut(d.get("FailureReason", ""), 300)}

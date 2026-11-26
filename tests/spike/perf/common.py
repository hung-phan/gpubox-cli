"""Shared helpers for the performance spikes PS1-PS4, PS8 and PS9. Plain boto3 and tests.spike.sm, as in M0; nothing
from gpubox runs in the request path.

Conventions:
- Run IDs are `perf-<item>-<hex>`, so tags are `gpubox:app=test-perf-...` and names `gpubox-perf-...` (the reaper's
  `gpubox-<run>` naming, which also keeps the operator role's `gpubox-*` scope).
- Weights are staged per run under `weights/test-perf-<run>/` (never the shared `weights/` cache) and checked again
  before every create.
- A per-run cost ledger (`.scratch/perf-ledger/<run>.json`) samples every live endpoint's instance count. Its upper
  bound bills at least one instance from CreateEndpoint until the endpoint is gone. `guard()` sums every run's
  ledger in this session and refuses to go past the $6 cap.
"""

from __future__ import annotations

import fcntl
import io
import itertools
import json
import os
import re
import secrets
import tarfile
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from tests.harness import testenv
from tests.spike import sm

# Test-account settings come from the environment (the controller's git-ignored .env), with tests/spike/sm.py's
# constants as the fallback. No account literal lives in this package.
ACCOUNT = os.environ.get("GPUBOX_AWS_ACCOUNT", sm.ACCOUNT)
REGION = os.environ.get("GPUBOX_AWS_REGION", sm.REGION)
PROFILE = os.environ.get("GPUBOX_AWS_PROFILE", sm.ADMIN_PROFILE)
# AWS-owned public image registries (DLC and HF images) may stay in evidence; any other 12-digit ID is redacted.
PUBLIC_ACCOUNTS = frozenset({"763104351884", "683313688378", "246618743249"})  # + us-west-2 TEI (M2c)
ACCOUNT_ID = re.compile(r"(?<!\d)\d{12}(?!\d)")
HERE = Path(__file__).resolve().parent
APPS = HERE / "apps"
PROBE = APPS / "probe" / "gpubox_probe.py"
EXAMPLES = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
EVIDENCE = Path("docs/spikes/perf")
RAW = EVIDENCE / "raw"
LEDGER_DIR = Path(".scratch/perf-ledger")
RATES = {"ml.c6i.xlarge": 0.204, "ml.g6.xlarge": 1.1267}  # design section 8's rates (us-east-1 on-demand)
CAP_USD = 6.0
STOP_USD = 5.6  # leave room to tear down whatever is still live
GLINER2 = (
    "fastino/gliner2-base-v1",
    "f9634218e53580c56edf0de97ca1a7d3f1c2354e",
    ["*.json", "*.safetensors", "spm.model", "encoder_config/*"],
)
QWEN = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", ["*.json", "*.safetensors", "*.txt"])
WEIGHTS_MOUNT = "/opt/ml/additional-model-data-sources/weights"  # M0 (d)
RAY_ENV = {"RAY_prestart_worker_first_driver": "0"}  # render.py's Ray env
CPU_IC = {"cpus": 2, "memory_mb": 4096}  # render.py CPU_IC
GPU_IC = {"cpus": 1, "memory_mb": 512, "gpus": 1}  # render.py GPU_IC
GPU_AMI = "al2023-ami-sagemaker-inference-gpu-4-1"
DIM = sm.DIM
CHAT = {"model": "qwen3-0.6b", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}


class CostCapError(RuntimeError):
    pass


def new_run(item: str) -> sm.Run:
    return sm.Run(run_id=f"perf-{item}-{secrets.token_hex(3)}", session=sm.session())


def bucket(run: sm.Run) -> str:
    return sm.stack_outputs(run.session)["BucketName"]


def now() -> float:
    return round(time.time(), 1)


# --- cost ledger --------------------------------------------------------------------------------------------------


class Ledger:
    """Instance-time for one run's endpoints, sampled every 20 s by a watcher thread."""

    def __init__(self, run: sm.Run) -> None:
        LEDGER_DIR.mkdir(parents=True, exist_ok=True)
        self.run, self.path, self.lock = run, LEDGER_DIR / f"{run.run_id}.json", threading.Lock()
        self.data: dict[str, Any] = {"run": run.run_id, "endpoints": {}}
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self._save()

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def open(self, endpoint: str, instance_type: str) -> None:
        with self.lock:
            self.data["endpoints"][endpoint] = {
                "type": instance_type,
                "rate": RATES[instance_type],
                "created": time.time(),
                "deleted": None,
                "seen": False,
                "samples": [[time.time(), None]],
            }
            self._save()

    def sample(self, endpoint: str, n: int | None) -> None:
        with self.lock:
            e = self.data["endpoints"].get(endpoint)
            if e and e["deleted"] is None:
                e["samples"].append([time.time(), n])
                e["seen"] = True
                self._save()

    def close(self, endpoint: str) -> None:
        with self.lock:
            e = self.data["endpoints"].get(endpoint)
            if e and e["deleted"] is None:
                e["deleted"] = time.time()
                self._save()

    def watch(self) -> None:
        smc = self.run.session.client("sagemaker")

        def loop() -> None:
            while not self.stop.wait(20):
                for ep, e in list(self.data["endpoints"].items()):
                    if e["deleted"] is not None:
                        continue
                    try:
                        d = smc.describe_endpoint(EndpointName=ep)
                        n = sum(v.get("CurrentInstanceCount", 0) for v in d.get("ProductionVariants", []))
                        self.sample(ep, n if d["EndpointStatus"] != "Creating" else None)
                    except ClientError as err:
                        # The entry is opened before CreateEndpoint returns, so "Could not find" means gone only once
                        # the endpoint has been seen (a sample in that window closed PS4's v3 entry 0.7 s after
                        # creation, and its 19.6 min went uncounted). finish() closes entries never seen.
                        if e.get("seen") and "Could not find" in err.response["Error"].get("Message", ""):
                            self.close(ep)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def finish(self) -> None:
        self.stop.set()
        for ep in list(self.data["endpoints"]):
            self.close(ep)

    def totals(self) -> dict:
        return totals(self.data)


def _endpoint_cost(e: dict, at: float) -> tuple[float, float]:
    """(upper bound, estimate) in USD for one endpoint's lifetime up to `at`.

    Upper bound: every interval billed at max(1, the counts at its two ends). Estimate: the observed counts (an
    unknown count, while the endpoint is Creating, counts as 1)."""
    end = e["deleted"] or at
    pts = [*e["samples"], [end, e["samples"][-1][1]]]
    upper = est = 0.0
    for (t1, n1), (t2, n2) in itertools.pairwise(pts):
        dt = max(0.0, min(t2, end) - t1) / 3600
        a, b = (1 if n1 is None else n1), (1 if n2 is None else n2)
        upper += dt * max(1, a, b)
        est += dt * max(a, b)
    return upper * e["rate"], est * e["rate"]


def totals(data: dict) -> dict:
    at, up, est, per = time.time(), 0.0, 0.0, {}
    for ep, e in data["endpoints"].items():
        u, s = _endpoint_cost(e, at)
        up, est = up + u, est + s
        per[ep] = {
            "type": e["type"],
            "minutes": round(((e["deleted"] or at) - e["created"]) / 60, 1),
            "upper_usd": round(u, 4),
            "estimate_usd": round(s, 4),
        }
    return {"upper_usd": round(up, 4), "estimate_usd": round(est, 4), "endpoints": per}


def session_totals() -> dict:
    """Every run's ledger in this session (other test processes included)."""
    out = {"upper_usd": 0.0, "estimate_usd": 0.0, "runs": {}}
    for p in sorted(LEDGER_DIR.glob("*.json")) if LEDGER_DIR.exists() else []:
        try:
            t = totals(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
        out["runs"][p.stem] = t
        out["upper_usd"] = round(out["upper_usd"] + t["upper_usd"], 4)
        out["estimate_usd"] = round(out["estimate_usd"] + t["estimate_usd"], 4)
    return out


def guard(projected_usd: float = 0.0, what: str = "") -> float:
    """Refuse a step that could take the session's upper bound past the cap (with room left to tear down)."""
    spent = session_totals()["upper_usd"]
    if spent + projected_usd > STOP_USD:
        raise CostCapError(
            f"cost guard: upper bound ${spent:.2f} + projected ${projected_usd:.2f} for {what or 'the next step'} "
            f"would pass ${STOP_USD:.2f} (cap ${CAP_USD:.2f})"
        )
    return spent


# --- evidence -----------------------------------------------------------------------------------------------------


def _local_identity() -> list[tuple[str, str]]:
    """This machine's hostname, home and user name (read at runtime, never stored), longest first."""
    import getpass
    import socket

    pairs = [(socket.gethostname(), "<client-host>"), (str(Path.home()), "~"), (getpass.getuser(), "<user>")]
    return [(a, b) for a, b in pairs if len(a) >= 4]


def redact_text(text: str) -> str:
    """Replace every non-public 12-digit AWS account ID with <account-id> (bucket names and ARNs included), and this
    machine's hostname, home directory and user name (they carry the user's alias)."""
    text = ACCOUNT_ID.sub(lambda m: m.group(0) if m.group(0) in PUBLIC_ACCOUNTS else "<account-id>", text)
    for value, placeholder in _local_identity():
        text = text.replace(value, placeholder)
    return text


def redact_cut(text: object, n: int) -> str:
    """`text` redacted, then cut to `n` characters, for every evidence field that is clipped. Never cut first: an
    account ID cut short is no longer 12 digits, so redact misses it (spike R's r.json kept 8 digits of one)."""
    return redact_text(str(text))[:n]


def redact(obj: Any) -> Any:
    """Redact strings structurally (numbers are never account IDs here, and JSON stays valid)."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {redact_text(str(k)): redact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    return obj


@contextmanager
def _evidence_lock():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with (EVIDENCE / ".lock").open("w", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def write_evidence(spike: str, part: str, result: dict) -> Path:
    """A complete result goes into `<spike>.json` under `part`. A run that errored goes to `<spike>-attempt<n>.json`,
    and the main file only points to it until a complete result replaces the pointer."""
    with _evidence_lock():
        main = EVIDENCE / f"{spike}.json"
        data = json.loads(main.read_text(encoding="utf-8")) if main.exists() else {}
        result = json.loads(json.dumps(result, default=str))  # plain JSON types before redaction
        if result.get("status") == "complete":
            data[part] = result
            path = main
        else:
            n = 1
            while (EVIDENCE / f"{spike}-attempt{n}.json").exists():
                n += 1
            path = EVIDENCE / f"{spike}-attempt{n}.json"
            path.write_text(json.dumps(redact({part: result}), indent=2, default=str) + "\n", encoding="utf-8")
            if data.get(part, {}).get("status") != "complete":
                data[part] = {"status": result.get("status"), "attempt": path.name, "error": result.get("error")}
        main.write_text(json.dumps(redact(data), indent=2, default=str) + "\n", encoding="utf-8")
        return path


def write_raw(name: str, payload: Any) -> str:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.json"
    plain = json.loads(json.dumps(payload, default=str))
    path.write_text(json.dumps(redact(plain), separators=(",", ":")) + "\n", encoding="utf-8")
    return str(path)


# --- staging ------------------------------------------------------------------------------------------------------


def weights_root(run: sm.Run) -> str:
    return f"weights/{run.app}/"


def stage_weights(run: sm.Run, repo: str, sha: str, allow: list[str], extra: dict[str, bytes] | None = None) -> str:
    """Copy one pinned HF snapshot (from the local HF cache) into this run's own weights prefix; manifest last."""
    from huggingface_hub import snapshot_download

    b, s3 = bucket(run), run.session.client("s3")
    run.record("s3-prefix", f"s3://{b}/{weights_root(run)}")
    prefix = f"{weights_root(run)}{repo.replace('/', '--')}/{sha}/"
    local = Path(snapshot_download(repo, revision=sha, allow_patterns=allow))
    # The HF cache itself lives under ~/.cache: filter only below the snapshot root.
    files = sorted(p for p in local.rglob("*") if p.is_file() and ".cache" not in p.relative_to(local).parts)
    if not files:
        raise RuntimeError(f"no files to stage from {local}")
    tag = f"gpubox:app={run.app}"
    for p in files:
        s3.upload_file(str(p), b, prefix + p.relative_to(local).as_posix(), ExtraArgs={"Tagging": tag})
    names = [p.relative_to(local).as_posix() for p in files]
    for name, data in (extra or {}).items():
        s3.put_object(Bucket=b, Key=prefix + name, Body=data, Tagging=tag)
        names.append(name)
    manifest = {"repo": repo, "sha": sha, "files": sorted(names)}
    s3.put_object(Bucket=b, Key=prefix + "gpubox-manifest.json", Body=json.dumps(manifest).encode(), Tagging=tag)
    return f"s3://{b}/{prefix}"


def check_weights(run: sm.Run, uri: str) -> int:
    """Every staged object is still there (re-checked before each create). Returns the file count."""
    b, prefix = uri[5:].split("/", 1)
    s3 = run.session.client("s3")
    manifest = json.loads(s3.get_object(Bucket=b, Key=prefix + "gpubox-manifest.json")["Body"].read())
    present = set()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=prefix):
        present |= {o["Key"][len(prefix) :] for o in page.get("Contents", [])}
    missing = [f for f in manifest["files"] if f not in present]
    if not manifest["files"] or not any(f.endswith((".safetensors", ".bin")) for f in manifest["files"]):
        raise RuntimeError(f"staged weights under {uri} have no weight files: {manifest['files']}")
    if missing:
        raise RuntimeError(f"staged weights missing under {uri}: {missing[:5]}")
    return len(manifest["files"])


def upload_app(run: sm.Run, app_dir: Path, name: str = "bundle") -> str:
    """The app bundle as a Gzip S3Object under spike/<run>/ (reaped with the run), with the PS3 probe at its root."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(Path(app_dir).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                tar.add(p, arcname=p.relative_to(app_dir).as_posix())
        tar.add(PROBE, arcname=PROBE.name)
    b, key = bucket(run), f"{run.prefix}{name}.tar.gz"
    run.session.client("s3").put_object(Bucket=b, Key=key, Body=buf.getvalue())
    run.record("s3-prefix", f"s3://{b}/{run.prefix}")
    return f"s3://{b}/{key}"


def gliner2_model(run: sm.Run, suffix: str, bundle_uri: str, weights_uri: str, env: dict | None = None) -> str:
    """A gpubox-shaped GLiNER2 Model (render.py's Ray container) for the variant app."""
    check_weights(run, weights_uri)
    repo, sha, _ = GLINER2
    return sm.create_model(
        run,
        suffix,
        sm.image("ray-cpu"),
        env={
            "GPUBOX_MODEL_ID": repo,
            "GPUBOX_REVISION": sha,
            "GPUBOX_WEIGHTS": WEIGHTS_MOUNT,
            **RAY_ENV,
            **(env or {}),
        },
        data={"S3Uri": bundle_uri, "S3DataType": "S3Object", "CompressionType": "Gzip"},
        extra=[
            {
                "ChannelName": "weights",
                "S3DataSource": {"S3Uri": weights_uri, "S3DataType": "S3Prefix", "CompressionType": "None"},
            }
        ],
    )


# --- endpoints ----------------------------------------------------------------------------------------------------


def endpoint_config(
    run: sm.Run,
    suffix: str,
    instance_type: str,
    *,
    max_instances: int = 1,
    ami: str | None = None,
    metrics: dict | None = None,
) -> str:
    testenv.require_held([instance_type], max_instances)
    name = run.name(suffix)
    variant: dict = {
        "VariantName": "AllTraffic",
        "InstanceType": instance_type,
        "InitialInstanceCount": 1,
        "ManagedInstanceScaling": {
            "Status": "ENABLED",
            "MinInstanceCount": 0,
            "MaxInstanceCount": max_instances,
            "ScaleInPolicy": {"Strategy": "IDLE_RELEASE"},
        },
        "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
    }
    if ami:
        variant["InferenceAmiVersion"] = ami
    kw: dict = {
        "EndpointConfigName": name,
        "ExecutionRoleArn": sm.stack_outputs(run.session)["RuntimeRoleArn"],
        "ProductionVariants": [variant],
        "Tags": run.tags(),
    }
    if metrics:
        kw["MetricsConfig"] = metrics
    run.session.client("sagemaker").create_endpoint_config(**kw)
    run.record("endpoint-config", name)
    return name


def endpoint(run: sm.Run, ledger: Ledger, config: str, instance_type: str, suffix: str = "") -> str:
    name = run.name(suffix)
    ledger.open(name, instance_type)
    run.session.client("sagemaker").create_endpoint(EndpointName=name, EndpointConfigName=config, Tags=run.tags())
    run.record("endpoint", name)
    return name


def instances(run: sm.Run, ep: str) -> int:
    d = run.session.client("sagemaker").describe_endpoint(EndpointName=ep)
    return sum(v.get("CurrentInstanceCount", 0) for v in d.get("ProductionVariants", []))


def ic_state(run: sm.Run, ic: str) -> dict:
    d = run.session.client("sagemaker").describe_inference_component(InferenceComponentName=ic)
    rc = d.get("RuntimeConfig", {})
    return {
        "status": d["InferenceComponentStatus"],
        "current": rc.get("CurrentCopyCount"),
        "desired": rc.get("DesiredCopyCount"),
    }


def wait_for(fn, deadline_s: float, poll_s: float, what: str):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        out = fn()
        if out:
            return out
        time.sleep(poll_s)
    raise TimeoutError(f"{what} not reached after {deadline_s:.0f}s")


_RUNTIME: dict[int, Any] = {}


def runtime(session) -> Any:
    """One runtime client per session (sm.invoke builds a new client, and a new TLS handshake, per call), with
    retries off so every 400/424 a wake poll sees is recorded as it happened."""
    from botocore.config import Config

    key = id(session)
    if key not in _RUNTIME:
        _RUNTIME[key] = session.client(
            "sagemaker-runtime",
            config=Config(
                retries={"total_max_attempts": 1, "mode": "standard"}, read_timeout=70, max_pool_connections=16
            ),
        )
    return _RUNTIME[key]


def invoke_json(run: sm.Run, ep: str, ic: str, body: dict, attrs: str | None = None) -> tuple[int, Any]:
    from botocore.exceptions import BotoCoreError

    kw: dict[str, Any] = {
        "EndpointName": ep,
        "InferenceComponentName": ic,
        "Body": json.dumps(body).encode(),
        "ContentType": "application/json",
    }
    if attrs:
        kw["CustomAttributes"] = attrs
    try:
        raw_body = runtime(run.session).invoke_endpoint(**kw)["Body"].read()
        code = 200
    except ClientError as e:
        code = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
        raw_body = e.response.get("Error", {}).get("Message", "").encode()
    except BotoCoreError as e:
        return 0, f"{type(e).__name__}: {e}"[:300]
    try:
        return code, json.loads(raw_body)
    except (ValueError, TypeError):
        return code, raw_body[:300].decode(errors="replace")


def first_ok(run: sm.Run, ep: str, ic: str, body: dict, *, deadline_s: float = 900, interval: float = 2.0) -> dict:
    """Poll until one 200 (a fresh copy can answer 424 "loading" after the IC is InService)."""
    t0, codes = time.time(), Counter()
    while time.time() - t0 < deadline_s:
        code, out = invoke_json(run, ep, ic, body)
        codes[code] += 1
        if code == 200:
            return {"first_ok_s": round(time.time() - t0, 1), "codes": dict(codes), "body": out}
        if "load-failed" in str(out):  # the app says it will never load: stop now
            raise RuntimeError(f"{ic} failed to load its model: {str(out)[:400]}")
        time.sleep(interval)
    raise TimeoutError(f"no 200 from {ic} after {deadline_s}s: {dict(codes)}")


def drain(run: sm.Run, ic: str, deadline_s: float = 1800) -> float:
    """Set 0 copies explicitly (as `gpubox stop` does) and wait until the IC is back InService at 0."""
    smc, t0 = run.session.client("sagemaker"), time.time()
    wait_for(lambda: ic_state(run, ic)["status"] == "InService", deadline_s, 10, f"{ic} InService before drain")
    smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 0})
    time.sleep(10)
    wait_for(
        lambda: (st := ic_state(run, ic))["status"] == "InService" and st["current"] == 0,
        deadline_s,
        10,
        f"{ic} at 0 copies",
    )
    return round(time.time() - t0, 1)


def wait_instances(run: sm.Run, ep: str, n: int, deadline_s: float, ledger: Ledger | None = None) -> float:
    t0 = time.time()

    def check() -> bool:
        k = instances(run, ep)
        if ledger:
            ledger.sample(ep, k)
        return k == n

    wait_for(check, deadline_s, 20, f"{ep} at {n} instances")
    return round(time.time() - t0, 1)


def set_alarm_ok(run: sm.Run, alarm: str) -> None:
    """Reset our own wake alarm, so the next 400 is a fresh OK->ALARM transition (CloudWatch re-runs Auto Scaling
    actions every period while an alarm stays in ALARM, which would undo a drain)."""
    run.session.client("cloudwatch").set_alarm_state(AlarmName=alarm, StateValue="OK", StateReason="perf spike reset")


def alarm_transitions(run: sm.Run, alarm: str, since: float) -> list[dict]:
    from datetime import datetime, timezone

    cw = run.session.client("cloudwatch")
    out = []
    for page in cw.get_paginator("describe_alarm_history").paginate(
        AlarmName=alarm, HistoryItemType="StateUpdate", StartDate=datetime.fromtimestamp(since - 5, tz=timezone.utc)
    ):
        for h in page["AlarmHistoryItems"]:
            data = json.loads(h.get("HistoryData", "{}"))
            out.append(
                {
                    "t": round(h["Timestamp"].timestamp() - since, 1),
                    "from": data.get("oldState", {}).get("stateValue"),
                    "to": data.get("newState", {}).get("stateValue"),
                    "reason": data.get("newState", {}).get("stateReason", "")[:200],
                }
            )
    return sorted(out, key=lambda x: x["t"])


def scaling_activities(run: sm.Run, ic: str, since: float) -> list[dict]:
    aas, out = run.session.client("application-autoscaling"), []
    for page in aas.get_paginator("describe_scaling_activities").paginate(
        ServiceNamespace="sagemaker", ResourceId=f"inference-component/{ic}", ScalableDimension=DIM
    ):
        for a in page["ScalingActivities"]:
            start = a["StartTime"].timestamp()
            if start < since - 5:
                continue
            out.append(
                {
                    "start": round(start - since, 1),
                    "end": round(a["EndTime"].timestamp() - since, 1) if a.get("EndTime") else None,
                    "status": a.get("StatusCode"),
                    "cause": a.get("Cause", "")[:300],
                    "description": a.get("Description", "")[:200],
                    "message": a.get("StatusMessage", "")[:200],
                }
            )
    return sorted(out, key=lambda x: x["start"])


def wake(
    run: sm.Run,
    ep: str,
    ic: str,
    body: dict,
    *,
    path: str,
    interval: float,
    deadline_s: float,
    alarm: str | None = None,
    ledger: Ledger | None = None,
) -> dict:
    """From 0 copies: send one request (expect 400 no capacity). For `explicit`, call
    UpdateInferenceComponentRuntimeConfig(1) at once, as gpubox's proxy would; for `alarm`, only keep polling. Poll
    every `interval` s until the first 200. Records when the instance count, the copy count and the IC status
    changed, then the alarm's transitions and Application Auto Scaling's activities, all relative to the first 400."""
    smc = run.session.client("sagemaker")
    t0 = time.time()
    code, msg = invoke_json(run, ep, ic, body)
    out: dict[str, Any] = {"path": path, "first_status": code, "first_message": str(msg)[:200], "t0": t0}
    if path == "explicit":
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        out["update_call_s"] = round(time.time() - t0, 2)
    events: list[dict] = []
    last: dict = {}
    codes: Counter = Counter()
    next_describe = 0.0
    while time.time() - t0 < deadline_s:
        if time.time() >= next_describe:
            st = ic_state(run, ic)
            n = instances(run, ep)
            if ledger:
                ledger.sample(ep, n)
            cur = {"ic_status": st["status"], "current": st["current"], "desired": st["desired"], "instances": n}
            if cur != last:
                events.append({"t": round(time.time() - t0, 1), **cur})
                last = cur
            next_describe = time.time() + 5
        code, _ = invoke_json(run, ep, ic, body)
        codes[code] += 1
        if code == 200:
            out["first_200_s"] = round(time.time() - t0, 1)
            break
        time.sleep(interval)
    out.update(events=events, codes=dict(codes))
    if "first_200_s" not in out:
        raise TimeoutError(f"wake ({path}) found no 200 after {deadline_s}s: {dict(codes)}; {events[-3:]}")
    time.sleep(5)
    if alarm:
        out["alarm"] = alarm_transitions(run, alarm, t0)
    out["scaling"] = scaling_activities(run, ic, t0)
    return out


def phases(w: dict) -> dict:
    """The wake's phase times from its events (seconds after the first 400)."""

    def first(pred) -> float | None:
        return next((e["t"] for e in w["events"] if pred(e)), None)

    to_alarm = next((a["t"] for a in w.get("alarm", []) if a["to"] == "ALARM"), None)
    scale = next((a["start"] for a in w.get("scaling", []) if "1" in a.get("description", "")), None)
    return {
        "alarm_in_alarm_s": to_alarm,
        "scaling_activity_s": scale,
        "desired_1_s": first(lambda e: (e["desired"] or 0) >= 1),
        "instance_1_s": first(lambda e: e["instances"] >= 1),
        "copy_1_s": first(lambda e: (e["current"] or 0) >= 1),
        "first_200_s": w.get("first_200_s"),
    }


def teardown_endpoint(run: sm.Run, ep: str, ics: list[str], models: list[str], ledger: Ledger) -> list[dict]:
    """Delete one endpoint now (no idle tail): its scaling, its ICs, the endpoint, then its Models. A Creating IC can't
    be deleted (M0 (f)), so the endpoint goes first then; an IC that outlives its endpoint is waited out and deleted
    (the earlier session's stuck-IC finding)."""
    from tests.reaper import reap as reaper

    smc = run.session.client("sagemaker")
    items: list[dict] = []
    aas = run.session.client("application-autoscaling")
    for ic in ics:
        rid = f"inference-component/{ic}"
        if aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid])["ScalableTargets"]:
            items.append({"kind": "scalable-target", "name": rid, "arn": rid})
    cw = run.session.client("cloudwatch")
    for a in cw.describe_alarms(AlarmNamePrefix=ep)["MetricAlarms"]:
        items.append({"kind": "alarm", "name": a["AlarmName"], "arn": a["AlarmArn"]})
    left = reaper.reap(run.session, items, apply=True)
    creating = []
    for ic in ics:
        try:
            if smc.describe_inference_component(InferenceComponentName=ic)["InferenceComponentStatus"] == "Creating":
                creating.append(ic)
        except ClientError:
            continue
    order = [{"kind": "inference-component", "name": ic, "arn": ic} for ic in ics if ic not in creating]
    left += reaper.reap(run.session, order, apply=True)
    left += reaper.reap(run.session, [{"kind": "endpoint", "name": ep, "arn": ep}], apply=True)
    ledger.close(ep)
    left += reaper.reap(
        run.session, [{"kind": "inference-component", "name": ic, "arn": ic} for ic in creating], apply=True
    )
    left += reaper.reap(run.session, [{"kind": "model", "name": m, "arn": m} for m in models], apply=True)
    return left


# --- CloudWatch ---------------------------------------------------------------------------------------------------


def metric_series(
    run: sm.Run, name: str, ic: str, start: float, end: float, period: int, stat: str, dims: list[dict] | None = None
) -> list[list]:
    from datetime import datetime, timezone

    cw = run.session.client("cloudwatch")
    q = {
        "Id": "m",
        "MetricStat": {
            "Metric": {
                "Namespace": "AWS/SageMaker",
                "MetricName": name,
                "Dimensions": dims or [{"Name": "InferenceComponentName", "Value": ic}],
            },
            "Period": period,
            "Stat": stat,
        },
    }
    r = cw.get_metric_data(
        MetricDataQueries=[q],
        StartTime=datetime.fromtimestamp(start, tz=timezone.utc),
        EndTime=datetime.fromtimestamp(end, tz=timezone.utc),
        ScanBy="TimestampAscending",
    )["MetricDataResults"][0]
    return [[round(t.timestamp() - start, 1), v] for t, v in zip(r["Timestamps"], r["Values"], strict=False)]


def promql(session, path: str, params: dict) -> dict:
    """A SigV4-signed CloudWatch PromQL call (detailed observability's OTel metrics; read-only)."""
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    creds = session.get_credentials().get_frozen_credentials()
    url = f"https://monitoring.{REGION}.amazonaws.com{path}"
    body = urllib.parse.urlencode(params)
    req = AWSRequest(method="POST", url=url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    SigV4Auth(creds, "monitoring", REGION).add_auth(req)
    r = urllib.request.Request(url, data=body.encode(), headers=dict(req.headers.items()), method="POST")
    with urllib.request.urlopen(r, timeout=30) as resp:  # noqa: S310  fixed https AWS endpoint
        return json.loads(resp.read())


LIFECYCLE = ("model_download_time", "gpu_load_time", "container_start_time")


def lifecycle(session, ic: str, start: float, end: float) -> list[dict]:
    """Detailed observability's per-copy lifecycle gauges (ms) for one IC, one row per container host."""
    rows: dict[str, dict] = {}
    for name in LIFECYCLE:
        r = promql(
            session,
            "/api/v1/query_range",
            {
                "query": f'{{"{name}","aws.sagemaker.inference_component.name"="{ic}"}}',
                "start": str(int(start)),
                "end": str(int(end)),
                "step": "60",
            },
        )
        for series in r.get("data", {}).get("result", []):
            m = series["metric"]
            host = m.get("aws.sagemaker.container.host_name", "?")
            row = rows.setdefault(host, {"host": host, "status": m.get("aws.sagemaker.container.status")})
            vals = series.get("values", [])
            if vals:
                row[name + "_ms"] = float(vals[-1][1])
                row["first_seen"] = min(row.get("first_seen", vals[0][0]), vals[0][0])
    return sorted(rows.values(), key=lambda r: r.get("first_seen", 0))


def endpoint_ops(session, ep: str, start: float, end: float) -> list[dict]:
    r = promql(
        session,
        "/api/v1/query_range",
        {
            "query": f'{{"e2e_duration","aws.sagemaker.endpoint.name"="{ep}"}}',
            "start": str(int(start)),
            "end": str(int(end)),
            "step": "60",
        },
    )
    out = []
    for series in r.get("data", {}).get("result", []):
        m, vals = series["metric"], series.get("values", [])
        if vals:
            out.append(
                {
                    "operation": m.get("aws.sagemaker.operation.type"),
                    "status": m.get("aws.sagemaker.operation.status"),
                    "e2e_ms": float(vals[-1][1]),
                    "first_seen": vals[0][0],
                }
            )
    return sorted(out, key=lambda r: r["first_seen"])


def client_context() -> dict:
    """Where the load comes from: the client's Region (IMDS, if any) and the round trip to the runtime endpoint."""
    import socket

    ctx: dict[str, Any] = {"host": "<client-host>"}  # the desktop's hostname carries a user alias
    try:
        tok = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        token = urllib.request.urlopen(tok, timeout=2).read().decode()  # noqa: S310  link-local IMDS
        req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/placement/region", headers={"X-aws-ec2-metadata-token": token}
        )
        ctx["region"] = urllib.request.urlopen(req, timeout=2).read().decode()  # noqa: S310  link-local IMDS
    except OSError as e:
        ctx["region"] = f"unknown ({type(e).__name__})"
    host = f"runtime.sagemaker.{REGION}.amazonaws.com"
    rtts = []
    for _ in range(5):
        t0 = time.perf_counter()
        try:
            with socket.create_connection((host, 443), timeout=5):
                rtts.append(round((time.perf_counter() - t0) * 1000, 1))
        except OSError:
            continue
    ctx["tcp_connect_ms"] = sorted(rtts)
    return ctx


# --- inference components -----------------------------------------------------------------------------------------


def create_ic(
    run: sm.Run,
    ep: str,
    model: str,
    *,
    cpus: float | None,
    memory_mb: int,
    gpus: int = 0,
    suffix: str = "",
    data_cache: bool = False,
    startup_s: int = 1800,
) -> str:
    """render.py's IC request (startup timeouts 1800 s, 1 copy), with DataCacheConfig where render.py sets it."""
    name = run.name(suffix)
    req: dict[str, float] = {"MinMemoryRequiredInMb": memory_mb}
    if cpus:
        req["NumberOfCpuCoresRequired"] = cpus
    if gpus:
        req["NumberOfAcceleratorDevicesRequired"] = gpus
    spec: dict[str, Any] = {
        "ModelName": model,
        "ComputeResourceRequirements": req,
        "StartupParameters": {
            "ModelDataDownloadTimeoutInSeconds": startup_s,
            "ContainerStartupHealthCheckTimeoutInSeconds": startup_s,
        },
    }
    if data_cache:
        spec["DataCacheConfig"] = {"EnableCaching": True}
    run.session.client("sagemaker").create_inference_component(
        InferenceComponentName=name,
        EndpointName=ep,
        VariantName="AllTraffic",
        Specification=spec,
        RuntimeConfig={"CopyCount": 1},
        Tags=run.tags(),
    )
    run.record("inference-component", name)
    return name


def create_ic_placed(
    run: sm.Run, ep: str, model: str, *, deadline_s: float = 2400, tries: int = 4, **kw
) -> tuple[str, list]:
    """create_ic, retrying only placement refusals (M0 c0: a fresh GPU endpoint can refuse a copy it takes later)."""
    smc, attempts = run.session.client("sagemaker"), []
    base = kw.pop("suffix", "")
    for n in range(tries):
        suffix = f"{base}p{n}" if n else base
        ic = create_ic(run, ep, model, suffix=suffix, **kw)
        try:
            attempts.append({"ic": ic, "ok": True, **sm.wait_ic(run, ic, int(deadline_s))})
            return ic, attempts
        except RuntimeError as e:
            attempts.append({"ic": ic, "ok": False, "error": str(e)[:400]})
            if not any(p in str(e) for p in sm.PLACEMENT_ERRORS) or n + 1 == tries:
                raise
            smc.delete_inference_component(InferenceComponentName=ic)
            wait_for(lambda ic=ic: _gone_ic(smc, ic), 900, 10, f"{ic} deleted")
            time.sleep(60)
    raise AssertionError("unreachable")


def _gone_ic(smc, ic: str) -> bool:
    try:
        smc.describe_inference_component(InferenceComponentName=ic)
        return False
    except ClientError:
        return True


def log_streams(run: sm.Run, group: str) -> list[dict]:
    """A log group's streams with their first and last event times (each new copy writes its own stream)."""
    logs, out = run.session.client("logs"), []
    try:
        for page in logs.get_paginator("describe_log_streams").paginate(logGroupName=group):
            for s in page["logStreams"]:
                out.append(
                    {
                        "stream": s["logStreamName"],
                        "created": s.get("creationTime", 0) / 1000,
                        "first_event": s.get("firstEventTimestamp", 0) / 1000 or None,
                        "last_event": s.get("lastEventTimestamp", 0) / 1000 or None,
                    }
                )
    except ClientError:
        return []
    return sorted(out, key=lambda s: s["created"])


def find_log_lines(run: sm.Run, group: str, pattern: str, limit: int = 20) -> list[dict]:
    logs = run.session.client("logs")
    try:
        r = logs.filter_log_events(logGroupName=group, filterPattern=f'"{pattern}"', limit=limit)
    except ClientError:
        return []
    return [{"t": e["timestamp"] / 1000, "stream": e["logStreamName"], "message": e["message"]} for e in r["events"]]


def ic_log_group(ic: str) -> str:
    return f"/aws/sagemaker/InferenceComponents/{ic}"


def quiet_alarm(run: sm.Run, alarm: str, last_400: float, settle_s: float = 150) -> dict:
    """Before a drain: wait until the minute of the last 400 has been evaluated, then reset our wake alarm to OK. An
    alarm left in ALARM re-runs its Auto Scaling action every period, which would add the copy back mid-drain."""
    wait = max(0.0, settle_s - (time.time() - last_400))
    time.sleep(wait)
    set_alarm_ok(run, alarm)
    state = run.session.client("cloudwatch").describe_alarms(AlarmNames=[alarm])["MetricAlarms"][0]["StateValue"]
    return {"alarm_settle_wait_s": round(wait, 1), "alarm_state_before_drain": state}


def prepare_wake(
    run: sm.Run, ep: str, ic: str, alarm: str, state: str, last_400: float, ledger: Ledger, stale_s: float = 360
) -> dict:
    """Get to the wake's starting state without the wake alarm interfering, then re-arm it.

    SageMaker's NoCapacityInvocationFailures datapoints reach the alarm minutes late (a 17:55 datapoint was evaluated at
    17:59:25), and with TreatMissingData=missing an alarm left in ALARM stays there, while Auto Scaling re-runs the
    step policy every period. So: disable the alarm's actions, drain (and for `cold` wait for the instance to be
    released), wait until the last 400 is `stale_s` old, reset the alarm to OK and check that it stays OK through
    one more evaluation, then enable the actions again."""
    cw = run.session.client("cloudwatch")
    out: dict[str, Any] = {}
    cw.disable_alarm_actions(AlarmNames=[alarm])
    try:
        out["drain_s"] = drain(run, ic)
        if state == "cold":
            out["release_s"] = wait_instances(run, ep, 0, 2700, ledger)
        out["stale_wait_s"] = round(max(0.0, stale_s - (time.time() - last_400)), 1) if last_400 else 0.0
        time.sleep(out["stale_wait_s"])
        for attempt in range(1, 6):
            set_alarm_ok(run, alarm)
            time.sleep(75)
            st = cw.describe_alarms(AlarmNames=[alarm])["MetricAlarms"][0]["StateValue"]
            if st in {"OK", "INSUFFICIENT_DATA"}:
                out.update(alarm_reset_attempts=attempt, alarm_state_before_wake=st)
                break
        else:
            raise RuntimeError(f"{alarm} kept returning to ALARM after 5 resets")
        st = ic_state(run, ic)
        if st["current"] != 0 or st["desired"] != 0:
            raise RuntimeError(f"{ic} left 0 copies before the wake: {st}")
    finally:
        cw.enable_alarm_actions(AlarmNames=[alarm])
    return out

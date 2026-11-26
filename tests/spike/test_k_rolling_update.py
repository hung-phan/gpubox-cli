"""(k) M1b: a rolling update of an inference component (Task 17A's open questions 1 and 2, the zero-downtime design
note), on one ml.c6i.xlarge endpoint whose ManagedInstanceScaling allows 2 instances, the pinned TEI CPU image and
BAAI/bge-small-en-v1.5 from the weights/ cache (M0 (f), (g)). One IC with one copy, reserving render.CPU_IC (2 cores,
4096 MB: one copy per instance, M0 (i), so a second copy needs the second instance).

Three Models share the image and the weights: v1 (TEI's default pooling, CLS for this model), v2 (POOLING=mean: the
same weights give other vectors, so every answer names the version that served it) and bad (HF_MODEL_ID names a
missing folder: TEI exits at startup and restarts, M0 (f)). In order:

- A (Q1, Q2): UpdateInferenceComponent v1 -> v2 with ROLLING (one copy per batch, a 120 s bake, rollback one copy per
  batch, the design's 1920 s execution timeout for TEI). A refusal keeps its exact error.
- B (Q1, and Q2 when A was refused): an update to the other version with no DeploymentConfig: what SageMaker does by
  default.
- C (Q3): an update to the bad Model with ROLLING (none if A was refused): whether the old copy serves through the
  failure and the rollback, and the IC's final status and spec.

From the IC's InService to the end, one thread calls InvokeEndpoint (SigV4 only: nothing public) once a second and
records each answer's status and version, and another describes the IC and the endpoint every 5 s (status, model,
copies, instances). After A and B it waits for the empty instance's idle release, so each update starts on one
instance. Writes docs/spikes/m1b/rolling.json, redacted (no account IDs, ARNs or profile names). Everything is tagged
gpubox:app=test-<run> and torn down in `finally`. It stops at an upper bound of $2.50 of instance time (cap $3).
Cost: ml.c6i.xlarge at $0.204/h. Measured on 2026-10-16 (A refused): 36 endpoint minutes, 61 instance-minutes, about
$0.21 (docs/spikes/2026-10-16-m1b-spikes-results.md)."""

from __future__ import annotations

import itertools
import json
import re
import secrets
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from tests.spike import sm
from tests.spike.perf.common import redact_cut, redact_text

OUT = Path("docs/spikes/m1b/rolling.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
RATE = 0.204  # $/h, ml.c6i.xlarge, us-east-1 on-demand (tests/spike/perf/common.RATES)
CAP_USD, STOP_USD = 3.0, 2.5  # the brief's cap, and where the run stops to leave room for the teardown
CPUS, MEMORY_MB = 2, 4096  # render.CPU_IC
STARTUP_S = 900  # render.STARTUP_BY_ENGINE["tei"]
BAD_STARTUP_S = 300  # the bad spec's startup timeouts (minimum 60): its failure shows sooner than at 900 s
EXEC_TIMEOUT_S = 1920  # the design's roll_config timeout for TEI at one copy
ROLLING = {
    "RollingUpdatePolicy": {
        "MaximumBatchSize": {"Type": "COPY_COUNT", "Value": 1},
        "WaitIntervalInSeconds": 120,
        "MaximumExecutionTimeoutInSeconds": EXEC_TIMEOUT_S,
        "RollbackMaximumBatchSize": {"Type": "COPY_COUNT", "Value": 1},
    }
}
MODELS = {
    "v1": {"HF_MODEL_ID": "/opt/ml/model"},
    "v2": {"HF_MODEL_ID": "/opt/ml/model", "POOLING": "mean"},
    "bad": {"HF_MODEL_ID": "/opt/ml/model/does-not-exist"},
}
CALL_S, POLL_S = 1.0, 5.0
UPDATE_DEADLINE_S = 2 * EXEC_TIMEOUT_S + 600  # a rollout plus a rollback, and some
RELEASE_DEADLINE_S = 1500  # M0 (b): an empty CPU instance went 761 s after its last copy
QUIET_S = 600  # an update that never shows a busy status in this long did nothing
BUSY_IC = ("Updating", "Creating")
BUSY_EP = ("Updating", "SystemUpdating", "RollingBack", "Creating")
END_EP = ("Failed", "UpdateRollbackFailed", "OutOfService")
# One call, never retried: a retry would hide an error the caller saw. The read timeout is past SageMaker's 60 s.
RT = Config(connect_timeout=5, read_timeout=70, retries={"total_max_attempts": 1, "mode": "standard"})
BODY = json.dumps({"inputs": "gpubox rolling update probe"}).encode()
ARN = re.compile(r"arn:aws[\w:/.\-*]*")


class CostCapError(RuntimeError):
    pass


def note(msg: str) -> None:
    """A progress line under `pytest -s` (the run takes about 90 minutes)."""
    print(f"[spike k {datetime.now(timezone.utc):%H:%M:%S}Z] {msg}", flush=True)


# ---- pure: evidence ------------------------------------------------------------------------------------------------


def scrub(obj: Any) -> Any:
    """JSON-ready and redacted: no key ending in Arn, every ARN in a string replaced, account IDs and this machine's
    names replaced (perf.common.redact_text)."""
    if isinstance(obj, dict):
        return {str(k): scrub(v) for k, v in obj.items() if not str(k).endswith("Arn")}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        return redact_text(ARN.sub("<arn>", obj))  # the ARN first: redact_text breaks its account ID
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return scrub(str(obj))  # datetimes


def fingerprint(body: bytes) -> str:
    """The version an answer came from: TEI's first vector's first two values (CLS and mean pooling differ)."""
    try:
        v = json.loads(body)
        while isinstance(v, list) and v and isinstance(v[0], list):
            v = v[0]
        return ",".join(f"{float(x):.3f}" for x in v[:2])
    except (ValueError, TypeError, IndexError):
        return "unparsed"


def instance_minutes(counts: list[list], t_start: float, t_end: float) -> dict:
    """Instance-minutes from `t_start` to `t_end` (epoch seconds) given [t, CurrentInstanceCount or None] samples.
    `observed` integrates the counts (None counts 0); `upper` bills max(1, the counts at each interval's two ends),
    and 1 before the first sample (SageMaker bills an endpoint's instance from about InService)."""
    pts = sorted([p for p in counts if t_start <= p[0] <= t_end], key=lambda p: p[0])
    if not pts:
        return {"observed": 0.0, "upper": round((t_end - t_start) / 60, 2)}
    obs = 0.0
    upper = (pts[0][0] - t_start) / 60
    for (t1, n1), (t2, n2) in itertools.pairwise([*pts, [t_end, pts[-1][1]]]):
        dt = max(0.0, t2 - t1) / 60
        obs += dt * (n1 or 0)
        upper += dt * max(1, n1 or 0, n2 or 0)
    return {"observed": round(obs, 2), "upper": round(upper, 2)}


def runs(records: list[list]) -> list[dict]:
    """The calls as runs of the same (status, version or error): what a caller saw over time, compactly."""
    out: list[dict] = []
    for t, status, _lat, fp, err in records:
        what = fp if status == 200 else err
        if out and out[-1]["status"] == status and out[-1]["what"] == what:
            out[-1]["to"], out[-1]["n"] = t, out[-1]["n"] + 1
        else:
            out.append({"from": t, "to": t, "n": 1, "status": status, "what": what})
    return out


def label_fps(records: list[list], windows: list[tuple[float, float, str]]) -> dict[str, str]:
    """Each version's fingerprint: the commonest one among the 200s of a window where `label` alone serves."""
    labels: dict[str, str] = {}
    for t_from, t_to, label in windows:
        fps = Counter(r[3] for r in records if t_from <= r[0] < t_to and r[1] == 200)
        if fps:
            labels.setdefault(fps.most_common(1)[0][0], label)
    return labels


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 3)


def traffic(records: list[list], t_from: float, t_to: float, labels: dict[str, str]) -> dict:
    """What the caller saw from `t_from` to `t_to` (run-relative seconds; the times below are relative to `t_from`):
    the counts, each version's first and last answer, every error, the longest time without a 200 and the fewest
    200s in any 30 s window."""
    rs = [r for r in records if t_from <= r[0] < t_to]
    ok = [r for r in rs if r[1] == 200]
    versions: dict[str, dict] = {}
    for r in ok:
        v = versions.setdefault(labels.get(r[3], f"unknown:{r[3]}"), {"n": 0, "first_s": round(r[0] - t_from, 1)})
        v["n"], v["last_s"] = v["n"] + 1, round(r[0] - t_from, 1)
    errors: dict[tuple, dict] = {}
    for r in rs:
        if r[1] != 200:
            e = errors.setdefault(
                (r[1], r[4]), {"status": r[1], "error": r[4], "n": 0, "first_s": round(r[0] - t_from, 1)}
            )
            e["n"], e["last_s"] = e["n"] + 1, round(r[0] - t_from, 1)
    oks = [t_from, *(r[0] for r in ok), t_to]
    buckets = Counter(int((r[0] - t_from) // 30) for r in ok)
    n_buckets = max(1, int((t_to - t_from) // 30))  # whole windows only
    return {
        "window_s": round(t_to - t_from, 1),
        "calls": len(rs),
        "ok": len(ok),
        "non_2xx": sum(1 for r in rs if r[1] is not None and r[1] != 200),
        "client_errors": sum(1 for r in rs if r[1] is None),
        "versions": versions,
        "errors": sorted(errors.values(), key=lambda e: e["first_s"]),
        "longest_without_200_s": round(max(b - a for a, b in itertools.pairwise(oks)), 1) if rs else None,
        "fewest_200_in_30s": min(buckets.get(i, 0) for i in range(n_buckets)),
        "latency_s": {
            "p50": pct([r[2] for r in ok], 0.5),
            "p99": pct([r[2] for r in ok], 0.99),
            "max": max((r[2] for r in ok), default=None),
        },
    }


def events(states: list[dict], t_call: float, t_to: float) -> dict:
    """When (seconds after the update call) the watch first saw each step of an update, from its change points."""
    win = [s for s in states if t_call <= s["t"] < t_to]

    def first(pred, after: float | None = None) -> float | None:
        lo = t_call if after is None else t_call + after
        return next((round(s["t"] - t_call, 1) for s in win if s["t"] >= lo and pred(s)), None)

    out: dict[str, Any] = {
        "ic_busy_s": first(lambda s: s.get("ic_status") in BUSY_IC),
        "endpoint_busy_s": first(lambda s: s.get("ep_status") in BUSY_EP),
        "two_instances_desired_s": first(lambda s: (s.get("inst_desired") or 0) >= 2),
        "two_instances_s": first(lambda s: (s.get("inst") or 0) >= 2),
        "two_copies_desired_s": first(lambda s: (s.get("copies_desired") or 0) >= 2),
        "two_copies_s": first(lambda s: (s.get("copies") or 0) >= 2),
        "failure_reason_s": first(lambda s: bool(s.get("failure"))),
    }
    if out["two_copies_s"] is not None:
        out["back_to_one_copy_s"] = first(lambda s: (s.get("copies") or 0) <= 1, out["two_copies_s"])
    if out["ic_busy_s"] is not None:
        out["ic_in_service_again_s"] = first(lambda s: s.get("ic_status") == "InService", out["ic_busy_s"])
    if out["two_instances_s"] is not None:
        out["back_to_one_instance_s"] = first(lambda s: (s.get("inst") or 0) <= 1, out["two_instances_s"])
    out["models_seen"] = list(dict.fromkeys(s.get("model") for s in win))
    out["ic_statuses_seen"] = list(dict.fromkeys(s.get("ic_status") for s in win))
    out["endpoint_statuses_seen"] = list(dict.fromkeys(s.get("ep_status") for s in win))
    out["variant_statuses_seen"] = list(dict.fromkeys(v for s in win for v in s.get("variant_status") or []))
    return out


# ---- AWS: the two watcher threads ----------------------------------------------------------------------------------


class Watch:
    """Describes the endpoint (and the IC once it exists) every POLL_S: the latest state, each change point with the
    full documents then, and the instance count over time, which the cost guard bills."""

    def __init__(self, smc, ep: str, t0: float) -> None:
        self.smc, self.ep, self.t0 = smc, ep, t0
        self.ic: str | None = None
        self.latest: dict = {}
        self.states: list[dict] = []
        self.docs: list[dict] = []
        self.counts: list[list] = []
        self.errors: list[str] = []
        self.abort: str | None = None
        self._ic_key: Any = None
        self._ep_key: Any = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=60)

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.sample()
            except (ClientError, BotoCoreError) as e:
                if len(self.errors) < 20:
                    self.errors.append(redact_cut(ARN.sub("<arn>", f"{round(time.time() - self.t0, 1)}: {e}"), 300))
            spent = instance_minutes(self.counts, self.t0, time.time())["upper"] * RATE / 60
            if spent > STOP_USD and self.abort is None:
                self.abort = f"cost guard: upper bound ${spent:.2f} passed ${STOP_USD:.2f} (cap ${CAP_USD:.2f})"
            self.stop.wait(POLL_S)

    def sample(self) -> None:
        t = time.time()
        e = self.smc.describe_endpoint(EndpointName=self.ep)
        pv = (e.get("ProductionVariants") or [{}])[0]
        st: dict[str, Any] = {
            "ep_status": e["EndpointStatus"],
            "inst": pv.get("CurrentInstanceCount"),
            "inst_desired": pv.get("DesiredInstanceCount"),
            "variant_status": [v.get("Status") for v in pv.get("VariantStatus") or []],
        }
        ep_key = dict(st)
        d = None
        if self.ic:
            d = self.smc.describe_inference_component(InferenceComponentName=self.ic)
            rc = d.get("RuntimeConfig", {})
            st.update(
                ic_status=d["InferenceComponentStatus"],
                model=d.get("Specification", {}).get("ModelName"),
                copies=rc.get("CurrentCopyCount"),
                copies_desired=rc.get("DesiredCopyCount"),
                placement=[(p.get("InstanceType"), p.get("CurrentCopyCount")) for p in rc.get("PlacementStatus") or []],
                failure=redact_cut(d["FailureReason"], 400) if d.get("FailureReason") else None,
            )
        ic_key = {k: v for k, v in st.items() if k not in ep_key}
        rel = round(t - self.t0, 1)
        self.counts.append([t, st["inst"]])
        if (ic_key, ep_key) != (self._ic_key, self._ep_key):
            self.states.append({"t": rel, **st})
            doc: dict[str, Any] = {"t": rel}
            if ep_key != self._ep_key:
                doc["endpoint"] = scrub({k: v for k, v in e.items() if k != "ResponseMetadata"})
            if d is not None and ic_key != self._ic_key:
                doc["ic"] = scrub({k: v for k, v in d.items() if k != "ResponseMetadata"})
            self.docs.append(doc)
            self._ic_key, self._ep_key = ic_key, ep_key
        self.latest = {"t_abs": t, **st}


class Caller:
    """InvokeEndpoint once a second, one call at a time: [t, status, latency, version fingerprint, error] each."""

    def __init__(self, rt, ep: str, ic: str, t0: float) -> None:
        self.rt, self.ep, self.ic, self.t0 = rt, ep, ic, t0
        self.records: list[list] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=120)

    def _loop(self) -> None:
        nxt = time.time()
        while not self.stop.is_set():
            self.records.append(self.call())
            nxt = max(nxt + CALL_S, time.time())
            self.stop.wait(max(0.0, nxt - time.time()))

    def call(self) -> list:
        t = time.time()
        rel = round(t - self.t0, 2)
        try:
            r = self.rt.invoke_endpoint(
                EndpointName=self.ep, InferenceComponentName=self.ic, Body=BODY, ContentType="application/json"
            )
            body = r["Body"].read()
            return [rel, 200, round(time.time() - t, 3), fingerprint(body), None]
        except ClientError as e:
            err = e.response.get("Error", {})
            status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            return [
                rel,
                status,
                round(time.time() - t, 3),
                None,
                redact_cut(f"{err.get('Code')}: {err.get('Message')}", 240),
            ]
        except BotoCoreError as e:  # a timeout or a dropped connection: the client's own view
            return [rel, None, round(time.time() - t, 3), None, redact_cut(f"{type(e).__name__}: {e}", 240)]


# ---- AWS: one update ----------------------------------------------------------------------------------------------


def spec(model: str, startup_s: int) -> dict:
    return {
        "ModelName": model,
        "ComputeResourceRequirements": {"NumberOfCpuCoresRequired": CPUS, "MinMemoryRequiredInMb": MEMORY_MB},
        "StartupParameters": {
            "ModelDataDownloadTimeoutInSeconds": startup_s,
            "ContainerStartupHealthCheckTimeoutInSeconds": startup_s,
        },
    }


def client_error(e: ClientError) -> dict:
    err = e.response.get("Error", {})
    return scrub(
        {
            "http": e.response.get("ResponseMetadata", {}).get("HTTPStatusCode"),
            "code": err.get("Code"),
            "message": err.get("Message"),
        }
    )


def send_update(smc, ic: str, model: str, startup_s: int, cfg: dict | None, t0: float) -> dict:
    """One UpdateInferenceComponent: accepted (when, run-relative), or the exact error."""
    kw: dict[str, Any] = {"InferenceComponentName": ic, "Specification": spec(model, startup_s)}
    if cfg is not None:
        kw["DeploymentConfig"] = cfg
    t = time.time()
    out: dict[str, Any] = {"t_call": round(t - t0, 1), "deployment_config": cfg, "spec": scrub(kw["Specification"])}
    try:
        smc.update_inference_component(**kw)
        out["accepted"] = True
    except ClientError as e:
        out["accepted"], out["error"] = False, client_error(e)
    out["call_s"] = round(time.time() - t, 2)
    return out


def guard(watch: Watch) -> None:
    if watch.abort:
        raise CostCapError(watch.abort)


def wait_update(watch: Watch, t_call_abs: float) -> dict:
    """Wait until an accepted update is over: a busy status seen, then none (or a final endpoint status). Its end,
    run-relative, and the state then."""
    busy_seen = False
    while time.time() - t_call_abs < UPDATE_DEADLINE_S:
        guard(watch)
        s = watch.latest
        if s and s["t_abs"] > t_call_abs:
            busy = s.get("ic_status") in BUSY_IC or s.get("ep_status") in BUSY_EP
            busy_seen = busy_seen or busy
            if s.get("ep_status") in END_EP or s.get("ic_status") == "Failed":
                return {"t_end": round(s["t_abs"] - watch.t0, 1), "busy_seen": busy_seen, "how": "final status"}
            if not busy and (busy_seen or s["t_abs"] - t_call_abs > QUIET_S):
                return {"t_end": round(s["t_abs"] - watch.t0, 1), "busy_seen": busy_seen, "how": "settled"}
        time.sleep(1)
    raise TimeoutError(f"update not over after {UPDATE_DEADLINE_S}s: {watch.latest}")


def wait_release(watch: Watch) -> dict:
    """Wait (up to RELEASE_DEADLINE_S) until the endpoint is down to one instance again."""
    t0 = time.time()
    while time.time() - t0 < RELEASE_DEADLINE_S:
        guard(watch)
        s = watch.latest
        if s and s["t_abs"] > t0 and (s.get("inst") or 0) <= 1:
            return {"released": True, "t": round(s["t_abs"] - watch.t0, 1), "waited_s": round(s["t_abs"] - t0, 1)}
        time.sleep(2)
    return {"released": False, "t": round(time.time() - watch.t0, 1), "waited_s": round(time.time() - t0, 1)}


def ic_streams(run, ic: str, t0: float) -> list[dict]:
    """The IC's CloudWatch log streams (one per copy): each one's first and last event, run-relative seconds."""
    logs, group, out = run.session.client("logs"), f"/aws/sagemaker/InferenceComponents/{ic}", []
    try:
        streams = logs.describe_log_streams(logGroupName=group)["logStreams"]
    except ClientError as e:
        return [{"error": client_error(e)}]
    for s in streams:
        first, last = s.get("firstEventTimestamp"), s.get("lastEventTimestamp")
        out.append(
            {
                "stream": redact_cut(s["logStreamName"], 200),
                "first_s": round(first / 1000 - t0, 1) if first else None,
                "last_s": round(last / 1000 - t0, 1) if last else None,
            }
        )
    return sorted(out, key=lambda s: s.get("first_s") or 0)


def stream_lines(run, ic: str, stream: str, n: int = 12) -> list[str]:
    """A copy's error lines (the bad Model's reason to exit), oldest first, cut and redacted."""
    logs, group = run.session.client("logs"), f"/aws/sagemaker/InferenceComponents/{ic}"
    try:
        evs = logs.filter_log_events(logGroupName=group, logStreamNames=[stream], limit=200)["events"]
    except ClientError as e:
        return [json.dumps(client_error(e))]
    hits = [e["message"] for e in evs if re.search(r"error|Error|ERROR|panic|exit|Caused by", e["message"])]
    return [redact_cut(m.strip(), 300) for m in (hits or [e["message"] for e in evs])[:n]]


def phase(name: str, smc, watch: Watch, ic: str, model: str, startup_s: int, cfg: dict | None, release: bool) -> dict:
    note(f"{name}: update to {model} with {'ROLLING' if cfg else 'no DeploymentConfig'}")
    out = send_update(smc, ic, model, startup_s, cfg, watch.t0)
    note(f"{name}: accepted={out['accepted']} {out.get('error', '')}")
    if not out["accepted"]:
        out["t_to"] = out["t_call"] + 1
        return out
    out.update(wait_update(watch, watch.t0 + out["t_call"]))
    out["state_at_end"] = {k: v for k, v in watch.latest.items() if k != "t_abs"}
    note(f"{name}: over at +{round(out['t_end'] - out['t_call'], 1)} s: {out['state_at_end']}")
    if release:
        out["release"] = wait_release(watch)
        note(f"{name}: release {out['release']}")
    out["t_to"] = out.get("release", {}).get("t", out["t_end"])
    return out


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # MaxInstanceCount 2: two of the account's instance slots
def test_k_rolling_update(aws_stack):
    run = sm.Run(run_id=f"m1bk-{secrets.token_hex(3)}", session=sm.session())
    smc = run.session.client("sagemaker")
    result: dict[str, Any] = {
        "status": "failed",
        "run": run.run_id,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "instance": sm.CPU_INSTANCE,
        "rate_usd_h": RATE,
        "image": {"key": "tei-cpu", "digest": sm.image("tei-cpu").split("@")[1]},
        "model": BGE[0],
        "max_instances": 2,
        "ic": {
            "cpus": CPUS,
            "memory_mb": MEMORY_MB,
            "copies": 1,
            "startup_s": STARTUP_S,
            "bad_startup_s": BAD_STARTUP_S,
        },
        "models_env": MODELS,
        "rolling": ROLLING,
        "phases": {},
    }
    watch: Watch | None = None
    caller: Caller | None = None
    t0 = time.time()
    try:
        data = {"S3Uri": sm.stage(run, *BGE), "S3DataType": "S3Prefix", "CompressionType": "None"}
        names = {k: sm.create_model(run, k, sm.image("tei-cpu"), env=env, data=data) for k, env in MODELS.items()}
        label = {n: k for k, n in names.items()}
        cfg = sm.create_endpoint_config(run, sm.CPU_INSTANCE, max_instances=2)
        t0 = time.time()
        ep = sm.create_endpoint(run, cfg)
        watch = Watch(smc, ep, t0)
        watch.start()
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        note(f"{run.run_id}: endpoint InService after {result['endpoint_s']} s")
        t_ic = time.time()
        ic = sm.create_ic(run, ep, names["v1"], cpus=CPUS, memory_mb=MEMORY_MB, startup_s=STARTUP_S, suffix="ic")
        watch.ic = ic
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=STARTUP_S + 600)["seconds"]
        note(f"IC InService after {result['ic_s']} s")
        caller = Caller(run.session.client("sagemaker-runtime", config=RT), ep, ic, t0)
        caller.start()
        result["t_calls_start"] = round(time.time() - t0, 1)  # the baseline starts at the first call
        t_ok = time.time()
        while not any(r[1] == 200 for r in caller.records):
            guard(watch)
            assert time.time() - t_ok < 600, caller.records[-3:]
            time.sleep(1)
        result["first_200_after_in_service_s"] = round(time.time() - t_ok, 1)
        result["t_ic_create"] = round(t_ic - t0, 1)
        time.sleep(60)  # a baseline of v1 answers
        result["t_baseline_end"] = round(time.time() - t0, 1)

        phases = result["phases"]
        phases["A_rolling"] = phase("A", smc, watch, ic, names["v2"], STARTUP_S, ROLLING, release=True)
        current = label.get(str(watch.latest.get("model")), "v1")
        other = "v1" if current == "v2" else "v2"
        phases["B_default"] = phase("B", smc, watch, ic, names[other], STARTUP_S, None, release=True)
        bad_cfg = ROLLING if phases["A_rolling"]["accepted"] else None
        phases["C_bad"] = phase("C", smc, watch, ic, names["bad"], BAD_STARTUP_S, bad_cfg, release=False)
        time.sleep(30)  # answers after the rollback
        result["t_last_phase_end"] = round(time.time() - t0, 1)
        if phases["C_bad"]["accepted"]:
            phases["C_bad"]["t_to"] = result["t_last_phase_end"]
        result["final_ic"] = scrub(
            {
                k: v
                for k, v in smc.describe_inference_component(InferenceComponentName=ic).items()
                if k != "ResponseMetadata"
            }
        )
        result["final_ic_model_label"] = label.get(result["final_ic"].get("Specification", {}).get("ModelName"))
        streams = ic_streams(run, ic, t0)
        result["log_streams"] = streams
        t_c = phases["C_bad"]["t_call"]
        bad = [s for s in streams if (s.get("first_s") or 0) >= t_c]
        result["bad_copy_lines"] = {s["stream"]: stream_lines(run, ic, s["stream"]) for s in bad[:2]}
        result["status"] = "passed"
        note("phases done; teardown")
    except Exception as e:
        result["error"] = redact_cut(f"{type(e).__name__}: {e}", 2000)
        raise
    finally:
        if caller is not None:
            caller.close()
        t_td = time.time()
        result["leftovers"] = sm.teardown(run)
        t_end = time.time()
        result["teardown_s"] = round(t_end - t_td, 1)
        if watch is not None:
            watch.close()
            finish(result, watch, caller, t_end)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(scrub(result), indent=1) + "\n", encoding="utf-8")
    assert result["leftovers"] == []


def finish(result: dict, watch: Watch, caller: Caller | None, t_end: float) -> None:
    """The summaries: each phase's events and traffic, the versions' fingerprints, the timeline, and the cost."""
    records = caller.records if caller is not None else []
    phases = result["phases"]
    windows = [(result.get("t_calls_start", 0), result.get("t_baseline_end", 0), "v1")]
    for p in phases.values():
        if p.get("accepted") and "state_at_end" in p:
            model = p["state_at_end"].get("model") or ""
            windows.append((p["t_end"] + 5, p["t_to"], model.rsplit("-", 1)[-1]))
    labels = label_fps(records, windows)
    result["fingerprints"] = labels
    if "t_baseline_end" in result:
        result["baseline"] = traffic(records, result["t_calls_start"], result["t_baseline_end"], labels)
    for p in phases.values():
        if p.get("accepted"):
            p["events"] = events(watch.states, p["t_call"], p["t_to"] + 1)
            p["traffic"] = traffic(records, p["t_call"], p["t_to"], labels)
            span = instance_minutes(watch.counts, watch.t0 + p["t_call"], watch.t0 + p["t_to"])
            p["instance_minutes"] = {
                **span,
                "beyond_one_instance": round(span["observed"] - (p["t_to"] - p["t_call"]) / 60, 2),
            }
    result["traffic_all"] = traffic(records, records[0][0], records[-1][0] + 1, labels) if records else None
    result["timeline"] = runs(records)
    result["states"] = watch.states
    result["documents"] = watch.docs
    result["watch_errors"] = watch.errors
    mins = instance_minutes(watch.counts, watch.t0, t_end)
    result["cost"] = {
        "endpoint_minutes": round((t_end - watch.t0) / 60, 1),
        "instance_minutes_observed": mins["observed"],
        "instance_minutes_upper": mins["upper"],
        "usd_observed": round(mins["observed"] * RATE / 60, 3),
        "usd_upper": round(mins["upper"] * RATE / 60, 3),
        "note": "upper: every interval billed at max(1, its end counts) from CreateEndpoint to the teardown's end",
    }

"""(k2) M1b Task 20: why the old copy of gpubox's Ray CPU app stops answering during an update in place at one copy.
In both T2 reruns and in the network-open A/B (.integration/evidence/rolling-*.json), the old copy went silent within
seconds of IC Updating, before any surge instance existed, and its log ended with no shutdown line. Network isolation
is ruled out; this spike tests the data cache: GPUBOX_SPIKE_K2_CACHE=on (DataCacheConfig EnableCaching, as gpubox
rendered it until this spike) or off (no DataCacheConfig), one arm per run.

Everything SageMaker gets is gpubox's own render, as plan makes it for a fresh v 3 blank app on ml.c6i.xlarge: the
blank skeleton (render_app) with the rolling T2's load and predict, which answer [env] VERSION; its bundle and
contract.json (prepare.ray_bundle) staged as the model's one S3 prefix (ship.model_dir.ModelDir.build, bundles/models/<digest>/;
the app's one extra file, RUN_FILE, holds the run ID, so the digest is the run's own and the teardown may delete it:
the same app is the rolling T2's, which leases its prefix); and render.deploy_requests' Model (the pinned Ray
CPU image, its env, EnableNetworkIsolation), endpoint config (MaxInstanceCount 2: one copy plus render.SURGE) and IC
(render.CPU_IC, 1800 s startups, one copy). Nothing else is created: no scalable target, no policy, no hold. The update
is render.roll_request of the VERSION=2 render's IC Specification, with no DeploymentConfig (gpubox's at one copy).

From the IC's InService to TAIL_S after the update settles, one thread calls InvokeEndpoint (SigV4 only: nothing
public) once a second on route=/predict and records each answer's status, version or error; another describes the IC
and the endpoint every 5 s, keeping each change point (statuses, model, copies, instances) and every sample's instance
count. At the end it reads each copy's last LOG_LINES log lines. Writes docs/spikes/m1b/k2-<cache>.json, redacted
(no account IDs, ARNs or profile names): the failed calls with their times, the states, the instance counts and the
copies' last lines. Everything is tagged gpubox:app=test-<run> and torn down in `finally`; spike K's cost guard stops
it at an upper bound of $2.50 (cap $3).

Cost: ml.c6i.xlarge at $0.204/h, one instance plus the surge instance during the update: about 25 endpoint minutes and
35 instance-minutes, about $0.15 per arm (an estimate: not run yet).

It runs only with GPUBOX_T2=1 and GPUBOX_SPIKE=1 (and the spike conftest's .env), and refuses (skips) an arm other
than on or off before any AWS call. Run one arm at a time, by hand, then verify nothing is left:
  GPUBOX_T2=1 GPUBOX_SPIKE=1 GPUBOX_SPIKE_K2_CACHE=on uv run --group dev --group spike pytest -m aws -s -q -rs
    tests/spike/test_k2_ray_update.py
  GPUBOX_SPIKE_K2_CACHE=off: the same; then uv run --group dev --group spike python -m tests.reaper.reap --verify
"""

from __future__ import annotations

import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import BotoCoreError, ClientError

from gpubox.config import TargetName
from tests.harness import testenv
from tests.harness.helpers import write_function
from tests.integration.aws.test_t2_rolling import BODY, VERSION_LOAD, VERSION_PREDICT
from tests.spike import sm, test_k_rolling_update as k
from tests.spike.perf.common import redact_cut

OUT_DIR = Path("docs/spikes/m1b")
CACHE = "GPUBOX_SPIKE_K2_CACHE"
ARMS = ("on", "off")
KINDS = ("model", "endpoint-config", "endpoint", "inference-component")  # all of the render that SageMaker gets
API = {
    "model": ("create_model", "ModelName"),
    "endpoint-config": ("create_endpoint_config", "EndpointConfigName"),
    "endpoint": ("create_endpoint", "EndpointName"),
    "inference-component": ("create_inference_component", "InferenceComponentName"),
}
SMOKE = {"content_type": "application/json", "custom_attributes": "route=/predict", "body_base64": ""}
ROUTE = SMOKE["custom_attributes"]  # the blank app's route, as gpubox's smoke calls it
BASELINE_S, TAIL_S = 60, 60  # v1's answers before the update, and v2's after it settles
LOG_LINES = 40
RUN_FILE = "k2-run.txt"  # in app/, so in the bundle and the digest


def gate(env=os.environ) -> str | None:
    """Why the spike doesn't run here (pure), checked at collection, before any fixture reaches AWS."""
    if env.get("GPUBOX_T2") != "1":
        return "real AWS spike: set GPUBOX_T2=1 and GPUBOX_SPIKE=1"
    if env.get(CACHE) not in ARMS:
        return f"set {CACHE}=on or {CACHE}=off (got {env.get(CACHE)!r})"
    return None


def version(body: bytes) -> str:
    """The version an answer names ({"version": "1"}), else its first 80 characters."""
    try:
        v = json.loads(body)
    except ValueError:
        v = None
    return (
        str(v["version"]) if isinstance(v, dict) and "version" in v else "other:" + body[:80].decode(errors="replace")
    )


# ---- offline: gpubox's own build and render ------------------------------------------------------------------------


def build(app_dir: Path, deployment: str):
    """The blank Ray app (init --blank) with the rolling T2's load and predict, its config as plan reads it, its
    selection and bundle (prepare.ray_bundle, contract.json included), with RUN_FILE naming `deployment`. No AWS
    call. Run it under a private HOME."""
    from gpubox import config
    from gpubox.config import AppConfig
    from gpubox.detect.configs import RepoFiles
    from gpubox.targets.prepare import blank_selection, ray_bundle
    from gpubox.templates.render import render_app

    render_app(app_dir)
    code = (app_dir / "app" / "deployment.py").read_text()
    (app_dir / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", VERSION_LOAD), "predict", VERSION_PREDICT)
    )
    (app_dir / "app" / RUN_FILE).write_text(deployment + "\n")  # the bundle alone doesn't name the deployment
    cfg = AppConfig(
        deployment=deployment,
        app=f"test-{deployment}",
        model="",
        revision="",
        template="",
        target=TargetName.SAGEMAKER,
        instance_type=sm.CPU_INSTANCE,
        v=config.VERSION,
    )
    sel = blank_selection(cfg)
    _, bundle, _ = ray_bundle(sel, cfg, RepoFiles.EMPTY, app_dir, SMOKE)
    return cfg, sel, bundle


def requests(cfg, sel, bundle, app_dir: Path, *, bucket: str, role: str, version: str, cache: str) -> dict[str, dict]:
    """render.deploy_requests for the app at [env] VERSION=`version`, with plan's Inputs for a fresh v 3 blank deploy
    (engine_render's engine, env, isolation, IC and startup; the one prefix; the surge instance), as {kind: request}
    for KINDS only. cache on sets the IC's EnableCaching true, as gpubox rendered it before this spike's result, and
    off leaves the block out, as K2 ran."""
    from gpubox.detect.configs import RepoFiles
    from gpubox.engines.planners import engine_render
    from gpubox.ship import model_dir
    from gpubox.targets.prepare import code_root, entrypoint_for
    from gpubox.targets.sagemaker import render

    eng = engine_render(sel, cfg, RepoFiles.EMPTY, instance=cfg.instance_type, weights_bytes=0, where=app_dir)
    inp = render.Inputs(
        deployment=cfg.deployment,
        app=cfg.app,
        model="",
        revision="",
        instance_type=cfg.instance_type,
        engine=eng.engine,
        bucket=bucket,
        runtime_role_arn=role,
        weights_files=(),
        bundle_sha256=bundle.sha256,
        bundle_files=bundle.files,
        bundle_file_sha256=bundle.file_sha256,
        wake=cfg.wake,
        warm_s=cfg.warm_s,
        surge=render.SURGE,
        user_env={"VERSION": version},
        entrypoint=entrypoint_for(cfg, code_root(cfg, app_dir)),
        one_prefix=model_dir.ModelDirSpec(bundle.sha256, None, None, {}).digest(),
        env=eng.env,
        isolated=eng.isolated,
        ic=eng.ic,
        startup_s=eng.startup_s,
        target=eng.target,
    )
    out = {r["kind"]: r["request"] for r in render.deploy_requests(inp) if r["kind"] in KINDS}
    spec = out["inference-component"]["Specification"]
    if cache == "on":
        spec["DataCacheConfig"] = {"EnableCaching": True}
    else:
        del spec["DataCacheConfig"]  # as K2 ran: no block (gpubox sends EnableCaching false since the p4d vLLM T2)
    return out


def test_k2_requests_are_gpubox_render_with_only_the_cache_switched(gpubox_home, tmp_path):
    """Offline: the spike sends gpubox's render. Off differs from on by the IC's DataCacheConfig alone, v2 from v1 by
    the Model's VERSION alone, the config allows one copy plus the surge instance, and another run ID gives another
    bundle (RUN_FILE), so the model prefix the teardown deletes is this run's."""
    a = tmp_path / "a"
    cfg, sel, bundle = build(a, "m1bk2-000000")
    on, off, two = (
        requests(cfg, sel, bundle, a, bucket="bucket", role="role", version=v, cache=c)
        for v, c in (("1", "on"), ("1", "off"), ("2", "on"))
    )
    assert list(on) == list(KINDS)
    spec = on["inference-component"]["Specification"]
    assert spec["DataCacheConfig"] == {"EnableCaching": True}
    assert off["inference-component"]["Specification"] == {
        key: v for key, v in spec.items() if key != "DataCacheConfig"
    }
    assert {kind: r for kind, r in off.items() if kind != "inference-component"} == {
        kind: r for kind, r in on.items() if kind != "inference-component"
    }
    assert on["endpoint-config"]["ProductionVariants"][0]["ManagedInstanceScaling"]["MaxInstanceCount"] == 2
    assert on["inference-component"]["RuntimeConfig"] == {"CopyCount": 1}
    assert on["model"]["EnableNetworkIsolation"] is True
    env = on["model"]["PrimaryContainer"]["Environment"]
    assert two["model"]["PrimaryContainer"]["Environment"] == {**env, "VERSION": "2"} and env["VERSION"] == "1"
    assert two["model"]["ModelName"] != on["model"]["ModelName"]
    assert two["endpoint-config"] == on["endpoint-config"]
    assert two["inference-component"]["Specification"]["ModelName"] == two["model"]["ModelName"]
    assert build(tmp_path / "b", "m1bk2-111111")[2].sha256 != bundle.sha256
    assert gate({}) and gate({"GPUBOX_T2": "1", CACHE: "On"}) and gate({"GPUBOX_T2": "1", CACHE: "on"}) is None
    assert version(b'{"version": "2"}') == "2" and version(b"<html>") == "other:<html>"


# ---- AWS -----------------------------------------------------------------------------------------------------------


def create(run, smc, kind: str, req: dict) -> str:
    """One Create* call with gpubox's rendered request as it is (its names and gpubox:app=test-<run> tags)."""
    op, key = API[kind]
    getattr(smc, op)(**req)
    run.record(kind, req[key])
    return req[key]


def create_endpoint_config(run, smc, req: dict, *, max_instances: int) -> str:
    """The rendered endpoint config, which must allow `max_instances` (its test must hold that many slots)."""
    variant = req["ProductionVariants"][0]
    assert variant["ManagedInstanceScaling"]["MaxInstanceCount"] == max_instances, variant
    testenv.require_held([variant["InstanceType"]], max_instances)
    return create(run, smc, "endpoint-config", req)


class Caller(k.Caller):
    """Spike K's caller (once a second, one call at a time, never retried) on the app's route: each answer's
    version."""

    def call(self) -> list:
        t = time.time()
        rel = round(t - self.t0, 2)
        try:
            r = self.rt.invoke_endpoint(
                EndpointName=self.ep,
                InferenceComponentName=self.ic,
                Body=BODY,
                ContentType="application/json",
                CustomAttributes=ROUTE,
            )
            return [rel, 200, round(time.time() - t, 3), version(r["Body"].read()), None]
        except ClientError as e:
            err, status = e.response.get("Error", {}), e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            return [
                rel,
                status,
                round(time.time() - t, 3),
                None,
                redact_cut(f"{err.get('Code')}: {err.get('Message')}", 240),
            ]
        except BotoCoreError as e:  # a timeout or a dropped connection: the client's own view
            return [rel, None, round(time.time() - t, 3), None, redact_cut(f"{type(e).__name__}: {e}", 240)]


def last_lines(run, ic: str, t0: float) -> dict[str, list[str]]:
    """Each copy's log stream's last LOG_LINES lines, oldest first, as "<run-relative s>: <line>": did the old copy
    log a shutdown, an error, or nothing?"""
    logs, group = run.session.client("logs"), f"/aws/sagemaker/InferenceComponents/{ic}"
    try:
        out = {}
        for s in logs.describe_log_streams(logGroupName=group)["logStreams"]:
            evs = logs.get_log_events(
                logGroupName=group, logStreamName=s["logStreamName"], startFromHead=False, limit=LOG_LINES
            )["events"]
            out[s["logStreamName"]] = [f"{e['timestamp'] / 1000 - t0:.1f}: {e['message'].strip()[:300]}" for e in evs]
        return out
    except ClientError as e:
        return {"error": [json.dumps(k.client_error(e))]}


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # MaxInstanceCount 2: the copy's instance and the surge instance
@pytest.mark.skipif(gate() is not None, reason=gate() or "")
def test_k2_ray_update_at_one_copy(tmp_path):
    from gpubox.ship import model_dir
    from gpubox.targets.sagemaker import render

    cache = os.environ[CACHE]
    out_path = OUT_DIR / f"k2-{cache}.json"
    run = sm.Run(run_id=f"m1bk2-{secrets.token_hex(3)}", session=sm.session())
    smc = run.session.client("sagemaker")
    result: dict[str, Any] = {
        "status": "failed",
        "run": run.run_id,
        "cache": cache,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decides": "whether the old Ray copy's outage in an update at one copy comes from DataCacheConfig",
        "instance": sm.CPU_INSTANCE,
        "rate_usd_h": k.RATE,
        "max_instances": 2,
    }
    watch: k.Watch | None = None
    caller: Caller | None = None
    t0 = time.time()
    try:
        stack = sm.stack_outputs(run.session)
        bucket, app_dir = stack["BucketName"], tmp_path / "app-dir"
        with pytest.MonkeyPatch.context() as mp:  # gpubox's local steps never see the real ~/.gpubox
            mp.setenv("HOME", str(tmp_path / "home"))
            cfg, sel, bundle = build(app_dir, run.run_id)
            v1, v2 = (
                requests(cfg, sel, bundle, app_dir, bucket=bucket, role=stack["RuntimeRoleArn"], version=v, cache=cache)
                for v in ("1", "2")
            )
        result["requests"] = {"v1": v1, "v2_model": v2["model"]}
        digest = model_dir.ModelDirSpec(bundle.sha256, None, None, {}).digest()
        run.record("s3-prefix", f"s3://{bucket}/{model_dir.prefix(digest)}")  # this run's alone: see the offline test
        result["prefix"] = model_dir.ModelDir(run.session.client("s3"), bucket, model_dir.prefix(digest)).build(
            digest=digest,
            bundle=bundle,
            deps_path=None,
            weights_prefix=None,
            files=[],
        )
        create(run, smc, "model", v1["model"])
        create(run, smc, "model", v2["model"])
        create_endpoint_config(run, smc, v1["endpoint-config"], max_instances=2)
        t0 = time.time()
        ep = create(run, smc, "endpoint", v1["endpoint"])
        watch = k.Watch(smc, ep, t0)
        watch.start()
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        k.note(f"k2 {run.run_id} cache={cache}: endpoint InService after {result['endpoint_s']} s")
        ic_req = v1["inference-component"]
        ic = create(run, smc, "inference-component", ic_req)
        watch.ic = ic
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=render.ic_deadline({"request": ic_req}))["seconds"]
        k.note(f"IC InService after {result['ic_s']} s")
        caller = Caller(run.session.client("sagemaker-runtime", config=k.RT), ep, ic, t0)
        caller.start()
        result["t_calls_start"] = round(time.time() - t0, 1)
        t_ok = time.time()
        while not any(r[1] == 200 for r in caller.records):
            k.guard(watch)
            assert time.time() - t_ok < 600, caller.records[-3:]
            time.sleep(1)
        result["first_200_after_in_service_s"] = round(time.time() - t_ok, 1)
        time.sleep(BASELINE_S)
        update = render.roll_request(ic, v2["inference-component"]["Specification"])["request"]
        t_call = time.time()
        smc.update_inference_component(**update)
        result["update"] = {"t_call": round(t_call - t0, 1), "request": update}
        k.note("update sent, no DeploymentConfig")
        result["update"].update(k.wait_update(watch, t_call))
        result["update"]["state_at_end"] = {key: v for key, v in watch.latest.items() if key != "t_abs"}
        k.note(f"update over: {result['update']['state_at_end']}")
        time.sleep(TAIL_S)
        result["log_streams"] = k.ic_streams(run, ic, t0)
        result["last_lines"] = last_lines(run, ic, t0)
        result["status"] = "passed"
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
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(k.scrub(result), indent=1) + "\n", encoding="utf-8")
    assert result["leftovers"] == []


def finish(result: dict, watch: k.Watch, caller: Caller | None, t_end: float) -> None:
    """The failed calls with their times, the update's events and traffic (spike K's summaries), the states, the
    instance count at every 5 s sample, and the cost."""
    records = caller.records if caller is not None else []
    result["failed_calls"] = [
        {"t": r[0], "status": r[1], "latency_s": r[2], "error": r[4]} for r in records if r[1] != 200
    ]
    up = result.get("update", {})
    if "t_end" in up:
        t_to = up["t_end"] + TAIL_S
        up["events"] = k.events(watch.states, up["t_call"], t_to + 1)
        up["traffic"] = k.traffic(records, up["t_call"], t_to, {"1": "v1", "2": "v2"})
    result["timeline"] = k.runs(records)
    result["states"] = watch.states
    result["instance_counts"] = [[round(t - watch.t0, 1), n] for t, n in watch.counts]
    result["documents"] = watch.docs
    result["watch_errors"] = watch.errors
    mins = k.instance_minutes(watch.counts, watch.t0, t_end)
    result["cost"] = {
        "endpoint_minutes": round((t_end - watch.t0) / 60, 1),
        "instance_minutes_observed": mins["observed"],
        "instance_minutes_upper": mins["upper"],
        "usd_observed": round(mins["observed"] * k.RATE / 60, 3),
        "usd_upper": round(mins["upper"] * k.RATE / 60, 3),
    }

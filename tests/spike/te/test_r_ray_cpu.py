"""Spikes R1 and R2 (task-endpoints study 7.2) on one ml.c6i.xlarge endpoint with MaxInstanceCount 2, the pinned Ray
CPU DLC and the probe app (tests/spike/te/apps/probe: its constructor sleeps 90 s). In order, on the IC `probe`:

- (iv) at IC start: /echo every 2 s for 120 s from InService (`r2.start_errors`);
- R1: a multipart body through InvokeEndpoint (`r1`); R2 (i): a buffered 100 kB reply through the stream API
  (`r2.one_part`); a container 400, 413 and 500 (`r2.model_errors`, and the 500 through the stream API); InferenceId
  (`r2.headers_seen`, `r2.inference_id`);
- R2 (ii): /slow 70 s through both APIs, then the copy's own count of finished and cancelled sleeps (`r2.slow_70s`);
- R2 (iii): 6,291,456 (the promise, as a control), 7, 20 and 26 MB replies through both APIs (`r2.sizes`);
- (iv) at scale-out: CopyCount 2, /echo every 2 s until 120 s past the call that saw 2 copies (`r2.scale_out_errors`).

Then, on a second IC `b58` (the same app, with RAYSERVE_BACKEND_TIMEOUT=58 as Task 15 renders every Ray container),
its start and /slow 70 s again (`r2.backend_58`). Writes docs/spikes/te/r.json, redacted, with the decision lines
(`decisions`). Only SigV4 InvokeEndpoint reaches the endpoint: nothing is public. Everything is tagged
gpubox:app=test-<run> and torn down in `finally`. Cost: ml.c6i.xlarge at $0.204/h (Pricing API, SageMaker Hosting,
us-east-1, read 2026-10-14) for about 45 endpoint minutes, plus about 20 of a second instance: about $0.22."""

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from gpubox.engines import images
from tests.spike import sm
from tests.spike.perf.common import redact, redact_cut
from tests.spike.te import r, v

OUT = Path("docs/spikes/te/r.json")
APP = Path(__file__).with_name("apps") / "probe"
LOAD_S = 90
SIZES = (r.PROMISE, 7_000_000, 20_000_000, 26_000_000)
BACKEND_S = 58  # Task 15's RAY_ENV: the adapter gives up 2 s before SageMaker's 60 s
RATE = 0.204  # Pricing API, AmazonSageMaker Hosting ml.c6i.xlarge, us-east-1 on-demand, read 2026-10-14
ESTIMATE_MIN = {"first": 45, "second": 20}  # endpoint minutes of each instance
# Each IC (and its Model) is named for what it serves, so each has its own name and log group (spike V's run 1 reused
# one name and a later create met "already existing").
IC_SUFFIXES = {"probe": "probe", "b58": "b58"}
MEMORY_MB, CPUS = 4096, 2  # one copy per ml.c6i.xlarge: a second copy needs the second instance


def note(msg: str) -> None:
    """A progress line under `pytest -s` (the run takes about 45 minutes)."""
    print(f"[spike r {datetime.now(timezone.utc):%H:%M:%S}Z] {msg}", flush=True)


def echo(rt, ep, ic, body: bytes, ctype: str, inference_id=None) -> tuple[dict, dict]:
    got = r.invoke(rt, ep, ic, body, "route=/echo", ctype, inference_id=inference_id)
    return got, (json.loads(got.get("body", "{}")) if got["status"] == 200 else {})


def slow_70s(run, ep, ic) -> dict:
    rt, slow = r.runtime(run), json.dumps({"seconds": 70}).encode()
    out: dict[str, Any] = {"non_stream": r.invoke(rt, ep, ic, slow, "route=/slow")}
    out["stream"] = r.invoke_stream(rt, ep, ic, slow, "route=/slow")
    time.sleep(15)  # let a sleep SageMaker gave up on finish (at 70 s) or be cancelled
    state = r.invoke(rt, ep, ic, b"{}", "route=/state")
    out["app_state"] = json.loads(state["body"]) if state["status"] == 200 else state
    return out


def check_r1(run, ep, ic) -> dict:
    body, ctype = r.multipart()
    got, seen = echo(r.runtime(run), ep, ic, body, ctype)
    r1 = {
        **{k: got[k] for k in ("status", "s")},
        "sent_bytes": len(body),
        "content_type_sent": ctype,
        "content_type_seen": seen.get("content_type"),
        "fields": seen.get("fields"),
        "same_bytes": seen.get("bytes") == len(body),
        "same_sha256": seen.get("sha256") == hashlib.sha256(body).hexdigest(),
        "same_content_type": seen.get("content_type") == ctype,
        "headers": seen.get("headers"),
    }
    return r1 if got["status"] == 200 else {**r1, "error": got}


def check_r2(run, ep, ic, r2: dict) -> None:
    """R2 (i) to (iii), the container's errors and InferenceId, each key written as soon as it is measured."""
    rt = r.runtime(run)
    r2["one_part"] = r.invoke_stream(rt, ep, ic, json.dumps({"bytes": 100_000}).encode(), "route=/big")
    fail = {s: json.dumps({"status": s}).encode() for s in (400, 413, 500)}
    r2["model_errors"] = {s: r.invoke(rt, ep, ic, b, "route=/fail") for s, b in fail.items()}
    r2["model_errors_stream"] = {500: r.invoke_stream(rt, ep, ic, fail[500], "route=/fail")}
    sent = f"gpubox-spike-r-{run.run_id}"
    _, seen = echo(rt, ep, ic, b"{}", "application/json", inference_id=sent)
    r2["headers_seen"] = seen.get("headers")  # does InferenceId reach the container? (Task 8's request IDs)
    r2["inference_id"] = {"sent": sent, "echoed": seen.get("inference_id")}
    r2["slow_70s"] = slow_70s(run, ep, ic)
    r2["sizes"] = {}
    for n in SIZES:
        req = json.dumps({"bytes": n}).encode()
        r2["sizes"][n] = {
            "invoke": r.invoke(rt, ep, ic, req, "route=/big"),
            "stream": r.invoke_stream(rt, ep, ic, req, "route=/big"),
        }


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # MaxInstanceCount 2: two of the account's instance slots
def test_r1_r2_on_a_ray_cpu_ic(aws_stack):
    run = sm.new_run("ter")
    ray = images.engine("ray-cpu")
    result: dict[str, Any] = {
        "status": "failed",
        "run": run.run_id,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "instance": sm.CPU_INSTANCE,
        "image": {"key": ray.key, "tag": ray.tag, "ray": ray.version, "digest": ray.uri.split("@")[1]},
        "load_s": LOAD_S,
        "ic": {k: {"suffix": s, "cpus": CPUS, "memory_mb": MEMORY_MB} for k, s in IC_SUFFIXES.items()},
        "rate_usd_h": RATE,
        "cost_estimate": {
            "minutes": ESTIMATE_MIN,
            "usd": v.cost_usd(sum(ESTIMATE_MIN.values()) * 60, RATE),
            "rate": "AWS Pricing API, AmazonSageMaker Hosting, us-east-1 on-demand, read 2026-10-14",
        },
    }
    r2: dict[str, Any] = {}
    result["r2"] = r2
    t_endpoint = t_second = None
    try:
        bundle = sm.upload_bundle(run, APP)
        data = {"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"}
        env = {"PROBE_LOAD_S": str(LOAD_S)}
        m = sm.create_model(run, IC_SUFFIXES["probe"], ray.uri, env=env, data=data)
        m58 = sm.create_model(
            run, IC_SUFFIXES["b58"], ray.uri, env={**env, "RAYSERVE_BACKEND_TIMEOUT": str(BACKEND_S)}, data=data
        )
        cfg = sm.create_endpoint_config(run, sm.CPU_INSTANCE, max_instances=2)
        t_endpoint = time.time()
        ep = sm.create_endpoint(run, cfg)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        note(f"{run.run_id}: endpoint InService after {result['endpoint_s']} s")

        # (iv) at IC start
        ic = sm.create_ic(run, ep, m, cpus=CPUS, memory_mb=MEMORY_MB, suffix=IC_SUFFIXES["probe"])
        up = r.wait_in_service(run, ic)
        result["ic"]["probe"]["in_service"] = up
        note(f"IC probe InService after {up['seconds']} s: start window")
        start = r.summarize(r.watch(run, ep, ic, LOAD_S + 30))
        start["ready_after_in_service_s"] = r.loading_gap(start, up["epoch"])
        r2["start_errors"] = start

        note("R1, R2 (i)-(iii)")
        result["r1"] = check_r1(run, ep, ic)
        check_r2(run, ep, ic, r2)

        # (iv) at scale-out: the second copy needs the second instance
        note("scale-out to 2 copies")
        t_second = time.time()
        run.session.client("sagemaker").update_inference_component_runtime_config(
            InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 2}
        )
        scale = r.summarize(r.watch(run, ep, ic, LOAD_S + 30, copies_target=2, after_s=LOAD_S + 30, cap_s=1800))
        if scale["copies_reached_s"] is not None:
            scale["ready_after_in_service_s"] = r.loading_gap(
                scale, scale["t0_epoch"] + scale["copies_reached_s"], before=set(start["copies_seen"])
            )
        r2["scale_out_errors"] = scale
        result["ic"]["probe"]["log"] = r.probe_log(run, ic)
        result["ic"]["probe"]["drop_s"] = sm.drop_ic(run, ic, poll_s=10)

        # gpubox's rendering: RAYSERVE_BACKEND_TIMEOUT=58 (Task 15), its start and /slow 70 s
        note(f"scale-out window done ({scale['non_200']} non-200); IC b58")
        ic58 = sm.create_ic(run, ep, m58, cpus=CPUS, memory_mb=MEMORY_MB, suffix=IC_SUFFIXES["b58"])
        up58 = r.wait_in_service(run, ic58)
        result["ic"]["b58"]["in_service"] = up58
        start58 = r.summarize(r.watch(run, ep, ic58, LOAD_S + 30))
        start58["ready_after_in_service_s"] = r.loading_gap(start58, up58["epoch"])
        r2["backend_58"] = {"env": {"RAYSERVE_BACKEND_TIMEOUT": str(BACKEND_S)}, "start_errors": start58}
        r2["backend_58"]["slow_70s"] = slow_70s(run, ep, ic58)
        result["ic"]["b58"]["log"] = r.probe_log(run, ic58)

        result["decisions"] = r.decisions(result)
        assert result["decisions"]["multipart_passes"], result["r1"]
        result["status"] = "passed"
        note("passed; teardown")
    except Exception as e:
        result["error"] = redact_cut(f"{type(e).__name__}: {e}", 2000)
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        end = time.time()
        if t_endpoint is not None:
            result["endpoint_minutes"] = round((end - t_endpoint) / 60, 1)
            result["second_instance_minutes"] = round((end - t_second) / 60, 1) if t_second else 0
            # upper bound: billed from CreateEndpoint (SageMaker bills from about InService) and the second instance
            # from the scale-out request to teardown's end
            result["cost_usd"] = v.cost_usd((end - t_endpoint) + ((end - t_second) if t_second else 0), RATE)
        OUT.write_text(json.dumps(redact(result), indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []

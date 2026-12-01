"""T2 GPU: SGLang's speed settings on SageMaker, for real (spec docs/specs/2026-11-09-sglang-speed-args.md). One
ml.p4d.24xlarge in us-east-1 serving Tongyi-MAI/Z-Image-Turbo at its pin (the SGLang T2's image fixture: 8 replicas
of 1 GPU).

1. Deploy as init writes it (no speed setting), ping, then one image job (test_t2_sglang.IMAGE: 1024x1024, 8 steps,
   the turbo model's own few steps): SGLang's inference time, the time per step and the PNG's bytes.
2. gpubox.toml gains `[engine_args] enable_torch_compile = true` and `cache_dit = true`. Plan
   refuses it (eval-gate-required) without --accept-quality-risk; with it the plan records both risks, the argv has
   `--enable-torch-compile true` and the container's env the variable. Deploy it (an update in place on the same
   endpoint), ping, then the same job.
3. The jobs' numbers (the speed settings' twice: the first may pay the compile) go to one MEASURED line (harness.measured): a speed-up is recorded, never asserted.
4. Down: the receipt leaves nothing, then the reaper, whatever failed.

Run (TMPDIR on a disk path, as test_t2_sglang.py says: staging the 33 GB needs room):
    GPUBOX_T2=1 uv run pytest -m aws tests/integration/aws/test_t2_sglang_speed.py -rP
then `python -m tests.reaper.reap --verify`.
Cost (ml.p4d.24xlarge $25.2513/h, billed whole; staging comes before the endpoint, unbilled): about 45
endpoint-instance minutes (the start, the update's surge instance, which also compiles at its start, two jobs), about
$19; at worst about 90 min, about $38."""

import contextlib
import json
import time

import pytest

from gpubox import instances
from gpubox.config import APP_FILE, load_app
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker.preflight import quota_value
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_fill_node import P4D_CAP, ic_state, live_of, said, wait_for
from tests.integration.aws.test_t2_sglang import IMAGE, JOB_S, LEGS, call, down, job, png_ok, wait_done
from tests.integration.aws.test_t2_vllm_tp import FIXTURES

TYPE = "ml.p4d.24xlarge"
RUN_PEAK = 2  # one instance, and the update's surge one
MODEL = LEGS["image"].model  # a test fixture, never product code
JOB = {**IMAGE, "seed": 0}
SPEED = {"enable_torch_compile": True, "cache_dit": True}
RISKS = ["cache_dit=true", "enable_torch_compile=true"]


def serving(t2, dep: str) -> None:
    """In service with one copy, and the adapter answers its ping."""
    harness.wait_in_service(t2.admin, dep)
    wait_for(lambda: ic_state(t2.admin, dep)[0], lambda c: c == 1, 15 * 60, "one copy serving")
    ping, code = call(t2, dep, {"op": "ping"})
    assert ping is not None, code


def timed_job(t2, dep: str, out) -> dict:
    """JOB as a raw submit, waited for, then fetched by id as `gpubox invoke --job` resumes one (which deletes it):
    SGLang's inference time, the time per step and the PNG's bytes (the file deleted after)."""
    body, code = call(t2, dep, {"op": "submit", **JOB})
    assert body is not None, code
    st = wait_done(t2, dep, body["id"], JOB_S)
    assert st is not None and st["status"] == "done", said(st)
    got, _ = job(t2, dep, {"id": body["id"]}, out)
    assert "error" not in got, said(got)
    data = out.read_bytes()
    out.unlink()
    assert png_ok(data), len(data)
    took = st.get("inference_time_s")
    step = round(took / JOB["num_inference_steps"], 3) if took else None
    return {"inference_time_s": took, "step_s": step, "bytes": len(data)}


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one ml.p4d.24xlarge SGLang endpoint at a time (gpu.lock)")
@pytest.mark.aws_instances(RUN_PEAK)
def test_sglang_speed_settings_deploy_and_answer_then_down_leaves_nothing(t2, approve_plan):
    admin = t2.admin  # never t2 in an assert: its repr names the account
    assert harness.REGION == "us-east-1" == admin.region_name, "this run is us-east-1 only"
    dep, d = t2.init_model("speed", MODEL, instance_type=TYPE, revision=FIXTURES[MODEL]["sha"], startup_timeout_s=1800)
    up = live_of(admin, TYPE)
    free = int(quota_value(admin.client("service-quotas"), instances.load()[TYPE].quota_code)) - up
    if up + RUN_PEAK > P4D_CAP or free < RUN_PEAK:
        pytest.skip(f"{up} {TYPE} up in the region, {free} free in its endpoint quota: this run needs {RUN_PEAK}")
    standing = [said(f"{i['kind']} {i['name']}") for i in t2.standing(dep)]
    assert standing == [], standing
    out, doc, downed, got = t2.tmp / "speed.png", None, False, {}
    try:
        doc = harness.plan("deploy", d)
        harness.deploy(doc, approve_plan)
        serving(t2, dep)
        got["baseline"] = timed_job(t2, dep, out)
        cfg = load_app(d / APP_FILE)
        cfg.engine_args = {**cfg.engine_args, **SPEED}
        harness.rewrite_app(d, cfg)
        with pytest.raises(GpuboxError) as e:
            harness.plan("deploy", d)
        assert e.value.code == "eval-gate-required", e.value.code
        doc = harness.plan("deploy", d, accept_quality_risk=True)
        assert doc["quality_risk"] == RISKS, said(doc["quality_risk"])
        env = harness.model_request(doc)["PrimaryContainer"]["Environment"]
        argv = json.loads(env["GPUBOX_SGLANG_ARGV"])
        assert argv[argv.index("--enable-torch-compile") + 1] == "true", said(argv)
        assert env["SGLANG_CACHE_DIT_ENABLED"] == "true", said(env)
        t0 = time.monotonic()
        harness.deploy(doc, approve_plan)
        serving(t2, dep)
        update_s = round(time.monotonic() - t0, 1)
        got["speed"] = timed_job(t2, dep, out)
        got["speed_again"] = timed_job(t2, dep, out)  # the first may pay the compile (2026-11-09: 16x the baseline)
        harness.measured("sglang speed", update_s=update_s, job=JOB, **got)
        down(t2, dep, d, doc, approve_plan)
        downed = True
    finally:
        if doc is not None and not downed:  # the deployment down first, whatever failed
            with contextlib.suppress(Exception):
                down(t2, dep, d, doc, approve_plan)
        out.unlink(missing_ok=True)  # no media kept
        left = [said(f"{i['kind']} {i['name']}") for i in t2.reap(dep)]
    assert left == [], left

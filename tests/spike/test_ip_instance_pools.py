"""Instance pools spike (2026-11-17): a gpubox-shaped endpoint (inference components, managed instance scaling,
MinInstanceCount 0, IDLE_RELEASE, network isolation) with ProductionVariant InstancePools in place of InstanceType.
On CPU types (the test account has no spare GPU type but p4d; human 2026-11-17: tests stay on c6i and p4d):
(a) the config is accepted, by the admin and under the operator role's InstanceTypes cap and a session policy pin;
(b) one IC Specification places on whichever pool came up; (c) copies 0, instances 0, then an alarm wake; (d) an
in-place IC update (a new model, the surge instance); (e) what Describe reports per pool. The GPU shape: its endpoint
config only."""

import json
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from gpubox.engines import images
from gpubox.targets.sagemaker import session_policy
from tests.harness import testenv
from tests.spike import sm

OUT = Path("docs/spikes/ip/instance-pools.json")
GPU_OUT = Path("docs/spikes/ip/instance-pools-gpu-config.json")
POOLS = ["ml.c6i.xlarge", "ml.c6i.2xlarge"]  # same arch and engine image; endpoint quota 50 each
GPU = "ml.p4d.24xlarge"
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
EMBED = {"inputs": "hello"}


def _config(run, name: str, types: list[str], role: str, max_instances: int, ami: str | None = None) -> dict:
    variant: dict[str, Any] = {
        "VariantName": "AllTraffic",
        "InstancePools": [{"InstanceType": t, "Priority": i + 1} for i, t in enumerate(types)],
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
    return {
        "EndpointConfigName": name,
        "ExecutionRoleArn": role,
        "ProductionVariants": [variant],
        "EnableNetworkIsolation": True,
        "Tags": run.tags(),
    }


def _err(e: ClientError) -> str:
    msg = e.response["Error"].get("Message", "")
    # no ARN: the caller's and the resource's carry the account
    return e.response["Error"]["Code"] + (" (not authorized)" if "not authorized" in msg else f": {msg[:200]}")


def _stack_param(s, key: str) -> str:
    st = s.client("cloudformation").describe_stacks(StackName=sm.STACK)["Stacks"][0]
    return next(p["ParameterValue"] for p in st["Parameters"] if p["ParameterKey"] == key)


def _iam_probe(run, admin, out: dict) -> dict:
    """CreateEndpointConfig with pools as the operator role (the stack's AllowedInstanceTypes cap) and with the
    session policy's pin (one approved type, then the list of pool types). No endpoint: nothing bills."""
    allowed = [t.strip() for t in _stack_param(admin, "AllowedInstanceTypes").split(",")]
    assert POOLS[0] in allowed and GPU in allowed and POOLS[1] not in allowed, allowed
    both = [POOLS[0], GPU]  # two types the stack allows
    cases = [
        ("role cap, every pool allowed", both, None),
        ("role cap, a pool left out", POOLS, None),
        ("pin one type, pools add a second", both, POOLS[0]),
        ("pin the pool list", both, both),
    ]
    found: dict[str, str] = {}
    for n, (what, types, pin) in enumerate(cases):
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {"Effect": "Allow", "Action": "*", "Resource": "*"},
                *(session_policy.pin("sagemaker:CreateEndpointConfig", pin) if pin else []),  # type: ignore[arg-type]
            ],
        }
        c = admin.client("sts").assume_role(
            RoleArn=out["RoleArn"],
            RoleSessionName=f"gpubox-spike-{run.run_id}-{n}",
            DurationSeconds=900,
            Policy=json.dumps(policy),
        )["Credentials"]
        smc = sm.boto3.Session(
            aws_access_key_id=c["AccessKeyId"],
            aws_secret_access_key=c["SecretAccessKey"],
            aws_session_token=c["SessionToken"],
            region_name=sm.REGION,
        ).client("sagemaker")
        name = run.name(f"iam{n}")
        try:
            smc.create_endpoint_config(**_config(run, name, types, out["RuntimeRoleArn"], 1))
            run.record("endpoint-config", name)
            found[what] = "accepted"
        except ClientError as e:
            found[what] = _err(e)
    return found


def _snap(run, ep: str, ic: str | None = None) -> dict:
    smc = run.session.client("sagemaker")
    d = smc.describe_endpoint(EndpointName=ep)
    v = (d.get("ProductionVariants") or [{}])[0]
    out: dict[str, Any] = {
        "t": round(time.time()),
        "endpoint": d["EndpointStatus"],
        "variant": {
            k: v.get(k)
            for k in ("CurrentInstanceCount", "DesiredInstanceCount", "InstancePools", "VariantStatus", "InstanceType")
            if k in v
        },
    }
    if ic:
        d = smc.describe_inference_component(InferenceComponentName=ic)
        spec = d.get("Specification") or {}
        out["ic"] = {
            "status": d["InferenceComponentStatus"],
            "runtime": d.get("RuntimeConfig"),
            "model": spec.get("ModelName"),
            "spec_keys": sorted(spec),
            "spec_instance_type": spec.get("InstanceType"),
            "specifications": [
                {"InstanceType": x.get("InstanceType"), "ModelName": x.get("ModelName")}
                for x in d.get("Specifications") or []
            ],
        }
    return out


def _until(run, ep, ic, done, deadline_s: int, log: list, poll_s: int = 30) -> float:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        snap = _snap(run, ep, ic)
        if not log or {k: v for k, v in snap.items() if k != "t"} != {k: v for k, v in log[-1].items() if k != "t"}:
            log.append(snap)
        if done(snap):
            return round(time.time() - t0, 1)
        time.sleep(poll_s)
    raise TimeoutError(f"not done after {deadline_s}s: {log[-1]}")


def _wait_200(run, ep, ic, body, deadline_s: int) -> tuple[float, list]:
    t0, codes = time.time(), []
    while time.time() - t0 < deadline_s:
        code, out, _ = sm.invoke(run, ep, ic, body)
        if not codes or codes[-1][0] != code:
            codes.append((code, out.decode(errors="replace")[:200]))
        if code == 200:
            return round(time.time() - t0, 1), codes
        time.sleep(30)
    raise TimeoutError(f"no 200 after {deadline_s}s: {codes}")


def _save(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")


@pytest.mark.aws
@pytest.mark.aws_instances(3)
def test_ip_instance_pools_cpu():
    run = sm.new_run("ip")
    engine = images.engine("tei-cpu")
    result: dict[str, Any] = {"passed": False, "pools": POOLS, "image": engine.key, "log": []}
    smc, log = run.session.client("sagemaker"), result["log"]
    out = sm.stack_outputs(run.session)
    try:
        result["iam"] = _iam_probe(run, run.session, out)
        _save(OUT, result)
        weights = sm.stage(run, *BGE)
        data = {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}
        model = sm.create_model(
            run, "model", engine.uri, env={"HF_MODEL_ID": "/opt/ml/model"}, data=data, isolated=True
        )
        # (a) the admin's config: pools in place of InstanceType, MIS min 0, max 2 (one instance + the surge)
        testenv.require_held(POOLS, 3)
        cfg = run.name("cfg")
        smc.create_endpoint_config(**_config(run, cfg, POOLS, out["RuntimeRoleArn"], 2))
        run.record("endpoint-config", cfg)
        read = smc.describe_endpoint_config(EndpointConfigName=cfg)["ProductionVariants"][0]
        result["a_config_readback"] = {k: v for k, v in read.items() if k != "VariantName"}
        ep = sm.create_endpoint(run, cfg)
        t0 = time.time()
        try:
            result["a_endpoint_s"] = sm.wait_endpoint(run, ep, deadline_s=3600)
        finally:
            log.append(_snap(run, ep))
            result["a_failure"] = smc.describe_endpoint(EndpointName=ep).get("FailureReason")
            _save(OUT, result)
        # (b) one Specification on whichever type came up
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=2048, startup_s=900)
        result["b_wait"] = sm.wait_ic(run, ic, deadline_s=1500)
        result["b_snap"] = _snap(run, ep, ic)
        result["b_wait_s"], result["b_codes"] = _wait_200(run, ep, ic, EMBED, 600)
        _save(OUT, result)
        # (c) copies 0 set directly (as gpubox stop does; IDLE_RELEASE drops the instance), then the wake alarm: a
        # no-capacity invoke, the step policy sets copies to 1, an instance launches by priority
        result["c_arm"] = sorted(sm.arm_scale_to_zero(run, ic))
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 0})
        result["c_to_zero_copies_s"] = _until(
            run, ep, ic, lambda s: s["ic"]["runtime"]["CurrentCopyCount"] == 0, 1800, log
        )
        result["c_to_zero_instances_s"] = _until(
            run, ep, ic, lambda s: s["variant"].get("CurrentInstanceCount", 0) == 0, 3600, log
        )
        result["c_zero_snap"] = _snap(run, ep, ic)
        _save(OUT, result)
        result["c_wake_s"], result["c_codes"] = _wait_200(run, ep, ic, EMBED, 3600)
        result["c_woken_snap"] = _snap(run, ep, ic)
        _save(OUT, result)
        # (d) in place: a new model on the IC at 1 copy, no rolling policy (SageMaker's default: a new copy beside the
        # old, here on a second instance, since one copy's 2 cores and 2 GB leave no room on a c6i.xlarge for two)
        model2 = sm.create_model(
            run,
            "model2",
            engine.uri,
            env={"HF_MODEL_ID": "/opt/ml/model", "MAX_BATCH_TOKENS": "8192"},
            data=data,
            isolated=True,
        )
        spec = smc.describe_inference_component(InferenceComponentName=ic)["Specification"]
        new = {"ModelName": model2, **{k: spec[k] for k in ("ComputeResourceRequirements", "StartupParameters")}}
        smc.update_inference_component(InferenceComponentName=ic, Specification=new)
        time.sleep(20)
        result["d_update_s"] = _until(
            run,
            ep,
            ic,
            lambda s: s["ic"]["status"] in {"InService", "Failed"} and s["ic"]["model"] == model2,
            3600,
            log,
            15,
        )
        d = smc.describe_inference_component(InferenceComponentName=ic)
        result["d_failure"] = d.get("FailureReason")
        result["d_wait_s"], result["d_codes"] = _wait_200(run, ep, ic, EMBED, 600)
        result["d_snap"] = _snap(run, ep, ic)
        _save(OUT, result)
        result["total_s"] = round(time.time() - t0, 1)
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        _save(OUT, result)
    assert result["leftovers"] == []


@pytest.mark.aws
def test_ip_instance_pools_gpu_config():
    """The GPU shape, config only (nothing launches, so no type beyond p4d runs): one pool is refused (InstancePools
    takes 2 to 5); p4d then p4de, with the vLLM engine's InferenceAmiVersion, is accepted and read back."""
    run = sm.new_run("ipg")
    engine = images.engine(images.vllm_key(GPU))
    types = [GPU, "ml.p4de.24xlarge"]
    ami = images.ami_for(engine, GPU)[0]
    assert ami == images.ami_for(engine, types[1])[0]
    result: dict[str, Any] = {"passed": False, "pools": types, "image": engine.key, "ami": ami}
    smc, role = run.session.client("sagemaker"), sm.stack_outputs(run.session)["RuntimeRoleArn"]
    try:
        try:
            smc.create_endpoint_config(**_config(run, run.name("one"), [GPU], role, 1, ami=ami))
            run.record("endpoint-config", run.name("one"))
            result["one_pool"] = "accepted"
        except ClientError as e:
            result["one_pool"] = _err(e)
        cfg = run.name("cfg")
        smc.create_endpoint_config(**_config(run, cfg, types, role, 2, ami=ami))
        run.record("endpoint-config", cfg)
        read = smc.describe_endpoint_config(EndpointConfigName=cfg)["ProductionVariants"][0]
        result["config_readback"] = {k: v for k, v in read.items() if k != "VariantName"}
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        _save(GPU_OUT, result)
    assert result["leftovers"] == []

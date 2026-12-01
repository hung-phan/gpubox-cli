"""SageMaker instance pools (spike 2026-11-17, docs/spikes/2026-11-17-instance-pools.md): which fallback types a GPU
plan picks, how the plan prices them, the endpoint config they render, the session policy's pin and the status of a
pooled endpoint. All pure."""

import json

import pytest
from botocore.exceptions import ClientError

from gpubox import instances
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from gpubox.targets.sagemaker import render, session_policy, status
from gpubox.targets.sagemaker.aws import approved_types
from gpubox.targets.sagemaker.instance_walk import MAX_FALLBACKS, pool_fallbacks, pools_price, same_host
from gpubox.targets.sagemaker.plan_warnings import pool_quota_warning
from tests.unit.test_sagemaker_render import inputs

REGION = "us-east-1"
RATES = instances.rates(REGION)
L4 = ["ml.g6.xlarge", "ml.g6.2xlarge", "ml.g6.4xlarge", "ml.g6.8xlarge", "ml.g6.12xlarge", "ml.g5.xlarge"]
OK = {"ok": True, "quota_code": "L-1", "raise_to": 1, "request_url": "https://q/L-1"}
NONE = {"ok": False, "quota_code": "L-2", "raise_to": 3, "request_url": "https://q/L-2"}


def ami(t: str) -> str | None:
    return images.ami_for(images.engine(images.vllm_key(t)), t)[0]


def test_fallbacks_are_the_same_gpu_host_cheapest_first_up_to_two():
    """Same GPU model and count, at least the type's vCPUs and memory, the same AMI: g6.2xlarge and g6.4xlarge after
    g6.xlarge (not g6.12xlarge's 4 GPUs, not g5's A10G), cheapest first, MAX_FALLBACKS of them."""
    kept, short = pool_fallbacks("ml.g6.xlarge", L4, rates=RATES, quota_of=lambda _t: OK, ami_of=ami)
    assert [t for t, _ in kept] == ["ml.g6.2xlarge", "ml.g6.4xlarge"] and len(kept) == MAX_FALLBACKS
    assert short == []
    # a named bigger type: only types at least as big follow it
    kept, _ = pool_fallbacks("ml.g6.4xlarge", L4, rates=RATES, quota_of=lambda _t: OK, ami_of=ami)
    assert [t for t, _ in kept] == ["ml.g6.8xlarge"]
    c = instances.load()
    assert not same_host(c["ml.g6.4xlarge"], c["ml.g6.2xlarge"])  # fewer vCPUs: the IC may not fit
    assert not same_host(c["ml.c6i.xlarge"], c["ml.c6i.2xlarge"])  # CPU apps keep one type


def test_a_type_without_quota_is_left_out_and_named_and_a_failed_read_is_dropped():
    def quota(t):
        if t == "ml.g6.2xlarge":
            return NONE
        if t == "ml.g6.4xlarge":
            raise ClientError({"Error": {"Code": "Throttling", "Message": "slow"}}, "GetServiceQuota")
        return OK

    kept, short = pool_fallbacks("ml.g6.xlarge", L4, rates=RATES, quota_of=quota, ami_of=ami)
    assert [t for t, _ in kept] == ["ml.g6.8xlarge"] and short == [("ml.g6.2xlarge", NONE)]
    w = pool_quota_warning("ml.g6.xlarge", short)
    assert w["code"] == "instance-pool-no-quota"
    assert "ml.g6.2xlarge would be a fallback if ml.g6.xlarge has no capacity" in w["message"]
    assert "raise L-2 to at least 3 at https://q/L-2" in w["message"]


def test_another_ami_is_no_fallback():
    kept, _ = pool_fallbacks(
        "ml.g6.xlarge", L4, rates=RATES, quota_of=lambda _t: OK, ami_of=lambda t: "a" if t == "ml.g6.xlarge" else "b"
    )
    assert kept == []


def test_the_plan_prices_the_most_expensive_pool_and_lists_each():
    one = pools_price("ml.g6.xlarge", [], REGION)
    assert one == instances.price("ml.g6.xlarge", REGION)
    p = pools_price("ml.g6.xlarge", ["ml.g6.2xlarge", "ml.g6.4xlarge"], REGION)
    assert p["usd"] == RATES["ml.g6.4xlarge"] and p["as_of"]
    assert p["source"].endswith("of ml.g6.4xlarge, the most expensive of 3 instance pools")
    assert p["parts"] == (
        f"instance pools by priority, the next when one has no capacity: ml.g6.xlarge ${RATES['ml.g6.xlarge']}/h, ml.g6.2xlarge "
        f"${RATES['ml.g6.2xlarge']}/h, ml.g6.4xlarge ${RATES['ml.g6.4xlarge']}/h"
    )


def _pooled():
    t = "ml.g6.xlarge"
    return render.deploy_requests(
        inputs(instance_type=t, engine=images.for_instance(t), fallbacks=("ml.g6.2xlarge", "ml.g6.4xlarge"))
    )


def test_the_endpoint_config_renders_instance_pools_in_place_of_the_type():
    reqs = _pooled()
    render.validate(reqs)
    render.lint(reqs)
    v = next(r for r in reqs if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]
    assert "InstanceType" not in v and v["InferenceAmiVersion"]
    assert v["InstancePools"] == [
        {"InstanceType": "ml.g6.xlarge", "Priority": 1},
        {"InstanceType": "ml.g6.2xlarge", "Priority": 2},
        {"InstanceType": "ml.g6.4xlarge", "Priority": 3},
    ]
    assert render.variant_types(dict(v, InstancePools=list(reversed(v["InstancePools"])))) == [
        "ml.g6.xlarge",
        "ml.g6.2xlarge",
        "ml.g6.4xlarge",
    ]
    assert render.variant_types({}) == []
    del v["InferenceAmiVersion"]
    with pytest.raises(GpuboxError) as e:
        render.lint(reqs)
    assert "ml.g6.xlarge without an InferenceAmiVersion" in e.value.cause
    # no fallbacks: InstanceType alone, as before
    plain = next(r for r in render.deploy_requests(inputs()) if r["kind"] == "endpoint-config")
    assert plain["request"]["ProductionVariants"][0]["InstanceType"] == "ml.c6i.xlarge"


def test_the_session_may_create_only_the_approved_pools():
    """The pin lists every pool's type (the spike: SageMaker puts each in sagemaker:InstanceTypes, and a pin of one
    type refuses the pooled config); a plan without pools keeps its one type."""
    plan = {"instance_type": "ml.g6.xlarge", "requests": _pooled()}
    assert approved_types(plan) == ["ml.g6.xlarge", "ml.g6.2xlarge", "ml.g6.4xlarge"]
    assert approved_types({"instance_type": "ml.c6i.xlarge", "requests": render.deploy_requests(inputs())}) == (
        "ml.c6i.xlarge"
    )
    assert approved_types({"instance_type": None}) is None
    down = {
        "instance_type": "ml.c6i.xlarge",
        "requests": [{"kind": "endpoint-config", "request": {"EndpointConfigName": "c"}}],
    }
    assert approved_types(down) == "ml.c6i.xlarge"  # a down deletes the config: no variants (trial 20)
    doc = json.loads(
        session_policy.build(
            "a-1b2c3d", bucket="b", account="123456789012", region=REGION, instance_type=approved_types(plan)
        )
    )
    deny = next(s for s in doc["Statement"] if "ForAnyValue:StringNotEquals" in s.get("Condition", {}))
    assert deny["Condition"]["ForAnyValue:StringNotEquals"]["sagemaker:InstanceTypes"] == approved_types(plan)


def test_status_prices_the_one_pool_that_runs():
    base = {"v": 1, "deployment": "a-1b2c3d", "target": "sagemaker", "state": "serving"}
    header = {"account": "123456789012", "region": REGION}
    facts = {"instance_type": "ml.g6.xlarge", "price_per_hour": pools_price("ml.g6.xlarge", ["ml.g6.2xlarge"], REGION)}
    ic = {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 1, "DesiredCopyCount": 1}}

    def ep(pools):
        return {
            "EndpointStatus": "InService",
            "ProductionVariants": [{"CurrentInstanceCount": 1, "DesiredInstanceCount": 1, "InstancePools": pools}],
        }

    one = status.report(
        base, header, facts, ep([{"InstanceType": "ml.g6.2xlarge", "CurrentInstanceCount": 1}]), ic, True
    )
    assert one["instance_type"] == "ml.g6.2xlarge" and one["price_per_hour"] == instances.price("ml.g6.2xlarge", REGION)
    assert one["instance_pools"] == {"ml.g6.2xlarge": 1}
    validate_doc("status", one)
    both = [
        {"InstanceType": "ml.g6.xlarge", "CurrentInstanceCount": 1},
        {"InstanceType": "ml.g6.2xlarge", "CurrentInstanceCount": 1},
    ]
    mixed = status.report(base, header, facts, ep(both), ic, True)
    assert (mixed["instance_type"], mixed["price_per_hour"]) == (facts["instance_type"], facts["price_per_hour"])
    plain = status.report(base, header, facts, ep([]), ic, True)
    assert "instance_pools" not in plain and plain["price_per_hour"] == facts["price_per_hour"]


def test_a_pooled_plan_shows_each_pool_and_prices_the_most_expensive(gpubox_home, tmp_path):
    import dataclasses

    from gpubox.config import UserConfig
    from gpubox.targets.base import PlanContext
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.target import Picked, finish
    from tests.unit.test_baseline import ACCOUNT, plan_doc, sagemaker_case
    from tests.unit.test_render_engines import engine_inputs

    c, eng, sel, files, instance, _, smoke, _ = sagemaker_case("vllm-gpu")
    fallbacks = ("ml.g6.2xlarge", "ml.g6.4xlarge")
    reqs = render.deploy_requests(
        dataclasses.replace(
            engine_inputs("vllm", instance, engine=eng.engine, env=eng.env, ic=eng.ic, startup_s=eng.startup_s),
            fallbacks=fallbacks,
        )
    )
    p = DeployPrepared(sel, files, tmp_path, smoke, None, [("model.safetensors", 10**9)], 10**9)
    ctx = PlanContext("deploy", c, UserConfig(), REGION, None)
    tp = finish(ctx, p, eng, reqs, {"account": ACCOUNT, "region": REGION}, Picked(instance, fallbacks=fallbacks))
    out = plan_doc(c, tp)
    assert out["plan"]["instance_type"] == instance
    assert out["plan"]["price_per_hour"] == pools_price(instance, fallbacks, REGION)
    text = "\n".join(out["card"])
    assert f"${RATES['ml.g6.4xlarge']}/h" in text and "the most expensive of 3 instance pools" in text
    assert f"  pools:     {out['plan']['price_per_hour']['parts']}" in out["card"]


def test_a_from_run_deploy_with_the_longest_id_keeps_one_type_when_the_pools_overflow_the_session_policy():
    """policy_fits: the session policy with the pools' types must fit STS's 2,048 characters. With the longest ID,
    a from-run deploy in us-west-2 has room for one type only; another refusal still stops the plan."""
    from gpubox.targets.sagemaker.target import policy_fits
    from tests.unit.test_sagemaker_aws import STACK
    from tests.unit.test_session_policy import LONGEST

    def plan(region, types, runs):
        pools = [{"InstanceType": t, "Priority": i} for i, t in enumerate(types, 1)]
        return {
            "deployment": LONGEST,
            "account": "123456789012",
            "region": region,
            "instance_type": types[0],
            "requests": [
                {"kind": "endpoint-config", "request": {"ProductionVariants": [{"InstancePools": pools}]}},
                {"kind": "model-dir", "request": {"Run": runs}},
            ],
        }

    runs = f"runs/{LONGEST}/gpubox-{LONGEST}-0123abcd/output/model/"
    pools = ["ml.g4dn.12xlarge", "ml.g4dn.16xlarge", "ml.g6e.48xlarge"]  # long names: 2,045 characters in us-east-1
    assert policy_fits(STACK, plan("us-east-1", pools, runs))
    assert not policy_fits(STACK, plan("us-west-2", pools, runs))
    assert policy_fits(STACK, plan("us-west-2", pools[:1], runs))
    with pytest.raises(GpuboxError) as e:
        policy_fits(STACK, plan("us-east-1", pools, "runs/*"))
    assert e.value.code == "plan-changed"

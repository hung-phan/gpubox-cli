"""The operator's per-deployment session policy (P6 design 3.4, with Task 0's explicit-type correction): byte for
byte the text spike S8 ran, exact names and never a `gpubox-<dep>-*` prefix (R-X1), no sibling `<dep>-x-<6 hex>`
covered (its SageMaker names, its wake alarm, its log groups and their streams), the pin (decision A: the session's
own create names only the approved type), at most 2,048 packed characters for the longest ID and type in every region,
and on exactly when S8's committed evidence passed. Placeholders only (123456789012)."""

import fnmatch
import json
from pathlib import Path

import pytest

from gpubox import instances
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import session_policy
from gpubox.targets.sagemaker.render import ResourceNames
from tests.spike.p6.session_policy import session_policy as spiked
from tests.unit.test_template import decide, operator

REPO = Path(__file__).resolve().parents[2]
LONGEST = "a" * 24 + "-0a1b2c"  # a 24-character slug plus -<6 hex>: the longest ID (ids.py)
ACCOUNT = "123456789012"
BUCKET = f"gpubox-{ACCOUNT}-us-east-1"
ARGS = {"bucket": BUCKET, "account": ACCOUNT, "region": "us-east-1"}
SM = f"arn:aws:sagemaker:us-east-1:{ACCOUNT}"
LOGS = f"arn:aws:logs:us-east-1:{ACCOUNT}:log-group:"
ALARM = f"arn:aws:cloudwatch:us-east-1:{ACCOUNT}:alarm:"
A = "chat-a1b2c3"
B = f"{A}-x-d4e5f6"  # a valid ID that starts with A's: "-x-d4e5f6" is "-" plus 8 characters
TYPE = max(instances.load(), key=len)  # the longest hosting type name (ml.p6-b200.48xlarge)
TRAIN_TYPE = max(instances.training(), key=len)


def _first(dep: str) -> list[str]:
    return json.loads(session_policy.build(dep, **ARGS))["Statement"][0]["Resource"]


def _covering(arn: str, patterns: list[str]) -> list[str]:
    """The patterns that match `arn`. fnmatchcase's `*` matches any characters, `/` and `:` included. IAM's crosses
    `/` inside a segment (spec 3.4 inferred it, and S8 tested it on the log groups) and `:` only at a segment's end,
    so it matches no more than fnmatchcase's: "matches none" here is at least as strict as IAM's."""
    return [p for p in patterns if fnmatch.fnmatchcase(arn, p)]


def _arns(dep: str) -> list[str]:
    """Every per-deployment ARN an apply touches, named as gpubox names them (ids.py, render.ResourceNames)."""
    n = ResourceNames.of(dep)
    found = [
        f"{SM}:endpoint/{n.endpoint}",
        f"{SM}:inference-component/{n.ic}",
        f"{SM}:model/gpubox-{dep}-0a1b2c3d",
        f"{SM}:endpoint-config/gpubox-{dep}-0a1b2c3d",
        f"{ALARM}{n.alarm}",
        f"{ALARM}{n.idle_alarm}",
    ]
    for group in n.log_groups:
        found += [f"{LOGS}{group}", f"{LOGS}{group}:*", f"{LOGS}{group}:log-stream:AllTraffic/i-0"]
    return found


# Reads added to the second statement after S8 ran; the spike's copy stays the text it ran.
SINCE_S8 = ["servicequotas:GetAWSDefaultServiceQuota"]  # Task 17: a quota's default when no value is applied
ALARMS_SINCE_S8 = ("-wake-alarm", "-????-alarm")  # fill the node: -idle-alarm too, in the same characters


def test_the_policy_is_the_text_s8_ran_then_the_pin():
    for dep in (LONGEST, A, B):
        ran = json.loads(spiked(dep, **ARGS))  # the spike's default (explicit) variant
        ran["Statement"][1]["Action"] += SINCE_S8
        ran["Statement"][0]["Resource"] = [r.replace(*ALARMS_SINCE_S8) for r in ran["Statement"][0]["Resource"]]
        ran["Statement"] += session_policy.pin("sagemaker:CreateEndpointConfig", TYPE)
        assert session_policy.build(dep, **ARGS, instance_type=TYPE) == json.dumps(ran, separators=(",", ":"))


def test_outside_us_east_1_the_policy_names_that_regions_roles():
    west = {"bucket": f"gpubox-{ACCOUNT}-us-west-2", "account": ACCOUNT, "region": "us-west-2"}
    deploy = json.loads(session_policy.build(A, **west))["Statement"][0]["Resource"]
    train = json.loads(session_policy.build(A, **west, train=True))["Statement"][0]["Resource"]
    assert f"arn:aws:iam::{ACCOUNT}:role/gpubox-runtime-us-west-2" in deploy
    assert f"arn:aws:iam::{ACCOUNT}:role/gpubox-train-us-west-2" in train
    assert not [r for r in deploy + train if r.endswith(("role/gpubox-runtime", "role/gpubox-train"))]
    assert (session_policy.role_suffix("us-east-1"), session_policy.role_suffix("us-west-2")) == ("", "-us-west-2")


@pytest.mark.parametrize("region", ("us-east-1", "us-west-2", "ap-southeast-4"))  # ap-southeast-4: the longest code
def test_every_variant_fits_with_the_longest_id_and_type_in_every_region(region):
    """STS's 2,048 packed characters: deploy, a from-run deploy (the longest: 2,019 in us-west-2), training and
    Bedrock, each with the longest ID and the longest catalog type. The region sits in a dozen ARNs: in a 14-character
    region code a from-run deploy fits with an ID of 26 characters, not the longest (31), and is refused
    (session-policy-too-long) above it."""
    args = {"bucket": f"gpubox-{ACCOUNT}-{region}", "account": ACCOUNT, "region": region}
    runs = "runs/" + LONGEST + "/" + "j" * 47 + "/output/model/"
    variants: list[dict] = [
        {"instance_type": TYPE},
        {"instance_type": TYPE, "runs": runs},
        {"instance_type": TRAIN_TYPE, "train": True},
        {"bedrock": True},
        {},
    ]
    for kw in variants:
        if len(region) > 9 and "runs" in kw:
            with pytest.raises(GpuboxError, match="session-policy-too-long"):
                session_policy.build(LONGEST, **args, **kw)
            short = LONGEST[5:]
            fits = session_policy.build(
                short, **args, instance_type=TYPE, runs=f"runs/{short}/{'j' * 47}/output/model/"
            )
            assert len(fits) <= session_policy.MAX_CHARS
            continue
        assert len(session_policy.build(LONGEST, **args, **kw)) <= session_policy.MAX_CHARS, kw


def test_it_names_exact_resources_and_fits():
    text = session_policy.build(LONGEST, **ARGS, instance_type=TYPE)
    assert len(text) <= session_policy.MAX_CHARS and " " not in text  # packed
    first = json.loads(text)["Statement"][0]["Resource"]
    assert {
        f"{SM}:endpoint/gpubox-{LONGEST}",
        f"{SM}:inference-component/gpubox-{LONGEST}",
        f"{SM}:model/gpubox-{LONGEST}-????????",
        f"{SM}:endpoint-config/gpubox-{LONGEST}-????????",
    } <= set(first)
    assert not [r for r in first if r.startswith(SM) and r.endswith("*")]
    assert not [r for r in first if ":*/" in r]  # the design's wildcard form is never shipped


def test_a_sibling_whose_id_starts_with_ours_is_not_covered():
    """B = <A>-x-d4e5f6: none of its names is covered by A's policy, while every one of A's own is. That includes the
    wake alarm and the two log groups, whose patterns hold a mid-path `*` (/aws/sagemaker/*/gpubox-<A>) and a stream
    suffix (:*). The bare model/gpubox-<B> does match A's hash8 wildcard, but gpubox never gives a Model or an
    endpoint config that name (the spike's pinned residual, tests/spike/p6/test_session_policy_text.py)."""
    first = _first(A)
    for arn in _arns(A):
        assert _covering(arn, first), arn
    for arn in _arns(B):
        assert not _covering(arn, first), (arn, _covering(arn, first))


def test_it_is_off_until_s8_passes():
    """Fail-safe (R17, D3): the policy is on exactly when S8's committed evidence passed (docs/spikes/p6/s4s5s8.json,
    Task 0's branch table); without that pass it ships off. Task 23's gate test holds the two together too."""
    evidence = json.loads((REPO / "docs/spikes/p6/s4s5s8.json").read_text(encoding="utf-8"))
    assert session_policy.ENABLED is (evidence["s8"]["passed"] is True)
    assert not hasattr(session_policy, "EXPLICIT_TYPES")  # one variant ships: the explicit one


def test_a_policy_over_the_limit_is_refused(monkeypatch):
    monkeypatch.setattr(session_policy, "MAX_CHARS", 100)
    with pytest.raises(GpuboxError) as e:
        session_policy.build(A, **ARGS)
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "session-policy-too-long", 10)
    assert f"for {A} is " in e.value.cause and "over STS's 100" in e.value.cause


def test_a_source_driven_overflow_is_refused_at_plan_time_when_no_pool_type_can_be_dropped():
    """The audit's defect (2026-11-17): with no instance pools nothing measured the policy before the apply, so an
    ordinary deploy (a 26-character ID, a private S3 weights prefix and its two SSE-KMS keys: 2,073 characters) only
    failed inside the approved apply's session. policy_fits, the plan-time guard, refuses it here instead; with pool
    types to drop it still reports the overflow, so the plan keeps one type (test_instance_pools)."""
    from gpubox.targets.sagemaker.target import policy_fits
    from tests.unit.test_sagemaker_aws import STACK

    keys = [f"arn:aws:kms:us-east-1:{ACCOUNT}:key/{c * 8}-1111-2222-3333-4444{c * 8}" for c in "ab"]
    config = {"kind": "endpoint-config", "request": {"ProductionVariants": [{"InstanceType": TYPE}]}}
    plan = {
        "deployment": "a" * 19 + "-0a1b2c",  # 26 characters: an ordinary app name, not the longest ID (31)
        "account": ACCOUNT,
        "region": "us-east-1",
        "instance_type": TYPE,
        "requests": [{"kind": "weights", "request": {"Source": "s3://their-weights/m/", "SourceKeys": keys}}, config],
    }
    with pytest.raises(GpuboxError) as e:
        policy_fits(STACK, plan)
    assert (e.value.cls, e.value.code) == ("preflight", "session-policy-too-long")
    pools = [{"InstanceType": t, "Priority": i} for i, t in enumerate((TYPE, "ml.g6.2xlarge"), 1)]
    with_pools = {**config, "request": {"ProductionVariants": [{"InstancePools": pools}]}}
    assert not policy_fits(STACK, {**plan, "requests": [plan["requests"][0], with_pools]})


def test_the_plan_time_guard_is_not_gated_on_the_instance_pools_again():
    """The defect above was the gate, not the measuring: `if fallbacks and not policy_fits(...)` measured nothing for
    a plan with no instance pools, which is any CPU type and any GPU type with no pool, so the overflow surfaced only
    inside the approved apply. DeployPlanner.plan needs real AWS reads and mocks are banned, so no offline test can
    run that path (a real deploy is the only end-to-end proof). This pins its shape instead, because without it the
    gate can come back with every other test green."""
    import ast

    src = (REPO / "src/gpubox/targets/sagemaker/target.py").read_text(encoding="utf-8")

    def calls(node, name: str) -> bool:
        return any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == name for c in ast.walk(node))

    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and calls(n, "policy_fits"))
    guards = [n for n in ast.walk(fn) if isinstance(n, ast.If) and calls(n.test, "policy_fits")]
    one = "{**mine, 'requests': built.reqs}"
    assert [ast.unparse(g.test) for g in guards] == [f"not policy_fits(aws.stack, {one})"]  # no `and`, no `if` above
    # and the rebuild is measured too, so dropping the pool types can't let a still-too-long policy reach the apply
    body = [ast.unparse(n.value) for n in guards[0].body if isinstance(n, ast.Expr)]
    assert f"operator_policy(aws.stack, {one})" in body


def _doc(dep: str, **kw) -> dict:
    return json.loads(session_policy.build(dep, **ARGS, **kw))


def test_the_training_variant_names_exactly_this_runs_resources():
    first = _doc(A, train=True)["Statement"][0]["Resource"]
    job = f"gpubox-{A}-0a1b2c3d"
    for arn in (
        f"{SM}:training-job/{job}",
        f"{SM}:experiment-trial-component/{job}-aws-training-job",
        f"{LOGS}/aws/sagemaker/TrainingJobs:log-stream:{job}/algo-1-1760000000",
        f"arn:aws:s3:::{BUCKET}/datasets/{'0' * 64}/a.jsonl",
        f"arn:aws:s3:::{BUCKET}/runs/{A}/{job}/x",
        f"arn:aws:iam::{ACCOUNT}:role/gpubox-train",
    ):
        assert _covering(arn, first), arn
    other = f"gpubox-{B}-0a1b2c3d"  # the sibling ID that starts with A's
    for arn in (
        f"{SM}:training-job/{other}",
        f"{LOGS}/aws/sagemaker/TrainingJobs:log-stream:{other}/algo-1-1",
        f"arn:aws:s3:::{BUCKET}/runs/{B}/x",
        f"{SM}:endpoint/gpubox-{A}",
    ):
        assert not _covering(arn, first), arn
    assert len(session_policy.build(LONGEST, **ARGS, train=True, instance_type=TRAIN_TYPE)) <= session_policy.MAX_CHARS


def test_a_from_run_deploy_adds_one_read_of_that_runs_output_and_nothing_else():
    run = f"runs/{B}/gpubox-{B}-0a1b2c3d/output/model/"
    plain, ran = _doc(A, instance_type=TYPE), _doc(A, instance_type=TYPE, runs=run)
    assert ran["Statement"][:-1] == plain["Statement"]
    assert ran["Statement"][-1:] == [
        {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{BUCKET}/{run}*"}
    ]
    assert (
        len(session_policy.build(LONGEST, **ARGS, runs="runs/" + LONGEST + "/" + "j" * 47 + "/output/model/"))
        <= session_policy.MAX_CHARS
    )


PROFILES = f"arn:aws:bedrock:us-east-1:{ACCOUNT}:application-inference-profile/*"


def test_the_bedrock_variant_names_this_deployments_tag_and_fits():
    mine = {"aws:ResourceTag/gpubox:deployment": A}
    assert _doc(A, bedrock=True)["Statement"] == [
        {"Effect": "Allow", "Action": "bedrock:*", "Resource": PROFILES, "Condition": {"StringEquals": mine}},
        {
            "Effect": "Allow",
            "Action": "bedrock:*",
            "Resource": PROFILES,
            "Condition": {"StringEquals": {"aws:RequestTag/gpubox:deployment": A}, "StringEqualsIfExists": mine},
        },
        {
            "Effect": "Allow",
            "Action": "bedrock:*",
            "Resource": ["arn:aws:bedrock:*::foundation-model/*", f"arn:aws:bedrock:*:{ACCOUNT}:inference-profile/*"],
        },
        {
            "Effect": "Allow",
            "Resource": "*",
            "Action": [
                "bedrock:ListInferenceProfiles",
                "pricing:GetProducts",
                "pricing:GetAttributeValues",
                "cloudwatch:GetMetricData",
            ],
        },
    ]
    assert len(session_policy.build(LONGEST, **ARGS, bedrock=True)) <= session_policy.MAX_CHARS


def test_a_bedrock_apply_can_tag_only_its_own_or_a_new_profile():
    """Fix round 1: the RequestTag statement alone would let A's apply re-tag B's profile gpubox:deployment=A, then
    delete it. A create has no resource tag yet (IfExists); Task 12's T2 proves that on AWS."""
    st, arn = _doc(A, bedrock=True)["Statement"], PROFILES.replace("*", "abc123def456")
    req = {"aws:RequestTag/gpubox:deployment": [A]}
    assert decide(st, "bedrock:TagResource", arn, req) == "allowed"  # a create: no resource tag yet
    assert decide(st, "bedrock:CreateInferenceProfile", arn, req) == "allowed"
    assert decide(st, "bedrock:TagResource", arn, {**req, "aws:ResourceTag/gpubox:deployment": [A]}) == "allowed"
    for theirs in (B, "rag-0a1b2c"):
        ctx = {**req, "aws:ResourceTag/gpubox:deployment": [theirs]}
        assert decide(st, "bedrock:TagResource", arn, ctx) == "implicitDeny", theirs
        assert decide(st, "bedrock:DeleteInferenceProfile", arn, ctx) == "implicitDeny", theirs


CONFIG = f"{SM}:endpoint-config/gpubox-{A}-0a1b2c3d"
JOB = f"{SM}:training-job/gpubox-{A}-0a1b2c3d"
CREATES = {"sagemaker:CreateEndpointConfig": CONFIG, "sagemaker:CreateTrainingJob": JOB}


def _types(types: list[str] | None) -> dict[str, list[str]]:
    return {} if types is None else {"sagemaker:InstanceTypes": types}


@pytest.mark.parametrize("train", [False, True])
def test_the_pin_allows_the_approved_type_and_denies_a_second_or_none(train):
    """Decision A: on a stack whose caps allow ml.*, the session's own create may name only the approved type.
    ForAnyValue:StringNotEquals denies a config naming any other type (alone or beside the approved one); it never
    matches a request with no type, so the Null statement denies that. The other create has no Allow at all."""
    own = "sagemaker:CreateTrainingJob" if train else "sagemaker:CreateEndpointConfig"
    other = next(a for a in CREATES if a != own)
    st = _doc(A, instance_type="ml.g6.xlarge", train=train)["Statement"]
    assert decide(st, own, CREATES[own], _types(["ml.g6.xlarge"])) == "allowed"
    for types in (["ml.p5.48xlarge"], ["ml.g6.xlarge", "ml.p5.48xlarge"], ["ml.g6.12xlarge"], None):
        assert decide(st, own, CREATES[own], _types(types)) == "explicitDeny", types
    for types in (["ml.g6.xlarge"], ["ml.p5.48xlarge"], None):
        assert decide(st, other, CREATES[other], _types(types)) == "implicitDeny", types
    # no type approved (a down from a ledger with no plan): it creates nothing
    bare = _doc(A, train=train)["Statement"]
    assert decide(bare, own, CREATES[own], _types(["ml.g6.xlarge"])) == "explicitDeny"


def test_on_the_wide_stack_only_the_pin_holds_one_type_per_approval():
    """The role allows any ml type (its ml.* default); the apply's session is the role's rights intersected with the
    pin, so a second type the role allows is denied, and the approved one still passes both."""
    ctx = {"aws:RequestTag/gpubox:app": ["chat"], "aws:RequestedRegion": ["us-east-1"]}
    st = _doc(A, instance_type="ml.g6.xlarge")["Statement"]
    for t, pinned in (("ml.g6.xlarge", "allowed"), ("ml.p5.48xlarge", "explicitDeny")):
        req = {**ctx, "sagemaker:InstanceTypes": [t]}
        assert decide(operator(), "sagemaker:CreateEndpointConfig", CONFIG, req) == "allowed", t
        assert decide(st, "sagemaker:CreateEndpointConfig", CONFIG, req) == pinned, t


def test_the_bedrock_variant_has_no_sagemaker_create():
    st = _doc(A, bedrock=True, instance_type="ml.g6.xlarge")["Statement"]
    for action, arn in CREATES.items():
        assert decide(st, action, arn, _types(["ml.g6.xlarge"])) == "implicitDeny", action

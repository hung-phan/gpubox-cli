"""Test 10.1-6 for bootstrap.yaml 0.16.0-draft (0.9-draft's shape, P6 salvage R9, plus M1b's own-image reads and pulls on
gpubox/* and the optional RequireNetworkIsolation deny), parsed offline: one operator role (`gpubox`) and the
runtime role, no agent role and no MFA. The operator's Allow set equals a golden list frozen here; its trust is
DeployPrincipals with sts:AssumeRole and sts:TagSession and nothing else; no action without a resource type sits in
an ARN-scoped statement; CreateEndpointConfig is capped by the spec's Allow-side ForAllValues plus Null (C7), with
Spike D's Deny pair kept as a guard, and off-list, mixed and absent-key requests are denied by each on its own (the
caps are StringLike patterns, ml.* by default, 0.14.0-draft; gpubox's own match agrees with IAM's); the
Bedrock statement is there only when BedrockModelArns names models; every ARN names the stack's partition; the removed
actions are gone; the outputs and version are right. The T2 simulator is the real check (Task 10)."""

import ipaddress
import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

from gpubox import instances
from gpubox.engines import images
from gpubox.targets.sagemaker import allowlist, aws, bootstrap, own_image, session_policy
from tests.harness.helpers import BEDROCK

TEMPLATE = Path(__file__).resolve().parents[2] / "src/gpubox/cfn/bootstrap.yaml"
# The operator's Allow set without Bedrock routes (BedrockModelArns empty, its default), frozen here.
GOLDEN = frozenset(
    {
        "sagemaker:CreateModel",
        "sagemaker:CreateEndpoint",
        "sagemaker:CreateEndpointConfig",
        "sagemaker:CreateInferenceComponent",
        "sagemaker:AddTags",
        "sagemaker:DeleteModel",
        "sagemaker:DeleteEndpointConfig",
        "sagemaker:DeleteEndpoint",
        "sagemaker:DeleteInferenceComponent",
        "sagemaker:UpdateInferenceComponentRuntimeConfig",
        "sagemaker:UpdateInferenceComponent",  # bootstrap 0.10: Task 17A's update in place, tag-scoped like the runtime-config update
        "sagemaker:InvokeEndpoint",
        "sagemaker:InvokeEndpointWithResponseStream",  # task endpoints: invoke --stream and the /r/ proxy's streams
        "sagemaker:List*",
        "sagemaker:DescribeEndpoint",
        "sagemaker:DescribeEndpointConfig",
        "sagemaker:DescribeModel",
        "sagemaker:DescribeInferenceComponent",
        "application-autoscaling:Describe*",
        "application-autoscaling:RegisterScalableTarget",
        "application-autoscaling:TagResource",
        "application-autoscaling:DeregisterScalableTarget",
        "application-autoscaling:PutScalingPolicy",
        "application-autoscaling:DeleteScalingPolicy",
        "application-autoscaling:PutScheduledAction",
        "application-autoscaling:DeleteScheduledAction",
        "cloudwatch:DescribeAlarms",
        "cloudwatch:PutMetricAlarm",
        "cloudwatch:DeleteAlarms",
        "cloudwatch:TagResource",
        "logs:DescribeLogGroups",
        "logs:FilterLogEvents",
        "logs:GetLogEvents",
        "logs:DescribeLogStreams",
        "logs:DeleteLogGroup",
        "logs:CreateLogGroup",  # bootstrap 0.16: [logs] retention_days, on its own groups (LogsOwnNames)
        "logs:PutRetentionPolicy",
        "logs:TagResource",
        "tag:GetResources",
        "servicequotas:GetServiceQuota",
        "servicequotas:GetAWSDefaultServiceQuota",
        "iam:PassRole",
        "iam:CreateServiceLinkedRole",
        "s3:PutObject",
        "s3:GetObject",
        "s3:DeleteObject",
        "s3:ListBucket",
        "s3:AbortMultipartUpload",
        "ecr:DescribeImages",  # bootstrap 0.10: ReadOwnImages, plan's digest pin (spec 3.4); residual 3, whole layers too
        "ecr:BatchGetImage",
        "ecr:GetDownloadUrlForLayer",
        "sagemaker:CreateTrainingJob",  # bootstrap 0.11: gpubox train (M1c Task 1)
        "sagemaker:DescribeTrainingJob",
        "sagemaker:StopTrainingJob",
        "sagemaker:DeleteTrainingJob",
        "sagemaker:DescribeTrialComponent",
        "sagemaker:DeleteTrialComponent",
        "logs:DeleteLogStream",  # logs:GetLogEvents is above (training streams)
    }
)
# Spec 10.1-6's actions with no SAR resource type, frozen here, so none can land in an ARN-scoped statement.
TYPELESS = frozenset(
    {
        "sagemaker:ListEndpoints",
        "application-autoscaling:DescribeScalableTargets",
        "application-autoscaling:DescribeScalingPolicies",
        "application-autoscaling:DescribeScheduledActions",
        "logs:DescribeLogGroups",
        "tag:GetResources",
        "sts:GetCallerIdentity",
        "bedrock:ListInferenceProfiles",
        "pricing:GetProducts",
        "pricing:GetAttributeValues",
        "cloudwatch:GetMetricData",
    }
)
# sagemaker:UpdateInferenceComponent was here (P6 removed it: nothing called it); bootstrap 0.10 grants it back,
# tag-scoped, for Task 17A's update in place (GRANTED and NEVER below), so it is no longer removed.
# cloudwatch:GetMetricData and pricing:GetProducts: back under HasBedrock, M2a
REMOVED = (
    "servicequotas:ListServiceQuotas",
    "cloudformation:DescribeStacks",  # the stack is read with the person's source profile, never the role
)


class Cfn(yaml.SafeLoader):
    pass


def _tag(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {suffix if suffix in {"Ref", "Condition"} else f"Fn::{suffix}": value}


Cfn.add_multi_constructor("!", _tag)
DOC = yaml.load(TEMPLATE.read_text(), Loader=Cfn)  # noqa: S506  a SafeLoader subclass with CloudFormation's tags
NO_VALUE = {"Ref": "AWS::NoValue"}


def resolve(obj, true: set[str]):
    """Fn::If evaluated with the given conditions true (and every other false); AWS::NoValue entries dropped."""
    if isinstance(obj, dict):
        if set(obj) == {"Fn::If"}:
            cond, a, b = obj["Fn::If"]
            return resolve(a if cond in true else b, true)
        out = {k: resolve(v, true) for k, v in obj.items()}
        return {k: v for k, v in out.items() if v != NO_VALUE}
    if isinstance(obj, list):
        return [v for v in (resolve(x, true) for x in obj) if v != NO_VALUE]
    return obj


ALL = {
    "HasBedrock"
}  # never RequireIsolation: its deny would refuse every existing CreateModel and CreateEndpointConfig evaluation, whose contexts carry no sagemaker:NetworkIsolation key


def statements(role: str, true: set[str] = ALL) -> list[dict]:
    props = resolve(DOC["Resources"][role]["Properties"], true)
    return props["Policies"][0]["PolicyDocument"]["Statement"]


def trust(role: str, true: set[str] = ALL) -> list[dict]:
    return resolve(DOC["Resources"][role]["Properties"], true)["AssumeRolePolicyDocument"]["Statement"]


def listed(v) -> list:
    return v if isinstance(v, list) else [v]


def actions(stmt: dict) -> set[str]:
    return set(listed(stmt.get("Action", [])))


def by_sid(stmts: list[dict]) -> dict[str, dict]:
    return {s["Sid"]: s for s in stmts}


def glob(pattern: str, text: str, *, case: bool = True) -> bool:
    """IAM's wildcards: `*` any run of characters, `?` one. Actions match case-insensitively, ARNs case-sensitively."""
    regex = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    return re.fullmatch(regex, text, 0 if case else re.IGNORECASE) is not None


# ---- rendering and an offline IAM evaluator (a model of IAM for these statements; Task 10's simulator is the proof) ----

ACCOUNT, REGION = "123456789012", "us-east-1"  # the placeholder account
BUCKET_ARN = f"arn:aws:s3:::gpubox-{ACCOUNT}-{REGION}"
STACK_ARN = f"arn:aws:cloudformation:{REGION}:{ACCOUNT}:stack/gpubox/0a1b2c3d-0000-4000-8000-000000000000"
RUNTIME_ARN = f"arn:aws:iam::{ACCOUNT}:role/gpubox-runtime"
PSEUDO = {
    "AWS::AccountId": ACCOUNT,
    "AWS::Partition": "aws",
    "AWS::Region": REGION,
    "AWS::StackId": STACK_ARN,
    "Bucket.Arn": BUCKET_ARN,
    "RuntimeRole.Arn": RUNTIME_ARN,
    "TrainRole.Arn": f"arn:aws:iam::{ACCOUNT}:role/gpubox-train",
}


def render(obj, params: Mapping[str, list[str] | str] | None = None):
    """Statements as IAM sees them for one stack: !Sub and !Ref with the placeholder account, the pseudo parameters,
    the bucket's and the runtime role's ARNs (`params` may override any of PSEUDO's, for another region); a parameter
    from `params`, else its default (a CommaDelimitedList is a list); !Join and !Split evaluated. Any other !GetAtt
    stays a dict, which `applies` refuses."""
    params = params or {}
    pseudo = PSEUDO | {k: v for k, v in params.items() if k in PSEUDO and isinstance(v, str)}
    if isinstance(obj, list):
        return [render(v, params) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if len(obj) == 1:
        [(fn, arg)] = obj.items()
        if fn == "Fn::GetAtt" and isinstance(arg, list):  # the generated template's long form, [Bucket, Arn]
            arg = ".".join(arg)
        if fn == "Fn::Sub":
            return re.sub(r"\$\{([^}]+)\}", lambda m: pseudo[m[1]], arg)
        if fn == "Ref" and arg in params:
            return params[arg]
        if fn in {"Ref", "Fn::GetAtt"} and arg in pseudo:
            return pseudo[arg]
        if fn == "Ref" and arg in DOC["Parameters"]:
            p = DOC["Parameters"][arg]
            return p["Default"].split(",") if p["Type"] == "CommaDelimitedList" else p["Default"]
        if fn == "Fn::Join":
            return arg[0].join(render(arg[1], params))
        if fn == "Fn::Split":
            return render(arg[1], params).split(arg[0])
    return {k: render(v, params) for k, v in obj.items()}


MODELLED = {
    "StringEquals",
    "StringNotEquals",
    "StringLike",
    "StringNotLike",
    "ArnLike",
    "Bool",
    "IpAddress",
    "NotIpAddress",
    "NumericEquals",
    "NumericLessThanEquals",
}


def _one(op: str, value: str, want: list[str]) -> bool:
    if op == "StringEquals":
        return value in want
    if op == "StringNotEquals":
        return value not in want
    if op in {"StringLike", "ArnLike"}:  # an ARN is globbed as a string here
        return any(glob(w, value) for w in want)
    if op == "StringNotLike":  # like no pattern
        return not any(glob(w, value) for w in want)
    if op == "Bool":
        return value.lower() in {w.lower() for w in want}
    if op == "NumericEquals":
        return any(float(value) == float(w) for w in want)
    if op == "NumericLessThanEquals":
        return all(float(value) <= float(w) for w in want)
    inside = any(ipaddress.ip_address(value) in ipaddress.ip_network(w, strict=False) for w in want)
    return inside == (op == "IpAddress")


def holds(op: str, key: str, want: list[str], ctx: dict[str, list[str]]) -> bool:
    """One condition key, IAM's way. Null tests presence. Over a multivalued key, ForAllValues passes vacuously on a
    missing key and ForAnyValue fails. A single-valued operator on a missing key is false, except a negated one
    (StringNotEquals, NotIpAddress, ...), which is true (IAM's condition operator reference). An operator this model
    doesn't know raises, so a new one can't pass unread."""
    got = ctx.get(key)
    if op == "Null":
        return (got is None) == (want == ["true"])
    qualifier, _, base = op.rpartition(":")
    if base.endswith("IfExists"):  # a missing key holds; else the base operator decides
        if got is None:
            return True
        op = f"{qualifier}:{base.removesuffix('IfExists')}" if qualifier else base.removesuffix("IfExists")
        return holds(op, key, want, ctx)
    if base not in MODELLED:
        raise AssertionError(f"no evaluator for condition operator {op}")
    if qualifier == "ForAllValues":
        return all(_one(base, v, want) for v in got or [])
    if qualifier == "ForAnyValue":
        return any(_one(base, v, want) for v in got or [])
    assert not qualifier, op
    if got is None:
        return "Not" in base
    return len(got) == 1 and _one(base, got[0], want)


def applies(st: dict, action: str, resource: str, ctx: dict[str, list[str]]) -> bool:
    if "NotAction" in st:
        hit = not any(glob(a, action, case=False) for a in listed(st["NotAction"]))
    else:
        hit = any(glob(a, action, case=False) for a in listed(st["Action"]))
    if not hit:
        return False
    patterns = listed(st.get("Resource", st.get("NotResource")))
    assert all(isinstance(p, str) for p in patterns), st.get("Sid")  # an unrendered ARN would fail open in a Deny
    matched = any(glob(p, resource) for p in patterns)
    if matched == ("NotResource" in st):
        return False
    return all(holds(op, k, listed(w), ctx) for op, keys in st.get("Condition", {}).items() for k, w in keys.items())


def decide(stmts: list[dict], action: str, resource: str, ctx: dict[str, list[str]]) -> str:
    effects = {st["Effect"] for st in stmts if applies(st, action, resource, ctx)}
    return "explicitDeny" if "Deny" in effects else "allowed" if "Allow" in effects else "implicitDeny"


# ---- the shape: one operator role, no agent role, no MFA -----------------------------------------------------------


def test_the_operator_allow_set_is_the_golden_list():
    allowed = {a for s in statements("Role", set()) if s["Effect"] == "Allow" for a in actions(s)}
    assert allowed == GOLDEN
    with_routes = {a for s in statements("Role") if s["Effect"] == "Allow" for a in actions(s)}
    assert with_routes == GOLDEN | BEDROCK


def test_there_is_no_agent_role_and_no_mfa():
    """R9: without MFA a second role protects nothing (the same source credentials assume both), so 0.9-draft has
    one operator role. Nothing of the agent role or of MFA is left: no resource, parameter, condition or output."""
    text = TEMPLATE.read_text()
    for word in ("AgentRole", "gpubox-agent", "AgentPrincipals", "AgentModelArns", "AgentSourceIps", "RequireMfa"):
        assert word not in text, word
    assert "MultiFactorAuthPresent" not in text and "Mfa" not in text
    assert set(DOC["Resources"]) == {"Bucket", "TlsOnly", "RuntimeRole", "TrainRole", "Role"}
    assert set(DOC["Parameters"]) == {
        "DeployPrincipals",
        "AllowedInstanceTypes",
        "AllowedRegions",
        "BedrockModelArns",
        "RequireNetworkIsolation",
        "TrainInstanceTypes",
        "TrainMaxRuntimeSeconds",
    }
    assert set(DOC["Conditions"]) == {"HasBedrock", "RequireIsolation", "FirstRegion"}


def test_no_value_in_the_template_is_null():
    """CloudFormation refuses a null anywhere; a comma in an unquoted flow-mapping Description makes one (2026-10-19)."""

    def nulls(obj, path: str) -> list[str]:
        if isinstance(obj, dict):
            return [n for k, v in obj.items() for n in nulls(v, f"{path}/{k}")]
        if isinstance(obj, list):
            return [n for i, v in enumerate(obj) for n in nulls(v, f"{path}/{i}")]
        return [path] if obj is None else []

    assert nulls(DOC, "") == []


def test_the_operator_trust_is_deploy_principals_only():
    (t,) = trust("Role")
    assert (t["Effect"], t["Principal"]) == ("Allow", {"AWS": {"Ref": "DeployPrincipals"}})
    assert actions(t) == {"sts:AssumeRole", "sts:TagSession"}  # TagSession: the plan-hash session tags (design 3.4)
    # Review S2: a session may carry only the two tags an approved apply sends (operator_assume), never a key a caller
    # picks (an ABAC grant elsewhere in the account could match one). A read's untagged AssumeRole still passes:
    # ForAllValues over no keys holds. N5: none of them may be marked transitive (their values are the caller's, so
    # they must not carry into a role a gpubox session goes on to assume).
    assert t["Condition"] == {
        "ForAllValues:StringEquals": {"aws:TagKeys": ["gpubox:plan", "gpubox:via"]},
        "Null": {"sts:TransitiveTagKeys": "true"},
    }
    from gpubox.consent import Approval
    from gpubox.targets.sagemaker.aws import Stack, assume_kwargs, operator_assume
    from tests.harness.helpers import DEP, hashed

    plan = hashed({"deployment": DEP, "region": "us-east-1", "account": "1" * 12})
    sent = operator_assume(
        Stack("gpubox", "r", "rr", "b", "0.9.1-draft"), plan, Approval(DEP, plan["plan_hash"], "approve", "t")
    )["tags"]
    assert sorted(x["Key"] for x in sent) == t["Condition"]["ForAllValues:StringEquals"]["aws:TagKeys"]
    assert "TransitiveTagKeys" not in assume_kwargs("arn:aws:iam::123456789012:role/gpubox", "gpubox-x", tags=sent)
    description = DOC["Parameters"]["DeployPrincipals"]["Description"]
    assert description == "IAM principal ARNs allowed to assume the gpubox role"


TWO_TAGS = ["gpubox:plan", "gpubox:via"]


@pytest.mark.parametrize(
    ("request_keys", "admitted"),
    [
        ({}, True),  # a read or an invoke: assume_kwargs sends no Tags
        ({"aws:TagKeys": TWO_TAGS}, True),  # an approved apply (operator_assume)
        ({"aws:TagKeys": [*TWO_TAGS, "team"]}, False),  # a key a caller picks
        ({"aws:TagKeys": ["gpubox:plan"]}, True),
        ({"aws:TagKeys": ["GPUBOX:PLAN"]}, False),  # StringEquals is case-sensitive: stricter, which is fine
        ({"aws:TagKeys": TWO_TAGS, "sts:TransitiveTagKeys": ["gpubox:plan"]}, False),  # N5: marked transitive
    ],
    ids=["untagged", "the-two-tags", "a-third-key", "one-tag", "other-case", "transitive"],
)
def test_the_operator_trust_condition_admits_reads_and_the_two_tags_only(request_keys, admitted):
    """N6: the trust condition run through this file's own IAM evaluator (holds), offline: an untagged AssumeRole
    passes as ForAllValues over no keys holds, the two gpubox tags pass, and a third key or any transitive key fails the
    statement, so nothing allows the call. T2 checks the third key against IAM itself (test_t2_p6_iam)."""
    (t,) = trust("Role")
    got = all(holds(op, k, listed(w), request_keys) for op, keys in t["Condition"].items() for k, w in keys.items())
    assert got is admitted


def test_the_bedrock_statement_is_there_only_with_routes():
    assert not any(a.startswith("bedrock:") for st in statements("Role", set()) for a in actions(st))
    st = by_sid(statements("Role"))["Bedrock"]
    on_models = {
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:GetFoundationModel",
        "bedrock:GetFoundationModelAvailability",
        "bedrock:GetInferenceProfile",
        "bedrock:CreateInferenceProfile",
    }
    assert (st["Effect"], actions(st), st["Resource"]) == ("Allow", on_models, {"Ref": "BedrockModelArns"})
    routes = ["arn:aws:bedrock:us-east-1::foundation-model/route-a"]
    stmts = render(statements("Role"), {"BedrockModelArns": routes})
    assert decide(stmts, "bedrock:InvokeModel", routes[0], {}) == "allowed"
    assert decide(stmts, "bedrock:InvokeModel", "arn:aws:bedrock:us-east-1::foundation-model/other", {}) == (
        "implicitDeny"
    )


PROFILES = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/"
FM_A = f"arn:aws:bedrock:{REGION}::foundation-model/vendor.model-a-v1:0"  # a placeholder ID, not a real model


def test_the_operator_reaches_only_gpubox_tagged_profiles_of_allowlisted_models():
    ops = render(statements("Role"), {"BedrockModelArns": [FM_A]})
    own, untagged = {"aws:ResourceTag/gpubox:app": ["chat"]}, {}
    for action in (
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:GetInferenceProfile",
        "bedrock:DeleteInferenceProfile",
    ):
        assert decide(ops, action, PROFILES + "abc123def456", own) == "allowed", action
        assert decide(ops, action, PROFILES + "abc123def456", untagged) != "allowed", action
        assert decide(ops, action, PROFILES.replace(ACCOUNT, "222222222222") + "x", own) != "allowed", action
    keys = ["gpubox:app", "gpubox:deployment", "gpubox:version"]
    tagged = {"aws:RequestTag/gpubox:app": ["chat"], "aws:TagKeys": keys}
    foreign = {**tagged, "aws:TagKeys": [*keys, "owner"]}  # C2: a key outside gpubox:* is refused (spike a3)
    for action in ("bedrock:CreateInferenceProfile", "bedrock:TagResource"):
        assert decide(ops, action, PROFILES + "abc123def456", tagged) == "allowed", action
        assert decide(ops, action, PROFILES + "abc123def456", {}) != "allowed", action
        assert decide(ops, action, PROFILES + "abc123def456", foreign) != "allowed", action
    assert decide(ops, "bedrock:CreateInferenceProfile", FM_A, {}) == "allowed"  # a3: the copied source
    assert decide(ops, "bedrock:CreateInferenceProfile", FM_A.replace("model-a", "model-b"), {}) != "allowed"
    for action in ("bedrock:InvokeModel", "bedrock:GetFoundationModel", "bedrock:GetFoundationModelAvailability"):
        assert decide(ops, action, FM_A, {}) == "allowed", action  # a1, d: on the model's ARN
        assert decide(ops, action, FM_A.replace("model-a", "model-b"), {}) != "allowed", action
    for action in (
        "bedrock:ListInferenceProfiles",
        "pricing:GetProducts",
        "pricing:GetAttributeValues",
        "cloudwatch:GetMetricData",
    ):
        assert decide(ops, action, "*", {}) == "allowed", action
    assert decide(ops, "bedrock:CreateProvisionedModelThroughput", "*", {}) != "allowed"  # never a commitment


def test_without_routes_the_operator_has_no_bedrock_or_pricing_right():
    acts = {a for st in statements("Role", set()) for a in actions(st)}
    assert not any(a.startswith(("bedrock:", "pricing:")) or a == "cloudwatch:GetMetricData" for a in acts)


def operator_chars(params: dict[str, list[str]], region: str) -> int:
    """The operator's inline policy in `region`'s stack as IAM counts it (whitespace not counted), with every condition
    on, AllowedRegions that region (as bootstrap print sets it), and BedrockModelArns topped up to 11 ARNs with
    foundation-model ARNs of a typical 80 characters (the Bedrock statement's shortcut)."""
    suffix = session_policy.role_suffix(region)
    arns = [*params.get("BedrockModelArns", [])]
    more = range(11 - len(arns))
    arns += [f"arn:aws:bedrock:{region}::foundation-model/vendor.a-model-name-{i:02d}-20260101-v1:0" for i in more]
    region_params: dict[str, list[str] | str] = {
        "AllowedRegions": [region],
        **params,
        "BedrockModelArns": arns,
        "AWS::Region": region,
        "Bucket.Arn": f"arn:aws:s3:::gpubox-{ACCOUNT}-{region}",
        "RuntimeRole.Arn": f"arn:aws:iam::{ACCOUNT}:role/gpubox-runtime{suffix}",
        "TrainRole.Arn": f"arn:aws:iam::{ACCOUNT}:role/gpubox-train{suffix}",
    }
    doc = render(
        resolve(DOC["Resources"]["Role"]["Properties"], ALL | {"RequireIsolation"})["Policies"][0]["PolicyDocument"],
        region_params,
    )
    return len(re.sub(r"\s", "", json.dumps(doc)))


# The test tiers' regions, and the longest region code AWS has (role names and Bedrock ARNs grow with it)
@pytest.mark.parametrize("region", ("us-east-1", "us-west-2", "ap-southeast-4"))
def test_the_operator_policy_fits_iams_limit_with_eleven_model_arns(region):
    """IAM caps a role's inline policies at 10,240 characters, whitespace not counted. A BedrockModelArns of 11 ARNs
    must fit in every region's stack, on the default stack (ml.* caps, decision A), and in the test tiers' regions on
    the test stack (its explicit lists and its own ARNs: W11, six since M2a Task 12). Today 10,087 and 10,160 in
    us-east-1, 10,107 and 10,180 in us-west-2 (its role ARNs end in -us-west-2), 10,217 on the default stack in
    ap-southeast-4."""
    from tests.spike.conftest import wanted_parameters

    test_stack = {
        p["ParameterKey"]: p["ParameterValue"].split(",")
        for p in wanted_parameters(f"arn:aws:iam::{ACCOUNT}:role/a", region)
    }
    assert operator_chars({}, region) < 10240
    if region in {"us-east-1", "us-west-2"}:
        assert operator_chars(test_stack, region) < 10240


def test_alarm_reads_are_on_every_alarm():
    """The P6 real-AWS run (2026-10-13): Application Auto Scaling's DescribeScalingPolicies checks
    cloudwatch:DescribeAlarms as the caller on alarm:*, so the operator's alarm read is on "*" (Reads and
    AutoScalingCallerCheck)."""
    s = by_sid(statements("Role"))
    assert "cloudwatch:DescribeAlarms" in actions(s["Reads"]) and s["Reads"]["Resource"] == "*"


def test_no_resource_typeless_action_sits_in_an_arn_scoped_statement():
    for st in statements("Role"):
        typeless = any(glob(a, n, case=False) for a in actions(st) for n in TYPELESS)
        if typeless and st["Effect"] == "Allow":
            assert st["Resource"] == "*", st.get("Sid")


def _strings(obj, in_sub: bool = False):
    """Every string in the template, with whether it sits in a !Sub."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, in_sub or k == "Fn::Sub")
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, in_sub)
    elif isinstance(obj, str):
        yield obj, in_sub


def test_every_arn_names_the_stacks_partition():
    """In another partition an `arn:aws:` literal would never match. The only plain ARNs left are AWS's own image
    registries, which exist in the aws partition only."""
    found = list(_strings(DOC["Resources"]))
    assert all(s.startswith("arn:${AWS::Partition}:") for s, sub in found if sub and s.startswith("arn:"))
    plain = sorted(s for s, sub in found if not sub and s.startswith("arn:"))
    regions = images.lock()["regions"].values()
    dlc = [f"arn:aws:ecr:*:{a}:repository/*" for a in {m["763104351884"] for m in regions}]  # runtime's and training's
    tei = [
        f"arn:aws:ecr:*:{a}:repository/*" for a in {m["683313688378"] for m in regions} - {None}
    ]  # the runtime role's
    assert plain == sorted(dlc * 2 + tei)
    assert sum(1 for s, sub in found if sub and s.startswith("arn:${AWS::Partition}:")) > 20


# ---- what the operator may not do, evaluated --------------------------------------------------------------------

OWN = "gpubox-demo-0a1b2c"
TAGGED = {"aws:ResourceTag/gpubox:app": ["demo"]}


def sm(kind: str, name: str = OWN) -> str:
    return f"arn:aws:sagemaker:{REGION}:{ACCOUNT}:{kind}/{name}"


IC_OWN_MODEL = {
    "aws:RequestedRegion": [REGION],
    "sagemaker:ModelArn": [sm("model", f"{OWN}-0a1b2c3d")],
}  # gpubox's CreateInferenceComponent names its own Model by ModelName (no statement reads the key: the residual)
IC_FOREIGN_MODEL = {**IC_OWN_MODEL, "sagemaker:ModelArn": [sm("model", "ds-team-open-model")]}
IC_NO_MODEL = {"aws:RequestedRegion": [REGION]}  # an inline container: no Model at all


NEVER = [  # implicitDeny: what no statement grants
    ("sts:AssumeRole", f"arn:aws:iam::{ACCOUNT}:role/gpubox", {}),
    ("iam:PassRole", f"arn:aws:iam::{ACCOUNT}:role/admin", {"iam:PassedToService": ["sagemaker.amazonaws.com"]}),
    ("iam:PutRolePolicy", f"arn:aws:iam::{ACCOUNT}:role/gpubox", {}),
    ("sagemaker:DeleteEndpoint", sm("endpoint", "other-app"), {"aws:ResourceTag/gpubox:app": ["x"]}),
    ("sagemaker:DeleteEndpoint", sm("endpoint"), {}),  # untagged: not gpubox's
    ("sagemaker:UpdateInferenceComponent", sm("inference-component", "other-app"), TAGGED),
    # a create naming another Model, or an inline container, is the documented residual (allowed: see below)
    ("sagemaker:UpdateInferenceComponent", sm("inference-component"), {}),  # untagged: not gpubox's
    ("sagemaker:InvokeEndpoint", sm("endpoint", "other-app"), TAGGED),
    ("sagemaker:InvokeEndpointWithResponseStream", sm("endpoint", "other-app"), TAGGED),
    ("s3:GetObject", "arn:aws:s3:::someone-else/x", {}),
    ("cloudformation:DescribeStacks", STACK_ARN, {}),
]
GRANTED = [
    ("iam:PassRole", RUNTIME_ARN, {"iam:PassedToService": ["sagemaker.amazonaws.com"]}),
    ("sagemaker:UpdateInferenceComponent", sm("inference-component"), TAGGED),
    ("sagemaker:CreateInferenceComponent", sm("inference-component"), IC_OWN_MODEL),
    ("sagemaker:InvokeEndpoint", sm("endpoint"), TAGGED),
    ("sagemaker:InvokeEndpointWithResponseStream", sm("endpoint"), TAGGED),
    ("sagemaker:DeleteEndpoint", sm("endpoint"), TAGGED),
    ("sagemaker:DescribeModel", sm("model", f"{OWN}-0a1b2c3d"), {}),
    ("s3:GetObject", f"{BUCKET_ARN}/bundles/x.tar.gz", {}),
    ("logs:FilterLogEvents", f"arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/sagemaker/Endpoints/{OWN}", {}),
]


def _ids(rows: list) -> list[str]:
    return [f"{a}:{r.rsplit(':', 1)[-1]}" for a, r, _ in rows]


@pytest.mark.parametrize(("action", "resource", "ctx"), NEVER, ids=_ids(NEVER))
def test_the_operator_never_chains_passes_another_role_or_reaches_other_apps(action, resource, ctx):
    assert decide(render(statements("Role")), action, resource, ctx) == "implicitDeny"


@pytest.mark.parametrize(("action", "resource", "ctx"), GRANTED, ids=_ids(GRANTED))
def test_the_operator_keeps_what_gpubox_needs(action, resource, ctx):
    assert decide(render(statements("Role")), action, resource, ctx) == "allowed"


# ---- the instance cap (C7: spec 3.3 and 10.1-6), evaluated on the rendered statements ---------------------------

CREATE = "sagemaker:CreateEndpointConfig"
CONFIG_ARN = f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:endpoint-config/gpubox-demo-0a1b2c-1234abcd"
GUARD = ("InstanceTypeCap", "InstanceTypePresent")  # Spike D's Deny pair, kept beside the Allow-side cap
# A broad policy an admin might attach later: the Allow-side cap can't hold under it, the Deny pair must.
BROAD = {"Sid": "LaterBroadPolicy", "Effect": "Allow", "Action": "sagemaker:*", "Resource": "*"}
NARROW = ["ml.c6i.xlarge", "ml.g6.*"]  # an admin's override: one exact type and one family pattern
REFUSED = {"off-list": ["ml.p4d.24xlarge"], "mixed": ["ml.g6.xlarge", "ml.p4d.24xlarge"], "absent": None}


def operator(**params: list[str]) -> list[dict]:
    return render(statements("Role"), params)


def request(types: list[str] | None) -> dict[str, list[str]]:
    """A gpubox CreateEndpointConfig: tagged, in the allowed region, with these variant instance types (None: a
    config with no instance type at all, such as a serverless variant)."""
    ctx = {"aws:RequestTag/gpubox:app": ["demo"], "aws:RequestedRegion": ["us-east-1"]}
    if types is not None:
        ctx["sagemaker:InstanceTypes"] = types
    return ctx


def test_create_endpoint_config_is_capped_by_the_spec_allow_and_the_spike_d_deny():
    s = by_sid(statements("Role"))
    allow = s["CreateEndpointConfigCapped"]
    assert allow["Effect"] == "Allow" and actions(allow) == {CREATE}
    types = {"sagemaker:InstanceTypes": {"Ref": "AllowedInstanceTypes"}}
    assert allow["Condition"]["ForAllValues:StringLike"] == types  # patterns: decision A's ml.*, or an admin's
    assert allow["Condition"]["Null"] == {"sagemaker:InstanceTypes": "false"}  # ForAllValues passes a missing key
    assert allow["Condition"]["StringLike"] == {"aws:RequestTag/gpubox:app": "*"}
    assert allow["Condition"]["StringEquals"] == {"aws:RequestedRegion": {"Ref": "AllowedRegions"}}
    cap, present = s["InstanceTypeCap"], s["InstanceTypePresent"]
    assert (cap["Effect"], present["Effect"]) == ("Deny", "Deny")
    assert actions(cap) == actions(present) == {CREATE} and cap["Resource"] == present["Resource"] == "*"
    assert cap["Condition"] == {"ForAnyValue:StringNotLike": types}
    assert present["Condition"] == {"Null": {"sagemaker:InstanceTypes": "true"}}
    assert CREATE not in actions(s["CreateOnlyNamedAndTagged"])
    train = s["TrainCreate"]["Condition"]
    assert train["ForAllValues:StringLike"] == {"sagemaker:InstanceTypes": {"Ref": "TrainInstanceTypes"}}
    assert train["Null"] == {"sagemaker:InstanceTypes": "false"}
    # decision A: both caps default to every SageMaker type; the test stack overrides both (tests/spike/conftest.py)
    assert DOC["Parameters"]["AllowedInstanceTypes"]["Default"] == DOC["Parameters"]["TrainInstanceTypes"]["Default"]
    assert DOC["Parameters"]["AllowedInstanceTypes"]["Default"] == "ml.*"
    assert set(bootstrap.EXAMPLE_TYPES) <= set(instances.load())  # bootstrap print's example quota requests


ANY = ["ml.c6i.xlarge", "ml.g6.xlarge", "ml.p4d.24xlarge", "ml.p5.48xlarge", "ml.p6-b200.48xlarge"]


@pytest.mark.parametrize("types", [[t] for t in ANY] + [ANY])
def test_the_default_stack_allows_any_ml_type(types):
    assert decide(operator(), CREATE, CONFIG_ARN, request(types)) == "allowed"
    assert decide([*operator(), BROAD], CREATE, CONFIG_ARN, request(types)) == "allowed"
    assert decide(operator(), CREATE, CONFIG_ARN, request([*types, "t3.medium"])) == "explicitDeny"  # not ml.*


def test_an_admin_narrows_the_cap_with_patterns():
    """ml.g6.* allows any g6 and denies p5; the test stack's explicit list allows exactly its types."""
    narrow = operator(AllowedInstanceTypes=NARROW)
    for t in ("ml.g6.xlarge", "ml.g6.12xlarge", "ml.c6i.xlarge"):
        assert decide(narrow, CREATE, CONFIG_ARN, request([t])) == "allowed", t
    for t in ("ml.p5.48xlarge", "ml.c6i.2xlarge", "ml.g6e.xlarge", "ml.g6"):
        assert decide(narrow, CREATE, CONFIG_ARN, request([t])) == "explicitDeny", t
    from tests.harness import testenv

    listed = operator(AllowedInstanceTypes=list(testenv.TEST_TYPES))
    assert decide(listed, CREATE, CONFIG_ARN, request(["ml.p4d.24xlarge"])) == "allowed"
    assert decide(listed, CREATE, CONFIG_ARN, request(["ml.p5.48xlarge"])) == "explicitDeny"


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_off_list_mixed_and_absent_types_are_denied_by_the_allow_and_by_the_deny(case):
    ctx, stmts = request(REFUSED[case]), operator(AllowedInstanceTypes=NARROW)
    assert decide(stmts, CREATE, CONFIG_ARN, ctx) == "explicitDeny"
    allow_side = [st for st in stmts if st.get("Sid") not in GUARD]  # the spec's cap on its own
    assert decide(allow_side, CREATE, CONFIG_ARN, ctx) == "implicitDeny"
    deny_side = [*(st for st in stmts if st.get("Sid") in GUARD), BROAD]  # the guard under a broad Allow
    assert decide(deny_side, CREATE, CONFIG_ARN, ctx) == "explicitDeny"
    if case == "absent":  # no type is denied on the ml.* default too
        assert decide(operator(), CREATE, CONFIG_ARN, ctx) == "explicitDeny"


# (pattern, type): IAM's StringLike knows only * and ?, so [ and ] are literal (IAM's condition operator reference)
LIKE = [
    ("ml.*", "ml.p6-b200.48xlarge"),
    ("ml.g6.*", "ml.g6.12xlarge"),
    ("ml.g6.*", "ml.g6e.xlarge"),
    ("ml.g?.xlarge", "ml.g6.xlarge"),
    ("ml.g?.xlarge", "ml.g6e.xlarge"),
    ("ml.[gp]6.xlarge", "ml.g6.xlarge"),
    ("ml.[gp]6.xlarge", "ml.[gp]6.xlarge"),
    ("ml.[!c]*", "ml.g6.xlarge"),
    ("ml.c6i.xlarge", "ml.c6i.xlarge"),
    ("ml.c6i.xlarge", "ML.C6I.XLARGE"),
    (" ml.g6.xlarge", "ml.g6.xlarge"),  # CloudFormation trims each item of a CommaDelimitedList
    ("*", "anything"),
]


@pytest.mark.parametrize(("pattern", "instance_type"), LIKE)
def test_gpubox_matches_a_cap_as_iam_does(pattern, instance_type):
    """allowlist.stack_allows (plan's and train's check) never allows what IAM's StringLike denies, or the reverse."""
    iam = holds("ForAllValues:StringLike", "k", [pattern.strip()], {"k": [instance_type]})
    assert allowlist.stack_allows(pattern, instance_type) is iam
    assert allowlist.stack_allows(f"ml.none,{pattern}", instance_type) is iam  # any item of the list


def test_a_bracket_in_a_cap_is_literal():
    assert not allowlist.stack_allows("ml.[gp]6.xlarge", "ml.g6.xlarge")
    assert allowlist.stack_allows("ml.[gp]6.xlarge", "ml.[gp]6.xlarge")
    assert (
        decide(operator(AllowedInstanceTypes=["ml.[gp]6.xlarge"]), CREATE, CONFIG_ARN, request(["ml.g6.xlarge"]))
        == "explicitDeny"
    )


def test_the_cap_needs_the_tag_the_region_and_a_gpubox_name():
    stmts, ok = operator(), request(["ml.c6i.xlarge"])
    untagged = {k: v for k, v in ok.items() if k != "aws:RequestTag/gpubox:app"}
    assert decide(stmts, CREATE, CONFIG_ARN, untagged) == "implicitDeny"
    assert decide(stmts, CREATE, CONFIG_ARN, {**ok, "aws:RequestedRegion": ["eu-west-1"]}) == "implicitDeny"
    foreign = CONFIG_ARN.replace("endpoint-config/gpubox-", "endpoint-config/other-")
    assert decide(stmts, CREATE, foreign, ok) == "implicitDeny"


def test_the_evaluator_reads_a_missing_key_as_iam_does():
    """A negated operator on a missing key is true and any other false; ForAllValues passes it, ForAnyValue fails it;
    Null tests presence."""
    assert holds("StringNotEquals", "k", ["a"], {}) is True
    assert holds("NotIpAddress", "aws:SourceIp", ["203.0.113.0/24"], {}) is True
    for op in ("StringEquals", "StringLike", "Bool", "IpAddress"):
        assert holds(op, "k", ["a"], {}) is False, op
    assert holds("ForAllValues:StringEquals", "k", ["a"], {}) is True
    assert holds("ForAnyValue:StringNotEquals", "k", ["a"], {}) is False
    assert holds("StringNotLike", "k", ["a*"], {}) is True
    assert holds("ForAllValues:StringLike", "k", ["a*"], {}) is True
    assert holds("ForAnyValue:StringNotLike", "k", ["a*"], {}) is False  # hence InstanceTypePresent
    assert holds("ForAnyValue:StringNotLike", "k", ["a*"], {"k": ["ab", "b"]}) is True  # one is like no pattern
    assert holds("ForAnyValue:StringNotLike", "k", ["a*", "b"], {"k": ["ab", "b"]}) is False
    assert holds("Null", "k", ["true"], {}) is True and holds("Null", "k", ["false"], {}) is False
    ip = {"aws:SourceIp": ["203.0.113.7"]}
    assert holds("NotIpAddress", "aws:SourceIp", ["203.0.113.0/24"], ip) is False
    assert holds("IpAddress", "aws:SourceIp", ["203.0.113.0/24"], ip) is True
    assert holds("Bool", "aws:ViaAWSService", ["false"], {"aws:ViaAWSService": ["False"]}) is True


def test_the_evaluator_refuses_what_it_does_not_model():
    with pytest.raises(AssertionError, match="no evaluator"):
        holds("NumericLessThan", "k", ["1"], {"k": ["0"]})
    with pytest.raises(AssertionError, match="no evaluator"):
        holds("ArnNotLike", "k", ["a"], {})  # unmodelled, so not read as true on a missing key
    assert render({"Fn::GetAtt": "Role.Arn"}) == {"Fn::GetAtt": "Role.Arn"}
    with pytest.raises(AssertionError):
        applies({"Effect": "Deny", "Action": "*", "Resource": {"Fn::GetAtt": "Role.Arn"}}, CREATE, CONFIG_ARN, {})


def test_the_removed_actions_are_gone_from_the_operator():
    operator_actions = {a for st in statements("Role") for a in actions(st)}
    for a in REMOVED:
        assert a not in operator_actions, a


def test_outputs_and_version():
    out = DOC["Outputs"]
    assert set(out) == {"RoleArn", "RuntimeRoleArn", "TrainRoleArn", "BucketName", "BootstrapVersion"}
    # 0.12.0-draft: M2a's Bedrock rights; an apply still needs only
    # 0.9.1-draft's InvokeEndpointWithResponseStream (ruling R11)
    assert out["BootstrapVersion"]["Value"] == "0.16.0-draft" == aws.TEMPLATE_VERSION
    assert aws.MIN_BOOTSTRAP == "0.9.1-draft"
    assert "0.16.0-draft" in DOC["Description"] and "three roles" in DOC["Description"]
    # same name in us-east-1: an in-place update (11.3-1)
    assert resolve(DOC["Resources"]["Role"]["Properties"]["RoleName"], {"FirstRegion"}) == "gpubox"
    assert DOC["Resources"]["Role"]["Properties"]["MaxSessionDuration"] == 3600


def test_role_names_carry_the_region_outside_us_east_1():
    """W2: IAM names are account-wide, so a second region's stack in the same account ends each role name in
    -<region> (session_policy.role_suffix is the code's copy of the rule); us-east-1 keeps 0.12's names, so a kept
    stack updates in place (11.3-1)."""
    assert DOC["Conditions"]["FirstRegion"] == {"Fn::Equals": [{"Ref": "AWS::Region"}, "us-east-1"]}
    for region in ("us-east-1", "us-west-2"):
        true = {"FirstRegion"} if region == "us-east-1" else set()
        for key, base in (("Role", "gpubox"), ("RuntimeRole", "gpubox-runtime"), ("TrainRole", "gpubox-train")):
            name = resolve(DOC["Resources"][key]["Properties"]["RoleName"], true)
            got = name if isinstance(name, str) else sub_value(name).replace("${AWS::Region}", region)
            assert got == base + session_policy.role_suffix(region), (region, key)


def test_the_runtime_role_pulls_from_every_registry_own_image_calls_aws_owned():
    pull = next(
        s
        for s in DOC["Resources"]["RuntimeRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
        if s["Sid"] == "PullDlcImages"
    )
    assert sorted(a.split(":")[4] for a in pull["Resource"]) == sorted(own_image.DLC_ACCOUNTS)


def test_bedrock_routes_default_empty():
    assert DOC["Parameters"]["BedrockModelArns"]["Default"] == ""


# ---- bootstrap 0.10.0-draft: own images, the isolation guard, UpdateInferenceComponent (M1b Task 12) ----------------

OWN_REPOS = "arn:${AWS::Partition}:ecr:${AWS::Region}:${AWS::AccountId}:repository/gpubox/*"
OWN_READS = frozenset({"ecr:DescribeImages", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"})  # what pin calls
CREATE_MODEL, MODEL_ARN = "sagemaker:CreateModel", sm("model", f"{OWN}-0a1b2c3d")
WRITES = ("Put", "Delete", "Upload", "InitiateLayer", "Complete", "Create", "Set", "Tag", "Replicate")


def sub_value(node) -> str:
    """A !Sub node's string as Cfn keeps it; any other node (an !If, a !Ref, a list) fails the test."""
    assert isinstance(node, dict) and set(node) == {"Fn::Sub"} and isinstance(node["Fn::Sub"], str), node
    return node["Fn::Sub"]


def test_the_template_is_0_10_with_the_m1b_parameters():
    assert DOC["Outputs"]["BootstrapVersion"]["Value"] == aws.TEMPLATE_VERSION == "0.16.0-draft"
    assert aws.ROLLING_MIN_VERSION == (0, 10, 0)  # Task 17A's gate
    assert aws.TRAIN_MIN_VERSION == (0, 11, 0)
    assert aws.version_tuple(aws.TEMPLATE_VERSION) == (0, 16, 0) and aws.BEDROCK_MIN_VERSION == (0, 12, 0)
    assert aws.LOGS_MIN_VERSION == (0, 16, 0)
    own = by_sid(statements("Role"))["LogsOwnNames"]
    assert set(actions(own)) == {
        "logs:FilterLogEvents",
        "logs:GetLogEvents",
        "logs:DescribeLogStreams",
        "logs:DeleteLogGroup",
        "logs:CreateLogGroup",
        "logs:PutRetentionPolicy",
        "logs:TagResource",
    }
    assert [sub_value(r) for r in own["Resource"]] == [
        f"arn:${{AWS::Partition}}:logs:*:${{AWS::AccountId}}:log-group:/aws/sagemaker/{k}/gpubox-*"
        for k in ("Endpoints", "InferenceComponents")
    ]
    change = by_sid(statements("Role"))["ChangeOnlyOwnNamedTagged"]
    assert "sagemaker:UpdateInferenceComponent" in actions(change)
    assert change["Condition"] == {"StringLike": {"aws:ResourceTag/gpubox:app": "*"}}  # tag-scoped, as it was
    p = DOC["Parameters"]["RequireNetworkIsolation"]
    assert (p["Default"], p["AllowedValues"]) == ("false", ["true", "false"])
    assert "new Models and endpoint configs" in p["Description"] and "until redeployed" in p["Description"]
    assert "ImageRepositoryArns" not in DOC["Parameters"]  # R11: own images from this account's gpubox/* only
    assert DOC["Conditions"]["RequireIsolation"] == {"Fn::Equals": [{"Ref": "RequireNetworkIsolation"}, "true"]}


def test_own_image_grants_read_and_pull_only_on_gpubox_repos():
    run, op = by_sid(statements("RuntimeRole", set())), by_sid(statements("Role", set()))
    assert actions(run["PullOwnImages"]) == {
        "ecr:BatchCheckLayerAvailability",
        "ecr:GetDownloadUrlForLayer",
        "ecr:BatchGetImage",
    }
    assert actions(op["ReadOwnImages"]) == OWN_READS  # no ecr:DescribeRepositories: no gpubox call needs it
    for s in (run["PullOwnImages"], op["ReadOwnImages"]):
        assert s["Effect"] == "Allow" and sub_value(s["Resource"]) == OWN_REPOS  # no !If, no !Ref
    every = {
        a
        for role in ("RuntimeRole", "Role")
        for s in statements(role, ALL | {"RequireIsolation"})
        if s["Effect"] == "Allow"
        for a in actions(s)
    }
    assert not [a for a in every if a.startswith("ecr:") and a.split(":")[1].startswith(WRITES)]


def test_own_image_reads_reach_this_accounts_gpubox_repos_in_its_region_only():
    op, run = render(statements("Role")), render(statements("RuntimeRole"))
    own = f"arn:aws:ecr:{REGION}:{ACCOUNT}:repository/gpubox/my-server"
    for action in OWN_READS:
        assert decide(op, action, own, {}) == "allowed"
        for other in (
            own.replace("gpubox/", "other/"),
            own.replace(REGION, "us-west-2"),
            f"arn:aws:ecr:{REGION}:763104351884:repository/ray",
        ):
            assert decide(op, action, other, {}) == "implicitDeny", other  # spike D: other DLCs stay unread
    assert decide(run, "ecr:BatchGetImage", own, {}) == "allowed"
    assert decide(run, "ecr:BatchGetImage", own.replace("gpubox/", "other/"), {}) == "implicitDeny"


def test_the_isolation_deny_is_there_only_when_asked_and_uses_boolifexists():
    assert "RequireNetworkIsolation" not in by_sid(statements("Role"))  # the default: no deny at all
    deny = by_sid(statements("Role", ALL | {"RequireIsolation"}))["RequireNetworkIsolation"]
    assert (deny["Effect"], deny["Resource"]) == ("Deny", "*")
    assert actions(deny) == {"sagemaker:CreateEndpointConfig", "sagemaker:CreateModel"}
    assert deny["Condition"] == {"BoolIfExists": {"sagemaker:NetworkIsolation": "false"}}


@pytest.mark.parametrize("kind", ["model", "endpoint-config"])
@pytest.mark.parametrize(("iso", "on"), [(["true"], "allowed"), (["false"], "explicitDeny"), (None, "explicitDeny")])
def test_an_isolated_create_stays_allowed_with_the_guard_on(kind, iso, on):
    action, arn, ctx = (
        (CREATE_MODEL, MODEL_ARN, request(None))
        if kind == "model"
        else (CREATE, CONFIG_ARN, request(["ml.c6i.xlarge"]))
    )
    if iso is not None:
        ctx = {**ctx, "sagemaker:NetworkIsolation": iso}
    assert decide(render(statements("Role")), action, arn, ctx) == "allowed"  # the default stack: today's answer
    assert decide(render(statements("Role", ALL | {"RequireIsolation"})), action, arn, ctx) == on


IC_STATEMENT = "CreateInferenceComponentOwnNames"


def test_create_inference_component_is_scoped_by_names_and_region_only():
    """M1a's shape, real-AWS verified: its endpoint and the IC must be gpubox-*, in AllowedRegions, and nothing else.
    0.10.0-draft's ArnLike on sagemaker:ModelArn refused gpubox's own Model on real AWS (2026-10-17: the T2 blank
    deploy's create-ic and S8's ic probes went AccessDenied; the simulator gave implicitDeny), so it is gone, and
    which Model a create names is a documented residual (test_the_ic_create_residual_is_any_model_in_the_account)."""
    st = by_sid(statements("Role"))[IC_STATEMENT]
    assert (st["Effect"], actions(st)) == ("Allow", {"sagemaker:CreateInferenceComponent"})
    assert [sub_value(r) for r in st["Resource"]] == [
        "arn:${AWS::Partition}:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*",
        "arn:${AWS::Partition}:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*",
    ]
    assert st["Condition"] == {"StringEquals": {"aws:RequestedRegion": {"Ref": "AllowedRegions"}}}
    read = {  # in any operator form (ArnLikeIfExists too), in either role, with every optional statement on
        key
        for role in ("Role", "RuntimeRole")
        for s in statements(role, ALL | {"RequireIsolation"})
        for keys in (s.get("Condition") or {}).values()
        for key in keys
    }
    assert "sagemaker:ModelArn" not in read


@pytest.mark.parametrize("ctx", [IC_OWN_MODEL, IC_FOREIGN_MODEL, IC_NO_MODEL], ids=["own", "foreign", "inline"])
def test_the_ic_create_residual_is_any_model_in_the_account(ctx):
    """The documented residual (bootstrap.yaml's CreateInferenceComponentOwnNames): IAM can't limit which Model a create
    names, so a gpubox IC on a gpubox endpoint is allowed whatever Model it names, gpubox's own, another one in the
    account, or an inline container (gpubox always names its own Model). Its names and region still bound it."""
    op = render(statements("Role"))
    assert decide(op, "sagemaker:CreateInferenceComponent", sm("inference-component"), ctx) == "allowed"
    for arn in (sm("inference-component", "other-app"), sm("endpoint", "other-app")):
        assert decide(op, "sagemaker:CreateInferenceComponent", arn, ctx) == "implicitDeny", arn
    elsewhere = {**ctx, "aws:RequestedRegion": ["us-west-2"]}
    assert decide(op, "sagemaker:CreateInferenceComponent", sm("inference-component"), elsewhere) == "implicitDeny"


def test_the_evaluator_reads_ifexists_as_iam_does():
    assert holds("BoolIfExists", "k", ["false"], {}) is True  # a missing key holds: the deny refuses an omitted field
    assert holds("BoolIfExists", "k", ["false"], {"k": ["false"]}) is True
    assert holds("BoolIfExists", "k", ["false"], {"k": ["true"]}) is False


# ---- bootstrap 0.11.0-draft: the training role and the operator's training rights (M1c Task 1) ----------------------

JOB = "gpubox-chat-a1b2c3-0a1b2c3d"
GOOD = {  # S2's good request, as condition keys
    "aws:RequestTag/gpubox:app": ["chat"],
    "sagemaker:InstanceTypes": ["ml.c5.xlarge"],
    "sagemaker:MaxRuntimeInSeconds": ["3600"],
    "sagemaker:NetworkIsolation": ["true"],
    "sagemaker:KeepAlivePeriod": ["0"],
    "aws:RequestedRegion": ["us-east-1"],
}


def test_the_operator_creates_only_capped_isolated_tagged_training_jobs():
    from tests.harness import testenv

    ops, job = operator(TrainInstanceTypes=list(testenv.TEST_TRAIN_TYPES)), sm("training-job", JOB)  # the test stack's
    assert decide(ops, "sagemaker:CreateTrainingJob", job, GOOD) == "allowed"
    wide = {**GOOD, "sagemaker:InstanceTypes": ["ml.c5.2xlarge"]}  # the default's ml.* allows it; the list doesn't
    assert decide(operator(), "sagemaker:CreateTrainingJob", job, wide) == "allowed"
    assert decide(operator(TrainInstanceTypes=["ml.g6.*"]), "sagemaker:CreateTrainingJob", job, wide) == "implicitDeny"
    bad = [
        {**GOOD, "sagemaker:InstanceTypes": ["ml.c5.2xlarge"]},
        {**GOOD, "sagemaker:MaxRuntimeInSeconds": ["21601"]},
        {**GOOD, "sagemaker:NetworkIsolation": ["false"]},
        {**GOOD, "sagemaker:KeepAlivePeriod": ["600"]},
        *(
            {k: v for k, v in GOOD.items() if k != drop}
            for drop in (
                "sagemaker:InstanceTypes",  # serverless
                "sagemaker:KeepAlivePeriod",
            )
        ),
    ]  # S2: absent
    assert all(decide(ops, "sagemaker:CreateTrainingJob", job, ctx) != "allowed" for ctx in bad)
    assert decide(ops, "sagemaker:CreateTrainingJob", sm("training-job", "other-job"), GOOD) != "allowed"
    passed = {"iam:PassedToService": ["sagemaker.amazonaws.com"]}
    assert decide(ops, "iam:PassRole", f"arn:aws:iam::{ACCOUNT}:role/gpubox-train", passed) == "allowed"
    assert decide(ops, "iam:PassRole", RUNTIME_ARN, passed) == "allowed"  # R18 residual
    assert decide(ops, "iam:PassRole", f"arn:aws:iam::{ACCOUNT}:role/admin", passed) != "allowed"
    tc = sm("experiment-trial-component", f"{JOB}-aws-training-job")
    assert decide(ops, "sagemaker:DeleteTrialComponent", tc, {"aws:ResourceTag/gpubox:app": ["chat"]}) == "allowed"
    for action, arn in (("sagemaker:DescribeTrialComponent", tc), ("sagemaker:DescribeTrainingJob", job)):
        assert decide(ops, action, arn, {}) == "allowed"  # untagged: a just-deleted one reads not-found (S1)
        assert decide(ops, action, arn.replace("gpubox-", "theirs-"), {}) != "allowed"
    stream = f"arn:aws:logs:us-east-1:{ACCOUNT}:log-group:/aws/sagemaker/TrainingJobs:log-stream:{JOB}/algo-1-1"
    for action in ("logs:DeleteLogStream", "logs:GetLogEvents"):
        assert decide(ops, action, stream, {}) == "allowed"
        assert decide(ops, action, stream.replace(JOB, "theirs-job"), {}) != "allowed"
    group = f"arn:aws:logs:us-east-1:{ACCOUNT}:log-group:/aws/sagemaker/TrainingJobs:*"
    assert decide(ops, "logs:FilterLogEvents", group, {}) != "allowed"  # other teams' training logs


def test_the_training_role_reads_its_channels_and_writes_runs_only():
    (t,) = trust("TrainRole")
    assert t["Condition"]["ArnLike"]["aws:SourceArn"]["Fn::Sub"].endswith(":training-job/gpubox-*")
    assert "aws:SourceAccount" in t["Condition"]["StringEquals"]
    acts = {a for st in statements("TrainRole") for a in actions(st)}
    sids = by_sid(statements("TrainRole"))
    assert sids["WriteRunsOnly"]["Resource"]["Fn::Sub"].endswith("/runs/*")
    assert sorted(r["Fn::Sub"].rsplit("/", 2)[-2] for r in sids["ReadInputs"]["Resource"]) == ["bundles", "datasets"]
    assert "s3:DeleteObject" not in acts and not any(a.startswith(("sagemaker:", "iam:")) for a in acts)

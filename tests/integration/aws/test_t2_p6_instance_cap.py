"""Test 10.2-4 ($0, spike S7 again on the 0.9 template): as the operator, CreateEndpointConfig with a type outside
AllowedInstanceTypes is AccessDenied, and so are a two-variant config with one such type and a config with no
instance type (serverless); one inside succeeds and is deleted (endpoint configs don't bill). The refused calls run
as the role alone (harness.operator: no session policy, so not the session pin) and differ only in their variants
(same name pattern, tags and Region), so the AccessDenied can only be the cap (R-X9). The inside one runs under the
apply's session policy, pinned to it (decision A), and the operator deletes its own config under it (a delete S8
didn't make under it). The reap runs in finally, so a regression that creates a refused one can't leave it."""

import json

import pytest
from botocore.exceptions import ClientError

from gpubox.config import UserConfig
from gpubox.consent import Approval
from gpubox.targets.sagemaker import aws
from tests.harness import testenv
from tests.harness.helpers import hashed
from tests.integration.aws import t2 as harness

DENIED = {"AccessDeniedException", "AccessDenied"}
INSIDE, OUTSIDE = "ml.c6i.xlarge", "ml.m5.xlarge"


def _variant(instance: str, name: str = "AllTraffic") -> dict:
    """gpubox's IC-style variant (render.py): no ModelName, managed instance scaling from 0."""
    return {
        "VariantName": name,
        "InstanceType": instance,
        "InitialInstanceCount": 1,
        "ManagedInstanceScaling": {"Status": "ENABLED", "MinInstanceCount": 0, "MaxInstanceCount": 1},
        "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
    }


def _config(sm, name: str, run: str, variants: list[dict], shadow: list[dict] | None = None) -> str:
    try:
        sm.create_endpoint_config(
            EndpointConfigName=name,
            ExecutionRoleArn=f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox-runtime",
            ProductionVariants=variants,
            **({"ShadowProductionVariants": shadow} if shadow else {}),
            Tags=[{"Key": "gpubox:app", "Value": f"test-{run}"}],
        )
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def _pooled(instance: str, name: str, *, beside: str | None = None) -> dict:
    """A variant whose instance pools name `instance` (botocore's ProductionVariant.InstancePools), with `beside` as
    its own InstanceType too, else none."""
    v = _variant(beside or instance, name)
    if not beside:
        del v["InstanceType"]
    return v | {"InstancePools": [{"InstanceType": instance, "Priority": 1}]}


@pytest.mark.aws
def test_the_cap_refuses_only_the_type(t2):
    run = harness.run_id("p6c")
    plan = hashed({"deployment": run, "region": harness.REGION, "account": harness.ACCOUNT, "instance_type": INSIDE})
    h = plan["plan_hash"]
    serverless = [{"VariantName": "AllTraffic", "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 1}}]
    try:
        op = aws.connect_operator(UserConfig.load(), plan, Approval(run, h, via="approve", at="2026-10-15T10:00:00Z"))
        sm, role = op.client("sagemaker"), harness.operator(run).client("sagemaker")
        refused = {
            "outside": _config(role, f"gpubox-{run}-bbbbbbbb", run, [_variant(OUTSIDE)]),
            "mixed": _config(role, f"gpubox-{run}-cccccccc", run, [_variant(INSIDE), _variant(OUTSIDE, "V1")]),
            "no-type": _config(role, f"gpubox-{run}-dddddddd", run, serverless),
        }
        assert set(refused.values()) <= DENIED, refused
        inside = f"gpubox-{run}-aaaaaaaa"
        assert _config(sm, inside, run, [_variant(INSIDE)]) == "allowed"
        sm.delete_endpoint_config(EndpointConfigName=inside)  # its own tagged config, under the session policy
    finally:
        assert t2.reap(run) == []  # every config is tagged test-<run> and named gpubox-<run>-*


@pytest.mark.aws
def test_a_pool_or_a_shadow_variant_of_another_type_is_denied_too(t2):
    """Review I2 ($0, Task 13): "one approval is one type" holds only for the request fields sagemaker:InstanceTypes
    covers, and no AWS doc says it covers InstancePools or ShadowProductionVariants. So, as the role alone (no session
    policy: only the stack cap can refuse), a config with an on-list variant beside a pool or a shadow variant of an
    off-list type. IAM decides before SageMaker validates: AccessDenied means the key carries that field's type; any
    other answer (made, or a ValidationException) means IAM let the off-list type through, and the docs' claim and the
    pin need narrowing (interfaces section 7). Anything made is deleted at once; the reap runs in finally."""
    run = harness.run_id("p6m")
    mixed = {
        "pool-variant": ([_variant(INSIDE), _pooled(OUTSIDE, "V1")], None),
        "pool-beside": ([_pooled(OUTSIDE, "AllTraffic", beside=INSIDE)], None),
        "shadow": ([_variant(INSIDE)], [_variant(OUTSIDE, "Shadow")]),
    }
    got: dict[str, str] = {}
    try:
        role = harness.operator(run).client("sagemaker")
        for i, (case, (variants, shadow)) in enumerate(mixed.items()):
            name = f"gpubox-{run}-{i:08x}"
            got[case] = _config(role, name, run, variants, shadow)
            if got[case] == "allowed":
                role.delete_endpoint_config(EndpointConfigName=name)
        assert set(got.values()) <= DENIED, got
    finally:
        assert t2.reap(run) == []


def _with_pattern(node, pattern: list[str]) -> int:
    """Replace, in place, every sagemaker:InstanceTypes value that is the test stack's hosting list; return how many."""
    n = 0
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "sagemaker:InstanceTypes" and set([v] if isinstance(v, str) else v) == set(testenv.TEST_TYPES):
                node[k], n = pattern, n + 1
            else:
                n += _with_pattern(v, pattern)
    elif isinstance(node, list):
        n = sum(_with_pattern(x, pattern) for x in node)
    return n


@pytest.mark.aws
@pytest.mark.xdist_group("iam-sim")  # the simulator throttles; see test_t2_p6_session_policy
def test_a_stack_pattern_still_denies_a_type_outside_it(t2):
    """($0, Task 13) The shared test stack keeps explicit type lists, so a pattern can't be shown with real calls
    without changing it. Instead the IAM simulator reads the deployed operator role's own policy with the hosting list
    swapped for ml.c6i.*: a type the pattern matches (and the list lacks) is allowed; one outside it, alone or beside a
    match, is explicitly denied. The real-call cases above cover the deny statements' behaviour on the real stack."""
    run = harness.run_id("p6q")
    try:
        doc = t2.admin.client("iam").get_role_policy(RoleName="gpubox", PolicyName="gpubox")["PolicyDocument"]
        assert _with_pattern(doc, ["ml.c6i.*"]) >= 1, "no hosting-list condition found: the template's shape moved"
        arn = f"arn:aws:sagemaker:{harness.REGION}:{harness.ACCOUNT}:endpoint-config/gpubox-{run}-aaaaaaaa"
        iam = t2.admin.client("iam", config=harness.SIMULATOR)

        def decide(types: list[str]) -> str:
            ctx = [
                {
                    "ContextKeyName": "aws:RequestTag/gpubox:app",
                    "ContextKeyValues": [f"test-{run}"],
                    "ContextKeyType": "string",
                },
                {
                    "ContextKeyName": "aws:RequestedRegion",
                    "ContextKeyValues": [harness.REGION],
                    "ContextKeyType": "string",
                },
                {
                    "ContextKeyName": "sagemaker:InstanceTypes",
                    "ContextKeyValues": types,
                    "ContextKeyType": "stringList",
                },
            ]
            res = iam.simulate_custom_policy(
                PolicyInputList=[json.dumps(doc)],
                ActionNames=["sagemaker:CreateEndpointConfig"],
                ResourceArns=[arn],
                ContextEntries=ctx,
            )
            return res["EvaluationResults"][0]["EvalDecision"]

        got = {
            "match": decide(["ml.c6i.2xlarge"]),
            "outside": decide(["ml.m5.xlarge"]),
            "mixed": decide(["ml.c6i.2xlarge", "ml.m5.xlarge"]),
        }
        assert got == {"match": "allowed", "outside": "explicitDeny", "mixed": "explicitDeny"}, got
    finally:
        assert t2.reap(run) == []

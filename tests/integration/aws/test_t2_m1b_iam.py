"""T2, $0: bootstrap 0.10's ECR grants and isolation guard in IAM's policy simulator, as spike D did (spec 9.1)."""

import json

import pytest

from tests.integration.aws import t2 as harness

pytestmark = [pytest.mark.aws, pytest.mark.xdist_group("iam-sim")]


def decision(sim, role_arn, action, resource, context=()):
    r = sim.simulate_principal_policy(
        PolicySourceArn=role_arn, ActionNames=[action], ResourceArns=[resource], ContextEntries=list(context)
    )
    return r["EvaluationResults"][0]["EvalDecision"]


def test_own_image_reads_and_pulls_reach_gpubox_repos_only(t2):
    sim, ids = harness.simulator(t2), harness.stack_ids(t2)
    own = f"arn:aws:ecr:{ids.region}:{ids.account}:repository/gpubox/test-byoc"
    other = f"arn:aws:ecr:{ids.region}:{ids.account}:repository/other"
    dlc = f"arn:aws:ecr:{ids.region}:763104351884:repository/ray"
    for action in ("ecr:DescribeImages", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"):
        assert decision(sim, ids.operator, action, own) == "allowed"
        assert decision(sim, ids.operator, action, other) != "allowed"
        assert decision(sim, ids.operator, action, dlc) != "allowed"  # spike D: other DLCs stay unread (Task 14)
    assert decision(sim, ids.runtime, "ecr:BatchGetImage", own) == "allowed"
    assert decision(sim, ids.runtime, "ecr:BatchGetImage", other) != "allowed"
    assert decision(sim, ids.operator, "ecr:DescribeRepositories", own) != "allowed"  # no gpubox call needs it
    for role in (ids.operator, ids.runtime):
        assert decision(sim, role, "ecr:PutImage", own) != "allowed"
        assert decision(sim, role, "ecr:BatchDeleteImage", own) != "allowed"


def test_an_update_in_place_reaches_own_tagged_ics_only(t2):
    """Task 17A's UpdateInferenceComponent: ChangeOnlyOwnNamedTagged's names and tag, like the runtime-config update."""
    sim, ids = harness.simulator(t2), harness.stack_ids(t2)
    own = f"arn:aws:sagemaker:{ids.region}:{ids.account}:inference-component/gpubox-test-sim-0a1b2c"
    tagged = [
        {"ContextKeyName": "aws:ResourceTag/gpubox:app", "ContextKeyValues": ["test-sim"], "ContextKeyType": "string"}
    ]
    assert decision(sim, ids.operator, "sagemaker:UpdateInferenceComponent", own, tagged) == "allowed"
    assert decision(sim, ids.operator, "sagemaker:UpdateInferenceComponent", own) != "allowed"  # untagged
    other = own.replace("/gpubox-", "/other-")
    assert decision(sim, ids.operator, "sagemaker:UpdateInferenceComponent", other, tagged) != "allowed"
    assert decision(sim, ids.runtime, "sagemaker:UpdateInferenceComponent", own, tagged) != "allowed"


def test_the_isolation_deny_refuses_false_and_omitted(t2):
    sim, doc = harness.simulator(t2), harness.rendered_deny("RequireNetworkIsolation")
    arn = "arn:aws:sagemaker:us-east-1:123456789012:model/gpubox-x-0a1b2c-12345678"

    def custom(ctx):
        r = sim.simulate_custom_policy(
            PolicyInputList=[json.dumps(doc), json.dumps(harness.ALLOW_ALL)],
            ActionNames=["sagemaker:CreateModel"],
            ResourceArns=[arn],
            ContextEntries=ctx,
        )
        return r["EvaluationResults"][0]["EvalDecision"]

    key = {"ContextKeyName": "sagemaker:NetworkIsolation", "ContextKeyType": "boolean"}
    assert custom([{**key, "ContextKeyValues": ["true"]}]) == "allowed"
    assert custom([{**key, "ContextKeyValues": ["false"]}]) == "explicitDeny"
    assert custom([]) == "explicitDeny"

"""T2: `gpubox bootstrap status` and `bootstrap print` read the real stack and caller (read-only). Cost: $0.

From 0.9-draft the stack has one role, gpubox (P6 salvage, R9): no agent role, no second factor. `bootstrap status`
shows it and `bootstrap print` names the caller as its one principal list, DeployPrincipals."""

import json

import pytest

from gpubox.events import validate_doc
from gpubox.targets import aws_session
from gpubox.targets.sagemaker import bootstrap
from gpubox.targets.sagemaker.aws import TEMPLATE_VERSION
from gpubox.targets.sagemaker.session_policy import role_suffix
from tests.harness import testenv
from tests.integration.aws import t2 as harness

OPERATOR_ROLE = f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox{role_suffix(harness.REGION)}"


@pytest.mark.aws
def test_bootstrap_status_reads_the_stack_outputs(t2):
    r = t2.cli("bootstrap", "status", "--json")
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("bootstrap-status", doc)
    assert (doc["account"], doc["stack"], doc["bootstrap_version"]) == (harness.ACCOUNT, "gpubox", TEMPLATE_VERSION)
    assert doc["role_arn"] == OPERATOR_ROLE
    assert doc["bucket"] == f"gpubox-{harness.ACCOUNT}-{harness.REGION}"
    outputs = t2.admin.client("cloudformation").describe_stacks(StackName="gpubox")["Stacks"][0]["Outputs"]
    assert {o["OutputKey"] for o in outputs} == {
        "RoleArn",
        "RuntimeRoleArn",
        "TrainRoleArn",
        "BucketName",
        "BootstrapVersion",
    }


@pytest.mark.aws
def test_bootstrap_print_names_the_caller_as_the_deploy_principal(t2):
    r = t2.cli("bootstrap", "print", "--json")
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("bootstrap-print", doc)
    # iam:GetRole's ARN (with the role's path, if it has one); the admin caller may read it, so no path warning.
    assert doc["principal"] == harness.ADMIN_ROLE_ARN
    assert doc["warnings"] == [] and "--stack-name gpubox" in doc["commands"][0]
    assert "AgentPrincipals=" not in doc["commands"][0] and "RequireMfa" not in doc["commands"][0]
    assert f"role_arn = {OPERATOR_ROLE}\n" in doc["aws_config_profile"]  # the profile block assumes gpubox
    assert doc["existing"] is True and harness.ADMIN_ROLE_ARN in doc["deploy_principals"]


@pytest.mark.aws
@pytest.mark.aws_instances(0)
def test_a_stack_that_does_not_exist_reads_as_none(t2):
    """`bootstrap print`'s stack read, on the name of no stack: None, so it prints a new stack's `deploy` command
    (trial 23). One read-only DescribeStacks, $0."""
    if reason := harness.missing(("GPUBOX_AWS_RO_PROFILE",)):
        pytest.skip(reason)
    source = aws_session.source_session(testenv.get("GPUBOX_AWS_RO_PROFILE"), harness.REGION)
    assert bootstrap.described(source, "gpubox-no-such-stack", harness.REGION) is None

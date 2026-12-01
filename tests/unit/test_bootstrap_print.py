from pathlib import Path

import pytest
from typer.testing import CliRunner

from gpubox import instances
from gpubox.cli import app
from gpubox.errors import GpuboxError, UsageError
from gpubox.events import validate_doc
from gpubox.targets.sagemaker.bootstrap import (
    EXAMPLE_TYPES,
    OPTIONAL_LINE,
    principal_arn,
    print_doc,
    quota_types,
    render_text,
    role_name,
)


def test_an_assumed_role_session_trusts_its_role():
    arn = "arn:aws:sts::123456789012:assumed-role/TestAdmin/me@EXAMPLE"
    assert principal_arn(arn) == "arn:aws:iam::123456789012:role/TestAdmin"
    assert principal_arn("arn:aws:iam::123456789012:user/alice") == "arn:aws:iam::123456789012:user/alice"


def test_print_doc_has_the_stack_command_quotas_and_profile():
    """Main's output (P6 salvage section 2), without RequireMfa or mfa_serial: one gpubox role, so the command has
    DeployPrincipals and AllowedRegions only, and the optional profile assumes the gpubox role."""
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn="arn:aws:iam::123456789012:user/alice",
        profile="work",
        stack="gpubox",
    )
    validate_doc("bootstrap-print", doc)
    cmd = doc["commands"][0]
    assert cmd.startswith("aws cloudformation deploy --template-file ") and "--capabilities CAPABILITY_NAMED_IAM" in cmd
    assert cmd.endswith(
        "--parameter-overrides DeployPrincipals=arn:aws:iam::123456789012:user/alice AllowedRegions=us-east-1"
    )
    assert Path(doc["template"]).name == "bootstrap.yaml" and Path(doc["template"]).exists()
    # the example two (bootstrap.EXAMPLE_TYPES) without --instance-type, never one per catalog type
    assert [q["quota_code"] for q in doc["quota_requests"]] == ["L-28FF72CA", "L-D470D954"]
    assert doc["aws_config_profile"] == (
        "[profile gpubox]\nrole_arn = arn:aws:iam::123456789012:role/gpubox\nsource_profile = work\nregion = us-east-1\n"
    )
    text = render_text(doc)
    assert "request-service-quota-increase" in text and doc["aws_config_profile"] in text
    assert "# Optional: an ~/.aws/config profile that assumes the gpubox operator role:" in text


def test_print_doc_in_us_west_2_names_that_regions_operator_role():
    doc = print_doc(
        account="123456789012",
        region="us-west-2",
        caller_arn="arn:aws:iam::123456789012:user/alice",
        profile="work",
        stack="gpubox",
    )
    validate_doc("bootstrap-print", doc)
    assert doc["commands"][0].endswith("DeployPrincipals=arn:aws:iam::123456789012:user/alice AllowedRegions=us-west-2")
    assert all(q["command"].endswith("--region us-west-2") for q in doc["quota_requests"])
    assert doc["aws_config_profile"] == (
        "[profile gpubox-us-west-2]\nrole_arn = arn:aws:iam::123456789012:role/gpubox-us-west-2\nsource_profile = work\n"
        "region = us-west-2\n"
    )


def test_without_a_profile_the_printed_one_sources_the_default():
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn="arn:aws:iam::123456789012:user/alice",
        profile=None,
        stack="gpubox",
    )
    assert "source_profile = default\n" in doc["aws_config_profile"]


SSO_ROLE = "AWSReservedSSO_AdministratorAccess_0123456789abcdef"
SSO_CALLER = f"arn:aws:sts::123456789012:assumed-role/{SSO_ROLE}/me@example.com"
SSO_ARN = f"arn:aws:iam::123456789012:role/aws-reserved/sso.amazonaws.com/{SSO_ROLE}"
GET_ROLE = {"Role": {"Path": "/aws-reserved/sso.amazonaws.com/", "RoleName": SSO_ROLE, "Arn": SSO_ARN}}  # iam:GetRole


def test_an_sso_session_trusts_its_role_with_the_path_getrole_gives():
    """An assumed-role ARN drops the role's path, and IAM refuses a trust Principal without it: for an IAM Identity
    Center caller only iam:GetRole's ARN (role/aws-reserved/sso.amazonaws.com/...) is a valid DeployPrincipals."""
    assert role_name(SSO_CALLER) == SSO_ROLE and role_name("arn:aws:iam::123456789012:user/alice") is None
    assert principal_arn(SSO_CALLER, GET_ROLE) == SSO_ARN
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn=SSO_CALLER,
        profile="sso",
        stack="gpubox",
        role=GET_ROLE,
    )
    validate_doc("bootstrap-print", doc)
    assert f"DeployPrincipals={SSO_ARN}" in doc["commands"][0] and doc["warnings"] == []


def test_a_role_getrole_cannot_read_is_printed_with_a_warning():
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn=SSO_CALLER,
        profile="sso",
        stack="gpubox",
        role=None,  # iam:GetRole was denied
    )
    validate_doc("bootstrap-print", doc)
    assert doc["principal"] == f"arn:aws:iam::123456789012:role/{SSO_ROLE}"
    [w] = doc["warnings"]
    assert w["code"] == "principal-path-unknown" and "aws-reserved/sso.amazonaws.com/" in w["message"]
    assert f"iam get-role --role-name {SSO_ROLE}" in w["message"]
    assert f"# warning principal-path-unknown: {w['message']}" in render_text(doc).splitlines()


def test_an_iam_user_needs_no_role_lookup():
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn="arn:aws:iam::123456789012:user/alice",
        profile=None,
        stack="gpubox",
    )
    assert doc["principal"] == "arn:aws:iam::123456789012:user/alice" and doc["warnings"] == []


def _print(caller_arn: str) -> dict:
    return print_doc(account="123456789012", region="us-east-1", caller_arn=caller_arn, profile=None, stack="gpubox")


@pytest.mark.parametrize("root", ["arn:aws:iam::123456789012:root", "arn:aws-us-gov:iam::123456789012:root"])
def test_the_account_root_is_never_a_deploy_principal(root):
    with pytest.raises(GpuboxError) as e:
        _print(root)
    assert (e.value.cls, e.value.code) == ("preflight", "root-principal")
    assert "every identity in the account" in e.value.cause and "IAM user or role" in e.value.fix


def test_a_root_lookalike_is_an_ordinary_principal():
    for arn in ("arn:aws:iam::123456789012:user/root", "arn:aws:iam::123456789012:role/root"):
        assert _print(arn)["principal"] == arn


def test_bootstrap_print_takes_no_agent_principal(gpubox_home):
    """P6 salvage: there is no agent role, so `bootstrap print` has no --agent-principal; click refuses it as a usage
    error before anything runs."""
    args = ["bootstrap", "print", "--agent-principal", "arn:aws:iam::123456789012:role/ci", "--region", "us-east-1"]
    r = CliRunner().invoke(app, args, env={"HOME": str(gpubox_home)})
    assert r.exit_code == 2 and "--agent-principal" in r.output, r.output


def test_the_bootstrap_status_doc_has_the_one_role():
    doc = {
        "v": 1,
        "account": "123456789012",
        "region": "us-east-1",
        "stack": "gpubox",
        "bootstrap_version": "0.9.1-draft",
        "role_arn": "r",
        "runtime_role_arn": "rt",
        "bucket": "b",
    }
    validate_doc("bootstrap-status", doc)
    with pytest.raises(ValueError, match="role_arn"):
        validate_doc("bootstrap-status", {k: v for k, v in doc.items() if k != "role_arn"})


def test_the_caller_s_role_is_none_when_iam_can_t_be_read():
    """get_role is a best effort (the role's path, for DeployPrincipals): with no credentials to sign with, as here
    offline, it is None, never an error."""
    import boto3

    from gpubox.targets.sagemaker.bootstrap import get_role

    assert get_role(boto3.Session(region_name="us-east-1"), "TestAdmin") is None


@pytest.mark.parametrize("what", ["print", "status"])
def test_bootstrap_print_and_status_without_credentials_are_no_credentials(gpubox_home, what):
    """Both read the caller first (sts get-caller-identity): with no credentials anywhere it is no-credentials, exit
    10, before any other read."""
    import json

    r = CliRunner().invoke(app, ["bootstrap", what, "--region", "us-east-1", "--json"], env={"HOME": str(gpubox_home)})
    assert r.exit_code == 10, r.output
    err = json.loads(r.stdout)["error"]
    assert (err["class"], err["code"]) == ("preflight", "no-credentials"), err
    assert err["cause"].startswith("sts get-caller-identity: no usable AWS credentials"), err


def test_the_print_names_the_optional_isolation_guard_and_the_own_image_repos():
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn="arn:aws:iam::123456789012:user/alice",
        profile=None,
        stack="gpubox",
    )
    assert "RequireNetworkIsolation" not in doc["commands"][0]  # optional: never in the printed command
    assert OPTIONAL_LINE in render_text(doc) and "gpubox/* ECR repositories" in OPTIONAL_LINE
    assert "new Models and endpoint configs" in OPTIONAL_LINE


FM_A = "arn:aws:bedrock:us-east-1::foundation-model/vendor.model-a-v1:0"
FM_B = "arn:aws:bedrock:us-east-1::foundation-model/vendor.model-b-v1:0"


def test_bedrock_model_arns_end_the_deploy_command():
    """W10: --bedrock-model's ARNs are one BedrockModelArns override, last; without any the command has none."""
    kw = {
        "account": "123456789012",
        "region": "us-east-1",
        "caller_arn": "arn:aws:iam::123456789012:user/alice",
        "profile": None,
        "stack": "gpubox",
    }
    assert print_doc(**kw, bedrock_arns=[FM_A, FM_B])["commands"][0].endswith(f" BedrockModelArns={FM_A},{FM_B}")
    assert "BedrockModelArns" not in print_doc(**kw)["commands"][0]


def test_bedrock_model_arns_keep_the_stacks_list_and_add_the_new_ones():
    """--parameter-overrides replaces a parameter it names: the printed value is the stack's current list, in order,
    then the new ARNs it lacks, so a model already served keeps its grant. No stack yet, or none set: the new ones."""
    from gpubox.targets.sagemaker.bootstrap import merged

    fm_c, pattern = FM_A.replace("model-a", "model-c"), "arn:aws:bedrock:us-east-1::foundation-model/vendor.*"
    assert merged(f"{FM_B}, {pattern}", [FM_A, FM_B, fm_c]) == [FM_B, pattern, FM_A, fm_c]
    assert merged("", [FM_A]) == [FM_A]
    kw = {
        "account": "123456789012",
        "region": "us-east-1",
        "caller_arn": "arn:aws:iam::123456789012:user/alice",
        "profile": None,
        "stack": "gpubox",
    }
    assert "keeps the stack's current list and adds these models" in render_text(print_doc(**kw, bedrock_arns=[FM_A]))
    assert "# An admin runs this once in account 123456789012 (us-east-1):" in render_text(print_doc(**kw))


def test_bedrock_arns_of_a_foundation_model_make_no_call():
    """A foundation model's ARN needs no read (None as the session), once however often it is named."""
    from gpubox.targets.sagemaker.bootstrap import bedrock_arns

    assert bedrock_arns(None, ["vendor.model-a-v1:0"] * 2, account="123456789012", region="us-east-1") == [FM_A]


def test_bedrock_arns_of_a_us_profile_read_its_routing():
    """A us. profile's destination models are GetInferenceProfile's (spike a1-a2), read with the person's session:
    offline the read stops at signing, classified (no-credentials, never an internal error)."""
    import boto3

    from gpubox.targets.sagemaker.bootstrap import bedrock_arns

    session, sent = boto3.Session(region_name="us-east-1"), []
    session.events.register("before-parameter-build", lambda **kw: sent.append((kw["model"].name, kw["params"])))
    with pytest.raises(GpuboxError) as e:
        bedrock_arns(session, ["us.vendor.model-a-v1:0"], account="123456789012", region="us-east-1")
    assert e.value.code == "no-credentials"
    assert sent == [("GetInferenceProfile", {"inferenceProfileIdentifier": "us.vendor.model-a-v1:0"})]


def test_the_current_list_is_read_from_the_stack_with_the_persons_session():
    """--bedrock-model reads the stack's BedrockModelArns with the person's source session (DescribeStacks): offline
    the read stops at signing, classified (no-credentials, never an empty list: only a missing stack is one)."""
    import boto3

    from gpubox.targets.sagemaker.bootstrap import described

    session, sent = boto3.Session(region_name="us-east-1"), []
    session.events.register("before-parameter-build", lambda **kw: sent.append((kw["model"].name, kw["params"])))
    with pytest.raises(GpuboxError) as e:
        described(session, "gpubox", "us-east-1")
    assert e.value.code == "no-credentials" and sent == [("DescribeStacks", {"StackName": "gpubox"})]


def test_bootstrap_print_takes_bedrock_models(gpubox_home):
    """--bedrock-model is an option (repeatable): offline the caller read stops it, at no-credentials, not click."""
    args = ["bootstrap", "print", "--bedrock-model", "vendor.model-a-v1:0", "--bedrock-model", "us.vendor.model-b-v1:0"]
    r = CliRunner().invoke(app, [*args, "--region", "us-east-1", "--json"], env={"HOME": str(gpubox_home)})
    assert r.exit_code == 10, r.output


def test_a_bad_bedrock_model_is_refused_before_any_call(gpubox_home):
    """Each --bedrock-model is checked first: with no credentials anywhere a bad ID is still a usage error (exit 2),
    never the caller read's no-credentials."""
    args = ["bootstrap", "print", "--bedrock-model", "vendor.model-a-v1:0", "--bedrock-model", "org/name"]
    r = CliRunner().invoke(app, [*args, "--region", "us-east-1", "--json"], env={"HOME": str(gpubox_home)})
    assert r.exit_code == 2 and "--bedrock-model takes a Bedrock model ID, not 'org/name'" in r.output, r.output


def test_quota_requests_are_for_the_named_types_else_the_example_two():
    """The stack allows ml.* (decision A), so print asks for --instance-type's types' endpoint quotas only, with
    today's two as the example when none is named."""
    assert quota_types(None) == quota_types([]) == list(EXAMPLE_TYPES) == ["ml.c6i.xlarge", "ml.g6.xlarge"]
    named = quota_types(["ml.p4d.24xlarge", "ml.g6.12xlarge"])
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn="arn:aws:iam::123456789012:user/alice",
        profile=None,
        stack="gpubox",
        instance_types=named,
    )
    validate_doc("bootstrap-print", doc)
    codes, got = [instances.load()[t].quota_code for t in named], doc["quota_requests"]
    assert [(q["instance_type"], q["quota_code"]) for q in got] == list(zip(named, codes, strict=True))
    assert all(f"--quota-code {c} " in q["command"] for q, c in zip(got, codes, strict=True))
    assert "--instance-type <type>" in render_text(doc) and "Graviton type, whose quota starts at 0" in render_text(doc)


def test_a_type_without_a_quota_code_never_prints_an_empty_one():
    """Task 1's carried item: a catalog row with no endpoint quota code is refused before any call, so no printed
    request has an empty --quota-code. An unknown type is refused with the closest names."""
    from dataclasses import replace

    rows = instances.load()
    bare = {**rows, "ml.g6.xlarge": replace(rows["ml.g6.xlarge"], quota_code="")}
    with pytest.raises(UsageError, match=r'"ml\.g6\.xlarge for endpoint usage"'):
        quota_types(["ml.c6i.xlarge", "ml.g6.xlarge"], bare)
    with pytest.raises(UsageError, match=r"did you mean ml\.g6\.xlarge"):
        quota_types(["ml.g6.xlarg"])


def test_a_bad_instance_type_is_refused_before_any_call(gpubox_home):
    args = ["bootstrap", "print", "--instance-type", "ml.g6.xlarge", "--instance-type", "ml.nope.xlarge"]
    r = CliRunner().invoke(app, [*args, "--region", "us-east-1", "--json"], env={"HOME": str(gpubox_home)})
    assert r.exit_code == 2 and "--instance-type takes a SageMaker hosting type, not 'ml.nope.xlarge'" in r.output
    ok = CliRunner().invoke(app, [*args[:4], "--region", "us-east-1", "--json"], env={"HOME": str(gpubox_home)})
    assert ok.exit_code == 10, ok.output  # a good type reaches the caller read: no-credentials offline


ALICE = "arn:aws:iam::123456789012:user/alice"
BOB = "arn:aws:iam::123456789012:role/bob"


def existing(version: str, **params: str) -> dict:
    """A DescribeStacks entry of the stack (its parameters and its BootstrapVersion output)."""
    return {
        "StackStatus": "UPDATE_COMPLETE",
        "Parameters": [{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()],
        "Outputs": [{"OutputKey": "BootstrapVersion", "OutputValue": version}],
    }


def test_an_existing_stack_keeps_its_principals_and_needs_no_local_template():
    """Trial 23: on an existing stack of this gpubox's version, the command keeps DeployPrincipals and AllowedRegions
    and adds the caller and the region, with the stack's own template (no path on this machine) and every other
    parameter's previous value. Never a list that drops a principal."""
    from gpubox.targets.sagemaker.aws import TEMPLATE_VERSION

    kw = {"account": "123456789012", "region": "us-west-2", "caller_arn": ALICE, "profile": None, "stack": "gpubox"}
    current = existing(TEMPLATE_VERSION, DeployPrincipals=BOB, AllowedRegions="us-east-1", AllowedInstanceTypes="ml.*")
    doc = print_doc(**kw, current=current)
    validate_doc("bootstrap-print", doc)
    (cmd,) = doc["commands"]
    assert cmd.startswith("aws cloudformation update-stack --use-previous-template --stack-name gpubox ")
    assert "--template-file" not in cmd and doc["deploy_principals"] == [BOB, ALICE] and doc["existing"] is True
    assert f'"ParameterKey":"DeployPrincipals","ParameterValue":"{BOB},{ALICE}"' in cmd
    assert '"ParameterKey":"AllowedRegions","ParameterValue":"us-east-1,us-west-2"' in cmd
    assert '"ParameterKey":"AllowedInstanceTypes","UsePreviousValue":true' in cmd
    text = render_text(doc)
    assert f"# DeployPrincipals after it: {BOB}, {ALICE}" in text and "It keeps the stack's DeployPrincipals" in text
    newer = print_doc(**kw, current=existing("9.0.0-draft", DeployPrincipals=BOB))  # never a downgrade
    assert "--use-previous-template" in newer["commands"][0]


def test_an_older_existing_stack_updates_to_this_template_and_keeps_its_principals():
    """An existing stack of another version takes this gpubox's template (an upgrade), its lists merged; the text
    says the admin needs that file and where it is."""
    kw = {"account": "123456789012", "region": "us-east-1", "caller_arn": ALICE, "profile": None, "stack": "gpubox"}
    doc = print_doc(
        **kw, current=existing("0.9.1-draft", DeployPrincipals=f"{BOB},{ALICE}", AllowedRegions="us-east-1")
    )
    (cmd,) = doc["commands"]
    assert cmd.startswith("aws cloudformation deploy --template-file ")
    assert cmd.endswith(f"--parameter-overrides DeployPrincipals={BOB},{ALICE} AllowedRegions=us-east-1")
    assert "the admin needs that file, bootstrap.yaml in the gpubox package" in render_text(doc)


def test_an_unreadable_stack_prints_no_command_and_the_read_line():
    """A stack gpubox can't read (no cloudformation:DescribeStacks): no command, since one with the caller alone would
    remove the principals there; a warning with the admin's read line instead."""
    kw = {"account": "123456789012", "region": "us-east-1", "caller_arn": ALICE, "profile": None, "stack": "gpubox"}
    doc = print_doc(**kw, unread="describe stack gpubox: denied")
    validate_doc("bootstrap-print", doc)
    assert doc["commands"] == [] and doc["deploy_principals"] == []
    (w,) = doc["warnings"]
    assert w["code"] == "stack-unreadable" and "aws cloudformation describe-stacks --stack-name gpubox" in w["message"]
    text = render_text(doc)
    assert "# warning stack-unreadable:" in text and "An admin runs this" not in text

import pytest
from botocore.exceptions import ClientError

from gpubox.config import UserConfig
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.targets import aws_session
from gpubox.targets.sagemaker import aws
from gpubox.targets.sagemaker.session_policy import role_suffix
from tests.harness.helpers import hashed
from tests.integration.aws import t2 as harness

OP = "gpubox" + role_suffix(harness.REGION)


@pytest.mark.aws
def test_connect_assumes_the_operator_role_in_the_pinned_account(t2):
    a = aws.connect(UserConfig.load(), region=harness.REGION, deployment="t2-aws-000000", write=True)
    who = a.client("sts").get_caller_identity()
    assert who["Account"] == harness.ACCOUNT and f":assumed-role/{OP}/gpubox-t2-aws-000000" in who["Arn"]
    assert a.as_operator and a.stack.bucket == f"gpubox-{harness.ACCOUNT}-{harness.REGION}"
    assert (
        a.stack.runtime_role_arn.endswith(f":role/gpubox-runtime{role_suffix(harness.REGION)}")
        and a.stack.version == aws.TEMPLATE_VERSION
    )  # the harness's stack is this checkout's template
    assert not aws.too_old(a.stack)  # this checkout's stack takes applies


@pytest.mark.aws
def test_identity_pin_refuses_another_account(t2):
    a = harness.reader("t2-aws-000000")
    with pytest.raises(GpuboxError) as e:
        aws.pin(a, "000000000000", harness.REGION)
    assert e.value.code == "identity-mismatch"


@pytest.mark.aws
def test_a_missing_stack_is_bootstrap_missing(t2):
    source = aws_session.source_session(harness.PROFILE, harness.REGION)
    with pytest.raises(GpuboxError) as e:
        aws.read_stack(source, "gpubox-not-there", harness.REGION)
    assert e.value.code == "bootstrap-missing" and "bootstrap print" in e.value.fix


@pytest.mark.aws
def test_reads_and_invokes_run_as_the_operator_role_by_name(t2):
    """R9, one role: a read (write=False) and an invoke (write=True) both assume the operator role as gpubox-<dep>,
    pinned to the account, with no session policy (Cost: $0)."""
    for write in (False, True):
        a = aws.connect(UserConfig.load(), region=harness.REGION, deployment="t2-aws-000000", write=write)
        who = a.client("sts").get_caller_identity()
        assert who["Account"] == harness.ACCOUNT and who["Arn"].endswith(f":assumed-role/{OP}/gpubox-t2-aws-000000")
        assert a.as_operator and a.session_policy is None, write


@pytest.mark.aws
def test_connect_operator_names_and_scopes_the_apply_to_its_plan(t2):
    """Design 3.4, R131: the operator session for an approved plan is gpubox-<dep>-<hash8>, in the plan's account,
    and (session_policy.ENABLED) the session policy is in force: deleting this deployment's own log group (none
    exists) is "not found", a sibling <dep>-x-<6 hex>'s is refused. The control (M7), in this test: the operator role
    alone (the harness's session, no policy) answers "not found" to both, so the refusal is the policy's. Nothing is
    created (Cost: $0)."""
    dep = harness.run_id("t2-op")
    plan = hashed({"deployment": dep, "account": harness.ACCOUNT, "region": harness.REGION})  # all it reads (M1)
    h = plan["plan_hash"]
    a = aws.connect_operator(UserConfig.load(), plan, Approval(dep, h, via="fixture", at="2026-10-15T10:00:00Z"))
    who = a.client("sts").get_caller_identity()
    assert f":assumed-role/{OP}/gpubox-{dep}-{h[:8]}" in who["Arn"] and a.as_operator
    codes: dict[tuple[str, str], str] = {}
    for session, logs in (("policy", a.client("logs")), ("control", harness.operator(dep).client("logs"))):
        for who_, name in (("own", f"gpubox-{dep}"), ("sibling", f"gpubox-{dep}-x-d4e5f6")):
            with pytest.raises(ClientError) as e:
                logs.delete_log_group(logGroupName=f"/aws/sagemaker/Endpoints/{name}")
            codes[session, who_] = e.value.response["Error"]["Code"]
    assert codes["control", "own"] == codes["control", "sibling"] == "ResourceNotFoundException", codes
    assert codes["policy", "own"] == "ResourceNotFoundException", codes
    assert codes["policy", "sibling"].startswith("AccessDenied"), codes

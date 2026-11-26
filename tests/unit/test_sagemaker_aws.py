import getpass
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import boto3
import botocore
import botocore.session
import pytest
from botocore.credentials import RefreshableCredentials
from botocore.exceptions import (
    ClientError,
    ConfigParseError,
    CredentialRetrievalError,
    EndpointConnectionError,
    InvalidConfigError,
    InvalidIMDSEndpointModeError,
    NoCredentialsError,
    RefreshWithMFAUnsupportedError,
    SSOError,
    SSOTokenLoadError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
)

from gpubox.config import AwsConfig, UserConfig
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.ship.weights import MANIFEST
from gpubox.targets.aws_session import (
    CREDENTIALS_FIX,
    ONE_TIME_CODE_FIX,
    UNHOOKED_FIX,
    aws_error,
    never_prompt,
    reads,
    source_session,
    stop_prompts,
)
from gpubox.targets.sagemaker import session_policy
from gpubox.targets.sagemaker.aws import (
    ROLE_STEP,
    Aws,
    assume,
    assume_kwargs,
    caller,
    check_region,
    connect,
    connect_operator,
    enabled_problem,
    missing_bucket,
    offered_in,
    operator_assume,
    operator_session,
    operator_session_name,
    pin,
    read_stack,
    session_name,
    stack_from,
    stack_too_old,
    too_old,
)
from gpubox.targets.sagemaker.resources import describe, exact_key
from tests.harness.helpers import hashed

ROLE = "arn:aws:iam::123456789012:role/gpubox"
ACCOUNT = "123456789012"
DEP = "chat-a1b2c3"
H = "0123456789abcdef" * 4  # a plan hash's shape: 64 hex
OUTPUTS = {
    "RoleArn": ROLE,
    "RuntimeRoleArn": "arn:aws:iam::123456789012:role/gpubox-runtime",
    "BucketName": "gpubox-123456789012-us-east-1",
    "BootstrapVersion": "0.9.1-draft",
}


def _described(outputs: dict, status: str = "UPDATE_COMPLETE") -> dict:
    """The shape of one DescribeStacks Stacks[] entry (data for the pure parser; no AWS call is stood in for)."""
    return {"StackStatus": status, "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]}


STACK = stack_from("gpubox", _described(OUTPUTS))


def _user(profile: str | None = None) -> UserConfig:
    return UserConfig(aws=AwsConfig(profile=profile, region="us-east-1", stack="gpubox"))


def _sends(session: boto3.Session) -> list[dict]:
    """What each AssumeRole made from `session` would send, as botocore builds it (its own provide-client-params
    event, which changes nothing). The offline tier has no credentials, so each call then stops at signing with
    NoCredentialsError, before any request is sent: nothing is stood in for."""
    sent: list[dict] = []
    session.events.register("provide-client-params.sts.AssumeRole", lambda params, **_: sent.append(dict(params)))
    return sent


def test_assume_kwargs_name_the_role_and_the_session():
    assert assume_kwargs(ROLE, "gpubox-x") == {"RoleArn": ROLE, "RoleSessionName": "gpubox-x", "DurationSeconds": 3600}


def test_the_region_lists_ignore_an_aws_profile_missing_from_the_config():
    """Live 2026-10-30: with AWS_PROFILE set, the region check's own botocore Session raised ProfileNotFound (its
    config is /dev/null), so an S3-mode EKS approve crashed. A fresh process: offered_in is cached."""
    env = {**os.environ, "AWS_PROFILE": "gpubox-no-such-profile", "AWS_CONFIG_FILE": os.devnull}
    code = "from gpubox.targets.sagemaker.aws import check_region; print(check_region('us-east-1'))"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "us-east-1", r.stderr[-2000:]


def test_the_request_validator_ignores_an_aws_profile_missing_from_the_config():
    """Measured 2026-11-22, by running `gpubox plan` by hand: it crashed with `internal-error: ProfileNotFound` on a
    machine whose shell had AWS_PROFILE set to a profile the project's own AWS_CONFIG_FILE doesn't define. Reading a
    service's shape comes from botocore's bundled data and needs no profile at all, but the validator built
    botocore's default session to do it, and a default session resolves AWS_PROFILE. A fresh process: _shape is
    cached, as offered_in is above."""
    env = {**os.environ, "AWS_PROFILE": "gpubox-no-such-profile", "AWS_CONFIG_FILE": os.devnull}
    code = (
        "from gpubox.targets.sagemaker import render; "
        "render.validate([{'api': 'sagemaker:CreateModel', 'name': 'm', 'request': "
        "{'ModelName': 'm', 'ExecutionRoleArn': 'arn:aws:iam::123456789012:role/r', "
        "'PrimaryContainer': {'Image': 'x'}}}]); print('validated')"
    )
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "validated", r.stderr[-2000:]


def test_a_missing_aws_profile_from_config_names_the_file_and_aws_profile(monkeypatch):
    """First-user trial 12: aws.profile wins over AWS_PROFILE, so the refusal names where it came from."""
    monkeypatch.setenv("AWS_PROFILE", "other")
    with pytest.raises(GpuboxError) as e:
        source_session("gpubox-no-such-profile", "us-east-1")
    assert e.value.code == "no-profile"
    assert f"(aws.profile in {UserConfig.path()}; AWS_PROFILE doesn't override it)" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        source_session("gpubox-no-such-profile", "us-east-1", flag=True)
    assert e.value.cause == "AWS profile 'gpubox-no-such-profile' not found"


def test_any_commercial_region_is_checked_by_awss_own_lists():
    """Any region botocore lists for the service (AWS's endpoint data, offline) passes; none, a name that isn't a
    commercial AWS region, and a region without the service are refused with AWS's reason, no gpubox list."""
    for region in ("us-east-1", "eu-west-1", "ap-southeast-4", "sa-east-1"):
        assert check_region(region) == region == check_region(region, "eks")
    assert "ap-east-1" in offered_in("sagemaker") and "ap-east-1" not in offered_in("bedrock")  # botocore 2026-10
    for region, service, code, cause in (
        (None, "sagemaker", "no-region", "no AWS region is set"),
        ("mars-north-1", "sagemaker", "region-unsupported", "isn't a commercial AWS region"),
        ("us-gov-west-1", "sagemaker", "region-unsupported", "isn't a commercial AWS region"),
        ("ap-east-1", "bedrock", "region-unsupported", "AWS doesn't offer bedrock in ap-east-1"),
    ):
        with pytest.raises(GpuboxError) as e:
            check_region(region, service)
        assert (e.value.code, cause in e.value.cause) == (code, True), e.value.cause


def test_a_region_the_account_hasnt_enabled_is_refused_with_awss_status():
    assert (
        enabled_problem("eu-west-1", "opt-in-not-required") is None
        and enabled_problem("af-south-1", "opted-in") is None
    )
    for status in ("not-opted-in", "opting-in", "not listed"):
        e = enabled_problem("af-south-1", status)
        assert e is not None and (e.code, e.cause) == (
            "region-not-enabled",
            f"af-south-1 isn't enabled for this AWS account (EC2 DescribeRegions: {status})",
        )


def test_session_names_fit_sts():
    assert session_name("gliner2-base-v1-3fa9c2") == "gpubox-gliner2-base-v1-3fa9c2"
    assert len(session_name("a" * 24 + "-3fa9c2")) <= 64


def test_read_only_aws_errors_become_preflight_with_the_aws_code():
    # The errors are built directly (botocore's own classes, no boto3 call and no stub), the way botocore raises them.
    denied = ClientError(
        {
            "Error": {"Code": "AccessDeniedException", "Message": "not authorized to ListEndpoints"},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        },
        "ListEndpoints",
    )
    with pytest.raises(GpuboxError) as e, reads("list endpoints"):
        raise denied
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "AccessDeniedException", 10)
    assert e.value.cause.startswith("list endpoints: ") and e.value.__cause__ is denied
    with pytest.raises(GpuboxError) as e, reads("list endpoints"):
        raise EndpointConnectionError(endpoint_url="https://api.sagemaker.us-east-1.amazonaws.com")
    assert (e.value.code, e.value.exit_code) == ("aws-unreachable", 10)


def test_a_quota_refusal_says_to_request_the_quota():
    short = ClientError(
        {"Error": {"Code": "ResourceLimitExceeded", "Message": "'ml.p4d.24xlarge for cluster usage' is 0"}},
        "CreateCluster",
    )
    assert aws_error(short, "create the HyperPod cluster").fix.startswith("request the quota")


def test_aws_error_causes_carry_no_arns():
    msg = (
        "User: arn:aws:sts::123456789012:assumed-role/dev/me is not authorized to perform: sts:AssumeRole on "
        "resource: arn:aws:iam::123456789012:role/gpubox"
    )
    denied = ClientError({"Error": {"Code": "AccessDenied", "Message": msg}}, "AssumeRole")
    with pytest.raises(GpuboxError) as e, reads("assume"):
        raise denied
    assert e.value.code == "AccessDenied" and "arn:" not in e.value.cause and "<arn>" in e.value.cause
    assert "not authorized to perform: sts:AssumeRole" in e.value.cause


def test_operator_session_uses_the_source_profile_and_maps_a_missing_one(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    cfg.write_text("[profile src]\nregion = us-east-1\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(cfg))
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    exp = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    creds = RefreshableCredentials.create_from_metadata(
        {"access_key": "AK", "secret_key": "SK", "token": "T", "expiry_time": exp}, dict, "test"
    )
    assert operator_session(creds, "src", "us-east-1").profile_name == "src"
    monkeypatch.setenv("AWS_PROFILE", "bogus")  # the ambient profile no longer leaks in
    assert operator_session(creds, "src", "us-east-1").profile_name == "src"
    with pytest.raises(GpuboxError) as e:
        operator_session(creds, "missing", "us-east-1")
    assert e.value.code == "no-profile"


@pytest.mark.parametrize("write", [False, True])
def test_connect_falls_back_to_the_configured_region(write):
    """One connect for reads and invokes (P6 salvage section 2): `write` says what the session is for, and both
    check the region the same way, before any call."""
    user = SimpleNamespace(aws=SimpleNamespace(profile="p", region="mars-north-1", stack="gpubox"))
    with pytest.raises(GpuboxError) as e:  # the configured region is used (and checked), not "no-region"
        connect(user, region=None, deployment="d", write=write)
    assert e.value.code == "region-unsupported"
    user.aws.region = None
    with pytest.raises(GpuboxError) as e:
        connect(user, region=None, deployment="d", write=write)
    assert e.value.code == "no-region"


@pytest.mark.parametrize("write", [False, True])
def test_connect_looks_up_the_passed_profile_before_the_configured_one(write):
    """--profile (read-only commands and invoke) wins over [aws] profile, and a missing one says how to fix it."""
    with pytest.raises(GpuboxError) as e:
        connect(_user(profile="configured"), region=None, deployment=DEP, write=write, profile="passed")
    assert e.value.code == "no-profile" and "'passed'" in e.value.cause and "drop --profile" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        connect(_user(profile="configured"), region=None, deployment=DEP, write=write)
    assert e.value.code == "no-profile" and "'configured'" in e.value.cause and "consent-gated" in e.value.fix


def test_a_missing_profile_says_how_to_fix_it_for_each_kind_of_command():
    """Final review item 11: consent-gated commands refuse --profile, so a profile missing from config.toml's [aws]
    profile never tells them to pass one; a missing --profile (read-only commands only) says to check or drop it."""
    with pytest.raises(GpuboxError) as from_config:
        source_session("nosuch", "us-east-1")
    fix = from_config.value.fix
    assert from_config.value.code == "no-profile" and "gpubox config set aws.profile" in fix
    assert "consent-gated ones (deploy, stop, start, down) can't" in fix and "or pass --profile" not in fix
    with pytest.raises(GpuboxError) as from_flag:
        source_session("nosuch", "us-east-1", flag=True)
    assert "--profile" in from_flag.value.fix and "drop --profile" in from_flag.value.fix
    assert "'nosuch'" in from_flag.value.cause


BROKEN = "[profile gpubox\nregion = us-east-1\n"  # an unclosed section header: botocore can't parse the file
SYNTAX = "(each section starts with a [name] line, each setting is a key = value line), then retry"


def test_an_aws_config_file_that_does_not_parse_is_bad_aws_config_naming_the_file(gpubox_home, monkeypatch):
    """A real botocore parse of a broken ~/.aws/config: making the source session, the first step of every connect,
    stops with bad-aws-config instead of letting botocore's ConfigParseError out as an internal error. The fix names
    the file with HOME as ~; the cause carries no path (botocore's own message does)."""
    broken = gpubox_home / ".aws" / "config"
    broken.parent.mkdir()
    broken.write_text(BROKEN)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(broken))
    for profile in (None, "gpubox"):
        with pytest.raises(GpuboxError) as e:
            source_session(profile, "us-east-1")
        assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "bad-aws-config", 10)
        assert e.value.cause == "an AWS config or credentials file doesn't parse"
        assert e.value.fix == f"fix the syntax of ~/.aws/config {SYNTAX}"
        assert isinstance(e.value.__cause__, ConfigParseError)


def test_an_aws_credentials_file_that_does_not_parse_is_named_as_it_is(gpubox_home, tmp_path, monkeypatch):
    """botocore reads the shared credentials file when it makes the session too; one outside HOME is named in full."""
    creds = tmp_path / "aws-credentials"
    creds.write_text("[default\naws_access_key_id = x\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds))
    with pytest.raises(GpuboxError) as e:
        source_session("gpubox", "us-east-1", flag=True)
    assert (e.value.code, e.value.fix) == ("bad-aws-config", f"fix the syntax of {creds} {SYNTAX}")


def test_a_profile_whose_source_profile_is_missing_is_bad_aws_config(gpubox_home, monkeypatch):
    """The file parses, but the profile assumes a role from a source_profile that isn't there: botocore raises
    InvalidConfigError when the first client resolves the credentials, before any request. That's the config to fix,
    not the network."""
    config = gpubox_home / ".aws" / "config"
    config.parent.mkdir()
    config.write_text("[profile op]\nrole_arn = arn:aws:iam::123456789012:role/op\nsource_profile = nosuch\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    with pytest.raises(GpuboxError) as e:
        caller(source_session("op", "us-east-1"), "us-east-1")
    assert (e.value.cls, e.value.code) == ("preflight", "bad-aws-config")
    assert e.value.cause == (
        'sts get-caller-identity: the AWS config is invalid: The source_profile "nosuch" referenced in the profile '
        '"op" does not exist.'
    )
    assert e.value.fix == "fix the profile in ~/.aws/config, then retry"
    assert isinstance(e.value.__cause__, InvalidConfigError)


def test_a_credential_process_that_fails_is_no_credentials_not_aws_unreachable(gpubox_home, tmp_path, monkeypatch):
    """The profile's credential_process (a real child process here) exits 1, as an expired SSO helper does: botocore
    raises CredentialRetrievalError when the first client resolves its credentials, before any request. That's
    no-credentials with a fix to refresh them, not a network problem."""
    helper = tmp_path / "expired-helper.sh"
    helper.write_text("#!/bin/sh\necho 'the session expired' >&2\nexit 1\n")
    helper.chmod(0o700)
    config = tmp_path / "aws-config"
    config.write_text(f"[profile op]\ncredential_process = {helper}\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    with pytest.raises(GpuboxError) as e:
        caller(source_session("op", "us-east-1"), "us-east-1")
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "no-credentials", 10)
    assert e.value.cause.startswith(
        "sts get-caller-identity: no usable AWS credentials: Error when retrieving credentials"
    )
    assert e.value.fix == CREDENTIALS_FIX
    assert isinstance(e.value.__cause__, CredentialRetrievalError)


@pytest.mark.parametrize(
    ("kind", "strerror", "raised"),
    [
        ("missing", "No such file or directory", FileNotFoundError),
        ("not-executable", "Permission denied", PermissionError),
    ],
)
def test_a_credential_process_that_can_t_start_is_no_credentials_not_a_crash(
    gpubox_home, tmp_path, monkeypatch, kind, strerror, raised
):
    """botocore runs the profile's credential_process by Popen and lets the OSError through when it can't start one:
    not on the PATH, or a file that isn't executable. Each first call a connect makes with the source (caller, the
    stack read connect_operator makes before it, and the role assume) reports no-credentials, not an internal error
    (the kept unstartable_process path; P6's test_box_creds had the only case)."""
    helper = tmp_path / "helper.sh"
    helper.write_text("#!/bin/sh\nexit 0\n")
    helper.chmod(0o600)
    process = "gpubox-no-such-process-x" if kind == "missing" else str(helper)
    config = tmp_path / "aws-config"
    config.write_text(f"[profile op]\ncredential_process = {process}\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    calls = {
        "sts get-caller-identity": lambda s: caller(s, "us-east-1"),
        "describe stack gpubox": lambda s: read_stack(s, "gpubox", "us-east-1"),
        ROLE_STEP: lambda s: assume(s, ROLE, "us-east-1", name="gpubox-x"),
    }
    for what, call in calls.items():
        with pytest.raises(GpuboxError) as e:
            call(source_session("op", "us-east-1"))
        assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "no-credentials", 10)
        assert f"{what}: the AWS config's credential_process can't start: {strerror}" == e.value.cause
        assert e.value.fix == CREDENTIALS_FIX
        assert isinstance(e.value.__cause__, raised)


def test_an_invalid_setting_read_as_the_session_is_made_is_classified_as_before(gpubox_home, tmp_path, monkeypatch):
    """N2: source_session builds botocore's credential resolver at once (to replace its prompter), and botocore checks
    ec2_metadata_service_endpoint_mode as it does. That used to surface at the first client call as preflight
    aws-unreachable (exit 10); it still does, never as an internal error. The same holds for each botocore error the
    build can raise."""
    config = tmp_path / "aws-config"
    config.write_text("[profile op]\nec2_metadata_service_endpoint_mode = bogus\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    with pytest.raises(GpuboxError) as e:
        caller(source_session("op", "us-east-1"), "us-east-1")
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "aws-unreachable", 10)
    assert e.value.cause.startswith("read the AWS config: InvalidIMDSEndpointModeError: ")
    assert e.value.fix == "check your network, then retry"
    assert isinstance(e.value.__cause__, InvalidIMDSEndpointModeError)


def test_the_locked_botocore_has_the_prompter_source_session_replaces(gpubox_home):
    """N1: the hook replaces an attribute botocore keeps private, and assigning a name a provider doesn't have would
    quietly do nothing. Under the locked botocore the assume-role provider holds `_prompter` (getpass by default), and
    source_session swaps that very attribute for never_prompt. A botocore bump that renames it fails here first."""
    fresh = botocore.session.Session().get_component("credential_provider").get_provider("assume-role")
    assert vars(fresh)["_prompter"] is getpass.getpass
    hooked = source_session(None, "us-east-1")._session.get_component("credential_provider").get_provider("assume-role")
    assert vars(hooked)["_prompter"] is never_prompt


ROLE_PROFILES = (
    "[profile op]\nrole_arn = arn:aws:iam::123456789012:role/op\nsource_profile = keys\n"
    "[profile keys]\naws_access_key_id = gpubox-test-not-a-key\naws_secret_access_key = gpubox-test-not-a-key\n"
)


def test_a_botocore_without_that_prompter_refuses_a_profile_that_assumes_a_role(gpubox_home, tmp_path, monkeypatch):
    """N1 fails closed: on a botocore whose assume-role provider has no `_prompter` (stood for here by removing it
    from a real provider, as a rename would), gpubox can't stop the prompt, so a profile that assumes a role is
    refused, classified, before any request. A profile that doesn't assume one never reaches that provider and
    passes."""
    config = tmp_path / "aws-config"
    config.write_text(ROLE_PROFILES)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    for profile, refused in (("op", True), ("keys", False), (None, False)):
        bs = botocore.session.Session(profile=profile)
        del bs.get_component("credential_provider").get_provider("assume-role")._prompter
        if not refused:
            stop_prompts(bs)
            continue
        with pytest.raises(GpuboxError) as e:
            stop_prompts(bs)
        assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "no-credentials", 10)
        assert f"botocore {botocore.__version__}" in e.value.cause and "assumes a role" in e.value.cause
        assert e.value.fix == UNHOOKED_FIX


# botocore's own exceptions for an IAM Identity Center sign-in that has expired, built as botocore raises them: the
# token cache's token is past its expiry and can't be refreshed (no request is made; this is client-side).
SSO_EXPIRED = (
    UnauthorizedSSOTokenError(),
    SSOTokenLoadError(error_msg="Token for my-sso-session does not exist"),
    TokenRetrievalError(provider="sso", error_msg="Token has expired and refresh failed"),
)


@pytest.mark.parametrize("err", SSO_EXPIRED, ids=lambda e: type(e).__name__)
def test_an_expired_sso_sign_in_is_sso_expired_with_its_own_fix(err):
    """Task 12 step 4: for a profile that signs in through IAM Identity Center, an expired sign-in is sso-expired,
    and the fix is `aws sso login` in the person's own terminal. Any other SSO failure is still no-credentials."""
    e = aws_error(err, "sts get-caller-identity")
    assert (e.cls, e.code, e.exit_code) == ("preflight", "sso-expired", 10)
    assert e.cause == "sts get-caller-identity: the AWS sign-in (IAM Identity Center) has expired"
    assert e.fix == "run aws sso login --profile <your profile> in your own terminal"
    with pytest.raises(GpuboxError) as raised, reads("re-render the approved plan"):
        raise err
    assert raised.value.code == "sso-expired" and raised.value.__cause__ is err
    other = aws_error(SSOError(), "sts get-caller-identity")
    assert other.code == "no-credentials" and other.fix == CREDENTIALS_FIX


def test_a_session_only_a_new_one_time_code_could_renew_is_no_credentials_not_the_network():
    """botocore's RefreshWithMFAUnsupportedError (a profile with mfa_serial whose first session ran out during a long
    wait, a follow or the UI's held session): no-credentials with the one-time-code fix, as on main, never
    aws-unreachable's "check your network"."""
    err = RefreshWithMFAUnsupportedError()
    e = aws_error(err, ROLE_STEP)
    assert (e.cls, e.code, e.exit_code) == ("preflight", "no-credentials", 10)
    assert e.cause == f"{ROLE_STEP}: no usable AWS credentials: Cannot refresh credentials: MFA token required."
    assert e.fix == ONE_TIME_CODE_FIX
    # N3: with [aws] profile set (or --profile), botocore drops its environment provider, so exported credentials
    # help only once the profile is gone; the fix says so.
    assert ONE_TIME_CODE_FIX.startswith(
        "run `gpubox config set aws.profile <profile>` with a profile that asks for no code"
    )
    assert (
        "run `gpubox config unset aws.profile`, pass no --profile, and export the profile's session credentials"
        in ONE_TIME_CODE_FIX
    )
    assert "aws configure export-credentials --profile <your profile> --format env" in ONE_TIME_CODE_FIX
    with pytest.raises(GpuboxError) as raised, reads("read the endpoint"):
        raise err
    assert (raised.value.code, raised.value.fix) == ("no-credentials", ONE_TIME_CODE_FIX)


def test_a_stack_needs_every_output_and_a_ready_status():
    assert (STACK.role_arn, STACK.bucket, STACK.version) == (ROLE, OUTPUTS["BucketName"], "0.9.1-draft")
    with pytest.raises(GpuboxError) as e:  # a missing required output is incomplete
        stack_from("gpubox", _described({k: v for k, v in OUTPUTS.items() if k != "BucketName"}))
    assert e.value.code == "bootstrap-incomplete" and "without outputs ['BucketName']" in e.value.cause
    with pytest.raises(GpuboxError) as e:  # and so is a stack that isn't ready, whatever its outputs
        stack_from("gpubox", _described(OUTPUTS, "UPDATE_IN_PROGRESS"))
    assert e.value.code == "bootstrap-incomplete" and e.value.cause == "the gpubox stack is UPDATE_IN_PROGRESS"
    assert e.value.fix == "an admin re-applies it: see gpubox bootstrap print --region us-east-1"
    with pytest.raises(GpuboxError) as e:  # the fix names the region the stack was read in
        stack_from("gpubox", _described(OUTPUTS, "UPDATE_IN_PROGRESS"), "us-west-2")
    assert e.value.fix.endswith("bootstrap print --region us-west-2")


def test_an_older_stack_still_reads_but_is_too_old_for_an_apply():
    """R9: a stack older than 0.9.1-draft (0.7's one role, 0.8's agent role and MFA, and main's 0.9-draft from before
    the merge, without InvokeEndpointWithResponseStream: merge review IAM-2) still parses, so reads and invokes run on
    it; an apply refuses it with stack-too-old, naming the version (escaped) and the admin's fix. A version gpubox
    can't read is too old as well. Versions compare as numbers, a missing third part as 0."""
    for version in ("0.7-draft", "0.8-draft", "0.8", "draft", "", "x0.9", "0.9-draft", "0.9", "0.9.0-draft"):
        old = stack_from("gpubox", _described({**OUTPUTS, "BootstrapVersion": version}))
        assert old.role_arn == ROLE and too_old(old), version
    for version in ("0.9.1-draft", "0.9.1", "0.9.10", "0.10-draft", "1.0", "2.3-draft"):
        assert not too_old(stack_from("gpubox", _described({**OUTPUTS, "BootstrapVersion": version}))), version
    assert stack_too_old(stack_from("gpubox", _described(OUTPUTS)), need="0.11.0-draft").cause.endswith(
        "and an apply needs bootstrap 0.11.0-draft or later"
    )
    e = stack_too_old(stack_from("gpubox", _described({**OUTPUTS, "BootstrapVersion": "0.9-draft"})))
    assert (e.cls, e.code, e.exit_code) == ("preflight", "stack-too-old", 10)
    assert e.cause == "the gpubox stack is bootstrap 0.9-draft, and an apply needs bootstrap 0.9.1-draft or later"
    assert e.fix == "an admin updates the stack (gpubox bootstrap print --region us-east-1)"
    west = stack_from("gpubox", _described(OUTPUTS), "us-west-2")
    assert stack_too_old(west).fix == "an admin updates the stack (gpubox bootstrap print --region us-west-2)"
    hostile = stack_too_old(stack_from("gpubox", _described({**OUTPUTS, "BootstrapVersion": "0.8\x1b[2J"})))
    assert "\x1b" not in hostile.cause


def test_session_names_tie_the_apply_to_its_plan():
    """R131: the exact format, never cut. The longest valid ID gives 47 characters, under STS's 64, so a name is
    never truncated (a cut would drop the plan hash CloudTrail ties the writes to); a bad ID is refused."""
    longest = "a" * 24 + "-0a1b2c"
    assert operator_session_name(DEP, H) == "gpubox-chat-a1b2c3-01234567"
    assert operator_session_name(longest, H) == f"gpubox-{longest}-01234567"
    assert len(operator_session_name(longest, H)) == 47
    for bad in ("a" * 60 + "-0a1b2c", "Chat-a1b2c3", "chat", f"{DEP}\n"):  # M9: classified, never a ValueError
        with pytest.raises(GpuboxError) as e:
            operator_session_name(bad, H)
        assert (e.value.cls, e.value.code) == ("preflight", "bad-deployment-id") and "\n" not in e.value.cause
    for bad_hash in ("not-a-hash", H[:63], H.upper(), f"{H}\n"):
        with pytest.raises(GpuboxError) as e:
            operator_session_name(DEP, bad_hash)
        assert (e.value.cls, e.value.code) == ("preflight", "plan-changed")


def test_existence_needs_the_exact_key():
    key = "bundles/" + "a" * 64 + ".tar.gz"
    assert exact_key([{"Key": key + ".longer"}], key) is None  # a longer key under the prefix isn't this one
    assert exact_key([], key) is None
    assert exact_key([{"Key": key, "Size": 3}], key) == {"Key": key, "Size": 3}


def test_a_pinned_session_is_pinned_again_with_no_sts_call():
    """Trial 3: an invoke pinned its session twice (connect's, then the deployment's account), a GetCallerIdentity
    each. STS is asked once per session; a second pin compares, and still refuses another account or region."""
    session = boto3.Session(region_name="us-east-1")
    calls: list[str] = []
    session.events.register("provide-client-params.sts", lambda event_name, **_: calls.append(event_name))
    aws = Aws(session, ACCOUNT, "us-east-1", STACK, as_operator=True)
    with pytest.raises(GpuboxError) as e:  # unpinned: STS is asked (and, with no credentials, says so)
        pin(aws, ACCOUNT, "us-east-1")
    assert calls == ["provide-client-params.sts.GetCallerIdentity"] and not aws.pinned and e.value.code
    aws.pinned = True  # as a pin that STS answered leaves it
    pin(aws, ACCOUNT, "us-east-1")
    for account, region in (("1" * 12, "us-east-1"), (ACCOUNT, "us-west-2")):
        with pytest.raises(GpuboxError) as e:
            pin(aws, account, region)
        assert e.value.code == "identity-mismatch"
    assert len(calls) == 1


def test_blob_existence_is_one_exact_key_listing_never_a_head():
    """`describe` asks ListObjectsV2 for one key, the bundle or the weights' manifest, never HeadObject (which needs
    s3:GetObject). The call is recorded as botocore builds it; with no credentials it then stops at signing, which
    describe never reads as "not found"."""
    session = boto3.Session(region_name="us-east-1")
    calls: list[tuple[str, dict]] = []
    session.events.register(
        "provide-client-params.s3", lambda params, event_name, **_: calls.append((event_name, dict(params)))
    )
    aws = Aws(session, ACCOUNT, "us-east-1", STACK, as_operator=True)
    bundle, weights = f"bundles/{'a' * 64}.tar.gz", f"weights/o--n/{'b' * 40}/"
    for kind, key in (("bundle", bundle), ("weights", weights)):
        with pytest.raises(NoCredentialsError):
            describe(aws, kind, f"s3://{STACK.bucket}/{key}")
    want = {"Bucket": STACK.bucket, "MaxKeys": 1}
    assert calls == [
        ("provide-client-params.s3.ListObjectsV2", {**want, "Prefix": bundle}),
        ("provide-client-params.s3.ListObjectsV2", {**want, "Prefix": weights + MANIFEST}),
    ]


def test_assume_kwargs_carry_tags_and_the_session_policy():
    tags = ({"Key": "gpubox:plan", "Value": "0" * 32}, {"Key": "gpubox:via", "Value": "ui"})
    kw = assume_kwargs(ROLE, "gpubox-x-01234567", tags=tags, policy='{"Version":"2012-10-17"}')
    assert kw["Tags"] == list(tags) and kw["Policy"] == '{"Version":"2012-10-17"}' and kw["DurationSeconds"] == 3600
    assert "Tags" not in assume_kwargs(ROLE, "n") and "Policy" not in assume_kwargs(ROLE, "n")
    assert assume_kwargs(ROLE, "n", duration_s=900)["DurationSeconds"] == 900


def test_the_operator_assume_is_named_tagged_and_scoped_to_its_plan(monkeypatch):
    """Design 3.4, R131: the operator session for one approved plan is gpubox-<dep>-<hash8>, carries the plan hash
    and the approval's channel as session tags, and, with session_policy.ENABLED, the session policy for exactly this
    deployment and its approved instance type in the plan's account and region. What AssumeRole would send is
    recorded as botocore builds it."""
    plan = {
        "deployment": DEP,
        "plan_hash": H,
        "account": ACCOUNT,
        "region": "us-east-1",
        "instance_type": "ml.g6.xlarge",
    }
    approval = Approval(DEP, H, via="ui", at="2026-10-12T10:00:00Z")
    policy = session_policy.build(
        DEP, bucket=STACK.bucket, account=ACCOUNT, region="us-east-1", instance_type="ml.g6.xlarge"
    )
    assert '"sagemaker:InstanceTypes":"ml.g6.xlarge"' in policy  # the pin
    tags = [{"Key": "gpubox:plan", "Value": H[:32]}, {"Key": "gpubox:via", "Value": "ui"}]
    kw = operator_assume(STACK, plan, approval)
    assert kw == {"name": f"gpubox-{DEP}-01234567", "tags": tuple(tags), "policy": policy}
    source = boto3.Session(region_name="us-east-1")
    sent = _sends(source)
    with pytest.raises(GpuboxError) as e:
        assume(source, STACK.role_arn, "us-east-1", **kw)
    assert e.value.code == "no-credentials" and e.value.cause.startswith(f"{ROLE_STEP}: ")
    assert sent == [
        {
            "RoleArn": ROLE,
            "RoleSessionName": f"gpubox-{DEP}-01234567",
            "DurationSeconds": 3600,
            "Tags": tags,
            "Policy": policy,
        }
    ]
    via_approve = operator_assume(STACK, plan, Approval(DEP, H, via="approve", at="2026-10-12T10:00:00Z"))
    assert via_approve["tags"][1] == {"Key": "gpubox:via", "Value": "approve"}
    monkeypatch.setattr(session_policy, "ENABLED", False)
    assert operator_assume(STACK, plan, approval)["policy"] is None


def test_the_stack_reads_the_train_role_when_there_is_one():
    assert STACK.train_role_arn == ""  # a stack older than 0.11.0-draft
    train = "arn:aws:iam::123456789012:role/gpubox-train"
    assert stack_from("gpubox", _described({**OUTPUTS, "TrainRoleArn": train})).train_role_arn == train


def test_the_operator_assume_builds_the_training_variant_and_passes_a_from_run_prefix():
    plan = {
        "deployment": DEP,
        "plan_hash": H,
        "account": ACCOUNT,
        "region": "us-east-1",
        "target": "sagemaker-training",
    }
    approval = Approval(DEP, H, via="ui", at="2026-10-12T10:00:00Z")
    ours = {"bucket": STACK.bucket, "account": ACCOUNT, "region": "us-east-1"}
    assert operator_assume(STACK, plan, approval)["policy"] == session_policy.build(DEP, **ours, train=True)
    bedrock = {**plan, "target": "bedrock"}  # M2a: the profile tagged with this deployment, no SageMaker name
    assert operator_assume(STACK, bedrock, approval)["policy"] == session_policy.build(DEP, **ours, bedrock=True)
    run = f"runs/{DEP}/gpubox-{DEP}-0a1b2c3d/output/model/"
    deploy = {**plan, "target": "sagemaker", "requests": [{"request": None}, {"request": {"Run": run}}]}
    assert operator_assume(STACK, deploy, approval)["policy"] == session_policy.build(DEP, **ours, runs=run)
    assert operator_assume(STACK, {**deploy, "requests": []}, approval)["policy"] == session_policy.build(DEP, **ours)
    other = "rag-0a1b2c"  # Task 11b: only one run's output reaches the policy, never a wider prefix
    for wide in (
        "runs/",
        f"runs/{DEP}/",
        f"runs/{DEP}/gpubox-{other}-0a1b2c3d/output/model/",
        f"runs/{DEP}/gpubox-{DEP}-*/output/model/",
        f"runs/{DEP}/gpubox-{DEP}-0a1b2c3d/output/",
        run + "\n",
        ["runs/"],
    ):
        with pytest.raises(GpuboxError) as e:
            operator_assume(STACK, {**deploy, "requests": [{"request": {"Run": wide}}]}, approval)
        assert e.value.code == "plan-changed", wide


def test_the_operator_assume_lets_the_session_decrypt_with_an_s3_sources_own_keys_only():
    key = f"arn:aws:kms:us-west-2:{ACCOUNT}:key/0a1b2c3d-0000-4000-8000-000000000000"
    plan = {"deployment": DEP, "plan_hash": H, "account": ACCOUNT, "region": "us-east-1", "target": "sagemaker"}
    approval = Approval(DEP, H, via="ui", at="2026-10-12T10:00:00Z")
    ours = {"bucket": STACK.bucket, "account": ACCOUNT, "region": "us-east-1"}
    src = {"Source": "s3://my-bucket/m/", "SourceKeys": [key]}
    got = operator_assume(STACK, {**plan, "requests": [{"request": src}]}, approval)["policy"]
    assert got == session_policy.build(DEP, **ours, source="my-bucket/m/", source_keys=(key,))
    assert {"Effect": "Allow", "Action": "kms:Decrypt", "Resource": [key]} in json.loads(got)["Statement"]
    for bad in (["*"], [key.replace("0a1b", "*")], key, [f"arn:aws:kms:us-west-2:{ACCOUNT}:alias/x"]):
        with pytest.raises(GpuboxError) as e:
            operator_assume(STACK, {**plan, "requests": [{"request": {**src, "SourceKeys": bad}}]}, approval)
        assert e.value.code == "plan-changed", bad


def test_connect_operator_reads_the_stack_with_the_source_in_the_plans_region():
    """The plan's region is checked before any call, and the stack is read with the configured source profile;
    offline that read is the first call, and it can't be signed."""
    west, east = (hashed({"deployment": DEP, "account": ACCOUNT, "region": r}) for r in ("mars-north-1", "us-east-1"))
    with pytest.raises(GpuboxError) as e:
        connect_operator(_user(), west, Approval(DEP, west["plan_hash"], via="approve", at="2026-10-12T10:00:00Z"))
    assert e.value.code == "region-unsupported"
    approval = Approval(DEP, east["plan_hash"], via="approve", at="2026-10-12T10:00:00Z")
    with pytest.raises(GpuboxError) as e:
        connect_operator(_user(), east, approval)
    assert e.value.code == "no-credentials" and e.value.cause.startswith("describe stack gpubox: ")
    with pytest.raises(GpuboxError) as e:
        connect_operator(_user(profile="nosuch"), east, approval)
    assert e.value.code == "no-profile" and "consent-gated ones (deploy, stop, start, down) can't" in e.value.fix


def test_connect_operator_assumes_only_for_the_plan_its_approval_is_for():
    """Merge review M1: both callers of connect_operator (_approved, and the fresh session its apply hands on) are
    pinned by test_operator_paths, and connect_operator itself checks the binding before any call: the approval is
    for this plan (deployment and hash), and the plan's hash covers its contents. So an operator session for a plan
    nobody approved is refused, whoever asks for one."""
    plan = hashed({"deployment": DEP, "account": ACCOUNT, "region": "us-east-1"})
    other = hashed({"deployment": "other-a1b2c3", "account": ACCOUNT, "region": "us-east-1"})
    approval = Approval(DEP, plan["plan_hash"], via="approve", at="2026-10-12T10:00:00Z")
    for p, a in (
        (other, approval),  # another plan, with this one's approval
        (plan, Approval("other-a1b2c3", plan["plan_hash"], via="approve", at="2026-10-12T10:00:00Z")),
        (plan, Approval(DEP, other["plan_hash"], via="approve", at="2026-10-12T10:00:00Z")),
        ({**plan, "region": "eu-west-1"}, approval),  # contents its hash doesn't cover
        ({**plan, "requests": [{"kind": "endpoint", "name": "gpubox-x", "action": "delete"}]}, approval),
    ):
        with pytest.raises(GpuboxError) as e:
            connect_operator(_user(profile="nosuch"), p, a)
        assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "plan-changed", 10)
    with pytest.raises(GpuboxError) as e:
        connect_operator(_user(profile="nosuch"), plan, approval)
    assert e.value.code == "no-profile"  # the approved plan goes on, to the source profile


def test_connect_operator_refuses_a_malformed_plan_before_any_call():
    """M9: a plan whose ID or hash isn't one is a classified refusal (a GpuboxError, which _approved reports as the
    consent failure), before the source profile is even looked up (here it doesn't exist)."""
    approval = Approval(DEP, H, via="approve", at="2026-10-12T10:00:00Z")
    for plan, code in (
        ({"deployment": DEP, "plan_hash": "not-a-hash"}, "plan-changed"),
        ({"deployment": "Not An ID", "plan_hash": H}, "bad-deployment-id"),
    ):
        with pytest.raises(GpuboxError) as e:
            connect_operator(_user(profile="nosuch"), {**plan, "account": ACCOUNT, "region": "us-east-1"}, approval)
        assert e.value.code == code


def test_a_missing_bucket_is_not_bootstrapped():
    """M5: the stack's bucket gone (S3's NoSuchBucket, which a LIST and a GET answer) is a clear not-bootstrapped
    refusal for every blob lookup (resources.s3_object at plan time, the weights manifest at stage time), never a
    raw NoSuchBucket and never a miss that would plan a re-stage into nothing. A missing key, or a HEAD's bare 404
    (it can't tell a bucket from a key), is not that. Built as botocore raises them: no call is made."""

    def err(code: str) -> ClientError:
        return ClientError({"Error": {"Code": code, "Message": "x"}}, "ListObjectsV2")

    got = missing_bucket(err("NoSuchBucket"), "us-west-2")
    assert got is not None and (got.cls, got.code, got.exit_code) == ("preflight", "not-bootstrapped", 10)
    assert "bucket" in got.cause and "gpubox bootstrap print --region us-west-2" in got.fix
    for other in ("NoSuchKey", "404", "AccessDenied", "403"):
        assert missing_bucket(err(other), "us-west-2") is None, other


def test_a_role_session_failure_is_labelled_as_the_operator_role():
    """The UI proxy's session and an apply's are the one gpubox role's (R9), so a botocore failure making either
    says so, in its step and its fix. The AWS code stays and the message is scrubbed."""
    from gpubox.targets.sagemaker.aws import ROLE_FIX, role_error

    denied = ClientError(
        {
            "Error": {
                "Code": "AccessDenied",
                "Message": "User: arn:aws:sts::123456789012:assumed-role/dev/me is not authorized",
            }
        },
        "AssumeRole",
    )
    e = role_error(denied)
    assert (e.cls, e.code) == ("preflight", "AccessDenied") and e.cause.startswith(f"{ROLE_STEP}: ")
    assert e.fix == ROLE_FIX and "arn:" not in e.cause and ACCOUNT not in e.cause


def test_every_read_kind_raises_what_it_cant_sign_never_not_found():
    """The reads status and plan make, for each kind beyond the SageMaker ones: a call botocore can't sign (no
    credentials offline) is raised, never read as "not found", so a dead session can't look like a deployment that's
    gone. Real calls on a real session, stopped at signing."""
    from gpubox.targets.sagemaker.render import ResourceNames

    aws, n = (
        Aws(boto3.Session(region_name="us-east-1"), ACCOUNT, "us-east-1", STACK, as_operator=True),
        ResourceNames.of(DEP),
    )
    for kind, name in (
        ("scalable-target", n.resource_id),
        ("scaling-policy", n.tt_policy),
        ("alarm", n.alarm),
        ("scheduled-action", n.warm_until),  # the warm window's (Task 16): status, stop, down
        ("log-group", n.log_groups[0]),
    ):
        with pytest.raises(NoCredentialsError):
            describe(aws, kind, name)


def test_a_role_arn_names_its_account():
    from gpubox.targets.sagemaker.aws import role_account

    assert role_account("arn:aws:iam::123456789012:role/gpubox-operator") == "123456789012"
    assert role_account("arn:aws-cn:iam::123456789012:role/path/x") == "123456789012"
    assert role_account("arn:aws:sts::123456789012:assumed-role/x/y") is None and role_account("nope") is None


def test_a_denied_operator_role_assume_has_one_cause_and_the_admin_fix():
    """Trial 23: a plain assume (a read, doctor) is denied sts:AssumeRole, an apply's tagged one sts:TagSession; both
    are the one cause (DeployPrincipals) with the admin fix, and no ARN. Any other error stays aws_error's."""
    from gpubox.targets.sagemaker.aws import ROLE_DENIED, role_fix, role_refusal

    def denied(action: str) -> ClientError:
        msg = f"User: arn:aws:sts::123456789012:assumed-role/dev/me is not authorized to perform: {action}"
        return ClientError({"Error": {"Code": "AccessDenied", "Message": msg}}, "AssumeRole")

    a, b = (role_refusal(denied(x), ROLE_STEP, "us-west-2") for x in ("sts:AssumeRole", "sts:TagSession"))
    assert (
        (a.code, a.cause, a.fix)
        == (b.code, b.cause, b.fix)
        == (
            "AccessDenied",
            f"{ROLE_STEP}: {ROLE_DENIED}",
            role_fix("us-west-2"),
        )
    )
    assert "DeployPrincipals" in a.cause and "gpubox bootstrap print --region us-west-2" in a.fix
    other = ClientError({"Error": {"Code": "Throttling", "Message": "slow down"}}, "AssumeRole")
    assert role_refusal(other, ROLE_STEP, "us-east-1").cause == f"{ROLE_STEP}: slow down"


def test_the_identity_pin_names_what_mismatched_and_never_an_account_id():
    """Audit 2026-11-17: the cause named both account IDs, and a cause reaches events.ndjson and the UI, which carry
    no account ID, name or ARN (spec 6). It now says which of the two does not match."""
    import re

    from gpubox.targets.sagemaker.aws import Aws, Stack, pin

    def aws_in(account: str, region: str) -> Aws:
        stack = Stack("gpubox", "arn:aws:iam::123456789012:role/gpubox", "", "a-bucket", "0.16.0-draft")
        return Aws(boto3.Session(region_name=region), account, region, stack, True, pinned=True)

    pin(aws_in("123456789012", "us-east-1"), "123456789012", "us-east-1")  # the session the plan is for: no refusal
    for session, want in (
        (aws_in("222222222222", "us-east-1"), "account"),
        (aws_in("123456789012", "us-west-2"), "region"),
        (aws_in("222222222222", "us-west-2"), "account and region"),
    ):
        with pytest.raises(GpuboxError) as e:
            pin(session, "123456789012", "us-east-1")
        assert e.value.code == "identity-mismatch" and want in e.value.cause, e.value.cause
        assert not re.search(r"\b\d{12}\b", e.value.cause + e.value.fix), e.value.cause

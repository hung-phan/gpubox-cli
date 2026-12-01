import pytest

from gpubox.errors import EXIT, GpuboxError, NeedsApproval, UsageError, internal_error, redact


def test_exit_codes_match_the_interfaces_doc():
    assert EXIT == {
        "preflight": 10,
        "capacity": 11,
        "container": 12,
        "health": 13,
        "model-load": 14,
        "invoke": 15,
        "teardown": 16,
        "ship": 17,
    }
    assert UsageError.exit_code == 2 and NeedsApproval.exit_code == 3


def test_error_object_shape():
    e = GpuboxError("invoke", "zero-copies", "the deployment is at 0 copies", "run `gpubox start` (needs consent)")
    assert e.exit_code == 15
    assert e.to_dict() == {
        "class": "invoke",
        "code": "zero-copies",
        "cause": "the deployment is at 0 copies",
        "fix": "run `gpubox start` (needs consent)",
        "logs_tail": "",
    }


def test_unknown_class_is_a_bug():
    with pytest.raises(ValueError):
        GpuboxError("network", "x", "y")


def test_secrets_are_redacted():
    text = (
        "token hf_abcdefghijklmnopqrstuvwxyz0123456789 key AKIAABCDEFGHIJKLMNOP aws_secret_access_key=abcd1234efgh5678"
    )
    out = redact(text)
    assert "hf_abc" not in out and "AKIAABCD" not in out and "abcd1234efgh5678" not in out
    assert "aws_secret_access_key=[redacted]" in out
    assert GpuboxError("ship", "hub", text).to_dict()["cause"] == out
    assert redact("token hf_oauth_" + "Zq9" * 12) == "token [redacted]"  # R6: a browser `hf auth login` token's shape


def test_internal_error_carries_a_traceback_id_and_no_message():
    tb_id, err = internal_error(RuntimeError("secret hf_abcdefghijklmnopqrstuvwxyz0123456789"))
    assert len(tb_id) == 12 and err["class"] == "internal" and err["code"] == "internal-error"
    assert err["cause"] == "RuntimeError" and tb_id in err["fix"]


def test_a_stale_aws_profile_in_the_shell_is_named_not_gpubox_s_own_none(monkeypatch):
    """First-day read, 2026-11-23: with no aws.profile of its own, gpubox let botocore read AWS_PROFILE, and then
    reported its own value, so a stale AWS_PROFILE printed "AWS profile None not found". That names nothing the
    person can act on. The refusal now names the profile botocore looked for and where it came from."""
    from gpubox.targets.aws_session import no_profile

    monkeypatch.setenv("AWS_PROFILE", "left-over")
    said = no_profile(None)
    assert "'left-over' not found" in said.cause and "AWS_PROFILE in this shell" in said.cause
    assert "unset AWS_PROFILE" in said.fix and "gpubox config set aws.profile" in said.fix
    assert "None" not in said.cause

    # gpubox's own profile still wins, and still says where it is set
    own = no_profile("mine")
    assert "'mine' not found" in own.cause and "aws.profile in" in own.cause

    # and with neither, the refusal says that instead of naming a profile called None
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    none = no_profile(None)
    assert none.cause == "no AWS profile is set, and the default chain found none"

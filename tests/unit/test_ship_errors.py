"""The ship error mapping: boto3's transfer-manager failures and botocore errors all become class `ship` (exit 17)."""

import errno

import httpx2
import pytest
from boto3.exceptions import RetriesExceededError, S3UploadFailedError
from botocore.exceptions import ClientError, CredentialRetrievalError, EndpointConnectionError, NoCredentialsError
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError

from gpubox.ship.weights import RELOGIN_FIX, conditional_outcome, download_error, ship_error
from gpubox.targets.aws_session import CREDENTIALS_FIX
from tests.harness.helpers import hub_error


def test_s3_upload_failed_error_maps_to_ship_with_a_scrubbed_cause():
    e = S3UploadFailedError(
        "Failed to upload /tmp/x to gpubox-b-123456789012/weights/k: An error occurred "
        "(AccessDenied) when calling the PutObject operation: arn:aws:iam::123456789012:role/gpubox-op"
    )
    err = ship_error(e, "upload")
    assert (err.cls, err.exit_code, err.code) == ("ship", 17, "s3-upload")
    assert "123456789012" not in err.cause and "gpubox-b" not in err.cause and "arn:aws" not in err.cause


def test_client_error_and_botocore_error_map_to_ship():
    ce = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied for arn:aws:iam::123456789012:role/x"}}, "PutObject"
    )
    err = ship_error(ce, "upload")
    assert (err.cls, err.code) == ("ship", "AccessDenied") and "123456789012" not in err.cause
    err = ship_error(EndpointConnectionError(endpoint_url="https://s3.example.invalid"), "upload")
    assert (err.cls, err.code) == ("ship", "s3-unreachable") and "https://" not in err.cause


def test_missing_or_expired_credentials_are_no_credentials_not_s3_unreachable():
    """botocore's own credential failures, built as it raises them: not a network problem, so the fix says to refresh
    the credentials. A connection failure stays s3-unreachable (above)."""
    for e in (NoCredentialsError(), CredentialRetrievalError(provider="custom-process", error_msg="expired")):
        err = ship_error(e, "upload")
        assert (err.cls, err.exit_code, err.code) == ("ship", 17, "no-credentials")
        assert err.cause == f"upload: {e}" and err.fix == CREDENTIALS_FIX


def test_retries_exceeded_maps_to_ship():
    err = ship_error(RetriesExceededError(Exception("x")), "upload")
    assert (err.cls, err.exit_code, err.code) == ("ship", 17, "s3-upload")


def test_disk_errors_are_local_disk_not_hub():
    err = ship_error(OSError(28, "No space left on device"), "download")
    assert (err.cls, err.code) == ("ship", "local-disk") and "staging" in err.fix and "Hub" not in err.fix
    assert "TMPDIR" not in err.fix  # staging no longer uses the temp directory (weights.staging_run)


def test_hub_errors_are_hub_download_even_though_they_are_oserrors():
    resp = httpx2.Response(429, request=httpx2.Request("GET", "https://huggingface.co/x"))
    for e in (HfHubHTTPError("429 Too Many Requests", response=resp), LocalEntryNotFoundError("x")):
        err = ship_error(e, "download")
        assert (err.cls, err.code) == ("ship", "hub-download") and "staging" not in err.fix


def test_oserror_classes_by_errno():
    assert ship_error(OSError(errno.ENOSPC, "No space left on device"), "x").code == "local-disk"
    assert ship_error(OSError(errno.EDQUOT, "Disk quota exceeded"), "x").code == "local-disk"
    # round 2, M2: a read-only file system isn't out of room: a local write that failed, with the neutral fix
    assert ship_error(OSError(errno.EROFS, "Read-only file system"), "x").code == "local-file"
    err = ship_error(FileNotFoundError(errno.ENOENT, "No such file"), "x")
    assert (err.cls, err.code) == ("ship", "local-file")


@pytest.mark.parametrize(
    "code,exists,want",
    [
        ("PreconditionFailed", False, "reused"),
        ("412", False, "reused"),
        ("ConditionalRequestConflict", True, "reused"),
        ("409", True, "reused"),
        ("409", False, "raise"),
        ("AccessDenied", True, "raise"),
    ],
)
def test_conditional_outcome(code, exists, want):
    assert conditional_outcome(code, exists) == want


def test_a_login_the_hub_refuses_while_staging_is_named_and_says_plan_again(tmp_path):
    """W7: all are Hub HTTP errors, which download_error made hub-download ("retry"). A refused login won't change on
    a retry, so each is ship's gated-repo or model-not-found, whose fix sends the person back to plan, which names the
    fix. A plain 403 too, bare or wrapped by hf_hub_download (a fine-grained token without the gated-repos scope)."""
    resp = httpx2.Response(403, request=httpx2.Request("GET", "https://huggingface.co/o/n/resolve/main/x"))
    for e, code in (
        (GatedRepoError("403", response=resp), "gated-repo"),
        (RepositoryNotFoundError("401", response=resp), "model-not-found"),
        (hub_error(403), "gated-repo"),
        (hub_error(403, wrapped=True), "gated-repo"),
    ):
        err = download_error(e, tmp_path, "x", 1, repo="o/n", sha="a" * 40)
        assert (err.cls, err.exit_code, err.code, err.fix) == ("ship", 17, code, RELOGIN_FIX)
        assert (
            err.cause
            == f"download o/n@{'a' * 12}: the Hub refused this login, or the repo is gone ({type(e).__name__})"
        )
    for e in (hub_error(503), hub_error(429, wrapped=True)):  # the Hub's own trouble: still a retry
        assert download_error(e, tmp_path, "x", 1, repo="o/n", sha="a" * 40).code == "hub-download"

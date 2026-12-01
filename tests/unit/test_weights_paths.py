"""The weights cache's offline paths: a failure of no known kind, and a manifest check that never reaches S3 because the
machine has no AWS credentials (the offline guard in tests/conftest.py clears them). The client is a real boto3
client: botocore refuses to sign, so no request is sent, and the unit network guard would fail the test if one were."""

import boto3
import pytest
from botocore.exceptions import NoCredentialsError
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id

from gpubox.errors import GpuboxError
from gpubox.ship.weights import manifest_key, ship_error, stage, staged

PREFIX = "weights/org--name/" + "f" * 40 + "/"


def test_a_failure_of_no_known_kind_is_a_hub_download_ship_error():
    """snapshot_download validates the repo ID itself; its HFValidationError is a ValueError, none of the S3, Hub-HTTP
    or disk kinds, so it takes the last branch."""
    with pytest.raises(HFValidationError) as raised:
        validate_repo_id("org/name.")
    err = ship_error(raised.value, "download org/name.@0123456789ab")
    assert (err.cls, err.exit_code, err.code) == ("ship", 17, "hub-download")
    assert err.cause.startswith("download org/name.@0123456789ab: HFValidationError: Repo id must use")
    assert err.fix == "retry; the Hub may be rate limiting"


def test_the_last_branch_scrubs_the_cause_too():
    err = ship_error(RuntimeError("lost arn:aws:iam::123456789012:role/gpubox-op at https://example.invalid/x"), "up")
    assert (err.cls, err.code) == ("ship", "hub-download")
    assert err.cause == "up: RuntimeError: lost <arn> at <url>"


def test_the_manifest_key_sits_under_the_prefix():
    assert manifest_key(PREFIX) == PREFIX + "gpubox-manifest.json"


def test_a_manifest_check_without_credentials_is_a_ship_error():
    s3 = boto3.Session(region_name="us-east-1").client("s3")
    with pytest.raises(GpuboxError) as e:
        staged(s3, "gpubox-weights-unit", PREFIX)
    assert (e.value.cls, e.value.exit_code, e.value.code) == ("ship", 17, "no-credentials")
    assert e.value.cause == "check the staged weights: Unable to locate credentials"
    assert isinstance(e.value.__cause__, NoCredentialsError)


def test_stage_stops_at_the_manifest_check_before_any_download():
    """The check comes first: when it fails, stage raises its error and never asks the Hub for the files (a Hub request
    would trip the unit network guard instead)."""
    s3 = boto3.Session(region_name="us-east-1").client("s3")
    with pytest.raises(GpuboxError) as e:
        stage(s3, bucket="gpubox-weights-unit", prefix=PREFIX, repo="org/name", sha="f" * 40, files=["config.json"])
    assert (e.value.cls, e.value.code) == ("ship", "no-credentials")
    assert e.value.cause == "read the staged weights' manifest: Unable to locate credentials"  # P6: the pins come first
    assert isinstance(e.value.__cause__, NoCredentialsError)

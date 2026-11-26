import pytest

from tests.spike import sm


@pytest.mark.aws
def test_bootstrap_stacks_exist_with_outputs():
    out = sm.stack_outputs(sm.session(read_only=True))
    for k in ("RoleArn", "RuntimeRoleArn", "BucketName", "BootstrapVersion"):
        assert out.get(k), f"missing output {k}"
    assert out["BucketName"] == f"gpubox-{sm.ACCOUNT}-{sm.REGION}"
    assert out["RoleArn"] == f"arn:aws:iam::{sm.ACCOUNT}:role/gpubox"
    assert out["RuntimeRoleArn"] == f"arn:aws:iam::{sm.ACCOUNT}:role/gpubox-runtime"


@pytest.mark.aws
def test_bucket_is_private():
    s = sm.session(read_only=True)
    bucket = sm.stack_outputs(s)["BucketName"]
    pab = s.client("s3").get_public_access_block(Bucket=bucket)["PublicAccessBlockConfiguration"]
    assert all(pab.values()), pab

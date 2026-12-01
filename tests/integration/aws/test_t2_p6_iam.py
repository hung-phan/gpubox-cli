"""Test 10.2-1, operator cases only ($0): with one gpubox role (P6 salvage, R9), what stays of P6's IAM tests is the
operator's own: S3's existence check is an exact key compare under the operator's read session, and the operator
trust takes an approved apply's two session tags and no other key, none of them transitive (review S2, re-review N5).
Every probe key is under spike/<run>/, so t2.reap(run) in finally removes anything a regression let through."""

from __future__ import annotations

import pytest
from botocore.exceptions import ClientError

from gpubox.config import UserConfig
from gpubox.consent import Approval
from gpubox.targets import aws_session
from gpubox.targets.sagemaker import aws, session_policy
from gpubox.targets.sagemaker.resources import s3_object
from tests.harness.helpers import hashed
from tests.integration.aws import t2 as harness

A, REGION = harness.ACCOUNT, harness.REGION


@pytest.mark.aws
def test_existence_is_an_exact_key_compare(t2):
    run = harness.run_id("p6k")
    a, s3_admin = harness.reader(run), t2.admin.client("s3")
    bucket, key = a.stack.bucket, f"spike/{run}/b.tar.gz"
    try:
        s3_admin.put_object(Bucket=bucket, Key=key + ".longer", Body=b"x")
        assert s3_object(a.client("s3"), bucket, key) is None  # a longer key under the prefix isn't this one
        s3_admin.put_object(Bucket=bucket, Key=key, Body=b"x")
        assert (s3_object(a.client("s3"), bucket, key) or {}).get("Key") == key
    finally:
        assert t2.reap(run) == []


# Re-review N4, still open, T5's probe (not this test): whether STS counts a caller's incoming transitive session tags
# in aws:TagKeys. If it does, the trust refuses every AssumeRole (reads too) from a federated or chained session that
# carries one. T5 chains through a test role whose session carries a transitive tag (a tagged gpubox:app test role)
# into the operator role; if that is refused, T5 loosens the condition and records why. Until then, a federated user
# with transitive tags may be unable to use gpubox.
@pytest.mark.aws
def test_the_operator_trust_takes_the_plan_s_two_session_tags_and_no_other(t2):
    """Review S2, on the real trust (test_t2_aws checks the session's name and its policy in force): an approved
    apply's AssumeRole, which sends gpubox:plan and gpubox:via, passes the trust's aws:TagKeys condition, and the
    session's recorded policy digest is the one built for this plan. The same raw AssumeRole passes with the two tags
    (the control), and is refused with a third tag key, or with the two tags marked transitive (re-review N5, N6).
    Nothing is created ($0)."""
    run = harness.run_id("p6o")
    plan = hashed({"deployment": run, "region": REGION, "account": A})
    h = plan["plan_hash"]
    op = aws.connect_operator(UserConfig.load(), plan, Approval(run, h, via="approve", at="2026-10-15T10:00:00Z"))
    built = session_policy.build(run, bucket=op.stack.bucket, account=A, region=REGION)
    assert op.session_policy == aws.policy_digest(built if session_policy.ENABLED else None)
    tags = [{"Key": "gpubox:plan", "Value": h[:32]}, {"Key": "gpubox:via", "Value": "approve"}]
    sts = aws_session.source_session(UserConfig.load().aws.profile, REGION).client("sts")
    role, name = op.stack.role_arn, f"gpubox-{run}-tags"
    assert sts.assume_role(RoleArn=role, RoleSessionName=name, Tags=tags)["Credentials"]["AccessKeyId"]
    refused = {
        "a third key": {"Tags": [*tags, {"Key": "team", "Value": "x"}]},
        "transitive": {"Tags": tags, "TransitiveTagKeys": ["gpubox:plan", "gpubox:via"]},
    }
    for case, extra in refused.items():
        with pytest.raises(ClientError) as e:
            sts.assume_role(RoleArn=role, RoleSessionName=name, **extra)
        assert e.value.response["Error"]["Code"] == "AccessDenied", (case, e.value.response["Error"])

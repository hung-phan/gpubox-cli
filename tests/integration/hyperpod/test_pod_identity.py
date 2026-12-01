"""S3 mode's Pod Identity read (eks/ship.py PodIdentity.read) against real AWS answers, every refusal and reading:
a profile that isn't there, a cluster in another account, a region with no gpubox stack, a session that may not read
the stack, a cluster that isn't there, a refused connection, and a session that may not list the associations need
no cluster ($0); on the session's own cluster (make test-cluster's frame) a ServiceAccount with no association, one
whose association names another role, and a session that may list but not describe it. Where AWS must refuse, the
test asks as its own short-lived role gpubox-test-<run>-pi (tagged test-<run>, deleted at the end, and the reaper's
otherwise), whose policy allows only the reads named, under an inline session policy where it must allow fewer."""

from __future__ import annotations

import json
import secrets
import time

import boto3
import pytest
from botocore.exceptions import ClientError

from gpubox.errors import GpuboxError
from gpubox.targets.eks import render, ship as eks_ship
from tests.harness import hyperpod_frame as hf
from tests.spike import sm

pytestmark = pytest.mark.network
R, NS = hf.REGION, "gpubox-test"
DEP = f"pi-{secrets.token_hex(3)}"
SCOPED = "gpubox-pi-scoped"  # the profile the role's session gets, in the test's own credentials file
READS = ["sts:GetCallerIdentity", "cloudformation:DescribeStacks", "eks:ListPodIdentityAssociations"]


def arn(account: str = sm.ACCOUNT, region: str = R, name: str = f"gpubox-test-{DEP}") -> str:
    return f"arn:aws:eks:{region}:{account}:cluster/{name}"


def read(cluster_arn: str, profile: str | None = sm.RO_PROFILE, stack: str = sm.STACK) -> eks_ship.PodIdentity:
    return eks_ship.PodIdentity.read(
        eks_ship.ShipMode.S3, cluster_arn, profile=profile, stack=stack, namespace=NS, dep=DEP
    )


@pytest.fixture(autouse=True)
def aws_files(monkeypatch):
    """The test profiles' AWS files, as gpubox reads them (aws_session.source_session: the default chain)."""
    monkeypatch.setenv("AWS_CONFIG_FILE", str(sm.AWS_CONFIG))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(sm.AWS_CREDENTIALS))
    monkeypatch.delenv("AWS_PROFILE", raising=False)


@pytest.fixture(scope="module")
def role():
    """gpubox-test-<run>-pi: trusted by the admin role, allowed READS only; deleted at the end."""
    admin, run = sm.session(), secrets.token_hex(3)
    iam, name = admin.client("iam"), f"gpubox-test-{run}-pi"
    trust = [
        {"Effect": "Allow", "Principal": {"AWS": sm.ADMIN_ROLE_ARN}, "Action": "sts:AssumeRole"},
        {
            "Effect": "Allow",
            "Principal": {"Service": "pods.eks.amazonaws.com"},
            "Action": ["sts:AssumeRole", "sts:TagSession"],
        },
    ]
    iam.create_role(
        RoleName=name,
        AssumeRolePolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": trust}),
        Tags=[{"Key": "gpubox:app", "Value": f"test-{run}"}],
        MaxSessionDuration=3600,
    )
    try:
        allow = {"Effect": "Allow", "Action": READS, "Resource": "*"}
        iam.put_role_policy(
            RoleName=name,
            PolicyName="reads",
            PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [allow]}),
        )
        yield admin, f"arn:aws:iam::{sm.ACCOUNT}:role/{name}"
    finally:
        iam.delete_role_policy(RoleName=name, PolicyName="reads")
        iam.delete_role(RoleName=name)


@pytest.fixture
def scoped(role, tmp_path, monkeypatch):
    """as(actions): the profile SCOPED for a session of the role allowed only `actions` (all READS by default),
    in a credentials file of the test's own; new IAM roles take a few seconds to be assumable."""
    admin, role_arn = role

    def as_(actions: list[str] = READS) -> str:
        policy = json.dumps(
            {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": actions, "Resource": "*"}]}
        )
        for n in range(30):
            try:
                c = admin.client("sts").assume_role(
                    RoleArn=role_arn, RoleSessionName=f"gpubox-pi-{DEP}", DurationSeconds=900, Policy=policy
                )["Credentials"]
                break
            except ClientError:
                if n == 29:
                    raise
                time.sleep(5)
        creds = tmp_path / "credentials"
        creds.write_text(
            f"[{SCOPED}]\naws_access_key_id = {c['AccessKeyId']}\naws_secret_access_key = {c['SecretAccessKey']}\n"
            f"aws_session_token = {c['SessionToken']}\n",
            encoding="utf-8",
        )
        creds.chmod(0o600)
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds))
        return SCOPED

    return as_


def until_allowed(fn, wait_s: float = 120):
    """fn() once the role's policy took (IAM is eventually consistent): an AccessDenied before that is tried again."""
    deadline = time.time() + wait_s
    while True:
        try:
            return fn()
        except GpuboxError as e:
            if not e.code.startswith("AccessDenied") or time.time() > deadline:
                raise
            time.sleep(5)


# --- no cluster needed ---


def test_a_profile_that_isnt_there_names_s3_mode():
    with pytest.raises(GpuboxError) as e:
        read(arn(), profile="gpubox-no-such-profile")
    assert e.value.cause.startswith("S3 mode reads your AWS session: "), e.value


def test_another_accounts_cluster_and_a_region_with_no_stack_read_no_stack():
    other = read(arn(account="000000000000"))
    assert (other.account, other.stack, other.association) == (sm.ACCOUNT, None, None)
    with pytest.raises(GpuboxError, match="another account"):
        other.mode(None, arn(account="000000000000"))
    elsewhere = next(r for r in ("ca-central-1", "eu-north-1") if r != R)
    nowhere = read(arn(region=elsewhere))
    assert (nowhere.account, nowhere.stack) == (sm.ACCOUNT, None)
    with pytest.raises(GpuboxError, match="no gpubox stack"):
        nowhere.mode(None, arn(region=elsewhere))


def test_a_cluster_that_isnt_there_and_a_refused_connection_are_unreachable(monkeypatch):
    with pytest.raises(GpuboxError) as e:
        read(arn(name=f"gpubox-test-none-{DEP}"))
    assert e.value.code == "aws-unreachable" and "ResourceNotFound" in e.value.cause, e.value
    monkeypatch.setenv("AWS_ENDPOINT_URL_EKS", "http://127.0.0.1:9")  # a loopback port nothing listens on
    with pytest.raises(GpuboxError) as e:
        read(arn())
    assert e.value.code == "aws-unreachable" and "Could not connect" in e.value.cause, e.value


def test_a_session_that_may_not_read_the_stack_or_the_associations(scoped):
    profile = scoped(["sts:GetCallerIdentity"])
    with pytest.raises(GpuboxError) as e:
        read(arn(), profile=profile)
    assert e.value.code.startswith("AccessDenied"), e.value  # raised: only a stack that isn't there reads as none
    profile = scoped(READS[:2])
    pod = until_allowed(lambda: read(arn(), profile=profile))
    assert pod.account == sm.ACCOUNT and pod.stack is not None and pod.association is None  # denied: unread


# --- on the session's cluster ---


def test_on_the_cluster_no_association_another_role_and_a_denied_describe(auto_frame, role, scoped):
    admin, role_arn = role
    own = arn(name=auto_frame.name)
    assert read(own).association is False
    eks = admin.client("eks", region_name=R)
    assoc = eks.create_pod_identity_association(
        clusterName=auto_frame.name, namespace=NS, serviceAccount=render.rayservice_name(DEP), roleArn=role_arn
    )["association"]["associationId"]
    try:
        pod = read(own)
        assert pod.association == role_arn.rsplit("/", 1)[-1] and "names the role" in pod.wrong_role, pod
        profile = scoped()
        lists = boto3.Session(profile_name=profile, region_name=R).client("eks")
        for n in range(24):  # the role's policy taken: the list answers, so the describe is what's denied
            try:
                assert lists.list_pod_identity_associations(clusterName=auto_frame.name, namespace=NS)["associations"]
                break
            except ClientError:
                if n == 23:
                    raise
                time.sleep(5)
        denied = read(own, profile=profile)
        assert denied.stack is not None and denied.association is None, denied  # listed, its describe denied
    finally:
        eks.delete_pod_identity_association(clusterName=auto_frame.name, associationId=assoc)

"""Standalone reaper for gpubox test resources. Imports nothing from gpubox or tests.spike; from tests/harness/testenv.py only
how a `.env` value is read (`get`), where your AWS profiles live (`aws_config`, `aws_credentials_file`), the check
that `.env` names one that's there (`missing`), and the shared lock folder (`.integration/locks` in the main checkout).

Finds resources tagged gpubox:app=test-* in the pinned test account (by the tagging API, then by
a gpubox-<run> name sweep confirmed by tags), deletes them in the spec's teardown order, and
verifies each is gone. That includes the lineage Actions and Contexts SageMaker makes for each
endpoint and IC: they carry the endpoint's copied tags and outlive it (Task 9's T2 run), and the
ECR repositories of the own-image spikes (deployment-spec spike C): `gpubox/test-*` repos, plus
`gpubox-test-*` ones that sit deliberately outside the `gpubox/*` scope, each only when tagged
gpubox:app=test-*. A user's `gpubox/<name>` repo is never a reaper target, tagged or not.
The T2 tests' private source buckets (gpubox-test-src-<hex>) and customer-managed KMS keys (test_t2_local_weights) in
us-east-1 and us-west-2 only, each with a gpubox:app=test-* tag (and no stack or deployment tag): the bucket emptied
of every version and deleted, the key scheduled for deletion in 7 days (KMS's minimum; a key pending deletion counts as
gone).
Bedrock application inference profiles (M2a) by tag, first: nothing depends on them, and they cost nothing by
themselves. The name sweep lists APPLICATION profiles named gpubox-*, each confirmed by its test tag
(ListTagsForResource): a real deployment's profile also starts gpubox-, so a name alone never matches.

Training jobs (the fine-tuning spikes, 2026-10-12): a test-* job still running is stopped, then
deleted once terminal; its streams in the shared /aws/sagemaker/TrainingJobs log group go too, and
so does the Experiments trial component SageMaker makes for every job (`<job>-aws-training-job`,
tagged like the job): it outlives DeleteTrainingJob (S1). M1c's runs leave outputs under runs/<deployment>/ (the
session sweep takes runs/test-*; one run's reap never does, nor --prefix another run's) and data under the shared
datasets/<digest>/ (taken whole only with --include-fixtures; --verify names one no lease holds).
With --include-fixtures it also deletes the spike stack `gpubox-ft-spike` (tagged
gpubox:app=test-fixtures-ft), never the shared `gpubox` stack (that is --delete-stack). A run's own
`gpubox-test-*` stack tagged gpubox:app=test-* (the benchmark spike's roles) goes before the roles it holds.

The HyperPod tier's cluster (M4d: `gpubox cluster create --name test-<run>` makes it): one CloudFormation stack per
session, gpubox-test-<run>-<hex6>, tagged gpubox:app=test-<run> and gpubox:deployment=test-<run>-<hex6>, whose delete takes the EKS cluster, its add-ons and access entries, the SSM instance, the
endpoints, the VPC, its security group and the frame's roles; and the HyperPod cluster of the same name on it. AWS
says delete HyperPod first, then EKS, so `hyperpod-cluster` (DeleteCluster, gone when DescribeCluster says
ResourceNotFound, up to 30 min) runs first of all, and the frame `stack` goes after the SageMaker kinds and before
its leftovers' sweeps (the log groups, the ECR repositories, spike/<run>/), up to 45 min. Each DeleteStack of a frame
first deletes its EKS cluster's Pod Identity associations and its VPC's `available` network interfaces, both found
through the stack's own resources; a DELETE_FAILED stack is deleted again on the next poll. Both are the frame's only
by their exact name gpubox-<deployment> and both tags together (frame_owned): no other HyperPod cluster
in the shared account is ever matched. The pre-step is best effort: one association or interface it can't delete is
logged, and DeleteStack is still sent. The name sweep adds HyperPod's log groups
(/aws/sagemaker/Clusters/gpubox-test-<run>-<hex6>/<id>): one run's by that exact pattern; the session sweep's only when a
frame it found proves them (the cluster's id or the frame stack's name), and any other is kept, stuck, and named by
--verify; the CloudWatch add-on's (/aws/containerinsights/gpubox-test-<run>-<hex6>/<kind>, the stack's own unless
Fluent Bit made one again) by the same rules. And the S3-mode apps' roles (gpubox-eks-<deployment>), only with the tag test-<run> and the harness's TEST_ROLE marker.
With --hyperpod the stack also holds a Prometheus workspace (alias gpubox-<deployment>) and the observability role
gpubox-<deployment>-obs: a leftover workspace is an `amp-workspace`, taken after the stack only when both its tags are a
frame's; the role is the role sweep's, its managed policies detached first. A frame's GCS cache (ElastiCache Serverless,
gpubox-<deployment>, M4g) likewise: a `serverless-cache`, taken after the stack only when both its tags are a frame's.

IAM roles (the P6 trust test, 10.2-1): a `gpubox-test-*` role tagged gpubox:app=test-* (never test-fixtures*), last of
all. One the kept stack's DeployPrincipals still names is kept and reported (`stuck`), never
deleted: every later stack update would then fail on an invalid principal (`test_roles`). While the stack is mid-change
or failed, every test role is kept (`stack_hold`): an update or rollback in flight may yet name one.

--verify is the sweep `make test-aws` runs after every run, passed or failed: --all-test --apply, then exit 1, naming
each, when the run left any test-* resource (`verdict`). It refuses the flags that could reach the kept stack, its
caches, the fixtures or a live session's resources.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import re
import sys
import time
from typing import TYPE_CHECKING

import boto3
import botocore.session
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import find_dotenv, load_dotenv

from gpubox.targets.cluster import spec
from tests.harness import testenv

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# The test configuration (GPUBOX_AWS_*, .env.example) from the git-ignored `.env`; the shell's own values win. The
# reaper loads it itself: it runs as a script, outside tests/conftest.py.
load_dotenv(find_dotenv(usecwd=True), override=False)

# Every AWS test runs in the test account in `.env` (human 2026-10-11: "you can move all the test to <test-account>").
ACCOUNT, REGION, PROFILE = (
    testenv.get("GPUBOX_AWS_ACCOUNT"),
    testenv.get("GPUBOX_AWS_REGION", "us-east-1"),
    testenv.get("GPUBOX_AWS_PROFILE"),
)
NEEDS = ("GPUBOX_AWS_ACCOUNT", "GPUBOX_AWS_PROFILE")  # the account pin and the admin profile
STACK = "gpubox"
STACK_APP = "test-fixtures"  # the gpubox:app tag the harness creates the stack with (tests/spike/conftest.STACK_TAGS)
PRINCIPAL_PARAMETERS = ("DeployPrincipals",)  # the stack's trust list (comma-separated ARNs)
SPIKE_STACK, SPIKE_STACK_APP = "gpubox-ft-spike", "test-fixtures-ft"  # the fine-tuning spikes' draft IAM
TRAINING_LOG_GROUP = "/aws/sagemaker/TrainingJobs"  # shared by every training job in the account: streams only
ORDER = [
    "hyperpod-cluster",
    "inference-profile",
    "training-job",
    "trial-component",
    "scalable-target",
    "alarm",
    "inference-component",
    "endpoint",
    "endpoint-config",
    "model",
    "action",
    "context",
    "nodegroup",  # a deployment's own EFA node group, and then its launch template: the nodes bill by the hour
    "launch-template",
    "frame-bucket",  # emptied and deleted before its frame stack, whose delete would fail on a bucket with objects
    "stack",
    "auto-node",  # an EKS Auto Mode instance of a proven frame: its stack's delete normally takes it (M4e ruling 70)
    "amp-workspace",  # a frame's Prometheus workspace (M4e observability): its stack's delete normally takes it
    "serverless-cache",  # a frame's GCS cache (M4g): its stack's delete normally takes it, in a few minutes
    "nat-gateway",  # a frame's NAT gateway (the NAT network), then its Elastic IP: both bill, both go with the stack
    "elastic-ip",
    "log-group",
    "log-stream",
    "ecr-repository",
    "s3-prefix",
    "s3-object",
    "src-bucket",  # a T2 test's private source bucket, then the customer-managed key it was encrypted with
    "kms-key",
    "iam-role",
]
# test_t2_local_weights' source buckets (gpubox-test-src-<hex>, tagged gpubox:app=test-*) and customer-managed keys
# (tagged gpubox:app=test-*), in the regions the tests use: nothing outside them is looked at.
SRC_BUCKET = "gpubox-test-src-"
SRC_REGIONS = ("us-east-1", "us-west-2")
SRC_KINDS = ("src-bucket", "kms-key")
KEY_GONE = {
    "PendingDeletion",
    "PendingReplicaDeletion",
    None,
}  # KMS's minimum wait is 7 days: such a key (or none) counts as gone
LINEAGE = ("action", "context")  # SageMaker's lineage entities, tagged like the endpoint or IC they describe
TRIAL_COMPONENT_SUFFIX = "-aws-training-job"  # SageMaker's own trial component for each training job
TERMINAL = {"Completed", "Failed", "Stopped"}  # DeleteTrainingJob accepts only these
# Test repos only: inside the 0.7 PullOwnImages scope (gpubox/test-*) and the spike's foreign one outside it.
ECR_PREFIXES = ("gpubox/test-", "gpubox-test-")
# The P6 trust test's short-lived IAM role (gpubox's own roles never start so), and the S3-mode test apps' Pod Identity
# roles (gpubox-eks-<deployment>, render.eks_role's name), which also need the harness's TEST_ROLE marker; each still
# needs its test tag.
EKS_ROLE_PREFIX = "gpubox-eks-"
TEST_ROLE = (
    "gpubox:test-role",
    "pod-identity",
)  # only the harness writes it: a person's own gpubox-eks-<id> never has it
ROLE_PREFIXES = ("gpubox-test-", EKS_ROLE_PREFIX)
FRAME_PREFIX = "gpubox-test-"  # a gpubox-made test cluster (M4d): gpubox-<dep>, dep test-<run>-<hex6> (frame_owned)
# The frame's lifecycle-script bucket (HyperPod takes a SourceS3Uri only under s3://sagemaker-*): sagemaker-<frame name>
HYPERPOD_LOGS = "/aws/sagemaker/Clusters/"  # HyperPod's log groups: /aws/sagemaker/Clusters/<cluster name>/<id>
CW_LOGS = "/aws/containerinsights/"  # the CloudWatch add-on's: /aws/containerinsights/<cluster name>/<kind>
NAMED = "named by the gpubox stack's parameters"  # why a test role is kept
SETTLING = ("_IN_PROGRESS", "_FAILED")  # a stack status that may yet change what the trust lists name
THROTTLED = Config(retries={"mode": "adaptive", "max_attempts": 10})  # per-test reaps list roles and models
DIM = "sagemaker:inference-component:DesiredCopyCount"
DEADLINE_S = 900
DEADLINES = {"hyperpod-cluster": 1800, "frame-stack": 2700}  # DeleteCluster, and the frame's VPC, EKS and endpoints
# A Creating IC refuses DeleteInferenceComponent and its endpoint's delete takes it (M0 (f)). An Updating one is
# deleted in place, retried until it settles: SageMaker refuses DeleteEndpoint while it is associated (T2 2026-10-17).
# gpubox's own rule (teardown.ENDPOINT_FIRST), copied: the reaper imports nothing from gpubox (test_t2_expectations
# checks the two agree)
ENDPOINT_FIRST = ("Creating",)
# What a delete refusal means, read from the message rather than from a status snapshot, because a snapshot is what
# raced. Both cost a whole sweep on 2026-11-18, on one gliner endpoint and its IC:
#  - WAIT: the resource is already going. Re-issuing the delete can only be refused again, and the old loop spent its
#    full 15 min deadline doing exactly that, then reported a resource that was deleting correctly as left behind.
#  - TAKE_ICS: an endpoint whose inference component still holds it. reap_sequence had put the IC after the endpoint
#    because it was Creating when _stuck_ics looked (ENDPOINT_FIRST), and it had reached InService by the time the
#    endpoint's delete ran, so the endpoint was refused and neither went.
WAIT, TAKE_ICS = "wait", "take-ics"
REFUSALS = ((WAIT, "DELETE_IN_PROGRESS"), (TAKE_ICS, "inference component associated"))


def refusal(message: str) -> str:
    """What a delete refusal asks for (pure): WAIT to stop re-issuing and poll it out, TAKE_ICS to delete the
    endpoint's inference components first, "" for an ordinary retry (an endpoint still Updating, say)."""
    return next((answer for answer, text in REFUSALS if text in message), "")


LISTS = [
    (
        "inference-component",
        "list_inference_components",
        "InferenceComponents",
        "InferenceComponentName",
        "InferenceComponentArn",
    ),
    ("endpoint", "list_endpoints", "Endpoints", "EndpointName", "EndpointArn"),
    ("endpoint-config", "list_endpoint_configs", "EndpointConfigs", "EndpointConfigName", "EndpointConfigArn"),
    ("model", "list_models", "Models", "ModelName", "ModelArn"),
    ("training-job", "list_training_jobs", "TrainingJobSummaries", "TrainingJobName", "TrainingJobArn"),
]


# Your AWS config and credentials files: GPUBOX_AWS_CONFIG_FILE, else AWS_CONFIG_FILE, else ~/.aws (tests/harness/testenv.py).
AWS_CONFIG, AWS_CREDENTIALS = testenv.aws_config(), testenv.aws_credentials_file()
LEASES = "leases/"  # gpubox's per-deployment leases: leases/<blob key>/<deployment> (ship/leases.py)
SHARED = ("weights/", "bundles/", "datasets/", LEASES)  # content-addressed keys every session shares, and their leases
RUNS = "runs/"  # a training run's outputs, runs/<deployment>/ (M1c): a T2's deployment starts test-
BUSY = (
    "another test session is running (it holds {lock}), so a sweep would delete its live resources and caches; wait "
    "for it to finish, or pass --force"
)


def _session() -> boto3.Session:
    if reason := testenv.missing(NEEDS, AWS_CONFIG, AWS_CREDENTIALS):  # an unset value, or a profile that isn't there
        print(reason, file=sys.stderr)
        raise SystemExit(2)
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(AWS_CONFIG))
    bs.set_config_variable("credentials_file", str(AWS_CREDENTIALS))
    s = boto3.Session(botocore_session=bs, profile_name=PROFILE, region_name=REGION)
    acct = s.client("sts").get_caller_identity()["Account"]
    if acct != ACCOUNT:
        raise SystemExit(f"identity pin failed: {acct} != {ACCOUNT}")
    return s


def foreign_stack(described: dict) -> str | None:
    """Why the harness won't change or delete this stack (its describe_stacks entry), or None when it may: a stack
    named gpubox that doesn't carry gpubox:app=test-fixtures (STACK_APP, the tag the harness creates it with) wasn't
    made by the harness, and in a shared account it may be someone else's (the human's rule there: touch, modify or
    delete nothing you don't know). tests/spike/conftest.require_test_stack raises with it before any update."""
    tags = {t.get("Key"): t.get("Value") for t in described.get("Tags") or [] if isinstance(t, dict)}
    if tags.get("gpubox:app") == STACK_APP:
        return None
    name = described.get("StackName", STACK)
    return (
        f"the {name} stack doesn't carry gpubox:app={STACK_APP}, so the harness didn't make it and won't change "
        "or delete it: use an account whose gpubox stack is the test stack, or ask its owner"
    )


def fixture_refusal(
    include_fixtures: bool, delete_stack: bool, described: dict | None, error: str | None = None
) -> str | None:
    """Why a sweep that reaches the fixtures (--include-fixtures: the bucket's weights/, bundles/, datasets/, leases/
    and spike/) or the stack (--delete-stack) won't run, or None: the account's gpubox stack (its describe_stacks
    entry; None when there is none) isn't the harness's (foreign_stack), or it couldn't be read (`error`, fix round 4,
    R3-3), so nothing proves it is. main asks before any find or reap step (fix round 3, R2-1)."""
    if not (include_fixtures or delete_stack):
        return None
    if error is not None:
        return (
            f"couldn't read the {STACK} stack ({error}), so nothing proves the harness made it: the fixtures and "
            "the stack stay as they are"
        )
    return None if described is None else foreign_stack(described)


def foreign_bucket(bucket: str, tag_set: list[dict] | None, error: str | None = None) -> str | None:
    """Why the reaper won't list or delete anything in this bucket (its GetBucketTagging TagSet; [] when it has none),
    or None: the bucket is picked by name (gpubox-<account>-<region>), so it must carry gpubox:app=test-fixtures too.
    The stack template gives the bucket no Tags of its own; CloudFormation copies the stack's tags onto the resources
    it makes, and the harness creates the stack with gpubox:app=test-fixtures (fix round 3, R2-1). A tag read that
    failed (`error`, its code and message) proves nothing, so it refuses the bucket too, naming the error (fix round 4,
    R3-4)."""
    if error is not None:
        return (
            f"couldn't read the tags of s3://{bucket} ({error}), so nothing proves it carries "
            f"gpubox:app={STACK_APP}: the reaper lists and deletes nothing in it (the admin profile needs "
            "s3:GetBucketTagging on it)"
        )
    tags = {t.get("Key"): t.get("Value") for t in tag_set or [] if isinstance(t, dict)}
    if tags.get("gpubox:app") == STACK_APP:
        return None
    return (
        f"s3://{bucket} doesn't carry gpubox:app={STACK_APP}, so the harness didn't make it: the reaper lists and "
        "deletes nothing in it"
    )


def harness_bucket(account: str) -> str:
    """The harness's bucket in the test account: the gpubox stack's, by its name (gpubox-<account>-<region>)."""
    return f"gpubox-{account}-{REGION}"


def _bucket_refusal(s3, bucket: str) -> str | None:
    """foreign_bucket on the bucket's own tags; None for a bucket that doesn't exist (there is nothing to touch). Any
    other failed read refuses the bucket, naming the error, and never raises: one bucket the reaper can't check
    mustn't stop the sweep of the endpoints and models that bill (fix round 4, R3-4)."""
    try:
        tag_set = s3.get_bucket_tagging(Bucket=bucket).get("TagSet", [])
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "NoSuchBucket":
            return None
        if code == "NoSuchTagSet":
            return foreign_bucket(bucket, [])
        return foreign_bucket(bucket, None, f"{code}: {e.response['Error'].get('Message', '')[:200]}")
    return foreign_bucket(bucket, tag_set)


def _described_stack(s: boto3.Session) -> tuple[dict | None, str | None]:
    """The gpubox stack's describe_stacks entry (None when there is none), and the error when it couldn't be read."""
    try:
        return s.client("cloudformation").describe_stacks(StackName=STACK)["Stacks"][0], None
    except ClientError as e:
        if "does not exist" in e.response["Error"].get("Message", ""):
            return None, None
        return None, f"{e.response['Error']['Code']}: {e.response['Error'].get('Message', '')[:200]}"


def delete_stack(s: boto3.Session) -> dict:
    """Delete the gpubox stack (bucket + both roles) once the bucket is empty, and verify it's gone. Test account
    only, and only the harness's own stack (foreign_stack, fix round 2, N-2)."""
    acct = s.client("sts").get_caller_identity()["Account"]
    if acct != ACCOUNT:
        raise SystemExit(f"refusing to delete the {STACK} stack outside the test account ({acct})")
    cfn, bucket = s.client("cloudformation"), harness_bucket(acct)
    try:
        described = cfn.describe_stacks(StackName=STACK)["Stacks"][0]
    except ClientError as e:
        if "does not exist" in e.response["Error"].get("Message", ""):
            return {"stack": "absent"}
        raise
    if why := foreign_stack(described):
        raise SystemExit(f"refusing to delete {STACK}: {why}")
    try:
        if s.client("s3").list_objects_v2(Bucket=bucket, MaxKeys=1).get("KeyCount"):
            raise SystemExit(
                f"refusing to delete {STACK}: s3://{bucket} is not empty (reap with --include-fixtures first)"
            )
    except ClientError as e:
        if e.response["Error"]["Code"] != "NoSuchBucket":
            raise
    cfn.delete_stack(StackName=STACK)
    cfn.get_waiter("stack_delete_complete").wait(StackName=STACK, WaiterConfig={"Delay": 15, "MaxAttempts": 80})
    return {"stack": "deleted"}


def matches_run(name: str, run_id: str) -> bool:
    """A gpubox-<run> name (or a log group of one): gpubox-<run> itself, or gpubox-<run>-<suffix>."""
    last = name.rsplit("/", 1)[-1]
    return last == f"gpubox-{run_id}" or last.startswith(f"gpubox-{run_id}-")


# A group CloudWatch makes again after late log delivery, once its deployment is gone, was nobody's by name: the
# session sweep took a gpubox- group only while its endpoint or inference component still existed. So a group that
# returned after a `down` stayed. Two were standing on 2026-11-19, one of them since 31 October, under verifies that
# kept reporting nothing left (teardown.recheck_log_groups is the down side of this).
ORPHAN_LOG_AGE_S = 3600


def endpoint_there(s: boto3.Session, name: str) -> bool:
    """Whether the endpoint still exists (Deleting included). A describe error that isn't "not found" answers True:
    the sweep must never delete a log group because a call failed."""
    try:
        s.client("sagemaker").describe_endpoint(EndpointName=name)
    except ClientError as e:
        return "Could not find" not in str(e.response.get("Error", {}).get("Message", ""))
    return True


def ic_there(s: boto3.Session, name: str) -> bool:
    """The same for an inference component."""
    try:
        s.client("sagemaker").describe_inference_component(InferenceComponentName=name)
    except ClientError as e:
        return "Could not find" not in str(e.response.get("Error", {}).get("Message", ""))
    return True


def old_enough(created_ms: int, now_ms: int, *, age_s: float = ORPHAN_LOG_AGE_S) -> bool:
    """Whether a log group with nothing live behind it is old enough to be a finished run's (pure). A run that has
    just made its inference component can have the group listed before the component itself, and this margin is far
    longer than that gap; the caller has already asked AWS whether the deployment is there, so this only rules out
    that race."""
    return now_ms - created_ms >= age_s * 1000


def _wanted(app: str, run_id: str | None, include_fixtures: bool) -> bool:
    if not app.startswith("test-"):
        return False
    if app == "test-fixtures" or app.startswith("test-fixtures-"):  # test-fixtures-ft: the spike stack
        return include_fixtures
    return run_id is None or app == f"test-{run_id}"


def _classify(arn: str) -> tuple[str | None, str]:
    if ":sagemaker:" in arn:
        kind, _, name = arn.split(":", 5)[5].partition("/")
        if kind == "experiment-trial-component":
            return "trial-component", name
        if kind == "cluster":  # a HyperPod cluster: cluster/<id>; find keeps only a frame's (frame_items)
            return "hyperpod-cluster", arn
        known = {"training-job", "inference-component", "endpoint", "endpoint-config", "model", *LINEAGE}
        return (kind if kind in known else None), name
    if ":bedrock:" in arn and ":application-inference-profile/" in arn:
        return "inference-profile", arn
    if ":cloudwatch:" in arn and ":alarm:" in arn:
        return "alarm", arn.split(":alarm:", 1)[1]
    if ":ecr:" in arn and ":repository/" in arn:
        name = arn.split(":repository/", 1)[1]
        return ("ecr-repository" if name.startswith(ECR_PREFIXES) else None), name
    if ":aps:" in arn and ":workspace/" in arn:  # a frame's Prometheus workspace; frame_items keeps only a frame's
        return "amp-workspace", arn.split(":workspace/", 1)[1]
    if ":elasticache:" in arn and ":serverlesscache:" in arn:  # a frame's GCS cache; frame_items keeps only a frame's
        return "serverless-cache", arn.split(":serverlesscache:", 1)[1]
    if ":eks:" in arn and ":nodegroup/" in arn:  # a deployment's own EFA node group: nodegroup/<cluster>/<name>/<id>
        return "nodegroup", arn.split(":nodegroup/", 1)[1]
    if ":ec2:" in arn and ":launch-template/" in arn:  # its launch template (the EFA interfaces)
        return "launch-template", arn.split(":launch-template/", 1)[1]
    if ":ec2:" in arn and (":natgateway/" in arn or ":elastic-ip/" in arn):  # frame_items keeps only a frame's
        kind, ident = arn.split(":", 5)[5].split("/", 1)
        return ("nat-gateway" if kind == "natgateway" else "elastic-ip"), ident
    if ":cloudformation:" in arn and ":stack/" in arn:  # a run's own stack (the benchmark spike's): stack/<name>/<id>
        name = arn.split(":stack/", 1)[1].split("/", 1)[0]
        return ("stack" if name.startswith("gpubox-test-") else None), name
    return None, arn


def stream_job(stream: str) -> str:
    """The training job a stream of /aws/sagemaker/TrainingJobs belongs to: streams are `<job>/algo-<n>-<epoch>`."""
    return stream.split("/", 1)[0]


def training_streams(streams: list[str], jobs: set[str], run_id: str | None) -> list[str]:
    """The streams of the shared training log group the reaper may delete (pure): those of a training job it found by
    tag, or, for one run, of any gpubox-<run>[-suffix] job (its job may already be deleted). Never another job's."""
    return [s for s in streams if stream_job(s) in jobs or (run_id is not None and matches_run(stream_job(s), run_id))]


def spike_stack_wanted(stack: dict, include_fixtures: bool) -> bool:
    """The fine-tuning spike stack (pure): only with --include-fixtures, only by its name and its gpubox:app tag."""
    tags = {t["Key"]: t["Value"] for t in stack.get("Tags", [])}
    return (
        include_fixtures
        and stack.get("StackName") == SPIKE_STACK
        and tags.get("gpubox:app") == SPIKE_STACK_APP
        and stack.get("StackStatus") != "DELETE_COMPLETE"
    )


def tagged(mappings, run_id, include_fixtures) -> list[dict]:
    """The reapable resources among GetResources' tag mappings (pure): a kind the reaper deletes, tagged gpubox:app
    with a test app (never an untagged entity or another app's)."""
    items = []
    for r in mappings:
        tags = {t["Key"]: t["Value"] for t in r.get("Tags", [])}
        if _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
            kind, name = _classify(r["ResourceARN"])
            if kind:
                items.append(
                    {
                        "kind": kind,
                        "name": name,
                        "arn": r["ResourceARN"],
                        "app": tags["gpubox:app"],
                        "deployment": tags.get("gpubox:deployment"),
                    }
                )
    return items


def frame_owned(name: str, tags: dict) -> bool:
    """Whether a HyperPod cluster, stack or lifecycle bucket named `name` is a test run's gpubox-made cluster (pure;
    M4d): its gpubox:app tag is test-<run>, its gpubox:deployment tag exactly test-<run>-<hex6>, and the name exactly
    gpubox-<that deployment> (or sagemaker- plus it, the bucket). The name and both tags together, never one alone."""
    app, dep = tags.get("gpubox:app", ""), tags.get("gpubox:deployment") or ""
    return (
        app.startswith("test-")
        and len(app) > len("test-")
        and re.fullmatch(rf"{re.escape(app)}-[0-9a-f]{{6}}", dep) is not None
        and name in {f"gpubox-{dep}", f"sagemaker-gpubox-{dep}"}
    )


def run_prefix(run_id: str | None) -> str:
    """The name prefix of one run's gpubox-made cluster, or of every test run's (pure)."""
    return FRAME_PREFIX + (f"{run_id}-" if run_id is not None else "")


def frame_names(run_id: str | None, listed: list[str]) -> list[str]:
    """The HyperPod cluster names reap describes by name (pure; Task 7 review I1): the listed ones of the run's prefix
    (gpubox-test-<run>-), or every gpubox-test-* for the session sweep, so a cluster the tagging API doesn't list is
    found. frame_owned then proves each by its tags."""
    prefix = run_prefix(run_id)
    return [n for n in listed if n.startswith(prefix) and n != prefix]


def frame_bucket_names(run_id: str | None, listed: list[str]) -> list[str]:
    """The lifecycle buckets reap reads by name (pure): the listed sagemaker-gpubox-test-<run>-* (or every
    sagemaker-gpubox-test-* for the session sweep)."""
    prefix = "sagemaker-" + run_prefix(run_id)
    return [n for n in listed if n.startswith(prefix) and n != prefix]


def named_frame_buckets(found: list[tuple[str, dict]], run_id: str | None) -> list[dict]:
    """The read buckets (name, tags) that are a frame's lifecycle bucket (pure): the run's (or any test run's) tag,
    and the name exactly sagemaker- plus that tag's frame name (frame_owned). Never an untagged or mismatched one."""
    return [
        {
            "kind": "frame-bucket",
            "name": name,
            "arn": f"arn:aws:s3:::{name}",
            "app": app,
            "deployment": tags.get("gpubox:deployment"),
        }
        for name, tags in found
        if _wanted(app := tags.get("gpubox:app", ""), run_id, False) and frame_owned(name, tags)
    ]


def _named_frame_buckets(s, run_id: str | None) -> list[dict]:
    """named_frame_buckets on ListBuckets (the sweep only) and GetBucketTagging (reads only)."""
    s3 = s.client("s3")
    listed = [
        b["Name"]
        for page in s3.get_paginator("list_buckets").paginate(Prefix="sagemaker-" + run_prefix(run_id))
        for b in page.get("Buckets", [])
    ]
    found = []
    for name in frame_bucket_names(run_id, listed):
        try:
            tags = {t["Key"]: t["Value"] for t in s3.get_bucket_tagging(Bucket=name)["TagSet"]}
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in {"NoSuchBucket", "404", "AccessDenied", "403"}:  # gone, or another account's name
                continue
            if code != "NoSuchTagSet":
                raise
            tags = {}
        found.append((name, tags))
    return named_frame_buckets(found, run_id)


def named_frame_clusters(found: list[tuple[str, str, dict]], run_id: str | None) -> list[dict]:
    """The described clusters (name, ARN, tags) that are a frame (pure): the run's (or any test run's) tag, and the
    name exactly that tag's frame (frame_owned). Never an untagged or mismatched one."""
    return [
        {"kind": "hyperpod-cluster", "name": arn, "arn": arn, "app": app, "deployment": tags.get("gpubox:deployment")}
        for name, arn, tags in found
        if _wanted(app := tags.get("gpubox:app", ""), run_id, False) and frame_owned(name, tags)
    ]


def _named_frames(s, run_id: str | None) -> list[dict]:
    """named_frame_clusters on DescribeCluster and ListTags of frame_names (reads only)."""
    smc = s.client("sagemaker")
    listed = [
        c["ClusterName"]
        for page in smc.get_paginator("list_clusters").paginate(NameContains=run_prefix(run_id))
        for c in page["ClusterSummaries"]
    ]
    found = []
    for name in frame_names(run_id, listed):
        try:
            arn = smc.describe_cluster(ClusterName=name)["ClusterArn"]
        except ClientError as e:
            if e.response["Error"]["Code"] not in {"ResourceNotFound", "ValidationException"}:
                raise
            continue
        found.append((name, arn, {t["Key"]: t["Value"] for t in smc.list_tags(ResourceArn=arn).get("Tags", [])}))
    return named_frame_clusters(found, run_id)


FRAME_PARTS = (
    "amp-workspace",
    "serverless-cache",
    "nat-gateway",
    "elastic-ip",
)  # a frame stack's billing parts, found by tag


def frame_items(items: list[dict], cluster_names: dict[str, str | None]) -> list[dict]:
    """find's frame rule (pure): a HyperPod cluster (`cluster_names`: its DescribeCluster name by ARN, None when it is
    gone) stays only when it is its tag's frame (frame_owned); a stack that is marks `frame` (its pre-step in _delete).
    Any other HyperPod cluster in the shared account is never matched, whatever its tags."""
    out = []
    for i in items:
        name = cluster_names.get(i["arn"]) if i["kind"] == "hyperpod-cluster" else i["name"]
        tags = {"gpubox:app": i.get("app", ""), "gpubox:deployment": i.get("deployment") or ""}
        if i["kind"] in FRAME_PARTS:  # named for gpubox-<deployment>: both tags in a frame's shape
            name = f"gpubox-{tags['gpubox:deployment']}"
        frame = i["kind"] in {"hyperpod-cluster", "stack", *FRAME_PARTS} and frame_owned(name or "", tags)
        if i["kind"] in {"hyperpod-cluster", *FRAME_PARTS} and not frame:
            continue
        out.append({**i, "frame": True} if frame else i)
    return out


def deadline_of(item: dict) -> int:
    """How long reap retries one item (pure): DeleteCluster's 30 min, a frame stack's 45, DEADLINE_S for the rest."""
    if item["kind"] == "stack" and item.get("frame"):
        return DEADLINES["frame-stack"]
    return DEADLINES.get(item["kind"], DEADLINE_S)


UNPROVEN = "not proven the frame's: reap --run <run>"  # a session sweep's HyperPod log group with no frame found
AUTO_LIVE = frozenset({"pending", "running", "stopping", "stopped"})
TEST_FRAME = re.compile(r"gpubox-test-[0-9a-f]{8}-[0-9a-f]{6}")  # tests/harness/hyperpod_frame.FRAME_RE


def auto_node_items(pages: list[dict], frame_names: list[str]) -> list[dict]:
    """The live Auto Mode instances of test frames (pure; M4e ruling 70), from describe_instances pages: EKS tags each
    with its cluster's name (spec.AUTO_TAG). One whose frame the reaper proved its own (`frame_names`: exact names,
    never a prefix) is taken; one of another test frame's name is listed stuck, for --verify to name, never deleted."""
    out = []
    for page in pages:
        for r in page["Reservations"]:
            for i in r["Instances"]:
                name = next((t["Value"] for t in i.get("Tags") or [] if t["Key"] == spec.AUTO_TAG), "")
                if i["State"]["Name"] not in AUTO_LIVE or not (TEST_FRAME.fullmatch(name) or name in frame_names):
                    continue
                item = {"kind": "auto-node", "name": i["InstanceId"], "arn": i["InstanceId"]}
                out.append(item if name in frame_names else {**item, "stuck": UNPROVEN})
    return out


def auto_node_ids(pages: list[dict], frame_names: list[str]) -> list[str]:
    """The instance IDs auto_node_items takes (pure)."""
    return [i["name"] for i in auto_node_items(pages, frame_names) if "stuck" not in i]


def auto_nodes(ec2, run_id: str | None, frame_names: list[str]) -> list[dict]:
    """auto_node_items over the instances tagged with a test frame's name (the run's prefix, read only)."""
    pages = list(
        spec.instance_pages(ec2, Filters=[{"Name": f"tag:{spec.AUTO_TAG}", "Values": [run_prefix(run_id) + "*"]}])
    )
    return auto_node_items(pages, frame_names)


FOREIGN_EKS = re.compile(r"foreign-eks-(?P<run>[0-9a-f]{8})")  # tests/harness/foreign_eks.py's stack and EKS cluster
FOREIGN_EKS_TAG = ("test:harness", "foreign-eks")  # its stack tag; test:run holds the run


def foreign_eks_stacks(stacks: list[dict], run_id: str | None, kept: set[str]) -> list[dict]:
    """The foreign EKS clusters' stacks the reaper takes (pure; 2026-11-17), from describe_stacks: named exactly
    foreign-eks-<run>, tagged test:harness=foreign-eks and test:run=<that run>, not deleted. One run's (--run): that
    run's, always. The sweep's: every such stack but a `kept` run's (the cluster the harness keeps up on purpose,
    deleted by its own `delete`). Each is a frame stack: its delete runs the frame pre-step and its Auto Mode nodes
    are taken by name (auto_node_items)."""
    out = []
    for st in stacks:
        tags = {t["Key"]: t["Value"] for t in st.get("Tags", [])}
        m = FOREIGN_EKS.fullmatch(st["StackName"])
        if (
            m is None
            or tags.get(FOREIGN_EKS_TAG[0]) != FOREIGN_EKS_TAG[1]
            or tags.get("test:run") != m["run"]
            or st.get("StackStatus") == "DELETE_COMPLETE"
        ):
            continue
        if m["run"] == run_id or (run_id is None and m["run"] not in kept):
            out.append({"kind": "stack", "name": st["StackName"], "arn": st["StackId"], "frame": True})
    return out


def _foreign_eks_stacks(s, run_id: str | None) -> list[dict]:
    """foreign_eks_stacks on ListStacks and DescribeStacks (reads only); the kept run is the harness's state file."""
    cfn = s.client("cloudformation")
    names = [
        st["StackName"]
        for page in cfn.get_paginator("list_stacks").paginate()
        for st in page["StackSummaries"]
        if st["StackStatus"] != "DELETE_COMPLETE" and FOREIGN_EKS.fullmatch(st["StackName"])
    ]
    stacks = []
    for n in names:
        try:
            stacks += cfn.describe_stacks(StackName=n)["Stacks"]
        except ClientError as e:
            if "does not exist" not in e.response["Error"].get("Message", ""):
                raise
    kept = foreign_eks_kept()
    if run_id is None and (up := [n for n in names if n.removeprefix("foreign-eks-") in kept]):
        print(f"reap: kept {', '.join(up)} (the foreign EKS cluster: make foreign-eks-delete)", file=sys.stderr)
    return foreign_eks_stacks(stacks, run_id, kept)


def foreign_eks_kept() -> set[str]:
    """The run of the foreign EKS cluster the harness keeps up: its state file's (tests/harness/foreign_eks.py)."""
    try:
        return {json.loads((testenv.local_dir() / "foreign-eks" / "state.json").read_text(encoding="utf-8"))["run"]}
    except (OSError, ValueError, KeyError):
        return set()


def hyperpod_log_groups(
    names: list[str], run_id: str | None, proven: set[str] | frozenset[str] = frozenset(), prefix: str = HYPERPOD_LOGS
) -> tuple[list[str], list[str]]:
    """The HyperPod log groups (/aws/sagemaker/Clusters/<name>/<id>) the reaper may delete, and those it may not (pure).
    One run's: <name> exactly gpubox-test-<run>-<hex6> (the run ID is the harness's own token). The session sweep's: a
    gpubox-test-* group only when `proven` (frame_proof) holds its <id> or its <name>; any other such group is
    unproven (kept, stuck, named by --verify). Never another cluster's. `prefix` CW_LOGS: the CloudWatch add-on's
    groups (/aws/containerinsights/<name>/<kind>), by the same rules."""
    segs = [(n, *n.removeprefix(prefix).partition("/")[::2]) for n in names if n.startswith(prefix)]
    if run_id is not None:
        one = re.compile(rf"{re.escape(run_prefix(run_id))}[0-9a-f]{{6}}")
        return [n for n, name, _ in segs if one.fullmatch(name)], []
    ours = [(n, name, gid) for n, name, gid in segs if name.startswith(FRAME_PREFIX) and name != FRAME_PREFIX]
    take = [n for n, name, gid in ours if name in proven or gid in proven]
    return take, [n for n, _, _ in ours if n not in take]


def frame_proof(items: list[dict]) -> set[str]:
    """What proves a HyperPod log group the frame's (pure): the ids (ARN suffix) of the clusters frame_items kept and
    the names of the stacks it marked frame."""
    return {
        i["arn"].rsplit("/", 1)[-1] if i["kind"] == "hyperpod-cluster" else i["name"] for i in items if i.get("frame")
    }


def marked_deployments() -> set[str]:
    """The deployment IDs tests' gpubox made (testenv.deployments_dir, T2.cli): a dead EKS test deployment has no
    tagged resource left, so only its mark proves its leases and bundles/eks/<id>/ copies are a test's."""
    return {p.name for p in testenv.deployments_dir().iterdir()}


def lease_owned(key: str, run_id: str | None, deployments: set[str]) -> bool:
    """Whether the reaper may take one lease (pure): a lease of a deployment it reaps (the run's own, or one it found
    by its test tags), or a fake `test-*` lease a test wrote for a made-up holder. A live non-test deployment's lease
    is never taken (only --include-fixtures sweeps leases/ whole)."""
    holder = key.rsplit("/", 1)[-1]
    if run_id is not None:
        return holder == run_id or holder.startswith(f"test-{run_id}-")
    return holder in deployments or holder.startswith("test-")


def ecr_repos(repos, run_id, include_fixtures) -> list[dict]:
    """The reapable repositories among {name, arn, tags} records (pure): a test-prefixed name and a test app tag."""
    items = []
    for r in repos:
        tags = {t["Key"]: t["Value"] for t in r.get("tags", [])}
        if r["name"].startswith(ECR_PREFIXES) and _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
            items.append({"kind": "ecr-repository", "name": r["name"], "arn": r["arn"]})
    return items


def _ecr_sweep(s, run_id, include_fixtures) -> list[dict]:
    ecr, repos = s.client("ecr"), []
    for page in ecr.get_paginator("describe_repositories").paginate():
        for r in page["repositories"]:
            if r["repositoryName"].startswith(ECR_PREFIXES):
                tags = ecr.list_tags_for_resource(resourceArn=r["repositoryArn"]).get("tags", [])
                repos.append({"name": r["repositoryName"], "arn": r["repositoryArn"], "tags": tags})
    return ecr_repos(repos, run_id, include_fixtures)


def made_role(name: str, tags: dict[str, str], deployments: set[str]) -> bool:
    """Whether a gpubox-eks-<id> role is one a test deployment's deploy made (pure; pod_role, 2026-11-16): named for
    its gpubox:deployment tag exactly, and that ID marked by a test's gpubox (marked_deployments). EKS test apps carry
    no test tag, so the mark proves it, never the name or the tag alone."""
    dep = tags.get("gpubox:deployment", "")
    return dep in deployments and name == f"{EKS_ROLE_PREFIX}{dep}"[:64]


def test_roles(
    roles: list[dict],
    tags: dict[str, dict[str, str]],
    named: set[str],
    run_id: str | None,
    deployments: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """The gpubox-test-* IAM roles a run left (pure): (reapable, kept). Tagged gpubox:app=test-*, never test-fixtures*.
    A role the kept stack's parameters still name (`named`: their ARNs) is kept, and reported: an update would then
    fail on an invalid principal. The session sweep (no `run_id`) also takes the roles a marked test deployment's
    deploy made (made_role, `deployments`)."""
    take, keep = [], []
    for r in roles:
        if not r["RoleName"].startswith(ROLE_PREFIXES):
            continue
        t = tags.get(r["RoleName"], {})
        if run_id is None and made_role(r["RoleName"], t, deployments or set()):
            take.append({"kind": "iam-role", "name": r["RoleName"], "arn": r["Arn"]})
            continue
        if not _wanted(t.get("gpubox:app", ""), run_id, include_fixtures=False):
            continue
        if r["RoleName"].startswith(EKS_ROLE_PREFIX) and t.get(TEST_ROLE[0]) != TEST_ROLE[1]:
            continue  # an S3-mode app's role only with the harness's marker as well as its run's tag
        item = {"kind": "iam-role", "name": r["RoleName"], "arn": r["Arn"]}
        (keep if r["Arn"] in named else take).append(item)
    return take, keep


def stack_hold(status: str | None, params: dict[str, str]) -> tuple[set[str], str | None]:
    """What the kept stack holds test roles by (pure): the ARNs its DeployPrincipals names, each
    stripped (CloudFormation trims a CommaDelimitedList's items), and, while its status ends in _IN_PROGRESS or
    _FAILED, why every test role stays: an update or rollback in flight may yet name one, and a deleted one would
    wedge it on an invalid principal. No stack (`status` None) holds none."""
    named = {a.strip() for k in PRINCIPAL_PARAMETERS for a in params.get(k, "").split(",") if a.strip()}
    busy = f"the gpubox stack is {status}" if status is not None and status.endswith(SETTLING) else None
    return named, busy


def role_items(
    roles: list[dict],
    tags: dict[str, dict[str, str]],
    status: str | None,
    params: dict[str, str],
    run_id: str | None,
    deployments: set[str] | None = None,
) -> list[dict]:
    """The reaper's items for the test roles (pure): `test_roles` against what the stack holds (`stack_hold`); a kept
    one is `stuck`, with why, so `reap` never deletes it and the verify names it."""
    named, busy = stack_hold(status, params)
    take, keep = test_roles(roles, tags, named, run_id, deployments)
    if busy is not None:
        return [{**i, "stuck": busy} for i in take + keep]
    return take + [{**i, "stuck": NAMED} for i in keep]


def _stack_state(s) -> tuple[str | None, dict[str, str]]:
    """The kept gpubox stack's status and parameters, read together; (None, {}) when there's no stack. One it couldn't
    read raises: no test role is deleted on a guess at what the stack names."""
    stack, error = _described_stack(s)
    if error is not None:
        raise RuntimeError(f"couldn't read the {STACK} stack: {error}")
    if stack is None:
        return None, {}
    return stack["StackStatus"], {p["ParameterKey"]: p["ParameterValue"] for p in stack.get("Parameters", [])}


def _role_sweep(s, run_id) -> list[dict]:
    iam = s.client("iam", config=THROTTLED)
    roles = [r for page in iam.get_paginator("list_roles").paginate() for r in page["Roles"]]
    tags = {
        r["RoleName"]: {t["Key"]: t["Value"] for t in iam.list_role_tags(RoleName=r["RoleName"])["Tags"]}
        for r in roles
        if r["RoleName"].startswith(ROLE_PREFIXES)
    }
    if not tags:  # no test role at all: no stack read
        return []
    return role_items(roles, tags, *_stack_state(s), run_id, marked_deployments())


def _by_tags(s, run_id, include_fixtures) -> list[dict]:
    tagging = s.client("resourcegroupstaggingapi")
    pages = tagging.get_paginator("get_resources").paginate(TagFilters=[{"Key": "gpubox:app"}])
    return [i for page in pages for i in tagged(page["ResourceTagMappingList"], run_id, include_fixtures)]


def profile_wanted(name: str, tags: dict, run_id: str | None, include_fixtures: bool) -> bool:
    """Whether the name sweep may take one application inference profile (pure): named gpubox-<run> (or gpubox-), and
    tagged gpubox:app=test-*. Never the name alone: a real deployment's profile starts gpubox- too."""
    return name.startswith(f"gpubox-{run_id}" if run_id else "gpubox-") and _wanted(
        tags.get("gpubox:app", ""), run_id, include_fixtures
    )


def _by_name(s, run_id, include_fixtures) -> list[dict]:
    smc, cw = s.client("sagemaker", config=THROTTLED), s.client("cloudwatch")
    needle = f"gpubox-{run_id}" if run_id else "gpubox-"
    items = []
    for kind, op, key, name_key, arn_key in LISTS:
        for page in smc.get_paginator(op).paginate(NameContains=needle):
            for r in page[key]:
                if not r[name_key].startswith(needle):
                    continue
                tags = {t["Key"]: t["Value"] for t in smc.list_tags(ResourceArn=r[arn_key]).get("Tags", [])}
                if _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
                    items.append(
                        {
                            "kind": kind,
                            "name": r[name_key],
                            "arn": r[arn_key],
                            "deployment": tags.get("gpubox:deployment"),
                        }
                    )
    for page in cw.get_paginator("describe_alarms").paginate(AlarmNamePrefix=needle):
        for a in page["MetricAlarms"]:
            tags = {t["Key"]: t["Value"] for t in cw.list_tags_for_resource(ResourceARN=a["AlarmArn"])["Tags"]}
            if _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
                items.append({"kind": "alarm", "name": a["AlarmName"], "arn": a["AlarmArn"]})
    bedrock = s.client("bedrock")
    for page in bedrock.get_paginator("list_inference_profiles").paginate(typeEquals="APPLICATION"):
        for p in page["inferenceProfileSummaries"]:
            if not p["inferenceProfileName"].startswith(needle):  # only gpubox's names have their tags read
                continue
            try:
                listed = bedrock.list_tags_for_resource(resourceARN=p["inferenceProfileArn"])["tags"]
            except ClientError as e:  # one unreadable profile is skipped (never taken), not the whole sweep's end
                print(
                    f"reap: skipped profile {p['inferenceProfileName']}: {e.response['Error']['Code']}", file=sys.stderr
                )
                continue
            tags = {t["key"]: t["value"] for t in listed}
            if profile_wanted(p["inferenceProfileName"], tags, run_id, include_fixtures):
                items.append(
                    {
                        "kind": "inference-profile",
                        "name": p["inferenceProfileArn"],
                        "arn": p["inferenceProfileArn"],
                        "deployment": tags.get("gpubox:deployment"),
                    }
                )
    return items + _ecr_sweep(s, run_id, include_fixtures)


def source_wanted(kind: str, name: str, tags: dict, region: str, run_id: str | None, include_fixtures: bool) -> bool:
    """Whether the sweep may take one test source bucket or key (pure): in a region the tests use, tagged
    gpubox:app=test-*, and a bucket also named gpubox-test-src-*. One that belongs to a stack or a deployment (an aws:
    tag, a gpubox:deployment tag) is a frame's, never this."""
    return (
        region in SRC_REGIONS
        and not any(k.startswith("aws:") or k == "gpubox:deployment" for k in tags)
        and (kind != "src-bucket" or name.startswith(SRC_BUCKET))
        and _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures)
    )


def source_refusal(item: dict) -> str | None:
    """Why _delete won't touch this source bucket or key (pure): source_wanted's checks again, on the found item."""
    if item["kind"] in SRC_KINDS and not source_wanted(
        item["kind"], item["name"], {"gpubox:app": item.get("app", "")}, item.get("region", ""), None, False
    ):
        return f"refusing to delete {item['name']}: not a test source in {' or '.join(SRC_REGIONS)}"
    return None


def _source_sweep(s, run_id: str | None, include_fixtures: bool) -> list[dict]:
    """The test source buckets (listed by name prefix and region, then their tags read) and customer-managed keys (the
    tagging API, then DescribeKey) in SRC_REGIONS. A key already pending deletion is not listed: it is as good as gone."""
    items = []
    for region in SRC_REGIONS:
        s3 = s.client("s3", region_name=region)
        for page in s3.get_paginator("list_buckets").paginate(Prefix=SRC_BUCKET, BucketRegion=region):
            for b in page["Buckets"]:
                try:
                    tagged_as = s3.get_bucket_tagging(Bucket=b["Name"])["TagSet"]
                except ClientError as e:  # untagged is never taken; one unreadable bucket doesn't end the sweep
                    if e.response["Error"]["Code"] not in {"NoSuchTagSet", "NoSuchBucket"}:
                        print(f"reap: skipped bucket {b['Name']}: {e.response['Error']['Code']}", file=sys.stderr)
                    continue
                tags = {t["Key"]: t["Value"] for t in tagged_as}
                if source_wanted("src-bucket", b["Name"], tags, region, run_id, include_fixtures):
                    arn = f"arn:aws:s3:::{b['Name']}"
                    items.append(
                        {
                            "kind": "src-bucket",
                            "name": b["Name"],
                            "arn": arn,
                            "region": region,
                            "app": tags["gpubox:app"],
                        }
                    )
        kms = s.client("kms", region_name=region)
        pages = s.client("resourcegroupstaggingapi", region_name=region).get_paginator("get_resources")
        for page in pages.paginate(TagFilters=[{"Key": "gpubox:app"}], ResourceTypeFilters=["kms:key"]):
            for r in page["ResourceTagMappingList"]:
                tags = {t["Key"]: t["Value"] for t in r["Tags"]}
                if not source_wanted("kms-key", r["ResourceARN"], tags, region, run_id, include_fixtures):
                    continue
                if _key_state(kms, r["ResourceARN"]) not in KEY_GONE:
                    items.append(
                        {
                            "kind": "kms-key",
                            "name": r["ResourceARN"],
                            "arn": r["ResourceARN"],
                            "region": region,
                            "app": tags["gpubox:app"],
                        }
                    )
    return items


def _key_state(kms, key: str) -> str | None:
    """A key's KeyState, None when it no longer exists."""
    try:
        return kms.describe_key(KeyId=key)["KeyMetadata"]["KeyState"]
    except ClientError as e:
        if e.response["Error"]["Code"] == "NotFoundException":
            return None
        raise


def bucket_sweep(
    refused: str | None, run_id: str | None, include_fixtures: bool, s3_prefixes: tuple[str, ...]
) -> tuple[list[str], bool]:
    """find's S3 decision (pure, fix round 4, R3-3): the bucket prefixes it lists, and whether it lists the leases
    one by one (lease_owned). A bucket the reaper refused (`refused`, _bucket_refusal: untagged, or its tags couldn't
    be read) gets neither. Otherwise: one run's spike/<run>/, or spike/ and every test run's outputs (runs/test-) for
    the session sweep, with weights/, bundles/, datasets/ and leases/ whole when the session sweep includes the fixtures
    (then no lease is listed one by one), and the run's own extra prefixes. An empty run id would make spike/ whole one
    run's, so it's refused (R3-5)."""
    if run_id is not None and not run_id.strip():
        raise ValueError("an empty run id would sweep spike/ whole: name the run")
    if refused:
        return [], False
    whole = include_fixtures and run_id is None
    fixtures = SHARED if whole else ()
    # a spike's leases live under leases/spike/<run>/ (test_t2_leases), outside its spike/<run>/
    own = (
        [f"spike/{run_id}/", f"{LEASES}spike/{run_id}/"]
        if run_id is not None
        else ["spike/", f"{LEASES}spike/", f"{RUNS}test-"]
    )
    return [*own, *fixtures, *s3_prefixes], not whole


def find(
    s: boto3.Session, run_id: str | None, include_fixtures: bool = False, s3_prefixes: tuple[str, ...] = ()
) -> list[dict]:
    """`s3_prefixes`: extra bucket prefixes a run wrote (gpubox's content-addressed bundles/ and weights/ keys). The
    bucket's objects are found only when its own tags prove it is the harness's (_bucket_refusal, fix round 3, R2-1;
    bucket_sweep, fix round 4, R3-3): otherwise nothing in it is listed, and the refusal goes to stderr. A tag read
    that failed refuses the bucket only: the rest of the sweep goes on (R3-4)."""
    bucket = harness_bucket(s.client("sts").get_caller_identity()["Account"])
    s3 = s.client("s3")
    refused = _bucket_refusal(s3, bucket)
    prefixes, leases = bucket_sweep(refused, run_id, include_fixtures, s3_prefixes)
    marked = marked_deployments() if run_id is None else set()  # the session sweep's: deployments tests made
    if prefixes:  # each marked EKS deployment's own copies and jobs, never shared (bundles/eks/<id>/, jobs/<id>/)
        prefixes += [p for d in sorted(marked) for p in (f"bundles/eks/{d}/", f"jobs/{d}/")]
    if refused:
        print(f"reap: {refused}", file=sys.stderr)
    items = _by_tags(s, run_id, include_fixtures) + _by_name(s, run_id, include_fixtures) + _named_frames(s, run_id)
    items += _named_frame_buckets(s, run_id) + _source_sweep(s, run_id, include_fixtures)
    items = frame_items(items, _cluster_names(s, items))
    items += auto_nodes(s.client("ec2"), run_id, [i["name"] for i in items if i["kind"] == "stack" and i.get("frame")])
    if foreign := _foreign_eks_stacks(s, run_id):  # their Auto Mode nodes by exact name, as a frame's
        items += foreign
        pages = spec.instance_pages(
            s.client("ec2"), Filters=[{"Name": f"tag:{spec.AUTO_TAG}", "Values": [i["name"] for i in foreign]}]
        )
        items += auto_node_items(list(pages), [i["name"] for i in foreign])
    names = {i["name"] for i in items if i["kind"] in {"inference-component", "endpoint"}}

    def ours(name: str) -> bool:
        return name in names or (run_id is not None and matches_run(name, run_id))

    aas = s.client("application-autoscaling")
    for page in aas.get_paginator("describe_scalable_targets").paginate(ServiceNamespace="sagemaker"):
        for t in page["ScalableTargets"]:
            rid = t["ResourceId"]
            if rid.startswith("inference-component/") and ours(rid.split("/", 1)[1]):
                items.append({"kind": "scalable-target", "name": rid, "arn": t.get("ScalableTargetARN", rid)})
    logs = s.client("logs")
    now_ms = int(time.time() * 1000)
    for prefix, live in (
        ("/aws/sagemaker/Endpoints/gpubox-", endpoint_there),
        ("/aws/sagemaker/InferenceComponents/gpubox-", ic_there),
    ):
        for page in logs.get_paginator("describe_log_groups").paginate(logGroupNamePrefix=prefix):
            for g in page["logGroups"]:
                name = g["logGroupName"].rsplit("/", 1)[1]
                # Its deployment's, or -- in a session sweep only -- a finished run's that nothing live owns. AWS
                # answers whether the deployment is there, rather than this sweep's own list: a gpubox deployment in
                # this account that no test made is live and keeps its logs (old_enough covers the listing race).
                if ours(name) or (run_id is None and old_enough(g["creationTime"], now_ms) and not live(s, name)):
                    items.append({"kind": "log-group", "name": g["logGroupName"], "arn": g["arn"]})
    proof = frame_proof(items)
    for base in (HYPERPOD_LOGS, CW_LOGS):  # a frame's stack takes its CloudWatch groups; Fluent Bit may remake one
        hp_groups = {
            g["logGroupName"]: g["arn"]
            for page in logs.get_paginator("describe_log_groups").paginate(logGroupNamePrefix=base + run_prefix(run_id))
            for g in page["logGroups"]
        }
        take, unproven = hyperpod_log_groups(list(hp_groups), run_id, proof, prefix=base)
        items += [{"kind": "log-group", "name": n, "arn": hp_groups[n]} for n in take]
        items += [{"kind": "log-group", "name": n, "arn": hp_groups[n], "stuck": UNPROVEN} for n in unproven]
    items += _role_sweep(s, run_id)
    jobs = {i["name"] for i in items if i["kind"] == "training-job"}
    smc = s.client("sagemaker")
    for job in sorted(jobs):  # the tagging API can lag a fresh trial component: derive its name from the job too
        tc = job + TRIAL_COMPONENT_SUFFIX
        try:
            arn = smc.describe_trial_component(TrialComponentName=tc)["TrialComponentArn"]
        except ClientError as e:
            if e.response["Error"]["Code"] != "ResourceNotFound":
                raise
            continue
        tags = {t["Key"]: t["Value"] for t in smc.list_tags(ResourceArn=arn).get("Tags", [])}
        if _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
            items.append({"kind": "trial-component", "name": tc, "arn": arn})
    streams: list[str] = []
    try:
        pages = logs.get_paginator("describe_log_streams").paginate(
            logGroupName=TRAINING_LOG_GROUP, logStreamNamePrefix=f"gpubox-{run_id}" if run_id else "gpubox-"
        )
        streams = [st["logStreamName"] for page in pages for st in page["logStreams"]]
    except ClientError as e:
        if e.response["Error"]["Code"] != "ResourceNotFoundException":  # no training job ever logged here
            raise
    for st in training_streams(streams, jobs, run_id):
        items.append({"kind": "log-stream", "name": f"{TRAINING_LOG_GROUP}:{st}", "arn": st})
    if include_fixtures:
        try:
            stack = s.client("cloudformation").describe_stacks(StackName=SPIKE_STACK)["Stacks"][0]
            if spike_stack_wanted(stack, include_fixtures):
                items.append({"kind": "stack", "name": SPIKE_STACK, "arn": stack["StackId"]})
        except ClientError as e:
            if "does not exist" not in e.response["Error"].get("Message", ""):
                raise
    # gpubox's content-addressed bundles/ keys carry no run ID, so the session sweep takes them whole, and its leases.
    try:
        for prefix in prefixes:
            if s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1).get("KeyCount"):
                items.append(
                    {"kind": "s3-prefix", "name": f"s3://{bucket}/{prefix}", "arn": f"arn:aws:s3:::{bucket}/{prefix}"}
                )
        if leases:
            deployments = {i["deployment"] for i in items if i.get("deployment")} | marked
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=LEASES):
                for o in page.get("Contents", []):
                    if lease_owned(o["Key"], run_id, deployments):
                        items.append(
                            {
                                "kind": "s3-object",
                                "name": f"s3://{bucket}/{o['Key']}",
                                "arn": f"arn:aws:s3:::{bucket}/{o['Key']}",
                            }
                        )
    except ClientError as e:
        if e.response["Error"]["Code"] != "NoSuchBucket":
            raise
    unique = {(i["kind"], i["name"]): i for i in items}
    return sorted(unique.values(), key=lambda i: ORDER.index(i["kind"]))


def _cluster_names(s, items: list[dict]) -> dict[str, str | None]:
    """Each tagged HyperPod cluster's name (DescribeCluster, read only), None when it is gone: frame_items' input."""
    smc, out = s.client("sagemaker"), {}
    for i in items:
        if i["kind"] != "hyperpod-cluster":
            continue
        try:
            out[i["arn"]] = smc.describe_cluster(ClusterName=i["arn"])["ClusterName"]
        except ClientError as e:
            if e.response["Error"]["Code"] != "ResourceNotFound":
                raise
            out[i["arn"]] = None
    return out


def frame_prestep(resources, associations, enis, delete, groups) -> list[str]:
    """spec.stack_prestep, each error also printed (the product's, M4d Task 7)."""
    errors = spec.stack_prestep(resources, associations, enis, delete, groups)
    for e in errors:
        print(f"reap: {e}", file=sys.stderr)
    return errors


frame_vpc_enis = spec.available_enis


def _frame_prestep(s: boto3.Session, stack: str) -> list[str]:
    """frame_prestep on the stack's own resources, through EKS and EC2."""
    eks, ec2 = s.client("eks"), s.client("ec2")

    def associations(cluster: str) -> list[str]:
        pages = eks.get_paginator("list_pod_identity_associations").paginate(clusterName=cluster)
        return spec.own_associations([a for page in pages for a in page["associations"]])

    def enis(filters: list[dict]) -> list[dict]:
        return ec2.describe_network_interfaces(Filters=filters)["NetworkInterfaces"]

    def delete(kind: str, owner: str, ident: str) -> None:
        if kind == "pod-identity-association":
            eks.delete_pod_identity_association(clusterName=owner, associationId=ident)
        elif kind == "security-group":
            ec2.delete_security_group(GroupId=ident)
        else:
            ec2.delete_network_interface(NetworkInterfaceId=ident)

    def groups(filters: list[dict]) -> list[dict]:
        return ec2.describe_security_groups(Filters=filters)["SecurityGroups"]

    res = s.client("cloudformation").describe_stack_resources(StackName=stack)["StackResources"]
    return frame_prestep(res, associations, enis, delete, groups)


class BucketRefused(Exception):  # noqa: N818  a refusal, not an error: reap marks the item stuck and goes on
    """_delete won't delete an S3 item: its bucket isn't proven the harness's (delete_refusal)."""


def s3_bucket(item: dict) -> str | None:
    """The bucket an s3-prefix or s3-object item lives in (pure); None for every other kind."""
    if item["kind"] not in {"s3-prefix", "s3-object"}:
        return None
    return item["name"][5:].split("/", 1)[0]


def delete_refusal(item: dict, refused: str | None) -> str | None:
    """_delete's decision (pure, fix round 4, R3-3): why it won't delete this item, given its bucket's
    _bucket_refusal (untagged, or its tags couldn't be read), or None. Never an object in a bucket the harness didn't
    make (R2-1); an item outside S3 is never the bucket check's."""
    if s3_bucket(item) is None or not refused:
        return None
    return f"refusing to delete {item['name']}: {refused}"


def _delete(s: boto3.Session, item: dict) -> None:
    k, n = item["kind"], item["name"]
    # the bucket's own tags, read again right before any delete in it (R2-1); a refusal stops only this item (R3-4)
    bucket = s3_bucket(item)
    if why := delete_refusal(item, None if bucket is None else _bucket_refusal(s.client("s3"), bucket)):
        raise BucketRefused(why)
    if why := source_refusal(item):
        raise BucketRefused(why)
    smc = s.client("sagemaker")
    if k == "inference-profile":
        s.client("bedrock").delete_inference_profile(inferenceProfileIdentifier=item["arn"])
    elif k == "training-job":  # stop a running job, then delete it once it's terminal (Stopping is retried next poll)
        d = smc.describe_training_job(TrainingJobName=n)
        status, pool = d["TrainingJobStatus"], (d.get("WarmPoolStatus") or {}).get("Status")
        if status == "InProgress":
            smc.stop_training_job(TrainingJobName=n)
        elif status in TERMINAL and pool in {"Available", "InUse"}:  # a kept warm pool blocks the delete: end it
            smc.update_training_job(TrainingJobName=n, ResourceConfig={"KeepAlivePeriodInSeconds": 0})
        elif status in TERMINAL:
            smc.delete_training_job(TrainingJobName=n)
    elif k == "trial-component":  # detach it from any trial (its own links only), then delete it
        for page in smc.get_paginator("list_trials").paginate(TrialComponentName=n):
            for tr in page["TrialSummaries"]:
                smc.disassociate_trial_component(TrialComponentName=n, TrialName=tr["TrialName"])
        smc.delete_trial_component(TrialComponentName=n)
    elif k == "log-stream":
        group, stream = n.split(":", 1)
        s.client("logs").delete_log_stream(logGroupName=group, logStreamName=stream)
    elif k == "frame-bucket":  # the frame's lifecycle bucket (no versioning): its objects, then the bucket
        s3 = s.client("s3")
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=n):
            if keys := [{"Key": o["Key"]} for o in page.get("Contents", [])]:
                s3.delete_objects(Bucket=n, Delete={"Objects": keys})
        s3.delete_bucket(Bucket=n)
    elif k == "src-bucket":  # every version and delete marker, then the bucket
        s3 = s.client("s3", region_name=item["region"])
        for page in s3.get_paginator("list_object_versions").paginate(Bucket=n):
            if keys := [{"Key": o["Key"], "VersionId": o["VersionId"]} for o in page.get("Versions", [])]:
                s3.delete_objects(Bucket=n, Delete={"Objects": keys, "Quiet": True})
            if marks := [{"Key": o["Key"], "VersionId": o["VersionId"]} for o in page.get("DeleteMarkers", [])]:
                s3.delete_objects(Bucket=n, Delete={"Objects": marks, "Quiet": True})
        s3.delete_bucket(Bucket=n)
    elif k == "kms-key":  # KMS's shortest wait; _gone counts a key pending deletion as gone
        kms = s.client("kms", region_name=item["region"])
        if _key_state(kms, n) not in KEY_GONE:
            kms.schedule_key_deletion(KeyId=n, PendingWindowInDays=7)
    elif k == "hyperpod-cluster":  # a ConflictException while it is Deleting is retried by reap's loop
        # the frame's task governance allocations first: AWS deletes a cluster's compute quotas before the cluster
        for page in smc.get_paginator("list_compute_quotas").paginate(ClusterArn=item["arn"]):
            for q in page["ComputeQuotaSummaries"]:
                if q["Status"] not in {"Deleting", "Deleted"}:
                    smc.delete_compute_quota(ComputeQuotaId=q["ComputeQuotaId"])
        smc.delete_cluster(ClusterName=item["arn"])
    elif k == "stack":  # a DELETE_FAILED stack is deleted again on the next poll
        try:
            if item.get("frame") and (errors := _frame_prestep(s, n)):
                item["delete_error"] = "; ".join(errors)
        finally:  # whatever the pre-step met: the frame's VPC, endpoints and EKS control plane bill until it goes
            s.client("cloudformation").delete_stack(StackName=n)
    elif k == "scalable-target":
        aas = s.client("application-autoscaling")
        for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=n)["ScalingPolicies"]:
            aas.delete_scaling_policy(
                PolicyName=p["PolicyName"],
                ServiceNamespace="sagemaker",
                ResourceId=n,
                ScalableDimension=p["ScalableDimension"],
            )
        for a in aas.describe_scheduled_actions(ServiceNamespace="sagemaker", ResourceId=n)["ScheduledActions"]:
            aas.delete_scheduled_action(
                ServiceNamespace="sagemaker",
                ScheduledActionName=a["ScheduledActionName"],
                ResourceId=n,
                ScalableDimension=a["ScalableDimension"],
            )
        aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=n, ScalableDimension=DIM)
    elif k == "alarm":
        s.client("cloudwatch").delete_alarms(AlarmNames=[n])
    elif k == "inference-component":
        smc.delete_inference_component(InferenceComponentName=n)
    elif k == "endpoint":
        smc.delete_endpoint(EndpointName=n)
    elif k == "endpoint-config":
        smc.delete_endpoint_config(EndpointConfigName=n)
    elif k == "model":
        smc.delete_model(ModelName=n)
    elif k in LINEAGE:
        _delete_lineage(smc, k, n, item["arn"])
    elif k == "log-group":
        s.client("logs").delete_log_group(logGroupName=n)
    elif k == "ecr-repository":
        s.client("ecr").delete_repository(repositoryName=n, force=True)
    elif k == "amp-workspace":  # after its frame stack's delete (ORDER): normally gone with it already
        s.client("amp").delete_workspace(workspaceId=n)
    elif k == "serverless-cache":  # after its frame stack's delete (ORDER): normally gone with it already
        s.client("elasticache").delete_serverless_cache(ServerlessCacheName=n)
    elif k == "auto-node":  # after its frame stack's delete (ORDER): normally gone with it already
        s.client("ec2").terminate_instances(InstanceIds=[n])
    elif k == "nodegroup":  # its EC2 instances go with it (gpubox down's own rule, efa_pool)
        cluster, group = n.split("/")[:2]
        s.client("eks").delete_nodegroup(clusterName=cluster, nodegroupName=group)
    elif k == "launch-template":  # after its node group (ORDER): one in use is refused, and retried
        s.client("ec2").delete_launch_template(LaunchTemplateId=n)
    elif k == "nat-gateway":  # after its frame stack's delete (ORDER): normally gone with it already
        s.client("ec2").delete_nat_gateway(NatGatewayId=n)
    elif k == "elastic-ip":  # after its NAT gateway: an IP still associated is refused, and retried
        s.client("ec2").release_address(AllocationId=n)
    elif k == "s3-prefix":
        bucket, prefix = n[5:].split("/", 1)
        s3 = s.client("s3")
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": keys, "Quiet": True})
    elif k == "s3-object":
        bucket, key = n[5:].split("/", 1)
        s.client("s3").delete_object(Bucket=bucket, Key=key)
    elif k == "iam-role":  # its inline and managed policies first: DeleteRole refuses a role that still has one
        iam = s.client("iam")
        for page in iam.get_paginator("list_role_policies").paginate(RoleName=n):
            for policy in page["PolicyNames"]:
                iam.delete_role_policy(RoleName=n, PolicyName=policy)
        for page in iam.get_paginator("list_attached_role_policies").paginate(RoleName=n):
            for attached in page["AttachedPolicies"]:  # a frame's roles (the observability one's two AWS policies)
                iam.detach_role_policy(RoleName=n, PolicyArn=attached["PolicyArn"])
        iam.delete_role(RoleName=n)


def _delete_lineage(smc, kind: str, name: str, arn: str) -> None:
    """Delete one lineage entity. If AWS refuses because associations still link it, those links (this entity's own
    edges, never another entity) go first, then the entity."""

    def delete() -> None:
        if kind == "action":
            smc.delete_action(ActionName=name)
        else:
            smc.delete_context(ContextName=name)

    try:
        delete()
        return
    except ClientError as e:
        if e.response["Error"]["Code"] == "ResourceNotFound":
            return
    for side in ("SourceArn", "DestinationArn"):
        for page in smc.get_paginator("list_associations").paginate(**{side: arn}):
            for a in page["AssociationSummaries"]:
                smc.delete_association(SourceArn=a["SourceArn"], DestinationArn=a["DestinationArn"])
    delete()


def _gone(s: boto3.Session, item: dict) -> bool:
    k, n = item["kind"], item["name"]
    smc = s.client("sagemaker")
    if k == "inference-profile":
        try:
            s.client("bedrock").get_inference_profile(inferenceProfileIdentifier=item["arn"])
            return False
        except ClientError as e:
            if e.response["Error"]["Code"] == "ResourceNotFoundException":
                return True
            raise
    if k == "frame-bucket":
        try:
            s.client("s3").head_bucket(Bucket=n)
            return False
        except ClientError as e:
            if e.response["Error"]["Code"] in {"404", "NoSuchBucket"}:
                return True
            raise
    if k == "src-bucket":
        try:
            s.client("s3", region_name=item["region"]).head_bucket(Bucket=n)
            return False
        except ClientError as e:
            if e.response["Error"]["Code"] in {"404", "NoSuchBucket"}:
                return True
            raise
    if k == "kms-key":
        return _key_state(s.client("kms", region_name=item["region"]), n) in KEY_GONE
    if k == "hyperpod-cluster":
        try:
            smc.describe_cluster(ClusterName=item["arn"])
            return False
        except ClientError as e:
            if e.response["Error"]["Code"] == "ResourceNotFound":
                return True
            raise
    if k == "alarm":
        return not s.client("cloudwatch").describe_alarms(AlarmNames=[n])["MetricAlarms"]
    if k == "scalable-target":
        return not s.client("application-autoscaling").describe_scalable_targets(
            ServiceNamespace="sagemaker", ResourceIds=[n]
        )["ScalableTargets"]
    if k == "log-group":
        groups = s.client("logs").describe_log_groups(logGroupNamePrefix=n)["logGroups"]
        return not any(g["logGroupName"] == n for g in groups)
    if k == "s3-prefix":
        bucket, prefix = n[5:].split("/", 1)
        return not s.client("s3").list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1).get("KeyCount")
    if k == "s3-object":
        bucket, key = n[5:].split("/", 1)
        return not any(
            o["Key"] == key for o in s.client("s3").list_objects_v2(Bucket=bucket, Prefix=key).get("Contents", [])
        )
    if k == "training-job":
        try:
            smc.describe_training_job(TrainingJobName=n)
            return False
        except ClientError as e:
            return "not found" in e.response["Error"].get("Message", "").lower()
    if k == "trial-component":
        try:
            smc.describe_trial_component(TrialComponentName=n)
            return False
        except ClientError as e:
            return e.response["Error"]["Code"] == "ResourceNotFound"
    if k == "log-stream":
        group, stream = n.split(":", 1)
        try:
            found = s.client("logs").describe_log_streams(logGroupName=group, logStreamNamePrefix=stream)["logStreams"]
        except ClientError as e:
            return e.response["Error"]["Code"] == "ResourceNotFoundException"
        return not any(st["logStreamName"] == stream for st in found)
    if k == "stack":
        try:
            stacks = s.client("cloudformation").describe_stacks(StackName=n)["Stacks"]
        except ClientError as e:
            return "does not exist" in e.response["Error"].get("Message", "")
        return all(st["StackStatus"] == "DELETE_COMPLETE" for st in stacks)
    if k == "amp-workspace":
        try:
            s.client("amp").describe_workspace(workspaceId=n)
            return False
        except ClientError as e:
            return e.response["Error"]["Code"] == "ResourceNotFoundException"
    if k == "serverless-cache":
        try:
            found = s.client("elasticache").describe_serverless_caches(ServerlessCacheName=n)["ServerlessCaches"]
        except ClientError as e:
            return e.response["Error"]["Code"] == "ServerlessCacheNotFoundFault"
        return not found
    if k == "nodegroup":
        cluster, group = n.split("/")[:2]
        try:
            s.client("eks").describe_nodegroup(clusterName=cluster, nodegroupName=group)
            return False
        except ClientError as e:
            return e.response["Error"]["Code"] == "ResourceNotFoundException"
    if k == "launch-template":
        try:
            return not s.client("ec2").describe_launch_templates(LaunchTemplateIds=[n])["LaunchTemplates"]
        except ClientError as e:
            return "NotFound" in e.response["Error"]["Code"]
    if k == "nat-gateway":
        try:
            found = s.client("ec2").describe_nat_gateways(NatGatewayIds=[n])["NatGateways"]
        except ClientError as e:
            return e.response["Error"]["Code"] == "NatGatewayNotFound"
        return all(g["State"] in {"deleted", "failed"} for g in found)  # a deleted one stays listed an hour
    if k == "elastic-ip":
        try:
            return not s.client("ec2").describe_addresses(AllocationIds=[n])["Addresses"]
        except ClientError as e:
            return e.response["Error"]["Code"] == "InvalidAllocationID.NotFound"
    if k == "auto-node":
        try:
            found = [
                i for r in s.client("ec2").describe_instances(InstanceIds=[n])["Reservations"] for i in r["Instances"]
            ]
        except ClientError as e:
            return e.response["Error"]["Code"] == "InvalidInstanceID.NotFound"
        return not any(i["State"]["Name"] in AUTO_LIVE for i in found)
    if k == "ecr-repository":
        try:
            s.client("ecr").describe_repositories(repositoryNames=[n])
            return False
        except ClientError as e:
            return e.response["Error"]["Code"] == "RepositoryNotFoundException"
    if k == "iam-role":
        try:
            s.client("iam").get_role(RoleName=n)
            return False
        except ClientError as e:
            return e.response["Error"]["Code"] == "NoSuchEntity"
    if k in LINEAGE:
        try:
            if k == "action":
                smc.describe_action(ActionName=n)
            else:
                smc.describe_context(ContextName=n)
            return False
        except ClientError as e:
            return e.response["Error"]["Code"] == "ResourceNotFound"
    describe = {
        "inference-component": ("describe_inference_component", "InferenceComponentName"),
        "endpoint": ("describe_endpoint", "EndpointName"),
        "endpoint-config": ("describe_endpoint_config", "EndpointConfigName"),
        "model": ("describe_model", "ModelName"),
    }[k]
    try:
        getattr(smc, describe[0])(**{describe[1]: n})
        return False
    except ClientError as e:
        return "Could not find" in e.response["Error"].get("Message", "")


def reap_sequence(items: list[dict], stuck: set[str]) -> list[dict]:
    """The order the reap deletes `items` in (pure): ORDER's, except that an inference component named in `stuck`
    (Creating: it refuses DeleteInferenceComponent, M0 (f)) goes right after the last endpoint,
    whose delete takes it, as gpubox down's stuck-IC rule does (teardown.ic_step). With no endpoint to take
    it, it stays where it is."""
    held = [i for i in items if i["kind"] == "inference-component" and i["name"] in stuck]
    ends = [n for n, i in enumerate(items) if i["kind"] == "endpoint"]
    if not held or not ends:
        return list(items)
    out = [i for i in items if i not in held]
    at = max(n for n, i in enumerate(out) if i["kind"] == "endpoint") + 1
    return out[:at] + held + out[at:]


def _stuck_ics(s: boto3.Session, items: list[dict]) -> set[str]:
    """The inference components in `items` that go with their endpoint (ENDPOINT_FIRST: Creating)."""
    smc, out = s.client("sagemaker"), set()
    for i in items:
        if i["kind"] != "inference-component":
            continue
        try:
            status = smc.describe_inference_component(InferenceComponentName=i["name"])["InferenceComponentStatus"]
        except ClientError:
            continue  # gone, or unreadable: tried in its place, as before
        if status in ENDPOINT_FIRST:
            out.add(i["name"])
    return out


def ics_of(items: list[dict], endpoint: dict) -> list[dict]:
    """The inference components in `items` that belong to `endpoint` (pure): the same deployment, which is how the
    tagging index names both. An IC holds its endpoint's delete, so these go first when the endpoint says so."""
    return [
        i for i in items if i["kind"] == "inference-component" and i.get("deployment") == endpoint.get("deployment")
    ]


def _take_ics(s: boto3.Session, items: list[dict], endpoint: dict) -> None:
    """Delete the inference components holding `endpoint`, once, so its own retry can get through. Each stays in
    `items`, so the sweep still checks it is gone and still reports it if it isn't."""
    for ic in ics_of(items, endpoint):
        with contextlib.suppress(ClientError):  # already going, or already gone: the endpoint's retry will tell
            _delete(s, ic)


def reap(s: boto3.Session, items: list[dict], apply: bool) -> list[dict]:
    """Delete each item and check it's gone; returns what is still there. Each item is marked `present`: whether it
    was still there when the reap came to it. The tagging index lists a resource for a while after its delete. A
    `stuck` item (a test role the stack still names, or an S3 item in a bucket _delete refused) is never deleted, so
    it stays in the answer, and the reap goes on with the rest (fix round 4, R3-4). An inference component that is
    Creating waits for its endpoint's delete, which takes it (reap_sequence), rather than spend its
    deadline on refusals (test_t2_apply_paths[ray], 2026-10-15)."""
    if not apply:
        return items
    for item in reap_sequence(items, _stuck_ics(s, items)):
        item["present"] = not _gone(s, item)
        if not item["present"] or item.get("stuck"):
            continue
        t0 = time.time()
        going = False  # its delete is already under way: poll it out instead of re-issuing (refusal WAIT)
        while time.time() - t0 < deadline_of(item) and not _gone(s, item):
            try:
                if not going:
                    _delete(s, item)
            except BucketRefused as e:  # never retried: its bucket isn't proven the harness's
                item["stuck"] = str(e)
                print(f"reap: {e}", file=sys.stderr)
                break
            except ClientError as e:  # e.g. endpoint still Updating; retried next poll
                message = e.response["Error"].get("Message", "")
                asks = refusal(message)
                if asks == WAIT:  # it IS being deleted: not an error to report, and nothing to re-send
                    going = True
                else:
                    item["delete_error"] = f"{e.response['Error']['Code']}: {message[:200]}"
                    if asks == TAKE_ICS:
                        _take_ics(s, items, item)
            if _gone(s, item):  # most deletes are done at once (models, alarms, lineage): no 15 s wait each
                break
            time.sleep(15)
    return [i for i in items if not _gone(s, i)]


@contextlib.contextmanager
def run_lock(locks, run: str):
    """One run's reap at a time (pre-run review item 11): the watchdog's and Frame.down's never delete at once; the
    second waits for the first, then finds what is left (nothing, once the first has finished)."""
    with (locks / f"reap-{run}.lock").open("a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def sweep_locks(force: bool):
    """Before a sweep: take stack-setup.lock (as aws_stack does for its create, update and last-one-out check), then
    probe stack-users.lock with LOCK_EX|LOCK_NB, exactly as aws_stack's last session out does. A live session holds it
    shared, so the sweep refuses unless --force. Both stay held for the sweep (the returned files hold the flocks).
    The lock folder is the one every test session uses (tests/harness/testenv.py locks_dir, which follows GPUBOX_TEST_LOCAL)."""
    locks = testenv.locks_dir()
    setup = (locks / "stack-setup.lock").open("w", encoding="utf-8")
    fcntl.flock(setup, fcntl.LOCK_EX)
    users = (locks / "stack-users.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(users, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if not force:
            users.close()
            setup.close()
            raise SystemExit(BUSY.format(lock=locks / "stack-users.lock")) from None
        print("warning: --force: sweeping while another test session runs", file=sys.stderr)
    return setup, users


def _why(item: dict) -> str:
    """Why a found item is still there: the delete's error, or why it was kept (pure)."""
    return item.get("delete_error") or item.get("stuck") or ""


def verdict(found: list[dict], left: list[dict], bucket_refused: str | None = None) -> tuple[int, str]:
    """The verify sweep's exit code and its message (pure). Anything a test run left fails it, loudly, by kind and name:
    each was a billable or stray resource some test's own teardown and the last session's sweep missed. Two kinds of
    find don't: one already gone when the sweep came to it (`present` False: the tagging index lists a resource for a
    while after its delete), and SageMaker's lineage Actions and Contexts, which outlive `down` by design, so the sweep
    only removes them. What is still there after the sweep (`left`) fails it whatever its kind. A bucket the reaper
    refused (`bucket_refused`, foreign_bucket) wasn't looked in, so that fails it too (fix round 3, R2-1)."""
    there = [i for i in found if i.get("present", True)]
    leaked = [i for i in there if i["kind"] not in LINEAGE]
    refused = [f"VERIFY FAILED: the bucket wasn't checked for test objects: {bucket_refused}"] if bucket_refused else []
    if not leaked and not left:
        if refused:  # the rest of the sweep still ran (fix round 4, R3-4)
            return 1, refused[0]
        notes = [f"{len(there)} lineage entities removed"] if there else []  # all of `there` is lineage here
        if gone := len(found) - len(there):
            notes.append(f"{gone} already deleted, listed late by the tagging index")
        return 0, "verify: no test-* resources left" + (f" ({'; '.join(notes)})" if notes else "")
    head = f"VERIFY FAILED: the test run left {len(leaked)} test-* resource(s); the sweep deleted what it could:"
    lines = [*refused, head]
    lines += [f"  {i['kind']} {i['name']}" for i in leaked]
    if left:
        lines.append(f"STILL THERE after the sweep ({len(left)}): delete these by hand (reap --all-test --apply):")
        lines += [f"  {i['kind']} {i['name']}" + (f" ({why})" if (why := _why(i)) else "") for i in left]
    return 1, "\n".join(lines)


MODELS = "bundles/models/"  # gpubox's one S3 prefix per Ray model (src/gpubox/ship/model_dir.py)
# and a training run's data (src/gpubox/ship/dataset.py), and an EKS deployment's own copies (bundles/eks/<id>/, its
# leases under leases/bundles/eks/<id>/<digest>/): blobs --verify names
UNLEASED = (MODELS, "datasets/", "bundles/eks/")


def unleased_models(prefixes: Iterable[str], lease_keys: Iterable[str]) -> list[str]:
    """Each `bundles/models/<digest>/` prefix with no key under `leases/bundles/models/<digest>/` (pure, in order):
    a model prefix nobody holds, a second copy of the weights that only a sweep of the fixtures removes."""
    held = list(lease_keys)
    return [p for p in prefixes if not any(k.startswith(f"{LEASES}{p}") for k in held)]


def prefixes_at(children: Callable[[str], list[str]], root: str) -> list[str]:
    """The leased prefixes under `root` (`children` lists one level): bundles/eks/<id>/<digest>/, a level below the
    others' <digest>/, so each copy of a deployment is checked against its own lease (final review M9)."""
    found = children(root)
    return [d for p in found for d in children(p)] if root == "bundles/eks/" else found


def model_prefixes_left(s3, bucket: str) -> list[str]:
    """The bucket's model and dataset prefixes no lease holds (read only): `main --verify` names them, never deletes
    them (another session's pending plan may reuse one)."""

    def children(prefix: str) -> list[str]:
        return [
            c["Prefix"]
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix, Delimiter="/")
            for c in page.get("CommonPrefixes", [])
        ]

    out = []
    for root in UNLEASED:
        found = prefixes_at(children, root)
        keys = [
            o["Key"]
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{LEASES}{root}")
            for o in page.get("Contents", [])
        ]
        out += unleased_models(found, keys)
    return out


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--all-test", action="store_true")
    g.add_argument(
        "--verify",
        action="store_true",
        help="after a test run: sweep every test-* resource (as --all-test --apply), and fail if the run left any",
    )
    ap.add_argument("--include-fixtures", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--prefix", action="append", default=[], help="an extra bucket prefix the run wrote")
    ap.add_argument("--delete-stack", action="store_true", help="with --apply: then delete the gpubox stack")
    ap.add_argument("--force", action="store_true", help="with --apply: sweep even while another test session runs")
    a = ap.parse_args(argv)
    if a.run is not None and not a.run.strip():  # `--run "$RUN"` with RUN unset would be spike/ whole (R3-5)
        ap.error("--run needs a run id: an empty one would sweep every session's spike/ objects")
    if a.verify:
        # The kept stack, its caches and fixtures, and a live session's resources are never the verify's to delete.
        flags = {
            "--include-fixtures": a.include_fixtures,
            "--delete-stack": a.delete_stack,
            "--force": a.force,
            "--prefix": a.prefix,
        }
        if refused := [flag for flag, given in flags.items() if given]:
            ap.error(
                f"--verify takes no {', '.join(refused)}: it never deletes fixtures, the stack or a live session's"
            )
        a.all_test = a.apply = True
    for p in a.prefix:  # one run's reap takes no lock: never the whole bucket, nor the keys parallel sessions share
        own = a.run is not None and p.startswith(
            (f"spike/{a.run}/", f"weights/test-{a.run}/", f"bundles/test-{a.run}/", f"{RUNS}{a.run}/")
        )
        if not own and any(w.startswith(p) or p.startswith(w) for w in (*SHARED, "spike/", RUNS)):  # every run's
            ap.error(
                f"--prefix {p!r} would sweep the whole bucket, a shared, content-addressed key under "
                f"{', '.join(SHARED)} that other sessions hold (only --all-test --include-fixtures --apply sweeps "
                f"those), or another run's keys under spike/ or {RUNS} (--all-test --apply sweeps every test "
                "run's)"
            )
    return a


VERIFY_BUSY = (
    "VERIFY NOT RUN: another test session is running (it holds {lock}), so a sweep now would delete its live "
    "resources. Its last session out sweeps what it leaves; run `python -m tests.reaper.reap --verify` once it ends."
)


def sweep_needs_lock(run_id: str | None, apply: bool, include_fixtures: bool, delete_stack: bool) -> bool:
    """Whether main takes the session lock (sweep_locks) first (pure): every apply without a run id (--all-test,
    --verify: its S3 sweep is spike/ whole, every session's; an empty run id counts as none, fix round 4, R3-5), or
    with the fixtures or the stack. One run's own reap (--run <id> --apply) needs none; a listing deletes nothing."""
    return apply and (not run_id or include_fixtures or delete_stack)


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    if a.verify and (reason := testenv.missing(NEEDS, AWS_CONFIG, AWS_CREDENTIALS)):
        print(f"verify: skipped, no test account to check ({reason})", file=sys.stderr)  # no test could have run
        return 0
    sweep = sweep_needs_lock(a.run, a.apply, a.include_fixtures, a.delete_stack)
    try:
        held = sweep_locks(a.force) if sweep else ()  # noqa: F841  the flocks live as long as these files
    except SystemExit:
        if a.verify:
            raise SystemExit(VERIFY_BUSY.format(lock=testenv.locks_dir() / "stack-users.lock")) from None
        raise
    with run_lock(testenv.locks_dir(), a.run) if a.run is not None and a.apply else contextlib.nullcontext():
        s = _session()
        # before any find or reap step: never another owner's stack, nor one it couldn't read (R2-1, R3-3); the stack is
        # read only for these flags
        fixtures = a.include_fixtures or a.delete_stack
        if fixtures and (why := fixture_refusal(a.include_fixtures, a.delete_stack, *_described_stack(s))):
            raise SystemExit(f"refusing to sweep the fixtures or the stack: {why}")
        items = find(s, a.run, a.include_fixtures, tuple(a.prefix))
        left = reap(s, items, a.apply)
        if a.apply and a.run is None and not left:  # every marked deployment's leases and copies are gone
            for mark in testenv.deployments_dir().iterdir():
                mark.unlink()
        out = {"found": items, "left": left if a.apply else None}
        if a.delete_stack and a.apply and not left:
            out.update(delete_stack(s))
        print(json.dumps(out, indent=2, default=str))
        if a.verify:
            bucket = harness_bucket(s.client("sts").get_caller_identity()["Account"])
            code, message = verdict(items, left, _bucket_refusal(s.client("s3"), bucket))
            print(message, file=sys.stderr)
            try:
                unheld = model_prefixes_left(s.client("s3"), bucket)
            except ClientError:  # no bucket (or none readable) to list: nothing to name
                unheld = []
            if unheld:
                print(
                    "verify: model and dataset prefixes no lease holds (storage, not compute; the end-of-testing "
                    f"--include-fixtures sweep removes them): {', '.join(unheld)}",
                    file=sys.stderr,
                )
            return code
        return 1 if (a.apply and left) else 0


if __name__ == "__main__":
    sys.exit(main())

"""AWS sessions for the SageMaker target (spec section 7, Credentials; P6 salvage R9).

One operator role, `gpubox`, and no second factor. Reads and invokes assume it as on main (`connect`, session
`gpubox-<id>`). An approved apply assumes it again, in the approving process, for that one plan (`connect_operator`):
named `gpubox-<id>-<hash8>`, tagged `gpubox:plan` and `gpubox:via`, and narrowed by the per-deployment session policy.
Every role session lives only in this process's memory: it's never written to disk or handed to a child process or
the browser.
"""

from __future__ import annotations

import functools
import hashlib
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import boto3
import botocore.session
from botocore.credentials import RefreshableCredentials
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ProfileNotFound,
)

from gpubox.config import TRAININGS, TargetName, UserConfig, resolve_region
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ids import ID_RE
from gpubox.targets.aws_session import (
    CONFIG,
    QUICK_READ,
    aws_error,
    bundled_data_session,
    no_profile,
    reads,
    source_session,
    unstartable_process,
)
from gpubox.targets.base import ApprovalCheck, consent_failures
from gpubox.targets.sagemaker import allowlist, session_policy
from gpubox.targets.smoke import smoke_of

if TYPE_CHECKING:
    from collections.abc import Sequence

    from botocore.config import Config

    from gpubox.consent import Approval
    from gpubox.events import Emitter

OUTPUTS = ("RoleArn", "RuntimeRoleArn", "BucketName", "BootstrapVersion")
READY = ("CREATE_COMPLETE", "UPDATE_COMPLETE", "UPDATE_ROLLBACK_COMPLETE")
SESSION_S = 3600  # the role's MaxSessionDuration, and the cap for role chaining
ROLE_STEP = "assume the gpubox operator role"
# R9: an apply needs one operator role and no second factor (0.9-draft), with InvokeEndpointWithResponseStream back in
# it (0.9.1-draft: the task-endpoints merge, merge review IAM-2), so a 0.9-draft stack made before the merge is
# stack-too-old. The template is 0.16.0-draft (TEMPLATE_VERSION; tests/unit/test_template.py holds it equal to the
# file's BootstrapVersion); an apply still needs only 0.9.1-draft (R11), an own image and an update in place 0.10.0-draft
# (IMAGE_MIN_VERSION, ROLLING_MIN_VERSION), a training job 0.11.0-draft (TRAIN_MIN_VERSION: the gpubox-train role),
# a Bedrock deployment 0.12.0-draft (BEDROCK_MIN_VERSION: the operator's Bedrock rights), 0.13.0-draft (M2c: role names
# by region, us-west-2's TEI registry; no apply needs it in us-east-1), 0.14.0-draft (the instance caps are StringLike
# patterns, ml.* by default; no apply needs it: an older stack's exact lists still hold), 0.15.0-draft (any region:
# the runtime and training roles pull from every region's DLC and TEI registries; no apply needs it where it ran),
# 0.16.0-draft (LOGS_MIN_VERSION: the operator makes its own log groups and puts their retention; below it the plan
# warns logs-retention-needs-stack and SageMaker's groups never expire, as before).
TEMPLATE_VERSION = "0.16.0-draft"
MIN_BOOTSTRAP = "0.9.1-draft"
APPLY_MIN_VERSION = (0, 9, 1)
IMAGE_MIN_VERSION = (0, 10, 0)  # own-image reads and pulls on this account's gpubox/* repos (Task 12, ruling R11)
ROLLING_MIN_VERSION = (
    0,
    10,
    0,
)  # UpdateInferenceComponent (Task 12): below it a change to a serving IC recreates it (Task 17A)
TRAIN_MIN_VERSION = (0, 11, 0)  # the gpubox-train role and the operator's training rights (M1c Task 1)
BEDROCK_MIN_VERSION = (0, 12, 0)  # M2a: the operator's Bedrock rights (bootstrap 0.12.0-draft)
LOGS_MIN_VERSION = (0, 16, 0)  # [logs]: logs:CreateLogGroup, PutRetentionPolicy and TagResource on its own groups
LIKE_MIN_VERSION = (0, 14, 0)  # the instance caps are StringLike patterns; below it, StringEquals: each item exact


@dataclass(frozen=True)
class Stack:
    name: str
    role_arn: str
    runtime_role_arn: str
    bucket: str
    version: str
    parameters: dict[str, str] = field(default_factory=dict)
    train_role_arn: str = ""  # "" on a stack older than 0.11.0-draft
    region: str = "us-east-1"  # where it was read: the fix texts name it (`bootstrap print --region`)


@dataclass
class Aws:
    session: boto3.Session
    account: str
    region: str
    stack: Stack
    as_operator: bool
    # M-7: policy_digest of the session policy an approved apply's session was assumed with ("off": none); None for
    # a read's or an invoke's. The apply records it in the ledger (LedgeredWriter.record_plan).
    session_policy: str | None = None
    # A read's: the person's own session it assumed from, which reads what the operator role may not (images.served,
    # the Price List: allowlist.ensure_rates); None for an approved apply's
    source: boto3.Session | None = None
    # Set by pin once STS said this session is `account`: a later pin compares, with no call (the role's account
    # can't change on a refresh, which re-assumes the same role)
    pinned: bool = False

    def client(self, service: str, config: Config | None = None):
        return self.session.client(service, region_name=self.region, config=config or CONFIG)


class OperatorAws(Aws):
    """An approved apply's session (connect_operator's: named, tagged and scoped to its plan), the one kind every apply
    takes, so the type checker refuses a read's or an invoke's (connect's Aws) there."""


@functools.cache
def offered_in(service: str) -> frozenset[str]:
    """The commercial regions botocore's endpoint data lists for `service` (offline: no AWS call, and no AWS config read,
    whose own errors are the session's to classify; nor AWS_PROFILE, a profile that config doesn't hold raising
    ProfileNotFound)."""
    return frozenset(bundled_data_session().get_available_regions(service))


def check_region(region: str | None, service: str = "sagemaker") -> str:
    """The region, unless it is none, not a commercial AWS region, or one where AWS doesn't offer `service` (botocore's
    endpoint data, AWS's own list): AWS's answer, never a list of gpubox's. region_enabled asks the account."""
    if not region:
        raise GpuboxError(
            "preflight",
            "no-region",
            "no AWS region is set: --region, aws.region, AWS_REGION, AWS_DEFAULT_REGION and the AWS profile give none",
            # --region first: a coding agent may pass a flag but not change the person's config, and the agent is
            # who reads this (cold-start trial, 2026-11-19: both agents could only take the flag half).
            "pass --region <region>, or have the person run `gpubox config set aws.region <region>`, which persists",
        )
    if region not in offered_in("ec2"):
        raise GpuboxError(
            "preflight",
            "region-unsupported",
            f"{shown(region)} isn't a commercial AWS region (botocore's list of the aws partition's regions)",
            "pass --region with an AWS region code, such as eu-west-1, or set region in the app's gpubox.toml",
        )
    if region not in offered_in(service):
        raise GpuboxError(
            "preflight",
            "region-unsupported",
            f"AWS doesn't offer {service} in {region} (botocore's endpoint list)",
            "pick a region that offers it: "
            "https://aws.amazon.com/about-aws/global-infrastructure/regional-product-services/",
        )
    return region


ENABLED = frozenset({"opt-in-not-required", "opted-in"})  # EC2 DescribeRegions' OptInStatus of a usable region
_enabled: set[str] = set()  # the regions region_enabled found enabled in this process


def enabled_problem(region: str, status: str) -> GpuboxError | None:
    """The refusal for a region whose DescribeRegions OptInStatus isn't usable (pure), or None."""
    if status in ENABLED:
        return None
    return GpuboxError(
        "preflight",
        "region-not-enabled",
        f"{region} isn't enabled for this AWS account (EC2 DescribeRegions: {status})",
        "an account admin enables it (AWS console: Account, AWS Regions), or pick an enabled region",
    )


def region_enabled(session: boto3.Session, region: str) -> None:
    """AWS's answer for the account: `region` is enabled (EC2 DescribeRegions, read-only, asked in us-east-1, which no
    commercial account can disable), once per process. It refuses only on that answer: a call that fails (no
    credentials, a profile that may not call it) skips the check, and the region's own calls then answer."""
    if region in _enabled:
        return
    try:
        found = session.client("ec2", region_name="us-east-1", config=QUICK_READ).describe_regions(
            AllRegions=True, RegionNames=[region]
        )["Regions"]
    except (ClientError, BotoCoreError, OSError):
        return
    if problem := enabled_problem(region, found[0]["OptInStatus"] if found else "not listed"):
        raise problem
    _enabled.add(region)


def caller(session: boto3.Session, region: str) -> dict:
    try:
        return session.client("sts", region_name=region, config=CONFIG).get_caller_identity()
    except (ClientError, BotoCoreError) as e:
        raise aws_error(e, "sts get-caller-identity") from e
    except OSError as e:
        raise unstartable_process(e, "sts get-caller-identity") from e


def read_stack(session: boto3.Session, name: str, region: str) -> Stack:
    try:
        stacks = session.client("cloudformation", region_name=region, config=CONFIG).describe_stacks(StackName=name)[
            "Stacks"
        ]
    except ClientError as e:
        if "does not exist" in e.response.get("Error", {}).get("Message", ""):
            raise GpuboxError(
                "preflight",
                "bootstrap-missing",
                f"there is no {name} stack in {region}",
                f"an admin applies it once: see gpubox bootstrap print --region {region}",
            ) from e
        raise aws_error(e, f"describe stack {name}") from e
    except BotoCoreError as e:
        raise aws_error(e, f"describe stack {name}") from e
    except OSError as e:  # connect_operator reads the stack before caller runs
        raise unstartable_process(e, f"describe stack {name}") from e
    return stack_from(name, stacks[0], region)


def stack_from(name: str, described: dict, region: str = "us-east-1") -> Stack:
    """One DescribeStacks entry as a Stack (pure)."""
    out = {o["OutputKey"]: o["OutputValue"] for o in described.get("Outputs", [])}
    missing = [k for k in OUTPUTS if k not in out]
    if described["StackStatus"] not in READY or missing:
        raise GpuboxError(
            "preflight",
            "bootstrap-incomplete",
            f"the {name} stack is {described['StackStatus']}" + (f" without outputs {missing}" if missing else ""),
            f"an admin re-applies it: see gpubox bootstrap print --region {region}",
        )
    return Stack(
        name=name,
        role_arn=out["RoleArn"],
        runtime_role_arn=out["RuntimeRoleArn"],
        bucket=out["BucketName"],
        version=out["BootstrapVersion"],
        parameters={p["ParameterKey"]: p.get("ParameterValue", "") for p in described.get("Parameters", [])},
        train_role_arn=out.get("TrainRoleArn", ""),
        region=region,
    )


_VERSION = re.compile(r"([0-9]+)\.([0-9]+)(?:\.([0-9]+))?")


def version_tuple(v: str) -> tuple[int, int, int] | None:
    """A bootstrap version's numbers (pure): 0.9-draft is (0, 9, 0); None when gpubox can't read it."""
    m = _VERSION.match(v)
    return None if m is None else (int(m[1]), int(m[2]), int(m[3] or 0))


def caps_are_patterns(stack: Stack) -> bool:
    """Whether IAM reads this stack's instance caps as StringLike patterns (0.14.0-draft on), not exact names (pure).
    An unreadable version reads as exact: the stricter."""
    return (version_tuple(stack.version) or (0, 0, 0)) >= LIKE_MIN_VERSION


def too_old(stack: Stack) -> bool:
    """Whether the stack is older than APPLY_MIN_VERSION, or has a version gpubox can't read (pure). The parts compare
    as numbers, a missing third as 0 (0.9-draft is 0.9.0). Reads don't check it (R9); an apply refuses one
    (stack_too_old)."""
    v = version_tuple(stack.version)
    return v is None or v < APPLY_MIN_VERSION


def stack_too_old(stack: Stack, need: str = MIN_BOOTSTRAP) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "stack-too-old",
        f"the {stack.name} stack is bootstrap {shown(stack.version)}, and an apply needs bootstrap {need} or later",
        f"an admin updates the stack (gpubox bootstrap print --region {stack.region})",
    )


def session_name(deployment: str) -> str:
    """A read's or an invoke's role session name (as on main)."""
    return f"gpubox-{deployment}"[:64]


def _check_id(dep: str) -> None:
    """A bad ID is never cut or passed on: a classified refusal (so a consent step reports it as its failure)."""
    if not ID_RE.fullmatch(dep):
        raise GpuboxError(
            "preflight",
            "bad-deployment-id",
            f"'{shown(dep)}' is not a gpubox deployment ID",
            "use the ID gpubox init made (gpubox ls lists them), then plan again",
        )


def operator_session_name(dep: str, plan_hash: str) -> str:
    """CloudTrail ties every write to the approved plan (3.4, R131). At most 7 + 31 + 1 + 8 = 47 characters, so it
    is never cut; a bad ID or hash is refused (classified), not truncated."""
    _check_id(dep)
    if not re.fullmatch(r"[0-9a-f]{64}", plan_hash):
        raise GpuboxError(
            "preflight", "plan-changed", "the plan's hash is not a plan hash", "plan again and approve the new plan"
        )
    return f"gpubox-{dep}-{plan_hash[:8]}"


def missing_bucket(e: ClientError, region: str) -> GpuboxError | None:
    """The stack's bucket is gone: S3's NoSuchBucket, which a LIST or a GET answers (a HEAD's bare 404 can't tell a
    bucket from a key). A clear refusal for every blob lookup, never a raw NoSuchBucket or a miss that would plan
    a re-stage into nothing. The cause names no bucket: its name holds the account ID (spec 6)."""
    if e.response.get("Error", {}).get("Code") != "NoSuchBucket":
        return None
    return GpuboxError(
        "preflight",
        "not-bootstrapped",
        "the gpubox stack's bucket doesn't exist (it was deleted outside the stack)",
        f"an admin re-applies the stack (gpubox bootstrap print --region {region} shows the command), then plan again",
    )


def assume_kwargs(
    role_arn: str,
    name: str,
    *,
    tags: Sequence[dict] = (),
    policy: str | None = None,
    duration_s: int = SESSION_S,
) -> dict:
    kw: dict = {"RoleArn": role_arn, "RoleSessionName": name, "DurationSeconds": duration_s}
    if tags:
        kw["Tags"] = list(tags)
    if policy is not None:
        kw["Policy"] = policy
    return kw


def role_fix(region: str) -> str:
    """The admin step for an identity the operator role doesn't trust: doctor's role check and every assume say it."""
    return (
        f"run gpubox bootstrap print --region {region} as yourself and give its command to an admin: it adds your "
        "identity to the stack's DeployPrincipals and keeps the identities there"
    )


ROLE_DENIED = (
    "AWS denied sts:AssumeRole or sts:TagSession on it: your identity is not in the gpubox stack's DeployPrincipals "
    "(or a policy of your own denies those actions)"
)


def role_refusal(e: Exception, what: str, region: str) -> GpuboxError:
    """A failed assume of the operator role. AccessDenied has one cause and one text, whichever action IAM named: a
    plain assume (a read, doctor) is denied sts:AssumeRole, an apply's tagged one sts:TagSession (trial 23)."""
    err = aws_error(e, what)
    if err.code == "AccessDenied":
        err.cause, err.fix = f"{what}: {ROLE_DENIED}", role_fix(region)
    return err


def assume(
    source: boto3.Session,
    role_arn: str,
    region: str,
    *,
    name: str,
    tags: Sequence[dict] = (),
    policy: str | None = None,
    duration_s: int = SESSION_S,
    what: str = ROLE_STEP,
) -> boto3.Session:
    """A role session that re-assumes itself before it expires (long waits run past an hour), with the same name,
    tags and policy each time. botocore refreshes in the calling thread, so a failed renewal lands in the wait that
    needed it. `what` labels a failure."""

    def fetch() -> dict:
        try:
            sts = source.client("sts", region_name=region, config=CONFIG)
            kw = assume_kwargs(role_arn, name, tags=tags, policy=policy, duration_s=duration_s)
            c = sts.assume_role(**kw)["Credentials"]
        except (ClientError, BotoCoreError) as e:
            raise role_refusal(e, what, region) from e  # no role ARN in the cause (spec 6)
        except OSError as e:
            raise unstartable_process(e, what) from e
        return {
            "access_key": c["AccessKeyId"],
            "secret_key": c["SecretAccessKey"],
            "token": c["SessionToken"],
            "expiry_time": c["Expiration"].isoformat(),
        }

    refreshable = RefreshableCredentials.create_from_metadata(
        metadata=fetch(), refresh_using=fetch, method="gpubox-assume-role"
    )
    return operator_session(refreshable, source.profile_name, region)


def assume_read(source: boto3.Session, stack: Stack, region: str, name: str) -> boto3.Session:
    """The operator role as a read, an invoke or doctor's role check assumes it, as on main: named only, with no plan
    tags and no session policy (an approved apply's are connect_operator's)."""
    return assume(source, stack.role_arn, region, name=name)


def operator_session(refreshable: RefreshableCredentials, profile: str | None, region: str) -> boto3.Session:
    """The role session reads its non-credential settings (ca_bundle, endpoint_url, FIPS) from the source profile."""
    bs = botocore.session.Session(profile=profile)
    bs._credentials = refreshable  # noqa: SLF001  botocore has no public setter for refreshable credentials
    try:
        return boto3.Session(botocore_session=bs, region_name=region)
    except ProfileNotFound as e:
        raise no_profile(profile) from e


def connect(user, *, region: str | None, deployment: str, write: bool, profile: str | None = None) -> Aws:
    """Reads (`write=False`: plan, status, logs, the approval's re-render) and invokes (`write=True`: gpubox invoke,
    the UI proxy), as on main: the source profile (--profile, else [aws] profile, else the default chain) reads the
    stack's outputs, then assumes the operator role as `gpubox-<id>`, pinned to the source's account and region. With
    one role and no second factor (R9) both run the same way; `write` says what the session is for. An approved
    apply's session is connect_operator's."""
    region = check_region(resolve_region(region, None, user, profile))
    source = source_session(profile or user.aws.profile, region, flag=bool(profile))
    if not write:  # an invoke's region is its deployment's, enabled when it deployed: no call, nor a rates read
        region_enabled(source, region)
    account = caller(source, region)["Account"]
    stack = read_stack(source, user.aws.stack, region)
    session = assume_read(source, stack, region, session_name(deployment))
    aws = Aws(session, account, region, stack, as_operator=True, source=source)
    # an assumed role's session is in the role's own account: its ARN says it, so pin needs no second STS call
    # (2026-11-03: 0.3 s of a 2.8 s invoke); an approved apply's session (connect_operator) still asks STS
    aws.pinned = role_account(stack.role_arn) == account
    pin(aws, account, region)
    if not write:
        with reads(f"read {region}'s rates from the AWS Price List"):
            allowlist.ensure_rates(source, region)  # a region gpubox ships no rates for
    return aws


# deploy --from-run's Run (train.output_prefix): runs/<ID>/gpubox-<the same ID>-<hash8>/output/model/, ids.ID_RE's ID
RUN_OUTPUT = re.compile(r"runs/([a-z0-9](?:[a-z0-9-]{0,22}[a-z0-9])?-[0-9a-f]{6})/gpubox-\1-[0-9a-f]{8}/output/model/")


def policy_digest(policy: str | None) -> str:
    """The sha256 of a session policy as sent to STS (hex), or "off" without one (pure). The ledger records it for
    each apply (M-7), so a T2 run checks the policy the apply's own session was assumed with."""
    return hashlib.sha256(policy.encode()).hexdigest() if policy is not None else "off"


def approved_types(plan: dict) -> str | list[str] | None:
    """The instance types the session may create an endpoint config with (pure): the plan's endpoint config's
    instance pools, by priority, when it has more than one, else the plan's type."""
    from gpubox.targets.sagemaker import render  # render imports this module, through its own imports

    # a down's endpoint-config request is a delete: it names no variants (trial 20)
    variants = next(
        (
            r["request"]["ProductionVariants"]
            for r in plan.get("requests", [])
            if r.get("kind") == "endpoint-config" and r["request"].get("ProductionVariants")
        ),
        None,
    )
    types = render.variant_types(variants[0]) if variants else []
    return types if len(types) > 1 else plan.get("instance_type")


def operator_assume(stack: Stack, plan: dict, approval) -> dict:
    """assume()'s keyword arguments for one approved apply (pure). The session name and tags tie every write in
    CloudTrail to the plan (3.4, R131), and operator_policy narrows it."""
    dep, h = plan["deployment"], plan["plan_hash"]
    tags = ({"Key": "gpubox:plan", "Value": h[:32]}, {"Key": "gpubox:via", "Value": approval.via})
    return {"name": operator_session_name(dep, h), "tags": tags, "policy": operator_policy(stack, plan)}


def operator_policy(stack: Stack, plan: dict) -> str | None:
    """The session policy of an apply of `plan` (pure), with session_policy.ENABLED: the role narrowed to this
    deployment's names and the plan's instance type (or instance pools), in the plan's account and region."""
    from gpubox.targets.sagemaker import render  # render imports this module, through its own imports

    dep = plan["deployment"]
    runs = next((r["request"]["Run"] for r in plan.get("requests", []) if (r.get("request") or {}).get("Run")), "")
    if runs and not (isinstance(runs, str) and RUN_OUTPUT.fullmatch(runs)):  # a wider prefix would read every run
        raise GpuboxError(
            "preflight",
            "plan-changed",
            "the plan's run output isn't one training job's output prefix",
            "plan again and approve the new plan",
        )
    from gpubox.ship.sources import KMS_KEY_ARN, S3_URI

    # an S3 source (ship.sources): staging copies its objects, so the session may read that prefix only, and decrypt
    # with the KMS keys the plan found on them
    src = next(
        (
            r["request"]
            for r in plan.get("requests", [])
            if str((r.get("request") or {}).get("Source", "")).startswith("s3://")
        ),
        {},
    )
    copied, keys = src.get("Source", ""), src.get("SourceKeys") or []
    if (copied and not S3_URI.match(copied)) or not (
        isinstance(keys, list) and all(isinstance(k, str) and KMS_KEY_ARN.match(k) for k in keys)
    ):
        raise GpuboxError(
            "preflight",
            "plan-changed",
            "the plan's weights source isn't an S3 prefix and its KMS key ARNs",
            "plan again and approve the new plan",
        )
    return (
        session_policy.build(
            dep,
            bucket=stack.bucket,
            account=plan["account"],
            region=plan["region"],
            instance_type=approved_types(plan),  # hashed: the type (or instance pools) the person approved
            train=plan.get("target") in TRAININGS,  # an EKS run's too: its down --purge deletes runs/<id>/
            runs=runs,
            bedrock=plan.get("target") == TargetName.BEDROCK,
            models=render.is_multi(plan.get("requests", []), dep),
            source=copied.removeprefix("s3://"),
            source_keys=tuple(keys),
        )
        if session_policy.ENABLED
        else None
    )


def connect_operator(user, plan: dict, approval) -> OperatorAws:
    """The operator role, for one approved apply (P6 design 3.4, 4.1), named, tagged and scoped by operator_assume.
    Called only from approve_operator and KubeConsent.operator, after the approval matched and the re-render's hash did, and from the fresh
    session that apply hands its smoke's arming and release (lifecycle.fresh_session: the same plan, name, tags and
    session policy). The stack is read with the source profile ([aws] profile: consent-gated
    commands take no --profile), refused when it is older than MIN_BOOTSTRAP (R9: stack-too-old), and the session is
    pinned to the plan's account and region before any write. Before any call it checks the binding itself (merge
    review M1), whichever caller asks: the approval is for this plan, and the plan's hash covers its contents."""
    operator_session_name(plan["deployment"], plan["plan_hash"])  # a malformed plan is refused before any call
    ApprovalCheck(plan, approval).bound()
    region = check_region(plan["region"])
    source = source_session(user.aws.profile, region)
    stack = read_stack(source, user.aws.stack, region)
    if too_old(stack):
        raise stack_too_old(stack)
    kw = operator_assume(stack, plan, approval)
    session = assume(source, stack.role_arn, region, **kw)
    aws = OperatorAws(
        session, plan["account"], region, stack, as_operator=True, session_policy=policy_digest(kw["policy"])
    )
    pin(aws, plan["account"], plan["region"])  # the plan's account and region, before any write
    return aws


ROLE_FIX = (
    "check the source profile's credentials and that it may assume the gpubox role (gpubox bootstrap status); then "
    "approve a fresh plan"
)


def role_error(e: Exception) -> GpuboxError:
    """A botocore failure while assuming the operator role or pinning its identity: about the role or the
    credentials, not the re-render (the AWS code stays, the message is scrubbed)."""
    err = aws_error(e, ROLE_STEP)
    err.fix = ROLE_FIX
    return err


def fresh_check(check: ApprovalCheck) -> dict:
    """The approved plan rendered once more, before any write (approve_operator; spec 7, hand-off step 2):
    minutes can pass between the card and "yes". targets.rerender plans what is deployed for down, stop and start
    (spec 8.3), and the approved plan's own app dir, region, instance type (G9) and accepted quality risk (R9), so the
    hash compares what was approved. Returns that render; a render whose hash isn't the plan's is plan-changed, and so
    is one that must create a shared blob the approved plan reuses (apply.reuse_holds: the hash doesn't bind it; a blob
    removed in the seconds after this render is caught later, by still_there, as reuse_holds says)."""
    plan = check.plan
    with reads("re-render the approved plan"):
        try:
            fresh = check.fresh()
        except GpuboxError as e:  # consent-init-1: as consent.rendered maps it on the card, never "re-run"
            if e.code == "eval-gate-required" and not plan.get("quality_risk"):
                raise GpuboxError(
                    "preflight",
                    "plan-changed",
                    "the plan changed after it was approved: the project gained a setting that changes "
                    "outputs (a quality risk the approved plan didn't take)",
                    "plan again and approve the new plan",
                ) from None
            raise
    from gpubox.targets.sagemaker.apply import reuse_holds

    reuse_holds(plan, fresh)  # a blob the card reused, removed since: refused here, before any write (round 1)
    return fresh


def approve_operator(plan: dict, approval: Approval, emit: Emitter) -> OperatorAws:
    """Before any write (SageMaker, its training runs and Bedrock): the approval matches, a fresh render has the same
    hash (spec 7, hand-off step 2), and the operator session is in the plan's account and region. A failure here is
    a `consent` failure, botocore errors included (they become preflight with the AWS code, labelled by the step that
    failed)."""
    check = ApprovalCheck(plan, approval)
    with consent_failures(plan, emit):
        check.bound()
        if plan["command"] in {"deploy", "start", "benchmark"}:
            smoke_of(plan)  # a smoke request with no body is refused here, before any write (N2)
        user = UserConfig.load()
        fresh_check(check)
        try:  # the one place the operator role is assumed, pinned to the plan's account
            return connect_operator(user, plan, approval)
        except (ClientError, BotoCoreError) as e:
            raise role_error(e) from e


def role_account(arn: str) -> str | None:
    """The account an IAM role ARN names (`arn:<partition>:iam::<account>:role/...`), or None for anything else."""
    parts = arn.split(":")
    return parts[4] if len(parts) >= 6 and parts[2] == "iam" and parts[5].startswith("role/") else None


def pin(aws: Aws, account: str, region: str) -> None:
    """The identity pin (spec 7): stop before any write or check if the session is in another account or region.
    STS is asked once per session (Aws.pinned): an invoke's second pin, to the deployment's account, is a compare."""
    got = aws.account if aws.pinned else caller(aws.session, aws.region)["Account"]
    aws.pinned = got == aws.account
    if got != account or aws.region != region:
        # audit 2026-11-17: this cause named both account IDs, and a cause reaches events.ndjson and the UI, which
        # carry no account ID, name or ARN (spec 6; aws_session.scrub exists for the ones AWS writes). Say WHICH of
        # the two does not match, never the values: writer.check_identity, the same code, already words it that way,
        # and `gpubox down --plan` shows the person the account and region the plan is for.
        wrong = [w for w, ok in (("account", got == account), ("region", aws.region == region)) if not ok]
        raise GpuboxError(
            "preflight",
            "identity-mismatch",
            f"this session's {' and '.join(wrong)} {'is' if len(wrong) == 1 else 'are'} not the "
            f"{' and '.join(wrong)} the plan is for",
            "switch to the profile the plan used, or plan again",
        )

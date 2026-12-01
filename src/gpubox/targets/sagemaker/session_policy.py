"""The per-deployment operator session policy. The effective rights of an operator session are the role's intersected
with this, so one apply can create and delete only this deployment's SageMaker names and log groups. Exact names: IDs
are <slug>-<6 hex> and a slug may hold "-", so gpubox-<A>-* or */gpubox-<A>-???????? would also match a deployment
<A>-x-<6 hex> (ids.py ID_RE). The 8-character wildcard is only on model/ and endpoint-config/, whose suffix is hash8,
and a 4-character one on the alarms, -wake-alarm and -idle-alarm (a second exact ARN would put a from-run deploy over
MAX_CHARS); another ID's alarm has more than 4 characters there. It can't narrow the caller-check actions or S3.
Byte for byte this is the text tests/spike/p6/session_policy.py ran on real AWS, but for that alarm wildcard and the
instance-type pin: on a stack that allows ml.*, the session's own create may name only the approved instance type.
tests/unit/test_session_policy.py pins the shipped text, the wildcard and the pin included."""

from __future__ import annotations

import json

from gpubox.errors import GpuboxError

# False attaches no session policy at all (aws.operator_policy), the fail-safe when the evidence does not pass (R17).
# tests/unit/test_session_policy.py asserts ENABLED equals s8.passed in docs/spikes/p6/s4s5s8.json, and it pins the
# text build() renders. tests/unit/test_plan_binding.py also holds the flag to that evidence.
ENABLED = True
TRAIN_ROLE = "gpubox-train"
MAX_CHARS = 2048  # STS's packed limit for an inline session policy
SECOND = [
    "sagemaker:List*",
    "sagemaker:Describe*",
    "application-autoscaling:*",
    "cloudwatch:PutMetricAlarm",
    "cloudwatch:DeleteAlarms",
    "cloudwatch:DescribeAlarms",
    "sagemaker:UpdateInferenceComponentRuntimeConfig",
    "tag:GetResources",
    "logs:DescribeLogGroups",
    "servicequotas:GetServiceQuota",
    "servicequotas:GetAWSDefaultServiceQuota",
]

BEDROCK_SECOND = [
    "bedrock:ListInferenceProfiles",
    "pricing:GetProducts",
    "pricing:GetAttributeValues",
    "cloudwatch:GetMetricData",
]


def bedrock_statements(dep: str, *, account: str, region: str) -> list[dict]:
    """A Bedrock apply's rights: its own application profile, named by its gpubox:deployment tag (the profile's
    ID is random, so no ARN names it before the create), the models it may copy and call, and the reads."""
    profiles = f"arn:aws:bedrock:{region}:{account}:application-inference-profile/*"
    return [
        {
            "Effect": "Allow",
            "Action": "bedrock:*",
            "Resource": profiles,
            "Condition": {"StringEquals": {"aws:ResourceTag/gpubox:deployment": dep}},
        },
        {
            "Effect": "Allow",
            "Action": "bedrock:*",
            "Resource": profiles,  # a create, or a tag on this one's alone
            "Condition": {
                "StringEquals": {"aws:RequestTag/gpubox:deployment": dep},
                "StringEqualsIfExists": {"aws:ResourceTag/gpubox:deployment": dep},
            },
        },
        {
            "Effect": "Allow",
            "Action": "bedrock:*",
            "Resource": ["arn:aws:bedrock:*::foundation-model/*", f"arn:aws:bedrock:*:{account}:inference-profile/*"],
        },
        {"Effect": "Allow", "Action": BEDROCK_SECOND, "Resource": "*"},
    ]


def role_suffix(region: str) -> str:
    """The end of each role name in a region's stack (bootstrap 0.13.0-draft, the template's FirstRegion): none in
    us-east-1, whose names earlier bootstraps made, and -<region> elsewhere, because IAM names are account-wide."""
    return "" if region == "us-east-1" else f"-{region}"


def deploy_first(dep: str, *, bucket: str, account: str, region: str, models: bool = False) -> list[str]:
    """`models`: a [models] deployment's slot names, gpubox-<dep>-m0 to -m3 (render.ResourceNames): `-m?` is never
    another deployment's ID, whose last segment is 6 hex characters, and fits any count of models under MAX_CHARS."""
    sm, m = f"arn:aws:sagemaker:{region}:{account}", "-m?" if models else ""
    logs = f"arn:aws:logs:{region}:{account}:log-group:/aws/sagemaker/*/gpubox-{dep}{m}"
    return [
        f"{sm}:endpoint/gpubox-{dep}{'-m0' if models else ''}",
        f"{sm}:inference-component/gpubox-{dep}{m}",
        f"{sm}:model/gpubox-{dep}-????????",
        f"{sm}:endpoint-config/gpubox-{dep}-????????",
        f"arn:aws:cloudwatch:{region}:{account}:alarm:gpubox-{dep}{m}-????-alarm",  # -wake-alarm, -idle-alarm
        logs,
        f"{logs}:*",
        f"arn:aws:s3:::{bucket}",
        f"arn:aws:s3:::{bucket}/weights/*",
        f"arn:aws:s3:::{bucket}/bundles/*",
        f"arn:aws:s3:::{bucket}/leases/*",
        f"arn:aws:iam::{account}:role/gpubox-runtime{role_suffix(region)}",
        f"arn:aws:iam::{account}:role/aws-service-role/sagemaker.application-autoscaling.amazonaws.com/*",
    ]


def pin(create: str, instance_type: str | list[str] | None) -> list[dict]:
    """Deny the session's own create (CreateEndpointConfig, or CreateTrainingJob for a run) unless every type it names
    is the approved one, or one of the approved instance pools (a list; SageMaker puts every pool's type in
    sagemaker:InstanceTypes): ForAnyValue denies another type beside it; it never matches a request with no type, so the
    Null statement denies that. The other create has no Allow in this policy. A plan with no type (a down from a
    ledger with no plan) creates nothing, so it may create neither."""
    deny = {"Effect": "Deny", "Action": create, "Resource": "*"}
    if not instance_type:
        return [deny]
    return [
        {**deny, "Condition": {"ForAnyValue:StringNotEquals": {"sagemaker:InstanceTypes": instance_type}}},
        {**deny, "Condition": {"Null": {"sagemaker:InstanceTypes": "true"}}},
    ]


def build(
    dep: str,
    *,
    bucket: str,
    account: str,
    region: str,
    instance_type: str | list[str] | None = None,
    train: bool = False,
    runs: str = "",
    bedrock: bool = False,
    models: bool = False,
    source: str = "",
    source_keys: tuple[str, ...] = (),
) -> str:
    if train:  # a training run's own names only (the 8-character wildcard is its job's hash8)
        sm, job = f"arn:aws:sagemaker:{region}:{account}", f"gpubox-{dep}-????????"
        first = [
            f"{sm}:training-job/{job}",
            f"{sm}:experiment-trial-component/{job}-aws-training-job",
            f"arn:aws:logs:{region}:{account}:log-group:/aws/sagemaker/TrainingJobs:log-stream:{job}/*",
            f"arn:aws:s3:::{bucket}",
            *(f"arn:aws:s3:::{bucket}/{p}/*" for p in ("weights", "bundles", "leases", "datasets")),
            f"arn:aws:s3:::{bucket}/runs/{dep}/*",
            f"arn:aws:iam::{account}:role/{TRAIN_ROLE}{role_suffix(region)}",
        ]
        second = [*SECOND, "logs:DescribeLogStreams"]
    else:
        first, second = deploy_first(dep, bucket=bucket, account=account, region=region, models=models), SECOND
    doc = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": "*", "Resource": first},
            {"Effect": "Allow", "Action": second, "Resource": "*"},
        ],
    }
    if bedrock:  # no SageMaker name and no bucket, only this deployment's profile and the models
        doc["Statement"] = bedrock_statements(dep, account=account, region=region)
    else:  # one create per variant: both in one policy would put a from-run deploy over MAX_CHARS
        doc["Statement"] += pin(f"sagemaker:{'CreateTrainingJob' if train else 'CreateEndpointConfig'}", instance_type)
    if runs:  # deploy --from-run copies that run's output (its Run prefix) into this deployment's model prefix
        doc["Statement"].append(
            {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{bucket}/{runs}*"}
        )
    if source:  # an S3 source's <bucket>/<prefix> (ship.sources): staging copies its objects into the bucket
        doc["Statement"].append({"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{source}*"})
    if source_keys:  # its objects' KMS keys: CopyObject decrypts the source as the session
        doc["Statement"].append({"Effect": "Allow", "Action": "kms:Decrypt", "Resource": list(source_keys)})
    text = json.dumps(doc, separators=(",", ":"))
    if len(text) > MAX_CHARS:
        raise GpuboxError(
            "preflight",
            "session-policy-too-long",
            f"the operator session policy for {dep} is {len(text)} characters, over STS's {MAX_CHARS}",
            "deploy again with a shorter deployment ID (a shorter app name), or from an S3 source with a shorter"
            " bucket and prefix, or fewer SSE-KMS keys on its objects",
        )
    return text

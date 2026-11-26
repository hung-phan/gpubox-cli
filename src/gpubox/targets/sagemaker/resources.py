"""Describe-by-name for what gpubox creates. Every call is read-only; "not found" comes back as None."""

from __future__ import annotations

from botocore.exceptions import ClientError

from gpubox.errors import GpuboxError
from gpubox.ship.leases import BLOB_KINDS
from gpubox.ship.weights import MANIFEST
from gpubox.targets.sagemaker.aws import missing_bucket
from gpubox.targets.sagemaker.render import DIM, TRAINING_LOG_GROUP, policy_resource_id, window_resource_id

GONE_CODES = (
    "ResourceNotFoundException",
    "ResourceNotFound",
    "NoSuchKey",
    "404",
    "NotFound",
    "NoSuchEntity",
    "ObjectNotFoundException",
)  # the last is Application Auto Scaling's (a policy or target already gone)
SAGEMAKER = {
    "model": ("describe_model", "ModelName"),
    "endpoint-config": ("describe_endpoint_config", "EndpointConfigName"),
    "endpoint": ("describe_endpoint", "EndpointName"),
    "inference-component": ("describe_inference_component", "InferenceComponentName"),
    "training-job": ("describe_training_job", "TrainingJobName"),  # train plan's last-run and run-exists reads
    "trial-component": ("describe_trial_component", "TrialComponentName"),  # a job's, which down deletes (Task 10)
}


GONE_TEXTS = ("Could not find", "Requested resource not found")  # SageMaker's not-found ValidationExceptions
# (DescribeTrainingJob answers the second, 2026-10-19)


def is_gone(e: ClientError) -> bool:
    err = e.response.get("Error", {})
    return err.get("Code") in GONE_CODES or any(t in err.get("Message", "") for t in GONE_TEXTS)


def split_s3(uri: str) -> tuple[str, str]:
    bucket, _, key = uri[len("s3://") :].partition("/")
    return bucket, key


def exact_key(contents: list[dict], key: str) -> dict | None:
    """ListObjectsV2's first entry if it is exactly `key` (pure). A prefix also matches longer keys, and the exact key
    sorts first among them, so one entry is enough, compared exactly (R114)."""
    return contents[0] if contents and contents[0].get("Key") == key else None


def s3_object(s3, bucket: str, key: str) -> dict | None:
    """Does this exact key exist? ListObjectsV2 needs only s3:ListBucket, where HeadObject needs s3:GetObject. A
    missing bucket is refused not-bootstrapped (aws.missing_bucket), never read as "not found": that would plan a
    re-stage into a bucket that isn't there."""
    try:
        listed = s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    except ClientError as e:
        if (err := missing_bucket(e, s3.meta.region_name)) is not None:
            raise err from e
        raise
    return exact_key(listed.get("Contents", []), key)


def named(pages, name: str) -> list[dict]:
    """ListInferenceProfiles' summaries named `name` (pure). Bedrock keeps no name unique (spike b3), so two or more
    are refused, never one picked."""
    found = [p for page in pages for p in page["inferenceProfileSummaries"] if p["inferenceProfileName"] == name]
    if len(found) > 1:
        raise GpuboxError(
            "preflight",
            "bedrock-profile-duplicate",
            f"{len(found)} Bedrock application inference "
            f"profiles are named {name}, so gpubox can't tell which one is this deployment's",
            "aws bedrock list-inference-profiles --type-equals APPLICATION lists them: delete the ones "
            "you don't need until one is left, then run the command again",
        )
    return found


def describe(aws, kind: str, name: str) -> dict | None:
    try:
        if kind in SAGEMAKER:
            op, key = SAGEMAKER[kind]
            return getattr(aws.client("sagemaker"), op)(**{key: name})
        if kind == "scalable-target":
            found = aws.client("application-autoscaling").describe_scalable_targets(
                ServiceNamespace="sagemaker", ResourceIds=[name], ScalableDimension=DIM
            )["ScalableTargets"]
        elif kind == "scaling-policy":
            found = aws.client("application-autoscaling").describe_scaling_policies(
                ServiceNamespace="sagemaker", ResourceId=policy_resource_id(name), PolicyNames=[name]
            )["ScalingPolicies"]
        elif kind == "alarm":
            found = aws.client("cloudwatch").describe_alarms(AlarmNames=[name])["MetricAlarms"]
        elif kind == "scheduled-action":  # the warm window's two actions (status, stop, down's delete and sweep)
            found = aws.client("application-autoscaling").describe_scheduled_actions(
                ServiceNamespace="sagemaker",
                ScheduledActionNames=[name],
                ResourceId=window_resource_id(name),
                ScalableDimension=DIM,
            )["ScheduledActions"]
        elif kind == "log-group":
            groups = aws.client("logs").describe_log_groups(logGroupNamePrefix=name)["logGroups"]
            found = [g for g in groups if g["logGroupName"] == name]
        elif kind == "log-streams":  # a training job's (`name`): the first of its streams in the shared group
            found = aws.client("logs").describe_log_streams(
                logGroupName=TRAINING_LOG_GROUP, logStreamNamePrefix=f"{name}/", limit=1
            )["logStreams"]
        elif kind == "runs":  # a run's outputs: one key under the prefix
            bucket, key = split_s3(name)
            found = aws.client("s3").list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1).get("Contents", [])
        elif kind == "inference-profile":  # a Bedrock application profile: by the ledger's ARN when `name` is one
            # (b3: Bedrock keeps no name unique); else by its name through the listing, as Get takes only the ARN or
            # ID (spike b2) and the operator's Get by name is AccessDenied (P13)
            br = aws.client("bedrock")
            if name.startswith("arn:"):
                return br.get_inference_profile(inferenceProfileIdentifier=name)
            found = named(br.get_paginator("list_inference_profiles").paginate(typeEquals="APPLICATION"), name)
        elif kind in BLOB_KINDS:
            bucket, key = split_s3(name)
            return s3_object(
                aws.client("s3"), bucket, key + MANIFEST if kind in {"weights", "model-dir", "dataset"} else key
            )
        else:
            raise ValueError(f"unknown resource kind {kind!r}")
    except ClientError as e:
        if is_gone(e):
            return None
        raise
    return found[0] if found else None

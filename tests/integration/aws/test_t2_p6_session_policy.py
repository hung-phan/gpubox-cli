"""Test 10.2-5 ($0; S8's probes again, on the operator role, plus what S8 didn't cover). The same real probes run
under two operator sessions for deployment A: one with the session policy, one without (the control). The probes are
calls that leave nothing behind whatever IAM says: CreateInferenceComponent on a missing endpoint, DeleteLogGroup and
DeleteAlarms on missing names, and S3 DeleteObject on missing keys. Authorized shows as a validation or not-found
error (S3 answers a missing key's delete with success), and a read-only check first confirms that nothing they name
exists (the control holds the role's full rights). A sibling B = <A>-x-d4e5f6 and a foreign gpubox-* name must be
authorized under the control and denied under the policy, so only the session policy can have denied them; A's own
names are authorized under both. The alarm deletes and the S3 keys under weights/, bundles/ and leases/ are spec 3.4's
residuals (what the policy can't narrow), so they are authorized under both too, while a key outside those prefixes
is denied under the policy. A training run's log streams in the shared training group (DeleteLogStream, asked for real:
the simulator can't read a log-stream ARN whose group has a "/") go the same way under the training variant of the
policy (M1c Task 1): A's own job's stream authorized under both, B's and a foreign job's only under the control.

Then IAM's policy simulator, with the session policy as the role's permissions boundary (the same intersection with
the role's policy), on every write the role holds (a training job's and its trial component's under the training
variant, TRAIN_KINDS): each on A's own resource is allowed (the calls S8 didn't make
under the policy: the Model, config and endpoint deletes, S3 writes, alarm writes, InvokeEndpoint and
InvokeEndpointWithResponseStream), and on B's or
outside gpubox's prefixes only the residuals are (RESIDUAL, exactly), every other one refused by the boundary alone
(the control, the role without it, allows them all). Nothing is created.

It runs whatever session_policy.ENABLED says (it is how an inconclusive S8 is settled: Task 0's branch table). Its
record, redacted, goes to the git-ignored .integration/evidence/s8-rerun.json, and must equal the tracked
docs/spikes/p6/s8-rerun.json in everything but the run id. GPUBOX_SPIKE_RECORD=1 (the settling run) refreshes the
tracked file instead."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest
from botocore.exceptions import ClientError

from gpubox import instances
from gpubox.config import TargetName, UserConfig
from gpubox.consent import Approval
from gpubox.targets import aws_session
from gpubox.targets.sagemaker import aws, session_policy
from gpubox.targets.sagemaker.render import TRAINING_LOG_GROUP as LOG_GROUP
from gpubox.targets.sagemaker.resources import s3_object
from tests.harness import testenv
from tests.harness.helpers import BEDROCK, hashed
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_p6_instance_cap import _config, _variant
from tests.spike.p6.redact import write_redacted

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

A, REGION = harness.ACCOUNT, harness.REGION
RECORD, RECORD_SWITCH = "s8-rerun.json", "GPUBOX_SPIKE_RECORD"
EVIDENCE = harness.REPO / "docs" / "spikes" / "p6"  # the tracked records
# What a probe that IAM let through answers, by kind. A missing endpoint or log group is a validation or not-found
# error; "allowed" would mean something was created or deleted. CloudWatch's DeleteAlarms of a missing alarm and S3's
# DeleteObject of a missing key answer success (the run of 2026-10-13 saw both).
NOT_FOUND = {"ValidationException", "ResourceNotFoundException"}
AUTHORIZED = {
    "ic": NOT_FOUND,
    "logs": NOT_FOUND,
    "stream": NOT_FOUND,
    "alarm": {"ResourceNotFound", "allowed"},
    "s3": {"allowed"},
}
DENIED = {"AccessDeniedException", "AccessDenied"}
DIM = "sagemaker:inference-component:DesiredCopyCount"
# denied only by the policy
NARROWED = ("ic_sibling", "ic_foreign", "logs_sibling", "logs_foreign", "stream_sibling", "stream_foreign", "s3_spike")
JOB = "0a1b2c3d"  # a made-up job's hash8: its stream, gpubox-<id>-<hash8>/algo-1-<epoch>, sits in the shared group
S3_OBJECT = ("s3:PutObject", "s3:GetObject", "s3:DeleteObject", "s3:AbortMultipartUpload")
TARGET = (
    "application-autoscaling:RegisterScalableTarget",
    "application-autoscaling:DeregisterScalableTarget",
    "application-autoscaling:PutScalingPolicy",
    "application-autoscaling:DeleteScalingPolicy",
    "application-autoscaling:PutScheduledAction",
    "application-autoscaling:DeleteScheduledAction",
)
# Every write (and the invoke) the operator role holds on a deployment's resources, by the resource it acts on.
WRITES = {
    "model": ("sagemaker:CreateModel", "sagemaker:DeleteModel", "sagemaker:AddTags"),
    "endpoint-config": ("sagemaker:CreateEndpointConfig", "sagemaker:DeleteEndpointConfig", "sagemaker:AddTags"),
    "endpoint": (
        "sagemaker:CreateEndpoint",
        "sagemaker:DeleteEndpoint",
        "sagemaker:AddTags",
        "sagemaker:InvokeEndpoint",
        "sagemaker:InvokeEndpointWithResponseStream",  # the merge's (gpubox invoke --stream, the UI's and /r/'s streams)
    ),
    "ic": (
        "sagemaker:CreateInferenceComponent",
        "sagemaker:DeleteInferenceComponent",
        "sagemaker:UpdateInferenceComponentRuntimeConfig",
        "sagemaker:UpdateInferenceComponent",  # Task 17A's update in place; the session policy narrows it to the IC
        "sagemaker:AddTags",
    ),
    "alarm": ("cloudwatch:PutMetricAlarm", "cloudwatch:DeleteAlarms", "cloudwatch:TagResource"),
    # [logs] retention_days (bootstrap 0.16.0-draft): the deployment's own groups, made and kept by the apply
    "log-group": ("logs:CreateLogGroup", "logs:PutRetentionPolicy", "logs:TagResource"),
    "target": TARGET,
    "weights": S3_OBJECT,
    "bundles": S3_OBJECT,
    "leases": S3_OBJECT,
    "bucket": ("s3:ListBucket",),
    # a training run's (bootstrap 0.11.0-draft, M1c Task 1): its apply carries the training variant (TRAIN_KINDS)
    "training-job": (
        "sagemaker:CreateTrainingJob",
        "sagemaker:StopTrainingJob",
        "sagemaker:DeleteTrainingJob",
        "sagemaker:AddTags",
    ),
    "trial-component": ("sagemaker:DeleteTrialComponent",),
}
TRAIN_KINDS = ("training-job", "trial-component")
ASKED = {**WRITES, "spike": S3_OBJECT}  # and an object outside gpubox's three prefixes, beyond any deployment
# Spec 3.4's "what it can't narrow" (Task 9 review M1): a sibling's copy count, any alarm's put and delete,
# application-autoscaling:*, every object under weights/, bundles/ and leases/, and bucket-level actions. Nothing else.
RESIDUAL = {
    ("ic", "sagemaker:UpdateInferenceComponentRuntimeConfig"),
    ("alarm", "cloudwatch:PutMetricAlarm"),
    ("alarm", "cloudwatch:DeleteAlarms"),
    *(("target", a) for a in TARGET),
    *((prefix, a) for prefix in ("weights", "bundles", "leases") for a in S3_OBJECT),
    ("bucket", "s3:ListBucket"),
}
# The rest of the role's policy, each for its reason: reads; DeleteLogGroup, asked for real above (the S8 probes);
# and what names no deployment's resource (the runtime role every apply passes, Application Auto Scaling's
# service-linked role, and a TagResource the role allows only inside a tagged registration: TAG_ALONE).
READS = {
    "sagemaker:List*",
    "sagemaker:DescribeEndpoint",
    "sagemaker:DescribeEndpointConfig",
    "sagemaker:DescribeModel",
    "sagemaker:DescribeInferenceComponent",
    "application-autoscaling:Describe*",
    "cloudwatch:DescribeAlarms",
    "logs:DescribeLogGroups",
    "logs:FilterLogEvents",
    "logs:GetLogEvents",
    "logs:DescribeLogStreams",
    "tag:GetResources",
    "servicequotas:GetServiceQuota",
    "servicequotas:GetAWSDefaultServiceQuota",
    # plan's digest pin (Task 13): reads of repositories, never a deployment's resource; plan's reads carry no session
    # policy, which grants none of them
    "ecr:DescribeImages",
    "ecr:BatchGetImage",
    "ecr:GetDownloadUrlForLayer",
    "sagemaker:DescribeTrainingJob",  # a training run's status, its plan and its down (M1c)
    "sagemaker:DescribeTrialComponent",
}
ASKED_FOR_REAL = {"logs:DeleteLogGroup", "logs:DeleteLogStream"}
NO_DEPLOYMENTS = {"iam:PassRole", "iam:CreateServiceLinkedRole", "application-autoscaling:TagResource"}
# the plans' approved type (the session pin), on both test lists and in CONTEXT; plan-only, never launched
PINNED = "ml.p4d.24xlarge"  # was ml.g6.xlarge (human 2026-11-17: the account has none)
CONTEXT = [  # what the role's conditions read, as gpubox's own requests carry it
    {"ContextKeyName": "aws:RequestTag/gpubox:app", "ContextKeyValues": ["test-sim"], "ContextKeyType": "string"},
    {"ContextKeyName": "aws:ResourceTag/gpubox:app", "ContextKeyValues": ["test-sim"], "ContextKeyType": "string"},
    {"ContextKeyName": "aws:RequestedRegion", "ContextKeyValues": [REGION], "ContextKeyType": "string"},
    {  # on both lists, AllowedInstanceTypes (an endpoint config's) and TrainInstanceTypes (a training job's)
        "ContextKeyName": "sagemaker:InstanceTypes",
        "ContextKeyValues": [PINNED],
        "ContextKeyType": "stringList",
    },
    # CreateTrainingJob's caps (TrainCreate), as train.job_entry's request carries them; EnableRemoteDebug is left
    # out of it, which BoolIfExists reads as false
    {"ContextKeyName": "sagemaker:MaxRuntimeInSeconds", "ContextKeyValues": ["7200"], "ContextKeyType": "numeric"},
    {"ContextKeyName": "sagemaker:NetworkIsolation", "ContextKeyValues": ["true"], "ContextKeyType": "boolean"},
    {"ContextKeyName": "sagemaker:KeepAlivePeriod", "ContextKeyValues": ["0"], "ContextKeyType": "numeric"},
    {"ContextKeyName": "sagemaker:EnableRemoteDebug", "ContextKeyValues": ["false"], "ContextKeyType": "boolean"},
    {
        "ContextKeyName": "application-autoscaling:service-namespace",
        "ContextKeyValues": ["sagemaker"],
        "ContextKeyType": "string",
    },
    {
        "ContextKeyName": "application-autoscaling:scalable-dimension",
        "ContextKeyValues": [DIM],
        "ContextKeyType": "string",
    },
]


def authorized(probe: str, code: str) -> bool:
    """Whether a probe's code shows IAM let it through (its kind is the name before the first `_`)."""
    return code in AUTHORIZED[probe.split("_", 1)[0]]


def record_path(env: Mapping[str, str], tracked: Path, local: Path) -> Path:
    """Where this run's record goes (pure): the tracked file only with GPUBOX_SPIKE_RECORD=1, else the ignored one."""
    return tracked if env.get(RECORD_SWITCH) == "1" else local


# Fields a run measures rather than decides: this run's own number, never the tracked one's. They are asserted as
# logic above (longest_chars <= MAX_CHARS, longest_packed_percent < 100), because a test that pins a measured value
# fails when the measurement moves and says nothing about whether the code is right (human, 2026-11-23).
MEASURED = {"run", "longest_chars", "longest_packed_percent"}


def record_diff(got: dict, tracked: dict | None) -> list[str]:
    """The decisions (not the measurements) where this run's record differs from the tracked one (pure)."""
    if tracked is None:
        return ["<no tracked record>"]
    return sorted(k for k in (set(got) | set(tracked)) - MEASURED if got.get(k) != tracked.get(k))


def _code(fn) -> str:
    try:
        fn()
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def _names(dep: str) -> dict[str, str]:
    return {"own": f"gpubox-{dep}", "sibling": f"gpubox-{dep}-x-d4e5f6", "foreign": "gpubox-other-abc123"}


def _keys(dep: str) -> dict[str, str]:
    """Made-up keys, one per prefix: gpubox's three shared ones and one outside them."""
    return {
        "weights": f"weights/test-{dep}-probe/missing",
        "bundles": f"bundles/test-{dep}-probe-missing.tar.gz",
        "leases": f"leases/weights/test-{dep}-probe/missing",
        "spike": f"spike/{dep}/missing",
    }


def _absent(admin, dep: str, bucket: str) -> None:
    """Read-only, before any probe: nothing a probe names exists, so the control (the role's full rights) changes
    nothing (never touch what this run didn't make)."""
    smc, logs, cw, s3 = (admin.client(c) for c in ("sagemaker", "logs", "cloudwatch", "s3"))
    for name in _names(dep).values():
        try:
            streams = logs.describe_log_streams(logGroupName=LOG_GROUP, logStreamNamePrefix=f"{name}-{JOB}/")
        except logs.exceptions.ResourceNotFoundException:  # no training job ever logged in the account
            streams = {"logStreams": []}
        assert not streams["logStreams"], name
        group = f"/aws/sagemaker/Endpoints/{name}"
        assert not [
            g for g in logs.describe_log_groups(logGroupNamePrefix=group)["logGroups"] if g["logGroupName"] == group
        ]
        assert _code(lambda name=name: smc.describe_endpoint(EndpointName=name)) == "ValidationException", name
        assert not cw.describe_alarms(AlarmNames=[f"{name}-wake-alarm"])["MetricAlarms"], name
    for key in _keys(dep).values():
        assert s3_object(s3, bucket, key) is None, key


def _probes(op, train_op, dep: str) -> dict[str, str]:
    """`op`: an apply's operator session; `train_op`: a training run's (its streams)."""
    smc, logs, cw, s3 = (op.client(c) for c in ("sagemaker", "logs", "cloudwatch", "s3"))

    def ic(name: str) -> str:
        return _code(
            lambda: smc.create_inference_component(
                InferenceComponentName=name,
                EndpointName=name,
                VariantName="AllTraffic",
                Specification={
                    "ModelName": f"{name}-00000000",
                    "ComputeResourceRequirements": {"MinMemoryRequiredInMb": 1024},
                },
                RuntimeConfig={"CopyCount": 1},
            )
        )

    def log_group(name: str) -> str:
        return _code(lambda: logs.delete_log_group(logGroupName=f"/aws/sagemaker/Endpoints/{name}"))

    def alarm(name: str) -> str:
        return _code(lambda: cw.delete_alarms(AlarmNames=[f"{name}-wake-alarm"]))

    def stream(name: str) -> str:
        stream_name = f"{name}-{JOB}/algo-1-1700000000"
        return _code(
            lambda: train_op.client("logs").delete_log_stream(logGroupName=LOG_GROUP, logStreamName=stream_name)
        )

    kinds = (("ic", ic), ("logs", log_group), ("alarm", alarm), ("stream", stream))
    out = {f"{kind}_{who}": fn(n) for kind, fn in kinds for who, n in _names(dep).items()}
    for prefix, key in _keys(dep).items():
        out[f"s3_{prefix}"] = _code(lambda key=key: s3.delete_object(Bucket=op.stack.bucket, Key=key))
    return out


def _resources(dep: str, bucket: str) -> dict[str, str]:
    """The ARN of deployment `dep`'s resource of each WRITES kind (made up: the simulator only decides)."""
    sm = f"arn:aws:sagemaker:{REGION}:{A}"
    return {
        "model": f"{sm}:model/gpubox-{dep}-0a1b2c3d",
        "endpoint-config": f"{sm}:endpoint-config/gpubox-{dep}-0a1b2c3d",
        "endpoint": f"{sm}:endpoint/gpubox-{dep}",
        "ic": f"{sm}:inference-component/gpubox-{dep}",
        "alarm": f"arn:aws:cloudwatch:{REGION}:{A}:alarm:gpubox-{dep}-wake-alarm",
        "log-group": f"arn:aws:logs:{REGION}:{A}:log-group:/aws/sagemaker/Endpoints/gpubox-{dep}",
        # Shaped like a real ID; IAM can't tell whose target it is (no resource-ID condition key, spec 9.7).
        "target": f"arn:aws:application-autoscaling:{REGION}:{A}:scalable-target/0000000000000000000000000000000000ff",
        "weights": f"arn:aws:s3:::{bucket}/weights/fastino--gliner2-base-v1/0000000000000000000000000000000000000000/x",
        "bundles": f"arn:aws:s3:::{bucket}/bundles/{'0' * 64}.tar.gz",
        "leases": f"arn:aws:s3:::{bucket}/leases/bundles/{'0' * 64}.tar.gz/{dep}",
        "bucket": f"arn:aws:s3:::{bucket}",
        "training-job": f"{sm}:training-job/gpubox-{dep}-{JOB}",
        "trial-component": f"{sm}:experiment-trial-component/gpubox-{dep}-{JOB}-aws-training-job",
    }


def _simulate(admin, role: str, resources: dict[str, str], boundary: str | None) -> dict[tuple[str, str], dict]:
    """(kind, action) -> the simulator's result for the role on that kind's resource, with `boundary` as its
    permissions boundary (the session policy) or none (the control)."""
    pager = admin.client("iam", config=harness.SIMULATOR).get_paginator("simulate_principal_policy")
    extra = {"PermissionsBoundaryPolicyInputList": [boundary]} if boundary else {}
    out = {}
    for kind, arn in resources.items():
        pages = pager.paginate(
            PolicySourceArn=role, ActionNames=list(ASKED[kind]), ResourceArns=[arn], ContextEntries=CONTEXT, **extra
        )
        out.update({(kind, r["EvalActionName"]): r for page in pages for r in page["EvaluationResults"]})
    return out


def _label(key: tuple[str, str]) -> str:
    return f"{key[0]} {key[1]}"


def _role_actions(admin) -> set[str]:
    doc = admin.client("iam").get_role_policy(RoleName="gpubox", PolicyName="gpubox")["PolicyDocument"]
    acts = [st.get("Action", []) for st in doc["Statement"] if st["Effect"] == "Allow"]
    return {a for x in acts for a in ([x] if isinstance(x, str) else x)}


def _pin(admin, op, run: str, bucket: str, policy: str, train_policy: str) -> dict:
    """One approval is one type: under the apply's session (pinned to PINNED) a second type the stack allows is refused.
    Hosting for real (an endpoint config doesn't bill; one IAM lets through is deleted at once); training and hosting
    again in the simulator (a real training job would bill), each with the control without the pin."""
    sm = op.client("sagemaker")
    name = f"gpubox-{run}-bbbbbbbb"
    real = _config(sm, name, run, [_variant("ml.c6i.xlarge")])
    if real == "allowed":
        sm.delete_endpoint_config(EndpointConfigName=name)
    base = f"arn:aws:sagemaker:{REGION}:{A}"
    res = {
        "sagemaker:CreateTrainingJob": f"{base}:training-job/gpubox-{run}-{JOB}",
        "sagemaker:CreateEndpointConfig": f"{base}:endpoint-config/gpubox-{run}-0a1b2c3d",
    }
    out = {"real_endpoint_config": real}
    for action, boundary, instance in (
        ("sagemaker:CreateTrainingJob", train_policy, "ml.c5.xlarge"),
        ("sagemaker:CreateEndpointConfig", policy, "ml.c6i.xlarge"),
    ):
        ctx = [c for c in CONTEXT if c["ContextKeyName"] != "sagemaker:InstanceTypes"] + [
            {
                "ContextKeyName": "sagemaker:InstanceTypes",
                "ContextKeyValues": [instance],
                "ContextKeyType": "stringList",
            }
        ]
        for label, extra in (("pinned", {"PermissionsBoundaryPolicyInputList": [boundary]}), ("control", {})):
            r = admin.client("iam", config=harness.SIMULATOR).simulate_principal_policy(
                PolicySourceArn=op.stack.role_arn,
                ActionNames=[action],
                ResourceArns=[res[action]],
                ContextEntries=ctx,
                **extra,
            )
            out[f"{action} {label}"] = r["EvaluationResults"][0]["EvalDecision"]
    return out


def _pinned(pin: dict) -> bool:
    """The pin refused the second type in every call, and the control (the role alone) let the simulated ones through."""
    sims = {k: v for k, v in pin.items() if k != "real_endpoint_config"}
    return pin["real_endpoint_config"] in DENIED and all(
        (v == "allowed") == k.endswith("control") for k, v in sims.items()
    )


@pytest.mark.aws
@pytest.mark.xdist_group("iam-sim")  # with the other simulator-heavy tests, on one worker: IAM throttles the simulator
def test_one_apply_reaches_only_its_deployment(t2, monkeypatch):
    run = harness.run_id("p6p")
    base = {"deployment": run, "region": REGION, "account": A, "instance_type": PINNED}
    # an apply's, and a training run's
    plan, train_plan = (
        hashed(base),
        hashed({**base, "target": TargetName.SAGEMAKER_TRAINING}),
    )
    result: dict = {"run": run, "enabled_at_run": session_policy.ENABLED}

    def session(p: dict):
        return aws.connect_operator(
            UserConfig.load(), p, Approval(run, p["plan_hash"], via="ui", at="2026-10-15T10:00:00Z")
        )

    try:
        monkeypatch.setattr(session_policy, "ENABLED", True)
        op = session(plan)
        bucket = op.stack.bucket
        _absent(t2.admin, run, bucket)
        result["policy"] = _probes(op, session(train_plan), run)
        monkeypatch.setattr(session_policy, "ENABLED", False)
        result["control"] = _probes(session(plan), session(train_plan), run)
        policy = session_policy.build(run, bucket=bucket, account=A, region=REGION, instance_type=PINNED)
        train_policy = session_policy.build(
            run, bucket=bucket, account=A, region=REGION, instance_type=PINNED, train=True
        )
        sim, ctl = {}, {}
        for who, dep in (("own", run), ("beyond", f"{run}-x-d4e5f6")):  # A's resources; B's, and outside gpubox's
            res = _resources(dep, bucket)
            if who == "beyond":
                res["spike"] = f"arn:aws:s3:::{bucket}/spike/x"
            runs = {k: v for k, v in res.items() if k in TRAIN_KINDS}
            apply = {k: v for k, v in res.items() if k not in TRAIN_KINDS}
            sim[who] = _simulate(t2.admin, op.stack.role_arn, apply, policy) | _simulate(
                t2.admin, op.stack.role_arn, runs, train_policy
            )
            ctl[who] = _simulate(t2.admin, op.stack.role_arn, res, None)
        result["simulated"] = {who: {_label(k): r["EvalDecision"] for k, r in sim[who].items()} for who in sim}
        result["simulated_control"] = {who: {_label(k): r["EvalDecision"] for k, r in ctl[who].items()} for who in ctl}
        reached = {k for k, r in sim["beyond"].items() if r["EvalDecision"] == "allowed"}
        result["residual"] = sorted(_label(k) for k in reached)
        refused = {
            k: r.get("PermissionsBoundaryDecisionDetail", {}) for k, r in sim["beyond"].items() if k not in reached
        }
        result["refused_by_the_policy_alone"] = sorted(
            _label(k) for k, d in refused.items() if d.get("AllowedByPermissionsBoundary") is False
        )
        boundary_only = len(result["refused_by_the_policy_alone"]) == len(refused)
        longest = "a" * 24 + "-0a1b2c"
        result["longest_chars"] = len(
            session_policy.build(longest, bucket=bucket, account=A, region=REGION, instance_type=PINNED)
        )
        # Review M6: STS counts the policy packed, not as text. The longest one gpubox builds (the longest ID and
        # type, a from-run deploy's run prefix), sent once in a plain AssumeRole that makes nothing: its packed size,
        # a percentage of STS's limit
        worst = session_policy.build(
            longest,
            bucket=bucket,
            account=A,
            region=REGION,
            instance_type=max(instances.load(), key=len),
            runs=f"runs/{longest}/gpubox-{longest}-{'0' * 8}/output/model/",
        )
        sts = aws_session.source_session(UserConfig.load().aws.profile, REGION).client("sts")
        sent = sts.assume_role(RoleArn=op.stack.role_arn, RoleSessionName=f"gpubox-{run}-packed", Policy=worst)
        result["longest_packed_percent"] = sent.get("PackedPolicySize")
        result["pin"] = _pin(t2.admin, op, run, bucket, policy, train_policy)
        pol, con = result["policy"], result["control"]
        result["passed"] = (  # what Task 23's gate test reads (s8-rerun.json's top-level `passed`)
            all(authorized(k, v) for k, v in con.items())
            and all(pol[k] in DENIED for k in NARROWED)
            and all(authorized(k, v) for k, v in pol.items() if k not in NARROWED)
            and all(r["EvalDecision"] == "allowed" for side in ctl.values() for r in side.values())
            and all(r["EvalDecision"] == "allowed" for r in sim["own"].values())
            and reached == RESIDUAL
            and boundary_only
            and result["longest_chars"] <= session_policy.MAX_CHARS
            and _pinned(result["pin"])
        )
    finally:
        result.setdefault("passed", False)  # an interrupted run's record still says it didn't pass
        tracked, local = EVIDENCE / RECORD, testenv.local_dir() / "evidence" / RECORD
        written = write_redacted(record_path(os.environ, tracked, local), result)  # redacted by value
        assert t2.reap(run) == []
    pol, con = result["policy"], result["control"]
    assert all(authorized(k, v) for k, v in con.items()), con  # the control: the role alone lets every probe through
    assert all(pol[k] in DENIED for k in NARROWED), pol  # only the session policy can have refused these
    assert all(authorized(k, v) for k, v in pol.items() if k not in NARROWED), pol  # own, and the residuals
    assert result["simulated_control"]["own"] == dict.fromkeys(result["simulated_control"]["own"], "allowed")
    assert result["simulated_control"]["beyond"] == dict.fromkeys(result["simulated_control"]["beyond"], "allowed")
    assert result["simulated"]["own"] == dict.fromkeys(result["simulated"]["own"], "allowed")
    assert reached == RESIDUAL, {
        "extra": sorted(map(_label, reached - RESIDUAL)),
        "missing": sorted(map(_label, RESIDUAL - reached)),
    }
    assert boundary_only, result["refused_by_the_policy_alone"]
    assert result["longest_chars"] <= session_policy.MAX_CHARS
    assert _pinned(result["pin"]), result["pin"]
    assert result["longest_packed_percent"] is not None and result["longest_packed_percent"] < 100, result
    # Every action the role allows is asked about here (a new write can't go unexamined), or is a read or names none,
    # or is a Bedrock right (W11's BedrockModelArns gives the test stack's role them; M2a's T2s ask them).
    asked = {a for acts in WRITES.values() for a in acts}
    assert _role_actions(t2.admin) == asked | READS | ASKED_FOR_REAL | NO_DEPLOYMENTS | BEDROCK
    assert result["passed"]
    if written != tracked:  # the tracked evidence stays what it was: this run must agree with it
        old = json.loads(tracked.read_text(encoding="utf-8")) if tracked.exists() else None
        diff = record_diff(json.loads(written.read_text(encoding="utf-8")), old)
        assert diff == [], (
            f"{diff} differ from docs/spikes/p6/{RECORD}; refresh it with {RECORD_SWITCH}=1 if intended ("
            "the tracked record predates the training writes and streams (bootstrap 0.11.0-draft, M1c Task 13): their "
            "keys are new until the first refresh, docs/testing.md Before the combined run)"
        )


def test_the_tracked_record_is_compared_by_its_decisions_and_never_by_a_measured_value_offline():
    """The working rule, as a test: a measured field that drifts must not fail the run, and a decision that changes
    must. Without this, re-adding a measurement to the comparison only shows up in a paid run (it did, 2026-11-23:
    longest_packed_percent, AWS's own PackedPolicySize, moved and failed an otherwise green test)."""
    tracked = {"run": "p6p-aaaaaa", "longest_chars": 1806, "longest_packed_percent": 38, "policy": {"a": "allowed"}}
    drifted = {**tracked, "run": "p6p-bbbbbb", "longest_chars": 1810, "longest_packed_percent": 41}
    assert record_diff(drifted, tracked) == []
    assert record_diff({**tracked, "policy": {"a": "AccessDenied"}}, tracked) == ["policy"]
    assert record_diff(tracked, None) == ["<no tracked record>"]


def test_the_asked_sets_are_the_templates_role_actions_offline():
    """Merge review IAM-1: the T2's check that every role action is asked about (or is a read, asked for real, or
    names no deployment) reads the deployed role; this holds the same sets to this checkout's template offline, so a
    template change that adds a write (InvokeEndpointWithResponseStream, the merge's) fails here first, not in the
    paid run."""
    from tests.unit.test_template import statements

    # with HasBedrock, as the test stack's role is (W11)
    allowed = {
        a
        for st in statements("Role")
        if st["Effect"] == "Allow"
        for a in ([st["Action"]] if isinstance(st["Action"], str) else st["Action"])
    }
    asked = {a for acts in WRITES.values() for a in acts}
    assert "sagemaker:InvokeEndpointWithResponseStream" in WRITES["endpoint"]
    expected = asked | READS | ASKED_FOR_REAL | NO_DEPLOYMENTS | BEDROCK
    assert allowed == expected, {
        "role-not-expected": sorted(allowed - expected),
        "expected-not-role": sorted(expected - allowed),
    }


def test_the_simulator_context_carries_every_key_the_roles_writes_read_offline():
    """The simulator decides on CONTEXT alone: a condition key a statement on an asked write reads that CONTEXT lacks
    makes gpubox's own request implicitDeny there, as 0.10.0-draft's sagemaker:ModelArn on CreateInferenceComponent
    did (removed 2026-10-17: SageMaker's own request failed it too). Held to this checkout's template offline."""
    from tests.unit.test_template import actions, statements

    asked = {a for acts in WRITES.values() for a in acts}
    read = {
        key
        for st in statements("Role", set())
        if actions(st) & asked
        for keys in (st.get("Condition") or {}).values()
        for key in keys
    }
    given = {c["ContextKeyName"] for c in CONTEXT}
    assert read <= given, sorted(read - given)
    assert "sagemaker:ModelArn" not in given  # gpubox's IC create is decided by its names and region only


def test_a_run_keeps_its_record_out_of_the_tree_unless_asked(tmp_path):
    """Every run writes its record, redacted, to the git-ignored .integration/evidence/, so the tree stays clean. Only
    GPUBOX_SPIKE_RECORD=1 (the Step 7 settling run) refreshes the tracked docs/spikes/p6 file."""
    tracked, local = tmp_path / "docs" / RECORD, tmp_path / ".integration" / "evidence" / RECORD
    assert record_path({}, tracked, local) == local
    assert record_path({"GPUBOX_SPIKE_RECORD": "0", "GPUBOX_SPIKE": "1"}, tracked, local) == local
    assert record_path({"GPUBOX_SPIKE_RECORD": "1"}, tracked, local) == tracked


def test_a_run_must_match_the_tracked_record_but_for_its_run_id():
    """Without the opt-in, this run's record must equal the tracked one in every field but `run` (each probe's code,
    each simulator decision, the residual, `passed`), so a regression fails loudly instead of dirtying the tree."""
    old: dict = {"run": "p6p-000000", "policy": {"ic_own": "ValidationException"}, "residual": ["bucket s3:ListBucket"]}
    old["passed"] = True
    assert record_diff({**old, "run": "p6p-111111"}, old) == []
    assert record_diff({**old, "policy": {"ic_own": "AccessDeniedException"}}, old) == ["policy"]
    assert record_diff({k: v for k, v in old.items() if k != "passed"}, old) == ["passed"]
    assert record_diff({**old, "extra": 1}, old) == ["extra"]
    assert record_diff(old, None) == ["<no tracked record>"]

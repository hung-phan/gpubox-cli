"""(l) M1b: can SageMaker's Inference Recommender (IR) or the newer CreateAIBenchmarkJob benchmark a gpubox deployment,
for a future opt-in `gpubox recommend --benchmark` (.scratch/sdd/ir-spike-design.md, steps A, B and C)?

The fixture is the pinned TEI CPU image serving BAAI/bge-small-en-v1.5 from the weights/ cache, with gpubox's TEI CPU
env for it (engine_env: the batch and queue for its float32 bytes, every compute pool bound to the IC's 2 cores, CLS
pooling) on a network-isolated Model whose weights are an uncompressed S3Prefix at /opt/ml/model, as render emits it.
One instance type only, ml.c6i.xlarge. In order:

- A: an `Advanced` IR job on that Model (`ModelName` + `ContainerConfig`, one `EndpointConfigurations` entry,
  `ResourceLimit` 1/1, two 120 s phases of 1-3 and 3-5 users, 512-token requests). A synchronous refusal of the
  role moves down a trust ladder (TRUST_RUNGS, each rung retried once a minute later), one of the framework down a
  framework ladder (none, OTHER, PYTORCH, PYTORCH 2.6). Never a `Default` job.
- B: the Model deployed as gpubox ships it (an endpoint with `ManagedInstanceScaling`, one IC reserving render.CPU_IC,
  scale to zero armed). B1: A's request plus `Endpoints` = that endpoint. B2, only when B1 is refused for autoscaling:
  the IC's scalable target deregistered, then once more.
- C: CreateAIBenchmarkJob on the same endpoint and IC, AIPerf in template mode (a Jinja body `{"inputs": <text>}`,
  concurrency 2, 100 requests, the model's tokenizer from S3). Its runner is a training job the service creates in this
  account as the benchmark role (run 1), capped to ml.c6i.xlarge by that role's policy and tracked like an endpoint.

IR names its own endpoints, so a watcher thread lists every endpoint, config and model created since the run began
and attributes one to this run only when IR's job names it, it carries this run's gpubox:app tag, or its Model is this
image digest on this bucket's weights (never another gpubox-* run's). It samples their instance counts, and stops the
jobs (then tears down) when the cost's upper bound passes $0.80 (cap $1.00), more than 2 instances or more than one IR
endpoint at once appear, or the spike passes 120 minutes; each job is stopped 40 minutes after it starts. The roles
SageMaker assumes come from a tagged per-run CloudFormation stack (`gpubox-test-<run>`), deleted in `finally` with its
roles verified gone. Everything else is tagged gpubox:app=test-<run> and torn down in `finally`: IR's leftovers and
log streams, the benchmark job and workload config, `sm.teardown(run)`; then a before/after inventory diff of
endpoints, configs, models, ICs and stacks, and CloudTrail's record of what the two roles did. SigV4 only: nothing
public. Writes docs/spikes/m1b/benchmark.json, redacted (no account IDs, ARNs or profile names).
Cost: ml.c6i.xlarge at $0.204/h; expected $0.30-0.41 (the design's estimate). Run 1 (m1bl-723d62, 13 min, about
$0.03) found the two harness bugs the trust ladder and the runner grants fix: its IR jobs were refused the role and
its benchmark runner was refused iam:PassRole."""

from __future__ import annotations

import contextlib
import io
import json
import re
import secrets
import statistics
import tarfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import BotoCoreError, ClientError

from gpubox.targets.sagemaker import engine_env as ee, render
from tests.harness import testenv
from tests.harness.engines_local import LONG_TEXT
from tests.reaper import reap as reaper
from tests.spike import sm
from tests.spike.perf.common import redact_cut, redact_text

OUT = Path("docs/spikes/m1b/benchmark.json")
TEI_RATES = Path("docs/spikes/te/tei-throughput.json")  # "cpu": the IC's measured rate (the fidelity baseline)
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
WEIGHTS_REPO = "weights/BAAI--bge-small-en-v1.5/"  # sm.stage's prefix for the fixture (any revision)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "config.json")
RATE = 0.204  # $/h, ml.c6i.xlarge, us-east-1 on-demand (tests/spike/perf/common.RATES)
CAP_USD, STOP_USD = 1.0, 0.80  # the brief's hard cap, and where a run stops (room for the teardown and run 1's $0.04)
BENCH_USD_H = 0.25  # an allowance for C's AIPerf runner while its job runs (whether it bills is unverified)
SLOTS = 2  # the instance slots this spike holds (aws_instances(2)): never more instances than this at once
JOB_WATCHDOG_S, SPIKE_WATCHDOG_S = 40 * 60, 120 * 60
POLL_S, WATCH_S = 30, 20
CLEANUP_WAIT_S = 600  # how long IR gets to delete what it made once its job ends, before the spike deletes the rest
STOP_WAIT_S = 900
METRICS_LAG_S = 180  # CloudWatch's lag before a job's last minutes are readable
IR_LOGS = "/aws/sagemaker/InferenceRecommendationsJobs"  # IR's log group and its metrics' namespace
# The framework ladder: ContainerConfig's Framework (and FrameworkVersion), tried in turn while IR refuses it before
# it makes anything. TEI is none of IR's four (TENSORFLOW, PYTORCH, XGBOOST, SAGEMAKER-SCIKIT-LEARN): PYTORCH is a label.
FRAMEWORKS: tuple[dict[str, str], ...] = (
    {},
    {"Framework": "OTHER"},
    {"Framework": "PYTORCH"},
    {"Framework": "PYTORCH", "FrameworkVersion": "2.6"},
)
IR_TERMINAL = {"COMPLETED", "FAILED", "STOPPED", "DELETED"}
BENCH_TERMINAL = {"Completed", "Failed", "Stopped"}
TRAFFIC = {
    "TrafficType": "PHASES",
    "Phases": [
        {"InitialNumberOfUsers": 1, "SpawnRate": 1, "DurationInSeconds": 120},
        {"InitialNumberOfUsers": 3, "SpawnRate": 1, "DurationInSeconds": 120},
    ],
}
PHASE_S = 120  # phase 1 is the warm-up; the percentiles are phase 2's minutes
STOPPING = {
    "MaxInvocations": 3000,
    "FlatInvocations": "Stop",
    "ModelLatencyThresholds": [{"Percentile": "P95", "ValueInMilliseconds": 5000}],
}
TEMPLATE = '{"inputs": {{ text|tojson }}}'  # C's payload: TEI's /invocations body
TEMPLATE_PATH = "/opt/ml/input/data/template/tei.jinja"  # the "template" channel's mount
RESPONSE_FIELD = "to_string([0][0])"  # JMESPath: the first value of TEI's first vector, as text
BENCH_REQUESTS, BENCH_CONCURRENCY = 100, 2
ARN = re.compile(r"arn:aws[\w:/.\-*]*")
ENV_NAMES = ("GPUBOX_AWS_PROFILE", "GPUBOX_AWS_RO_PROFILE", "GPUBOX_AWS_ADMIN_ROLE", "GPUBOX_AWS_ACCOUNT")


class CostCapError(RuntimeError):
    pass


def note(msg: str) -> None:
    """A progress line under `pytest -s` (the run takes about 90 minutes)."""
    print(f"[spike l {datetime.now(timezone.utc):%H:%M:%S}Z] {msg}", flush=True)


# ---- pure: evidence ------------------------------------------------------------------------------------------------


def _env_values() -> list[tuple[str, str]]:
    found = [(v, f"<{n[11:].lower()}>") for n in ENV_NAMES if len(v := testenv.get(n)) >= 5]
    return sorted(found, key=lambda p: -len(p[0]))  # the longest first: one value may hold another


def scrub(obj: Any) -> Any:
    """JSON-ready and redacted: no key ending in Arn, every ARN in a string replaced, `.env`'s account, profile and role
    values replaced, then account IDs and this machine's names (perf.common.redact_text)."""
    if isinstance(obj, dict):
        return {str(k): scrub(v) for k, v in obj.items() if not str(k).endswith("Arn")}
    if isinstance(obj, (list, tuple, set)):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        text = ARN.sub("<arn>", obj)  # the ARN first: redact_text breaks its account ID
        for value, placeholder in _env_values():
            text = text.replace(value, placeholder)
        return redact_text(text)
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return scrub(str(obj))  # datetimes


def client_error(e: ClientError) -> dict:
    err = e.response.get("Error", {})
    return {
        "http": e.response.get("ResponseMetadata", {}).get("HTTPStatusCode"),
        "code": err.get("Code"),
        "message": redact_cut(ARN.sub("<arn>", str(err.get("Message"))), 1200),
    }


def tei_env(weights_bytes: int) -> dict[str, str]:
    """gpubox's TEI CPU env for the fixture (engine_env.tei_env's keys for bge-small on the CPU IC): the batch and queue
    for its float32 bytes, every compute pool bound to the IC's 2 cores, and its selection's CLS pooling."""
    batch, queue = ee.tei_sizes(weights_bytes, "cpu")
    return {
        "HF_MODEL_ID": ee.WEIGHTS_DIR,
        **ee.OFFLINE,
        **ee.TEI_DEFAULTS,
        "MAX_CLIENT_BATCH_SIZE": str(batch),
        "MAX_CONCURRENT_REQUESTS": str(queue),
        **dict.fromkeys(ee.CPU_POOLS, ee.CPU_THREADS),
        "POOLING": "cls",
    }


def framework_refused(msg: str) -> bool:
    return "framework" in msg.lower()


def role_refused(msg: str) -> bool:
    return bool(re.search(r"assum|security ?token", msg, re.IGNORECASE))


def autoscaling_refused(msg: str) -> bool:
    return bool(re.search(r"auto ?scal|scalable|scaling", msg, re.IGNORECASE))


def endpoint_names(describe: dict, steps: list[dict]) -> set[str]:
    """Every endpoint name an IR job's Describe or steps give (what it benchmarked)."""
    names = {
        (r.get("EndpointConfiguration") or {}).get("EndpointName")
        for r in [*describe.get("InferenceRecommendations", []), *describe.get("EndpointPerformances", [])]
    }
    names |= {
        ((s.get("InferenceBenchmark") or {}).get("EndpointConfiguration") or {}).get("EndpointName") for s in steps
    }
    names |= {e.get("EndpointName") for e in (describe.get("InputConfig") or {}).get("Endpoints") or []}
    return {n for n in names if n}


def upper_minutes(counts: list[list], t_from: float, t_to: float) -> tuple[float, float]:
    """(observed, upper) instance-minutes of one endpoint from `t_from` to `t_to` given [t, instances or None] samples:
    `upper` bills max(1, the counts at each interval's ends) from its creation, `observed` the counts (None is 0)."""
    pts = sorted([p for p in counts if t_from <= p[0] <= t_to], key=lambda p: p[0])
    if not pts:
        return 0.0, (t_to - t_from) / 60
    obs, upper = 0.0, (pts[0][0] - t_from) / 60
    for (t1, n1), (t2, n2) in zip([*pts], [*pts[1:], [t_to, pts[-1][1]]], strict=True):
        dt = max(0.0, t2 - t1) / 60
        obs += dt * (n1 or 0)
        upper += dt * max(1, n1 or 0, n2 or 0)
    return obs, upper


def phase2(series: dict[str, list], start: datetime) -> list:
    """The per-minute points of a series that fall in phase 2 (the second PHASE_S of load after the invocations
    started; CloudWatch's minutes are aligned, so a minute counts when it starts within 30 s of phase 2 or inside it, ending at most 30 s past it)."""
    lo, hi = start + timedelta(seconds=PHASE_S - 30), start + timedelta(seconds=2 * PHASE_S - 30)
    return [p for p in series if lo <= datetime.fromisoformat(p[0]) < hi]


def cv(xs: list[float]) -> float | None:
    if len(xs) < 2 or not statistics.mean(xs):
        return None
    return round(statistics.pstdev(xs) / statistics.mean(xs), 3)


# ---- the roles SageMaker assumes: a tagged per-run CloudFormation stack ---------------------------------------------


def stack_name(run: sm.Run) -> str:
    return f"gpubox-test-{run.run_id}"


def role_names(run: sm.Run) -> tuple[str, str]:
    return f"gpubox-test-{run.run_id}-ir", f"gpubox-test-{run.run_id}-bench"


def _sub(text: str) -> dict:
    return {"Fn::Sub": text}


def _sm(kind: str, name: str) -> dict:
    return _sub(f"arn:${{AWS::Partition}}:sagemaker:${{AWS::Region}}:${{AWS::AccountId}}:{kind}/{name}")


BUCKET = "arn:${AWS::Partition}:s3:::gpubox-${AWS::AccountId}-${AWS::Region}"  # reaper.harness_bucket's name
LOGS = "arn:${AWS::Partition}:logs:${AWS::Region}:${AWS::AccountId}:log-group:/aws/sagemaker/*"
DLC_REPOS = ["arn:aws:ecr:*:763104351884:repository/*", "arn:aws:ecr:*:683313688378:repository/*"]


# The trust ladder, tried in turn while IR refuses the role before it makes anything (each refusal is synchronous and
# free). Run 1 (m1bl-723d62): IR refused `sts:AssumeRole` from sagemaker.amazonaws.com with and without
# aws:SourceAccount (403 AccessDenied, no AssumeRole event in this account's CloudTrail), while the AI benchmark service
# assumed the same trust two seconds later. So the next rungs add the session actions a service may need
# (sts:TagSession, sts:SetSourceIdentity), then the calling admin role as a principal (a service calling STS with the
# caller's own credentials; trusting the admin widens nothing: it can already do all the role can).
TRUST_RUNGS = ("service+session-actions+source-account", "service+session-actions", "service+session-actions+caller")
TRUST_ACTIONS = ["sts:AssumeRole", "sts:TagSession", "sts:SetSourceIdentity"]


def trust_statements(rung: str) -> list[dict]:
    svc: dict[str, Any] = {
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": TRUST_ACTIONS,
    }
    if rung.endswith("+source-account"):
        svc["Condition"] = {"StringEquals": {"aws:SourceAccount": {"Ref": "AWS::AccountId"}}}
    out = [svc]
    if rung.endswith("+caller"):
        admin = _sub(f"arn:${{AWS::Partition}}:iam::${{AWS::AccountId}}:role/{testenv.get('GPUBOX_AWS_ADMIN_ROLE')}")
        out.append({"Effect": "Allow", "Principal": {"AWS": admin}, "Action": TRUST_ACTIONS})
    return out


def roles_template(run: sm.Run, rung: str) -> dict:
    """Two roles SageMaker assumes, least privilege for this run: no AWS-managed policy. The IR role creates what IR
    names (it picks its own names, so creates are on any name of each kind) with the InstanceTypes Allow/Deny pair of
    bootstrap.yaml capping endpoint configs to ml.c6i.xlarge; it may delete only `sm-*` names (IR's, per its docs'
    example and log groups) and this run's gpubox-<run>* names; reads this run's spike/ objects and the fixture's
    weights; passes only gpubox-runtime and itself. The benchmark role reads and invokes this run's endpoint and IC only
    and writes only its output prefix. No account ID in the template (Fn::Sub), so it is recorded as it is."""
    mine, (ir, bench) = run.name(), role_names(run)
    trust = trust_statements(rung)
    kinds = ("model", "endpoint-config", "endpoint")
    spike = f"{BUCKET}/spike/{run.run_id}"
    logs = {
        "Sid": "Logs",
        "Effect": "Allow",
        "Resource": _sub(LOGS),
        "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
    }
    ecr_token = {"Sid": "EcrToken", "Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"}
    pulls = ["ecr:BatchCheckLayerAvailability", "ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage"]
    ir_policy = [
        {
            "Sid": "CreateWhatIrNames",
            "Effect": "Allow",
            "Action": ["sagemaker:CreateModel", "sagemaker:CreateEndpoint", "sagemaker:AddTags"],
            "Resource": [_sm(k, "*") for k in kinds],
        },
        {
            "Sid": "CreateEndpointConfigCapped",
            "Effect": "Allow",
            "Action": "sagemaker:CreateEndpointConfig",
            "Resource": _sm("endpoint-config", "*"),
            "Condition": {
                "ForAllValues:StringEquals": {"sagemaker:InstanceTypes": [sm.CPU_INSTANCE]},
                "Null": {"sagemaker:InstanceTypes": "false"},
            },
        },
        {
            "Sid": "InstanceTypeCap",
            "Effect": "Deny",
            "Action": "sagemaker:CreateEndpointConfig",
            "Resource": "*",
            "Condition": {"ForAnyValue:StringNotEquals": {"sagemaker:InstanceTypes": [sm.CPU_INSTANCE]}},
        },
        {
            "Sid": "InstanceTypePresent",
            "Effect": "Deny",
            "Action": "sagemaker:CreateEndpointConfig",
            "Resource": "*",
            "Condition": {"Null": {"sagemaker:InstanceTypes": "true"}},
        },
        {
            "Sid": "ReadAndInvoke",
            "Effect": "Allow",
            "Action": [
                "sagemaker:DescribeModel",
                "sagemaker:DescribeEndpoint",
                "sagemaker:DescribeEndpointConfig",
                "sagemaker:InvokeEndpoint",
                "sagemaker:ListTags",
            ],
            "Resource": [_sm(k, "*") for k in kinds],
        },
        {
            "Sid": "DeleteIrNamesAndThisRun",
            "Effect": "Allow",
            "Action": ["sagemaker:DeleteModel", "sagemaker:DeleteEndpointConfig", "sagemaker:DeleteEndpoint"],
            "Resource": [_sm(k, n) for k in kinds for n in ("sm-*", f"{mine}*")],
        },
        {
            "Sid": "ThisRunsIc",
            "Effect": "Allow",
            "Action": ["sagemaker:DescribeInferenceComponent", "sagemaker:InvokeEndpoint"],
            "Resource": _sm("inference-component", f"{mine}*"),
        },
        {
            "Sid": "PassOnlyRuntimeAndSelf",
            "Effect": "Allow",
            "Action": "iam:PassRole",
            "Resource": [
                _sub("arn:${AWS::Partition}:iam::${AWS::AccountId}:role/gpubox-runtime"),
                _sub(f"arn:${{AWS::Partition}}:iam::${{AWS::AccountId}}:role/{ir}"),
            ],
            "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}},
        },
        {
            "Sid": "ReadPayloadAndWeights",
            "Effect": "Allow",
            "Action": "s3:GetObject",
            "Resource": [_sub(f"{spike}/*"), _sub(f"{BUCKET}/{WEIGHTS_REPO}*")],
        },
        {
            "Sid": "ListPayloadAndWeights",
            "Effect": "Allow",
            "Action": "s3:ListBucket",
            "Resource": _sub(BUCKET),
            "Condition": {"StringLike": {"s3:prefix": [f"spike/{run.run_id}/*", f"{WEIGHTS_REPO}*"]}},
        },
        ecr_token,
        {"Sid": "PullDlcImages", "Effect": "Allow", "Action": pulls, "Resource": DLC_REPOS},
        logs,
        {
            "Sid": "Metrics",
            "Effect": "Allow",
            "Action": [
                "cloudwatch:PutMetricData",
                "cloudwatch:GetMetricData",
                "cloudwatch:GetMetricStatistics",
                "cloudwatch:ListMetrics",
            ],
            "Resource": "*",
        },
    ]
    capped = {
        "ForAllValues:StringEquals": {"sagemaker:InstanceTypes": [sm.CPU_INSTANCE]},
        "Null": {"sagemaker:InstanceTypes": "false"},
    }
    bench_policy = [
        # Run 1: the service assumes this role with a session policy naming CreateTrainingJob, Describe/Stop, AddTags,
        # iam:PassRole, the target's Describes and S3; its AIPerf runner is a training job in this account run as
        # this role. The runner is capped to ml.c6i.xlarge, as endpoint configs are.
        {
            "Sid": "RunnerTrainingJobCapped",
            "Effect": "Allow",
            "Action": "sagemaker:CreateTrainingJob",
            "Resource": _sm("training-job", "*"),
            "Condition": capped,
        },
        {
            "Sid": "RunnerTypeCap",
            "Effect": "Deny",
            "Action": "sagemaker:CreateTrainingJob",
            "Resource": "*",
            "Condition": {"ForAnyValue:StringNotEquals": {"sagemaker:InstanceTypes": [sm.CPU_INSTANCE]}},
        },
        {
            "Sid": "RunnerTypePresent",
            "Effect": "Deny",
            "Action": "sagemaker:CreateTrainingJob",
            "Resource": "*",
            "Condition": {"Null": {"sagemaker:InstanceTypes": "true"}},
        },
        {
            "Sid": "RunnerManage",
            "Effect": "Allow",
            "Action": ["sagemaker:DescribeTrainingJob", "sagemaker:StopTrainingJob", "sagemaker:AddTags"],
            "Resource": _sm("training-job", "*"),
        },
        {
            "Sid": "PassOnlySelf",
            "Effect": "Allow",
            "Action": "iam:PassRole",
            "Resource": _sub(f"arn:${{AWS::Partition}}:iam::${{AWS::AccountId}}:role/{bench}"),
            "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}},
        },
        {
            "Sid": "DescribeTarget",
            "Effect": "Allow",
            "Action": [
                "sagemaker:DescribeEndpoint",
                "sagemaker:DescribeEndpointConfig",
                "sagemaker:DescribeInferenceComponent",
                "sagemaker:DescribeModel",
                "sagemaker:ListTags",
            ],
            "Resource": [_sm(k, f"{mine}*") for k in (*kinds, "inference-component")],
        },
        {
            "Sid": "InvokeTarget",
            "Effect": "Allow",
            "Action": ["sagemaker:InvokeEndpoint", "sagemaker:InvokeEndpointWithResponseStream"],
            "Resource": [_sm(k, f"{mine}*") for k in ("endpoint", "inference-component")],
        },
        {"Sid": "ReadInputs", "Effect": "Allow", "Action": "s3:GetObject", "Resource": _sub(f"{spike}/bench/*")},
        {
            "Sid": "ListInputs",
            "Effect": "Allow",
            "Action": "s3:ListBucket",
            "Resource": _sub(BUCKET),
            "Condition": {"StringLike": {"s3:prefix": [f"spike/{run.run_id}/bench/*"]}},
        },
        {
            "Sid": "WriteOutput",
            "Effect": "Allow",
            "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
            "Resource": _sub(f"{spike}/bench/out/*"),
        },
        ecr_token,
        {
            "Sid": "PullRunnerImage",
            "Effect": "Allow",
            "Action": pulls,
            "Resource": _sub("arn:${AWS::Partition}:ecr:${AWS::Region}:*:repository/*"),
        },
        logs,
        {"Sid": "Metrics", "Effect": "Allow", "Action": "cloudwatch:PutMetricData", "Resource": "*"},
    ]

    def role(name: str, policy: list[dict]) -> dict:
        return {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "RoleName": name,
                "MaxSessionDuration": 3600,
                "AssumeRolePolicyDocument": {"Version": "2012-10-17", "Statement": trust},
                "Policies": [{"PolicyName": name, "PolicyDocument": {"Version": "2012-10-17", "Statement": policy}}],
                "Tags": run.tags(),
            },
        }

    return {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": f"gpubox spike L ({run.run_id}): the roles IR and the AI benchmark job assume. Test only.",
        "Resources": {"IrRole": role(ir, ir_policy), "BenchRole": role(bench, bench_policy)},
        "Outputs": {
            "IrRoleArn": {"Value": {"Fn::GetAtt": ["IrRole", "Arn"]}},
            "BenchRoleArn": {"Value": {"Fn::GetAtt": ["BenchRole", "Arn"]}},
        },
    }


STACK_WAIT = {"Delay": 10, "MaxAttempts": 90}


def put_stack(run: sm.Run, template: dict, create: bool) -> dict[str, str]:
    """Create (OnFailure DELETE) or update the run's roles stack, tagged gpubox:app=test-<run>; its outputs."""
    cfn = run.session.client("cloudformation")
    kw = {
        "StackName": stack_name(run),
        "TemplateBody": json.dumps(template),
        "Capabilities": ["CAPABILITY_NAMED_IAM"],
        "Tags": run.tags(),
    }
    if create:
        cfn.create_stack(**kw, OnFailure="DELETE")
        cfn.get_waiter("stack_create_complete").wait(StackName=stack_name(run), WaiterConfig=STACK_WAIT)
    else:
        cfn.update_stack(**kw)
        cfn.get_waiter("stack_update_complete").wait(StackName=stack_name(run), WaiterConfig=STACK_WAIT)
    time.sleep(15 if create else 30)  # IAM is eventually consistent: give a new or changed role a moment
    st = cfn.describe_stacks(StackName=stack_name(run))["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in st.get("Outputs", [])}


def delete_stack(run: sm.Run) -> dict:
    """Delete the run's roles stack (only by its name and this run's gpubox:app tag) and verify it and its roles are
    gone."""
    cfn, iam, name = run.session.client("cloudformation"), run.session.client("iam"), stack_name(run)
    try:
        st = cfn.describe_stacks(StackName=name)["Stacks"][0]
    except ClientError as e:
        if "does not exist" not in e.response["Error"].get("Message", ""):
            raise
        st = None
    out: dict[str, Any] = {"stack": "absent"}
    if st is not None:
        tags = {t["Key"]: t["Value"] for t in st.get("Tags", [])}
        if tags.get("gpubox:app") != run.app:
            raise RuntimeError(f"refusing to delete {name}: it doesn't carry gpubox:app={run.app}")
        t = time.time()
        cfn.delete_stack(StackName=name)
        cfn.get_waiter("stack_delete_complete").wait(StackName=name, WaiterConfig=STACK_WAIT)
        out = {"stack": "deleted", "delete_s": round(time.time() - t, 1)}
    left = []
    for role in role_names(run):
        try:
            iam.get_role(RoleName=role)
            left.append(role)
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchEntity":
                raise
    out["roles_left"] = left
    return out


# ---- inputs ---------------------------------------------------------------------------------------------------------


def upload_payload(run: sm.Run, bucket: str) -> str:
    """IR's SamplePayloadUrl: one .tar.gz of three request files, each gpubox's TEI body at the maximum length (TEI's
    AUTO_TRUNCATE cuts it at 512 tokens, the shape REF_IPS and tei-throughput.json's IC rate were measured at)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for i in range(3):
            data = json.dumps({"inputs": f"request {i}: {LONG_TEXT}"}).encode()
            info = tarfile.TarInfo(f"payload-{i}.json")
            info.size, info.mtime = len(data), int(time.time())
            tar.addfile(info, io.BytesIO(data))
    key = f"{run.prefix}ir/payload.tar.gz"
    run.session.client("s3").put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
    return f"s3://{bucket}/{key}"


def upload_bench_inputs(run: sm.Run, bucket: str, weights: str) -> dict:
    """C's inputs under spike/<run>/bench/: the Jinja template, and the model's tokenizer files copied from the cache."""
    s3, src = run.session.client("s3"), weights[len(f"s3://{bucket}/") :]
    copied, missing = [], []
    for f in TOKENIZER_FILES:
        try:
            s3.copy_object(
                Bucket=bucket,
                Key=f"{run.prefix}bench/tokenizer/{f}",
                CopySource={"Bucket": bucket, "Key": src + f},
                TaggingDirective="REPLACE",
                Tagging=f"gpubox:app={run.app}",
            )
            copied.append(f)
        except ClientError:
            missing.append(f)
    s3.put_object(Bucket=bucket, Key=f"{run.prefix}bench/template/tei.jinja", Body=TEMPLATE.encode())
    return {
        "template": f"s3://{bucket}/{run.prefix}bench/template/tei.jinja",
        "tokenizer": f"s3://{bucket}/{run.prefix}bench/tokenizer/",
        "out": f"s3://{bucket}/{run.prefix}bench/out/",
        "tokenizer_files": copied,
        "tokenizer_missing": missing,
    }


# ---- read-only inventory ------------------------------------------------------------------------------------------


INVENTORY = [
    ("endpoint", "list_endpoints", "Endpoints", "EndpointName"),
    ("endpoint-config", "list_endpoint_configs", "EndpointConfigs", "EndpointConfigName"),
    ("model", "list_models", "Models", "ModelName"),
    ("inference-component", "list_inference_components", "InferenceComponents", "InferenceComponentName"),
    ("ir-job", "list_inference_recommendations_jobs", "InferenceRecommendationsJobs", "JobName"),
    ("ai-benchmark-job", "list_ai_benchmark_jobs", "AIBenchmarkJobs", "AIBenchmarkJobName"),
    ("ai-workload-config", "list_ai_workload_configs", "AIWorkloadConfigs", "AIWorkloadConfigName"),
]
LIVE_STACKS = [
    "CREATE_IN_PROGRESS",
    "CREATE_FAILED",
    "CREATE_COMPLETE",
    "ROLLBACK_IN_PROGRESS",
    "ROLLBACK_FAILED",
    "ROLLBACK_COMPLETE",
    "DELETE_IN_PROGRESS",
    "DELETE_FAILED",
    "UPDATE_IN_PROGRESS",
    "UPDATE_COMPLETE_CLEANUP_IN_PROGRESS",
    "UPDATE_COMPLETE",
    "UPDATE_FAILED",
    "UPDATE_ROLLBACK_IN_PROGRESS",
    "UPDATE_ROLLBACK_FAILED",
    "UPDATE_ROLLBACK_COMPLETE_CLEANUP_IN_PROGRESS",
    "UPDATE_ROLLBACK_COMPLETE",
    "REVIEW_IN_PROGRESS",
    "IMPORT_IN_PROGRESS",
    "IMPORT_COMPLETE",
    "IMPORT_ROLLBACK_IN_PROGRESS",
    "IMPORT_ROLLBACK_FAILED",
    "IMPORT_ROLLBACK_COMPLETE",
]


def inventory(s, since: datetime) -> dict[str, set[str]]:
    """Every endpoint, endpoint config, model, IC, IR job, AI benchmark job, workload config and live stack in the
    account and region, and the training jobs made since `since`, by name (read-only list calls)."""
    smc, out = s.client("sagemaker"), {}
    for kind, op, key, name_key in INVENTORY:
        out[kind] = {r[name_key] for page in smc.get_paginator(op).paginate() for r in page[key]}
    pages = smc.get_paginator("list_training_jobs").paginate(CreationTimeAfter=since)
    out["training-job"] = {r["TrainingJobName"] for page in pages for r in page["TrainingJobSummaries"]}
    cfn = s.client("cloudformation")
    pages = cfn.get_paginator("list_stacks").paginate(StackStatusFilter=LIVE_STACKS)
    out["stack"] = {st["StackName"] for page in pages for st in page["StackSummaries"]}
    return out


def instances_in_use(s, instance: str) -> int:
    """Live, read-only: endpoint instances of this type running in the account now (as sm.gpu_quota_ok counts)."""
    smc, n = s.client("sagemaker"), 0
    for page in smc.get_paginator("list_endpoints").paginate():
        for ep in page["Endpoints"]:
            try:
                d = smc.describe_endpoint(EndpointName=ep["EndpointName"])
                cfg = smc.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            except ClientError:
                continue  # deleted between the list and the describe
            types = {pv["VariantName"]: pv.get("InstanceType") for pv in cfg["ProductionVariants"]}
            n += sum(
                v.get("CurrentInstanceCount") or 0
                for v in d.get("ProductionVariants", [])
                if types.get(v["VariantName"]) == instance
            )
    return n


def quotas(s) -> dict[str, float]:
    sq, out = s.client("service-quotas"), {}
    for page in sq.get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker"):
        for q in page["Quotas"]:
            n = q["QuotaName"]
            if re.search(r"recommend|benchmark", n, re.IGNORECASE) or n == f"{sm.CPU_INSTANCE} for endpoint usage":
                out[n] = q["Value"]
    return out


# ---- AWS: the watcher ------------------------------------------------------------------------------------------------


class Watch:
    """Every WATCH_S: the endpoints, configs and models created since the run began, each attributed to this run only
    with evidence (`why`); the instance counts of this run's endpoints and IR's; the cost's upper bound. It aborts
    (stopping the active jobs at once) past STOP_USD, past SLOTS instances, on more than one IR endpoint at once or an
    IR endpoint with more than one instance, or past SPIKE_WATCHDOG_S."""

    def __init__(self, run: sm.Run, model: str, image: str, weights: str, t0: float) -> None:
        self.smc = run.session.client("sagemaker")
        self.run, self.model, self.image, self.t0 = run, model, image, t0
        self.weights_root = weights.rsplit("/", 2)[0] + "/"  # s3://<bucket>/weights/BAAI--bge-small-en-v1.5/
        self.since = datetime.now(timezone.utc) - timedelta(minutes=5)
        self.ours: set[str] = set()  # this run's own endpoints (sm.create_endpoint)
        self.eps: dict[str, dict[str, Any]] = {}  # every tracked endpoint, ours and IR's
        self.configs: dict[str, dict[str, Any]] = {}  # IR's endpoint configs
        self.models: dict[str, dict[str, Any]] = {}  # IR's models
        self.rejected: set[str] = set()
        self.model_cache: dict[str, dict | None] = {}
        self.config_cache: dict[str, dict] = {}
        self.named: set[str] = set()  # endpoint names IR's jobs give
        self.job: str | None = None  # the IR job running now: what's new is attributed to it
        self.active: dict[str, str] = {}  # job name -> "ir" | "bench", stopped on an abort
        self.bench: list[list] = []  # [start, end or None] of C's job, for the runner allowance
        self.runners: dict[str, dict[str, Any]] = {}  # training jobs run as the benchmark role (C's AIPerf runner)
        self.bench_role = role_names(run)[1]
        self.abort: str | None = None
        self.errors: list[str] = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=120)

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as e:  # the guard must outlive any one bad sample: the next one tries again
                if len(self.errors) < 30:
                    self.errors.append(redact_cut(ARN.sub("<arn>", f"{round(time.time() - self.t0, 1)}: {e}"), 300))
            if self.abort is None:
                try:
                    self.abort = self.check()
                except Exception as e:
                    self.errors.append(redact_cut(f"check: {type(e).__name__}: {e}", 300))
                if self.abort is not None:
                    note(f"ABORT: {self.abort}")
                    self.stop_jobs()
            self.stop.wait(WATCH_S)

    def stop_jobs(self) -> None:
        for job, kind in list(self.active.items()):
            with contextlib.suppress(ClientError, BotoCoreError):
                if kind == "ir":
                    self.smc.stop_inference_recommendations_job(JobName=job)
                else:
                    self.smc.stop_ai_benchmark_job(AIBenchmarkJobName=job)

    # attribution

    def describe_model(self, name: str) -> dict | None:
        if name not in self.model_cache:
            try:
                self.model_cache[name] = self.smc.describe_model(ModelName=name)
            except ClientError:
                self.model_cache[name] = None
        return self.model_cache[name]

    def foreign(self, name: str) -> bool:
        """Another gpubox run's name: never this run's, never IR's."""
        return name.startswith("gpubox-") and not name.startswith(self.run.name())

    def model_why(self, m: dict) -> str | None:
        """Why a Model made since the run began is this run's: the spike's own, or the pinned TEI image by digest (a
        copy IR made of it; no other gpubox run's name ever gets here, `foreign`)."""
        if m.get("ModelName") == self.model:
            return "the spike's own Model"
        c = m.get("PrimaryContainer") or (m.get("Containers") or [{}])[0]
        src = ((c.get("ModelDataSource") or {}).get("S3DataSource") or {}).get("S3Uri") or c.get("ModelDataUrl") or ""
        if c.get("Image") != self.image:
            return None
        data = (
            "the fixture's weights in this bucket"
            if src.startswith(self.weights_root)
            else "other data"
            if src
            else "no data"
        )
        return f"the pinned TEI image by digest, on {data}"

    def model_record(self, m: dict) -> dict:
        c = m.get("PrimaryContainer") or (m.get("Containers") or [{}])[0]
        role = str(m.get("ExecutionRoleArn", "")).rsplit("/", 1)[-1]
        ir_role = role_names(self.run)[0]
        env = c.get("Environment") or {}
        return {
            "name": m["ModelName"],
            "created_s": round(m["CreationTime"].timestamp() - self.t0, 1),
            "why": self.model_why(m),
            "image_same": c.get("Image") == self.image,
            "model_data_source": (c.get("ModelDataSource") or {}).get("S3DataSource"),
            "model_data_url": bool(c.get("ModelDataUrl")),
            "additional_sources": len(c.get("AdditionalModelDataSources") or []),
            "network_isolation": m.get("EnableNetworkIsolation"),
            "execution_role": {"gpubox-runtime": "gpubox-runtime", ir_role: "the spike's IR role"}.get(role, "other"),
            "env_same_as_spike_model": env
            == (self.describe_model(self.model) or {}).get("PrimaryContainer", {}).get("Environment"),
            "env_keys": sorted(env),
        }

    def classify_endpoint(self, name: str) -> dict | None:
        e = self.smc.describe_endpoint(EndpointName=name)
        try:
            cfg = self.smc.describe_endpoint_config(EndpointConfigName=e["EndpointConfigName"])
        except ClientError:
            cfg = {"EndpointConfigName": e["EndpointConfigName"], "ProductionVariants": []}
        tags = {t["Key"]: t["Value"] for t in self.smc.list_tags(ResourceArn=e["EndpointArn"]).get("Tags", [])}
        why = None
        if name in self.named:
            why = "named by this run's IR job"
        elif tags.get("gpubox:app") == self.run.app:
            why = f"tagged gpubox:app={self.run.app}"
        models = [v["ModelName"] for v in cfg["ProductionVariants"] if v.get("ModelName")]
        for mn in models:
            m = self.describe_model(mn)
            w = self.model_why(m) if m else None
            if why is None and w:
                why = f"its Model: {w}"
            if m and w:
                self.models.setdefault(mn, {**self.model_record(m), "job": self.job})
        if why is None:
            return None
        self.configs.setdefault(str(cfg["EndpointConfigName"]), self.config_record(cfg))
        return {
            "kind": "ir",
            "name": name,
            "job": self.job,
            "why": why,
            "created_s": round(e["CreationTime"].timestamp() - self.t0, 1),
            "config": cfg["EndpointConfigName"],
            "models": models,
            "tags": tags,
            "counts": [],
            "statuses": [],
        }

    def config_record(self, cfg: dict) -> dict:
        return {
            "name": cfg["EndpointConfigName"],
            "job": self.job,
            "created_s": round(cfg["CreationTime"].timestamp() - self.t0, 1) if cfg.get("CreationTime") else None,
            "network_isolation": cfg.get("EnableNetworkIsolation"),
            "variants": [
                {
                    k: v.get(k)
                    for k in (
                        "VariantName",
                        "ModelName",
                        "InstanceType",
                        "InitialInstanceCount",
                        "ManagedInstanceScaling",
                        "ServerlessConfig",
                    )
                }
                for v in cfg.get("ProductionVariants", [])
            ],
        }

    def sweep_new(self) -> None:
        """Attribute the endpoints, configs and models made since `since` (never another gpubox run's)."""
        t = self.since
        for page in self.smc.get_paginator("list_endpoints").paginate(CreationTimeAfter=t):
            for r in page["Endpoints"]:
                n = r["EndpointName"]
                if n in self.eps or n in self.rejected or self.foreign(n):
                    continue
                if n == self.run.name() or n in self.ours:  # sm.create_endpoint's name: the run's own
                    self.eps[n] = {
                        "kind": "ours",
                        "name": n,
                        "job": None,
                        "counts": [],
                        "statuses": [],
                        "created_s": round(r["CreationTime"].timestamp() - self.t0, 1),
                    }
                    continue
                rec = self.classify_endpoint(n)
                if rec is None:
                    self.rejected.add(n)
                else:
                    self.eps[n] = rec
                    note(f"IR endpoint {n} ({rec['why']})")
        for page in self.smc.get_paginator("list_models").paginate(CreationTimeAfter=t):
            for r in page["Models"]:
                n = r["ModelName"]
                if n in self.models or n == self.model or f"m:{n}" in self.rejected or self.foreign(n):
                    continue
                m = self.describe_model(n)
                if m and self.model_why(m):
                    self.models[n] = {**self.model_record(m), "job": self.job}
                else:
                    self.rejected.add(f"m:{n}")
        for page in self.smc.get_paginator("list_endpoint_configs").paginate(CreationTimeAfter=t):
            for r in page["EndpointConfigs"]:
                n = r["EndpointConfigName"]
                if n in self.configs or self.foreign(n) or n == self.run.name("cfg"):
                    continue  # the run's own config (sm.create_endpoint_config) is sm.teardown's
                if n not in self.config_cache:  # a config never changes: one describe each
                    try:
                        self.config_cache[n] = self.smc.describe_endpoint_config(EndpointConfigName=n)
                    except ClientError:
                        continue
                cfg = self.config_cache[n]
                # checked again on every sample: its Model may be attributed only after it was first seen
                if any(v.get("ModelName") in self.models for v in cfg["ProductionVariants"]):
                    self.configs[n] = self.config_record(cfg)

    def sweep_runners(self) -> None:
        """The training jobs made since `since` that run as this run's benchmark role: C's runner (run 1's CloudTrail:
        the AI benchmark service creates one as the role it is given)."""
        for page in self.smc.get_paginator("list_training_jobs").paginate(CreationTimeAfter=self.since):
            for r in page["TrainingJobSummaries"]:
                n = r["TrainingJobName"]
                if n in self.runners or f"t:{n}" in self.rejected:
                    continue
                d = self.smc.describe_training_job(TrainingJobName=n)
                if str(d.get("RoleArn", "")).rsplit("/", 1)[-1] != self.bench_role:
                    self.rejected.add(f"t:{n}")
                    continue
                rc = d.get("ResourceConfig") or {}
                self.runners[n] = {
                    "kind": "runner",
                    "name": n,
                    "why": "a training job run as this run's benchmark role",
                    "created_s": round(d["CreationTime"].timestamp() - self.t0, 1),
                    "instance": rc.get("SelectedInstanceType") or rc.get("InstanceType"),
                    "instances": rc.get("InstanceCount") or 1,
                    "counts": [],
                    "statuses": [],
                }
                note(f"runner training job {n} ({self.runners[n]['instance']} x {self.runners[n]['instances']})")

    def snapshot(self) -> tuple[dict, dict, dict]:
        """Copies of the tracked endpoints, configs and models, safe to read while the thread runs."""
        with self.lock:
            return dict(self.eps), dict(self.configs), dict(self.models)

    def sample(self) -> None:
        with self.lock:
            for n in list(self.named - set(self.eps)):  # named by a job before the list shows it
                self.rejected.discard(n)
            self.sweep_new()
            self.sweep_runners()
            now = time.time()
            for n, rec in self.runners.items():
                if rec.get("gone_s") is not None:
                    continue
                d = self.smc.describe_training_job(TrainingJobName=n)
                status = f"{d['TrainingJobStatus']}/{d.get('SecondaryStatus')}"
                if not rec["statuses"] or rec["statuses"][-1][1] != status:
                    rec["statuses"].append([round(now - self.t0, 1), status])
                if d["TrainingJobStatus"] in reaper.TERMINAL:
                    rec["gone_s"] = round(now - self.t0, 1)
                    rec["counts"].append([now, 0])
                else:
                    rec["counts"].append([now, rec["instances"]])
            for n, rec in self.eps.items():
                if rec.get("gone_s") is not None:
                    continue
                try:
                    e = self.smc.describe_endpoint(EndpointName=n)
                except ClientError as err:
                    if sm.describe_gone(err.response.get("Error", {})):
                        rec["gone_s"] = round(now - self.t0, 1)
                        rec["counts"].append([now, 0])
                        continue
                    raise
                pvs = e.get("ProductionVariants") or []
                count = sum(v.get("CurrentInstanceCount") or 0 for v in pvs) if pvs else None
                rec["counts"].append([now, count])
                status = e["EndpointStatus"]
                if not rec["statuses"] or rec["statuses"][-1][1] != status:
                    rec["statuses"].append([round(now - self.t0, 1), status])

    # the guards

    def alive(self) -> list[dict]:
        return [r for r in [*self.eps.values(), *self.runners.values()] if r.get("gone_s") is None]

    def cost(self, now: float | None = None) -> dict:
        now = now or time.time()
        obs = upper = 0.0
        for r in [*self.eps.values(), *self.runners.values()]:
            start = self.t0 + max(0.0, r["created_s"])
            end = self.t0 + r["gone_s"] if r.get("gone_s") is not None else now
            o, u = upper_minutes(r["counts"], start, end)
            obs, upper = obs + o, upper + u
        # the allowance only while no runner is tracked (if attribution failed, the bound still counts C's job)
        bench_h = 0.0 if self.runners else sum(((b[1] or now) - b[0]) / 3600 for b in self.bench)
        return {
            "instance_minutes_observed": round(obs, 2),
            "instance_minutes_upper": round(upper, 2),
            "usd_observed": round(obs * RATE / 60, 3),
            "usd_upper": round(upper * RATE / 60 + bench_h * BENCH_USD_H, 3),
            "bench_runner_allowance_usd": round(bench_h * BENCH_USD_H, 3),
        }

    def check(self) -> str | None:
        with self.lock:
            alive = self.alive()
            spent = self.cost()["usd_upper"]
        latest = [max(1, (r["counts"][-1][1] if r["counts"] else 1) or 1) for r in alive]
        ir_alive = [r for r in alive if r["kind"] == "ir"]
        if spent > STOP_USD:
            return f"cost guard: upper bound ${spent:.2f} passed ${STOP_USD:.2f} (cap ${CAP_USD:.2f})"
        if sum(latest) > SLOTS:
            return f"instance guard: {sum(latest)} instances live, more than the {SLOTS} slots held"
        if len(ir_alive) > 1:
            return f"instance guard: {len(ir_alive)} IR endpoints live at once despite ResourceLimit 1/1"
        if any((r["counts"][-1][1] or 0) > 1 for r in ir_alive if r["counts"]):
            return "instance guard: an IR endpoint has more than one instance"
        if any(r.get("instance") not in {None, sm.CPU_INSTANCE} for r in alive if r["kind"] == "runner"):
            return "instance guard: C's runner is not on ml.c6i.xlarge"
        if time.time() - self.t0 > SPIKE_WATCHDOG_S:
            return f"watchdog: the spike passed {SPIKE_WATCHDOG_S // 60} minutes"
        return None


def guard(watch: Watch) -> None:
    if watch.abort:
        raise CostCapError(watch.abort)


def attempt(into: dict, key: str, fn) -> None:
    """One teardown step into `into[key]`: every step runs whatever the one before did; a failed one is recorded
    (redacted) and named in `into["errors"]`, which the test's last asserts refuse."""
    try:
        into[key] = fn()
    except Exception as e:
        into[key] = {"error": redact_cut(ARN.sub("<arn>", f"{type(e).__name__}: {e}"), 800)}
        into.setdefault("errors", []).append(key)


def sleep_guarded(watch: Watch, seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        guard(watch)
        time.sleep(min(5.0, max(0.0, end - time.time())))


# ---- AWS: IR jobs ---------------------------------------------------------------------------------------------------


def ir_request(
    run: sm.Run, job: str, role: str, model: str, payload: str, framework: dict[str, str], endpoint: str | None = None
) -> dict:
    container: dict[str, Any] = {
        "Domain": "NATURAL_LANGUAGE_PROCESSING",
        "Task": "OTHER",
        "SupportedEndpointType": "RealTime",
        "PayloadConfig": {"SamplePayloadUrl": payload, "SupportedContentTypes": ["application/json"]},
        "SupportedInstanceTypes": [sm.CPU_INSTANCE],
        "SupportedResponseMIMETypes": ["application/json"],
    }
    container.update(framework)
    inp: dict[str, Any] = {
        "ModelName": model,
        "JobDurationInSeconds": 1800,
        "TrafficPattern": TRAFFIC,
        "ResourceLimit": {"MaxNumberOfTests": 1, "MaxParallelOfTests": 1},
        "EndpointConfigurations": [{"InstanceType": sm.CPU_INSTANCE}],
        "ContainerConfig": container,
    }
    if endpoint:
        inp["Endpoints"] = [{"EndpointName": endpoint}]
    return {
        "JobName": job,
        "JobType": "Advanced",
        "RoleArn": role,
        "InputConfig": inp,
        "StoppingConditions": STOPPING,
        "Tags": run.tags(),
    }


def submit_ir(smc, watch: Watch, req: dict) -> dict:
    """One CreateInferenceRecommendationsJob: accepted (and active), or its exact synchronous error."""
    job = req["JobName"]
    cc = req["InputConfig"]["ContainerConfig"]
    out: dict[str, Any] = {
        "job": job,
        "framework": {k: cc[k] for k in ("Framework", "FrameworkVersion") if k in cc},
        "endpoints": req["InputConfig"].get("Endpoints"),
        "t_call": round(time.time() - watch.t0, 1),
    }
    t = time.time()
    try:
        smc.create_inference_recommendations_job(**req)
        out["accepted"] = True
        watch.job, watch.active[job] = job, "ir"
    except ClientError as e:
        out["accepted"], out["error"] = False, client_error(e)
    out["call_s"] = round(time.time() - t, 2)
    note(f"{job}: accepted={out['accepted']} {out.get('error', '')}")
    return out


def ir_steps(smc, job: str) -> list[dict]:
    steps = []
    for page in smc.get_paginator("list_inference_recommendations_job_steps").paginate(JobName=job):
        steps += page.get("Steps", [])
    return steps


def wait_ir(smc, watch: Watch, job: str, t_created: float) -> dict:
    """Poll the job until it ends; stop it JOB_WATCHDOG_S after its creation. Its status changes, run-relative."""
    timeline, last, stopped = [], None, False
    while True:
        guard(watch)
        d = smc.describe_inference_recommendations_job(JobName=job)
        steps = ir_steps(smc, job)
        with watch.lock:
            watch.named |= endpoint_names(d, steps)
        if d["Status"] != last:
            last = d["Status"]
            timeline.append([round(time.time() - watch.t0, 1), last])
            note(f"{job}: {last}")
        if last in IR_TERMINAL:
            watch.active.pop(job, None)
            return {"describe": d, "steps": steps, "timeline": timeline, "watchdog_stopped": stopped}
        if not stopped and time.time() - t_created > JOB_WATCHDOG_S:
            note(f"{job}: watchdog stop")
            with contextlib.suppress(ClientError):
                smc.stop_inference_recommendations_job(JobName=job)
            stopped = True
        if time.time() - t_created > JOB_WATCHDOG_S + STOP_WAIT_S:
            raise TimeoutError(f"{job} not over {STOP_WAIT_S}s after its watchdog stop")
        time.sleep(POLL_S)


def job_items(watch: Watch, job: str) -> list[dict]:
    """IR's endpoints, configs and models attributed to one job, as reaper items (never the run's own)."""
    eps, configs, models = watch.snapshot()
    items = [
        {"kind": "endpoint", "name": n, "arn": n} for n, r in eps.items() if r["kind"] == "ir" and r.get("job") == job
    ]
    items += [{"kind": "endpoint-config", "name": n, "arn": n} for n, r in configs.items() if r.get("job") == job]
    items += [
        {"kind": "model", "name": n, "arn": n} for n, r in models.items() if r.get("job") == job and n != watch.model
    ]
    return items


def ir_stream(job: str, stream: str) -> bool:
    """One of the job's streams in IR's log group: IR names them `<job>-<creation time>/<part>` (run 2,
    `...-a5-2026-10-16T20-02-20-646Z/execution`), never another job's (`<job>0-...` or a longer name)."""
    return bool(re.match(rf"{re.escape(job)}-\d{{4}}-\d\d-\d\dT[\d-]+Z/", stream))


def ir_log_items(s, job: str, endpoints: list[str]) -> list[dict]:
    """This job's streams in IR's log group, and the log groups of the endpoints IR made for it."""
    logs, items = s.client("logs"), []
    with contextlib.suppress(ClientError):
        for page in logs.get_paginator("describe_log_streams").paginate(
            logGroupName=IR_LOGS, logStreamNamePrefix=f"{job}-"
        ):
            items += [
                {"kind": "log-stream", "name": f"{IR_LOGS}:{st['logStreamName']}", "arn": st["logStreamName"]}
                for st in page["logStreams"]
                if ir_stream(job, st["logStreamName"])
            ]
    for ep in endpoints:
        group = f"/aws/sagemaker/Endpoints/{ep}"
        found = logs.describe_log_groups(logGroupNamePrefix=group)["logGroups"]
        items += [
            {"kind": "log-group", "name": g["logGroupName"], "arn": g["logGroupName"]}
            for g in found
            if g["logGroupName"] == group
        ]
    return items


def ir_log_lines(s, job: str, n: int = 80) -> list[str]:
    """The job's own log lines (execution and each endpoint's stream), oldest first, cut and redacted."""
    logs, lines = s.client("logs"), []
    try:
        kw = {"logGroupName": IR_LOGS, "logStreamNamePrefix": f"{job}-", "limit": 500}
        for page in logs.get_paginator("filter_log_events").paginate(**kw):
            lines += [
                f"{e['logStreamName'].split('/', 1)[-1]}: {e['message'].strip()}"
                for e in page["events"]
                if ir_stream(job, e["logStreamName"])
            ]
            if len(lines) >= 500:
                break
    except ClientError as e:
        return [json.dumps(client_error(e))]
    return [redact_cut(ARN.sub("<arn>", m), 400) for m in lines[:n]]


def ir_cleanup(s, watch: Watch, job: str) -> dict:
    """Once the job has ended: wait up to CLEANUP_WAIT_S for IR to delete what it made for the job (whether it cleans
    up after itself), then delete the rest as admin (only what was attributed to this job), verified gone."""
    t, rest = time.time(), job_items(watch, job)
    while time.time() - t < CLEANUP_WAIT_S:
        rest = [i for i in job_items(watch, job) if not reaper._gone(s, i)]
        if not rest:
            break
        time.sleep(20)
    out: dict[str, Any] = {
        "waited_s": round(time.time() - t, 1),
        "left_by_ir": [f"{i['kind']}:{i['name']}" for i in rest],
    }
    eps = [i["name"] for i in job_items(watch, job) if i["kind"] == "endpoint"]
    items = sorted(rest, key=lambda i: reaper.ORDER.index(i["kind"]))
    out["log_lines"] = ir_log_lines(s, job)  # read before the streams go
    logs = ir_log_items(s, job, eps)
    out["log_items"] = [i["name"] for i in logs]
    out["leftovers"] = [f"{i['kind']}:{i['name']}" for i in reaper.reap(s, items + logs, apply=True)]
    note(f"{job}: cleanup left_by_ir={out['left_by_ir']} leftovers={out['leftovers']}")
    return out


def ir_lineage(s, names: set[str], since: datetime) -> dict:
    """The lineage Contexts and Actions SageMaker made since the run began whose source is one of IR's resources for
    this run (SageMaker makes them for each endpoint and they outlive it, Task 9): found, then deleted and verified."""
    smc, items, want = s.client("sagemaker"), [], {n.lower() for n in names}
    for kind, op, key, nk, ak in (
        ("context", "list_contexts", "ContextSummaries", "ContextName", "ContextArn"),
        ("action", "list_actions", "ActionSummaries", "ActionName", "ActionArn"),
    ):
        for i, page in enumerate(smc.get_paginator(op).paginate(CreatedAfter=since)):
            for r in page[key]:
                src = str((r.get("Source") or {}).get("SourceUri", "")).lower().rsplit("/", 1)[-1]
                if src in want:
                    items.append({"kind": kind, "name": r[nk], "arn": r[ak], "source": src})
            if i >= 9:
                break
    left = reaper.reap(s, [dict(i) for i in items], apply=True)
    return {
        "found": [f"{i['kind']}:{i['name']} (of {i['source']})" for i in items],
        "leftovers": [f"{i['kind']}:{i['name']}" for i in left],
    }


def series(cw, ns: str, metric: str, dims: list[dict], stats: list[str], t_from: datetime, t_to: datetime) -> dict:
    """Per-minute points [iso, value] of one metric, for each statistic."""
    q = [
        {
            "Id": f"m{i}",
            "ReturnData": True,
            "MetricStat": {
                "Metric": {"Namespace": ns, "MetricName": metric, "Dimensions": dims},
                "Period": 60,
                "Stat": st,
            },
        }
        for i, st in enumerate(stats)
    ]
    r = cw.get_metric_data(MetricDataQueries=q, StartTime=t_from, EndTime=t_to, ScanBy="TimestampAscending")
    by_id = {res["Id"]: res for res in r["MetricDataResults"]}
    return {
        st: [
            [ts.isoformat(), round(v, 3)]
            for ts, v in zip(by_id[f"m{i}"]["Timestamps"], by_id[f"m{i}"]["Values"], strict=True)
        ]
        for i, st in enumerate(stats)
    }


def metrics_for(cw, ns: str, dim: dict, t_from: datetime, t_to: datetime, limit: int = 12) -> list[dict]:
    """Every metric of a namespace with this dimension, per minute: latency as p50/p95/p99 (and the mean), counts as
    sums, utilisation as mean and max."""
    out = []
    found = [
        m for page in cw.get_paginator("list_metrics").paginate(Namespace=ns, Dimensions=[dim]) for m in page["Metrics"]
    ]
    for m in found[:limit]:
        name = m["MetricName"]
        if "Latency" in name:
            stats = ["p50", "p95", "p99", "Average", "SampleCount"]
        elif "Utilization" in name:
            stats = ["Average", "Maximum"]
        else:
            stats = ["Sum", "Maximum"]
        dims = {d["Name"]: d["Value"] for d in m["Dimensions"]}
        out.append({"metric": name, "dims": dims, "series": series(cw, ns, name, m["Dimensions"], stats, t_from, t_to)})
    return out


def ir_summary(s, watch: Watch, att: dict, ic_rate_min: float) -> None:
    """A finished job's evidence into `att`: Describe's results, the steps, CloudWatch's client metrics (phase 2's
    minutes) and the IR endpoint's own, the fidelity ratio and the job's log lines."""
    d, steps = att.pop("describe"), att.pop("steps")
    att["status"], att["failure_reason"] = d["Status"], d.get("FailureReason")
    att["created"], att["completed"] = d.get("CreationTime"), d.get("CompletionTime")
    att["job_s"] = round(
        (d.get("CompletionTime") or d["LastModifiedTime"]).timestamp() - d["CreationTime"].timestamp(), 1
    )
    att["recommendations"] = d.get("InferenceRecommendations", [])
    att["endpoint_performances"] = d.get("EndpointPerformances", [])
    att["input_config_echo"] = d.get("InputConfig")
    att["steps"] = steps
    starts = [((st.get("InferenceBenchmark") or {}).get("InvocationStartTime")) for st in steps]
    ends = [((st.get("InferenceBenchmark") or {}).get("InvocationEndTime")) for st in steps]
    t_from = min([x for x in starts if x] or [d["CreationTime"]]) - timedelta(minutes=2)
    t_to = max([x for x in ends if x] or [d.get("CompletionTime") or d["LastModifiedTime"]]) + timedelta(minutes=2)
    wait = METRICS_LAG_S - (time.time() - t_to.timestamp())
    if wait > 0:
        sleep_guarded(watch, wait)
    cw = s.client("cloudwatch")
    att["client_metrics"] = metrics_for(cw, IR_LOGS, {"Name": "JobName", "Value": att["job"]}, t_from, t_to)
    eps = [n for n, r in watch.snapshot()[0].items() if r["kind"] == "ir" and r.get("job") == att["job"]]
    att["ir_endpoint_metrics"] = {
        ep: metrics_for(cw, ns, {"Name": "EndpointName", "Value": ep}, t_from, t_to, limit=8)
        for ep in eps
        for ns in ("AWS/SageMaker", "/aws/sagemaker/Endpoints")
    }
    start = next((x for x in starts if x), None)
    if start is not None:
        p2: dict[str, Any] = {"from": start + timedelta(seconds=PHASE_S), "to": start + timedelta(seconds=2 * PHASE_S)}
        for m in att["client_metrics"]:
            for st, pts in m["series"].items():
                pts2 = phase2(pts, start)
                p2[f"{m['metric']}.{st}"] = [v for _, v in pts2]
        inv = p2.get("ClientInvocations.Sum") or []
        p2["invocations_per_min_cv"] = cv(inv)
        att["phase2"] = p2
    best = max((r.get("Metrics", {}).get("MaxInvocations") or 0 for r in att["recommendations"]), default=0)
    att["fidelity"] = {
        "ir_max_invocations_per_min": best or None,
        "ic_inputs_per_min": round(ic_rate_min, 1),
        "ratio_to_ic": round(best / ic_rate_min, 2) if best else None,
        "note": "IR's classic variant has the whole 4-vCPU instance, the IC reserves 2; gpubox's env binds TEI's "
        "pools to 2 threads either way. One input per request here; the IC rate was measured with full batches.",
    }


EVIDENCE_ERRORS = (ClientError, BotoCoreError, KeyError, TypeError, ValueError, IndexError)


def run_ir(s, watch: Watch, req: dict, ic_rate_min: float) -> dict:
    """One IR job: submit it; once accepted, wait for its end, its cleanup (IR's, then the spike's), and its evidence.
    What's new while it runs is attributed to it until its cleanup is over."""
    smc = s.client("sagemaker")
    att = submit_ir(smc, watch, req)
    if not att["accepted"]:
        return att
    try:
        att.update(wait_ir(smc, watch, att["job"], time.time()))
        att["cleanup"] = ir_cleanup(s, watch, att["job"])
    finally:
        watch.job = None
    try:
        ir_summary(s, watch, att, ic_rate_min)
    except EVIDENCE_ERRORS as e:  # evidence only: the run goes on
        att["summary_error"] = redact_cut(ARN.sub("<arn>", f"{type(e).__name__}: {e}"), 600)
    eps, configs, models = watch.snapshot()
    att["ir_resources"] = {
        "endpoints": [
            {k: v for k, v in r.items() if k != "counts"}
            | {"max_instances": max([c[1] or 0 for c in r["counts"]] or [0])}
            for r in eps.values()
            if r.get("job") == att["job"]
        ],
        "configs": [r for r in configs.values() if r.get("job") == att["job"]],
        "models": [r for r in models.values() if r.get("job") == att["job"]],
    }
    return att


def wait_ir_over(smc, job: str) -> str:
    """In teardown: wait (no guard) up to STOP_WAIT_S for a stopped IR job to end; its last status."""
    t, status = time.time(), "?"
    while time.time() - t < STOP_WAIT_S:
        status = smc.describe_inference_recommendations_job(JobName=job)["Status"]
        if status in IR_TERMINAL:
            break
        time.sleep(15)
    return status


def wait_endpoint(run: sm.Run, watch: Watch, ep: str, deadline_s: int = 1800) -> float:
    """sm.wait_endpoint, with the watcher's guard on every poll."""
    smc, t = run.session.client("sagemaker"), time.time()
    while time.time() - t < deadline_s:
        guard(watch)
        d = smc.describe_endpoint(EndpointName=ep)
        if d["EndpointStatus"] == "InService":
            return round(time.time() - t, 1)
        if d["EndpointStatus"] == "Failed":
            raise RuntimeError(f"endpoint failed: {d.get('FailureReason')}")
        time.sleep(15)
    raise TimeoutError(f"endpoint {ep} not InService after {deadline_s}s")


def wait_ic(run: sm.Run, watch: Watch, ic: str, deadline_s: int = 1500) -> float:
    """sm.wait_ic, with the watcher's guard on every poll."""
    smc, t = run.session.client("sagemaker"), time.time()
    while time.time() - t < deadline_s:
        guard(watch)
        d = smc.describe_inference_component(InferenceComponentName=ic)
        if d["InferenceComponentStatus"] == "InService":
            return round(time.time() - t, 1)
        if d["InferenceComponentStatus"] == "Failed":
            raise RuntimeError(f"IC failed: {d.get('FailureReason')}\n{sm.tail_logs(run, ic)}")
        time.sleep(15)
    raise TimeoutError(f"IC {ic} not InService after {deadline_s}s")


def why_refused(att: dict) -> str:
    if not att["accepted"]:
        return str(att["error"].get("message", ""))
    return str(att.get("failure_reason") or "") if att.get("status") == "FAILED" else ""


def made_endpoints(att: dict) -> bool:
    return bool((att.get("ir_resources") or {}).get("endpoints"))


# ---- AWS: the benchmark job (C) -------------------------------------------------------------------------------------


def bench_spec(tokenizer: str) -> dict:
    return {
        "benchmark": {"type": "aiperf"},
        "parameters": {
            "concurrency": BENCH_CONCURRENCY,
            "request_count": BENCH_REQUESTS,
            "streaming": False,
            "tokenizer": tokenizer,
            "prompt_input_tokens_mean": 512,
            "output_tokens_mean": 1,
            "extra_inputs": f"payload_template:{TEMPLATE_PATH} response_field:{RESPONSE_FIELD}",
        },
    }


def bench_outputs(s, bucket: str, prefix: str) -> dict:
    """What the job wrote under its output prefix: every key and size; the JSON files inside output.tar.gz (their
    names, the summary metrics, the first parsed responses)."""
    s3 = s.client("s3")
    out: dict[str, Any] = {"objects": [], "archive": {}}
    objs = [
        o
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for o in page.get("Contents", [])
    ]
    out["objects"] = [{"key": o["Key"][len(prefix) :], "bytes": o["Size"]} for o in objs]
    for o in objs:
        if not o["Key"].endswith(".tar.gz") or o["Size"] > 50_000_000:
            continue
        body = s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read()
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            out["archive"][o["Key"][len(prefix) :]] = [{"name": m.name, "bytes": m.size} for m in members]
            for m in members:
                if not m.name.endswith(".json") or m.size > 20_000_000:
                    continue
                f = tar.extractfile(m)
                if f is None:
                    continue
                try:
                    doc = json.loads(f.read())
                except ValueError:
                    continue
                base = m.name.rsplit("/", 1)[-1]
                if base == "outputs.json":
                    data = doc.get("data", []) if isinstance(doc, dict) else []
                    out["outputs_sample"] = [
                        {"response_text": redact_cut(r.get("response_text"), 80), "metrics": r.get("metrics")}
                        for r in data[:3]
                    ]
                    out["outputs_n"] = len(data)
                elif base == "inputs.json":
                    data = doc.get("data", []) if isinstance(doc, dict) else []
                    out["inputs_n"] = len(data)
                    out["inputs_sample"] = redact_cut(json.dumps(data[:1]), 600)
                else:
                    out.setdefault("summaries", {})[m.name] = summary_metrics(doc)
    return out


def summary_metrics(doc: Any) -> Any:
    """An AIPerf summary, kept small: each metric's avg, p50, p90, p99, min, max, std and unit; other scalars as is."""
    if isinstance(doc, dict):
        keys = {"avg", "p50", "p90", "p95", "p99", "min", "max", "std", "unit"}
        if keys & set(doc):
            return {k: doc[k] for k in sorted(keys & set(doc))}
        return {
            k: summary_metrics(v)
            for k, v in list(doc.items())[:80]
            if isinstance(v, (dict, int, float, bool)) or (isinstance(v, str) and len(v) < 200)
        }
    return doc


def ic_metrics(s, ic: str, t_from: datetime, t_to: datetime) -> list[dict]:
    return metrics_for(
        s.client("cloudwatch"), "AWS/SageMaker", {"Name": "InferenceComponentName", "Value": ic}, t_from, t_to
    )


def bench_logs(s, out_cfg: dict, n: int = 60) -> list[str]:
    cwl = (out_cfg or {}).get("CloudWatchLogs") or {}
    group, stream = cwl.get("LogGroupName") or cwl.get("LogGroup"), cwl.get("LogStreamName") or cwl.get("LogStream")
    if not group:
        return []
    kw: dict[str, Any] = {"logGroupName": group, "limit": 300}
    if stream:
        kw["logStreamNamePrefix"] = stream
    try:
        evs = s.client("logs").filter_log_events(**kw)["events"]
    except ClientError as e:
        return [json.dumps(client_error(e))]
    return [redact_cut(ARN.sub("<arn>", e["message"].strip()), 400) for e in evs[-n:]]


def wake_ic(run: sm.Run, watch: Watch, ep: str, ic: str) -> dict:
    """Before C: one copy serving (the scale-to-zero policy may have taken it in the idle time)."""
    smc, out = run.session.client("sagemaker"), {}
    copies = sm.ic_copies(run, ic)
    out["copies_before"] = copies
    if copies == 0:
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        sm.settle_ic(run, ic, deadline_s=1500)
    t = time.time()
    while time.time() - t < 900 and sm.invoke(run, ep, ic, {"inputs": "wake"})[0] != 200:
        guard(watch)
        time.sleep(15)
    out["ready_s"] = round(time.time() - t, 1)
    return out


def run_bench(s, run: sm.Run, watch: Watch, ep: str, ic: str, role: str, inputs: dict, bucket: str) -> dict:
    smc = s.client("sagemaker")
    out: dict[str, Any] = {"spec": bench_spec(inputs["tokenizer"])}
    wl, job = run.name("wl"), run.name("bench")
    try:
        smc.create_ai_workload_config(
            AIWorkloadConfigName=wl,
            DatasetConfig={
                "InputDataConfig": [
                    {"ChannelName": "template", "DataSource": {"S3DataSource": {"S3Uri": inputs["template"]}}}
                ]
            },
            AIWorkloadConfigs={"WorkloadSpec": {"Inline": json.dumps(out["spec"])}},
            Tags=run.tags(),
        )
        out["workload_config"] = {"name": wl, "accepted": True}
    except ClientError as e:
        out["workload_config"] = {"name": wl, "accepted": False, "error": client_error(e)}
        return out
    t_call = time.time()
    try:
        smc.create_ai_benchmark_job(
            AIBenchmarkJobName=job,
            BenchmarkTarget={"Endpoint": {"Identifier": ep, "InferenceComponents": [{"Identifier": ic}]}},
            OutputConfig={"S3OutputLocation": inputs["out"]},
            AIWorkloadConfigIdentifier=wl,
            RoleArn=role,
            Tags=run.tags(),
        )
        job_out: dict[str, Any] = {"name": job, "accepted": True, "t_call": round(t_call - watch.t0, 1)}
        out["job"] = job_out
        watch.active[job] = "bench"
        watch.bench.append([t_call, None])
    except ClientError as e:
        out["job"] = {"name": job, "accepted": False, "error": client_error(e)}
        return out
    note(f"{job}: accepted")
    timeline, last, stopped = [], None, False
    try:
        while True:
            guard(watch)
            d = smc.describe_ai_benchmark_job(AIBenchmarkJobName=job)
            if d["AIBenchmarkJobStatus"] != last:
                last = d["AIBenchmarkJobStatus"]
                timeline.append([round(time.time() - watch.t0, 1), last])
                note(f"{job}: {last}")
            if last in BENCH_TERMINAL:
                break
            if not stopped and time.time() - t_call > JOB_WATCHDOG_S:
                with contextlib.suppress(ClientError):
                    smc.stop_ai_benchmark_job(AIBenchmarkJobName=job)
                stopped = True
            if time.time() - t_call > JOB_WATCHDOG_S + STOP_WAIT_S:
                raise TimeoutError(f"{job} not over {STOP_WAIT_S}s after its watchdog stop")
            time.sleep(POLL_S)
    finally:
        watch.bench[-1][1] = time.time()
        watch.active.pop(job, None)
    job_out.update(
        status=last,
        failure_reason=d.get("FailureReason"),
        timeline=timeline,
        watchdog_stopped=stopped,
        describe={k: v for k, v in d.items() if k != "ResponseMetadata"},
    )
    sleep_guarded(watch, WATCH_S + 5)  # one more watcher sample: a runner made in the last seconds is attributed
    try:
        out["runner"] = [runner_summary(s, n) for n in sorted(watch.runners)]
    except EVIDENCE_ERRORS as e:
        out["runner_error"] = redact_cut(ARN.sub("<arn>", f"{type(e).__name__}: {e}"), 600)
    started, ended = d.get("StartTime") or d["CreationTime"], d.get("EndTime") or datetime.now(timezone.utc)
    out["job"]["run_s"] = round(ended.timestamp() - started.timestamp(), 1)
    for key, fetch in (
        ("outputs", lambda: bench_outputs(s, bucket, inputs["out"][len(f"s3://{bucket}/") :])),
        ("log_lines", lambda: bench_logs(s, d.get("OutputConfig") or {})),
    ):
        try:
            out[key] = fetch()
        except (*EVIDENCE_ERRORS, tarfile.TarError) as e:  # evidence only: the run goes on
            out[f"{key}_error"] = redact_cut(ARN.sub("<arn>", f"{type(e).__name__}: {e}"), 600)
    wait = METRICS_LAG_S - (time.time() - ended.timestamp())
    if wait > 0:
        sleep_guarded(watch, wait)
    try:
        out["ic_metrics"] = ic_metrics(s, ic, started - timedelta(minutes=2), ended + timedelta(minutes=2))
    except EVIDENCE_ERRORS as e:
        out["ic_metrics_error"] = redact_cut(ARN.sub("<arn>", f"{type(e).__name__}: {e}"), 600)
    return out


def runner_summary(s, name: str) -> dict:
    """C's runner training job as the service made it: its type, image, channels, output, timings and tags."""
    smc = s.client("sagemaker")
    d = smc.describe_training_job(TrainingJobName=name)
    alg = d.get("AlgorithmSpecification") or {}
    return {
        "name": name,
        "status": d["TrainingJobStatus"],
        "failure_reason": d.get("FailureReason"),
        "resource_config": d.get("ResourceConfig"),
        "image": alg.get("TrainingImage"),
        "input_mode": alg.get("TrainingInputMode"),
        "channels": [
            {"name": c["ChannelName"], "s3": ((c.get("DataSource") or {}).get("S3DataSource") or {}).get("S3Uri")}
            for c in d.get("InputDataConfig", [])
        ],
        "output": (d.get("OutputDataConfig") or {}).get("S3OutputPath"),
        "stopping": d.get("StoppingCondition"),
        "network_isolation": d.get("EnableNetworkIsolation"),
        "vpc": bool(d.get("VpcConfig")),
        "environment_keys": sorted(d.get("Environment") or {}),
        "hyperparameter_keys": sorted(d.get("HyperParameters") or {}),
        "billable_s": d.get("BillableTimeInSeconds"),
        "training_s": d.get("TrainingTimeInSeconds"),
        "transitions": [
            {"status": x.get("Status"), "start": x.get("StartTime"), "message": redact_cut(x.get("StatusMessage"), 200)}
            for x in d.get("SecondaryStatusTransitions", [])
        ],
        "tags": {x["Key"]: x["Value"] for x in smc.list_tags(ResourceArn=d["TrainingJobArn"]).get("Tags", [])},
    }


def runner_cleanup(s, watch: Watch) -> dict:
    """C's runner training jobs (attributed by their role): stopped if running, deleted once terminal, with their trial
    components and their streams in the shared training log group, each verified gone (the reaper's kinds)."""
    logs, items = s.client("logs"), []
    for n in sorted(watch.runners):
        items += [
            {"kind": "training-job", "name": n, "arn": n},
            {"kind": "trial-component", "name": n + reaper.TRIAL_COMPONENT_SUFFIX, "arn": n},
        ]
        with contextlib.suppress(ClientError):
            pages = logs.get_paginator("describe_log_streams").paginate(
                logGroupName=reaper.TRAINING_LOG_GROUP, logStreamNamePrefix=f"{n}/"
            )
            items += [
                {
                    "kind": "log-stream",
                    "name": f"{reaper.TRAINING_LOG_GROUP}:{st['logStreamName']}",
                    "arn": st["logStreamName"],
                }
                for page in pages
                for st in page["logStreams"]
            ]
    items.sort(key=lambda i: reaper.ORDER.index(i["kind"]))
    left = reaper.reap(s, items, apply=True)
    return {
        "items": [f"{i['kind']}:{i['name']}" for i in items],
        "leftovers": [f"{i['kind']}:{i['name']}" for i in left],
    }


def not_found(e: ClientError) -> bool:
    """A Describe error that means the resource is gone (the AI APIs answer ResourceNotFound)."""
    err = e.response.get("Error", {})
    msg = str(err.get("Message", "")).lower()
    return err.get("Code") in {"ResourceNotFound", "ResourceNotFoundException"} or any(
        w in msg for w in ("not found", "could not find", "does not exist")
    )


def bench_teardown(s, run: sm.Run) -> dict:
    """Stop C's job if it still runs, delete it once it has ended, then its workload config; each verified gone."""
    smc, out = s.client("sagemaker"), {}
    job, wl = run.name("bench"), run.name("wl")
    t, seen, state = time.time(), False, "absent"
    while time.time() - t < STOP_WAIT_S:
        try:
            status = smc.describe_ai_benchmark_job(AIBenchmarkJobName=job)["AIBenchmarkJobStatus"]
        except ClientError as e:
            if not not_found(e):
                raise
            state = "deleted" if seen else "absent"
            break
        seen, state = True, f"still {status}"
        with contextlib.suppress(ClientError):
            if status == "InProgress":
                smc.stop_ai_benchmark_job(AIBenchmarkJobName=job)
            elif status in BENCH_TERMINAL:
                smc.delete_ai_benchmark_job(AIBenchmarkJobName=job)
        time.sleep(10)
    out["ai-benchmark-job"] = state
    t, seen, state = time.time(), False, "absent"
    while time.time() - t < 300:
        try:
            smc.describe_ai_workload_config(AIWorkloadConfigName=wl)
        except ClientError as e:
            if not not_found(e):
                raise
            state = "deleted" if seen else "absent"
            break
        seen, state = True, "still there"
        with contextlib.suppress(ClientError):
            smc.delete_ai_workload_config(AIWorkloadConfigName=wl)
        time.sleep(10)
    out["ai-workload-config"] = state
    return out


# ---- CloudTrail: what the two roles did ------------------------------------------------------------------------------


def trail(s, run: sm.Run, names: list[str], since: datetime) -> dict:
    """CloudTrail's record (read-only, bounded) of the IR-made resources: who wrote each (its creates, tags and deletes;
    reads dropped), and every call the two roles' sessions made, counted, with each error. CloudTrail lags by up to
    about 15 minutes, so the last minutes of the run may be missing."""
    ct, roles = s.client("cloudtrail"), dict(zip(role_names(run), ("ir role", "benchmark role"), strict=True))
    out: dict[str, Any] = {"by_resource": {}, "by_role": {}, "denied": {}}
    sessions: dict[str, str] = {}

    def who(ev: dict) -> str:
        ui = ev.get("userIdentity") or {}
        if ui.get("type") == "AWSService":
            return f"service {ui.get('invokedBy')}"
        issuer = ((ui.get("sessionContext") or {}).get("sessionIssuer") or {}).get("userName")
        if issuer in roles:
            sessions.setdefault(str(ui.get("arn", "")).rsplit("/", 1)[-1], roles[issuer])
            return roles[issuer]
        known = {"gpubox-runtime": "gpubox-runtime", testenv.get("GPUBOX_AWS_ADMIN_ROLE"): "<admin role>"}
        return known.get(str(issuer), "other")

    def lookup(attr: str, value: str, pages: int) -> list[dict]:
        evs = []
        paginator = ct.get_paginator("lookup_events").paginate(
            LookupAttributes=[{"AttributeKey": attr, "AttributeValue": value}], StartTime=since
        )
        for i, page in enumerate(paginator):
            for e in page["Events"]:
                ev = json.loads(e["CloudTrailEvent"])
                evs.append(
                    {
                        "t": ev.get("eventTime"),
                        "event": f"{ev.get('eventSource')}:{ev.get('eventName')}",
                        "read_only": ev.get("readOnly"),
                        "by": who(ev),
                        "error": ev.get("errorCode"),
                        "error_message": redact_cut(ARN.sub("<arn>", str(ev.get("errorMessage") or "")), 300) or None,
                    }
                )
            time.sleep(0.6)  # LookupEvents allows 2 calls a second
            if i + 1 >= pages:
                break
        return evs

    try:
        for n in names[:12]:
            evs = lookup("ResourceName", n, 6)
            out["by_resource"][n] = sorted(
                [e for e in evs if e["read_only"] is not True or e["error"]], key=lambda e: str(e["t"])
            )
        for sess, label in list(sessions.items())[:6]:
            for e in lookup("Username", sess, 6):
                calls = out["by_role"].setdefault(label, {})
                calls[e["event"]] = calls.get(e["event"], 0) + 1
                if e["error"]:
                    out["denied"].setdefault(label, {})[e["event"]] = f"{e['error']}: {e['error_message']}"
    except (ClientError, BotoCoreError) as e:
        out["error"] = redact_cut(ARN.sub("<arn>", str(e)), 300)
    out["sessions"] = len(sessions)
    return out


# ---- the spike --------------------------------------------------------------------------------------------------------


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # IR's own endpoint beside this run's IC endpoint in B: two of the account's slots
def test_l_benchmark_jobs(aws_stack):
    run = sm.Run(run_id=f"m1bl-{secrets.token_hex(3)}", session=sm.session())
    s, smc = run.session, run.session.client("sagemaker")
    rates = json.loads(TEI_RATES.read_text(encoding="utf-8"))["cpu"]
    ic_rate_min = rates["inputs_per_s"] * 60
    env = tei_env(rates["weights_bytes"])
    image = sm.image("tei-cpu")
    result: dict[str, Any] = {
        "status": "failed",
        "run": run.run_id,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "instance": sm.CPU_INSTANCE,
        "rate_usd_h": RATE,
        "cap_usd": CAP_USD,
        "stop_usd": STOP_USD,
        "image": {"key": "tei-cpu", "digest": image.split("@")[1]},
        "model": BGE[0],
        "tei_env": env,
        "ic": dict(render.CPU_IC),
        "ic_rate": rates,
        "traffic": TRAFFIC,
        "stopping": STOPPING,
        "steps": {},
    }
    t0 = time.time()
    watch: Watch | None = None
    roles: dict[str, str] = {}
    stack_made = False
    bucket = sm.stack_outputs(s)["BucketName"]
    t_inv = datetime.now(timezone.utc) - timedelta(minutes=10)
    before = inventory(s, t_inv)
    result["inventory_t0_counts"] = {k: len(v) for k, v in before.items()}
    groups = s.client("logs").describe_log_groups(logGroupNamePrefix=IR_LOGS)["logGroups"]
    result["ir_log_group_existed"] = any(g["logGroupName"] == IR_LOGS for g in groups)
    try:
        result["quotas"] = quotas(s)
        used = instances_in_use(s, sm.CPU_INSTANCE)
        result[f"{sm.CPU_INSTANCE}_in_use_at_start"] = used
        free = result["quotas"].get(f"{sm.CPU_INSTANCE} for endpoint usage", 0) - used
        assert free >= SLOTS, f"only {free} {sm.CPU_INSTANCE} endpoint instances free; need {SLOTS}"

        # setup: the roles stack, the inputs, the Model
        template = roles_template(run, TRUST_RUNGS[0])
        iam: dict[str, Any] = {
            "stack": stack_name(run),
            "roles": role_names(run),
            "trust_rungs": TRUST_RUNGS,
            "trust_rung": TRUST_RUNGS[0],
            "trust_changes": [],
            "template": template,
        }
        result["iam"] = iam
        t = time.time()
        stack_made = True
        roles = put_stack(run, template, create=True)
        iam["create_s"] = round(time.time() - t, 1)
        weights = sm.stage(run, *BGE)
        run.record("s3-prefix", f"s3://{bucket}/{run.prefix}")
        payload = upload_payload(run, bucket)
        inputs = upload_bench_inputs(run, bucket, weights)
        result["bench_inputs"] = {k: v for k, v in inputs.items() if k.startswith("tokenizer_")}
        data = {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}
        model = sm.create_model(run, "model", image, env=env, data=data, isolated=True)
        watch = Watch(run, model, image, weights, t0)
        watch.start()
        note(f"{run.run_id}: setup done in {round(time.time() - t0)} s")

        # A: an Advanced job on the Model. A refused role moves down the trust ladder (each rung retried once a minute
        # later, for IAM's propagation); a refused framework down the framework ladder. Refusals are synchronous.
        steps_a: list[dict] = []
        rung, retried, fi = 0, False, 0
        framework: dict[str, str] = FRAMEWORKS[0]
        while True:
            framework = FRAMEWORKS[fi]
            req = ir_request(run, run.name(f"a{len(steps_a)}"), roles["IrRoleArn"], model, payload, framework)
            att = {**run_ir(s, watch, req, ic_rate_min), "trust_rung": TRUST_RUNGS[rung]}
            steps_a.append(att)
            why = why_refused(att)
            if why and role_refused(why) and not made_endpoints(att):
                if not retried:
                    retried = True
                    sleep_guarded(watch, 60)
                    continue
                if rung + 1 < len(TRUST_RUNGS):
                    rung, retried = rung + 1, False
                    iam["trust_rung"] = TRUST_RUNGS[rung]
                    iam["trust_changes"].append({"after": att["job"], "to": TRUST_RUNGS[rung]})
                    roles = put_stack(run, roles_template(run, TRUST_RUNGS[rung]), create=False)
                    continue
                break
            refused_fw = why and framework_refused(why) and not made_endpoints(att) and fi + 1 < len(FRAMEWORKS)
            if refused_fw and not (framework.get("Framework") == "PYTORCH" and "version" not in why.lower()):
                fi += 1
                continue
            break
        result["steps"]["A"] = {"attempts": steps_a, "framework_used": framework}

        # B: the Model as gpubox ships it, then IR on that endpoint
        cfg = sm.create_endpoint_config(run, sm.CPU_INSTANCE, isolated=True)
        ep = sm.create_endpoint(run, cfg)
        watch.ours.add(ep)
        b: dict[str, Any] = {"endpoint_s": wait_endpoint(run, watch, ep)}
        ic = sm.create_ic(
            run,
            ep,
            model,
            cpus=render.CPU_IC["NumberOfCpuCoresRequired"],
            memory_mb=render.CPU_IC["MinMemoryRequiredInMb"],
            startup_s=render.STARTUP_BY_ENGINE["tei"],
            suffix="ic",
            data_cache=True,
        )
        b["ic_s"] = wait_ic(run, watch, ic)
        t = time.time()
        while sm.invoke(run, ep, ic, {"inputs": LONG_TEXT})[0] != 200:
            guard(watch)
            assert time.time() - t < 600, "the IC never answered 200"
            time.sleep(10)
        b["first_200_s"] = round(time.time() - t, 1)
        sm.arm_scale_to_zero(run, ic)
        b["scale_to_zero_armed"] = True
        note(f"B: endpoint {b['endpoint_s']} s, IC {b['ic_s']} s")
        b1 = run_ir(
            s, watch, ir_request(run, run.name("b1"), roles["IrRoleArn"], model, payload, framework, ep), ic_rate_min
        )
        b["B1"] = b1
        if why_refused(b1) and autoscaling_refused(why_refused(b1)):
            s.client("application-autoscaling").deregister_scalable_target(
                ServiceNamespace="sagemaker", ResourceId=f"inference-component/{ic}", ScalableDimension=sm.DIM
            )
            b["B2_deregistered_scalable_target"] = True
            b["B2"] = run_ir(
                s,
                watch,
                ir_request(run, run.name("b2"), roles["IrRoleArn"], model, payload, framework, ep),
                ic_rate_min,
            )
        for key in ("B1", "B2"):
            att = b.get(key)
            if att and att.get("accepted") and att.get("created"):  # did IR's traffic reach the IC?
                end = att.get("completed") or datetime.now(timezone.utc)
                with contextlib.suppress(*EVIDENCE_ERRORS):
                    att["ic_metrics"] = ic_metrics(s, ic, att["created"], end + timedelta(minutes=2))
        result["steps"]["B"] = b

        # C: CreateAIBenchmarkJob on the same endpoint and IC
        c: dict[str, Any] = {"wake": wake_ic(run, watch, ep, ic)}
        c.update(run_bench(s, run, watch, ep, ic, roles["BenchRoleArn"], inputs, bucket))
        result["steps"]["C"] = c
        result["status"] = "passed"
        note("steps done; teardown")
    except Exception as e:
        result["error"] = redact_cut(ARN.sub("<arn>", f"{type(e).__name__}: {e}"), 2000)
        raise
    finally:
        td: dict[str, Any] = {}
        t_td = time.time()
        if watch is not None:
            watch.stop_jobs()  # anything still running (an abort's or an exception's)
            for job, kind in list(watch.active.items()):
                if kind == "ir":
                    attempt(td, f"stop_{job}", lambda job=job: wait_ir_over(smc, job))
            eps, configs, models = watch.snapshot()
            ir_jobs = sorted({r["job"] for r in [*eps.values(), *configs.values(), *models.values()] if r.get("job")})
            td["ir_cleanup"] = {}
            for job in ir_jobs:
                attempt(td["ir_cleanup"], job, lambda job=job: ir_cleanup(s, watch, job))
            if "errors" in td["ir_cleanup"] or any(
                c.get("leftovers") for c in td["ir_cleanup"].values() if isinstance(c, dict)
            ):
                td.setdefault("errors", []).append("ir_cleanup")
            eps, configs, models = watch.snapshot()
            made = ({*eps, *configs, *models} - watch.ours) - {watch.model}
            if made:
                since = datetime.fromtimestamp(t0, timezone.utc) - timedelta(minutes=5)
                attempt(td, "ir_lineage", lambda: ir_lineage(s, made, since))
                if isinstance(td.get("ir_lineage"), dict) and td["ir_lineage"].get("leftovers"):
                    td.setdefault("errors", []).append("ir_lineage")
        attempt(td, "bench", lambda: bench_teardown(s, run))
        if watch is not None and watch.runners:  # before the roles go: a running runner is stopped first
            attempt(td, "runner", lambda: runner_cleanup(s, watch))
            if isinstance(td.get("runner"), dict) and td["runner"].get("leftovers"):
                td.setdefault("errors", []).append("runner")
        if stack_made:  # after IR's cleanup, which runs as the IR role
            attempt(td, "roles_stack", lambda: delete_stack(run))
        attempt(td, "leftovers", lambda: sm.teardown(run))
        ir_names: set[str] = set()
        if watch is not None:
            watch.close()
            eps, configs, models = watch.snapshot()
            ir_names = ({*eps, *configs, *models, *watch.runners} - watch.ours) - {watch.model}
        after = inventory(s, t_inv)
        mine = run.name()
        new = {k: sorted(after[k] - before.get(k, set())) for k in after}
        ours = {
            k: [n for n in v if n.startswith(mine) or n in ir_names or n == stack_name(run)] for k, v in new.items()
        }
        td["ir_jobs_kept"] = ours.pop("ir-job", [])  # IR has no DeleteInferenceRecommendationsJob: records, no cost
        td["inventory_new_ours"] = {k: v for k, v in ours.items() if v}
        td["inventory_new_others_count"] = {k: len(v) - len(ours.get(k, [])) for k, v in new.items() if k != "ir-job"}
        td["teardown_s"] = round(time.time() - t_td, 1)
        result["teardown"] = td
        if watch is not None:
            result["cost"] = {
                **watch.cost(),
                "minutes": round((time.time() - t0) / 60, 1),
                "note": "upper: every tracked endpoint billed at max(1, its counts) from its creation to "
                "gone, plus BENCH_USD_H for C's runner while its job ran",
            }
            result["endpoints"] = [{k: v for k, v in r.items() if k != "counts"} for r in eps.values()]
            result["ir_configs"], result["ir_models"] = list(configs.values()), list(models.values())
            result["runners"] = [{k: v for k, v in r.items() if k != "counts"} for r in watch.runners.values()]
            result["watch"] = {"aborted": watch.abort, "errors": watch.errors, "rejected": len(watch.rejected)}
            since = datetime.fromtimestamp(t0, timezone.utc) - timedelta(minutes=5)
            attempt(result, "cloudtrail", lambda: trail(s, run, sorted(ir_names), since))
        result["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(scrub(result), indent=1, default=str) + "\n", encoding="utf-8")
    td = result["teardown"]
    assert "errors" not in td, {k: td[k] for k in td["errors"]}
    assert td["leftovers"] == [], td["leftovers"]
    assert td["inventory_new_ours"] == {}, td["inventory_new_ours"]
    assert not td.get("roles_stack", {}).get("roles_left"), td["roles_stack"]

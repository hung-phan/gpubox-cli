"""Plain-boto3 helpers for the M0 spike. Imports nothing from gpubox."""

from __future__ import annotations

import contextlib
import io
import json
import secrets
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import boto3
import botocore.session
from botocore.config import Config
from botocore.exceptions import ClientError

from tests.harness import testenv

# Every AWS test runs in the one test account (human 2026-10-11: "you can move all the test to <test-account>"): the
# test account in `.env` (GPUBOX_AWS_ACCOUNT), with its profiles and admin role (tests/harness/testenv.py, .env.example).
ACCOUNT = testenv.get("GPUBOX_AWS_ACCOUNT")
REGION = testenv.get("GPUBOX_AWS_REGION", "us-east-1")
ADMIN_PROFILE = testenv.get("GPUBOX_AWS_PROFILE")
RO_PROFILE = testenv.get("GPUBOX_AWS_RO_PROFILE")
# The role the admin profile assumes: the session stack's DeployPrincipals and the spikes' admin principal.
ADMIN_ROLE_ARN = f"arn:aws:iam::{ACCOUNT}:role/{testenv.get('GPUBOX_AWS_ADMIN_ROLE')}"
# Your own AWS config and credentials files (tests/harness/testenv.py: GPUBOX_AWS_CONFIG_FILE, else AWS_CONFIG_FILE, else
# ~/.aws of the real home), resolved at import, before any fixture moves HOME or AWS_CONFIG_FILE. Only read.
AWS_CONFIG, AWS_CREDENTIALS = testenv.aws_config(), testenv.aws_credentials_file()


def _boto(profile: str) -> boto3.Session:
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(AWS_CONFIG))
    bs.set_config_variable("credentials_file", str(AWS_CREDENTIALS))
    return boto3.Session(botocore_session=bs, profile_name=profile, region_name=REGION)


def session(read_only: bool = False, profile: str | None = None) -> boto3.Session:
    need = ("GPUBOX_AWS_ACCOUNT", "GPUBOX_AWS_RO_PROFILE" if read_only else "GPUBOX_AWS_PROFILE")
    reason = testenv.missing(need[:1] if profile else need, AWS_CONFIG, AWS_CREDENTIALS)
    if reason:
        raise RuntimeError(f"identity pin: {reason}")
    name = profile or (RO_PROFILE if read_only else ADMIN_PROFILE)
    s = _boto(name)
    account = s.client("sts").get_caller_identity()["Account"]
    if account != ACCOUNT:
        raise RuntimeError(f"identity pin failed: profile {name} is account {account}, want {ACCOUNT}")
    return s


def account_of(s: boto3.Session) -> str:
    return s.client("sts").get_caller_identity()["Account"]


@dataclass
class Run:
    run_id: str
    session: boto3.Session | None
    created: list[tuple[str, str]] = field(default_factory=list)

    @property
    def app(self) -> str:
        return f"test-{self.run_id}"

    @property
    def prefix(self) -> str:
        return f"spike/{self.run_id}/"

    def tags(self) -> list[dict]:
        return [
            {"Key": "gpubox:app", "Value": self.app},
            {"Key": "gpubox:deployment", "Value": self.run_id},
            {"Key": "gpubox:version", "Value": "spike"},
        ]

    def name(self, suffix: str = "") -> str:
        n = f"gpubox-{self.run_id}" + (f"-{suffix}" if suffix else "")
        if len(n) > 63:
            raise ValueError(f"name too long for SageMaker: {n}")
        return n

    def record(self, kind: str, name: str) -> None:
        self.created.append((kind, name))


def new_run(item: str, read_only: bool = False) -> Run:
    return Run(run_id=f"m0{item}-{secrets.token_hex(3)}", session=session(read_only=read_only))


# Step 0 (2026-10-11): ml.c7i.xlarge endpoint quota is 0 in the test account; ml.c6i.xlarge (same 4 vCPU/8 GiB amd64 shape, $0.204/h) has 8.
CPU_INSTANCE = "ml.c6i.xlarge"
GPU_INSTANCE = "ml.g6.xlarge"

STACK = "gpubox"  # one stack: the bucket and the single gpubox role


def stack_outputs(s: boto3.Session) -> dict[str, str]:
    stack = s.client("cloudformation").describe_stacks(StackName=STACK)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}


IMAGES = Path(__file__).with_name("images.json")


def image(key: str) -> str:
    return json.loads(IMAGES.read_text())[key]["uri"]


def _bucket(run: Run) -> str:
    return stack_outputs(run.session)["BucketName"]


DATA_CACHE = {"EnableCaching": True}  # InferenceComponentSpecification.DataCacheConfig (gpubox rendered it until K2)
# SageMaker detailed observability, an endpoint-config field (task-endpoints Task 20's evidence, from spike V)
DETAILED_METRICS = {"EnableDetailedObservability": True, "MetricPublishFrequencyInSeconds": 60}


def model_request(
    name: str,
    image_uri: str,
    role_arn: str,
    tags: list[dict],
    env: dict | None = None,
    data: dict | None = None,
    extra: list[dict] | None = None,
    isolated: bool = False,
) -> dict:
    """CreateModel's parameters. `isolated` sets EnableNetworkIsolation, a Model field (R15)."""
    container: dict = {"Image": image_uri, "Environment": env or {}}
    if data:
        container["ModelDataSource"] = {"S3DataSource": data}
    if extra:
        container["AdditionalModelDataSources"] = extra
    req = {"ModelName": name, "ExecutionRoleArn": role_arn, "PrimaryContainer": container, "Tags": tags}
    return {**req, **({"EnableNetworkIsolation": True} if isolated else {})}


def create_model(
    run: Run,
    suffix: str,
    image_uri: str,
    env: dict | None = None,
    data: dict | None = None,
    extra: list[dict] | None = None,
    role_arn: str | None = None,
    *,
    isolated: bool = False,
) -> str:
    name = run.name(suffix)
    role = role_arn or stack_outputs(run.session)["RuntimeRoleArn"]
    req = model_request(name, image_uri, role, run.tags(), env=env, data=data, extra=extra, isolated=isolated)
    run.session.client("sagemaker").create_model(**req)
    run.record("model", name)
    return name


def endpoint_config_request(
    name: str,
    instance_type: str,
    role_arn: str,
    tags: list[dict],
    ami: str | None = None,
    max_instances: int = 1,
    isolated: bool = False,
    detailed_metrics: bool = False,
) -> dict:
    """CreateEndpointConfig's parameters. `isolated` sets EnableNetworkIsolation and `detailed_metrics` MetricsConfig,
    both endpoint-config fields (R15). The data cache isn't one: it is the IC's (`ic_request`)."""
    variant: dict = {
        "VariantName": "AllTraffic",
        "InstanceType": instance_type,
        "InitialInstanceCount": 1,
        "ManagedInstanceScaling": {
            "Status": "ENABLED",
            "MinInstanceCount": 0,
            "MaxInstanceCount": max_instances,
            "ScaleInPolicy": {"Strategy": "IDLE_RELEASE"},
        },
        "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
    }
    if ami:
        variant["InferenceAmiVersion"] = ami
    req: dict = {
        "EndpointConfigName": name,
        "ExecutionRoleArn": role_arn,
        "ProductionVariants": [variant],
        "Tags": tags,
    }
    if isolated:
        req["EnableNetworkIsolation"] = True
    if detailed_metrics:
        req["MetricsConfig"] = dict(DETAILED_METRICS)
    return req


def create_endpoint_config(
    run: Run,
    instance_type: str,
    ami: str | None = None,
    suffix: str = "cfg",
    max_instances: int = 1,
    *,
    isolated: bool = False,
    detailed_metrics: bool = False,
) -> str:
    testenv.require_held([instance_type], max_instances)
    name = run.name(suffix)
    role = stack_outputs(run.session)["RuntimeRoleArn"]
    req = endpoint_config_request(
        name, instance_type, role, run.tags(), ami, max_instances, isolated=isolated, detailed_metrics=detailed_metrics
    )
    run.session.client("sagemaker").create_endpoint_config(**req)
    run.record("endpoint-config", name)
    return name


def create_endpoint(run: Run, config: str) -> str:
    name = run.name()
    run.session.client("sagemaker").create_endpoint(EndpointName=name, EndpointConfigName=config, Tags=run.tags())
    run.record("endpoint", name)
    return name


def wait_endpoint(run: Run, name: str, deadline_s: int = 1800) -> float:
    smc, t0 = run.session.client("sagemaker"), time.time()
    while time.time() - t0 < deadline_s:
        d = smc.describe_endpoint(EndpointName=name)
        if d["EndpointStatus"] == "InService":
            return round(time.time() - t0, 1)
        if d["EndpointStatus"] == "Failed":
            raise RuntimeError(f"endpoint failed: {d.get('FailureReason')}")
        time.sleep(15)
    raise TimeoutError(f"endpoint {name} not InService after {deadline_s}s")


def ic_request(
    name: str,
    endpoint: str,
    model: str,
    cpus: float | None,
    memory_mb: int,
    tags: list[dict],
    gpus: int = 0,
    copies: int = 1,
    startup_s: int = 1800,
    data_cache: bool = False,
) -> dict:
    """CreateInferenceComponent's parameters. `data_cache` sets the Specification's DataCacheConfig."""
    req: dict[str, float] = {"MinMemoryRequiredInMb": memory_mb}
    if cpus:
        req["NumberOfCpuCoresRequired"] = cpus
    if gpus:
        req["NumberOfAcceleratorDevicesRequired"] = gpus
    spec: dict = {
        "ModelName": model,
        "ComputeResourceRequirements": req,
        "StartupParameters": {
            "ModelDataDownloadTimeoutInSeconds": startup_s,
            "ContainerStartupHealthCheckTimeoutInSeconds": startup_s,
        },
    }
    if data_cache:
        spec["DataCacheConfig"] = dict(DATA_CACHE)
    return {
        "InferenceComponentName": name,
        "EndpointName": endpoint,
        "VariantName": "AllTraffic",
        "Specification": spec,
        "RuntimeConfig": {"CopyCount": copies},
        "Tags": tags,
    }


def create_ic(
    run: Run,
    endpoint: str,
    model: str,
    cpus: float | None,
    memory_mb: int,
    gpus: int = 0,
    copies: int = 1,
    startup_s: int = 1800,
    suffix: str = "",
    *,
    data_cache: bool = False,
) -> str:
    """cpus=None omits the core reservation. On 24 GB-GPU xlarge types the schedulable pool is small:
    reserve 1 core + 512 MB + the GPU and use create_ic_placed (M0 c0-sizing: 1024 MB failed on fresh endpoints)."""
    name = run.name(suffix)
    req = ic_request(name, endpoint, model, cpus, memory_mb, run.tags(), gpus, copies, startup_s, data_cache)
    run.session.client("sagemaker").create_inference_component(**req)
    run.record("inference-component", name)
    return name


def wait_gone(exists, what: str, deadline_s: float, poll_s: float = 15) -> float:
    """Poll `exists()` until it is False; the seconds it took. Past `deadline_s`, TimeoutError naming `what` (R44: a
    hung delete must not hold the GPU lock forever)."""
    t0 = time.monotonic()
    while exists():
        if time.monotonic() - t0 >= deadline_s:
            raise TimeoutError(f"{what} still exists after {deadline_s}s")
        time.sleep(poll_s)
    return round(time.monotonic() - t0, 1)


# Error codes of a describe call: SageMaker answers ValidationException for a name it can't find (the IC was
# created by this run, so its name is valid); throttling means "ask again", not "gone".
def describe_gone(error: dict) -> bool:
    """A SageMaker Describe* error (botocore's `response["Error"]`) that means the resource is gone: the code is
    ValidationException and the message says "Could not find", both together. Any other ValidationException (an
    "already existing", a malformed name) and every other code is an error, not gone."""
    return error.get("Code") == "ValidationException" and "Could not find" in str(error.get("Message", ""))


def ic_exists(smc, ic: str) -> bool:
    """DescribeInferenceComponent: True while it exists (Deleting included), False once SageMaker can't find it; any
    other error is raised (botocore's own retries take throttling first)."""
    try:
        smc.describe_inference_component(InferenceComponentName=ic)
        return True
    except ClientError as e:
        if describe_gone(e.response.get("Error", {})):
            return False
        raise


def drop_ic(run: Run, ic: str, deadline_s: float = 900, poll_s: float = 15) -> float:
    """Delete an IC (already deleting is fine) and wait until it is gone; TimeoutError naming it after `deadline_s`."""
    smc = run.session.client("sagemaker")
    with contextlib.suppress(ClientError):  # already being deleted, or gone: the wait below decides
        smc.delete_inference_component(InferenceComponentName=ic)
    return wait_gone(lambda: ic_exists(smc, ic), f"inference component {ic}", deadline_s, poll_s)


def wait_ic(run: Run, name: str, deadline_s: int) -> dict:
    smc, t0 = run.session.client("sagemaker"), time.time()
    while time.time() - t0 < deadline_s:
        d = smc.describe_inference_component(InferenceComponentName=name)
        if d["InferenceComponentStatus"] == "InService":
            return {"seconds": round(time.time() - t0, 1), "copies": d["RuntimeConfig"]["CurrentCopyCount"]}
        if d["InferenceComponentStatus"] == "Failed":
            raise RuntimeError(f"IC failed: {d.get('FailureReason')}\n{tail_logs(run, name)}")
        time.sleep(15)
    raise TimeoutError(f"IC {name} not InService after {deadline_s}s\n{tail_logs(run, name)}")


def ic_copies(run: Run, ic: str) -> int:
    d = run.session.client("sagemaker").describe_inference_component(InferenceComponentName=ic)
    return d["RuntimeConfig"]["CurrentCopyCount"]


def invoke(
    run: Run, endpoint: str, ic: str, body, content_type: str = "application/json", attrs: str | None = None
) -> tuple[int, bytes, dict]:
    rt = run.session.client("sagemaker-runtime")
    payload = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
    kw = {"EndpointName": endpoint, "InferenceComponentName": ic, "Body": payload, "ContentType": content_type}
    if attrs:
        kw["CustomAttributes"] = attrs
    try:
        r = rt.invoke_endpoint(**kw)
        return 200, r["Body"].read(), {k: v for k, v in r.items() if k != "Body"}
    except ClientError as e:
        err = e.response["Error"]
        return e.response["ResponseMetadata"]["HTTPStatusCode"], err.get("Message", "").encode(), err


def stage(run: Run, repo: str, revision: str, allow: list[str] | None = None) -> str:
    """Stage HF weights into the content-addressed weights/ fixture cache; the manifest is written last."""
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().model_info(repo, revision=revision).sha
    bucket, s3 = _bucket(run), run.session.client("s3")
    prefix = f"weights/{repo.replace('/', '--')}/{sha}/"
    try:
        s3.head_object(Bucket=bucket, Key=prefix + "gpubox-manifest.json")
        return f"s3://{bucket}/{prefix}"
    except ClientError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(snapshot_download(repo, revision=sha, local_dir=tmp, allow_patterns=allow))
        files = [p for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts]
        for p in files:
            s3.upload_file(
                str(p),
                bucket,
                prefix + p.relative_to(local).as_posix(),
                ExtraArgs={"Tagging": "gpubox:app=test-fixtures"},
            )
        manifest = {"repo": repo, "sha": sha, "files": sorted(p.relative_to(local).as_posix() for p in files)}
        s3.put_object(
            Bucket=bucket,
            Key=prefix + "gpubox-manifest.json",
            Body=json.dumps(manifest).encode(),
            Tagging="gpubox:app=test-fixtures",
        )
    return f"s3://{bucket}/{prefix}"


def upload_bundle(run: Run, app_dir: Path) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(Path(app_dir).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                tar.add(p, arcname=p.relative_to(app_dir).as_posix())
    bucket, key = _bucket(run), run.prefix + "bundle.tar.gz"
    run.session.client("s3").put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
    run.record("s3-prefix", f"s3://{bucket}/{run.prefix}")
    return f"s3://{bucket}/{key}"


def tail_logs(run: Run, ic: str, lines: int = 50) -> str:
    logs, out = run.session.client("logs"), []
    for group in (f"/aws/sagemaker/InferenceComponents/{ic}", f"/aws/sagemaker/Endpoints/{run.name()}"):
        try:
            out += [
                f"[{group}] {e['message'].rstrip()}"
                for e in logs.filter_log_events(logGroupName=group, limit=lines)["events"]
            ]
        except ClientError:
            continue
    return "\n".join(out[-lines:])


def teardown(run: Run) -> list[dict]:
    """Reap everything this run created (reaper findings plus run.created), in the spec's order."""
    from tests.reaper import reap as reaper

    items = reaper.find(run.session, run.run_id)
    seen = {(i["kind"], i["name"]) for i in items}
    items += [{"kind": k, "name": n, "arn": n} for k, n in run.created if (k, n) not in seen]
    items.sort(key=lambda i: reaper.ORDER.index(i["kind"]))
    return reaper.reap(run.session, items, apply=True)


DIM = "sagemaker:inference-component:DesiredCopyCount"


def arm_scale_to_zero(run: Run, ic: str, max_copies: int = 1, target: float = 5.0) -> dict:
    aas, cw = run.session.client("application-autoscaling"), run.session.client("cloudwatch")
    rid = f"inference-component/{ic}"
    aas.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=rid,
        ScalableDimension=DIM,
        MinCapacity=0,
        MaxCapacity=max_copies,
        Tags={t["Key"]: t["Value"] for t in run.tags()},
    )
    run.record("scalable-target", rid)
    tt = aas.put_scaling_policy(
        PolicyName=run.name("tt"),
        ServiceNamespace="sagemaker",
        ResourceId=rid,
        ScalableDimension=DIM,
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": target,
            "ScaleInCooldown": 300,
            "ScaleOutCooldown": 60,
            "PredefinedMetricSpecification": {
                "PredefinedMetricType": "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution"
            },
        },
    )
    step = aas.put_scaling_policy(
        PolicyName=run.name("wake"),
        ServiceNamespace="sagemaker",
        ResourceId=rid,
        ScalableDimension=DIM,
        PolicyType="StepScaling",
        StepScalingPolicyConfiguration={
            "AdjustmentType": "ChangeInCapacity",
            "MetricAggregationType": "Maximum",
            "Cooldown": 60,
            "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": 1}],
        },
    )
    alarm = run.name("wake-alarm")
    cw.put_metric_alarm(
        AlarmName=alarm,
        MetricName="NoCapacityInvocationFailures",
        Namespace="AWS/SageMaker",
        Dimensions=[{"Name": "InferenceComponentName", "Value": ic}],
        Statistic="Sum",
        Period=60,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        TreatMissingData="missing",
        AlarmActions=[step["PolicyARN"]],
        Tags=run.tags(),
    )
    run.record("alarm", alarm)
    return {"policy_tt": tt["PolicyARN"], "policy_step": step["PolicyARN"], "alarm": alarm}


def assume(s: boto3.Session, role_arn: str, name: str) -> boto3.Session:
    c = s.client("sts").assume_role(RoleArn=role_arn, RoleSessionName=name, DurationSeconds=3600)["Credentials"]
    out = boto3.Session(
        aws_access_key_id=c["AccessKeyId"],
        aws_secret_access_key=c["SecretAccessKey"],
        aws_session_token=c["SessionToken"],
        region_name=REGION,
    )
    if account_of(out) != account_of(s):
        raise RuntimeError("identity pin failed after assume")
    return out


def gpu_quota_ok(s: boto3.Session, instance: str = GPU_INSTANCE) -> bool:
    """Live, read-only: is at least one endpoint instance of this type free in the session's account?"""
    want, quota = f"{instance} for endpoint usage", 0.0
    # every SageMaker quota is several pages, and ListServiceQuotas's rate quota is low (M2c us-west-2 run: throttled)
    sq = s.client("service-quotas", config=Config(retries={"mode": "adaptive", "max_attempts": 10}))
    for page in sq.get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker"):
        quota = next((q["Value"] for q in page["Quotas"] if q["QuotaName"] == want), quota)
    smc, in_use = s.client("sagemaker"), 0
    for page in smc.get_paginator("list_endpoints").paginate():
        for ep in page["Endpoints"]:
            # gone between the list and the Describe, or an endpoint whose config was deleted while it runs (SageMaker
            # allows it): its type is unknown, as gpubox's own count (preflight.usage) reads it (2026-10-17)
            try:
                d = smc.describe_endpoint(EndpointName=ep["EndpointName"])
                cfg = smc.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            except ClientError as e:
                if "Could not find" not in e.response.get("Error", {}).get("Message", ""):  # resources.is_gone's rule
                    raise
                continue
            types = {pv["VariantName"]: pv.get("InstanceType") for pv in cfg["ProductionVariants"]}
            in_use += sum(
                v.get("CurrentInstanceCount", 0)
                for v in d.get("ProductionVariants", [])
                if types.get(v["VariantName"]) == instance
            )
    return quota - in_use >= 1


def settle_ic(run: Run, ic: str, deadline_s: int = 1800) -> None:
    """Wait until an IC is InService again after an update (M0 (g), (h): updates are refused while one is in progress)."""
    smc, t0 = run.session.client("sagemaker"), time.time()
    time.sleep(15)
    while time.time() - t0 < deadline_s:
        if smc.describe_inference_component(InferenceComponentName=ic)["InferenceComponentStatus"] == "InService":
            return
        time.sleep(15)
    raise TimeoutError(f"{ic} not InService after {deadline_s}s")


PLACEMENT_ERRORS = ("not enough memory", "not enough hardware")


def attempt_suffix(suffix: str, n: int) -> str:
    """The name suffix of placement attempt `n`: `suffix` first, then `<suffix>p<n>`."""
    return suffix if n == 0 else f"{suffix}p{n}"


def create_ic_placed(
    run: Run,
    endpoint: str,
    model: str,
    *,
    cpus: float | None,
    memory_mb: int,
    gpus: int = 0,
    startup_s: int = 1800,
    deadline_s: int = 2400,
    tries: int = 4,
    wait_s: int = 60,
    data_cache: bool = False,
    suffix: str = "",
) -> tuple[str, list]:
    """Create an IC and retry only placement failures (M0 (c)/(e)/(c0): a fresh GPU endpoint can refuse a copy it
    accepts minutes later). Returns the serving IC's name and every attempt."""
    attempts = []
    for n in range(tries):
        ic = create_ic(
            run,
            endpoint,
            model,
            cpus,
            memory_mb,
            gpus=gpus,
            startup_s=startup_s,
            suffix=attempt_suffix(suffix, n),
            data_cache=data_cache,
        )
        try:
            attempts.append({"ic": ic, "ok": True, **wait_ic(run, ic, deadline_s)})
            return ic, attempts
        except RuntimeError as e:
            from tests.spike.perf.common import redact_cut  # here: perf.common imports this module

            attempts.append({"ic": ic, "ok": False, "error": redact_cut(e, 300)})
            if not any(p in str(e) for p in PLACEMENT_ERRORS) or n + 1 == tries:
                raise
            drop_ic(run, ic, poll_s=10)
            time.sleep(wait_s)
    raise AssertionError("unreachable")

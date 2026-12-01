"""Plain-boto3 helpers for the fine-tuning spikes S1-S3. Imports nothing from gpubox (like tests/spike/sm.py).

Names and tags: a run is `ft-<item>-<hex6>`, so its resources are `gpubox-ft-...` and tagged `gpubox:app=test-ft-...`,
apart from every other session's. Bucket keys: inputs under `datasets/test-ft-<run>/` and `bundles/test-ft-<run>/`
(the draft training role reads datasets/* and bundles/*), outputs under `runs/test-ft-<run>/` (the only prefix it may
write). All three are deleted in `finally` by `teardown`.
"""

from __future__ import annotations

import json
import secrets
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from botocore.exceptions import ClientError

from tests.spike import sm

if TYPE_CHECKING:
    import boto3

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "train-spike.yaml"
SPIKE_STACK = "gpubox-ft-spike"
SPIKE_TAGS = [{"Key": "gpubox:app", "Value": "test-fixtures-ft"}, {"Key": "gpubox:version", "Value": "spike"}]
ADMIN_ROLE = sm.ADMIN_ROLE_ARN
WAIT = {"Delay": 10, "MaxAttempts": 90}

# The PyTorch 2.14 AL2023 CPU training DLC (GA 2026-09-28). Resolved to a digest read-only before every job.
TRAIN_REGISTRY, TRAIN_REPO, TRAIN_TAG = "763104351884", "pytorch", "2.14.0-cpu-amzn2023-sagemaker"
MEDIA = [
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
]
# us-east-1 list prices from the 2026-10-09 price list (the options doc, section 4.5). Spot savings are already in
# BillableTimeInSeconds, so a job's cost is billable seconds x the on-demand rate.
TRAIN_RATE = {"ml.c5.xlarge": 0.204, "ml.m5.xlarge": 0.23}
ENDPOINT_RATE = {"ml.c6i.xlarge": 0.204}
TRAIN_LOG_GROUP = "/aws/sagemaker/TrainingJobs"


def new_run(item: str) -> sm.Run:
    return sm.Run(run_id=f"ft-{item}-{secrets.token_hex(3)}", session=sm.session())


def bucket(s: boto3.Session) -> str:
    return sm.stack_outputs(s)["BucketName"]


def keys(run: sm.Run) -> dict[str, str]:
    """The three bucket prefixes a run may write (the training role reads the first two, writes only the third)."""
    return {
        "datasets": f"datasets/{run.app}/",
        "bundles": f"bundles/{run.app}/",
        "runs": f"runs/{run.app}/",
    }


def record_prefixes(run: sm.Run) -> None:
    b = bucket(run.session)
    for p in keys(run).values():
        if ("s3-prefix", f"s3://{b}/{p}") not in run.created:
            run.record("s3-prefix", f"s3://{b}/{p}")


def resolve_train_image(s: boto3.Session) -> dict[str, str]:
    """Read-only: the training DLC tag to a digest (ecr BatchGetImage on AWS's registry)."""
    r = s.client("ecr").batch_get_image(
        registryId=TRAIN_REGISTRY,
        repositoryName=TRAIN_REPO,
        imageIds=[{"imageTag": TRAIN_TAG}],
        acceptedMediaTypes=MEDIA,
    )
    if not r["images"]:
        raise RuntimeError(f"cannot resolve {TRAIN_REPO}:{TRAIN_TAG}: {r.get('failures')}")
    digest = r["images"][0]["imageId"]["imageDigest"]
    return {
        "uri": f"{TRAIN_REGISTRY}.dkr.ecr.{sm.REGION}.amazonaws.com/{TRAIN_REPO}@{digest}",
        "tag": TRAIN_TAG,
        "digest": digest,
    }


# --- the spike stack (draft training IAM) ---------------------------------------------------------------------------


def _stack(cfn) -> dict | None:
    try:
        st = cfn.describe_stacks(StackName=SPIKE_STACK)["Stacks"][0]
    except ClientError as e:
        if "does not exist" in e.response["Error"].get("Message", ""):
            return None
        raise
    return None if st["StackStatus"] == "DELETE_COMPLETE" else st


def ensure_spike_stack(admin: boto3.Session, **params: str) -> dict[str, str]:
    """Create the spike stack, or update it to these parameters. Returns its outputs."""
    cfn = admin.client("cloudformation")
    values = {"AdminPrincipal": ADMIN_ROLE, "BucketName": bucket(admin), **params}
    kw = {
        "StackName": SPIKE_STACK,
        "TemplateBody": TEMPLATE.read_text(encoding="utf-8"),
        "Capabilities": ["CAPABILITY_NAMED_IAM"],
        "Parameters": [{"ParameterKey": k, "ParameterValue": v} for k, v in values.items()],
        "Tags": SPIKE_TAGS,
    }
    st = _stack(cfn)
    if why := spike_stack_refusal(st):  # never change a stack of this name the spike didn't make (R2-4, R3-3)
        raise RuntimeError(why)
    step = spike_stack_step(st)
    if step == "replace":
        delete_spike_stack(admin)
    if step in {"create", "replace"}:
        cfn.create_stack(**kw)
        cfn.get_waiter("stack_create_complete").wait(StackName=SPIKE_STACK, WaiterConfig=WAIT)
    else:
        try:
            cfn.update_stack(**kw)
            cfn.get_waiter("stack_update_complete").wait(StackName=SPIKE_STACK, WaiterConfig=WAIT)
        except ClientError as e:
            if "No updates are to be performed" not in e.response["Error"].get("Message", ""):
                raise
    time.sleep(10)  # IAM is eventually consistent: give a new or changed role policy a moment
    st = cfn.describe_stacks(StackName=SPIKE_STACK)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in st.get("Outputs", [])}


def spike_stack_refusal(st: dict | None) -> str | None:
    """Why the spike won't update or delete this stack (its describe_stacks entry), or None: one of its name without
    its fixture tag (SPIKE_TAGS' gpubox:app), or whose tags can't be read, isn't the spike's (fix round 3, R2-4). No
    stack (None) is nothing to refuse: ensure_spike_stack creates it."""
    if st is None:
        return None
    tags = {t.get("Key"): t.get("Value") for t in st.get("Tags") or [] if isinstance(t, dict)}
    want = next(t["Value"] for t in SPIKE_TAGS if t["Key"] == "gpubox:app")
    if tags.get("gpubox:app") == want:
        return None
    return f"refusing to change {SPIKE_STACK}: it doesn't carry gpubox:app={want} (tags {tags}), so the spike didn't make it"


def spike_stack_step(st: dict | None) -> str:
    """What ensure_spike_stack does with the spike stack it found, once spike_stack_refusal let it (pure, fix round 4,
    R3-3): create it (none), replace it (rolled back: delete, then create) or update it."""
    if st is None:
        return "create"
    return "replace" if st["StackStatus"] in {"ROLLBACK_COMPLETE", "ROLLBACK_FAILED"} else "update"


def delete_spike_stack(admin: boto3.Session) -> dict:
    """Delete the spike stack and verify it's gone (only this stack, by name and its fixture tag)."""
    cfn = admin.client("cloudformation")
    st = _stack(cfn)
    if st is None:
        return {"stack": "absent"}
    if why := spike_stack_refusal(st):
        raise RuntimeError(why)
    cfn.delete_stack(StackName=SPIKE_STACK)
    cfn.get_waiter("stack_delete_complete").wait(StackName=SPIKE_STACK, WaiterConfig=WAIT)
    if _stack(cfn) is not None:
        raise RuntimeError(f"{SPIKE_STACK} still exists after delete")
    iam = admin.client("iam")
    left = []
    for role in ("gpubox-ft-spike-train", "gpubox-ft-spike-operator"):
        try:
            iam.get_role(RoleName=role)
            left.append(role)
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchEntity":
                raise
    if left:
        raise RuntimeError(f"roles left after deleting {SPIKE_STACK}: {left}")
    return {"stack": "deleted", "roles_left": left}


def operator(admin: boto3.Session, outputs: dict[str, str], name: str) -> boto3.Session:
    """Assume the draft operator role (retrying while a just-created role propagates)."""
    for n in range(12):
        try:
            return sm.assume(admin, outputs["OperatorRoleArn"], name)
        except ClientError as e:
            if e.response["Error"]["Code"] != "AccessDenied" or n == 11:
                raise
            time.sleep(10)
    raise AssertionError("unreachable")


# --- data and vendored wheels -----------------------------------------------------------------------------------------


def pip_download(
    dest: Path, requirements: list[str], python: str = "3.12", extra_index: str | None = None, no_deps: bool = False
) -> dict:
    """Wheels for a container's Python (manylinux x86_64, binary only) into `dest`, a temp dir outside the repo.
    Returns what was downloaded and how long it took. `--only-binary=:all:` means nothing is ever built from source.
    `no_deps`: only the listed packages (a serve layer on top of an image that already has the rest)."""
    dest.mkdir(parents=True, exist_ok=True)
    req = dest / "lock.txt"
    req.write_text("\n".join(requirements) + "\n", encoding="utf-8")
    abi = "cp" + python.replace(".", "")
    cmd = ["pip", "download", "--only-binary=:all:", "--implementation", "cp", "--python-version", python]
    cmd += ["--abi", abi, "--abi", "abi3", "--abi", "none"]
    for plat in ("manylinux_2_28_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64", "linux_x86_64", "any"):
        cmd += ["--platform", plat]
    if extra_index:
        cmd += ["--extra-index-url", extra_index]
    if no_deps:
        cmd += ["--no-deps"]
    cmd += ["-d", str(dest), "-r", str(req), "--quiet"]
    t0 = time.time()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    wheels = sorted(p.name for p in dest.glob("*.whl"))
    others = sorted(p.name for p in dest.iterdir() if p.is_file() and p.suffix != ".whl" and p.name != "lock.txt")
    return {
        "seconds": round(time.time() - t0, 1),
        "python": python,
        "wheels": wheels,
        "non_wheels": others,  # sdists would mean a source build; --only-binary should make this empty
        "bytes": sum(p.stat().st_size for p in dest.glob("*.whl")),
        "requirements": requirements,
    }


def upload_dir(s: boto3.Session, local: Path, prefix: str) -> str:
    b, s3 = bucket(s), s.client("s3")
    for p in sorted(local.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            s3.upload_file(str(p), b, prefix + p.relative_to(local).as_posix())
    return f"s3://{b}/{prefix}"


def put_json(s: boto3.Session, key: str, obj: Any) -> str:
    s.client("s3").put_object(Bucket=bucket(s), Key=key, Body=json.dumps(obj).encode())
    return f"s3://{bucket(s)}/{key}"


def list_keys(s: boto3.Session, prefix: str) -> list[dict]:
    out, s3 = [], s.client("s3")
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket(s), Prefix=prefix):
        out += [{"key": o["Key"][len(prefix) :], "bytes": o["Size"]} for o in page.get("Contents", [])]
    return out


def get_object(s: boto3.Session, key: str) -> bytes:
    return s.client("s3").get_object(Bucket=bucket(s), Key=key)["Body"].read()


# --- training jobs ------------------------------------------------------------------------------------------------------


def channel(name: str, uri: str) -> dict:
    return {
        "ChannelName": name,
        "DataSource": {
            "S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}
        },
        "InputMode": "File",
    }


def job_request(
    run: sm.Run,
    suffix: str,
    *,
    image: str,
    role_arn: str,
    channels: dict[str, str],
    program: str,
    instance_type: str = "ml.m5.xlarge",
    max_runtime: int = 900,
    hyperparameters: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
    metrics: list[dict] | None = None,
    checkpoints: bool = True,
    spot: bool = True,
    volume_gb: int = 10,
    entrypoint: list[str] | None = None,
) -> dict:
    """A CreateTrainingJob request in the section 4.4 shape: isolated, KeepAlive 0 sent explicitly, uncompressed
    output, spot with checkpoints, script mode from a `code` channel (no requirements.txt: deps come as a channel)."""
    b, k = bucket(run.session), keys(run)
    req: dict[str, Any] = {
        "TrainingJobName": run.name(suffix),
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image,
            "TrainingInputMode": "File",
            "MetricDefinitions": metrics or [],
        },
        "HyperParameters": {
            "sagemaker_program": program,
            "sagemaker_submit_directory": "/opt/ml/input/data/code",
            **(hyperparameters or {}),
        },
        "InputDataConfig": [channel(n, u) for n, u in channels.items()],
        "OutputDataConfig": {"S3OutputPath": f"s3://{b}/{k['runs']}{suffix}/output/", "CompressionType": "NONE"},
        "ResourceConfig": {
            "InstanceType": instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": volume_gb,
            "KeepAlivePeriodInSeconds": 0,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": max_runtime},
        "EnableNetworkIsolation": True,
        "EnableManagedSpotTraining": spot,
        "Environment": env or {},
        "Tags": run.tags(),
    }
    if entrypoint:  # bypass the DLC's bash entrypoint and the toolkit: the script is PID 1 and gets SIGTERM (S1)
        req["AlgorithmSpecification"]["ContainerEntrypoint"] = entrypoint
    if spot:
        req["StoppingCondition"]["MaxWaitTimeInSeconds"] = max_runtime * 2
    if checkpoints:
        req["CheckpointConfig"] = {
            "S3Uri": f"s3://{b}/{k['runs']}{suffix}/checkpoints/",
            "LocalPath": "/opt/ml/checkpoints",
        }
    return req


def create_job(s: boto3.Session, run: sm.Run, req: dict) -> str:
    """CreateTrainingJob as `s` (the draft operator role in S1-S3); the job is recorded for teardown first."""
    run.record("training-job", req["TrainingJobName"])
    return s.client("sagemaker").create_training_job(**req)["TrainingJobArn"]


def wait_job(s: boto3.Session, name: str, deadline_s: int = 3600, on_poll=None) -> dict:
    smc, t0 = s.client("sagemaker"), time.time()
    while time.time() - t0 < deadline_s:
        d = smc.describe_training_job(TrainingJobName=name)
        if on_poll:
            on_poll(d)
        if d["TrainingJobStatus"] in {"Completed", "Failed", "Stopped"}:
            return d
        time.sleep(15)
    raise TimeoutError(f"training job {name} not terminal after {deadline_s}s")


def summary(d: dict) -> dict:
    """The DescribeTrainingJob fields the spikes record (no credentials or env values)."""

    def ts(k: str) -> str | None:
        return d[k].isoformat() if d.get(k) else None

    rc = d.get("ResourceConfig", {})
    rate = TRAIN_RATE.get(rc.get("InstanceType", ""), 0.0)
    billable = d.get("BillableTimeInSeconds") or 0
    return {
        "name": d["TrainingJobName"],
        "arn": d["TrainingJobArn"],
        "status": d["TrainingJobStatus"],
        "secondary_status": d.get("SecondaryStatus"),
        "failure_reason": d.get("FailureReason"),
        "transitions": [
            {
                "status": t["Status"],
                "start": t["StartTime"].isoformat(),
                "end": t["EndTime"].isoformat() if t.get("EndTime") else None,
                "message": t.get("StatusMessage"),
            }
            for t in d.get("SecondaryStatusTransitions", [])
        ],
        "creation_time": ts("CreationTime"),
        "training_start_time": ts("TrainingStartTime"),
        "training_end_time": ts("TrainingEndTime"),
        "last_modified_time": ts("LastModifiedTime"),
        "wall_seconds": round((d["TrainingEndTime"] - d["CreationTime"]).total_seconds(), 1)
        if d.get("TrainingEndTime")
        else None,
        "training_time_s": d.get("TrainingTimeInSeconds"),
        "billable_time_s": d.get("BillableTimeInSeconds"),
        "spot": d.get("EnableManagedSpotTraining"),
        "instance_type": rc.get("InstanceType"),
        "keep_alive_s": rc.get("KeepAlivePeriodInSeconds"),
        "warm_pool": d.get("WarmPoolStatus"),
        "retained_billable_s": (d.get("WarmPoolStatus") or {}).get("ResourceRetainedBillableTimeInSeconds"),
        "network_isolation": d.get("EnableNetworkIsolation"),
        "model_artifacts": (d.get("ModelArtifacts") or {}).get("S3ModelArtifacts"),
        "output_config": d.get("OutputDataConfig"),
        "final_metrics": [{"name": m["MetricName"], "value": m["Value"]} for m in d.get("FinalMetricDataList", [])],
        "cost_usd": round(billable / 3600 * rate, 5),
        "rate_per_h": rate,
    }


def log_streams(s: boto3.Session, job: str) -> list[str]:
    logs = s.client("logs")
    try:
        pages = logs.get_paginator("describe_log_streams").paginate(
            logGroupName=TRAIN_LOG_GROUP, logStreamNamePrefix=f"{job}/"
        )
        return [st["logStreamName"] for page in pages for st in page["logStreams"]]
    except ClientError as e:
        if e.response["Error"]["Code"] == "ResourceNotFoundException":
            return []
        raise


def log_lines(s: boto3.Session, job: str) -> list[str]:
    logs, out = s.client("logs"), []
    for stream in log_streams(s, job):
        kw = {"logGroupName": TRAIN_LOG_GROUP, "logStreamName": stream, "startFromHead": True}
        token = None
        while True:
            r = logs.get_log_events(**kw, **({"nextToken": token} if token else {}))
            out += [e["message"].rstrip() for e in r["events"]]
            if r.get("nextForwardToken") in {None, token} or not r["events"]:
                break
            token = r["nextForwardToken"]
    return out


def lineage(s: boto3.Session, run: sm.Run, job_arn: str) -> dict:
    """What SageMaker made around a training job: trial components, lineage associations and anything else tagged
    with the run (read-only)."""
    smc = s.client("sagemaker")
    tcs = []
    for page in smc.get_paginator("list_trial_components").paginate(SourceArn=job_arn):
        tcs += [t["TrialComponentName"] for t in page["TrialComponentSummaries"]]
    assoc = []
    for side in ("SourceArn", "DestinationArn"):
        try:
            for page in smc.get_paginator("list_associations").paginate(**{side: job_arn}):
                assoc += [
                    {"source": a["SourceArn"], "destination": a["DestinationArn"], "type": a.get("AssociationType")}
                    for a in page["AssociationSummaries"]
                ]
        except ClientError as e:
            assoc.append({side: e.response["Error"]["Code"]})
    tagging = s.client("resourcegroupstaggingapi")
    tagged = [
        r["ResourceARN"]
        for page in tagging.get_paginator("get_resources").paginate(
            TagFilters=[{"Key": "gpubox:deployment", "Values": [run.run_id]}]
        )
        for r in page["ResourceTagMappingList"]
    ]
    return {"trial_components": tcs, "associations": assoc, "tagged_resources": tagged}


def teardown(run: sm.Run) -> list[dict]:
    """The reaper's teardown for this run (training jobs stopped and deleted, their log streams, the run's bucket
    prefixes), as admin, verified."""
    record_prefixes(run)
    return sm.teardown(run)


def code_of(fn) -> str:
    try:
        fn()
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def compare_golden(golden: list[dict], call, tol: float = 1e-3) -> dict:
    """Replay golden.jsonl through a server (`call(body) -> {"entities": [...]}`): for each row and model, the served
    spans must equal the job's and every score must be within `tol`. A span whose score is within `tol` of the
    threshold may flip either way between builds: it's reported as borderline, not as a mismatch."""
    requests, max_delta, mismatches, borderline = 0, 0.0, [], []
    for g in golden:
        for which, key in (("none", "base"), ("tuned", "tuned")):
            want = g[key]
            got = call({"text": g["text"], "labels": want["labels"], "threshold": want["threshold"], "adapter": which})
            requests += 1
            w = {(e["label"], e["start"], e["end"]): e["score"] for e in want["entities"]}
            h = {(e["label"], e["start"], e["end"]): e["score"] for e in got.get("entities", [])}
            for span in sorted(w.keys() | h.keys()):
                item = {"id": g["id"], "model": key, "span": list(span), "want": w.get(span), "got": h.get(span)}
                if span in w and span in h:
                    max_delta = max(max_delta, abs(w[span] - h[span]))
                    if abs(w[span] - h[span]) > tol:
                        mismatches.append(item)
                elif abs((w.get(span) or h.get(span) or 0.0) - want["threshold"]) <= tol:
                    borderline.append(item)
                else:
                    mismatches.append(item)
    return {
        "requests": requests,
        "rows": len(golden),
        "tol": tol,
        "max_abs_score_delta": max_delta,
        "mismatches": mismatches,
        "borderline": borderline,
        "passed": requests == 2 * len(golden) and not mismatches,
    }


def stage_base(run: sm.Run, repo: str, revision: str) -> str:
    """The base weights for one run under `weights/<app>/<org>--<name>/<sha>/` (read by the training role's
    weights/* grant), the manifest last, deleted at teardown. S3 attempt 2: a parallel session emptied the shared
    weights/ cache between `sm.stage` and the job's download, so S3 stages its own copy."""
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().model_info(repo, revision=revision).sha
    b, s3 = bucket(run.session), run.session.client("s3")
    root = f"weights/{run.app}/"
    prefix = f"{root}{repo.replace('/', '--')}/{sha}/"
    run.record("s3-prefix", f"s3://{b}/{root}")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(snapshot_download(repo, revision=sha, local_dir=tmp))
        files = [p for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts]
        for p in files:
            s3.upload_file(str(p), b, prefix + p.relative_to(local).as_posix())
        manifest = {"repo": repo, "sha": sha, "files": sorted(p.relative_to(local).as_posix() for p in files)}
        s3.put_object(Bucket=b, Key=prefix + "gpubox-manifest.json", Body=json.dumps(manifest).encode())
    return f"s3://{b}/{prefix}"

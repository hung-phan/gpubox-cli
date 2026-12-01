"""T2: the SGLang adapter on a real GPU (the human, 2026-10-24: "Run the adapter's container test once on a real GPU in
the test account (a short SageMaker job on ml.g6.xlarge with the same image and the 9 MB model, under about $2,
cleaned up after) and count its coverage"; 2026-11-17: the account has no ml.g6.xlarge, every GPU test on p4d).
This host has no GPU, and SGLang 0.5.22 can't start without one (Task 3's FINDING), so its answers are only reachable
here.

One training job in us-east-1 on ml.p4d.24xlarge, as the stack's training role, network isolated, max runtime 1800 s:
the pinned SGLang DLC by digest, its entrypoint a driver (sglang_gpu_driver.py) that starts the DLC's own `serve` with
gpubox's adapter bundle and gpubox's env, under coverage as the container tier does, and drives the jobs protocol on
127.0.0.1 against real SGLang serving `yujiepan/stable-diffusion-3-tiny-random` (SGLang's own CI fixture). Its
channels sit under bundles/test-<run>/ (the training role reads bundles/ and datasets/ only), its output under
runs/test-<run>/; the test deletes all of them, then the run's reap. The quota is read first (read only) and the
run never moves to another type. Cost: ml.p4d.24xlarge training at $25.2513/h (instances.json, 2026-10-31) for
about 10-20 billed minutes, about $4-8 (at most 1800 s, $12.63). On p4d the plan fills the node: 8 replicas, one per
A100 (--dp-size 8), so the ping says 8 and the adapter's queue cap is 16.

The job's coverage data (the adapter's lines under /tmp/gpubox-code/gpubox_sglang, pyproject's [tool.coverage.paths])
is combined into build/aws-sglang-gpu.coverage, stamped with the sha256 of the adapter files that ran
(tests/harness/gpu_stamp.py): coverage-finish joins it only while they are unchanged (make test-sglang-gpu)."""

import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from gpubox import instances
from gpubox.config import AppConfig, TargetName
from gpubox.contracts import catalog
from gpubox.contracts.select import Selection
from gpubox.detect.configs import parse
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.ship.bundle import adapter_bundle
from gpubox.targets.sagemaker import preflight
from gpubox.targets.sagemaker.aws import read_stack
from gpubox.targets.sagemaker.logs import fatal_line
from tests.harness import engines_local, gpu_stamp
from tests.integration.aws import t2 as harness
from tests.reaper import reap
from tests.spike import sm

INSTANCE = "ml.p4d.24xlarge"
MAX_RUNTIME_S = 1800
TINY, TINY_SHA = "yujiepan/stable-diffusion-3-tiny-random", "abcdbb999b2d30c35d03efdce0be981e1efac0a4"
REPO = Path(__file__).resolve().parents[3]
DRIVER = Path(__file__).with_name("sglang_gpu_driver.py")
OUT = REPO / "build/sglang-gpu"  # the job's model.tar.gz, extracted (git-ignored)
COVERAGE = gpu_stamp.DATA  # the Makefile's COV_SGLANG_GPU, stamped with the adapter that ran (gpu_stamp.STAMP)
pytestmark = [
    pytest.mark.aws,
    pytest.mark.aws_gpu(reason=f"one {INSTANCE} training job; the GPU quotas are small"),
    pytest.mark.aws_instances(1),
]


def tar_of(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(root, arcname=".")
    return buf.getvalue()


def job_lines(admin, job: str) -> list[str]:
    """The job's log lines (its streams in the shared training group), oldest first."""
    logs, out = admin.client("logs"), []
    streams = logs.describe_log_streams(logGroupName=reap.TRAINING_LOG_GROUP, logStreamNamePrefix=f"{job}/")
    for st in streams["logStreams"]:
        kw = {"logGroupName": reap.TRAINING_LOG_GROUP, "logStreamName": st["logStreamName"], "startFromHead": True}
        while True:
            page = logs.get_log_events(**kw)
            out += [e["message"] for e in page["events"]]
            if not page["events"] or page["nextForwardToken"] == kw.get("nextToken"):
                break
            kw["nextToken"] = page["nextForwardToken"]
    return out


def rendered_env(dep: str, weights: Path, staged: list[tuple[str, int]]) -> dict[str, str]:
    """The env plan renders for the fixture on INSTANCE (planners.engine_render: a replica per GPU, 8 on p4d), with
    SGLang's name for its settings (the repo isn't registered by name), which the driver runs under the job's own
    paths."""
    names = {n for n, _ in staged}
    files = parse(
        names, {n: (weights / n).read_bytes() for n in ("model_index.json", "transformer/config.json") if n in names}
    )
    app = AppConfig(
        deployment=dep,
        app="t2",
        model=TINY,
        revision=TINY_SHA,
        template="",
        target=TargetName.SAGEMAKER,
        engine_args={"model_id": "stable-diffusion-3-medium"},
    )
    sel = Selection("text-to-image", "sglang", "gpu", "", "")
    return engine_render(sel, app, files, instance=INSTANCE, weights_bytes=0, staged=staged).env


def steps(results: dict) -> dict[str, dict]:
    return {s["name"]: s for s in results["steps"]}


def test_the_adapter_drives_real_sglang_on_a_gpu_and_counts_its_coverage(t2):
    assert harness.REGION == "us-east-1" == t2.admin.region_name, "this run is us-east-1 only"
    sq = sm.session(read_only=True).client("service-quotas", region_name=harness.REGION)
    quota = preflight.quota_value(sq, instances.training()[INSTANCE]["quota_code"])
    assert quota >= 1, f"{INSTANCE} training quota is {quota}: stop (never another type)"
    dep = harness.run_id("sglang-gpu")
    admin, job = t2.admin, f"gpubox-{dep}"
    stack = read_stack(admin, "gpubox", harness.REGION)
    s3, bucket = admin.client("s3"), stack.bucket
    code, model, output = f"bundles/test-{dep}/code/", f"bundles/test-{dep}/model/", f"runs/test-{dep}/"
    weights = engines_local.weights_dir(TINY, TINY_SHA)
    ran = gpu_stamp.sources()  # the files adapter_bundle() packs below
    staged = [
        (p.relative_to(weights).as_posix(), p.stat().st_size)
        for p in sorted(weights.rglob("*"))
        if p.is_file() and ".cache" not in p.relative_to(weights).parts
    ]
    uploads = {
        f"{code}driver.py": DRIVER.read_bytes(),
        f"{code}env.json": json.dumps(rendered_env(dep, weights, staged)).encode(),
        f"{code}bundle.tar.gz": adapter_bundle().data,
        f"{code}cov-site.tar.gz": tar_of(engines_local.sglang_coverage() / "site"),
        f"{code}image.png": catalog.load().example("image.png"),
    }
    uploads |= {f"{model}{n}": (weights / n).read_bytes() for n, _ in staged}
    tags = [
        {"Key": "gpubox:app", "Value": f"test-{dep}"},
        {"Key": "gpubox:deployment", "Value": dep},
        {"Key": "gpubox:version", "Value": "t2"},
    ]
    channel = {"S3DataType": "S3Prefix", "S3DataDistributionType": "FullyReplicated"}
    try:
        for key, data in uploads.items():
            s3.put_object(Bucket=bucket, Key=key, Body=data)
        admin.client("sagemaker").create_training_job(
            TrainingJobName=job,
            RoleArn=stack.train_role_arn,
            AlgorithmSpecification={
                "TrainingImage": images.engine("sglang").uri,  # the pinned digest
                "TrainingInputMode": "File",
                "ContainerEntrypoint": ["python3", "/opt/ml/input/data/code/driver.py"],
            },
            InputDataConfig=[
                {"ChannelName": name, "DataSource": {"S3DataSource": {**channel, "S3Uri": f"s3://{bucket}/{prefix}"}}}
                for name, prefix in (("code", code), ("model", model))
            ],
            OutputDataConfig={"S3OutputPath": f"s3://{bucket}/{output}"},
            ResourceConfig={
                "InstanceType": INSTANCE,
                "InstanceCount": 1,
                "VolumeSizeInGB": 30,
                "KeepAlivePeriodInSeconds": 0,
            },
            StoppingCondition={"MaxRuntimeInSeconds": MAX_RUNTIME_S},
            EnableNetworkIsolation=True,
            Tags=tags,
        )
        deadline = time.monotonic() + MAX_RUNTIME_S + 1800  # its max runtime and the wait for it to start
        while True:
            d = admin.client("sagemaker").describe_training_job(TrainingJobName=job)
            if d["TrainingJobStatus"] in reap.TERMINAL or time.monotonic() > deadline:
                break
            time.sleep(30)
        harness.measured("sglang-gpu-job", status=d["TrainingJobStatus"], **t2.job_times(job))
        lines = job_lines(admin, job)
        assert d["TrainingJobStatus"] == "Completed", (d.get("FailureReason"), fatal_line(lines, "sglang"), lines[-40:])
        key = d["ModelArtifacts"]["S3ModelArtifacts"].split(f"s3://{bucket}/", 1)[1]
        shutil.rmtree(OUT, ignore_errors=True)  # an older run's files never count
        OUT.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read())) as tar:
            tar.extractall(OUT, filter="data")
        results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
        data = sorted(str(p) for p in (OUT / "coverage").iterdir())
        if data:  # the adapter's and the video adapter's processes
            subprocess.run(
                [sys.executable, "-m", "coverage", "combine", "-q", "--keep", f"--data-file={COVERAGE}", *data],
                cwd=REPO,
                check=True,
                capture_output=True,
                timeout=300,
            )
            gpu_stamp.STAMP.write_text(json.dumps(ran, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        by = steps(results)
        assert results["errors"] == [], (results["errors"], results["log_tail"])
        ping = by["ping"]["body"]
        assert (by["ping"]["http"], ping["pipeline"], ping["output"], ping["replicas"]) == (
            200,
            "StableDiffusion3Pipeline",
            "image",
            instances.training()[INSTANCE]["gpu"]["count"],
        ), ping
        assert by["submit"]["http"] == 200 and results["png"] and results["opened"] == ["PNG", 64, 64], results
        assert (by["fetch out of range"]["http"], by["delete"]["body"]) == (
            400,
            {"id": by["submit"]["body"]["id"], "deleted": True},
        )
        assert (by["status after delete"]["http"], by["status after delete"]["body"]["error"]) == (404, "job-gone")
        assert by["task_type not the model's"]["http"] == 400
        failed = [s for s in results["steps"] if s["body"].get("status") == "failed"]
        assert failed and "SGLang refused it" in failed[-1]["body"]["error"], results["steps"]  # its 422, the job's
        video = by["video submit SGLang refuses"]
        assert video["http"] == 400 and "VIDEO" in video["body"]["message"], video  # SGLang's own refusal
        assert by["video status unknown"]["http"] == by["video delete unknown"]["http"] == 404
        assert results["sigterm_exit"] == 0, results["log_tail"]  # sglang serve stopped, the adapter exited
        assert "gpubox-sglang: stopping on SIGTERM" in results["log_tail"], results["log_tail"]  # never read as a crash
        assert data, "no coverage data came back"
    finally:
        found = [
            o["Key"]
            for prefix in (f"bundles/test-{dep}/", output)
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for o in page.get("Contents", [])
        ]
        for key in sorted(set(found) | set(uploads)):
            s3.delete_object(Bucket=bucket, Key=key)
        left = reap.reap(admin, reap.find(admin, dep, s3_prefixes=(f"bundles/test-{dep}/", output)), apply=True)
        assert left == [], left

"""gpubox's in-image training entrypoints in the pinned Ray CPU image (T1, $0), under coverage as the SGLang T1 records
its adapter: the EKS driver (train_driver.py, the RayJob's entrypoint) runs a one-worker gloo TorchTrainer whose loop
runs train.py's main() with the rank env and no bucket (nothing uploaded, as on k3d), and the SageMaker launcher
(train_launch.py) reads a resourceconfig.json and hands its torchrun line to exec. Both from the repo's own source,
mounted read-only at its host path, so the data needs no path map; --network none. The image lacks pyarrow, which
`import ray.train` needs (test_k3d_train.py's Q1): it rides the coverage site, as S3 mode's gpubox-deps copy carries it.
The data goes to build/containers-train.coverage (the Makefile's COV_TRAIN_T1), which coverage-finish joins. With
GPUBOX_T2=1 one run also syncs GPUBOX_OUT to the kept stack's bucket (rank 0's S3 half, $0): on Docker's default bridge
(egress only, nothing published), as the operator role under a session policy that may only put under its own
runs/test-<run>/ prefix, whose keys the test deletes and the reaper's verify sweeps."""

import importlib.metadata
import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gpubox.config import TRAIN_PYARROW
from gpubox.engines import images
from tests.harness import engines_local, testenv
from tests.spike import sm

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
IMAGE = images.engine("ray-cpu").uri
REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src/gpubox"
SITE = REPO / "build/t1-train"  # the image's Python's coverage and pyarrow, and the containers' data
COVERAGE = REPO / "build/containers-train.coverage"
# the test's train.py; Ray kills its workers at the end, so the coverage of the loop's thread is saved once it ends
TRAIN = """import os
import threading

import coverage


def main():
    loop, cov = threading.current_thread(), coverage.Coverage.current()
    if cov is not None:
        threading.Thread(target=lambda: (loop.join(), cov.save())).start()
    print("rank", os.environ["RANK"], "of", os.environ["WORLD_SIZE"], flush=True)
    if os.environ.get("GPUBOX_BUCKET"):
        with open(os.path.join(os.environ["GPUBOX_OUT"], "model.txt"), "w") as f:
            f.write("trained")
    return int(os.environ.get("TRAIN_EXIT", "0"))
"""


def site() -> Path:
    """SITE/site with the dev group's coverage and the pinned pyarrow for the image's Python (3.13, ray-cpu's), a
    sitecustomize.py that starts coverage in every process (Ray's workers too), the coveragerc and out/. Installed once."""
    lib, version = SITE / "site", importlib.metadata.version("coverage")
    if not (lib / f"coverage-{version}.dist-info").is_dir():
        uv = shutil.which("uv") or "uv"
        pins = [f"coverage=={version}", f"pyarrow=={TRAIN_PYARROW}"]
        flags = ["--python-version", "3.13", "--python-platform", "x86_64-manylinux_2_28", "--only-binary", ":all:"]
        subprocess.run(
            [uv, "pip", "install", "--quiet", "--no-deps", "--target", str(lib), *flags, *pins],
            check=True,
            capture_output=True,
            timeout=900,
        )
    (lib / "sitecustomize.py").write_text("import coverage\n\ncoverage.process_startup()\n", encoding="utf-8")
    (SITE / "coveragerc").write_text(
        f"[run]\nsource = {SRC}\ndata_file = /cov/out/containers-train.coverage\nbranch = true\nparallel = true\n"
        "sigterm = true\npatch = execv, _exit\n",
        encoding="utf-8",
    )
    (SITE / "out").mkdir(exist_ok=True)
    return SITE


@pytest.fixture(scope="module")
def cov(docker_config):
    """SITE, fresh out/; afterwards its data files are combined into COVERAGE."""
    root = site()
    for old in (root / "out").iterdir():
        old.unlink()
    yield root
    if any((root / "out").iterdir()):
        subprocess.run(
            [sys.executable, "-m", "coverage", "combine", "-q", f"--data-file={COVERAGE}", str(root / "out")],
            cwd=REPO,
            check=True,
            capture_output=True,
            timeout=300,
        )


def run(
    docker_config: Path, cov: Path, code: Path, script: str, *mounts: str, network: str = "none", **env: str
) -> tuple[int, str]:
    """`python <SRC>/<script>` in the image as this user, on `network` (none by default), the source read-only at its
    host path and `code` (train.py) on PYTHONPATH: (exit code, logs)."""
    name = f"{engines_local.NAME_PREFIX}train-driver-{secrets.token_hex(3)}"
    env = {"PYTHONPATH": f"{code}:/cov/site", "COVERAGE_PROCESS_START": "/cov/coveragerc", "HOME": "/tmp", **env}  # noqa: S108  the container's own /tmp
    try:
        engines_local.docker(
            "run",
            "-d",
            "--pull=never",
            "--name",
            name,
            "--network",
            network,
            "--shm-size=1g",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            f"--label={engines_local.OWNER_LABEL}={engines_local.owner()}",
            f"--volume={SRC}:{SRC}:ro",
            f"--volume={code}:{code}:ro",
            f"--volume={cov}:/cov",
            *(f"--volume={m}" for m in mounts),
            *(f"--env={k}={v}" for k, v in env.items()),
            "--entrypoint",
            "python",
            IMAGE,
            f"{SRC}/{script}",
            config=docker_config,
        )
        exit_code = int(engines_local.docker("wait", name, config=docker_config, timeout=600))
        return exit_code, engines_local.logs(name, docker_config)
    finally:
        engines_local.remove("rm", "-f", name, config=docker_config)


def test_the_eks_driver_runs_train_py_on_a_gloo_worker_with_its_rank(tmp_path, docker_config, cov):
    code = tmp_path / "code"
    code.mkdir()
    (code / "train.py").write_text(TRAIN, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    exit_code, text = run(
        docker_config,
        cov,
        code,
        "train_driver.py",
        GPUBOX_NODES="1",
        GPUBOX_CPUS="1",
        GPUBOX_OUT=str(out),
    )
    assert exit_code == 0 and "rank 0 of 1" in text, text[-3000:]
    exit_code, text = run(
        docker_config,
        cov,
        code,
        "train_driver.py",
        GPUBOX_NODES="1",
        GPUBOX_CPUS="1",
        GPUBOX_OUT=str(out),
        TRAIN_EXIT="3",
    )
    assert exit_code != 0 and "train.py's main() returned 3" in text, text[-3000:]


def test_the_sagemaker_launcher_hands_torchrun_its_hosts(tmp_path, docker_config, cov):
    code = tmp_path / "code"
    code.mkdir()
    (code / "train.py").write_text(TRAIN, encoding="utf-8")
    config = tmp_path / "config"
    config.mkdir()
    (config / "resourceconfig.json").write_text(
        json.dumps({"current_host": "algo-2", "hosts": ["algo-1", "algo-2"]}), encoding="utf-8"
    )
    _, text = run(docker_config, cov, code, "train_launch.py", f"{config}:/opt/ml/input/config:ro")
    # torchrun itself can't rendezvous here (no algo-1, no network): what matters is the line it was handed
    assert "gpubox-launch: torchrun --nnodes=2 --node-rank=1 --master-addr=algo-1" in text, text[-3000:]


@pytest.mark.skipif(testenv.get("GPUBOX_T2") != "1", reason="the S3 sync writes to the test account: GPUBOX_T2=1")
def test_the_eks_driver_syncs_gpubox_out_to_the_runs_prefix(tmp_path, docker_config, cov):
    admin, run_id = sm.session(), f"t1-sync-{secrets.token_hex(3)}"
    outputs = sm.stack_outputs(admin)
    bucket, own = outputs["BucketName"], f"runs/test-{run_id}/"
    prefix = f"{own}gpubox-train/output/model/"
    put = {"Effect": "Allow", "Action": "s3:PutObject", "Resource": f"arn:aws:s3:::{bucket}/{own}*"}
    c = admin.client("sts").assume_role(
        RoleArn=outputs["RoleArn"],
        RoleSessionName=f"gpubox-{run_id}",
        DurationSeconds=900,
        Policy=json.dumps({"Version": "2012-10-17", "Statement": [put]}),
    )["Credentials"]
    code, out = tmp_path / "code", tmp_path / "out"
    code.mkdir()
    out.mkdir()
    (code / "train.py").write_text(TRAIN, encoding="utf-8")
    s3 = admin.client("s3")
    try:
        exit_code, text = run(
            docker_config,
            cov,
            code,
            "train_driver.py",
            f"{out}:{out}",
            network="bridge",
            GPUBOX_NODES="1",
            GPUBOX_CPUS="1",
            GPUBOX_OUT=str(out),
            GPUBOX_BUCKET=bucket,
            GPUBOX_RUN_OUTPUT=prefix,
            AWS_DEFAULT_REGION=sm.REGION,
            AWS_ACCESS_KEY_ID=c["AccessKeyId"],
            AWS_SECRET_ACCESS_KEY=c["SecretAccessKey"],
            AWS_SESSION_TOKEN=c["SessionToken"],
        )
        assert exit_code == 0 and f"synced {out} to s3://" in text, text[-3000:]
        keys = {o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=own).get("Contents", [])}
        assert keys == {f"{own}gpubox-train/gpubox-started", f"{prefix}model.txt"}, keys
        assert s3.get_object(Bucket=bucket, Key=f"{prefix}model.txt")["Body"].read() == b"trained"
    finally:
        for o in s3.list_objects_v2(Bucket=bucket, Prefix=own).get("Contents", []):
            s3.delete_object(Bucket=bucket, Key=o["Key"])
        assert s3.list_objects_v2(Bucket=bucket, Prefix=own).get("KeyCount", 0) == 0

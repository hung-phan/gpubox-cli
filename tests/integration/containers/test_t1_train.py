"""The training job contract in the pinned Ray CPU image (M1c Task 6c, T1, $0): train.py run as SageMaker runs the
job, offline (--network none), code and data read-only at the channel mounts, /opt/ml/model writable, the job's env
(train.job_env) and `python /opt/ml/input/data/code/train.py` as the entrypoint. Read-only AWS: at most one
ecr:GetAuthorizationToken, none once Docker has the image (engines_local.pull)."""

import hashlib
import json
import os
import secrets
import shutil
import time
from importlib import resources
from pathlib import Path

import pytest

from gpubox import gate
from gpubox.config import AppConfig, TargetName, TrainConfig
from gpubox.engines import images
from gpubox.targets.sagemaker import train
from tests.harness import engines_local
from tests.harness.helpers import echo_data, echo_train

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
IMAGE = images.engine("ray-cpu").uri
SKELETON = Path(str(resources.files("gpubox.templates").joinpath("apps/train/train.py")))
CFG = AppConfig(
    deployment="tune-0a1b2c",
    app="tune",
    model="",
    revision="",
    template="",
    target=TargetName.SAGEMAKER_TRAINING,
    instance_type="ml.c5.xlarge",
    train=TrainConfig(),
)
STOP_S = 30  # SageMaker's grace after SIGTERM


def run_job(tmp_path: Path, docker_config: Path, extra_env: dict[str, str], *, stop_after_step: bool = False):
    """The job's container run to its end: (exit code, seconds from `docker stop` to exit or None, logs, eval.json)."""
    code, data, out = tmp_path / "code", tmp_path / "data", tmp_path / "out"
    code.mkdir()
    (code / train.SCRIPT).write_text(echo_train(SKELETON.read_text(encoding="utf-8")), encoding="utf-8")
    echo_data(data)
    out.mkdir(mode=0o777)
    out.chmod(0o777)  # the container's user writes it
    env = train.job_env(CFG, revision="", instance="ml.c5.xlarge", has_deps=False) | extra_env
    name = f"{engines_local.NAME_PREFIX}train-{secrets.token_hex(3)}"
    mounts = [(code, train.CODE_MOUNT, "ro"), (data, train.DATA_MOUNT, "ro"), (out, train.OUT_DIR, "rw")]
    stopped = None
    try:
        engines_local.docker(
            "run",
            "-d",
            "--pull=never",
            "--name",
            name,
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--env",
            "HOME=/tmp",  # files the host can delete
            f"--label={engines_local.OWNER_LABEL}={engines_local.owner()}",
            "--entrypoint",
            "python",
            *(f"--env={k}={v}" for k, v in env.items()),
            *(f"--volume={h.resolve()}:{m}:{mode}" for h, m, mode in mounts),
            IMAGE,
            f"{train.CODE_MOUNT}/{train.SCRIPT}",
            config=docker_config,
        )
        if stop_after_step:
            deadline = time.monotonic() + 120
            while "step=" not in engines_local.logs(name, docker_config):
                assert time.monotonic() < deadline, engines_local.logs(name, docker_config)[-3000:]
                time.sleep(0.5)
            t0 = time.monotonic()
            engines_local.docker("stop", "-t", str(STOP_S), name, config=docker_config, timeout=STOP_S + 60)
            stopped = time.monotonic() - t0
        exit_code = int(engines_local.docker("wait", name, config=docker_config, timeout=300))
        text = engines_local.logs(name, docker_config)
    finally:
        engines_local.remove("rm", "-f", name, config=docker_config)
    body = (out / gate.EVAL_FILE).read_bytes() if (out / gate.EVAL_FILE).exists() else None
    return exit_code, stopped, text, body


def test_the_job_runs_to_a_passing_eval(tmp_path, docker_config):
    started = time.monotonic()
    code, _, text, body = run_job(tmp_path, docker_config, {"ECHO_STEPS": "1", "ECHO_SLEEP_S": "0"})
    print(f"case 1: exit {code}, {time.monotonic() - started:.1f} s")
    sha = hashlib.sha256((tmp_path / "data" / "test.jsonl").read_bytes()).hexdigest()
    assert code == 0, text[-3000:]
    assert "step=0 loss=1.0" in text
    assert gate.verdict(body, sha)["verdict"] == "passed"


def test_sigterm_reaches_train_py_which_writes_an_incomplete_eval(tmp_path, docker_config):
    code, stopped, text, body = run_job(
        tmp_path, docker_config, {"ECHO_STEPS": "3", "ECHO_SLEEP_S": "300"}, stop_after_step=True
    )
    print(f"case 2: exit {code}, docker stop to exit {stopped:.1f} s")
    sha = hashlib.sha256((tmp_path / "data" / "test.jsonl").read_bytes()).hexdigest()
    assert code == 0 and stopped < STOP_S, (code, stopped, text[-3000:])
    assert body is not None and json.loads(body)["complete"] is False
    assert gate.verdict(body, sha)["verdict"] == "incomplete"

"""The GLiNER2 LoRA fixture (tests/fixtures/apps/gliner2_lora) run once at $0 before the paid T2: its train.py as
SageMaker runs the job, offline (--network none), in the pinned Ray CPU image, with its deps vendored by gpubox's own
vendor path (real PyPI), the base weights from the T1 weights cache and a small split of the spike's synthetic data,
for one epoch. Read-only AWS: at most one ecr:GetAuthorizationToken, none once Docker has the image."""

import hashlib
import json
import os
import secrets
import shutil
import tarfile
import time
from pathlib import Path

import pytest

from gpubox import gate
from gpubox.config import AppConfig, CodeConfig, TargetName, TrainConfig
from gpubox.engines import images
from gpubox.ship import model_dir, vendor
from gpubox.targets.sagemaker import train
from tests.harness import engines_local
from tests.spike.ft import s3_data

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
IMAGE = images.engine("ray-cpu").uri
APP = Path(__file__).resolve().parents[2] / "fixtures/apps/gliner2_lora"
MODELS = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
BASE = "fastino/gliner2-base-v1"
CFG = AppConfig(
    deployment="tune-0a1b2c",
    app="tune",
    model=BASE,
    revision="",
    template="",
    target=TargetName.SAGEMAKER_TRAINING,
    instance_type="ml.c5.xlarge",
    train=TrainConfig(),
)
TIMEOUT_S = 1800


def test_the_lora_train_runs_offline_and_writes_an_adapter_a_golden_and_an_eval(tmp_path, docker_config, gpubox_home):
    where, code, data, out = tmp_path / "app", tmp_path / "code", tmp_path / "data", tmp_path / "out"
    (where / "train").mkdir(parents=True)
    shutil.copy(APP / "train/train.py", where / "train" / train.SCRIPT)
    shutil.copy(APP / "requirements.txt", where / "requirements.txt")
    s3_data.build(data, rows_per_template=4)
    v = vendor.vendor(where, CodeConfig(), images.engine("ray-cpu"))  # the code `train plan` runs; real PyPI
    assert v is not None
    shutil.copytree(where / "train", code)
    with tarfile.open(v.packed.path, mode="r:gz") as tar:
        tar.extractall(code / model_dir.DEPS, filter="data")
    (code / model_dir.WEIGHTS).mkdir()  # the mount point of the weights, as the code channel lays them out
    weights = engines_local.weights_dir(BASE, MODELS[BASE]["sha"])
    out.mkdir(mode=0o777)
    out.chmod(0o777)  # the container's user writes it
    env = train.job_env(CFG, revision=MODELS[BASE]["sha"], instance="ml.c5.xlarge", has_deps=True) | {"EPOCHS": "1"}
    mounts = [
        (code, train.CODE_MOUNT, "ro"),
        (weights, f"{train.CODE_MOUNT}/{model_dir.WEIGHTS}", "ro"),
        (data, train.DATA_MOUNT, "ro"),
        (out, train.OUT_DIR, "rw"),
    ]
    name = f"{engines_local.NAME_PREFIX}lora-{secrets.token_hex(3)}"
    started = time.monotonic()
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
            "HOME=/tmp",
            "--env",
            "USER=job",  # files the host can delete; torch wants a user name
            f"--label={engines_local.OWNER_LABEL}={engines_local.owner()}",
            "--entrypoint",
            "python",
            *(f"--env={k}={v}" for k, v in env.items()),
            *(f"--volume={h.resolve()}:{m}:{mode}" for h, m, mode in mounts),
            IMAGE,
            f"{train.CODE_MOUNT}/{train.SCRIPT}",
            config=docker_config,
        )
        exit_code = int(engines_local.docker("wait", name, config=docker_config, timeout=TIMEOUT_S))
        text = engines_local.logs(name, docker_config)
    finally:
        engines_local.remove("rm", "-f", name, config=docker_config)
    print(f"lora job: exit {exit_code}, {time.monotonic() - started:.0f} s")
    assert exit_code == 0, text[-3000:]
    assert "step=" in text, text[-3000:]
    assert any((out / "adapter").glob("adapter_model*")) and (out / "adapter/adapter_config.json").is_file()
    sha = hashlib.sha256((data / "test.jsonl").read_bytes()).hexdigest()
    assert gate.verdict((out / gate.EVAL_FILE).read_bytes(), sha)["verdict"] in {
        "insufficient-evidence",
        "passed",
        "failed",
    }
    golden = [json.loads(line) for line in (out / "golden.jsonl").read_text(encoding="utf-8").splitlines()]
    assert golden and all({"threshold", "entities"} <= g["base"].keys() == g["tuned"].keys() for g in golden)

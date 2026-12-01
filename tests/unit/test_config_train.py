"""gpubox.toml for a training run (M1c): target sagemaker-training needs [train]; deploy-only keys refuse; from_run
is a v 3 serving app's key."""

import dataclasses
from pathlib import Path

import pytest

from gpubox import instances
from gpubox.config import AppConfig, CodeConfig, TargetName, TrainConfig, dump_app, load_app_bytes
from gpubox.errors import GpuboxError

P = Path("gpubox.toml")
HEAD = 'v = 3\ndeployment = "tune-0a1b2c"\napp = "tune"\nmodel = ""\nrevision = ""\n'


def load(text: str) -> AppConfig:
    return load_app_bytes(text.encode(), P)


def test_a_training_app_round_trips():
    cfg = AppConfig(
        "tune-0a1b2c",
        "tune",
        "",
        "",
        "",
        TargetName.SAGEMAKER_TRAINING,
        instance_type="ml.c5.xlarge",
        v=3,
        code=CodeConfig(dir="train"),
        train=TrainConfig(spot=False, max_runtime_s=3600),
    )
    back = load(dump_app(cfg))
    assert load(dump_app(dataclasses.replace(cfg, train=TrainConfig(nodes=2)))).train == TrainConfig(nodes=2)
    assert "nodes" not in dump_app(cfg)  # one node: today's file
    assert back.code
    assert (back.target, back.train, back.code.dir) == (TargetName.SAGEMAKER_TRAINING, cfg.train, "train")


@pytest.mark.parametrize(
    ("extra", "words"),
    [
        ('target = "sagemaker"\n[train]\n', "[train]"),  # [train] on an endpoint app
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n', "[train]"),  # a training app needs it
        (
            f'target = "{TargetName.SAGEMAKER_TRAINING}"\ninstance_type = "ml.c5d.xlarge"\n[train]\n',
            "training",
        ),  # a hosting type only
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\nnetwork = "open"\n[train]\n', "isolated"),
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\ntest = "../x.jsonl"\n', "test"),
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\nmax_runtime = "30s"\n', "max_runtime"),
        (
            f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\nmax_runtime = "11h"\n',
            "max_runtime",
        ),  # over R14's 10 h
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\nmax_cost_usd = 0\n', "max_cost_usd"),
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\nnodes = 0\n', "train.nodes"),
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\nnodes = 9\n', "train.nodes"),
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\nnodes = true\n', "train.nodes"),
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\ndata = "train"\n[code]\ndir = "train"\n', "data"),
        (f'target = "{TargetName.SAGEMAKER_TRAINING}"\nfrom_run = "tune-0a1b2c"\n[train]\n', "from_run"),
        ('target = "sagemaker"\nfrom_run = "not an id"\n', "from_run"),
    ],
)
def test_bad_training_files_are_refused_naming_the_key(extra, words):
    with pytest.raises(GpuboxError) as e:
        load(HEAD + extra)
    assert words in e.value.cause


def test_defaults_and_durations():
    cfg = load(HEAD + f'target = "{TargetName.SAGEMAKER_TRAINING}"\n[train]\n')
    assert cfg.train
    assert cfg.train == TrainConfig() and cfg.train.max_runtime_s == 7200  # "2h": over startup_timeout's 60m
    assert load(dump_app(cfg)).train == cfg.train  # max_runtime written as "120m"


def test_from_run_needs_v3():
    with pytest.raises(GpuboxError, match="v = 3"):
        load(HEAD.replace("v = 3", "v = 2") + 'target = "sagemaker"\nfrom_run = "tune-0a1b2c"\n')
    assert load(HEAD + 'target = "sagemaker"\nfrom_run = "tune-0a1b2c"\n').from_run == "tune-0a1b2c"


def test_the_training_allowlist():
    rows = instances.training()
    assert {"ml.c5.xlarge", "ml.g6.xlarge"} <= set(rows) and "ml.c5d.xlarge" not in rows  # sample rows
    assert (
        rows["ml.c5.xlarge"]["quota_code"] == "L-E2BB44FE" and rows["ml.c5.xlarge"]["spot_quota_code"] == "L-6FA0D387"
    )
    assert instances.price("ml.c5.xlarge", "us-east-1", training=True)["usd"] == 0.204
    assert instances.DEFAULT_TRAINING in instances.training()

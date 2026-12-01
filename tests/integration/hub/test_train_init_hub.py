"""`train init` of a real Hub model: the pinned commit, the default dir and the staged selection."""

import json
import re

import pytest
from typer.testing import CliRunner

from gpubox.cli import app
from gpubox.ship import weights

REPO = "BAAI/bge-small-en-v1.5"  # the smallest ungated model in tests/fixtures/models.json

pytestmark = pytest.mark.network


def test_train_init_pins_the_model_and_lists_the_staged_files(gpubox_home, tmp_path, monkeypatch):
    from gpubox.detect import detect

    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(app, ["--json", "train", "init", REPO], env={"HOME": str(gpubox_home)})
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout.splitlines()[-1])
    assert doc["model"] == REPO and re.fullmatch(r"[0-9a-f]{40}", doc["revision"])
    assert doc["app_dir"] == str(tmp_path.resolve() / "BAAI--bge-small-en-v1.5-train")
    meta = detect(REPO, doc["revision"], target="sagemaker", init=True).meta
    assert doc["files"] == [n for n, _ in weights.select(meta.files, code=True)]

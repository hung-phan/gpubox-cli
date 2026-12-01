"""[weights.<name>] on the real Hub (2026-11-04 spec, part C): init --blank --weights pins each repo, and plan reads
each one and refuses a table with no revision, naming the sha to pin, before any AWS call."""

import dataclasses
import json

import pytest

from gpubox import targets
from gpubox.config import UserConfig, WeightsConfig, load_app
from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from tests.integration.local.test_cli_core import run

REPO = "hf-internal-testing/tiny-random-bert"


@pytest.mark.network
def test_init_blank_weights_pins_each_repo_and_plan_refuses_one_with_no_revision(gpubox_home, tmp_path):
    d = tmp_path / "pipe"
    r = run(gpubox_home, "init", "--blank", "--dir", str(d), "--weights", f"bert={REPO}", "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("init", doc)
    sha = fetch(REPO, "main").sha
    assert doc["task"] == "custom" and doc["weights"]["bert"]["revision"] == sha
    assert "config.json" in doc["weights"]["bert"]["files"]
    cfg = load_app(d / "gpubox.toml")
    assert cfg.task == "custom" and cfg.weights == {"bert": WeightsConfig(REPO, sha)}
    assert (d / "app" / "deployment.py").exists()
    unpinned = dataclasses.replace(cfg, weights={"bert": WeightsConfig(REPO)})
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("deploy", unpinned, UserConfig(), region="us-east-1")
    assert e.value.code == "weights-unpinned" and f'revision = "{sha}"' in e.value.fix
    model = run(gpubox_home, "init", REPO, "--dir", str(tmp_path / "m"), "--weights", f"bert={REPO}", "--json")
    # a model init that picks custom takes --weights too, each repo once (the model too)
    assert model.exit_code == 2 and "each name and repo once" in model.stdout

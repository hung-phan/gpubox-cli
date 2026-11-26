"""Part D: init MODEL --instance-type T --add-model NAME=REPO on real Hub repos writes one [models.<name>] table per
repo, each pinned to the commit init read, with its task and engine (the same repos as test_init_engine_tasks)."""

import json

import pytest
import tomllib
from typer.testing import CliRunner

from gpubox.cli import app


@pytest.mark.network
def test_init_writes_a_pinned_table_per_added_model(gpubox_home, tmp_path):
    out = tmp_path / "app"
    argv = [
        "--json",
        "--dir",
        str(out),
        "init",
        "Qwen/Qwen3-0.6B",
        "--instance-type",
        "ml.g6.12xlarge",
        "--add-model",
        "emb=BAAI/bge-small-en-v1.5",
        "--add-model",
        "rr=cross-encoder/ms-marco-MiniLM-L6-v2",
    ]
    r = CliRunner().invoke(app, argv)
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout.splitlines()[-1])["engine"] == "vllm"
    models = tomllib.loads((out / "gpubox.toml").read_text())["models"]
    assert list(models) == ["emb", "rr"]
    assert (models["emb"]["task"], models["emb"]["engine"]) == ("embeddings", "tei")
    assert (models["rr"]["task"], models["rr"]["engine"]) == ("text-ranking", "tei")
    assert all(len(m["revision"]) == 40 for m in models.values())  # pinned to a commit, never main

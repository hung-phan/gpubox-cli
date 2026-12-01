"""Part D: init --add-model's refusals, each before any Hub read: it needs a model ID, --on sagemaker and
a GPU --instance-type, never --image, and never names the main model again."""

import json

import pytest
from typer.testing import CliRunner

from gpubox.cli import app


def test_add_model_refusals_come_before_any_hub_read(gpubox_home, tmp_path):
    base = ["--json", "--dir", str(tmp_path / "app"), "init"]
    cases = [
        ["org/chat", "--add-model", "emb=org/emb"],  # no --instance-type
        ["--blank", "--instance-type", "ml.g6.12xlarge", "--add-model", "emb=org/emb"],
        ["org/chat", "--on", "eks", "--add-model", "emb=org/emb"],
        ["org/chat", "--instance-type", "ml.g6.12xlarge", "--add-model", "emb=org/chat"],
        ["--image", "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/x:1", "--add-model", "emb=org/emb"],
        ["org/chat", "--upgrade", "--add-model", "emb=org/emb"],
        ["org/chat", "--instance-type", "ml.g6.12xlarge", "--add-model", "emb"],
        ["org/chat", "--instance-type", "ml.c6i.xlarge", "--add-model", "emb=org/emb"],  # [models] needs a GPU
    ]
    for extra in cases:
        r = CliRunner().invoke(app, [*base, *extra], env={"HOME": str(gpubox_home)})
        assert r.exit_code == 2, (extra, r.output)
        assert "add-model" in json.loads(r.stdout.splitlines()[-1])["error"]["cause"], (extra, r.output)
    assert not (tmp_path / "app").exists()


def test_init_refuses_weights_on_bedrock_and_names_the_custom_path(gpubox_home, tmp_path):
    """--weights is never dropped on --on bedrock; the refusal for an engine-routed model keeps the model ID."""
    from gpubox.errors import UsageError
    from gpubox.scaffold.initializers import init_weights

    base = ["--json", "--dir", str(tmp_path / "app"), "init"]
    r = CliRunner().invoke(
        app, [*base, "anthropic.claude-x", "--on", "bedrock", "--weights", "e=org/e"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 2 and "not --on bedrock" in json.loads(r.stdout.splitlines()[-1])["error"]["cause"], r.output
    assert not (tmp_path / "app").exists()
    with pytest.raises(UsageError, match="init <model> --custom --weights"):
        init_weights(["e=org/e"], target="sagemaker", task="chat", engine="vllm", model="org/llm")

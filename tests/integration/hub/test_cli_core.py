"""The real Hugging Face Hub through the CLI: `gpubox init` detects the hero. The offline CLI tests and the `run`
helper are in tests/integration/local/test_cli_core.py."""

import json
import re
import shutil

import pytest
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.config import load_app
from gpubox.detect.hub import fetch
from gpubox.events import validate_doc
from tests.integration.local.test_cli_core import run
from tests.unit.test_skeleton import SKELETON


@pytest.mark.network
def test_init_of_any_model_writes_the_generic_app(gpubox_home, tmp_path):
    """GLiNER2 is just a model (human, 2026-10-13): init writes the generic skeleton, gpubox.toml with `model` and the
    generic [invoke] defaults, and an example request; no template, no preset and no playground.json."""
    d = tmp_path / "fastino--gliner2-base-v1"
    r = run(gpubox_home, "init", "fastino/gliner2-base-v1", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("init", doc)
    # the Hub gives it no task: your own code serves it (Task 10: init records the task plan reads back)
    assert (doc["task"], doc["engine"], doc["accelerator"], doc["gated"]) == ("custom", "ray", "cpu", False)
    assert doc["deployment"].startswith("gliner2-base-v1-") and "template" not in doc
    cfg = load_app(d / "gpubox.toml")
    assert (cfg.deployment, cfg.model, cfg.target, cfg.template, cfg.task, cfg.task_hint) == (
        doc["deployment"],
        "fastino/gliner2-base-v1",
        "sagemaker",
        "",
        "custom",
        False,
    )
    # I7: the revision is pinned to the commit init read, so plan stages the files the agent wrote load() for.
    assert re.fullmatch(r"[0-9a-f]{40}", cfg.revision) and cfg.revision == doc["revision"]
    assert cfg.revision == fetch("fastino/gliner2-base-v1", cfg.revision).sha
    assert "model.safetensors" in doc["files"]  # M8: what plan stages, so load() can be written for it
    assert cfg.invoke is not None and cfg.invoke.custom_attributes == "route=/predict"
    assert (d / "app" / "deployment.py").read_text() == (SKELETON / "deployment.py").read_text()
    assert not (d / "playground.json").exists() and (d / "examples" / "request.json").exists()
    entry = state.get_deployment(doc["deployment"])
    assert entry is not None and entry["state"] == "initialized"
    again = run(gpubox_home, "init", "fastino/gliner2-base-v1", "--dir", str(d), "--json")
    assert again.exit_code == 10 and json.loads(again.stdout)["error"]["code"] == "app-dir-exists"


@pytest.mark.network
def test_init_records_the_task_kind_and_prints_the_hardware_hint(gpubox_home, tmp_path):
    """Task 10: an LLM init writes the vLLM preset: no app/, nothing to edit, the chat contract's route and example."""
    d = tmp_path / "qwen"
    r = run(gpubox_home, "init", "Qwen/Qwen3-0.6B", "--dir", str(d))
    assert r.exit_code == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0].endswith("(the vllm preset).")
    assert lines[1] == (
        "Nothing to edit: vllm serves Qwen/Qwen3-0.6B with the chat API (/v1/chat/completions, /v1/completions)."
    )
    assert lines[2] == (
        "Hint: task chat on vllm; plan picks a GPU instance (ml.g6.xlarge, $1.1267/h while a copy runs) for it. "
        "Set instance_type, or [scale] goal, in gpubox.toml to choose another."
    )
    cfg = load_app(d / "gpubox.toml")
    assert (cfg.task, cfg.task_hint) == ("chat", False)
    assert cfg.invoke is not None and cfg.invoke.custom_attributes == "route=/v1/chat/completions"
    assert not (d / "app").exists() and (d / "examples" / "chat.json").exists()
    js = run(gpubox_home, "init", "Qwen/Qwen3-0.6B", "--dir", str(tmp_path / "again"), "--json")
    assert json.loads(js.stdout)["edit"] == []


@pytest.mark.network
def test_an_unsupported_region_gets_a_hint_at_init_and_plans_refuse_it(gpubox_home, tmp_path):
    """The hint prices with the default region when the app's has no rates, so init succeeds; plan then refuses a
    region AWS doesn't list (region-unsupported) before any AWS call."""
    d = tmp_path / "qwen"
    r = run(gpubox_home, "init", "Qwen/Qwen3-0.6B", "--dir", str(d), "--region", "eu-west-1")
    assert r.exit_code == 0, r.stderr
    assert "Traceback" not in r.stderr and any(x.startswith("Hint: task chat") for x in r.stdout.splitlines())
    p = run(gpubox_home, "plan", "--dir", str(d), "--region", "mars-north-1", "--json")
    assert p.exit_code == 10 and json.loads(p.stdout)["error"]["code"] == "region-unsupported", p.stdout


@pytest.mark.network
def test_init_refuses_a_model_too_large_for_every_instance_type_and_writes_nothing(gpubox_home, tmp_path):
    # about 2 TB staged (3 TB with headroom): past even ml.p6-b300.48xlarge's 2.3 TB over 8 GPUs (DeepSeek-V3, this
    # test's model until 2026-10-22, fits the 8-GPU H200 and Blackwell types now)
    d = tmp_path / "big"
    r = run(gpubox_home, "init", "inclusionAI/Ling-1T", "--dir", str(d), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "model-too-large"
    assert not d.exists() and state.load_index()["deployments"] == {}


@pytest.mark.network
@pytest.mark.parametrize("target", ["eks"])  # M2a: --on bedrock takes a Bedrock model ID, never a Hub one
def test_sagemakers_instance_sizes_refuse_no_init_for_another_target(gpubox_home, tmp_path, target):
    """M1: a model no ml.* type holds is refused at a SageMaker init, not at an EKS one (its hosts have their own
    limits), and the SageMaker hint isn't printed for it."""
    big = "inclusionAI/Ling-1T"
    d = tmp_path / "big"
    extra = ["--context", "ctx", "-n", "ns"] if target == "eks" else []
    r = run(gpubox_home, "init", big, "--dir", str(d), "--on", target, *extra)
    assert r.exit_code == 0, r.stderr
    assert not any(line.startswith("Hint:") for line in r.stdout.splitlines()), r.stdout
    assert load_app(d / "gpubox.toml").target == target
    r = run(gpubox_home, "init", big, "--dir", str(tmp_path / "sm"), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "model-too-large"


@pytest.mark.network
@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_deploy_of_a_model_on_eks_takes_context_and_namespace_when_it_inits(gpubox_home, tmp_path):
    """M4 ruling 7 (review I10): `deploy <model-id> --on eks --context c -n ns` inits a new app with them in [eks],
    then plans it with the same values, so the flag check passes and the plan goes on to the cluster pin: here, a
    temp kubeconfig whose context c names no cluster entry (no cluster is called)."""
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text(
        json.dumps(
            {
                "apiVersion": "v1",
                "kind": "Config",
                "clusters": [],
                "users": [],
                "contexts": [{"name": "c", "context": {"cluster": "c", "user": "u"}}],
            }
        )
    )
    d = tmp_path / "ner"
    r = CliRunner().invoke(
        app,
        [
            *("deploy", "dslim/distilbert-NER", "--on", "eks", "--context", "c", "-n", "ns", "--dir", str(d), "--json"),
            *("--instance-type", "c6i.xlarge"),  # init writes it as [eks] node_selector, and plan takes no ml.* type
        ],
        env={"HOME": str(gpubox_home), "KUBECONFIG": str(kubeconfig)},
    )
    assert r.exit_code == 10, r.stdout
    assert json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "kubectl-failed"
    cfg = load_app(d / "gpubox.toml")
    assert (cfg.target, cfg.model, cfg.eks.context if cfg.eks else None, cfg.eks.namespace if cfg.eks else None) == (
        "eks",
        "dslim/distilbert-NER",
        "c",
        "ns",
    )
    assert cfg.eks is not None and cfg.eks.node_selector == {"node.kubernetes.io/instance-type": "c6i.xlarge"}

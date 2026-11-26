"""An LLM's EKS plan up to the render (M4b plan Task 8, Step 6), on real Hub reads: `gpubox init <model> --on eks`
writes the vLLM preset, and with a g6.xlarge [eks] node_selector the plan renders Ray Serve LLM on the ray-llm image,
sized from that row. It stops before the kubectl reads: no cluster here."""

from __future__ import annotations

import base64
import json

import pytest
import yaml
from typer.testing import CliRunner

from gpubox import config
from gpubox.cli import app
from gpubox.config import APP_FILE, UserConfig
from gpubox.detect import detect
from gpubox.engines import images
from gpubox.targets.base import PlanContext
from gpubox.targets.eks import preflight, render
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.prepare import prepare

pytestmark = pytest.mark.network

MODEL, NS = "Qwen/Qwen3-0.6B", "gpubox-test"  # a test fixture model
G6 = {"node.kubernetes.io/instance-type": "g6.xlarge"}


def test_an_embeddings_init_on_eks_records_ray_so_the_plan_serves_its_app_not_tei(gpubox_home, tmp_path):
    """2026-11-10 (examples run): init wrote the embeddings Ray app but no engine, so plan chose TEI and EKS refused
    engine-not-on-eks; init now records engine = "ray" and the plan's selection passes EKS's refusals."""
    d = tmp_path / "embed"
    r = CliRunner().invoke(
        app,
        ["--json", "--dir", str(d), "--context", "c", "-n", NS, "init", "--on", "eks", "BAAI/bge-small-en-v1.5"],
        env={"HOME": str(gpubox_home)},
    )
    assert r.exit_code == 0, r.stdout
    cfg = config.load_app(d / APP_FILE)
    assert (cfg.task, cfg.engine) == ("embeddings", "ray") and (d / "app" / "deployment.py").exists()
    found = detect(cfg.model, cfg.revision, target="eks", patterns=cfg.model_files)
    ctx = PlanContext(command="deploy", app=cfg, user=UserConfig.load(), region="us-east-1", detection=found, app_dir=d)
    p = prepare(ctx)
    preflight.refusals(cfg, p, found.meta.gated or found.meta.private, s3=True)
    assert p.sel.engine == "ray"


def test_an_llm_inits_the_vllm_preset_and_renders_on_ray_llm(gpubox_home, tmp_path):
    d = tmp_path / "llm"
    r = CliRunner().invoke(
        app,
        [
            "--json",
            "--dir",
            str(d),
            "--context",
            "c",
            "-n",
            NS,
            "init",
            "--on",
            "eks",
            MODEL,
            "--instance-type",
            "g6.xlarge",
        ],
        env={"HOME": str(gpubox_home)},
    )
    assert r.exit_code == 0, r.stdout
    assert json.loads(r.stdout.splitlines()[-1])["engine"] == "vllm" and not (d / "app").exists()
    cfg = config.load_app(d / APP_FILE)
    assert cfg.eks is not None and cfg.eks.node_selector == G6  # init --instance-type wrote it (2026-11-10)
    found = detect(cfg.model, cfg.revision, target="eks", patterns=cfg.model_files)
    ctx = PlanContext(command="deploy", app=cfg, user=UserConfig.load(), region="us-east-1", detection=found, app_dir=d)
    p = prepare(ctx)
    preflight.refusals(cfg, p, found.meta.gated or found.meta.private)
    assert (p.sel.engine, p.sel.runner, p.bundle) == ("vllm", "", None)
    fetch = {"revision": found.meta.sha, "files": [f for f, _ in p.selected]}
    m, lines = deploy_plan.llm_render(ctx, p, image=images.engine("ray-llm").uri, fetch=fetch)
    render.lint(m, cfg.deployment, NS)
    (rs,) = m
    cluster = rs["spec"]["rayClusterConfig"]
    worker = cluster["workerGroupSpecs"][0]["template"]["spec"]
    head = cluster["headGroupSpec"]["template"]["spec"]
    assert head["containers"][0]["image"] == worker["containers"][0]["image"] == images.engine("ray-llm").uri
    assert worker["containers"][0]["resources"]["limits"][render.GPU] == "1"
    llm = yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]["args"]["llm_configs"][0]
    assert llm["engine_kwargs"]["max_model_len"] == 8192
    assert llm["model_loading_config"]["model_id"] == cfg.deployment  # the served name is the deployment ID
    assert worker["initContainers"][0]["command"][-len(fetch["files"]) :] == fetch["files"]
    assert lines[0]["code"] == "eks-gpu"
    # the deploy's smoke is the chat preset's, to the route Ray Serve LLM serves
    assert p.smoke["custom_attributes"] == "route=/v1/chat/completions"
    assert json.loads(base64.b64decode(p.smoke["body_base64"]))["messages"]

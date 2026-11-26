"""`gpubox recommend` on real Hub repos (T1, no AWS: the `no_aws` fixture points every credential source at nothing, so
a call that reached AWS would fail). The rows are plan's own inputs ranked: the same size, engine and fit."""

import json

import pytest
from typer.testing import CliRunner

from gpubox.cli import app
from gpubox.config import APP_FILE, load_app
from gpubox.detect import detect
from gpubox.events import validate_doc
from gpubox.targets.prepare import sized_selection, staged_files
from gpubox.targets.sagemaker.instance_walk import recommended_rows
from tests.integration.hub.test_cli_hub_paths import no_aws  # noqa: F401  (the fixture)

pytestmark = pytest.mark.network

runner = CliRunner()
ENCODER, LLM = "BAAI/bge-small-en-v1.5", "Qwen/Qwen3-0.6B"


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def test_recommend_of_an_embedding_model_ranks_the_rows_plan_would(no_aws, tmp_path):  # noqa: F811
    d = tmp_path / "enc"
    assert run(no_aws, "init", ENCODER, "--dir", str(d)).exit_code == 0
    r = run(no_aws, "recommend", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("recommend", doc)
    cfg = load_app(d / APP_FILE)
    found = detect(cfg.model, cfg.revision, target=cfg.target, patterns=cfg.model_files)
    sel, _ = sized_selection(cfg, found.meta, found.files, True)
    size = sum(n for _, n in staged_files(cfg, found.meta, sel))
    from gpubox.contracts import sizing

    cpu = sizing.cpu_bytes(dict(found.meta.dtypes), found.files.config, size)
    rows, note = recommended_rows(cfg, sel, found.files, size, cpu, region="us-east-1", meta=found.meta)
    assert doc["rows"] == [x.to_dict() for x in rows] and note == ""
    pick = doc["rows"][0]
    assert (sel.engine, pick["instance_type"], pick["feasible"]) == ("tei", "ml.c6i.xlarge", True)
    assert (pick["fit_evidence"], pick["start_evidence"], pick["quota"]) == ("estimate", "measured", "unknown")


def test_recommend_of_an_llm_prices_gpu_types_with_no_aws_call(no_aws, tmp_path):  # noqa: F811
    """A first-time user's first question is what it costs, and before the account exists `gpubox plan` cannot
    answer: it needs credentials and the stack. So the recommender prices an LLM too, on GPU types, from the static
    rates (cold-start trial, 2026-11-19, where this returned an empty list and pointed at plan)."""
    d = tmp_path / "llm"
    assert run(no_aws, "init", LLM, "--dir", str(d), "--region", "us-east-1").exit_code == 0
    r = run(no_aws, "recommend", "--dir", str(d), "--region", "us-east-1", "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("recommend", doc)
    assert doc["rows"] and not doc.get("note"), doc
    assert {row["accelerator"] for row in doc["rows"]} == {"gpu"}
    assert all(row["usd_per_hour"] > 0 for row in doc["rows"])
    assert any(row["feasible"] and row["idle_basis"] for row in doc["rows"])

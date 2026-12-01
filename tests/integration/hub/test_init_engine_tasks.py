"""init for engine tasks (Task 10) on real Hub repos: gpubox.toml from the catalog, an example the route takes, no
app/. init reads `main` (the small files only, never the weights); these repos' main must keep the shape their sha
in tests/fixtures/models.json has. If one drifts, the test names it: re-pin the fixture or pick another public model
of the same shape."""

import json
from pathlib import Path

import pytest
import tomllib
from typer.testing import CliRunner

from gpubox.cli import app
from gpubox.contracts import catalog

CASES = {
    "Qwen/Qwen3-0.6B": ("chat", "vllm", "route=/v1/chat/completions", "chat.json"),
    "BAAI/bge-small-en-v1.5": ("embeddings", "tei", None, "embed.json"),
    "cross-encoder/ms-marco-MiniLM-L6-v2": ("text-ranking", "tei", None, "rerank-tei.json"),
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ("text-to-video", "sglang", None, "jobs-ping.json"),
}


def init(out, *args):
    r = CliRunner().invoke(app, ["--json", "--dir", str(out), "init", *args])
    return r, json.loads(r.stdout.splitlines()[-1])


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(CASES))
def test_init_writes_the_catalog_contract_and_no_app(gpubox_home, tmp_path, repo):
    task, engine, attrs, example = CASES[repo]
    out = tmp_path / "app"
    r, doc = init(out, repo)
    assert r.exit_code == 0, r.output
    assert (doc["task"], doc["engine"], doc["edit"]) == (task, engine, [])
    toml = tomllib.loads((out / "gpubox.toml").read_text())
    assert toml["v"] == 3 and toml["task"] == task and toml["invoke"].get("custom_attributes") == attrs
    assert json.loads((out / "examples" / example).read_text())
    assert not (out / "app").exists()
    assert not any(f.endswith(".py") for f in doc["files"])  # R53: an engine's model dir stages no code


@pytest.mark.network
def test_init_writes_no_app_for_an_sglang_model(gpubox_home, tmp_path):
    """I4: SGLang serves the pipeline, so init writes gpubox.toml and the jobs route's ping example only: no app/, no
    requirements.txt, and no skeleton for plan's app-not-written check."""
    from gpubox import state

    out = tmp_path / "app"
    r, doc = init(out, "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    assert r.exit_code == 0, r.output
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "examples/jobs-ping.json",
        "gpubox.toml",
    ]
    toml = tomllib.loads((out / "gpubox.toml").read_text())
    assert toml["invoke"]["example"] == "examples/jobs-ping.json" and "engine_args" not in toml
    assert json.loads((out / "examples" / "jobs-ping.json").read_text()) == {"op": "ping"}
    assert "skeleton_sha256" not in (state.get_deployment(doc["deployment"]) or {"skeleton_sha256": None})
    assert doc["routes"] == ["/jobs"] and doc["warnings"] == []


PINNED = {  # what init wrote for these before write_invoke was factored out of it (Task 12 Step 1)
    "Qwen/Qwen3-0.6B": (
        {
            "content_type": "application/json",
            "accept": "application/json",
            "custom_attributes": "route=/v1/chat/completions",
            "example": "examples/chat.json",
        },
        ["/v1/chat/completions", "/v1/completions"],
        [],
    ),
    "BAAI/bge-small-en-v1.5": (
        {"content_type": "application/json", "accept": "application/json", "example": "examples/embed.json"},
        ["/embed"],
        ["/v1/embeddings"],
    ),
}


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(PINNED))
def test_init_writes_what_write_invoke_writes_and_nothing_else(gpubox_home, tmp_path, repo):
    """Task 12 Step 1: init's engine branch is write_invoke (T2.retarget's), unchanged in behaviour: the same [invoke]
    table, routes and example bytes as before the refactor, and no other file."""
    invoke, routes, ui_routes = PINNED[repo]
    out = tmp_path / "app"
    r, doc = init(out, repo)
    assert r.exit_code == 0, r.output
    assert (doc["routes"], doc["ui_routes"], doc["edit"]) == (routes, ui_routes, [])
    assert tomllib.loads((out / "gpubox.toml").read_text())["invoke"] == invoke
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == sorted(
        ["gpubox.toml", invoke["example"]]
    )
    # the example's bytes are the catalog's own (neither repo's task fills a mask token): Task 12 fix round 1, M2
    example = (out / invoke["example"]).read_bytes()
    assert example == catalog.load().example(Path(invoke["example"]).name)
    from gpubox.scaffold.invoke import write_invoke  # after the pins: they held before write_invoke existed

    again = tmp_path / "again"
    mask = None  # neither repo's task fills a mask token
    got = write_invoke(again, task=doc["task"], engine=doc["engine"], dep=doc["deployment"], mask_token=mask)
    assert {k: v for k, v in vars(got).items() if v not in {None, ()}} == invoke
    assert (again / invoke["example"]).read_bytes() == (out / invoke["example"]).read_bytes()


@pytest.mark.network
def test_init_of_a_refused_selection_writes_the_refusing_engines_contract(gpubox_home, tmp_path):
    out = tmp_path / "rr"
    r, doc = init(out, "Qwen/Qwen3-Reranker-0.6B")
    assert r.exit_code == 0 and any(w["code"] == "engine-args-required" for w in doc["warnings"])
    toml = tomllib.loads((out / "gpubox.toml").read_text())
    assert doc["engine"] == "vllm" and toml["invoke"]["custom_attributes"] == "route=/v1/rerank"  # not TEI's shape
    assert "documents" in json.loads((out / "examples" / "rerank-cohere.json").read_text())


@pytest.mark.network
def test_init_proposes_the_reasoning_parser_it_matched(gpubox_home, tmp_path):
    out = tmp_path / "chat"
    r, doc = init(out, "Qwen/Qwen3-0.6B")
    assert r.exit_code == 0
    parser = tomllib.loads((out / "gpubox.toml").read_text())["engine_args"]["reasoning_parser"]
    assert parser and doc["engine_args"] == {"reasoning_parser": parser}


@pytest.mark.network
def test_init_of_a_ray_task_writes_a_complete_app_on_the_runtime(gpubox_home, tmp_path):
    """Task 15: a Ray catalog task gets the task's app (render_task_app): nothing to edit, its primary route's
    [invoke] and example (Task 10's init_invoke, with the tokenizer's mask token), the runtime copied beside it, an
    example per route and a README; no skeleton record, so plan's gate has nothing to hold."""
    from gpubox import state

    out = tmp_path / "ner"
    r, doc = init(out, "dslim/distilbert-NER")
    assert r.exit_code == 0, r.output
    assert (doc["task"], doc["engine"], doc["edit"]) == ("token-classification", "ray", [])
    assert doc["routes"] == ["/pipeline/token-classification", "/predict"]
    toml = tomllib.loads((out / "gpubox.toml").read_text())
    assert toml["invoke"] == {
        "content_type": "application/json",
        "accept": "application/json",
        "custom_attributes": "route=/pipeline/token-classification",
        "example": "examples/token-classification.json",
    }
    code = (out / "app" / "deployment.py").read_text()
    assert "from gpubox_serve import stub_pipeline as stub" in code and "EDIT" not in code
    assert (out / "app" / "gpubox_serve" / "ingress.py").is_file() and (out / "README.md").is_file()
    assert "skeleton_sha256" not in (state.get_deployment(doc["deployment"]) or {"skeleton_sha256": "missing"})
    text = CliRunner().invoke(app, ["--dir", str(tmp_path / "ner-text"), "init", "dslim/distilbert-NER"])
    assert "(the token-classification app)" in text.stdout
    assert "Nothing to edit: the token-classification" in text.stdout


@pytest.mark.network
def test_init_of_a_model_the_tasks_default_cant_load_writes_its_load_and_predict_to_edit(gpubox_home, tmp_path):
    """Task 9's default-load-unfit (a repo whose config.json names no model_type): the same task app with load and
    predict EDIT-marked, the files to edit, the reason in the text, and the skeleton record that arms plan's gate."""
    from gpubox import state

    out = tmp_path / "raw"
    r, doc = init(out, "hexgrad/Kokoro-82M")
    assert r.exit_code == 0, r.output
    # final review docs M4: the app's deployment.py only; requirements.txt only for what the image lacks
    assert doc["engine"] == "ray" and doc["task"] == "text-to-speech" and doc["edit"] == ["app/deployment.py"]
    reason = next(w["reason"] for w in doc["warnings"] if w["code"] == "default-load-unfit")
    assert reason.endswith("no model_type in config.json")  # N4: the warning's own field, never its message parsed
    assert f"marked EDIT: {reason}, so" in (out / "README.md").read_text()
    assert (out / "app" / "deployment.py").read_text().count("EDIT:") == 2
    assert (state.get_deployment(doc["deployment"]) or {}).get("skeleton_sha256")
    text = CliRunner().invoke(app, ["--dir", str(tmp_path / "raw-text"), "init", "hexgrad/Kokoro-82M"])
    said = " ".join(text.stdout.split())  # the warning lines wrap at the console's width
    edit = "Edit app/deployment.py to load and call hexgrad/Kokoro-82M: the task's"
    assert edit in said
    assert "Hub library, and this repo has no model_type in config.json. Hint:" in said


@pytest.mark.network
def test_an_eks_init_of_a_ray_task_writes_the_same_complete_app(gpubox_home, tmp_path):
    """2026-11-03 (first-user trial 4): EKS got the blank skeleton for a catalog task; now the task app, as on
    SageMaker (its render sets the GPUBOX_WEIGHTS, GPUBOX_CPUS and GPUBOX_GPUS the app reads). --blank keeps the
    skeleton."""
    blank = CliRunner().invoke(app, ["--json", "--dir", str(tmp_path / "b"), "init", "--blank"])
    assert blank.exit_code == 0 and json.loads(blank.stdout.splitlines()[-1])["engine"] == "ray"
    eks = CliRunner().invoke(
        app,
        [
            "--json",
            "--dir",
            str(tmp_path / "e"),
            "--context",
            "c",
            "-n",
            "ns",
            "init",
            "--on",
            "eks",
            "dslim/distilbert-NER",
        ],
    )
    assert eks.exit_code == 0, eks.output
    doc = json.loads(eks.stdout.splitlines()[-1])
    assert (doc["task"], doc["engine"], doc["edit"]) == ("token-classification", "ray", [])
    code = (tmp_path / "e" / "app" / "deployment.py").read_text()
    assert "from gpubox_serve import stub_pipeline as stub" in code and "EDIT" not in code


@pytest.mark.network
def test_the_hub_counts_the_weights_dtypes_vllm_reads_when_config_names_none(gpubox_home):
    """Task 9 re-review 2 M-d: hub.fetch keeps the Hub API's per-dtype parameter counts, from the same model_info
    call; a float32 checkpoint's are F32 (an int64 position buffer beside them)."""
    from gpubox.contracts.sizing import weights_dtype
    from gpubox.detect.hub import fetch

    meta = fetch("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
    assert dict(meta.dtypes).get("F32", 0) > 0 and weights_dtype(dict(meta.dtypes)) == "float32"


@pytest.mark.network
def test_init_with_a_cpu_type_on_a_gpu_only_model_is_warned_never_a_silent_mismatch(gpubox_home, tmp_path):
    """--instance-type on a model init: the selection runs for that type, as plan's does (select_engine passes
    instance_type), so a vLLM-only chat model on a CPU type is init's engine-needs-gpu warning, and the type is
    written as named."""
    out = tmp_path / "app"
    r, doc = init(out, "Qwen/Qwen3-0.6B", "--instance-type", "ml.c6i.xlarge")
    assert r.exit_code == 0, r.output
    assert "engine-needs-gpu" in [w["code"] for w in doc["warnings"]]
    assert doc["instance_type"] == "ml.c6i.xlarge" and doc["accelerator"] == "cpu"
    assert tomllib.loads((out / "gpubox.toml").read_text())["instance_type"] == "ml.c6i.xlarge"


@pytest.mark.network
def test_init_custom_writes_the_generic_app_for_an_engine_routed_model(gpubox_home, tmp_path):
    """Part A1: --custom on a model TEI would serve writes the own-code skeleton, requirements.txt and task custom,
    and stages the repo's files with its code (a Ray app)."""
    out = tmp_path / "app"
    r, doc = init(out, "BAAI/bge-small-en-v1.5", "--custom")
    assert r.exit_code == 0, r.output
    assert (doc["task"], doc["engine"], doc["edit"]) == ("custom", "ray", ["app/deployment.py", "requirements.txt"])
    assert (out / "app" / "deployment.py").is_file() and (out / "app" / "gpubox_serve").is_dir()
    assert (out / "requirements.txt").is_file()
    assert tomllib.loads((out / "gpubox.toml").read_text())["task"] == "custom"

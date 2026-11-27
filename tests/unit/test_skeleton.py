"""The one generic app `gpubox init` writes for custom code, and `init --blank` too (human, 2026-10-13: "gpubox should
be generic enough"), on gpubox's contract runtime (Task 15). Its module runs here without Ray: the rendered app's
deployment.py without its `ray` import, its decorators and `bind()`, over the app's own copy of the runtime
(tests.harness.helpers.app_module). The request path is the runtime's (tests/unit/test_serve_runtime.py);
tests/integration/local/test_skeleton_served.py serves the whole app, and tests/integration/aws/test_t2_skeleton.py
deploys it."""

import ast
import hashlib
import json
from importlib import resources
from pathlib import Path

import pytest

from gpubox.templates.render import SKELETON_FILES, render_app
from tests.harness.helpers import app_module

SKELETON = Path(str(resources.files("gpubox.templates").joinpath("apps/skeleton")))


def test_init_writes_the_skeleton_and_keeps_files_the_user_edited(tmp_path):
    assert render_app(tmp_path) == list(SKELETON_FILES) == ["config.yaml", "deployment.py"]
    app = tmp_path / "app"
    assert not (
        app / "code"
    ).exists()  # requirements.txt lives beside gpubox.toml (scaffold ModelInit), never in the bundle
    assert "import_path: deployment:app" in (app / "config.yaml").read_text()
    (app / "deployment.py").write_text("# mine\n")
    assert render_app(tmp_path) == []  # every file exists: none is overwritten
    assert (app / "deployment.py").read_text() == "# mine\n"


def test_the_skeleton_names_no_model_and_marks_what_the_agent_writes(tmp_path):
    render_app(tmp_path)
    text = (tmp_path / "app" / "deployment.py").read_text(encoding="utf-8")
    assert text.count("EDIT:") == 2 and "def load(weights" in text and "def predict(model, call)" in text
    assert "GPUBOX_WEIGHTS" in text and "route=<path>" in text


def test_until_it_is_written_load_says_what_to_edit(tmp_path):
    render_app(tmp_path)
    m = app_module(tmp_path)
    with pytest.raises(
        NotImplementedError, match=r"edit app/deployment\.py and requirements\.txt \(beside gpubox\.toml\)"
    ):
        m["load"]("/opt/ml/additional-model-data-sources/weights")
    with pytest.raises(NotImplementedError, match=r"edit app/deployment\.py"):
        m["predict"](None, None)


def test_the_copy_asks_ray_for_the_gpus_gpubox_gave_it(tmp_path, monkeypatch):
    """PS4: the replica asks Ray for the IC's reserved cores (num_cpus) and, on a GPU copy, its GPU."""
    render_app(tmp_path)
    monkeypatch.setenv("GPUBOX_GPUS", "1")
    monkeypatch.setenv("GPUBOX_CPUS", "2")
    m = app_module(tmp_path)
    assert (m["GPUS"], m["CPUS"]) == (1, 2.0)
    monkeypatch.delenv("GPUBOX_GPUS")
    monkeypatch.delenv("GPUBOX_CPUS")
    m = app_module(tmp_path)
    assert (m["GPUS"], m["CPUS"]) == (0, 1.0)


def test_trust_remote_code_reaches_the_skeleton_and_the_task_apps_loaders(tmp_path, monkeypatch):
    """Part B: GPUBOX_TRUST_REMOTE_CODE=1 (set only with gpubox.toml's key) is the skeleton's TRUST_REMOTE_CODE and
    the stubs' from_pretrained argument; unset, both are off."""
    import subprocess
    import sys

    render_app(tmp_path)
    assert app_module(tmp_path)["TRUST_REMOTE_CODE"] is False
    monkeypatch.setenv("GPUBOX_TRUST_REMOTE_CODE", "1")
    assert app_module(tmp_path)["TRUST_REMOTE_CODE"] is True
    probe = "from gpubox.serve_runtime import stubs; print(stubs.TRUST)"
    on = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True).stdout
    monkeypatch.delenv("GPUBOX_TRUST_REMOTE_CODE")
    off = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True).stdout
    assert (on.strip(), off.strip()) == ("{'trust_remote_code': True}", "{}")
    tree = ast.parse((tmp_path / "app" / "deployment.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    decorator = ast.unparse(cls.decorator_list[0])
    assert "num_gpus" in decorator and "GPUS" in decorator and "num_cpus" in decorator and "CPUS" in decorator
    assert "max_ongoing_requests=3" in decorator and "max_queued_requests=3" in decorator


def test_the_skeleton_runs_on_the_runtime_and_init_copies_it(tmp_path):
    from gpubox.templates.render import runtime_sha256

    render_app(tmp_path)
    text = (tmp_path / "app" / "deployment.py").read_text()
    assert "Runtime.from_app(APP, load=load, predict=predict, handlers=HANDLERS" in text
    assert json.loads((tmp_path / "app" / "gpubox_serve" / "VERSION").read_text())["sha256"] == runtime_sha256()


def test_the_skeleton_ships_no_bytecode_a_local_run_left(tmp_path):
    from gpubox.templates.render import _walk

    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "deployment.cpython-313.pyc").write_bytes(b"\0")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "requirements.txt").write_text("")
    (tmp_path / "deployment.py").write_text("")
    assert [rel for rel, _ in _walk(tmp_path)] == ["code/requirements.txt", "deployment.py"]


TRAIN = Path(str(resources.files("gpubox.templates").joinpath("apps/train/train.py")))


def run_train(code: str, tmp_path, *, rows: int | None = None):
    """The train skeleton `code` as the job's entrypoint would run it, over an echo_data folder under tmp_path."""
    import os
    import subprocess
    import sys

    from tests.harness.helpers import echo_data

    data = tmp_path / "data"
    echo_data(data, units=60) if rows is None else (data.mkdir(), (data / "test.jsonl").write_text(""))
    script = tmp_path / "train.py"
    script.write_text(code, encoding="utf-8")
    env = {
        **os.environ,
        "GPUBOX_DATA": str(data),
        "GPUBOX_TEST": str(data / "test.jsonl"),
        "GPUBOX_OUT": str(tmp_path / "out"),
    }
    return subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)


def test_the_train_skeleton_compiles_and_refuses_until_written(tmp_path):
    text = TRAIN.read_text(encoding="utf-8")
    compile(text, "train.py", "exec")
    assert text.count("raise NotImplementedError(") == 3
    r = run_train(text, tmp_path, rows=0)
    assert r.returncode != 0 and "load_base() isn't written yet" in r.stderr
    assert not (tmp_path / "out" / "eval.json").exists()


def test_the_echo_train_writes_a_complete_eval_and_marks_a_mismatch_incomplete(tmp_path):
    from tests.harness.helpers import echo_train, write_function

    code = echo_train(TRAIN.read_text(encoding="utf-8"))
    r = run_train(code, tmp_path)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "out" / "eval.json").read_text())
    assert doc["complete"] is True and len(doc["units"]) == 60 and not (tmp_path / "out" / "eval.json.tmp").exists()
    drop = (
        "    rows = [json.loads(x) for x in test.read_text().splitlines() if x.strip()]\n"
        '    if model["tuned"]:\n        rows = rows[1:]\n'
        '    return [{"id": r["id"], "score": float(model["tuned"])} for r in rows]'
    )
    r = run_train(write_function(code, "score", drop), tmp_path / "two")
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "two" / "out" / "eval.json").read_text())
    assert doc["complete"] is False and len(doc["units"]) == 59


def test_fit_never_gets_the_test_file(tmp_path):
    from tests.harness.helpers import echo_train, write_function

    code = echo_train(TRAIN.read_text(encoding="utf-8"))
    fit = (
        '    assert TEST not in files and all(f.name == "train.jsonl" for f in files), files\n'
        '    (out / "model.json").write_text("{}")\n    return {"tuned": True}'
    )
    r = run_train(write_function(code, "fit", fit), tmp_path)
    assert r.returncode == 0, r.stderr


def test_scores_and_ids_of_any_number_type_give_a_verdict_not_a_crash(tmp_path):
    from gpubox import gate
    from tests.harness.helpers import echo_train, write_function

    code = echo_train(TRAIN.read_text(encoding="utf-8"))
    body = (
        "    rows = [json.loads(x) for x in test.read_text().splitlines() if x.strip()]\n"
        '    return [{"id": int(r["id"][1:]), "score": Scalar(model["tuned"])}'
        " for r in rows]"
    )
    # a number type json.dumps refuses but float() takes (numpy and torch scalars)
    scalar = "class Scalar:\n    def __init__(self, x):\n        self.x = x\n\n    def __float__(self):\n        return float(self.x)\n"
    code = write_function(code, "score", body).replace("if __name__ ==", scalar + "\n\nif __name__ ==")
    r = run_train(code, tmp_path)
    assert r.returncode == 0, r.stderr
    got = gate.verdict(
        (tmp_path / "out" / "eval.json").read_bytes(),
        hashlib.sha256((tmp_path / "data" / "test.jsonl").read_bytes()).hexdigest(),
    )
    assert got["verdict"] == "passed", got


@pytest.mark.parametrize("side", ["base", "tuned"])
def test_a_repeated_id_on_either_side_marks_the_eval_incomplete(tmp_path, side):
    from tests.harness.helpers import echo_train, write_function

    code = echo_train(TRAIN.read_text(encoding="utf-8"))
    dup = "model['tuned']" if side == "tuned" else "not model['tuned']"
    body = (
        "    rows = [json.loads(x) for x in test.read_text().splitlines() if x.strip()]\n"
        '    out = [{"id": r["id"], "score": float(model["tuned"])} for r in rows]\n'
        f"    return out + out[:1] if {dup} else out"
    )
    r = run_train(write_function(code, "score", body), tmp_path)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "out" / "eval.json").read_text())
    assert doc["complete"] is False and len({u["id"] for u in doc["units"]}) == len(doc["units"]) == 60


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/apps"


def test_the_t2_fixtures_compile_and_the_lora_train_keeps_the_skeletons_contract_part():
    """Nothing runs offline (their packages aren't in the dev group): Task 13's T2 runs them. The LoRA train.py is
    the skeleton with its three EDIT functions and METRIC written; main, write_eval and TRAIN_FILES are byte for byte."""
    lora = (FIXTURES / "gliner2_lora/train/train.py").read_text(encoding="utf-8")
    compile((FIXTURES / "gliner2_tuned/deployment.py").read_text(encoding="utf-8"), "deployment.py", "exec")
    skeleton = TRAIN.read_text(encoding="utf-8")

    def parts(text: str) -> list[str | None]:
        tree = ast.parse(text)
        keep = [n for n in tree.body if getattr(n, "name", None) in {"main", "write_eval"}]
        keep += [n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "TRAIN_FILES"]
        return [ast.get_source_segment(text, n) for n in keep]

    assert len(parts(skeleton)) == 3 and parts(lora) == parts(skeleton)
    assert 'METRIC = "entity-f1"' in lora and "NotImplementedError" not in lora

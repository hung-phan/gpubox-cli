"""The `app-not-written` gate (I1): while app/deployment.py still has the skeleton's `load()` (or the `predict()` the
smoke's route reaches), its deploy could only fail after the endpoint bills, so plan refuses it. The gate compares the
code, not the bytes: whitespace, line endings, comments, docstrings and a formatter at any line length don't make it
written; a real app is never refused. The skeleton runs on the contract runtime (Task 15): it hands load, predict and
HANDLERS to Runtime.from_app, and the gate reads those (R25). Real files, and the real ruff formatter."""

import os
import subprocess
import sys
from importlib import resources
from pathlib import Path

import pytest

from gpubox.config import TargetName
from gpubox.safe_read import SMALL_CAP
from gpubox.templates.render import skeleton_sha256, unwritten
from tests.harness.helpers import GLINER2_FIXTURE

SKELETON = Path(str(resources.files("gpubox.templates").joinpath("apps/skeleton/deployment.py")))
LOAD = """    raise NotImplementedError(
        "load() isn't written yet: edit app/deployment.py and requirements.txt (beside gpubox.toml)"
    )"""
PREDICT = """    raise NotImplementedError("predict() isn't written yet: edit app/deployment.py")"""
WRITTEN_LOAD = "    return sorted(os.listdir(weights))"
WRITTEN_PREDICT = "    return {'files': model, 'payload': call.doc}"
BOTH = ["load", "predict"]


def app(tmp_path: Path, text: str | bytes, name: str = "app") -> Path:
    d = tmp_path / name
    (d / "app").mkdir(parents=True)
    path = d / "app" / "deployment.py"
    path.write_bytes(text.encode() if isinstance(text, str) else text)
    return d


def skeleton() -> str:
    return SKELETON.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda s: s, id="as written"),
        pytest.param(lambda s: s + "\n", id="a trailing newline"),
        pytest.param(lambda s: s.replace("\n", "\r\n"), id="CRLF line endings"),
        pytest.param(
            lambda s: s.replace("def load(weights: str):", "# my model\ndef load(weights: str):"), id="a comment"
        ),
        pytest.param(lambda s: s.replace("EDIT: load the model", "EDIT (soon): load the model"), id="a docstring edit"),
        pytest.param(lambda s: "\n\n" + s.rstrip() + "\n\n\n", id="blank lines"),
    ],
)
def test_an_edit_that_writes_nothing_is_still_unwritten(tmp_path, edit):
    assert unwritten(app(tmp_path, edit(skeleton())), skeleton_sha256()) == BOTH


@pytest.mark.parametrize("length", [40, 88, 200])
def test_a_formatter_at_any_line_length_writes_nothing(tmp_path, length):
    """A format-on-save (ruff, here; black reflows the same way and leaves strings whole): the skeleton's
    Runtime.from_app call is over 88 characters, so 88 reformats it."""
    d = app(tmp_path, skeleton())
    code = d / "app" / "deployment.py"
    before = code.read_bytes()
    subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--no-cache", "--isolated", f"--line-length={length}", str(code)],
        check=True,
        capture_output=True,
    )
    assert length == 200 or code.read_bytes() != before  # it did reformat
    assert unwritten(d, skeleton_sha256()) == BOTH


def test_writing_only_predict_leaves_load_unwritten_and_the_other_way_round(tmp_path):
    only_predict = skeleton().replace(PREDICT, WRITTEN_PREDICT)
    assert unwritten(app(tmp_path, only_predict, "p"), skeleton_sha256()) == ["load"]
    only_load = skeleton().replace(LOAD, WRITTEN_LOAD)  # every route still falls through to the unwritten predict()
    assert unwritten(app(tmp_path, only_load, "l"), skeleton_sha256()) == ["predict"]


def test_a_load_that_still_only_raises_not_implemented_is_unwritten_whatever_its_message(tmp_path):
    """A skeleton from another gpubox version, or a message the agent reworded: the body is still the one raise."""
    for name, body in (("bare", "    raise NotImplementedError"), ("worded", '    raise NotImplementedError("todo")')):
        text = skeleton().replace(LOAD, body).replace(PREDICT, WRITTEN_PREDICT)
        assert unwritten(app(tmp_path, text, name), skeleton_sha256()) == ["load"], name


def test_a_written_app_is_never_refused(tmp_path):
    written = skeleton().replace(LOAD, WRITTEN_LOAD).replace(PREDICT, WRITTEN_PREDICT)
    assert unwritten(app(tmp_path, written, "w"), skeleton_sha256()) == []
    # predict() left as it was, but the app's own handler serves the smoke's route: nothing reaches predict().
    routed = (
        skeleton()
        .replace(LOAD, WRITTEN_LOAD)
        .replace("HANDLERS = {}", 'def embed(model, call):\n    return model\n\n\nHANDLERS = {"/predict": embed}')
    )
    assert unwritten(app(tmp_path, routed, "r"), skeleton_sha256()) == []
    # load() left as it was, but the runtime gets a load of the app's own: nothing calls the skeleton's.
    own = written.replace("load=load", "load=lambda w: sorted(os.listdir(w))")
    assert own != written
    assert unwritten(app(tmp_path, own.replace(WRITTEN_LOAD, LOAD), "o"), skeleton_sha256()) == []
    fixture = (GLINER2_FIXTURE / "deployment.py").read_text(encoding="utf-8")  # a whole app of its own
    assert unwritten(app(tmp_path, fixture, "f"), skeleton_sha256()) == []


def test_routes_that_arent_a_literal_dict_of_predict_leave_predict_alone(tmp_path):
    """HANDLERS the gate can read is a dict literal, then its entries and updates; built any other way, it is the
    app's own routing, and the gate leaves predict() alone."""
    written_load = skeleton().replace(LOAD, WRITTEN_LOAD)
    built = written_load.replace("HANDLERS = {}", 'HANDLERS = dict([("/predict", predict)])')
    assert unwritten(app(tmp_path, built, "built"), skeleton_sha256()) == []


def test_no_record_a_symlink_or_code_that_doesnt_parse_is_not_this_gates_business(tmp_path):
    d = app(tmp_path, skeleton())
    assert unwritten(d, None) == [] and unwritten(d, "") == []  # an app from before the record
    assert unwritten(app(tmp_path, "def load(:\n", "broken"), skeleton_sha256()) == []
    linked = tmp_path / "linked"
    (linked / "app").mkdir(parents=True)
    (linked / "app" / "deployment.py").symlink_to(d / "app" / "deployment.py")
    assert unwritten(linked, skeleton_sha256()) == []  # the bundle refuses a symlink on its own
    assert unwritten(tmp_path / "missing", skeleton_sha256()) == []


# ---- N7: the smoke's route, and load() referenced any way ---------------------------------------------------------

EMBED = "def embed(model, call):\n    return model\n\n\n"
LOADED = skeleton().replace(LOAD, WRITTEN_LOAD)  # load() written, predict() as the skeleton has it
EMPTY = "HANDLERS = {}"


def test_predict_is_unwritten_when_the_smokes_route_reaches_it(tmp_path):
    """R25, route-aware: another route given a function of its own in HANDLERS doesn't make predict() written, since
    the smoke's /predict still falls through to it. Sent to the other route, the smoke never reaches predict(); a
    HANDLERS entry for /predict itself decides, however HANDLERS is built: later, or by update."""
    both = LOADED.replace(EMPTY, EMBED + 'HANDLERS = {"/embed": embed}')
    d = app(tmp_path, both, "both")
    assert unwritten(d, skeleton_sha256()) == ["predict"]  # the smoke's route: init's route=/predict
    assert unwritten(d, skeleton_sha256(), route="/predict") == ["predict"]
    assert unwritten(d, skeleton_sha256(), route="/embed") == []
    later = LOADED.replace(EMPTY, EMBED + 'HANDLERS = {}\nHANDLERS["/predict"] = predict')
    assert unwritten(app(tmp_path, later, "later"), skeleton_sha256()) == ["predict"]
    later_own = LOADED.replace(EMPTY, EMBED + 'HANDLERS = {}\nHANDLERS["/predict"] = embed')
    assert unwritten(app(tmp_path, later_own, "later-own"), skeleton_sha256()) == []
    updated = LOADED.replace(EMPTY, EMBED + 'HANDLERS = {"/embed": embed}\nHANDLERS.update({"/predict": embed})')
    assert unwritten(app(tmp_path, updated, "updated"), skeleton_sha256()) == []


def test_an_annotated_handlers_or_a_named_route_still_decides(tmp_path):
    """HANDLERS annotated, or keyed by a module-level string constant, is read as the literal it is."""
    annotated = LOADED.replace(EMPTY, EMBED + 'HANDLERS: dict = {"/predict": embed}')
    assert unwritten(app(tmp_path, annotated, "annotated"), skeleton_sha256()) == []
    named = LOADED.replace(EMPTY, EMBED + 'SMOKE = "/predict"\nHANDLERS = {SMOKE: predict}')
    assert unwritten(app(tmp_path, named, "named"), skeleton_sha256()) == ["predict"]


def test_handlers_count_only_when_the_runtime_gets_them_and_predict_only_when_handed_over(tmp_path):
    """HANDLERS the app no longer hands to Runtime.from_app routes nothing: the smoke falls through to predict(). A
    predict() the runtime never gets is reached by nothing."""
    unhanded = LOADED.replace(EMPTY, EMBED + 'HANDLERS = {"/predict": embed}').replace(", handlers=HANDLERS", "")
    assert unwritten(app(tmp_path, unhanded, "unhanded"), skeleton_sha256()) == ["predict"]
    own = LOADED.replace("predict=predict", "predict=lambda model, call: model")
    assert own != LOADED and unwritten(app(tmp_path, own, "own"), skeleton_sha256()) == []


@pytest.mark.parametrize(
    "use",
    [
        pytest.param("threading.Thread(target=load, args=(WEIGHTS,)).start()", id="a Thread target"),
        pytest.param("asyncio.run(asyncio.to_thread(load, WEIGHTS))", id="to_thread"),
        pytest.param("functools.partial(load, WEIGHTS)()", id="partial"),
        pytest.param("LOADER = load\nLOADER(WEIGHTS)", id="an alias"),
    ],
)
def test_load_passed_as_a_value_is_still_referenced(tmp_path, use):
    """`load` reached any way but handed to the runtime still raises when it runs (R25: referenced or passed)."""
    text = skeleton().replace(PREDICT, WRITTEN_PREDICT).replace("load=load", "load=lambda w: None")
    assert unwritten(app(tmp_path, text, "own"), skeleton_sha256()) == []  # nothing reaches the skeleton's load()
    text = text.replace("app = App.bind()", f"{use}\napp = App.bind()")
    assert unwritten(app(tmp_path, text), skeleton_sha256()) == ["load"]
    assert unwritten(app(tmp_path, skeleton().replace(PREDICT, WRITTEN_PREDICT), "passed"), skeleton_sha256()) == [
        "load"
    ]  # load=load: handed to Runtime.from_app


def test_a_load_that_ends_in_the_raise_is_unwritten_and_one_that_returns_first_is_not(tmp_path):
    started = '    import os\n\n    pass\n    raise NotImplementedError("load() isn\'t written yet")'
    text = skeleton().replace(LOAD, started).replace(PREDICT, WRITTEN_PREDICT)
    assert unwritten(app(tmp_path, text, "started"), skeleton_sha256()) == ["load"]
    guarded = "    if weights:\n        return weights\n    raise NotImplementedError"
    text = skeleton().replace(LOAD, guarded).replace(PREDICT, WRITTEN_PREDICT)
    assert unwritten(app(tmp_path, text, "guarded"), skeleton_sha256()) == []


def test_routes_entries_the_gate_cant_read_are_skipped_not_guessed(tmp_path):
    """A key that isn't a string or a named string (a number, a `**` merge), an assignment or update before HANDLERS
    exists, a call that isn't HANDLERS.update, and an update with no dict literal: none is read as a route; the
    smoke's own entry still decides, and a route with none falls through to predict()."""
    shapes = (
        'HANDLERS = {"/predict": predict}\nHANDLERS["/x"] = embed\nprint("ready")\nHANDLERS.update(EXTRA)\n'
        'HANDLERS = {"/predict": predict, 1: embed, **EXTRA}\nHANDLERS["/y"] = embed'
    )
    early = LOADED.replace(
        EMPTY, EMBED + 'EXTRA = {}\nHANDLERS["/predict"] = embed\nHANDLERS.update({"/predict": embed})\n' + shapes
    )
    assert unwritten(app(tmp_path, early, "shapes"), skeleton_sha256()) == ["predict"]
    # The last literal has no "/x" (its entry was before it), so the smoke sent there falls through to predict();
    # "/y" has a function of its own.
    assert unwritten(app(tmp_path, early, "shapes2"), skeleton_sha256(), route="/x") == ["predict"]
    assert unwritten(app(tmp_path, early, "shapes3"), skeleton_sha256(), route="/y") == []


def test_a_task_app_init_wrote_for_an_unfit_model_is_unwritten_and_a_complete_one_never(tmp_path):
    """A Ray task app for a model its default can't load (Task 9's default-load-unfit) has load and predict
    EDIT-marked: the smoke's route falls through to its predict, and plan refuses it until both are written."""
    from gpubox.templates.render import render_task_app

    render_task_app(
        tmp_path / "unfit",
        task="text-to-speech",
        deployment="dep-1a2b3c",
        unfit="this repo has only raw checkpoint files",
    )
    text = (tmp_path / "unfit" / "app" / "deployment.py").read_text()
    assert text.count("EDIT:") == 2 and "this repo has only raw checkpoint files" in text and "stub.load" not in text
    assert unwritten(tmp_path / "unfit", skeleton_sha256()) == BOTH
    assert unwritten(tmp_path / "unfit", skeleton_sha256(), route="/v1/audio/speech") == BOTH
    render_task_app(tmp_path / "done", task="text-to-speech", deployment="dep-1a2b3c")
    assert unwritten(tmp_path / "done", skeleton_sha256()) == []


def test_a_deployment_py_over_the_small_cap_is_left_to_the_other_checks(tmp_path):
    """I2: the project writes app/deployment.py, and init's record turns this gate on. ast.parse takes about
    430 MB of memory per MiB of code, so only a file within safe_read's small cap (1 MiB) is parsed: one byte more is
    left to the other checks ([]), unread, even when it is the skeleton itself under a comment that pads it (parsed,
    it would be unwritten)."""
    code = skeleton().encode()
    padded = code + b"#" + b"x" * (SMALL_CAP - len(code) - 1) + b"\n"
    assert len(padded) == SMALL_CAP + 1
    assert unwritten(app(tmp_path, padded), skeleton_sha256()) == []
    assert unwritten(app(tmp_path, code, "small"), skeleton_sha256()) == BOTH


RSS_CHILD = """
import resource, sys, time
from pathlib import Path
from gpubox.safe_read import SMALL_CAP
from gpubox.templates.render import skeleton_sha256, unwritten
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t0 = time.monotonic()
got = unwritten(Path(sys.argv[1]), skeleton_sha256())
took = time.monotonic() - t0
grew = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * 1024
print(got, took, grew)
"""


def test_a_big_deployment_py_costs_gpubox_no_memory(tmp_path, gpubox_home):
    """I2 in a real process: app/deployment.py of trivial statements one byte over the cap, with the init record set,
    returns at once, and the process's peak memory doesn't grow (parsed, it would grow by about 430 MB)."""
    line = b"x = [1, 2, 3]\n"
    body = line * (SMALL_CAP // len(line))
    body += b"#" * (SMALL_CAP + 1 - len(body) - 1) + b"\n"
    assert len(body) == SMALL_CAP + 1
    d = app(tmp_path, body)
    p = subprocess.run(
        [sys.executable, "-c", RSS_CHILD, str(d)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "HOME": str(gpubox_home)},
        check=True,
    )
    got, took, grew = p.stdout.split()
    assert got == "[]" and float(took) < 1 and int(grew) < 64 * 2**20, p.stdout


def test_the_gate_reads_the_entrypoint_s_module(gpubox_home, tmp_path):
    """Final review surface.5: with `[code] entrypoint = "server:app"` the runtime imports app/server.py, so an
    untouched skeleton deployment.py beside it is no reason to refuse, and the skeleton copied into server.py is."""
    from gpubox import state
    from gpubox.config import AppConfig, CodeConfig
    from gpubox.errors import GpuboxError
    from gpubox.targets.prepare import check_written

    dep = "my-app-0a1b2c"
    where = app(tmp_path, skeleton())
    state.put_deployment(
        dep,
        {"target": "sagemaker", "state": "initialized", "app_dir": str(where), "skeleton_sha256": skeleton_sha256()},
    )
    cfg = AppConfig(
        deployment=dep,
        app="my-app",
        model="",
        revision="",
        template="custom",
        target=TargetName.SAGEMAKER,
        code=CodeConfig(entrypoint="server:app"),
    )
    (where / "app" / "server.py").write_text("from ray import serve\napp = serve.deployment(lambda r: 'ok').bind()\n")
    check_written(cfg, where)  # deployment.py is never imported
    (where / "app" / "server.py").write_text(skeleton())
    with pytest.raises(GpuboxError) as e:
        check_written(cfg, where)
    assert e.value.code == "app-not-written" and "server.py" in e.value.cause, e.value

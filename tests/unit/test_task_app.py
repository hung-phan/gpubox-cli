"""init's task apps (study 6.1), offline: every Ray catalog task renders a complete app on the runtime, its examples
validate, plan's bundle carries the deployed contract, the app imports its own copy of the runtime as the container
does, and the stubs refuse what they don't honour before any model runs. The stubs on real models are
tests/integration/hub/test_stubs_inprocess.py."""

import ast
import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from gpubox.contracts import catalog
from gpubox.serve_runtime import stub_oip, stub_speech, stubs
from gpubox.serve_runtime.contract import dumps
from gpubox.serve_runtime.errors import ContractError
from gpubox.serve_runtime.ingress import Call, Reply, Runtime
from gpubox.serve_runtime.multipart import Part
from gpubox.ship.bundle import build
from gpubox.templates.render import (
    MEDIA_NOTE,
    RAY_BATCH,
    RUNTIME_DIR,
    is_task_app,
    render_app,
    render_task_app,
    runtime_sha256,
    runtime_warning,
    skeleton_sha256,
    stub_module,
    task_batches,
    task_settings,
    unwritten,
    uses_runtime,
)
from tests.harness.helpers import app_module
from tests.unit.test_skill import pack

CAT = catalog.load()
DEP = "dep-1a2b3c"
RAY_TASKS = sorted(t for t, s in CAT.tasks.items() if "ray" in s.engines and t != "custom")
OIP_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/apps/oip_linear/deployment.py"


def rendered(tmp_path: Path, task: str, **kw) -> Path:
    """A task app as init writes it, with the contract.json plan puts in its bundle written beside it."""
    render_task_app(tmp_path, task=task, deployment=DEP, **kw)
    (tmp_path / "app" / "contract.json").write_bytes(dumps(CAT.contract(task, "ray", deployment=DEP).to_dict()))
    return tmp_path / "app"


def asgi(handle) -> TestClient:
    return TestClient(Starlette(routes=[Route("/{p:path}", handle, methods=["POST"])]))


def at(route: str) -> dict:
    return {"x-amzn-sagemaker-custom-attributes": f"route={route}"}


@pytest.mark.parametrize("task", RAY_TASKS)
def test_every_ray_task_renders_a_complete_isolatable_app(tmp_path, task):
    assert render_task_app(tmp_path, task=task, deployment=DEP) == ["deployment.py", "config.yaml", RUNTIME_DIR]
    app = tmp_path / "app"
    text = (app / "deployment.py").read_text()
    tree = ast.parse(text)
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert {"load", "predict", "predict_batch", "App"} <= names and "NotImplementedError" not in text
    assert f"from gpubox_serve import {stub_module(task)} as stub" in text and "EDIT" not in text
    assert json.loads((app / RUNTIME_DIR / "VERSION").read_text())["sha256"] == runtime_sha256()
    assert not (app / "code" / "requirements.txt").exists()  # nothing the image lacks: plan isolates it
    contract = CAT.contract(task, "ray", deployment=DEP)
    for r in contract.routes:
        if r.schema:  # where the copy's validate module reads them
            assert (app / RUNTIME_DIR / "schemas" / f"{r.schema}.json").is_file()
        if r.example:
            assert (tmp_path / "examples" / r.example).stat().st_size > 0
    assert (app / RUNTIME_DIR / "schemas" / "SOURCES.json").is_file()
    bundle = build(app, extra={"contract.json": dumps(contract.to_dict())})
    assert {"contract.json", f"{RUNTIME_DIR}/ingress.py", f"{RUNTIME_DIR}/{stub_module(task)}.py"} <= set(bundle.files)
    assert unwritten(tmp_path, skeleton_sha256()) == [] and uses_runtime(tmp_path)  # nothing for the agent to write
    assert render_task_app(tmp_path, task=task, deployment=DEP) == []  # a second run keeps every file


@pytest.mark.parametrize("task", [*RAY_TASKS, "custom"])
def test_the_contract_json_apply_rebuilds_from_the_stored_plan_is_the_bytes_plan_hashed(task):
    """apply builds the bundle again from the plan as stored (JSON, read back): contract.json must come out the same
    bytes, or every deploy would stop at plan-changed."""
    d = CAT.contract(task, "ray", deployment=DEP).to_dict()
    assert dumps(json.loads(json.dumps(d))) == dumps(d)


def test_each_task_app_imports_its_own_copy_and_takes_plans_batch(tmp_path, monkeypatch):
    """The app as the container imports it: its deployment.py over its gpubox_serve/ copy. A batchable task takes
    plan's GPUBOX_BATCH (with 16 in flight so a batch of 8 fills, and as many in Serve's queue); a generation task
    answers one call at a time, and its calls wait inside the replica, where their deadline counts the wait (final
    re-review RT3-A): 4 taken, Serve's smallest queue (1) before it."""
    monkeypatch.setenv("GPUBOX_BATCH", str(RAY_BATCH))
    monkeypatch.setenv("GPUBOX_CPUS", "2")
    rendered(tmp_path / "tc", "text-classification")
    m = app_module(tmp_path / "tc")
    assert (m["BATCH"], m["MAX_ONGOING"], m["MAX_QUEUED"], m["CPUS"]) == (8, 16, 16, 2.0)
    assert m["SETTINGS"] == task_settings("text-classification", DEP)
    assert m["stub"].__name__ == "gpubox_serve.stub_pipeline"  # the app's own copy
    # Task 16 review M2: Serve's batch goes through the runtime's run_batch, which says each new largest batch
    assert "await self.runtime.run_batch(predict_batch, calls)" in (tmp_path / "tc/app/deployment.py").read_text()
    rendered(tmp_path / "s", "summarization")
    m = app_module(tmp_path / "s")
    assert (m["BATCH"], m["MAX_ONGOING"], m["MAX_QUEUED"]) == (1, 4, 1)
    assert "return [predict(model, call) for call in calls]" in (tmp_path / "s/app/deployment.py").read_text()
    deco = (tmp_path / "s/app/deployment.py").read_text()
    assert "max_ongoing_requests=MAX_ONGOING," in deco and "max_queued_requests=MAX_QUEUED," in deco
    monkeypatch.setenv("GPUBOX_BATCH", "1")
    rendered(tmp_path / "tc1", "text-classification")
    m = app_module(tmp_path / "tc1")
    assert (m["BATCH"], m["MAX_ONGOING"], m["MAX_QUEUED"]) == (1, 3, 3)  # PS4's 3 + 3, unchanged


def test_the_settings_batching_and_stub_of_each_task():
    assert task_settings("summarization", DEP) == {
        "task": "summarization",
        "pipeline_task": "",
        "deployment": DEP,
        "max_time_s": 55,
    }
    assert task_settings("fill-mask", DEP)["pipeline_task"] == "fill-mask"
    assert [t for t in RAY_TASKS if task_batches(t)] == [
        "audio-classification",
        "fill-mask",
        "image-classification",
        "text-classification",
        "token-classification",
    ]
    assert not task_batches("custom") and not task_batches("chat") and not task_batches("no-such-task")
    assert stub_module("automatic-speech-recognition") == stub_module("text-to-speech") == "stub_speech"
    assert stub_module("image-to-text") == "stub_caption"
    assert stub_module("image-feature-extraction") == "stub_image_features"
    assert not is_task_app("custom") and not is_task_app("chat") and is_task_app("oip-v2")
    assert stub_module("embeddings") == "stub_embed" and stub_module("text-ranking") == "stub_rerank"
    with pytest.raises(ValueError, match="custom"):
        render_task_app(Path("unused"), task="custom", deployment=DEP)


def test_a_media_task_app_says_how_to_send_media_and_a_text_one_doesnt(tmp_path):
    """Task 14's carry: the app's README says what its media routes take, as skills/gpubox-deploy/SKILL.md does."""
    render_task_app(tmp_path / "img", task="zero-shot-image-classification", deployment=DEP)
    readme = (tmp_path / "img" / "README.md").read_text()
    assert MEDIA_NOTE in readme and "remote-url" in readme and "zero-shot-image-classification" in readme
    skill = pack()
    assert "`remote-url`" in skill and "`data:` URLs" in skill
    render_task_app(tmp_path / "txt", task="text-classification", deployment=DEP)
    readme = (tmp_path / "txt" / "README.md").read_text()
    assert "remote-url" not in readme and "the task's default `load` and `predict`" in readme
    render_task_app(tmp_path / "unfit", task="text-to-speech", deployment=DEP, unfit="the repo has only raw files")
    assert "marked EDIT: the repo has only raw files" in (tmp_path / "unfit" / "README.md").read_text()


def test_a_task_apps_readme_calls_it_a_starting_point_to_rewrite(tmp_path):
    """Task 18 Step 5b (human, 2026-10-15: "it is better to guide the model instead of provide boilerplate"): the line
    under the README's title says the app is a starting point, and nothing after it says to edit only if needed."""
    from gpubox.scaffold.lines import init_lines

    line = (
        "This app is a working starting point: rewrite `load()` and `predict()` in `app/deployment.py` for this "
        "model; keep `app/gpubox_serve/`."
    )
    render_task_app(tmp_path, task="text-classification", deployment=DEP)
    readme = (tmp_path / "README.md").read_text().splitlines()
    assert readme[0] == "# A gpubox Ray app for text-classification" and readme[2] == line
    assert "only if this model needs more" not in "\n".join(readme)
    # Task 18 concern 2: the app's own docstring and init's text say the same, at the moment the agent decides
    code = (tmp_path / "app" / "deployment.py").read_text()
    assert "only if this model needs more" not in code and "a working starting point to rewrite" in code
    doc = {
        "app_dir": str(tmp_path),
        "model": "org/model",
        "warnings": [],
        "edit": [],
        "engine": "ray",
        "target": "sagemaker",
        "task": "text-classification",
        "routes": ["/pipeline/text-classification"],
        "accelerator": "cpu",
        "engine_args": {},
    }
    said = init_lines(doc)[0]
    assert said.startswith("Nothing to edit: the text-classification contract runtime serves org/model")
    assert "only if this model needs more" not in said and "a starting point to rewrite" in said
    # Task 18 review M9: an EDIT-marked app (default-load-unfit) isn't working yet: its line says what to write
    render_task_app(tmp_path / "unfit", task="text-to-speech", deployment=DEP, unfit="the repo has only raw files")
    unfit = (tmp_path / "unfit" / "README.md").read_text().splitlines()[2]
    assert unfit == (
        "This app is a starting point to finish: write `load()` and `predict()` (marked EDIT) in `app/deployment.py` "
        "for this model, since `gpubox plan` refuses the app until they are written; keep `app/gpubox_serve/`."
    )


@pytest.mark.parametrize(
    ("task", "says"),
    [
        ("text-to-speech", "omits `response_format` gets WAV"),  # N1
        ("summarization", '"truncation": "do_not_truncate"'),  # N5
        ("text2text-generation", '"truncation": "do_not_truncate"'),
        ("image-feature-extraction", "L2-normalise"),  # N7
        # final review RT-2, RT-5: one rule for every text task, said in its README
        ("text-classification", '"truncation": "do_not_truncate"'),
        ("token-classification", "`stride` with an `aggregation_strategy` other than `none`"),
        ("zero-shot-classification", "never the label's hypothesis"),
        ("zero-shot-classification", "too long for the model alone gets a 400"),  # final re-review RT5-B
        ("fill-mask", "whose mask falls past the cut"),
        ("audio-classification", "may be cut at the model's own window"),  # N-3: not every model cuts
        ("audio-classification", "a model that reads all of the audio doesn't cut it"),
        # RT-4: an answer cut at the deadline is marked
        ("summarization", "gpubox-cut=max_time"),
        ("automatic-speech-recognition", "gpubox-cut=max_time"),
        ("text-to-speech", "gpubox-cut=max_time"),
        ("image-to-text", "gpubox-cut=max_time"),
    ],
)
def test_a_task_apps_readme_says_what_a_caller_of_the_task_should_know(tmp_path, task, says):
    render_task_app(tmp_path, task=task, deployment=DEP)
    assert says in (tmp_path / "README.md").read_text()
    render_task_app(tmp_path / "other", task="image-classification", deployment=DEP)
    assert says not in (tmp_path / "other" / "README.md").read_text()


def test_a_runtime_copy_older_than_the_contract_needs_is_refused(tmp_path):
    """Final review RT-7: init keeps an app's runtime copy, so a later gpubox's contract may name a schema the copy
    doesn't have, or need a newer copy than its VERSION stamp: that copy would crash the replica's constructor in a
    Serve restart loop, so plan refuses it (runtime-too-old) instead of warning. A contract.json with a key this
    runtime doesn't know loads (forward-compatible)."""
    from gpubox.serve_runtime.contract import Contract
    from gpubox.templates.render import runtime_too_old

    render_task_app(tmp_path, task="text-classification", deployment=DEP)
    contract = CAT.contract("text-classification", "ray", deployment=DEP)
    assert runtime_too_old(tmp_path, contract) is None
    copy = tmp_path / "app" / RUNTIME_DIR
    stamp = json.loads((copy / "VERSION").read_text())
    (copy / "VERSION").write_text(json.dumps({**stamp, "runtime": "0"}))
    err = runtime_too_old(tmp_path, contract)
    assert err is not None and (err.cls, err.code) == ("preflight", "runtime-too-old") and "gpubox init" in err.fix
    (copy / "VERSION").write_text(json.dumps(stamp))
    (copy / "schemas" / f"{contract.primary.schema}.json").unlink()
    err = runtime_too_old(tmp_path, contract)
    assert err is not None and contract.primary.schema in err.cause
    d = contract.to_dict()
    d["routes"][0]["a_later_field"] = 1
    assert Contract.from_dict({**d, "later": True}).primary == contract.primary


def test_an_edited_runtime_copy_is_a_plan_warning(tmp_path):
    render_task_app(tmp_path, task="fill-mask", deployment=DEP, mask="<mask>")
    assert "<mask>" in (tmp_path / "examples" / "fill-mask.json").read_text()
    assert runtime_warning(tmp_path) is None
    copy = tmp_path / "app" / RUNTIME_DIR
    (copy / "__pycache__").mkdir()
    (copy / "__pycache__" / "ingress.cpython-313.pyc").write_bytes(b"\0")  # bytecode a local run left: not an edit
    assert runtime_warning(tmp_path) is None
    (copy / "ingress.py").write_text("# edited\n")  # the stamp still says the old sha: the bytes decide
    assert (runtime_warning(tmp_path) or {}).get("code") == "runtime-changed"
    (copy / "ingress.py").unlink()
    (copy / "ingress.py").symlink_to(tmp_path / "app" / "deployment.py")  # a copy that can't be read whole
    assert (runtime_warning(tmp_path) or {}).get("code") == "runtime-changed"
    assert runtime_warning(tmp_path / "nothing") is None  # no copy: nothing to compare (runtime-missing is plan's)


def test_a_runtime_copy_is_read_whole_only_within_copy_cap(tmp_path):
    """Final review T-4: runtime_warning reads the app's copy only while it fits COPY_CAP: a copy of exactly COPY_CAP
    bytes is read, one byte more isn't (None: runtime-changed, never read past the cap)."""
    import os

    from gpubox.templates.render import COPY_CAP, _copy_files

    render_task_app(tmp_path, task="text-classification", deployment=DEP)
    copy = tmp_path / "app" / RUNTIME_DIR
    have = sum(len(data) for _, data in _copy_files(tmp_path) or [])
    pad = copy / "pad.bin"
    pad.touch()
    os.truncate(pad, COPY_CAP - have)  # sparse: no 4 MiB written
    assert _copy_files(tmp_path) is not None
    os.truncate(pad, COPY_CAP - have + 1)
    assert _copy_files(tmp_path) is None and (runtime_warning(tmp_path) or {}).get("code") == "runtime-changed"


def test_the_runtime_copy_walk_is_capped_in_entries_and_never_follows_a_link(tmp_path):
    """Merge review init-2: runtime_warning walks app/gpubox_serve/ through safe_read (no-follow from the app dir's
    trusted root, every folder too), within COPY_MAX_FILES files and as many folders, so an agent-planted pile of
    empty files ends the walk at the cap (runtime-changed), and an app/ or copy reached through a link is never read
    through it (no warning: the bundle refuses the link)."""
    from gpubox.templates.render import COPY_MAX_FILES, _copy_files, runtime_too_old

    render_task_app(tmp_path / "a", task="text-classification", deployment=DEP)
    copy = tmp_path / "a" / "app" / RUNTIME_DIR
    pile = copy / "pile"
    pile.mkdir()
    for i in range(COPY_MAX_FILES):
        (pile / f"{i}.txt").touch()
    assert _copy_files(tmp_path / "a") is None and (runtime_warning(tmp_path / "a") or {})["code"] == "runtime-changed"
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "app").symlink_to(tmp_path / "a" / "app")  # a pristine-looking copy only through a link
    assert runtime_warning(linked) is None and _copy_files(linked) is None
    contract = CAT.contract("text-classification", "ray", deployment=DEP)
    assert runtime_too_old(linked, contract) is None  # no copy here without following the link
    render_task_app(tmp_path / "b", task="text-classification", deployment=DEP)
    schemas = tmp_path / "b" / "app" / RUNTIME_DIR / "schemas"
    schemas.rename(tmp_path / "elsewhere")
    schemas.symlink_to(tmp_path / "elsewhere")  # the schemas through a link: not there for a no-follow reader
    err = runtime_too_old(tmp_path / "b", contract)
    assert err is not None and err.code == "runtime-too-old" and contract.primary.schema in err.cause


def test_a_runtime_copy_an_interrupted_init_left_is_completed_and_its_stamp_comes_last(tmp_path):
    """Merge review init-3: the copy's VERSION is written after every other runtime file, so a copy cut short has no
    stamp, and a later init completes a copy without one (create_tree keeps the files already there and makes the
    rest); a complete copy (stamped) is kept as it is."""
    from gpubox.errors import GpuboxError
    from gpubox.templates.render import runtime_tree, runtime_wanted

    copy = tmp_path / "app" / RUNTIME_DIR
    copy.mkdir(parents=True)
    (copy / "schemas").write_text("in the way")  # a file where the schemas folder goes: init stops part way
    with pytest.raises(GpuboxError):
        render_app(tmp_path)
    assert not (copy / "VERSION").exists()  # no stamp on a copy cut short
    (copy / "schemas").unlink()
    assert runtime_wanted(tmp_path)  # unstamped: init writes what is missing
    render_app(tmp_path)
    assert sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()) == sorted(runtime_tree())
    assert runtime_warning(tmp_path) is None and runtime_wanted(tmp_path) == {}


@pytest.mark.parametrize("where", ["app/gpubox_serve", "README.md", "examples"])
@pytest.mark.parametrize("dangling", [False, True])
@pytest.mark.parametrize("kind", ["skeleton", "task", "preset"])
def test_init_refuses_a_link_planted_at_the_runtime_readme_or_examples(tmp_path, where, dangling, kind):
    """Merge review init-4: every path init writes goes through fsops, which refuses a planted link (live or
    dangling) with bundle-symlink and leaves what it points at untouched: the skeleton (and its example, through
    scaffold.invoke.write_example), a task app (its README.md and examples too) and a vLLM or TEI preset's example
    (scaffold.invoke.write_invoke)."""
    from gpubox.config import InvokeConfig
    from gpubox.errors import GpuboxError
    from gpubox.scaffold.invoke import write_example, write_invoke

    if (kind == "skeleton" and where == "README.md") or (kind == "preset" and where != "examples"):
        pytest.skip("init writes nothing there for this kind")
    victim = tmp_path / "victim"
    if not dangling:
        victim.mkdir() if where != "README.md" else victim.write_text("mine")
    app_dir = tmp_path / "proj"
    app_dir.mkdir()
    (app_dir / where).parent.mkdir(parents=True, exist_ok=True)
    (app_dir / where).symlink_to(victim)
    with pytest.raises(GpuboxError) as e:
        if kind == "skeleton" and where == "examples":
            write_example(app_dir, InvokeConfig(example="examples/request.json"), b"{}")
        elif kind == "skeleton":
            render_app(app_dir)
        elif kind == "preset":
            write_invoke(app_dir, task="embeddings", engine="tei", dep=DEP, mask_token=None)
        else:
            render_task_app(app_dir, task="text-classification", deployment=DEP)
    assert e.value.code == "bundle-symlink", e.value
    assert not dangling or not victim.exists()
    if not dangling:
        assert (victim.read_text() == "mine") if where == "README.md" else list(victim.iterdir()) == []


def test_the_skeleton_also_gets_the_runtime_and_a_copy_already_there_is_kept(tmp_path):
    render_app(tmp_path)
    assert json.loads((tmp_path / "app" / RUNTIME_DIR / "VERSION").read_text())["sha256"] == runtime_sha256()
    (tmp_path / "app" / RUNTIME_DIR / "mine.py").write_text("x = 1\n")
    render_app(tmp_path)
    assert (tmp_path / "app" / RUNTIME_DIR / "mine.py").exists() and runtime_warning(tmp_path) is not None


def test_an_unfit_task_app_answers_501_until_its_load_is_written(tmp_path):
    rendered(tmp_path, "text-to-speech", unfit="this repo has only raw checkpoint files")
    replica = app_module(tmp_path)["App"]()
    body = {"input": "hi", "voice": "default"}
    r = asgi(replica.__call__).post("/invocations", json=body, headers=at("/v1/audio/speech"))
    assert r.status_code == 501 and "edit app/deployment.py" in r.json()["error"]["message"]
    replica.runtime.close()


class ServeBatch:
    """Serve's @serve.batch as each call sees it, offline (the test environment has no Ray, and app_module runs the
    method undecorated): the first `n` calls to arrive form one batch, handed as one list to the app's own batched
    method (run_batch, then the app's predict_batch on the model thread); each call gets its item, and an exception
    the batch raises goes to every call in it, as Serve's wrapper does."""

    def __init__(self, batched, n: int):
        self.batched, self.n, self.waiting, self.sizes = batched, n, [], []

    async def __call__(self, call):
        import asyncio

        future = asyncio.get_running_loop().create_future()
        self.waiting.append((call, future))
        if len(self.waiting) == self.n:
            batch, self.waiting = self.waiting, []
            self.sizes.append(len(batch))
            try:
                items = await self.batched([c for c, _ in batch])
            except Exception as e:
                for _, f in batch:
                    f.set_exception(e)
            else:
                for (_, f), item in zip(batch, items, strict=True):
                    f.set_result(item)
        return await future


def test_an_unfit_apps_predict_batch_fails_a_call_alone_and_an_unwritten_predict_is_501_for_each(tmp_path, monkeypatch):
    """Task 18 fix round 3: the default-load-unfit skeleton's predict_batch keeps the contract when plan turns
    batching on (a batchable task on a GPU): a call's own error is its item, so inside one batch a call whose predict
    raises a 400 fails alone and the others answer; an unwritten predict still answers 501 for each call."""
    import asyncio

    import httpx

    monkeypatch.setenv("GPUBOX_BATCH", str(RAY_BATCH))
    app = rendered(tmp_path, "text-classification", unfit="this repo has only raw checkpoint files")
    code = app / "deployment.py"
    skeleton = code.read_text()
    assert skeleton.count("EDIT:") == 2
    loads = skeleton.replace(
        'raise NotImplementedError("load() isn\'t written yet: this model needs its own load (edit app/deployment.py)")',
        'return {"label": "P"}',
    )
    assert loads != skeleton
    route = at(CAT.contract("text-classification", "ray", deployment=DEP).primary.path)

    def burst(inputs: list[str]) -> tuple[list[httpx.Response], list[int]]:
        replica = app_module(tmp_path)["App"]()
        assert replica.runtime.batch is not None  # BATCH > 1: the routes go through the batch method
        serve_batch = ServeBatch(replica.batched, len(inputs))
        replica.runtime.batch = serve_batch
        asgi_app = Starlette(routes=[Route("/{p:path}", replica.__call__, methods=["POST"])])

        async def send():
            transport = httpx.ASGITransport(app=asgi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                return await asyncio.gather(
                    *(c.post("/invocations", json={"inputs": x}, headers=route) for x in inputs)
                )

        try:
            return asyncio.run(send()), serve_batch.sizes
        finally:
            replica.runtime.close()

    code.write_text(loads)  # load written, predict still the skeleton's
    replies, sizes = burst(["a", "b", "c"])
    assert sizes == [3]
    assert [(r.status_code, r.json()["error_type"]) for r in replies] == [(501, "not-implemented")] * 3
    assert all("edit app/deployment.py" in r.json()["error"] for r in replies)

    code.write_text(
        loads.replace(
            'raise NotImplementedError("predict() isn\'t written yet: edit app/deployment.py")',
            "from gpubox_serve.errors import ContractError\n\n"
            '    if call.doc["inputs"] == "bad":\n'
            '        raise ContractError(400, "invalid-request", "not this one")\n'
            '    return [{"label": model["label"], "score": 1.0}]',
        )
    )
    replies, sizes = burst(["hi", "bad", "yo"])
    assert sizes == [3]  # one batch of three
    assert [r.status_code for r in replies] == [200, 400, 200]
    assert replies[0].json() == replies[2].json() == [{"label": "P", "score": 1.0}]
    assert replies[1].json()["error_type"] == "invalid-request" and "not this one" in replies[1].json()["error"]


def test_the_oip_contract_answers_metadata_and_the_fixture_apps_inference(tmp_path):
    """The oip-v2 stub (metadata from the settings, inference 501 until written), then the fixture app with
    inference written (y = 2x + 1) on its own copy of the runtime. No model."""
    app = rendered(tmp_path, "oip-v2")
    settings = task_settings("oip-v2", DEP)
    rt = Runtime.from_app(
        app, load=lambda w: stub_oip.load(w, settings), predict=lambda m, c: stub_oip.predict(m, c, settings)
    )
    c = asgi(rt.handle)
    meta = c.post("/invocations", json={}, headers=at(f"/v2/models/{DEP}"))
    assert meta.status_code == 200 and meta.json()["name"] == DEP and meta.json()["platform"] == "gpubox-ray"
    example = (tmp_path / "examples" / "oip-infer.json").read_bytes()
    unwritten_ = c.post(
        "/invocations", content=example, headers={**at(f"/v2/models/{DEP}/infer"), "content-type": "application/json"}
    )
    assert unwritten_.status_code == 501 and "write predict" in unwritten_.json()["error"]
    rt.close()
    (app / "deployment.py").write_text(OIP_FIXTURE.read_text())
    replica = app_module(tmp_path)["App"]()
    fixture = asgi(replica.__call__)
    body = {"inputs": [{"name": "x", "shape": [3], "datatype": "FP32", "data": [0.0, 1.0, 2.5]}]}
    y = fixture.post("/invocations", json=body, headers=at(f"/v2/models/{DEP}/infer")).json()["outputs"][0]
    assert y["data"] == [1.0, 3.0, 6.0] and y["shape"] == [3] and y["datatype"] == "FP32"
    bad = fixture.post("/invocations", json={"inputs": "x"}, headers=at(f"/v2/models/{DEP}/infer"))
    assert bad.status_code == 400 and bad.json()["error_type"] == "invalid-request"  # the vendored schema, first
    replica.runtime.close()


# ---- the stubs' checks before any model runs (each a 400 the caller can act on) ----------------------------------


def call(task: str, path: str | None = None, doc=None, body: bytes = b"", ctype: str = "application/json", form=None):
    contract = CAT.contract(task, "ray", deployment=DEP)
    route = contract.route(path) if path else contract.primary
    assert route is not None, path
    return Call(route, body, ctype, doc=doc, form=form or {})


def refused(fn, *args) -> ContractError:
    with pytest.raises(ContractError) as e:
        fn(*args)
    return e.value


def test_parameters_outside_the_tasks_list_are_refused_and_numbers_held_to_their_range():
    c = call("text-classification", doc={"inputs": "x", "parameters": {"top_k": 2, "truncation": True}})
    e = refused(stubs.params, c, ("top_k",))
    assert (e.status, e.code, e.param) == (400, "unsupported-parameter", "/parameters/truncation")
    assert "takes parameters top_k" in e.message
    assert stubs.params(call("text-classification", doc={"inputs": "x"}), ()) == {}
    assert stubs.params(call("text-classification", doc={"inputs": "x", "parameters": {"top_k": 3}}), ("top_k",)) == {
        "top_k": 3
    }
    for top_k in (0, stubs.MAX_TOP_K + 1, 2.5, True):
        c = call("text-classification", doc={"inputs": "x", "parameters": {"top_k": top_k}})
        assert refused(stubs.params, c, ("top_k",)).param == "/parameters/top_k", top_k
    assert stubs.bounded({"t": 0.5}, "t", 0.0, 0.0, 1.0) == 0.5 and stubs.bounded({}, "n", 7, 1, 9) == 7
    assert refused(stubs.bounded, {"t": 1.5}, "t", 0.0, 0.0, 1.0).message == "t is from 0.0 to 1.0"
    assert refused(stubs.bounded, {"n": "3"}, "n", 1, 1, 9, "/x").param == "/x/n"
    for odd in (json.loads("1e400"), float("nan"), 10**400):  # audit runtime.1: int() of inf or NaN raised, a 500
        assert refused(stubs.bounded, {"n": odd}, "n", 0, 1, 1024).param == "/parameters/n", odd


def test_masks_become_png_and_the_device_follows_the_gpu():
    from PIL import Image

    png = stubs.png_base64(Image.new("L", (2, 2)))
    assert Image.open(io.BytesIO(base64.b64decode(png))).size == (2, 2)
    assert stubs.device(0) == -1 and stubs.device(1) == 0
    assert stubs.weights_dtype(1) == "auto"  # a GPU copy keeps the checkpoint's dtype (float32 on a CPU: the hub suite)


def test_the_pipeline_stub_checks_its_parameters_before_the_model_runs():
    """stride is a whole number from 0 to 512, thresholds 0 to 1, and a zero-shot task needs a label: each refused
    before the pipeline (or any model) is touched."""
    from gpubox.serve_runtime import stub_pipeline

    def prepare(task: str, parameters: dict):  # no pipeline: every check here comes before it
        return stub_pipeline._prepare(
            None, call(task, doc={"inputs": "Ada", "parameters": parameters}), task_settings(task, DEP)
        )

    windows = {"stride": 8, "aggregation_strategy": "simple"}
    assert prepare("token-classification", windows) == ("Ada", windows)
    assert refused(prepare, "token-classification", {"stride": -1}).param == "/parameters/stride"
    # RT-6: the library refuses stride without an aggregation (ValueError, a 500): a 400 here first
    e = refused(prepare, "token-classification", {"stride": 8})
    assert (e.code, e.param) == ("invalid-request", "/parameters/stride") and "aggregation_strategy" in e.message
    assert refused(prepare, "token-classification", {"stride": 8, "aggregation_strategy": "none"}).code == (
        "invalid-request"
    )
    # RT-2/RT-5: truncation takes the HF spec's values; anything else is a 400, never ignored
    e = refused(prepare, "text-classification", {"truncation": "sideways"})
    assert (e.code, e.param) == ("unsupported-parameter", "/parameters/truncation")
    assert prepare("text-classification", {"truncation": "do_not_truncate"}) == ("Ada", {})
    e = refused(prepare, "zero-shot-classification", {"candidate_labels": []})
    assert (e.code, e.param) == ("invalid-request", "/parameters/candidate_labels")
    e = refused(prepare, "zero-shot-object-detection", {"candidate_labels": ["a"], "threshold": 1.5})
    assert e.param == "/parameters/threshold"


def tiny(out: Path, task: str):
    """A tiny random model of `task` built offline into `out` (a 16-token WordPiece tokenizer beside it) and loaded
    as the stub loads it; needs the models group (torch and the Hub library), else the test skips. Its answers are
    noise: what the stub checks before the model runs is what is tested."""
    tf = pytest.importorskip("transformers")
    from gpubox.serve_runtime import stub_pipeline

    vocab = {t: i for i, t in enumerate(("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square"))}
    tok = tf.BertTokenizer(vocab=vocab, model_max_length=16, model_input_names=["input_ids", "attention_mask"])
    tok.save_pretrained(out)
    layers = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    text = {**layers, "vocab_size": len(vocab), "max_position_embeddings": 16}
    vision = {**layers, "image_size": 32, "patch_size": 16}
    if task == "fill-mask":
        tf.BertForMaskedLM(tf.BertConfig(**text)).save_pretrained(out)
    elif task == "zero-shot-image-classification":
        tf.CLIPModel(tf.CLIPConfig(text_config=text, vision_config=vision, projection_dim=8)).save_pretrained(out)
        tf.CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(out)
    else:
        config = tf.OwlViTConfig(text_config=text, vision_config=vision, projection_dim=16)
        tf.OwlViTForObjectDetection(config).save_pretrained(out)
        tf.OwlViTImageProcessor(size={"height": 32, "width": 32}, do_center_crop=False).save_pretrained(out)
    return stub_pipeline.load(str(out), task_settings(task, DEP))


@pytest.mark.parametrize("task", ["zero-shot-image-classification", "zero-shot-object-detection"])
def test_a_zero_shot_image_label_past_the_text_towers_length_is_a_400(tmp_path, task):
    """Audit runtime.0: neither zero-shot image pipeline cuts a label (SigLIP's aside), so one past the text tower's
    positions (with the template, on image classification) raised in the model, a 500: now 400 input-too-long."""
    from PIL import Image

    from gpubox.serve_runtime import stub_pipeline

    pipe, settings = tiny(tmp_path, task), task_settings(task, DEP)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
    image = base64.b64encode(buf.getvalue()).decode()

    def ask(label: str):
        doc = {"inputs": image, "parameters": {"candidate_labels": [label]}}
        return stub_pipeline.predict(pipe, call(task, doc=doc), settings)

    assert isinstance(ask("a red square"), list)  # a label that fits: the model answers
    e = refused(ask, " ".join(["red"] * 30))
    assert (e.status, e.code, e.param) == (400, "input-too-long", "/parameters/candidate_labels")


def test_fill_mask_targets_with_no_token_in_the_vocabulary_are_a_400(tmp_path):
    """Audit runtime.2: targets the tokenizer finds no token of ([], or [""]) got the library's ValueError, a 500."""
    from gpubox.serve_runtime import stub_pipeline

    pipe, settings = tiny(tmp_path, "fill-mask"), task_settings("fill-mask", DEP)

    def ask(targets: list):
        doc = {"inputs": "a [MASK] square", "parameters": {"targets": targets}}
        return stub_pipeline.predict(pipe, call("fill-mask", doc=doc), settings)

    assert [p["token_str"] for p in ask(["red"])] == ["red"]
    for targets in ([], [""]):
        e = refused(ask, targets)
        assert (e.status, e.code, e.param) == (400, "invalid-request", "/parameters/targets"), targets


TEMPLATES_REFUSED = ("{:9}", "{!r}", "{0.__class__}", "{}{}", "photo", "{:{}}", "{", "{x}", 5, "{}" + "x" * 999)


def test_a_hypothesis_template_takes_one_bare_field_and_is_capped():
    """Final review RT-1: the library formats hypothesis_template once per label, so a format spec ('{:999999999}')
    pads each label to its width and a ~100-byte request asks for gigabytes. The template takes exactly one bare
    field, {} or {0}, no conversion or spec, literal {{ }} aside, at most MAX_TEMPLATE characters; anything else is
    a 400 invalid-request, on both zero-shot routes, before the model runs."""
    from gpubox.serve_runtime import stub_pipeline

    assert stub_pipeline.MAX_TEMPLATE == 1000
    for ok in ("{}", "{0}", "This is {{literally}} {}", "x" * 998 + "{}"):
        assert stub_pipeline.checked_template(ok) == ok
    for bad in TEMPLATES_REFUSED:
        e = refused(stub_pipeline.checked_template, bad)
        assert (e.status, e.code, e.param) == (400, "invalid-request", "/parameters/hypothesis_template"), bad


@pytest.mark.parametrize("task", ["zero-shot-classification", "zero-shot-image-classification"])
def test_both_zero_shot_routes_refuse_a_bad_template_through_the_runtime(tmp_path, task):
    """RT-1 through the real ingress, tiny bodies only (never a blow-up): every refused template is a 400 before the
    model runs; the model here is none at all, so a template that got through would fail another way."""
    from PIL import Image

    from gpubox.serve_runtime import stub_pipeline

    settings = task_settings(task, DEP)
    rt = Runtime.from_app(
        rendered(tmp_path, task), load=lambda _w: None, predict=lambda m, c: stub_pipeline.predict(m, c, settings)
    )
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="PNG")
    inputs = base64.b64encode(buf.getvalue()).decode() if task.endswith("image-classification") else "hi"
    client = asgi(rt.handle)
    for bad in TEMPLATES_REFUSED:
        doc = {"inputs": inputs, "parameters": {"candidate_labels": ["a"] * 32, "hypothesis_template": bad}}
        r = client.post("/invocations", json=doc)
        assert r.status_code == 400 and r.json()["error_type"] == "invalid-request", (bad, r.text)
    rt.close()


def test_the_deadline_counts_from_the_calls_arrival():
    """Final review RT-3: a call that waited for the model thread gets only what is left of its deadline
    (stubs.started_at: Call.arrived, stamped as the request reached the replica), so a queued call never runs a
    full max_time past the adapter's 58 s for a caller already gone; one with under DEADLINE_FLOOR_S left is a 504
    before it runs."""
    c = call("summarization", doc={"inputs": "x"})
    c.arrived = 1000.0
    assert stubs.started_at(c, 55, now=lambda: 1010.0) == 1000.0
    e = refused(stubs.started_at, c, 55, lambda: 1000.0 + 55 - stubs.DEADLINE_FLOOR_S + 0.1)
    assert (e.status, e.code) == (504, "timeout") and "waited 53 s" in e.message
    fresh = call("summarization", doc={"inputs": "x"})  # no arrival (a call built outside the runtime): now
    assert stubs.started_at(fresh, 55, now=lambda: 7.0) == 7.0


def test_requests_carry_the_time_they_reached_the_replica(tmp_path):
    """RT-3: Runtime.handle stamps Call.arrived first, before the body is read or the model thread is free, so the
    second of two calls behind a slow one arrived before it started."""
    import threading
    import time

    started: dict = {}
    lock = threading.Lock()

    def slow(model, c):
        with lock:
            started[c.doc["inputs"]] = (c.arrived, time.time())
        time.sleep(0.3)
        return [{"label": "x", "score": 1.0}]

    rt = Runtime.from_app(rendered(tmp_path, "text-classification"), load=lambda _w: None, predict=slow)
    client = asgi(rt.handle)
    threads = [
        threading.Thread(target=client.post, args=("/invocations",), kwargs={"json": {"inputs": n}}) for n in ("a", "b")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rt.close()
    (a_arrived, a_ran), (b_arrived, b_ran) = sorted(started.values(), key=lambda v: v[1])
    assert a_arrived <= a_ran and b_ran - b_arrived >= 0.25  # the second waited for the first, and its clock knew


def test_an_answer_the_deadline_cut_is_marked_where_a_sagemaker_caller_sees_it(capsys):
    """Final review RT-4: generation that reached max_time answers what it made (a 200, the tested design) and says
    so: SageMaker's custom-attributes header (the one container header InvokeEndpoint returns, as CustomAttributes)
    and one JSON line on stderr. An answer inside its deadline is untouched."""
    c = call("summarization", doc={"inputs": "x"})
    answer = [{"summary_text": "so far"}]
    assert stubs.marked(answer, c, started=100.0, seconds=55, now=lambda: 150.0) is answer
    cut = stubs.marked(answer, c, started=100.0, seconds=55, now=lambda: 155.2)
    assert isinstance(cut, Reply) and cut.body == answer
    assert cut.headers == {stubs.CUT_HEADER: stubs.CUT_VALUE}
    assert cut.headers == {"X-Amzn-SageMaker-Custom-Attributes": "gpubox-cut=max_time"}
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert line == {"gpubox": "cut", "reason": "max_time", "max_time_s": 55, "route": c.route.path}
    wav = Reply(b"RIFF", "audio/wav")
    assert stubs.marked(wav, c, started=0.0, seconds=1, now=lambda: 2.0).headers[stubs.CUT_HEADER] == stubs.CUT_VALUE


def test_audio_keeps_its_own_rate_unless_the_ratio_would_blow_up_the_resampler():
    """Task 14's carry: the pipeline gets the native rate and resamples as its reference does; an odd header rate
    (its reduced ratio to the model's past RATIO_MAX) is resampled by the runtime's bounded resampler instead."""
    assert stubs.simple_ratio(44100, 16000) and stubs.simple_ratio(48000, 16000) and stubs.simple_ratio(8000, 16000)
    assert not stubs.simple_ratio(191_999, 16000)

    def wav(sr: int) -> bytes:
        buf = io.BytesIO()
        soundfile.write(buf, np.zeros(sr // 10, dtype="float32"), sr, format="WAV")
        return buf.getvalue()

    native = stubs.audio_input(call("audio-classification", body=wav(44100), ctype="audio/wav"), 16000)
    assert native["sampling_rate"] == 44100 and len(native["raw"]) == 4410
    odd = stubs.audio_input(call("audio-classification", body=wav(19_999), ctype="audio/wav"), 16000)
    assert odd["sampling_rate"] == 16000 and abs(len(odd["raw"]) - 1600) <= 2
    e = refused(stubs.audio_input, call("audio-classification", doc={"inputs": "/dev/zero"}), 16000)
    assert e.code == "bad-media"  # a path is never handed to the library, which would open it


def test_tts_writes_a_stereo_models_audio_as_two_channels():
    """Audit runtime.3: the library's text-to-audio pipeline answers stereo as (channels, samples), and soundfile
    takes (frames, channels), so a stereo model failed every call."""
    for audio, channels in ((np.zeros((1, 1600)), 1), (np.zeros((2, 1600)), 2)):
        data, rate = soundfile.read(io.BytesIO(stub_speech.wav(audio, 16000)), always_2d=True)
        assert (data.shape, rate) == ((1600, channels), 16000), channels


def test_speech_options_the_model_cant_honour_are_refused_before_it_runs(tmp_path):
    """Task 7 review M7: the route answers WAV with the model's one voice at its own speed; whatever else OpenAI's
    schema allows is a 400, never ignored. The route's 2,000 characters hold before the schema's 4,096."""
    speech = "/v1/audio/speech"
    ok = {"input": "hi", "voice": "default"}
    assert stub_speech._speech_options(call("text-to-speech", speech, doc=ok)) == "hi"
    assert stub_speech._speech_options(
        call("text-to-speech", speech, doc={**ok, "response_format": "wav", "stream_format": "audio", "speed": 1.0})
    )
    for extra, param in (
        ({"voice": "alloy"}, "/voice"),
        ({"voice": {"id": "voice_1"}}, "/voice"),
        ({"speed": 1.5}, "/speed"),
        ({"stream_format": "sse"}, "/stream_format"),
        ({"response_format": "mp3"}, "/response_format"),
        ({"response_format": "opus"}, "/response_format"),
        ({"instructions": "whisper it"}, "/instructions"),
    ):
        e = refused(stub_speech._speech_options, call("text-to-speech", speech, doc={**ok, **extra}))
        assert (e.status, e.code, e.param) == (400, "unsupported-parameter", param), extra
    generation = {"inputs": "hi", "parameters": {"generation_parameters": {}}}
    hf = call("text-to-speech", "/pipeline/text-to-speech", doc=generation)
    assert refused(stub_speech._speech_options, hf).code == "unsupported-parameter"
    assert stub_speech._speech_options(call("text-to-speech", "/pipeline/text-to-speech", doc={"inputs": "hi"})) == "hi"
    rt = Runtime.from_app(rendered(tmp_path, "text-to-speech"), load=lambda _weights: None, handlers={})
    for n, code in ((2001, "input-too-long"), (4097, "input-too-long")):  # the route's limit, before the schema's
        long = asgi(rt.handle).post("/v1/audio/speech", json={"input": "x" * n, "voice": "default"})
        assert long.status_code == 400 and long.json()["error"]["code"] == code, n
    rt.close()


def test_long_audio_takes_the_path_the_models_own_kind_decodes_it_with():
    """I2 and M-a/M-b: by the library pipeline's own kind for the model (its `type`, never a model name): up to 30 s,
    the plain path; past it, CTC chunks (the pipeline trims each chunk's overlap: the standard path), Whisper decodes
    it its own sequential way (timestamps, no chunks), and any other decoder refuses it (400 input-too-long): one
    reading a single 30 s window, and a transducer, whose chunks the pipeline doesn't trim (their overlap would be
    transcribed twice)."""
    for kind in ("ctc", "ctc_with_lm", "tdt", "seq2seq", "seq2seq_whisper"):
        assert stub_speech.long_form(kind, stub_speech.CHUNK_S) == {}, kind
    for kind in ("ctc", "ctc_with_lm"):
        assert stub_speech.long_form(kind, 31.0) == {"chunk_length_s": stub_speech.CHUNK_S}, kind
    assert stub_speech.long_form("seq2seq_whisper", 31.0) == {"return_timestamps": True}
    for kind in ("seq2seq", "tdt"):
        e = refused(stub_speech.long_form, kind, 31.0)
        assert (e.status, e.code) == (400, "input-too-long") and "31.0 s" in e.message and "30 s" in e.message, kind


def test_a_time_bound_is_ours_or_the_checkpoints_own_shorter_one():
    """N-b: generation stops at max_time_s, or sooner where the checkpoint's own generation_config sets a shorter
    max_time; anything there that isn't a positive number of seconds is ignored."""
    assert stubs.max_time_of(None, 55) == 55
    assert stubs.max_time_of(0.3, 55) == 0.3 and stubs.max_time_of(12, 55) == 12
    for own in (1000, 55.5, 0, -1, True, "3", float("nan")):
        assert stubs.max_time_of(own, 55) == 55, own


def test_openais_transcription_form_takes_the_file_the_model_and_json_or_text():
    route = "/v1/audio/transcriptions"

    def form(**fields) -> dict:
        return {k: Part(k, "", "text/plain", v.encode()) for k, v in fields.items()}

    assert stub_speech._form(call("automatic-speech-recognition", route, form=form(model=DEP))) == "json"
    assert stub_speech._form(call("automatic-speech-recognition", route, form=form(response_format="text"))) == "text"
    for fields, param in (
        ({"response_format": "srt"}, "response_format"),
        ({"language": "en"}, "language"),
        ({"temperature": "0"}, "temperature"),
    ):
        e = refused(stub_speech._form, call("automatic-speech-recognition", route, form=form(**fields)))
        assert (e.code, e.param) == ("unsupported-parameter", param), fields

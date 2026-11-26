"""The apps `gpubox init` writes (spec section 5, study 6.1), each on gpubox's contract runtime (app/gpubox_serve/):
for a Ray catalog task, a complete app whose load and predict are the task's generic defaults (the stubs, keyed by
the task, never by a model); for custom code and `init --blank`, the generic skeleton, whose load and predict the
coding agent writes. No model gets an app of its own (human, 2026-10-13)."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
from importlib import resources
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from pathlib import Path, PurePosixPath

SKELETON = "apps/skeleton"
SKELETON_FILES = ("config.yaml", "deployment.py")
EDIT = ("app/deployment.py", "requirements.txt")  # what the agent writes to load and call the model
# The requirements.txt init writes beside gpubox.toml for a generic skeleton (scaffold ModelInit): gpubox vendors what it lists.


def _pins(freeze: str) -> dict[str, str]:
    """ray, torch, numpy and transformers' versions in an image's recorded freeze (engines/freeze/), so this text can't drift."""
    from importlib import resources

    text = resources.files("gpubox").joinpath(f"engines/freeze/{freeze}").read_text(encoding="utf-8")
    pins = dict(line.split("==", 1) for line in text.splitlines() if "==" in line and not line.startswith("#"))
    return {k: pins[k] for k in ("ray", "torch", "numpy", "transformers")}


_ONE, _EFA = _pins("ray-cpu.txt"), _pins("ray-llm.txt")
REQUIREMENTS_TEXT = (
    "# The Python packages app/deployment.py imports that the Ray image lacks, one per line (name==version). gpubox\n"
    "# resolves them against the image's own packages on your machine at plan, ships only what the image lacks (wheels\n"
    "# only, hash-locked in gpubox.lock), and nothing installs at start (no pip, nothing fetched at wake). The image already\n"
    f"# has Ray {_ONE['ray']}, Python 3.13, torch {_ONE['torch']}, numpy {_ONE['numpy']}, transformers {_ONE['transformers']} and more: don't list what it has.\n"
    f"# A job on more than one node (EFA) runs another image: Ray {_EFA['ray']}, torch {_EFA['torch']}, numpy {_EFA['numpy']}, transformers {_EFA['transformers']}.\n"
)
TRAIN_SKELETON = "apps/train/train.py"
TRAIN_EDIT = ("train/train.py", "requirements.txt")  # what the agent writes to train the model
CODE = "deployment.py"  # the skeleton file whose load() and predict() the agent writes (EDIT's first)
RUNTIME = "serve_runtime"  # gpubox's package, copied into apps as app/gpubox_serve/
JOBS_APP = "sglang_jobs.py"  # ship.bundle.JOBS_FILES' app
RUNTIME_DIR = "gpubox_serve"
SCHEMAS = "schemas"  # the vendored schemas' folder inside the copy, where its validate module reads them
STAMP = "VERSION"  # the copy's {"runtime", "sha256"}: what gpubox copied, for a reader of the app
# A catalog stub's module in the runtime, serve_runtime/stub_<name>.py (stubs.py holds what they share)
STUB_MODULES = {"asr": "speech", "tts": "speech", "image-features": "image_features"}
TASK_TEMPLATE = "apps/task/deployment.py.tmpl"
README_TEMPLATE = "apps/task/README.md.tmpl"
RAY_BATCH = 8  # @serve.batch's size when plan turns batching on (PS4's t2-b8-a0)
# A Ray app's media routes, as skills/gpubox-deploy/references/calling.md says it (Task 14 review): what its README
# tells callers.
MEDIA_NOTE = (
    "Images and audio go as plain base64 in `inputs` (no `data:` prefix), or as the raw body with its content type. "
    "Any URL, `data:` URLs included, gets a 400 `remote-url`: the app never fetches one (and packages listed in "
    "`requirements.txt` beside `gpubox.toml` are vendored, nothing installs at start; a v 3 deployment has no egress "
    'unless `gpubox.toml` sets `network = "open"`, and a v 2 app that lists packages in `app/code/requirements.txt` '
    "installs them at start and keeps the network open)."
)
# The README's line under its title (Task 18 Step 5b; review M9): a complete app is a working starting point the agent
# rewrites for the model; an EDIT-marked one (default-load-unfit) is one to finish first.
START = (
    "This app is a working starting point: rewrite `load()` and `predict()` in `app/deployment.py` for this model; "
    "keep `app/gpubox_serve/`."
)
START_UNFIT = (
    "This app is a starting point to finish: write `load()` and `predict()` (marked EDIT) in `app/deployment.py` for "
    "this model, since `gpubox plan` refuses the app until they are written; keep `app/gpubox_serve/`."
)
# What a caller of the task should know about its default's answers (Task 15 fix 1: N1, N5, N7): the app's README.
# Final review RT-2, RT-5: one rule for every text task, said in each one's README (and the interfaces spec, 9.x).
CUT = (
    "An input longer than the model reads is cut to its length by default (gpubox's choice: a long document still "
    'gets an answer, from its start); send `"truncation": "do_not_truncate"` in `parameters` to get a 400 '
    "`input-too-long` instead."
)
WINDOWS = (
    " With `stride` with an `aggregation_strategy` other than `none`, the whole text is read in overlapping windows "
    "and nothing is cut."
)
ZERO_SHOT_CUT = (
    "An input longer than the model reads is cut to its length by default: the text, never the label's hypothesis "
    '(gpubox\'s choice); send `"truncation": "do_not_truncate"` in `parameters` to get a 400 `input-too-long` instead.'
    " A hypothesis (a label in the template) too long for the model alone gets a 400 `input-too-long` either way."
)
MASK_CUT = " An input whose mask falls past the cut gets a 400 `input-too-long` either way."
AUDIO_WINDOW = (
    "Longer audio, up to the route's limit, may be cut at the model's own window (its feature extractor's span, "
    "often about 10 or 30 s); a model that reads all of the audio doesn't cut it."
)
# RT-4: what a caller sees when generation reaches its deadline
MAX_TIME = (
    "Generation stops at `max_time_s` (55 s, or the checkpoint's own shorter max_time), counted from when the call "
    "reached the app: a call that reaches it answers what was generated so far, marked `gpubox-cut=max_time` in "
    "SageMaker's custom attributes (InvokeEndpoint's CustomAttributes; `gpubox invoke --json` shows them as "
    "`custom_attributes`) and in one stderr line; a long transcript then "
    "misses its tail. To stay inside it, ask for less: fewer beams, a lower `max_new_tokens`, shorter text or audio."
)
SPEECH_WAV = (
    "The speech routes answer WAV (`audio/wav`), their one reply type: an OpenAI client that omits "
    "`response_format` gets WAV, not OpenAI's mp3, and any other format gets a 400."
)
TASK_NOTES = {
    "text-to-speech": f"{SPEECH_WAV} {MAX_TIME}",
    "summarization": f"{CUT} {MAX_TIME}",
    "text2text-generation": f"{CUT} {MAX_TIME}",
    "image-to-text": MAX_TIME,
    "automatic-speech-recognition": MAX_TIME,
    "text-classification": CUT,
    "token-classification": CUT + WINDOWS,
    "zero-shot-classification": ZERO_SHOT_CUT,
    "fill-mask": CUT + MASK_CUT,
    "audio-classification": AUDIO_WINDOW,
    "image-feature-extraction": (
        "The vectors aren't L2-normalised (the Hub library's pipeline doesn't normalise them either): L2-normalise "
        "them before cosine similarity."
    ),
}
# The load, predict and predict_batch a task app gets when the task's default can't load the model (Task 9's
# default-load-unfit): EDIT-marked, so plan refuses app-not-written until the agent writes them.
TASK_EDIT = '''def load(weights: str):
    """EDIT: {unfit}, so the task's default can't load this model: load it from `weights` (the staged files) and
    return it. List in requirements.txt (beside gpubox.toml) only what it imports that the image lacks; gpubox
    vendors it."""
    raise NotImplementedError("load() isn't written yet: this model needs its own load (edit app/deployment.py)")


def predict(model, call):
    """EDIT: answer one request in the task's shape (the contract's routes above; call.doc is the parsed body)."""
    raise NotImplementedError("predict() isn't written yet: edit app/deployment.py")


def predict_batch(model, calls):
    out = []
    for call in calls:
        try:
            out.append(predict(model, call))
        except Exception as err:  # this call's own failure is its item: the runtime raises it for this call only
            out.append(err)
    return out'''


def _walk(node, rel: str = ""):
    for child in sorted(node.iterdir(), key=lambda c: c.name):
        path = f"{rel}{child.name}"
        if child.is_dir():
            if child.name != "__pycache__":
                yield from _walk(child, path + "/")
        else:
            yield path, child


def app_files() -> dict[str, bytes]:
    """The skeleton's app/ files as bytes, keyed by their path below app/."""
    return {rel: src.read_bytes() for rel, src in _walk(resources.files("gpubox.templates").joinpath(SKELETON))}


def render_app(app_dir: Path) -> list[str]:
    """Write the skeleton's files under app_dir/app, and the contract runtime it runs on (runtime_wanted), through
    fsops (R2): the app dir and its folders made no-follow, each file created only if new (O_CREAT|O_EXCL|O_NOFOLLOW),
    so a link planted in a cloned project is refused, never written through. Files that already exist are kept (they
    may hold user edits). Returns the skeleton files (below app/) it wrote."""
    from gpubox import fsops  # lazy: fsops loads safe_read and escape

    fsops.make_app_dir(app_dir)
    skeleton = {f"app/{rel}": data for rel, data in app_files().items()}
    made = with_runtime(app_dir, skeleton, runtime_wanted(app_dir))
    return [rel.removeprefix("app/") for rel in made if rel in skeleton]


def render_train(app_dir: Path) -> list[str]:
    """Write the training skeleton to app_dir/train/train.py through fsops (as render_app does); a file already
    there is kept. Returns what it made, below train/."""
    from gpubox import fsops  # lazy: fsops loads safe_read and escape

    fsops.make_app_dir(app_dir)
    code = resources.files("gpubox.templates").joinpath(TRAIN_SKELETON).read_bytes()
    return [rel.removeprefix("train/") for rel in fsops.create_tree(app_dir, {"train/train.py": code})]


# ---- the contract runtime in an app (app/gpubox_serve/) ------------------------------------------------------------


def _runtime_files():
    """(path in the copy, source) for every file of the runtime a Ray app runs: serve_runtime's modules (its stubs
    included) and the vendored schemas with their SOURCES.json and licenses, under schemas/, where the copy's
    validate module reads them."""
    files = [
        (rel, src)
        for rel, src in _walk(resources.files("gpubox").joinpath(RUNTIME))
        if rel.endswith(".py") and rel != JOBS_APP  # SGLang's Serve app ships in its own bundle, never in a Ray app
    ]
    files += [(f"{SCHEMAS}/{rel}", src) for rel, src in _walk(resources.files("gpubox.contracts").joinpath(SCHEMAS))]
    return files


def _tree_sha256(files) -> str:
    h = hashlib.sha256()
    for rel, data in sorted(files):
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def runtime_sha256() -> str:
    """The sha256 of the runtime this gpubox copies into apps: every file's path and bytes."""
    return _tree_sha256((rel, src.read_bytes()) for rel, src in _runtime_files())


def runtime_tree() -> dict[str, bytes]:
    """The runtime as an app's copy holds it (path in app/gpubox_serve/ -> bytes), with its VERSION stamp."""
    from gpubox.serve_runtime import RUNTIME_VERSION

    files = {rel: src.read_bytes() for rel, src in _runtime_files()}
    stamp = {"runtime": RUNTIME_VERSION, "sha256": runtime_sha256()}
    files[STAMP] = (json.dumps(stamp, sort_keys=True) + "\n").encode("utf-8")
    return files


def runtime_wanted(app_dir: Path) -> dict[str, bytes]:
    """What init writes for the runtime (keyed below app_dir, for fsops.create_tree): the whole copy into
    app/gpubox_serve/ when there is none, or when the copy there has no VERSION stamp (merge review init-3: an init
    cut short; create_tree keeps the files already there and makes the rest, and with_runtime writes the stamp
    last); nothing when a stamped copy is there, which is kept (plan warns runtime-changed when it differs from this
    gpubox's: runtime_warning). A link there gets the copy too, so create_tree refuses it rather than leaving it for
    the bundle."""
    dest = app_dir / "app" / RUNTIME_DIR
    if os.path.lexists(dest) and not dest.is_symlink() and (not dest.is_dir() or os.path.lexists(dest / STAMP)):
        return {}
    return {f"app/{RUNTIME_DIR}/{rel}": data for rel, data in runtime_tree().items()}


def with_runtime(app_dir: Path, files: dict[str, bytes], runtime: dict[str, bytes]) -> list[str]:
    """fsops.create_tree of an app's files and its runtime copy (runtime_wanted), the copy's VERSION stamp in a
    second call after every other file (create_tree writes in sorted order, and "VERSION" sorts first), so a copy
    an interrupted init left has no stamp, and the next init completes it (init-3). Returns what it made."""
    from gpubox import fsops  # lazy: fsops loads safe_read and escape

    stamp = f"app/{RUNTIME_DIR}/{STAMP}"
    made = fsops.create_tree(app_dir, files | {k: v for k, v in runtime.items() if k != stamp})
    return made + (fsops.create_tree(app_dir, {stamp: runtime[stamp]}) if stamp in runtime else [])


def uses_runtime(app_dir: Path, *, code_dir: str = "app", code_file: str = CODE) -> bool:
    """Whether <code_dir>/<code_file> (app/deployment.py by default) imports the contract runtime (read within the
    small cap, never through a link)."""
    data = _read_code(app_dir, code_dir, code_file)
    return data is not None and RUNTIME_DIR.encode() in data


COPY_CAP = 4 << 20  # the most of an app's runtime copy runtime_warning reads (the copy is about 150 KB)
# The most files, and folders, runtime_warning's walk of the copy enters (it holds about 40 files in 3 folders): an
# agent-planted pile ends the walk there (merge review init-2), as the bundle's own MAX_FILES ends its walk.
COPY_MAX_FILES = 256


def _copy_at(app_dir: Path, code_dir: str = "app") -> tuple[Path, PurePosixPath] | None:
    """(trusted root, the no-follow path to <code_dir>/gpubox_serve/), or None when there is no folder there reached
    without a link (safe_read.split: R6's walk; the bundle refuses a link on its own)."""
    from gpubox import safe_read  # lazy: safe_read loads escape

    root, rel = safe_read.split(app_dir)
    where = rel / code_dir / RUNTIME_DIR
    try:
        os.close(safe_read.open_dir(root, where, shown=f"{code_dir}/{RUNTIME_DIR}/"))
    except GpuboxError:
        return None
    return root, where


def has_runtime_copy(app_dir: Path, *, code_dir: str = "app") -> bool:
    """Whether <code_dir>/gpubox_serve/ is a folder, reached without a link (plan's runtime-missing check)."""
    return _copy_at(app_dir, code_dir) is not None


def _copied(rel: PurePosixPath, is_dir: bool) -> bool:
    return "__pycache__" not in rel.parts and (is_dir or rel.as_posix() != STAMP)


def _copy_files(app_dir: Path, code_dir: str = "app") -> list[tuple[str, bytes]] | None:
    """The app's runtime copy as (path in it, bytes), its stamp and bytecode aside, walked through safe_read: no link
    followed anywhere on the way or inside, within COPY_CAP bytes, COPY_MAX_FILES files and as many folders. None when
    there is no copy, or it can't be read whole so (a link, a pile of files: runtime-changed, and the bundle refuses
    a link on its own)."""
    from gpubox import safe_read

    at = _copy_at(app_dir, code_dir)
    if at is None:
        return None
    try:
        files = safe_read.read_tree(
            *at,
            include=_copied,
            shown=f"{code_dir}/{RUNTIME_DIR}/",
            cap_total=COPY_CAP,
            max_files=COPY_MAX_FILES,
            max_dirs=COPY_MAX_FILES,
        )
    except GpuboxError:
        return None
    return [(f.rel, f.data) for f in files]


def runtime_warning(app_dir: Path, *, code_dir: str = "app") -> dict | None:
    """Plan's `runtime-changed` warning when <code_dir>/gpubox_serve/ isn't byte for byte the runtime this gpubox copies (an
    edit, a file added or removed, or an older gpubox's copy). The copy's own bytes are compared, never its stamp. The
    app's copy is what deploys: its bytes are in the bundle hash, which consent covers. Read no-follow and capped
    (_copy_files): a copy reached only through a link gets no warning (the bundle refuses it)."""
    if _copy_at(app_dir, code_dir) is None:
        return None
    files = _copy_files(app_dir, code_dir)
    if files is not None and _tree_sha256(files) == runtime_sha256():
        return None
    return {
        "code": "runtime-changed",
        "message": f"{code_dir}/gpubox_serve differs from this gpubox's contract runtime; the app's copy is what deploys (its "
        "bytes are in the bundle hash). Re-run gpubox init into a new directory to take the current one",
    }


RUNTIME_TOO_OLD_FIX = (
    "re-run gpubox init into a new directory to take the current runtime, and move your app/deployment.py over"
)


def runtime_too_old(app_dir: Path, contract, *, code_dir: str = "app") -> GpuboxError | None:
    """Final review RT-7: plan's refusal (runtime-too-old) of a kept runtime copy the contract outgrew: its VERSION
    stamp is older than this gpubox's runtime, or it lacks a schema a route names. That copy would raise in the
    replica's constructor, a Serve restart loop, so it is refused before any AWS call rather than only warned
    about (runtime_warning). None where the copy is current enough, or there is none (runtime-missing is plan's)."""
    from gpubox import safe_read
    from gpubox.serve_runtime import RUNTIME_VERSION

    at = _copy_at(app_dir, code_dir)  # read no-follow, as runtime_warning reads it (merge review init-2)
    if at is None:
        return None
    root, where = at
    try:
        stamp = json.loads(
            safe_read.read_file(root, where / STAMP, shown=f"{code_dir}/{RUNTIME_DIR}/{STAMP}", cap=SMALL_STAMP) or b""
        )
        version = int(str(stamp.get("runtime", RUNTIME_VERSION))) if isinstance(stamp, dict) else int(RUNTIME_VERSION)
    except (GpuboxError, ValueError, RecursionError):  # no stamp, or not ours: the schemas below still decide
        version = int(RUNTIME_VERSION)
    named = {r.schema for r in contract.routes if r.schema}
    missing = sorted(s for s in named if not _regular_at(root, where / SCHEMAS, f"{s}.json"))
    if version >= int(RUNTIME_VERSION) and not missing:
        return None
    why = (
        f"it lacks the schema {', '.join(missing)} the contract names"
        if missing
        else (f"its VERSION stamp is runtime {version}, older than this gpubox's {RUNTIME_VERSION}")
    )
    return GpuboxError(
        "preflight",
        "runtime-too-old",
        f"{code_dir}/{RUNTIME_DIR}/ is a kept copy the contract outgrew: {why}, so the replica would fail at start",
        RUNTIME_TOO_OLD_FIX,
    )


SMALL_STAMP = 4096  # the most of a copy's VERSION stamp read (it is about 100 bytes)


def _regular_at(root: Path, folder: PurePosixPath, name: str) -> bool:
    """Whether root/folder/name is a regular file, every folder walked no-follow and the name lstat'd (no read)."""
    import stat

    from gpubox import safe_read

    try:
        fd = safe_read.open_dir(root, folder, shown=f"{folder}/")
    except GpuboxError:
        return False
    try:
        return stat.S_ISREG(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode)
    except OSError:
        return False
    finally:
        os.close(fd)


# ---- task apps (study 6.1) ----------------------------------------------------------------------------------------


def is_task_app(task: str) -> bool:
    """Whether init writes `task` a complete app on the runtime: a catalog task Ray serves with a default (not custom,
    which is the skeleton's own code)."""
    from gpubox.contracts import catalog

    spec = catalog.load().task(task)
    return spec is not None and task != "custom" and "ray" in spec.engines


def stub_module(task: str) -> str:
    """The runtime module (serve_runtime/stub_<name>.py) that holds the task's default load and predict."""
    from gpubox.contracts import catalog

    spec = catalog.load().task(task)
    stub = spec.ray["stub"] if spec else ""
    return f"stub_{STUB_MODULES.get(stub, stub)}"


def stub_of(task: str):
    """The task's stub module, imported from gpubox.serve_runtime."""
    return importlib.import_module(f"gpubox.serve_runtime.{stub_module(task)}")


def task_settings(task: str, deployment: str) -> dict:
    """The SETTINGS a task app's deployment.py holds: what its stub reads."""
    from gpubox.contracts import catalog

    cat = catalog.load()
    spec = cat.task(task)
    return {
        "task": task,
        "pipeline_task": spec.ray.get("pipeline_task", "") if spec else "",
        "deployment": deployment,
        "max_time_s": cat.contract(task, "ray", deployment=deployment).primary.limits.get("max_time_s", 55),
    }


def task_batches(task: str) -> bool:
    """Whether the task's default batches (its stub's BATCHABLE): plan turns GPUBOX_BATCH on only then."""
    if not is_task_app(task):
        return False
    module = stub_of(task)
    return task in getattr(module, "BATCHABLE", ())


def render_task_app(app_dir: Path, *, task: str, deployment: str, mask: str = "[MASK]", unfit: str = "") -> list[str]:
    """A complete Ray app for a catalog task (study 6.1): deployment.py from the task template, config.yaml, the
    runtime with its vendored schemas (runtime_wanted), an example per route under examples/, and README.md. No
    code/requirements.txt: the app needs nothing the image lacks, and a v 3 deployment is network-isolated unless
    gpubox.toml sets network = "open". `unfit` (why
    the task's default can't load this model) writes load and predict EDIT-marked instead, for the agent; plan refuses
    app-not-written until they are written. Files already there are kept, and every write is fsops' (R2, as
    render_app's). Returns the files it wrote under app/."""
    from gpubox import fsops  # lazy: fsops loads safe_read and escape
    from gpubox.contracts import catalog

    if not is_task_app(task):
        raise ValueError(f"{task!r} isn't a catalog task Ray serves with a default")
    cat = catalog.load()
    spec, contract = cat.tasks[task], cat.contract(task, "ray", deployment=deployment)
    module = stub_of(task)
    # The fallback for a stub with no predict_batch raises a call's own error instead of returning it as its item,
    # so it breaks predict_batch's contract (skills/gpubox-deploy/references/write-the-app.md). It holds only because
    # such a task isn't in its stub's BATCHABLE: plan keeps its GPUBOX_BATCH at 1 (task_batches), so each batch is one
    # call. Never copy it into a rewrite that batches; TASK_EDIT's predict_batch is the loop that keeps the contract.
    batch = (
        "return stub.predict_batch(model, calls, SETTINGS)"
        if hasattr(module, "predict_batch")
        else "return [predict(model, call) for call in calls]  # this task answers one call at a time"
    )
    text = resources.files("gpubox.templates").joinpath(TASK_TEMPLATE).read_text(encoding="utf-8")
    code = text.format(
        task=task,
        routes=", ".join(contract.paths()),
        stub=stub_module(task),
        settings=repr(task_settings(task, deployment)),
        # RT3-A: a generation task's calls wait in the replica, where their deadline counts the wait; Serve's queue
        # before it is the smallest Serve takes (1)
        max_ongoing=4 if spec.ray.get("generation") else 3,
        max_queued="1" if spec.ray.get("generation") else "MAX_ONGOING",
        batch=batch,
    )
    if unfit:
        start, end = code.index("def load(weights: str):"), code.index("@serve.deployment")
        code = code[:start] + TASK_EDIT.format(unfit=unfit) + "\n\n\n" + code[end:]
    config = resources.files("gpubox.templates").joinpath(SKELETON).joinpath("config.yaml").read_bytes()
    files = {f"app/{CODE}": code.encode("utf-8"), "app/config.yaml": config}
    for r in contract.routes:
        if r.example:
            files[f"examples/{r.example}"] = cat.filled(r.example, mask)
    from gpubox.serve_runtime.ingress import takes_media
    from gpubox.serve_runtime.validate import SchemaStore

    store = SchemaStore()
    media = any(takes_media(r, store) is not None for r in contract.routes)  # what the runtime refuses URLs on
    readme = resources.files("gpubox.templates").joinpath(README_TEMPLATE).read_text(encoding="utf-8")
    note = f"\n{MEDIA_NOTE}\n" if media else ""
    own = (
        f"`load` and `predict` in `app/deployment.py` are marked EDIT: {unfit}, so the task's default can't load this "
        "model; write them, and list in `requirements.txt` (beside `gpubox.toml`) only what they import that the image "
        "lacks: gpubox vendors it, so nothing installs at start (a v 2 app's `app/code/requirements.txt` still "
        "installs at start and keeps the network open; a v 3 deployment has no egress unless `gpubox.toml` sets "
        '`network = "open"`).'
        if unfit
        else "`app/deployment.py` holds the task's default `load` and `predict`, generic for every model of the task: "
        "they serve as they are, and they are where to make this model faster."
    )
    notes = f"\n{TASK_NOTES[task]}\n" if task in TASK_NOTES else ""
    start = START_UNFIT if unfit else START
    text = readme.format(task=task, start=start, routes=", ".join(contract.paths()), code=own, media=note, notes=notes)
    files["README.md"] = text.encode("utf-8")
    fsops.make_app_dir(app_dir)
    runtime = runtime_wanted(app_dir)
    made = set(with_runtime(app_dir, files, runtime))
    return [n for n in (CODE, "config.yaml") if f"app/{n}" in made] + ([RUNTIME_DIR] if runtime else [])


def skeleton_sha256() -> str:
    """The sha256 of the skeleton's deployment.py. init records it when it writes the file, and plan refuses
    `app-not-written` while app/deployment.py still has these bytes (its load() raises NotImplementedError)."""
    code = resources.files("gpubox.templates").joinpath(SKELETON).joinpath(CODE)
    return hashlib.sha256(code.read_bytes()).hexdigest()


WRITTEN = ("load", "predict")  # the skeleton's EDIT functions, in the order the agent writes them


def _body(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    """A function's statements without its docstring."""
    body = fn.body
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return body[1:]
    return body


def _is_not_implemented(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Raise):
        return False
    target = stmt.exc.func if isinstance(stmt.exc, ast.Call) else stmt.exc
    return isinstance(target, ast.Name) and target.id == "NotImplementedError"


def _still_raises(body: list[ast.stmt]) -> bool:
    """It ends in `raise NotImplementedError` and returns nothing before it (N7: an import or a `pass` in front of
    the skeleton's raise writes nothing)."""
    if not body or not _is_not_implemented(body[-1]):
        return False
    return not any(isinstance(n, ast.Return) for stmt in body for n in ast.walk(stmt))


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _referenced(tree: ast.Module, name: str) -> bool:
    """`name` is read anywhere: called, or passed as a value (a Thread target, to_thread, partial, an alias)."""
    return any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) for n in ast.walk(tree))


def _strings(tree: ast.Module) -> dict[str, str]:
    """Module-level `NAME = "text"` constants, such as DEFAULT_ROUTE."""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            out.update({t.id: n.value.value for t in n.targets if isinstance(t, ast.Name)})
    return out


def _key(node: ast.expr | None, strings: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return strings.get(node.id)
    return None


def _is_name(node: ast.expr, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _handler(node: ast.expr) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


HANDLERS = "HANDLERS"  # the skeleton's route path -> function(model, call), handed to Runtime.from_app


def _handlers(tree: ast.Module) -> dict[str, str | None] | None:
    """What HANDLERS maps each route to, as the module builds it at its top level: a dict literal (assigned or
    annotated), then `HANDLERS[route] = handler` and `HANDLERS.update({...})`; {} when there is none. None when it
    isn't built that way (the app's own routing, which the gate leaves alone)."""
    strings, handlers = _strings(tree), {}
    seen = False

    def merge(d: ast.Dict) -> None:
        for k, v in zip(d.keys, d.values, strict=True):
            key = _key(k, strings)
            if key is not None:
                handlers[key] = _handler(v)

    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(_is_name(t, HANDLERS) for t in targets):
                if not isinstance(n.value, ast.Dict):
                    return None
                handlers, seen = {}, True
                merge(n.value)
            for t in targets:
                if isinstance(t, ast.Subscript) and _is_name(t.value, HANDLERS) and seen:
                    key = _key(t.slice, strings)
                    if key is not None and n.value is not None:
                        handlers[key] = _handler(n.value)
        elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            f, args = n.value.func, n.value.args
            update = isinstance(f, ast.Attribute) and f.attr == "update" and _is_name(f.value, HANDLERS)
            if update and seen and args and isinstance(args[0], ast.Dict):
                merge(args[0])
    return handlers


def _keyword(tree: ast.Module, arg: str, name: str) -> bool:
    """`arg=name` as a keyword of a call anywhere in the module (the app hands `name` to Runtime.from_app)."""
    return any(
        isinstance(n, ast.Call) and any(k.arg == arg and _is_name(k.value, name) for k in n.keywords)
        for n in ast.walk(tree)
    )


def _passed(tree: ast.Module, name: str) -> bool:
    """`name=name` as a keyword of a call: the app hands the function to Runtime.from_app."""
    return _keyword(tree, name, name)


def _reaches_predict(tree: ast.Module, route: str) -> bool:
    """Whether the smoke's route reaches predict() (R25, route-aware): its HANDLERS entry is predict, or it has none
    and falls through to the predict the app hands the runtime. HANDLERS counts only when it is handed over too, and
    one built any other way than _handlers reads is the app's own routing."""
    handlers = _handlers(tree) if _keyword(tree, "handlers", HANDLERS) else {}
    if handlers is None:
        return False
    if route in handlers:
        return handlers[route] == "predict"
    return _passed(tree, "predict")


def unwritten(app_dir: Path, recorded: str | None, route: str | None = None, *, code_file: str = CODE) -> list[str]:
    """The skeleton functions app/<code_file> (deployment.py, or `[code] entrypoint`'s module) still has unwritten, in WRITTEN's order; [] when it's written. The
    init record is the gate: no record (an app from before it, or a deployment.py that was there before init) is never
    unwritten. The code is compared, not the bytes (I1), so whitespace, line endings, comments, docstrings and a
    formatter at any line length change nothing. A function is unwritten when its body is the skeleton's, or still
    ends in `raise NotImplementedError` with no `return` before it (N7). `load` then counts when the module refers to
    it at all, or hands it over (R25); `predict` when the smoke's `route` (None: /predict) reaches it: its HANDLERS
    entry is predict, or it has none and falls through to the predict the app hands Runtime.from_app (R25). A task
    app init wrote for a model the default can't load has the same EDIT-marked pair. A file that doesn't parse (or
    nests deeper than gpubox reads), or that safe reads refuse (a symlink, a second hard link, a FIFO: the bundle
    refuses it with its own error; or over the small cap, 1 MiB, since the project writes it and ast.parse takes about
    430 MB of memory per MiB: merge review I2), is left to the other checks."""
    if not recorded:
        return []
    data = _read_code(app_dir, code_file=code_file)
    if data is None:
        return []
    try:
        return _unwritten(ast.parse(data), route)
    except (SyntaxError, ValueError, RecursionError, MemoryError):  # the project writes it: no crash in gpubox
        return []


def _read_code(app_dir: Path, code_dir: str = "app", code_file: str = CODE) -> bytes | None:
    """<code_dir>/<code_file>'s bytes (app/deployment.py by default), read through safe reads (R6: the project writes
    it): walked no-follow from the app dir's trusted root (safe_read.split), opened O_NONBLOCK, a regular file with one link, at most
    safe_read.SMALL_CAP bytes (a bigger one is refused from its size, unread: I2). None when it isn't there or is
    refused."""
    from gpubox import safe_read  # lazy: kept off the template module's import
    from gpubox.errors import GpuboxError

    try:
        root, rel = safe_read.split(app_dir)
        return safe_read.read_file(
            root, rel / code_dir / code_file, shown=f"{code_dir}/{code_file}", cap=safe_read.SMALL_CAP
        )
    except GpuboxError:
        return None


def _unwritten(tree: ast.Module, route: str | None) -> list[str]:
    """unwritten's comparison, on the parsed app/deployment.py."""
    skeleton = _functions(ast.parse(resources.files("gpubox.templates").joinpath(SKELETON).joinpath(CODE).read_bytes()))
    mine, out = _functions(tree), []
    smoke_route = route or "/predict"
    for name in WRITTEN:
        fn = mine.get(name)
        if fn is None:
            continue
        body = _body(fn)
        same = [ast.dump(s) for s in body] == [ast.dump(s) for s in _body(skeleton[name])]
        if not (same or _still_raises(body)):
            continue
        if name == "load":
            reached = _referenced(tree, "load") or _passed(tree, "load")
        else:
            reached = _reaches_predict(tree, smoke_route)
        if reached:
            out.append(name)
    return out

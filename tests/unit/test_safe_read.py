"""gpubox.safe_read on every read of the project (P6 salvage R6; R165, R68): the bundle, gpubox.toml and
playground.json are read with no-follow dir_fd walks from the realpath of the app dir's parent, the bundle stays byte
for byte M1a's, a parse error names a line and never content, and nothing from the project is imported or run (rule
6, R172). Every test here runs with its own HOME (gpubox_home)."""

import dataclasses
import fnmatch
import gzip
import hashlib
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

import pytest
from typer.testing import CliRunner

from gpubox import cli, config, safe_read, state, terminal
from gpubox.cli.base import Globals, _app_dir
from gpubox.cli.lifecycle import _existing_app
from gpubox.config import APP_FILE, AppConfig, TargetName, UserConfig, write_app
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ship import bundle
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.templates.playground import read_playground
from gpubox.templates.render import render_app
from tests.harness.helpers import DEEP_JSON_RAISES, deployed
from tests.unit.test_sagemaker_preflight import hero_detection

DEP = "gliner2-base-v1-3fa9c2"
CANARY = "CANARY-7d2e-from-outside-the-project"
MODEL = "fastino/gliner2-base-v1"


def m1a_build(root: Path) -> str:
    """The M1a bundle algorithm (ship/bundle.py before P6), verbatim, as the byte-for-byte reference."""
    excl_f = (".env*", "*.pem", "*.key", "*credentials*", "id_*", "*.pyc")
    excl_d = (".aws", ".git", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints")
    files = [
        p
        for p in sorted(root.rglob("*"))
        if not any(part in excl_d for part in p.relative_to(root).parts)
        and not any(fnmatch.fnmatch(p.name, pat) for pat in excl_f)
        and p.is_file()
    ]
    buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for p in files:
            rel, data = p.relative_to(root).as_posix(), p.read_bytes()
            info = tarfile.TarInfo(rel)
            info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0, 0, "", ""
            info.mode = 0o755 if p.stat().st_mode & 0o111 else 0o644
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(buf.getvalue()).hexdigest()


def hero(tmp_path, name="hero") -> tuple[Path, AppConfig]:
    app_dir = tmp_path / name
    app_dir.mkdir(parents=True)
    cfg = AppConfig(DEP, "hero", MODEL, "main", "gliner2", TargetName.SAGEMAKER)
    write_app(app_dir / APP_FILE, cfg)
    render_app(app_dir)
    return app_dir, cfg


def canary_dir(tmp_path) -> Path:
    d = tmp_path / "canary"
    d.mkdir()
    (d / "deployment.py").write_text(CANARY)
    (d / APP_FILE).write_text(CANARY)
    (d / "playground.json").write_text(json.dumps({"template": "gliner2", "x": CANARY}))
    return d


def linked_parent(tmp_path) -> tuple[Path, Path]:
    """proj/apps is a link to a real app dir's parent outside the project."""
    proj = (tmp_path / "proj").resolve()
    real_apps = tmp_path / "elsewhere"
    hero(real_apps, "hero")
    proj.mkdir()
    (proj / "apps").symlink_to(real_apps)
    return proj, real_apps


def test_the_bundle_is_byte_for_byte_m1a(gpubox_home, tmp_path):
    app_dir, _ = hero(tmp_path)
    (app_dir / "app" / "run.sh").write_text("#!/bin/sh\n")
    (app_dir / "app" / "run.sh").chmod(0o755)
    (app_dir / "app" / ".env").write_text("SECRET=1\n")  # excluded, as in M1a
    (app_dir / "app" / "pkg").mkdir()
    (app_dir / "app" / "pkg" / "a.py").write_text("a = 1\n")
    (app_dir / "app" / ".env.d").mkdir()  # a directory named like a file pattern: M1a walks it, and so must P6
    (app_dir / "app" / ".env.d" / "x.py").write_text("x = 1\n")
    (app_dir / "app" / "id_rsa").write_text("y = 1\n")  # excluded by id_rsa* (M1a: id_*), and listed
    (app_dir / "app" / ".git").mkdir()
    (app_dir / "app" / ".git" / "HEAD").write_text("ref\n")  # build junk: excluded, never listed
    got = bundle.build(app_dir / "app")
    assert got.sha256 == m1a_build(app_dir / "app")
    assert ".env.d/x.py" in got.files
    assert {(x["path"], x["pattern"]) for x in got.excluded} == {("app/.env", ".env*"), ("app/id_rsa", "id_rsa*")}


def test_build_files_packs_what_it_is_given_in_that_order(gpubox_home, tmp_path):
    app_dir, _ = hero(tmp_path)
    whole = bundle.build(app_dir / "app")
    files = [safe_read.File(rel, (app_dir / "app" / rel).read_bytes(), executable=False) for rel in whole.files]
    again = bundle.build_files(files, excluded=[{"path": "app/x", "pattern": "id_*"}])
    assert (again.data, again.files, again.excluded) == (
        whole.data,
        whole.files,
        ({"path": "app/x", "pattern": "id_*"},),
    )


def test_an_app_with_nothing_to_bundle_is_no_app(gpubox_home, tmp_path):
    app_dir, _ = hero(tmp_path)
    shutil.rmtree(app_dir / "app")
    (app_dir / "app" / ".git").mkdir(parents=True)
    (app_dir / "app" / ".env").write_text("A=1\n")
    with pytest.raises(GpuboxError) as e:
        bundle.build(app_dir / "app")
    assert e.value.code == "no-app" and "holds no files" in e.value.cause


def test_build_files_keeps_the_packed_cap():
    """M1a's 50 MiB cap on the packed bundle, now on build_files (the walk's own cap is on raw bytes). It is tested
    lowered, through max_bytes (whose default is MAX_BYTES): 4 KiB of incompressible bytes, never megabytes scanned
    and packed (the merge-2 review's nit d)."""
    from tests.unit.test_main_paths import incompressible

    with pytest.raises(GpuboxError) as e:
        bundle.build_files([safe_read.File("w.bin", incompressible(4096), executable=False)], max_bytes=1024)
    assert e.value.code == "bundle-too-large" and "(the cap is 1024)" in e.value.cause
    assert inspect.signature(bundle.build_files).parameters["max_bytes"].default == bundle.MAX_BYTES


def test_excluded_names_are_escaped_for_display(gpubox_home, tmp_path):
    """Task 2 concern 4: what the walk skips is never opened nor name-checked (only what it includes is), so a
    project-written name in the plan's excluded list goes through escape.shown: no control or look-alike character
    reaches the terminal or the consent page."""
    app_dir, _ = hero(tmp_path)
    (app_dir / "app" / (".env" + chr(0x1B) + "[2J")).write_text("A=1\n")
    (app_dir / "app" / ("id_rsa" + chr(0x0430))).write_text("x = 1\n")  # a Cyrillic a: printable, not ASCII
    (app_dir / "app" / ("caf" + chr(0xE9)) / ".aws").mkdir(parents=True)  # a walked folder's name is printable only
    got = bundle.build(app_dir / "app")
    assert {x["path"] for x in got.excluded} == {
        "app/.env\\u{001B}[2J",
        "app/id_rsa\\u{0430}",
        "app/caf\\u{00E9}/.aws/",
    }


def test_a_symlinked_gpubox_toml_and_playground_json_are_refused(gpubox_home, tmp_path):
    app_dir, _ = hero(tmp_path)
    c = canary_dir(tmp_path)
    (app_dir / APP_FILE).unlink()
    (app_dir / APP_FILE).symlink_to(c / APP_FILE)
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / APP_FILE)
    assert e.value.code == "bundle-symlink" and CANARY not in str(e.value.to_dict())
    with pytest.raises(GpuboxError) as e:
        state.resolve_deployment(None, app_dir, gated=True)  # finding the deployment reads it the same way
    assert e.value.code == "bundle-symlink"
    (app_dir / "playground.json").symlink_to(c / "playground.json")
    with pytest.raises(GpuboxError) as e:
        read_playground(app_dir)
    assert e.value.code == "bundle-symlink" and CANARY not in str(e.value.to_dict())


def test_a_dangling_gpubox_toml_link_is_refused_not_missing(gpubox_home, tmp_path):
    """A link to nothing isn't a missing file: init would write through it, to wherever the project pointed it."""
    app_dir, _ = hero(tmp_path)
    (app_dir / APP_FILE).unlink()
    (app_dir / APP_FILE).symlink_to(tmp_path / "nothing-here")
    for read in (
        lambda: config.load_app_if_present(app_dir / APP_FILE),
        lambda: state.resolve_deployment(None, app_dir, gated=True),
    ):
        with pytest.raises(GpuboxError) as e:
            read()
        assert e.value.code == "bundle-symlink"
    r = CliRunner().invoke(
        cli.app, ["init", "--blank", "--dir", str(app_dir), "--json"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "bundle-symlink", r.stdout
    assert not (tmp_path / "nothing-here").exists()


def test_a_missing_playground_json_is_none(gpubox_home, tmp_path):
    """Merge with main: there is no template's view to fall back on (init writes none: every model gets the generic
    app); a missing file, app dir or none at all reads as None, and the invoke defaults are the generic ones."""
    app_dir, _ = hero(tmp_path)
    assert read_playground(app_dir) is None
    assert read_playground(tmp_path / "gone") is None
    assert read_playground(None) is None


def test_an_apps_own_playground_json_is_read_as_it_is(gpubox_home, tmp_path):
    """The app's own view, through the safe read, whatever provenance `template` it names (merge with main: nothing
    reads it for behaviour); anything but a JSON object is bad-config."""
    app_dir, _ = hero(tmp_path)
    mine = {"v": 1, "template": "gliner2", "route": "/mine"}
    (app_dir / "playground.json").write_text(json.dumps(mine))
    assert read_playground(app_dir) == mine
    (app_dir / "playground.json").write_text(json.dumps({**mine, "template": "other"}))
    assert read_playground(app_dir) == {**mine, "template": "other"}
    (app_dir / "playground.json").write_text("[1]")
    with pytest.raises(GpuboxError) as e:
        read_playground(app_dir)
    assert e.value.code == "bad-config" and "not a JSON object" in e.value.cause


def test_a_parse_error_names_a_line_never_the_content(gpubox_home, tmp_path):
    app_dir, _ = hero(tmp_path)
    (app_dir / APP_FILE).write_text(f'v = 1\ndeployment = "{CANARY}\n')  # an unterminated string
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / APP_FILE)
    assert e.value.code == "bad-config" and "line" in e.value.cause and CANARY not in e.value.cause
    (app_dir / APP_FILE).write_text(f"v = 1\n[{CANARY}]\n[{CANARY}]\n")  # tomllib's own message quotes the key
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / APP_FILE)
    assert e.value.code == "bad-config" and "at line 3" in e.value.cause and CANARY not in e.value.cause
    (app_dir / "playground.json").write_text("{" + CANARY)
    with pytest.raises(GpuboxError) as e:
        read_playground(app_dir)
    assert "line" in e.value.cause and CANARY not in e.value.cause


@pytest.mark.skipif(not DEEP_JSON_RAISES, reason="this build parses 100k levels: no RecursionError to report")
def test_nesting_alone_is_bad_config_not_a_crash(gpubox_home, tmp_path):
    """Both parsers recurse: a project-written file nested deep enough, well under the 1 MiB cap, raises
    RecursionError, which gpubox reports as bad-config instead of an internal error. The brackets close, so depth
    is the only fault in the file."""
    app_dir, _ = hero(tmp_path)
    (app_dir / APP_FILE).write_text("v = " + "[" * 100_000 + "]" * 100_000)
    (app_dir / "playground.json").write_text("[" * 100_000 + "]" * 100_000)
    for read in (lambda: config.load_app(app_dir / APP_FILE), lambda: read_playground(app_dir)):
        with pytest.raises(GpuboxError) as e:
            read()
        assert e.value.code == "bad-config" and "deeper" in e.value.cause


def test_a_gpubox_toml_that_is_not_utf8_is_bad_config(gpubox_home, tmp_path):
    app_dir, _ = hero(tmp_path)
    (app_dir / APP_FILE).write_bytes(b'v = 1\ndeployment = "\xff"\n')
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / APP_FILE)
    assert e.value.code == "bad-config" and "UTF-8" in e.value.cause


@pytest.mark.parametrize(("key", "value"), [("deployment", DEP), ("model", MODEL), ("instance_type", "ml.g5.xlarge")])
def test_an_echoed_value_is_escaped(gpubox_home, tmp_path, key, value):
    """gpubox.toml is project-written: a value its error repeats goes through escape.shown, so a look-alike (printable,
    which repr leaves as it is) shows as its code point."""
    app_dir, cfg = hero(tmp_path)
    (app_dir / APP_FILE).unlink()  # write_app only creates (R2)
    write_app(app_dir / APP_FILE, dataclasses.replace(cfg, **{key: value.replace("a", chr(0x0430), 1)}))
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / APP_FILE)
    assert e.value.code == "bad-config" and "\\u{0430}" in e.value.cause and chr(0x0430) not in e.value.cause
    assert "'" + value.replace("a", "\\u{0430}", 1) + "'" in e.value.cause  # one backslash: shown's, not repr's too


def test_unknown_keys_and_the_path_are_shown_escaped(gpubox_home, tmp_path):
    """M2: an unknown key with a Cyrillic o reads as `deployment` unless escaped; so does a look-alike in the path
    (a walked folder's name is refused for controls, not for printable look-alikes)."""
    app_dir, _ = hero(tmp_path, "caf" + chr(0xE9))
    toml = app_dir / APP_FILE
    toml.write_text(toml.read_text() + '"depl' + chr(0x043E) + 'yment" = "x"\n')
    with pytest.raises(GpuboxError) as e:
        config.load_app(toml)
    assert e.value.code == "bad-config" and "depl\\u{043E}yment" in e.value.cause, e.value.cause
    assert "caf\\u{00E9}" in e.value.cause and "caf\\u{00E9}" in e.value.fix
    assert chr(0x043E) not in e.value.cause and chr(0xE9) not in e.value.cause + e.value.fix
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / "gone" / APP_FILE)
    assert "caf\\u{00E9}" in e.value.cause and chr(0xE9) not in e.value.cause


def test_load_app_if_present_and_the_bytes_it_parses(gpubox_home, tmp_path):
    app_dir, cfg = hero(tmp_path)
    assert config.load_app_if_present(tmp_path / "gone" / APP_FILE) is None
    assert config.read_app_bytes(tmp_path / "gone" / APP_FILE) is None
    data = config.read_app_bytes(app_dir / APP_FILE)
    assert data is not None and data == (app_dir / APP_FILE).read_bytes()
    assert config.load_app_bytes(data, app_dir / APP_FILE) == cfg == config.load_app_if_present(app_dir / APP_FILE)
    with pytest.raises(GpuboxError) as e:
        config.load_app(tmp_path / "gone" / APP_FILE)
    assert e.value.code == "bad-config" and "not found" in e.value.cause


def test_a_link_above_the_app_dir_is_walked_from_its_real_path(gpubox_home, tmp_path):
    """R6: the trusted root is the realpath of the app dir's parent, so a link above the app dir (proj/apps here, or
    the person's own /home -> /local/home) is followed once, there; the app dir and everything below it are opened
    with no link followed."""
    proj, real_apps = linked_parent(tmp_path)
    assert bundle.build(proj / "apps" / "hero" / "app").sha256 == m1a_build(real_apps / "hero" / "app")
    assert config.load_app(proj / "apps" / "hero" / APP_FILE).deployment == DEP
    assert safe_read.split(proj / "apps" / "hero") == (Path(os.path.realpath(real_apps)), PurePosixPath("hero"))


def test_a_symlinked_app_never_reaches_the_bundle_or_the_events(gpubox_home, tmp_path):
    """N1 through the plan path: the refusal is the plan's one failed event, and neither it nor the bundle holds
    the canary."""
    app_dir, cfg = hero(tmp_path)
    shutil.rmtree(app_dir / "app")
    (app_dir / "app").symlink_to(canary_dir(tmp_path), target_is_directory=True)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    ctx = PlanContext("deploy", cfg, UserConfig(), "us-east-1", hero_detection(), app_dir=app_dir)
    with pytest.raises(GpuboxError) as e:
        try:
            SageMakerTarget().plan(ctx)
        except GpuboxError as err:
            terminal.end_failed(em, "plan", err, {"command": "deploy"})
            raise
    assert e.value.code == "bundle-symlink"
    text = state.events_path(DEP).read_text()
    assert CANARY not in text and read_events(state.events_path(DEP))[-1]["status"] == "failed"


def test_init_resolves_the_dir_it_is_given_once(gpubox_home, tmp_path):
    """R6: the CLI resolves --dir first, so a --dir the person names through a link is the folder it points at, and
    that real path is what the index records and every later read walks from. A link inside it is another matter: the
    walk below the app dir follows none (test_fsops)."""
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    elsewhere = (tmp_path / "elsewhere").resolve()
    elsewhere.mkdir()
    (proj / "hero").symlink_to(elsewhere, target_is_directory=True)
    r = CliRunner().invoke(
        cli.app, ["init", "--blank", "--dir", str(proj / "hero"), "--json"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 0, r.stdout
    assert json.loads(r.stdout)["app_dir"] == str(elsewhere) and (elsewhere / APP_FILE).is_file()
    (dep,) = state.load_index()["deployments"]
    assert (state.get_deployment(dep) or {}).get("app_dir") == str(elsewhere)


def test_init_records_the_app_dir_by_its_real_path(gpubox_home, tmp_path):
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    r = CliRunner().invoke(
        cli.app, ["init", "--blank", "--dir", str(proj / "x" / ".." / "hero"), "--json"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 0, r.stdout
    assert json.loads(r.stdout)["app_dir"] == str(proj / "hero") and (proj / "hero" / APP_FILE).is_file()


def test_deploy_of_a_model_id_resolves_the_app_dir_once(gpubox_home, tmp_path):
    """`deploy <model-id>` re-run reuses the app dir init wrote, found as --dir is (R6: resolved once, here)."""
    real, _ = hero(tmp_path, "real")
    link = tmp_path / "fastino--gliner2-base-v1"
    link.symlink_to(real, target_is_directory=True)
    assert _existing_app(Globals(dir=link), MODEL) == Path(os.path.realpath(real))
    assert _existing_app(Globals(dir=real), MODEL) == Path(os.path.realpath(real))
    assert _existing_app(Globals(dir=real), "other/model") is None
    assert _existing_app(Globals(dir=tmp_path / "gone"), MODEL) is None


def test_the_indexed_app_dir_is_compared_by_real_path(gpubox_home, tmp_path):
    """M3, as main has it: the plan's app-dir check compares real paths, so a path that resolves to the indexed app
    dir is that app dir, and any other is a copy (app-dir-moved). A loop swapped in for the app dir compares as
    itself, and the bundle then refuses it."""
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    app_dir, _ = hero(proj)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    (proj / "copy").symlink_to(app_dir, target_is_directory=True)
    assert state.indexed_app_dir(DEP, proj / "copy") == app_dir
    assert state.indexed_app_dir(DEP, proj / "x" / ".." / "hero") == app_dir == state.indexed_app_dir(DEP)
    with pytest.raises(GpuboxError) as e:
        state.indexed_app_dir("other-0a1b2c", proj / "hero")  # nothing indexed: no app dir to compare with
    assert e.value.code == "bad-config"
    (proj / "other").mkdir()
    with pytest.raises(GpuboxError) as e:
        state.indexed_app_dir(DEP, proj / "other")
    assert e.value.code == "app-dir-moved"
    shutil.rmtree(app_dir)
    app_dir.symlink_to(app_dir.name)  # proj/hero -> hero: a loop
    (proj / "loop").symlink_to("loop")
    if sys.version_info >= (3, 13):  # resolve() returns a loop as it is
        assert state.indexed_app_dir(DEP, app_dir) == app_dir
        with pytest.raises(GpuboxError) as e:
            state.indexed_app_dir(DEP, proj / "loop")
        assert e.value.code == "app-dir-moved"
    else:  # pragma: no cover  3.10-3.12: resolve() raises RuntimeError on a loop, classified (review S3)
        for loop in (app_dir, proj / "loop"):
            with pytest.raises(GpuboxError) as e:
                state.indexed_app_dir(DEP, loop)
            assert e.value.code == "bundle-symlink" and "symlink loop" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        bundle.build(app_dir / "app")
    assert e.value.code == "bundle-symlink" and "real path" in e.value.fix


def test_a_path_that_can_t_be_resolved_is_classified_never_an_internal_error(gpubox_home, tmp_path, monkeypatch):
    """Review S3: _app_dir and indexed_app_dir resolve the path the person typed. A relative one can't be resolved in
    a working folder that was removed under the shell (os.getcwd raises FileNotFoundError), and on Python 3.10-3.12 a
    symlink loop raises RuntimeError: each is a classified error naming the path, never an internal error."""
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path / "app")})
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    for call in (lambda: _app_dir(Path("hero")), lambda: state.indexed_app_dir(DEP, Path("hero"))):
        with pytest.raises(GpuboxError) as e:
            call()
        assert (e.value.cls, e.value.code) == ("preflight", "bad-app-dir"), e.value
        assert e.value.cause == "the folder 'hero' can't be resolved: No such file or directory", e.value.cause
        assert e.value.fix == "run gpubox from a folder that exists, or pass --dir as an absolute path"


def test_what_stops_the_bundle_at_the_app_dir_says_what_it_is(gpubox_home, tmp_path):
    """M7: a linked app dir gets the directory fix; app/ as a link is named a link; app/ as a file is no app (as in
    M1a) and says it is a file; a linked gpubox.toml keeps the file fix."""
    real, _ = hero(tmp_path, "real")
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)
    with pytest.raises(GpuboxError) as e:
        bundle.build(tmp_path / "linked" / "app")
    assert e.value.code == "bundle-symlink" and "real path" in e.value.fix
    shutil.rmtree(real / "app")
    (real / "app").symlink_to(canary_dir(tmp_path), target_is_directory=True)
    with pytest.raises(GpuboxError) as e:
        bundle.build(real / "app")
    assert e.value.code == "bundle-symlink" and e.value.cause == "app/ is a symlink" and "folder" in e.value.fix
    (real / "app").unlink()
    (real / "app").write_text("x = 1\n")
    with pytest.raises(GpuboxError) as e:
        bundle.build(real / "app")
    assert e.value.code == "no-app" and e.value.cause.endswith("app is a file, not a folder")
    (real / "app").unlink()
    os.mkfifo(real / "app")
    with pytest.raises(GpuboxError) as e:
        bundle.build(real / "app")
    assert e.value.code == "no-app" and e.value.cause.endswith("app isn't a folder")
    (real / "app").unlink()
    with pytest.raises(GpuboxError) as e:
        bundle.build(real / "app")
    assert e.value.code == "no-app" and e.value.cause.endswith("app is missing")
    with pytest.raises(GpuboxError) as e:
        bundle.build(tmp_path / "gone" / "app")  # no app dir at all
    assert e.value.code == "no-app" and e.value.cause.endswith("app is missing")
    (real / APP_FILE).rename(tmp_path / "moved.toml")
    (real / APP_FILE).symlink_to(tmp_path / "moved.toml")
    with pytest.raises(GpuboxError) as e:
        config.load_app(real / APP_FILE)
    assert e.value.code == "bundle-symlink" and e.value.fix == safe_read.SYMLINK_FIX


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="counting open fds needs Linux's /proc/self/fd")
def test_no_app_dir_read_leaks_a_file_descriptor(gpubox_home, tmp_path):
    def ours() -> set[str]:
        return {e.name for e in Path("/proc/self/fd").iterdir() if os.path.realpath(e).startswith(str(tmp_path))}

    app_dir, _ = hero(tmp_path)
    before = ours()
    bundle.build(app_dir / "app")
    config.load_app(app_dir / APP_FILE)
    read_playground(app_dir)
    (app_dir / "playground.json").symlink_to(app_dir / APP_FILE)
    shutil.rmtree(app_dir / "app")
    (app_dir / "app").write_text("x")
    for refused in (lambda: bundle.build(app_dir / "app"), lambda: read_playground(app_dir)):
        with pytest.raises(GpuboxError):
            refused()
    assert ours() == before


def test_nothing_from_the_project_is_imported_or_run(gpubox_home, tmp_path):
    """Rule 6 (R172): planted sitecustomize, usercustomize, conftest, a shadow gpubox package and app/__init__.py
    never run while the gpubox CLI reads, plans down and builds the bundle in the project."""
    exe = Path(sys.executable).with_name("gpubox")
    if not exe.exists():
        pytest.skip("the gpubox console script isn't installed in this venv (uv sync installs it)")
    app_dir, _ = hero(tmp_path / "proj")
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app_dir)})
    deployed(DEP)
    ran = tmp_path / "ran"
    plant = f"open({str(ran)!r}, 'a').write(__name__)\n"
    for place in (app_dir.parent, app_dir):
        for name in ("sitecustomize.py", "usercustomize.py", "conftest.py"):
            (place / name).write_text(plant)
    (app_dir / "gpubox").mkdir()
    (app_dir / "gpubox" / "__init__.py").write_text(plant)
    (app_dir / "app" / "__init__.py").write_text(plant)
    env = {**os.environ, "HOME": str(gpubox_home)}
    for args in (
        ["down", "--plan", "--dir", str(app_dir), "--json"],
        ["ls", "--json"],
        ["events", "--dir", str(app_dir)],
    ):
        r = subprocess.run([str(exe), *args], cwd=app_dir, env=env, capture_output=True, timeout=60, check=False)
        assert r.returncode == 0, (args, r.stderr.decode())
    bundle.build(app_dir / "app")
    config.load_app(app_dir / APP_FILE)
    assert not ran.exists(), ran.read_text()

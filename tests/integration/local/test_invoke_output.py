"""Merge re-review R1, on main: `gpubox invoke --output <path>` writes the reply (the deployed app's bytes: the
project's code) only through a safe create. It follows no symlink at the file or at its folder, and none inside a
project (an app dir gpubox's index records, which can be someone else's clone); it never blocks on a FIFO; an existing
file stays unless --force, which replaces it with a rename (a link or anything but a regular file is refused even
then); gpubox's own folder takes no reply. Each refusal comes before the AWS call, so offline a path that passes
reaches the AWS session (no-credentials) and one that doesn't stops on its own code. Real symlinks, FIFOs, hard links
and folders; nothing here reaches AWS."""

import json
import os
import shutil
import subprocess
import sys
import time

import pytest
from typer.testing import CliRunner

from gpubox import state, targets
from gpubox.cli import app
from tests.harness.helpers import APP_PNG as PNG, deployed
from tests.integration.local.test_consent_tty import REPO

CHILD = [sys.executable, "-m", "tests.integration.local.sinks_child"]
VICTIM = b"the person's own file\n"


@pytest.fixture
def offline(gpubox_home):
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    return gpubox_home


@pytest.fixture
def dep(offline, tmp_path):
    r = CliRunner().invoke(
        app, ["init", "--blank", "--dir", str(tmp_path / "app"), "--json"], env={"HOME": str(offline)}
    )
    assert r.exit_code == 0, r.stderr
    d = json.loads(r.stdout)["deployment"]
    deployed(d)
    return d


def _invoke(home, dep, out, *extra):
    argv = ["invoke", "-d", dep, "--data", "{}", "--output", str(out), "--json", *extra]
    r = CliRunner().invoke(app, argv, env={"HOME": str(home)})
    return r.exit_code, json.loads(r.stdout)["error"]


def _victims(tmp_path):
    """What a project's planted link would aim at: a file of the person's, and a folder of theirs."""
    victim, vdir = tmp_path / "victim.txt", tmp_path / "victim-dir"
    victim.write_bytes(VICTIM)
    vdir.mkdir()
    return victim, vdir


def _project(tmp_path):
    """Another project gpubox's index records (a clone the person init'd): its links are the project's, never followed."""
    proj = tmp_path / "proj"
    proj.mkdir()
    state.put_deployment("proj-0a1b2c", {"target": "sagemaker", "state": "initialized", "app_dir": str(proj)})
    return proj


def test_invoke_output_refuses_a_link_at_the_file_or_its_folder_before_the_call(offline, dep, tmp_path):
    """A symlink at the output file (to the person's file, or dangling) and a symlinked folder (in a project, and
    outside every project) are refused, --force or not, before any AWS call; the victim is untouched and nothing is
    made where a link points."""
    victim, vdir = _victims(tmp_path)
    leaf = tmp_path / "reply.png"
    leaf.symlink_to(victim)
    dangling = tmp_path / "dangling.png"
    dangling.symlink_to(vdir / "made.png")
    proj = _project(tmp_path)
    (proj / "out").symlink_to(vdir)
    (proj / "sub").mkdir()
    (tmp_path / "out").symlink_to(vdir)
    (tmp_path / "proj-link").symlink_to(proj)
    for path, extra, code in [
        (leaf, (), "not-regular-file"),
        (leaf, ("--force",), "not-regular-file"),
        (dangling, (), "not-regular-file"),
        (dangling, ("--force",), "not-regular-file"),
        (proj / "out" / "reply.png", (), "bundle-symlink"),  # a link planted in the project
        (proj / "out" / "reply.png", ("--force",), "bundle-symlink"),
        (tmp_path / "out" / "reply.png", (), "bundle-symlink"),  # the output's own folder, outside every project
        (tmp_path / "proj-link" / "sub" / "reply.png", (), "bundle-symlink"),  # a project, reached through a link
    ]:
        exit_code, err = _invoke(offline, dep, path, *extra)
        assert (exit_code, err["class"], err["code"]) == (10, "preflight", code), (path, extra, err)
    assert victim.read_bytes() == VICTIM and list(vdir.iterdir()) == []


def test_invoke_output_never_opens_a_fifo(offline, dep, tmp_path):
    """A FIFO at the output path is refused at once, --force or not: gpubox never opens it (an open for writing
    blocks until something reads it). The same when the FIFO is planted after the check, at the write: the reply
    path (sinks_child's reply-output, through _print_reply) ends fast with the same refusal."""
    fifo = tmp_path / "reply.png"
    os.mkfifo(fifo)
    for extra in ((), ("--force",)):
        exit_code, err = _invoke(offline, dep, fifo, *extra)
        assert (exit_code, err["code"]) == (10, "not-regular-file"), err
        assert "FIFO" in err["cause"] and str(fifo) in err["cause"], err
    env = {**os.environ, "HOME": str(offline)}
    for case in ("reply-output", "reply-output-force"):
        t0 = time.monotonic()
        p = subprocess.run([*CHILD, case, str(fifo)], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
        assert p.returncode == 10 and b"not-regular-file" in p.stderr, (case, p.stderr)
        assert time.monotonic() - t0 < 30, case


def test_invoke_output_keeps_an_existing_file_unless_force(offline, dep, tmp_path):
    """An existing file is refused with how to go on (a new name, or --force); with --force the path passes every
    local check and the call goes on (offline, to the AWS session). Nothing is written before a reply."""
    existing = tmp_path / "reply.png"
    existing.write_bytes(VICTIM)
    exit_code, err = _invoke(offline, dep, existing)
    assert (exit_code, err["code"]) == (10, "file-exists") and "--force" in err["fix"], err
    for path, extra in [(existing, ("--force",)), (tmp_path / "new.png", ())]:
        exit_code, err = _invoke(offline, dep, path, *extra)
        assert (exit_code, err["code"]) == (10, "no-credentials"), (path, err)
    assert existing.read_bytes() == VICTIM and not (tmp_path / "new.png").exists()
    r = CliRunner().invoke(app, ["invoke", "-d", dep, "--data", "{}", "--force"], env={"HOME": str(offline)})
    assert r.exit_code == 2 and "--output" in r.stderr, r.stderr  # --force names no file of its own


def test_invoke_output_refuses_a_missing_folder_and_gpubox_s_own(offline, dep, tmp_path):
    """A folder that isn't there, or that can't be opened, is a preflight error with its fix, never an internal one.
    gpubox's own folder (~/.gpubox: its records) takes no reply."""
    exit_code, err = _invoke(offline, dep, tmp_path / "nope" / "reply.png")
    assert (exit_code, err["code"]) == (10, "missing") and "nope" in err["cause"], err
    shut = tmp_path / "shut"
    shut.mkdir(mode=0o000)
    try:
        exit_code, err = _invoke(offline, dep, shut / "reply.png")
    finally:
        shut.chmod(0o700)
    assert (exit_code, err["code"]) == (10, "permission-denied"), err
    for path in (offline / ".gpubox" / "reply.png", offline / ".gpubox" / "deployments" / "x" / "home" / "r.png"):
        exit_code, err = _invoke(offline, dep, path)
        assert (exit_code, err["code"]) == (10, "gpubox-folder"), (path, err)
    assert not (offline / ".gpubox" / "reply.png").exists()


# ---- the write itself, after the check: what can change in between ----------------------------------------------


def test_the_write_refuses_a_link_or_fifo_planted_after_the_check(gpubox_home, tmp_path):
    """open_output checks the path when invoke starts; the reply comes seconds later. A link or a FIFO planted at the
    file in between is refused at the write, --force or not, and the victim is untouched (O_EXCL never opens an
    existing entry; --force's rename replaces a name and never writes through it)."""
    from gpubox.errors import GpuboxError
    from gpubox.invoke.output import open_output

    victim, _ = _victims(tmp_path)
    for force in (False, True):
        for plant in ("link", "fifo", "file"):
            d = tmp_path / f"{plant}-{force}"
            d.mkdir()
            out = open_output(d / "reply.png", force=force)
            try:
                if plant == "link":
                    (d / "reply.png").symlink_to(victim)
                elif plant == "fifo":
                    os.mkfifo(d / "reply.png")
                else:
                    (d / "reply.png").write_bytes(VICTIM)
                if plant == "file" and force:
                    out.write(PNG)  # a regular file under --force: replaced, as asked
                    assert (d / "reply.png").read_bytes() == PNG
                    continue
                with pytest.raises(GpuboxError) as e:
                    out.write(PNG)
                want = "file-exists" if plant == "file" else "not-regular-file"
                assert e.value.code == want, (plant, force, e.value.to_dict())
            finally:
                out.close()
            assert sorted(p.name for p in d.iterdir()) == ["reply.png"], (plant, force)  # no temp file left
    assert victim.read_bytes() == VICTIM


def test_the_write_lands_in_the_folder_that_was_checked(gpubox_home, tmp_path):
    """The folder is held open from the check: a folder swapped for a link to the person's folder in between gets
    nothing; the reply lands in the folder that was checked, under its new name."""
    from gpubox.invoke.output import open_output

    _, vdir = _victims(tmp_path)
    d = tmp_path / "out"
    d.mkdir()
    out = open_output(d / "reply.png", force=False)
    try:
        d.rename(tmp_path / "out.moved")
        d.symlink_to(vdir)
        out.write(PNG)
    finally:
        out.close()
    assert list(vdir.iterdir()) == [] and (tmp_path / "out.moved" / "reply.png").read_bytes() == PNG


def test_force_replaces_a_file_atomically_and_privately(gpubox_home, tmp_path):
    """--force writes a temp file in the checked folder, then renames it over the old one: a hard link to the old
    file keeps the old bytes (nothing is written through a name), and the reply is the person's alone (0600)."""
    from gpubox.invoke.output import open_output

    d = tmp_path / "w"
    d.mkdir()
    old = d / "reply.png"
    old.write_bytes(VICTIM)
    os.link(old, d / "hard-link")
    before = old.stat().st_ino
    out = open_output(old, force=True)
    try:
        out.write(PNG)
    finally:
        out.close()
    assert old.read_bytes() == PNG and old.stat().st_ino != before and old.stat().st_mode & 0o777 == 0o600
    assert (d / "hard-link").read_bytes() == VICTIM
    assert sorted(p.name for p in d.iterdir()) == ["hard-link", "reply.png"]  # no temp file left


def test_the_write_says_why_it_failed(gpubox_home, tmp_path):
    """A folder the person can't write is permission-denied (a write's, not a read's); a folder removed after the
    check is write-failed, naming the file. Neither is an internal error."""
    from gpubox.errors import GpuboxError
    from gpubox.invoke.output import open_output

    locked, gone = tmp_path / "locked", tmp_path / "gone"
    locked.mkdir(mode=0o500)
    gone.mkdir()
    for d, code in ((locked, "permission-denied"), (gone, "write-failed")):
        out = open_output(d / "reply.png", force=d is gone)
        try:
            if d is gone:
                d.rmdir()
            with pytest.raises(GpuboxError) as e:
                out.write(PNG)
            assert (e.value.code, str(d / "reply.png") in e.value.cause) == (code, True), e.value.to_dict()
        finally:
            out.close()
    locked.chmod(0o700)


# ---- main only ------------------------------------------------------------------------------------------------------


def test_invoke_output_follows_no_link_a_project_holds_even_reached_through_another(offline, dep, tmp_path):
    """A path that reaches a project through a link of the person's, then goes through a link the project holds, is
    refused: every folder above the output is checked, not only its parent, so the project's link (to the person's
    folder, which has the next folder in it) is never followed."""
    _, vdir = _victims(tmp_path)
    (vdir / "deeper").mkdir()
    proj = _project(tmp_path)
    (proj / "out").symlink_to(vdir)
    (tmp_path / "proj-link").symlink_to(proj)
    exit_code, err = _invoke(offline, dep, tmp_path / "proj-link" / "out" / "deeper" / "reply.png")
    assert (exit_code, err["code"]) == (10, "bundle-symlink") and "through a link" in err["cause"], err
    assert list((vdir / "deeper").iterdir()) == []


def test_gpubox_s_folder_takes_no_reply_when_home_is_a_link(gpubox_home, tmp_path, monkeypatch):
    """HOME is often a link (/home/<user> -> /local/home/<user>), so ~/.gpubox has two paths: neither takes a reply."""
    from gpubox.errors import GpuboxError
    from gpubox.invoke.output import open_output

    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    linked = tmp_path / "home-link"
    linked.symlink_to(gpubox_home)
    for home, out in ((linked, gpubox_home / ".gpubox" / "r.png"), (gpubox_home, linked / ".gpubox" / "r.png")):
        monkeypatch.setenv("HOME", str(home))
        with pytest.raises(GpuboxError) as e:
            open_output(out, force=False)
        assert e.value.code == "gpubox-folder", (home, out)
    assert not (gpubox_home / ".gpubox" / "r.png").exists()


def test_invoke_output_follows_no_link_elsewhere_in_a_cloned_repo(offline, dep, tmp_path):
    """Main-sec review M1, case B: the project is one folder of a bigger repo, so the git work tree around it (the
    folder holding .git) counts as a project too, and a link elsewhere in that repo, two levels above the file's
    folder, is never followed."""
    _, vdir = _victims(tmp_path)
    (vdir / "sub").mkdir()
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "app").mkdir()
    state.put_deployment("proj-0a1b2c", {"target": "sagemaker", "state": "initialized", "app_dir": str(repo / "app")})
    (repo / "other").mkdir()
    (repo / "other" / "out").symlink_to(vdir)
    exit_code, err = _invoke(offline, dep, repo / "other" / "out" / "sub" / "reply.png")
    assert (exit_code, err["code"]) == (10, "bundle-symlink"), err
    assert list((vdir / "sub").iterdir()) == []


def test_invoke_output_follows_no_link_in_an_unrecorded_copy_of_the_project(offline, dep, tmp_path):
    """Main-sec review M1, case C: `gpubox invoke --dir <copy>` reads its defaults from a copy the index doesn't
    record (a re-clone, a moved copy, a worktree). The app dir the command resolved counts as a project too, so a
    link in it, two levels above the file's folder, is never followed."""
    _, vdir = _victims(tmp_path)
    (vdir / "sub").mkdir()
    copy = tmp_path / "copy"
    shutil.copytree(tmp_path / "app", copy, symlinks=True)  # the dep fixture's app dir, its gpubox.toml included
    (copy / "out").symlink_to(vdir)
    out = copy / "out" / "sub" / "reply.png"
    argv = ["invoke", "--dir", str(copy), "--data", "{}", "--output", str(out), "--json"]
    r = CliRunner().invoke(app, argv, env={"HOME": str(offline)})
    err = json.loads(r.stdout)["error"]
    assert (r.exit_code, err["code"]) == (10, "bundle-symlink"), err
    assert list((vdir / "sub").iterdir()) == []


def _with_models(dep):
    """plan.json as a [models] deploy leaves it (part D): one extra TEI embeddings model in slot 1."""
    from gpubox.contracts import catalog
    from gpubox.targets.sagemaker.render import ResourceNames

    plan = json.loads(state.plan_path(dep).read_text())
    smoke = {"content_type": "application/json", "body_base64": "e30="}
    contract = catalog.load().contract("embeddings", "tei", deployment=dep).to_dict()
    plan["models"] = [
        {
            "name": "emb",
            "slot": 1,
            "model": "org/emb",
            "revision": "a" * 40,
            "engine": "tei-cuda",
            "gpus": 1,
            "ic": ResourceNames.of(dep, 1).ic,
            "smoke": smoke,
            "contract": contract,
        }
    ]
    state.atomic_write_json(state.plan_path(dep), plan)


def test_invoke_model_picks_a_models_slot_and_refuses_what_isnt_there(offline, dep):
    """Part D: --model on a single-model deployment, or a name the deployment hasn't (the fix lists its names), is
    refused before any AWS call; a known name, or none, goes on to the AWS session (offline: no-credentials); --model
    with --job is a usage error."""
    env = {"HOME": str(offline)}

    def call(*extra):
        r = CliRunner().invoke(app, ["invoke", "-d", dep, "--data", "{}", "--json", *extra], env=env)
        return r.exit_code, (json.loads(r.stdout)["error"] if r.stdout else r.stderr)

    code, err = call("--model", "emb")
    assert (code, err["code"]) == (10, "no-models"), err
    _with_models(dep)
    code, err = call("--model", "nope")
    assert (code, err["code"]) == (10, "unknown-model") and "emb" in err["fix"], err
    for extra in (("--model", "emb"), ()):
        code, err = call(*extra)
        assert (code, err["code"]) == (10, "no-credentials"), (extra, err)
    code, err = call("--model", "emb", "--job", "--output", "x.png")
    assert (code, err["code"]) == (2, "bad-arguments") and "--model" in err["cause"], err


def test_snippets_name_each_models_inference_component(offline, dep):
    """Part D: a [models] deployment's snippets call the main model's IC (slot 0) and name each other model's."""
    from gpubox import snippets
    from gpubox.targets.sagemaker.render import ResourceNames

    single = snippets.invocation(targets.config_for("invoke", dep))
    assert single["inference_component_name"] == ResourceNames.of(dep).ic and "models" not in single
    _with_models(dep)
    doc = snippets.invocation(targets.config_for("invoke", dep))
    assert (
        doc["endpoint_name"] == ResourceNames.of(dep, 0).endpoint
        and doc["inference_component_name"] == ResourceNames.of(dep, 0).ic
    )
    out = snippets.snippets(doc, "{}")
    assert all("--model emb" in text and ResourceNames.of(dep, 1).ic in text for text in out.values()), out

import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gpubox import consent, fsops, state
from gpubox.cli import app
from gpubox.config import AppConfig, TargetName, load_app
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, validate_doc
from gpubox.scaffold.initializers import write_here
from gpubox.templates.render import skeleton_sha256, unwritten
from tests.harness.helpers import sample_doc
from tests.unit.test_skeleton import SKELETON

runner = CliRunner()


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def blank(home, tmp_path, name="my-app"):
    r = run(home, "init", "--blank", "--dir", str(tmp_path / name), "--json")
    assert r.exit_code == 0, r.stderr
    return json.loads(r.stdout)["deployment"]


def test_init_blank_needs_a_dir_and_a_valid_model_id(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run(gpubox_home, "init", "--blank").exit_code == 2
    assert run(gpubox_home, "init", "gliner2").exit_code == 2  # not org/name
    assert run(gpubox_home, "init").exit_code == 2
    for extra in (["--blank", "--dir", "x"], ["--image", "x"], ["--on", "bedrock"], ["--upgrade"]):  # Part A1
        r = run(
            gpubox_home,
            "init",
            *(["org/name"] if "--blank" not in extra and "--upgrade" not in extra else []),
            "--custom",
            *extra,
        )
        assert r.exit_code == 2 and "--custom" in r.stderr, extra
    for extra in (["--image", "x"], ["--on", "bedrock"], ["--upgrade"]):  # the opt-in is for a Ray app
        r = run(gpubox_home, "init", *([] if "--upgrade" in extra else ["org/name"]), "--trust-remote-code", *extra)
        assert r.exit_code == 2 and "--trust-remote-code" in r.stderr, extra


def test_init_blank_writes_the_generic_app_every_model_gets(gpubox_home, tmp_path):
    """The same app as `init <model-id>` (human, 2026-10-13): the generic skeleton in app/, the generic [invoke]
    defaults and an example request, no template and no playground.json."""
    from gpubox.config import InvokeConfig
    from gpubox.templates.render import SKELETON_FILES

    r = run(gpubox_home, "init", "--blank", "--dir", str(tmp_path / "my-app"), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("init", doc)
    assert (doc["task"], doc["accelerator"], doc["edit"]) == (
        "custom",  # what plan uses; gpubox.toml leaves it out (cfg.task below)
        "cpu",
        ["app/deployment.py", "requirements.txt"],
    )
    d = tmp_path / "my-app"
    cfg = load_app(d / "gpubox.toml")
    assert (cfg.template, cfg.model, cfg.task) == ("", "", "") and doc["deployment"].startswith("my-app-")
    assert cfg.invoke == InvokeConfig("application/json", "application/json", "route=/predict", "examples/request.json")
    own = [p.relative_to(d / "app").as_posix() for p in (d / "app").rglob("*") if p.is_file()]
    assert sorted(f for f in own if not f.startswith("gpubox_serve/")) == sorted(SKELETON_FILES)
    assert "gpubox_serve/VERSION" in own and "gpubox_serve/ingress.py" in own  # the runtime it runs on (Task 15)
    assert json.loads((d / "examples" / "request.json").read_text()) == {"inputs": "Hello, world"}
    assert not (d / "playground.json").exists() and "template" not in (d / "gpubox.toml").read_text()
    assert (doc["revision"], doc["files"]) == ("", [])  # no model: nothing pinned, nothing staged
    # I1: the index records the sha256 of the skeleton init wrote, so plan can tell it from written code.
    assert (state.get_deployment(doc["deployment"]) or {}).get("skeleton_sha256") == skeleton_sha256()
    assert unwritten(d, skeleton_sha256())
    text = run(gpubox_home, "init", "--blank", "--dir", str(tmp_path / "other"))
    assert text.exit_code == 0, text.stderr
    assert text.stdout.splitlines()[1] == (
        "Edit app/deployment.py and requirements.txt for your own code; edit examples/request.json to match."
    )
    assert (tmp_path / "other" / "requirements.txt").read_text().startswith("# The Python packages")


def test_init_keeps_an_example_request_that_is_already_there(gpubox_home, tmp_path):
    d = tmp_path / "mine"
    (d / "examples").mkdir(parents=True)
    (d / "examples" / "request.json").write_text('{"mine": true}')
    assert run(gpubox_home, "init", "--blank", "--dir", str(d), "--json").exit_code == 0
    assert json.loads((d / "examples" / "request.json").read_text()) == {"mine": True}


def test_init_records_no_skeleton_when_it_kept_a_deployment_py_that_was_there(gpubox_home, tmp_path):
    """I1: a deployment.py the user wrote before init is theirs, so the app-not-written check never applies to it,
    even when its bytes equal the skeleton's."""
    d = tmp_path / "mine"
    (d / "app").mkdir(parents=True)
    skeleton = SKELETON / "deployment.py"
    (d / "app" / "deployment.py").write_bytes(skeleton.read_bytes())
    r = run(gpubox_home, "init", "--blank", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    entry = state.get_deployment(json.loads(r.stdout)["deployment"]) or {}
    assert entry["state"] == "initialized" and "skeleton_sha256" not in entry
    assert not unwritten(d, entry.get("skeleton_sha256"))


def test_init_on_eks_needs_context_and_namespace(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "--blank", "--dir", str(tmp_path / "e"), "--on", "eks")
    assert r.exit_code == 2 and "--context" in r.stderr
    ok = run(
        gpubox_home,
        "init",
        "--blank",
        "--dir",
        str(tmp_path / "e"),
        "--on",
        "eks",
        "--context",
        "my-cluster",
        "-n",
        "ml-apps",
        "--json",
    )
    assert ok.exit_code == 0
    eks = load_app(tmp_path / "e" / "gpubox.toml").eks
    assert eks is not None and eks.namespace == "ml-apps"


def test_plan_of_a_blank_app_stops_before_any_aws_call(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "plan", "--dir", str(tmp_path / "my-app"), "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert doc["error"]["code"] == "app-not-written" and doc["deployment"] == dep
    # Audit core.0: nor the events, where a `plan started` would retarget the follow of an apply in flight
    assert not state.events_path(dep).exists()
    assert not state.ledger_path(dep).exists()  # plan never writes the ledger


@pytest.mark.parametrize(
    "mode",
    [["--blank"], ["--image", "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/srv:v3"]],
    ids=["blank", "image"],
)
def test_an_init_whose_index_write_fails_leaves_no_gpubox_toml(gpubox_home, tmp_path, mode):
    """Audit core.4: gpubox.toml goes last, then the index entry. When that write fails (here an index.json that isn't
    JSON), the new gpubox.toml goes too, so the same init runs again once the index is fixed: never a gpubox.toml
    whose ID the index doesn't know (plan: re-run init; init: app-dir-exists; -d: unknown deployment)."""
    d, index = tmp_path / "my-app", state.ensure_root() / "index.json"
    index.write_text("{not json")
    assert run(gpubox_home, "init", *mode, "--dir", str(d), "--json").exit_code != 0
    assert not (d / "gpubox.toml").exists()
    index.unlink()
    again = run(gpubox_home, "init", *mode, "--dir", str(d), "--json")
    assert again.exit_code == 0, again.stdout
    assert list(state.load_index()["deployments"]) == [json.loads(again.stdout)["deployment"]]


def test_plan_rejects_an_unlisted_instance_type(gpubox_home, tmp_path):
    blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "plan", "--dir", str(tmp_path / "my-app"), "--instance-type", "ml.inf2.xlarge", "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 10 and err["code"] == "instance-not-allowed"  # left out: Neuron
    from gpubox import instances

    listed = err["fix"].removeprefix("use one of: ").split(";")[0].split(", ")  # only types an engine runs (review I2)
    assert listed == instances.shortlist(instances.picks()) and "no Neuron or Habana engine" in err["fix"]


def test_ls_lists_deployments(gpubox_home, tmp_path):
    a, b = blank(gpubox_home, tmp_path, "one"), blank(gpubox_home, tmp_path, "two")
    doc = json.loads(run(gpubox_home, "ls", "--json").stdout)
    validate_doc("ls", doc)
    assert [d["id"] for d in doc["deployments"]] == sorted([a, b])


def test_ls_never_truncates_the_id_in_a_narrow_terminal(gpubox_home, tmp_path):
    """Read by hand 2026-11-22 in an 80-column terminal: every ID came out as "nemotron-3-5-emb…", so there was
    nothing to copy into the -d of the next command. The ID is the one column that must survive a narrow terminal;
    APP and DIR are the ones that can ellipsise."""
    dep = blank(gpubox_home, tmp_path, "a-rather-long-project-name")
    r = runner.invoke(app, ["ls"], env={"HOME": str(gpubox_home), "COLUMNS": "60"})
    assert r.exit_code == 0, r.stderr
    assert dep in r.stdout, r.stdout  # whole, not "a-rather-long…"
    assert "…" in r.stdout  # something did give way: the app dir


def test_events_prints_the_file_and_filters_by_time(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit("plan", "started", {"command": "deploy"})
    r = run(gpubox_home, "events", "-d", dep, "--json", "--since", "1h")
    assert r.exit_code == 0 and [json.loads(line)["phase"] for line in r.stdout.splitlines()] == ["plan"]
    later = run(gpubox_home, "events", "-d", dep, "--json", "--since", "2030-01-01T00:00:00.000Z")
    assert later.exit_code == 0 and later.stdout == ""
    assert run(gpubox_home, "events", "-d", dep, "--since", "yesterday").exit_code == 2


def test_events_follow_stops_at_the_terminal_phase(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "events", "-d", dep, "--follow", "--json"],
        env={**os.environ, "HOME": str(gpubox_home)},
        stdout=subprocess.PIPE,
        text=True,
    )
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    deadline = time.time() + 30
    while p.poll() is None and time.time() < deadline:  # repeat until the follower has seen a fresh triple
        em.emit("plan", "started", {"command": "stop"})
        em.emit("consent", "succeeded", {"plan_hash": "b" * 64, "via": "ui"})
        em.emit("stop", "succeeded", {})
        time.sleep(1)
    out, _ = p.communicate(timeout=10)
    assert p.returncode == 0
    assert json.loads(out.splitlines()[-1])["phase"] == "stop"


def test_events_follow_ends_when_the_pending_plan_expires(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    doc = sample_doc(deployment=dep)
    consent.write_pending(doc, now=datetime.now(timezone.utc) - timedelta(minutes=31))
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit(
        "consent", "needs-approval", {"plan_hash": doc["plan_hash"]}
    )
    p = subprocess.run(
        [sys.executable, "-m", "gpubox", "events", "-d", dep, "--follow", "--json"],
        env={**os.environ, "HOME": str(gpubox_home)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, p.stderr
    last = json.loads(p.stdout.splitlines()[-1])
    assert (last["phase"], last["status"], last["error"]["code"]) == ("consent", "failed", "expired")


def test_init_refuses_a_model_id_with_a_trailing_newline(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "org/name\n", "--dir", str(tmp_path / "x"), "--json")
    assert r.exit_code == 2 and json.loads(r.stdout)["error"]["code"] == "bad-arguments"
    assert not (tmp_path / "x").exists()


def test_init_prints_next_commands_that_work_from_the_parent_directory(gpubox_home, tmp_path, monkeypatch):
    """Minor 9: "Next: gpubox plan" from the parent directory led to a gated command exiting 2; the printed commands
    carry --dir, so following them literally works from where `init` ran."""
    monkeypatch.chdir(tmp_path)
    app_dir = tmp_path / "my app"  # a space: the printed command must be shell-quoted
    r = run(gpubox_home, "init", "--blank", "--dir", str(app_dir))
    assert r.exit_code == 0, r.stderr
    lines = {ln.split(":", 1)[0]: ln.split(":", 1)[1].strip() for ln in r.stdout.splitlines() if ":" in ln}
    plan_cmd, deploy_cmd = shlex.split(lines["Next"]), shlex.split(lines["Then"])
    assert plan_cmd[:2] == ["gpubox", "plan"] and deploy_cmd[:2] == ["gpubox", "deploy"]
    for cmd in (plan_cmd, deploy_cmd):
        assert cmd[2:] == ["--dir", str(app_dir.resolve())]
    followed = run(gpubox_home, *plan_cmd[1:])
    assert followed.exit_code != 2, followed.stderr  # it resolved the app (whatever plan then says)
    gated = run(gpubox_home, *deploy_cmd[1:])
    assert gated.exit_code != 2, gated.stderr


# ---- init writes only new files, and follows no link at or below the app dir (P6 G12, R2, R6) -----------------------


@pytest.fixture
def victim(tmp_path):
    v = tmp_path / "victim"
    v.mkdir()
    (v / "bashrc").write_text("original\n")
    return v


def untouched(victim: Path) -> bool:
    return sorted(p.name for p in victim.iterdir()) == ["bashrc"] and (victim / "bashrc").read_text() == "original\n"


@pytest.mark.parametrize("planted", ["app", "examples", "example", "both"])
def test_init_refuses_links_planted_in_an_existing_dir(gpubox_home, tmp_path, victim, planted):
    """Task 3 review M1: in an existing dir with no gpubox.toml, the project holds `app -> elsewhere`, `examples ->
    elsewhere` or `examples/request.json -> victim` (an agent can plant one) before the person runs `gpubox init`
    (the generic init writes the skeleton in app/ and the example request: merge with main, 2026-10-14). Every file
    goes through create_tree or create_new_file, which refuse a link they meet: nothing is written through one, and
    nothing is indexed. gpubox.toml comes last (Task 5 review I1), so a refused init leaves none behind, and once the
    links are gone it runs again."""
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    app_dir, elsewhere = proj / "hero", tmp_path / "elsewhere"
    app_dir.mkdir()
    elsewhere.mkdir()
    if planted in {"app", "both"}:
        (app_dir / "app").symlink_to(elsewhere, target_is_directory=True)
    if planted == "examples":
        (app_dir / "examples").symlink_to(elsewhere, target_is_directory=True)
    if planted in {"example", "both"}:
        (app_dir / "examples").mkdir()
        (app_dir / "examples" / "request.json").symlink_to(victim / "bashrc")
    r = run(gpubox_home, "init", "--blank", "--dir", str(app_dir), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "bundle-symlink", r.stdout
    assert untouched(victim) and list(elsewhere.iterdir()) == []
    assert state.load_index()["deployments"] == {} and not (app_dir / "gpubox.toml").exists()
    for name in ("app", "examples", "examples/request.json"):
        if (app_dir / name).is_symlink():
            (app_dir / name).unlink()  # what the refusal's fix says: remove it, then init again
    again = run(gpubox_home, "init", "--blank", "--dir", str(app_dir), "--json")
    assert again.exit_code == 0, again.stdout
    assert list(state.load_index()["deployments"]) == [json.loads(again.stdout)["deployment"]]
    assert (app_dir / "gpubox.toml").is_file() and untouched(victim) and list(elsewhere.iterdir()) == []


def test_init_makes_the_app_dir_without_following_a_link(gpubox_home, tmp_path, victim):
    """Task 4 review I2, R6: the app dir, and each folder missing on the way to it, is made with make_dir_at from its
    parent's no-follow fd. A link swapped in at the app dir (after init's first read found nothing there) is refused,
    where mkdir(parents=True) would have made the app dir inside what it points at. The path above it is the
    person's own --dir: its realpath is the trusted root."""
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    (proj / "hero").symlink_to(victim, target_is_directory=True)
    with pytest.raises(GpuboxError) as e:
        fsops.make_app_dir(proj / "hero")
    assert e.value.code == "bundle-symlink"
    assert untouched(victim)
    fsops.make_app_dir(proj / "new" / "nested" / "hero")  # missing folders on the way are made
    assert (proj / "new" / "nested" / "hero").is_dir()


@pytest.mark.parametrize("target", ["bashrc", "planted"])
def test_init_writes_gpubox_toml_only_as_a_new_file(gpubox_home, tmp_path, victim, target):
    """C4: gpubox.toml is created O_EXCL|O_NOFOLLOW like every other file, and last (I1). A link (dangling or not)
    swapped in after init's first read found no gpubox.toml is refused, not written through; a file that appeared
    is kept (file-exists), so of two inits into one directory only one goes on. Nothing is indexed either way."""
    app_dir = tmp_path / "hero"
    app_dir.mkdir()
    cfg = AppConfig(
        deployment="hero-0a1b2c", app="hero", model="", revision="", template="", target=TargetName.SAGEMAKER
    )
    (app_dir / "gpubox.toml").symlink_to(victim / target)
    entry = {"target": "sagemaker", "app": "hero", "state": "initialized", "app_dir": str(app_dir)}
    with pytest.raises(GpuboxError) as e:
        write_here(app_dir, cfg, entry)
    assert e.value.code == "bundle-symlink" and untouched(victim)
    (app_dir / "gpubox.toml").unlink()
    (app_dir / "gpubox.toml").write_text("mine\n")
    with pytest.raises(GpuboxError) as e:
        write_here(app_dir, cfg, entry)
    assert e.value.code == "file-exists" and (app_dir / "gpubox.toml").read_text() == "mine\n"
    assert untouched(victim) and state.load_index()["deployments"] == {}


def test_files_left_by_an_earlier_init_are_kept(gpubox_home, tmp_path):
    """Task 5 review M8: the skeleton's app/ files and the example request go through create_tree, which keeps a
    regular file already there (an earlier, refused init's, or the user's own); the init goes on. A playground.json
    the user brought is never touched (the generic init writes none)."""
    app_dir = tmp_path / "hero"
    (app_dir / "app").mkdir(parents=True)
    (app_dir / "examples").mkdir()
    (app_dir / "app" / "config.yaml").write_text("mine: true\n")
    (app_dir / "examples" / "request.json").write_text('{"mine": true}\n')
    (app_dir / "playground.json").write_text('{"mine": true}\n')
    r = run(gpubox_home, "init", "--blank", "--dir", str(app_dir), "--json")
    assert r.exit_code == 0, r.stdout
    assert (app_dir / "app" / "config.yaml").read_text() == "mine: true\n"
    assert (app_dir / "examples" / "request.json").read_text() == '{"mine": true}\n'
    assert (app_dir / "playground.json").read_text() == '{"mine": true}\n' and (app_dir / "gpubox.toml").is_file()
    assert (app_dir / "app" / "deployment.py").is_file()  # what wasn't there is made
    assert list(state.load_index()["deployments"]) == [json.loads(r.stdout)["deployment"]]


def test_init_makes_missing_folders_above_the_app_dir(gpubox_home, tmp_path):
    """The trusted root is the realpath above the app dir (R6); folders missing there are made too (as `mkdir -p`
    did), each one from its parent's no-follow fd."""
    hero = tmp_path / "a" / "b" / "hero"
    r = run(gpubox_home, "init", "--blank", "--dir", str(hero), "--json")
    assert r.exit_code == 0, r.stdout
    assert (hero / "gpubox.toml").is_file() and (hero / "app" / "deployment.py").is_file()
    assert json.loads((hero / "examples" / "request.json").read_text()) == {"inputs": "Hello, world"}


def test_an_existing_gpubox_toml_is_shown_escaped(gpubox_home, tmp_path):
    """Task 3 fix round: the app dir in "already holds a gpubox.toml" goes through escape.shown, in quotes."""
    app_dir = tmp_path / ("caf" + chr(0xE9))
    assert run(gpubox_home, "init", "--blank", "--dir", str(app_dir), "--json").exit_code == 0
    r = run(gpubox_home, "init", "--blank", "--dir", str(app_dir), "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 10 and err["code"] == "app-dir-exists"
    assert err["cause"] == f"'{tmp_path}/caf\\u{{00E9}}' already holds a gpubox.toml" and chr(0xE9) not in r.stdout
    assert "only that refused scaffold" in err["fix"] and "--dir with a new directory" in err["fix"]  # trial 14


def test_a_gpubox_toml_of_another_deployment_is_shown_escaped(gpubox_home, tmp_path):
    """Task 3 fix round: "belongs to" names the gpubox.toml through escape.shown, in quotes."""
    app_dir = tmp_path / ("caf" + chr(0xE9))
    dep = blank(gpubox_home, tmp_path, app_dir.name)
    other = "other-0a1b2c"
    state.put_deployment(other, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    r = run(gpubox_home, "plan", "-d", other, "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 10 and err["code"] == "bad-config"
    assert err["cause"] == f"'{tmp_path}/caf\\u{{00E9}}/gpubox.toml' belongs to {dep}, not {other}"


def test_forget_keeps_a_record_whose_plan_waits_for_approval(gpubox_home):
    """Found in use: a bare sweep takes every record that is `initialized`, so it took an app whose deploy was waiting
    for approval, with its folder and the filing in it; `plan` on that folder then failed bad-config. A filed plan is
    a deployment about to exist, so the sweep leaves it and says so. `-d` still forgets it."""
    from gpubox import targets
    from tests.harness.helpers import DEP
    from tests.harness.stand_in import PlannedTarget, file_plan

    targets.register(PlannedTarget())
    try:
        file_plan()
        state.update_deployment("gone-1", state="deleted", target="sagemaker")
        r = run(gpubox_home, "forget", "--json")
        doc = json.loads(r.stdout)
        assert r.exit_code == 0 and doc["forgotten"] == ["gone-1"] and doc["kept_awaiting_approval"] == [DEP]
        assert state.get_deployment(DEP) is not None and consent.list_pending()

        r = run(gpubox_home, "forget")  # the text says it too, with both ways out
        assert "waiting for your approval" in r.stdout and "gpubox approve -d" in r.stdout

        r = run(gpubox_home, "forget", "-d", DEP, "--json")  # named, it goes, filing and all
        assert r.exit_code == 0 and json.loads(r.stdout)["forgotten"] == [DEP]
        assert state.get_deployment(DEP) is None and not consent.list_pending()
    finally:
        targets.unregister("sagemaker")

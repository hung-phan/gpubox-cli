import json
import re

import pytest
import typer
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.events import validate_doc

runner = CliRunner()
DEP, OTHER = "gliner2-base-v1-3fa9c2", "bge-m3-0a1b2c"
COMMANDS = [
    "init",
    "train init",
    "train plan",
    "train run",
    "plan",
    "deploy",
    "invoke",
    "ls",
    "status",
    "logs",
    "events",
    "stop",
    "start",
    "down",
    "ui",
    "approve",
    "bootstrap print",
    "bootstrap status",
    "idle on",
    "idle off",
    "help",
]
GATED = ["deploy", "stop", "start", "down", "idle on", "idle off", "recommend --benchmark", "train run"]


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def seed(*deps):
    for d in deps:
        state.put_deployment(d, {"target": "sagemaker", "app": "x", "state": "initialized", "app_dir": ""})


def test_version(gpubox_home):
    r = run(gpubox_home, "--version")
    assert r.exit_code == 0 and r.stdout.strip() == "gpubox 0.1.0"


def test_every_interfaces_command_exists():
    root = typer.main.get_command(app)
    for name in COMMANDS:
        cmd = root
        for part in name.split():
            cmd = cmd.commands[part]  # pyrefly: ignore[missing-attribute]  every non-leaf command is a click Group
        assert cmd is not None, name


@pytest.mark.parametrize("command", GATED)
def test_gated_commands_never_guess(gpubox_home, tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    seed(DEP)  # exactly one deployment, and still no guessing
    r = run(gpubox_home, *command.split())
    assert r.exit_code == 2 and "consent-gated" in r.stderr


@pytest.mark.parametrize("command", GATED)
def test_gated_commands_have_no_yes_flag(gpubox_home, command):
    seed(DEP)
    r = run(gpubox_home, *command.split(), "-d", DEP, "--yes")
    assert r.exit_code == 2 and "No such option" in r.stderr


def test_read_only_command_uses_the_only_deployment(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "status", "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("status", doc)
    assert (doc["deployment"], doc["state"]) == (DEP, "initialized")  # nothing deployed: no AWS call


def test_each_command_s_help_row_is_one_line(gpubox_home):
    """Review R5: `gpubox --help` lists each command with the first paragraph of its help, so a hard line break there
    splits the row mid-sentence (approve's did). At a wide terminal every row is one line, and approve's says what it
    does."""
    r = CliRunner().invoke(app, ["--help"], env={"HOME": str(gpubox_home), "COLUMNS": "200", "NO_COLOR": "1"})
    assert r.exit_code == 0, r.output
    rows = [x for x in r.output.splitlines() if x.startswith("│ ")]
    (approve,) = [x for x in rows if x.split()[1:2] == ["approve"]]
    assert "Approve one pending plan in your own terminal" in approve and 'Type "yes"' not in r.output, approve
    assert [x for x in rows if x[2] == " "] == []  # no row goes on below its command's or option's name


def test_read_only_command_with_several_deployments_lists_them(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP, OTHER)
    r = run(gpubox_home, "status")
    assert r.exit_code == 2 and DEP in r.stderr and OTHER in r.stderr


def test_down_plan_is_not_gated(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "down", "--plan", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["deployment"] == DEP


def test_global_flags_before_or_after_the_command(gpubox_home):
    seed(DEP)
    a, b = run(gpubox_home, "--json", "ls"), run(gpubox_home, "ls", "--json")
    assert a.exit_code == b.exit_code == 0 and a.stdout == b.stdout
    validate_doc("ls", json.loads(a.stdout))


def test_internal_error_exits_1_with_a_traceback_id(gpubox_home):
    state.ensure_root()
    (gpubox_home / ".gpubox" / "index.json").write_text("{not json")
    r = run(gpubox_home, "ls", "--json")
    assert r.exit_code == 1
    assert re.search(r"internal error [0-9a-f]{12}", r.stderr)
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert doc["error"]["class"] == "internal"


def test_usage_error_with_json_prints_an_error_document(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP, OTHER)
    r = run(gpubox_home, "status", "--json")
    assert r.exit_code == 2
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert doc["error"]["class"] == "usage" and DEP in doc["error"]["cause"]


def test_down_of_a_never_deployed_app_drops_it_from_ls_with_no_approval(gpubox_home):
    """First-user trial 8: an app whose plan was declined and expired stayed in gpubox ls, and down refused it
    (not-deployed). With nothing in the cloud and no plan waiting, down marks it deleted at once: nothing to approve."""
    seed(DEP)
    r = run(gpubox_home, "down", "-d", DEP, "--json")
    assert r.exit_code == 0, r.stderr
    assert json.loads(r.stdout) == {"deployment": DEP, "state": "deleted", "removed": []}
    assert (state.get_deployment(DEP) or {}).get("state") == "deleted"
    seed(OTHER)
    assert "removed from gpubox ls" in run(gpubox_home, "down", "-d", OTHER).stdout  # the text form


@pytest.mark.parametrize("command", GATED)
def test_request_runs_each_gated_command_as_itself(gpubox_home, tmp_path, monkeypatch, command):
    """First-user trials 6, 7 and 9: `gpubox request <command>` is the command, by a name a permission check reads as
    filing a plan: the same refusal to guess, and still no --yes."""
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "request", *command.split())
    assert r.exit_code == 2 and "consent-gated" in r.stderr, r.stderr
    r = run(gpubox_home, "request", *command.split(), "-d", DEP, "--yes")
    assert r.exit_code == 2 and "No such option" in r.stderr


def test_request_refuses_a_command_that_applies_or_only_reads(gpubox_home):
    seed(DEP)
    for args in (["approve", "-d", DEP], ["ls"], ["recommend", "-d", DEP], ["train", "init"], ["cluster", "tunnel"]):
        r = run(gpubox_home, "request", *args)
        assert r.exit_code == 2 and "only files a plan" in r.stderr, (args, r.stderr)
    assert "gpubox request deploy" in run(gpubox_home, "request").stdout


def test_request_keeps_the_global_flags_given_before_it(gpubox_home):
    """`gpubox --json -d <id> request down` passes --json and -d on: the plan of a never-deployed app's down."""
    seed(DEP)
    r = run(gpubox_home, "--json", "-d", DEP, "request", "down")
    assert r.exit_code == 0 and json.loads(r.stdout)["state"] == "deleted", r.stderr

"""The CLI's plain-text output and its local refusals, offline (T0): the human-readable form of ls, events, status,
down --plan and needs-approval, init's and plan's argument checks, invoke's --file reads, the unbuilt skills and
help commands, and gpubox ui's playground links, an unbindable port and an apply still
running when its terminal hangs up. Nothing here reaches AWS or the Hub."""

import json
import os
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from gpubox import consent, state
from gpubox.card import lines as card_text
from gpubox.cli import app
from gpubox.events import Emitter, read_events, render, validate_doc, validate_event
from gpubox.ui.context import CSRF_COOKIE
from gpubox.ui.server import CSRF_HEADER
from tests.harness.helpers import deployed, use_gliner2_fixture

runner = CliRunner()
REPO = Path(__file__).resolve().parents[3]
GLINER2_BODY = '{"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}'
WIDE = "400"  # rich wraps a table at 80 columns off a terminal; COLUMNS keeps each row on one line


def run(home, *args, **env):
    return runner.invoke(app, list(args), env={"HOME": str(home), **env})


def blank(home, tmp_path, name="my-app"):
    r = run(home, "init", "--blank", "--dir", str(tmp_path / name), "--json")
    assert r.exit_code == 0, r.stderr
    return json.loads(r.stdout)["deployment"], tmp_path / name


def lines_of(stdout):
    return [json.loads(x) for x in stdout.splitlines()]


@pytest.fixture
def offline(gpubox_home):
    """The offline tier (tests/conftest.py) already points the AWS config at nothing; gpubox gets a region."""
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    return gpubox_home


# ---- plain-text output ----------------------------------------------------------------------------------------


def test_ls_prints_a_table_row_per_deployment(gpubox_home, tmp_path):
    a, da = blank(gpubox_home, tmp_path, "one")
    b, db = blank(gpubox_home, tmp_path, "two")
    r = run(gpubox_home, "ls", COLUMNS=WIDE)
    assert r.exit_code == 0, r.stderr
    rows = [line.split() for line in r.stdout.splitlines() if line.strip()]
    assert rows[0] == ["ID", "TARGET", "APP", "STATE", "DIR"]
    assert sorted(rows[1:]) == sorted(
        [
            [a, "sagemaker", "one", "initialized", str(da.resolve())],
            [b, "sagemaker", "two", "initialized", str(db.resolve())],
        ]
    )


def test_events_prints_each_event_rendered(gpubox_home, tmp_path):
    dep, _ = blank(gpubox_home, tmp_path)
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "stop"})
    em.emit("state", "succeeded", {"state": "serving"})
    r = run(gpubox_home, "events", "-d", dep)
    assert r.exit_code == 0, r.stderr
    want = [render(e) for e in read_events(state.events_path(dep))]
    assert r.stdout.splitlines() == want
    assert [line.split()[1:] for line in want] == [["plan", "started"], ["state", "succeeded", "serving"]]


def test_status_before_any_deploy_prints_one_line(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "status", "--dir", str(d))
    assert r.exit_code == 0, r.stderr
    assert r.stdout.splitlines() == [f"{dep}: initialized"]


def test_down_plan_prints_the_plan_it_would_apply(offline, tmp_path):
    """`down --plan` without --json: the same plan, as the lines the consent prompt shows (each resource once)."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    ledger = state.ledger_path(dep).read_bytes()
    as_json = run(offline, "down", "--plan", "-d", dep, "--json")
    assert as_json.exit_code == 0, as_json.stdout
    doc = json.loads(as_json.stdout)
    validate_doc("plan", doc)
    r = run(offline, "down", "--plan", "-d", dep)
    assert r.exit_code == 0, r.stderr
    out = r.stdout.splitlines()
    assert out[0].startswith(f"plan {doc['plan_hash'][:12]} for {dep} (sagemaker, down): ")
    assert ", stops $" in out[0]  # trial 2026-11-03: a teardown stops the rate, it doesn't bill it
    listed = [line for line in out if line.startswith("  ")]
    assert listed == [
        f"  {x['action']:<7} {x['kind']:<24} {x['name']}{card_text.row_note(x)}" for x in doc["resources"]
    ]
    assert {x["action"] for x in doc["resources"]} == {"delete"} and len(listed) >= 3
    assert state.ledger_path(dep).read_bytes() == ledger  # read-only: the ledger is untouched


def test_a_gated_command_without_a_tty_says_how_to_approve(offline, tmp_path):
    """No --json: the needs-approval line on stderr names the command, the deployment, its expiry and both ways to
    approve (approve_at: gpubox ui, or gpubox approve in the person's own terminal), with no hash (R65: plans are
    picked by deployment and command), on one line even off a terminal (rich would wrap it at 80 columns)."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    r = run(offline, "stop", "-d", dep)
    assert r.exit_code == 3, r.stderr
    pending = consent.list_pending()
    assert len(pending) == 1
    rec = pending[0]
    assert r.stderr.splitlines() == [
        (
            f"Needs approval: the stop of {dep} waits until {rec['expires_at']}. Approve it with `gpubox approve -d "
            f"{dep} --command stop` in your own terminal, or in `gpubox ui`."
        )
    ]
    assert rec["plan_hash"][:12] not in r.stderr
    assert "needs-approval" in [e["status"] for e in read_events(state.events_path(dep))]


# ---- init, plan and deploy refuse bad arguments before anything is written ----------------------------------


def test_init_refuses_a_model_id_with_blank(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "fastino/gliner2-base-v1", "--blank", "--dir", str(tmp_path / "x"))
    assert r.exit_code == 2 and "init takes a model ID or --blank, not both" in r.stderr
    assert not (tmp_path / "x").exists() and state.load_index()["deployments"] == {}


@pytest.mark.parametrize("model", ["org/name.", "org/name-", "org/" + "a" * 97, "org/name.git"])
def test_init_refuses_a_model_id_the_hub_client_would_refuse(gpubox_home, tmp_path, model):
    """IDs the Hub client's validator refuses (an end in `.` or `-`, a part over 96 characters, `.git`): init refuses
    them as bad arguments before any Hub read, as it does an ID without an org, not as an internal error."""
    r = run(gpubox_home, "init", model, "--dir", str(tmp_path / "x"), "--json")
    assert r.exit_code == 2, r.stdout
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert (doc["error"]["class"], doc["error"]["code"]) == ("usage", "bad-arguments")
    assert doc["error"]["cause"].startswith("init needs a Hugging Face model ID like org/name")
    assert not (tmp_path / "x").exists() and state.load_index()["deployments"] == {}


def test_a_bedrock_model_id_without_on_bedrock_is_told_to_add_it(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "vendor.model-a-v1:0", "--dir", str(tmp_path / "x"), "--json")
    assert r.exit_code == 2, r.stdout
    doc = json.loads(r.stdout)
    assert doc["error"]["cause"] == "vendor.model-a-v1:0 is a Bedrock model ID: add --on bedrock"
    assert not (tmp_path / "x").exists() and state.load_index()["deployments"] == {}


def test_init_has_no_template_to_pick(gpubox_home, tmp_path):
    """Every model gets the same generic app (human, 2026-10-13), so there is no --template to choose a preset."""
    r = run(gpubox_home, "init", "--blank", "--template", "anything", "--dir", str(tmp_path / "x"), "--json")
    assert r.exit_code == 2 and "No such option" in r.stderr and not (tmp_path / "x").exists()


def test_plan_refuses_a_deployment_with_no_app_dir_in_the_index(gpubox_home):
    dep = "lost-app-0a1b2c"
    state.put_deployment(dep, {"target": "sagemaker", "app": "lost-app", "state": "initialized", "app_dir": ""})
    r = run(gpubox_home, "plan", "-d", dep, "--json")
    assert r.exit_code == 10, r.stdout
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert (doc["deployment"], doc["error"]["code"]) == (dep, "bad-config")
    assert doc["error"]["cause"] == f"{dep} has no app directory in the index"


def test_plan_refuses_an_app_dir_that_belongs_to_another_deployment(gpubox_home, tmp_path):
    """The index sends -d to a directory whose gpubox.toml is another deployment's: plan refuses to mix them."""
    owner, d = blank(gpubox_home, tmp_path)
    other = "other-app-0a1b2c"
    state.put_deployment(other, {"target": "sagemaker", "app": "other-app", "state": "initialized", "app_dir": str(d)})
    r = run(gpubox_home, "plan", "-d", other, "--json")
    assert r.exit_code == 10, r.stdout
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "bad-config" and err["fix"] == "pass the matching -d or --dir"
    assert err["cause"].endswith(f"belongs to {owner}, not {other}")
    assert not state.events_path(other).exists()  # refused before the plan step started


def test_plan_on_another_target_than_the_app_is_a_usage_error(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "plan", "--dir", str(d), "--on", "eks", "--json")
    assert r.exit_code == 2
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert doc["error"]["code"] == "bad-arguments"
    assert doc["error"]["cause"] == (f"{dep} targets sagemaker; init a new deployment with gpubox init --on eks")


def test_deploy_on_checks_the_target_of_an_existing_app(gpubox_home, tmp_path):
    """--on for an existing app: another target is a usage error (the result line says so); the app's own target
    goes on to the plan (a blank app stops there)."""
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "deploy", "--dir", str(d), "--on", "eks", "--json")
    assert r.exit_code == 2
    assert f"{dep} targets sagemaker" in r.stderr
    last = lines_of(r.stdout)[-1]
    validate_event(last)
    assert (last["phase"], last["status"], last["error"]["code"]) == ("result", "failed", "bad-arguments")
    assert not state.events_path(dep).exists()  # nothing planned
    same = run(gpubox_home, "deploy", "--dir", str(d), "--on", "sagemaker", "--json")
    assert same.exit_code == 10
    assert lines_of(same.stdout)[-1]["error"]["code"] == "app-not-written"


@pytest.mark.parametrize("command", ["deploy", "plan"])
def test_a_relative_dir_is_the_shell_s_folder_s(gpubox_home, tmp_path, monkeypatch, command):
    """R6: the CLI resolves --dir first (main's _app_dir), so a relative --dir is the app under the shell's folder:
    the plan is the app's (a blank app stops at app-not-written), never a missing gpubox.toml or an app dir that moved, and
    the run stays where the shell is (P6 salvage: no settle)."""
    dep, d = blank(gpubox_home, tmp_path)
    monkeypatch.chdir(tmp_path)
    r = run(gpubox_home, command, "--dir", d.name, "--json")
    assert r.exit_code == 10, r.stdout
    last = lines_of(r.stdout)[-1]
    assert (last["deployment"], last["error"]["code"]) == (dep, "app-not-written"), last
    assert "to load and call what your app serves" in last["error"]["fix"]  # a blank app's fix names no model
    assert Path.cwd() == tmp_path


# ---- invoke's --file ----------------------------------------------------------------------------------------


@pytest.mark.skipif(not Path("/proc/self/mem").exists(), reason="needs Linux's /proc/self/mem")
def test_invoke_reports_a_file_it_cannot_read_as_a_usage_error(offline, tmp_path):
    """/proc/self/mem exists and is readable by its owner, but reading it from offset 0 fails (EIO): invoke says
    which file and why, and exits 2 before any AWS call."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    r = run(offline, "invoke", "-d", dep, "--file", "/proc/self/mem", "--json")
    assert r.exit_code == 2, r.stdout
    err = json.loads(r.stdout)["error"]
    assert (err["class"], err["code"]) == ("usage", "bad-arguments")
    assert err["cause"] == "can't read --file /proc/self/mem: Input/output error"


def test_invoke_sends_a_file_body_past_every_local_check(offline, tmp_path):
    """A readable --file under the cap must parse as JSON ([invoke] says JSON), then goes to the AWS session (which
    has no credentials offline): the body was accepted. One the app's input schema would refuse (the GLiNER2
    fixture's own playground.json) goes on too: the app checks its own input (merge re-review N1, N2)."""
    dep, d = blank(offline, tmp_path)
    use_gliner2_fixture(d)
    deployed(dep)
    good, loose, bad = tmp_path / "good.json", tmp_path / "loose.json", tmp_path / "bad.json"
    good.write_text(GLINER2_BODY)
    loose.write_text("[1, 2]")
    bad.write_text("{nope")
    r = run(offline, "invoke", "-d", dep, "--file", str(bad), "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "bad-body"
    for body in (good, loose):
        r = run(offline, "invoke", "-d", dep, "--file", str(body), "--json")
        assert r.exit_code == 10, r.stdout
        assert json.loads(r.stdout)["error"]["code"] == "no-credentials"


# ---- a broken AWS config -------------------------------------------------------------------------------------


def test_status_with_an_aws_config_that_does_not_parse_is_bad_aws_config_not_a_bug(offline, tmp_path, monkeypatch):
    """gpubox status of a deployed deployment connects to AWS; the AWS config botocore reads first doesn't parse (an
    unclosed section header). It exits preflight/bad-aws-config naming the file, with no traceback."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    broken = tmp_path / "aws-config"
    broken.write_text("[profile gpubox\nregion = us-east-1\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(broken))
    r = run(offline, "status", "-d", dep, "--json")
    assert r.exit_code == 10, r.stdout
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert (doc["error"]["class"], doc["error"]["code"]) == ("preflight", "bad-aws-config")
    assert doc["error"]["fix"].startswith(f"fix the syntax of {broken} (")
    text = run(offline, "status", "-d", dep)
    assert text.exit_code == 10 and "Traceback" not in text.stderr and "internal error" not in text.stderr
    assert text.stderr.startswith("preflight/bad-aws-config: an AWS config or credentials file doesn't parse")


# ---- unbuilt commands ---------------------------------------------------------------------------------------


def test_help_prints_the_command_list_and_skills_install_is_gone(gpubox_home):
    """P6 salvage: `skills install` and its MILESTONE row go (T4 ships the skill). `help` is built (M3): the same list
    as --help. `key rotate` went with the gate key (M4 ruling 9): tests/integration/local/test_cli_eks.py."""
    gone = run(gpubox_home, "skills", "install", "--scope", "user")
    assert gone.exit_code == 2 and "No such command" in gone.stderr, gone.stderr
    listed, flag = run(gpubox_home, "help"), run(gpubox_home, "--help")
    assert listed.exit_code == flag.exit_code == 0 and listed.stdout == flag.stdout and "deploy" in listed.stdout


# ---- on a real TTY ------------------------------------------------------------------------------------------


def _pty_popen(home: Path, *args: str, env: dict | None = None) -> tuple[subprocess.Popen, int]:
    """gpubox on a new pty that is its controlling terminal (as a login shell's is), so getpass reads /dev/tty."""
    import fcntl
    import termios

    def controlling_tty() -> None:
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", *args],
        cwd=REPO,
        env={**os.environ, "BROWSER": "true", **(env or {}), "HOME": str(home)},
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
        start_new_session=True,
        preexec_fn=controlling_tty,  # noqa: PLW1509  runs between fork and exec of this test's own child only
    )
    os.close(slave)
    return p, master


def _read_until(master: int, buf: bytearray, pattern: bytes, timeout_s: float = 30) -> re.Match | None:
    """Read the pty into `buf` until `pattern` (a regex) matches, the child closes it, or the time is up."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        found = re.search(pattern, bytes(buf))
        if found:
            return found
        if select.select([master], [], [], 0.2)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError:  # EIO once the child has exited
                break
            if not chunk:
                break
            buf += chunk
    return re.search(pattern, bytes(buf))


def _drain(master: int, buf: bytearray, p: subprocess.Popen, timeout_s: float = 30) -> int:
    """Read the rest of the child's output until it closes the pty (or exits), then return its exit code."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ready = select.select([master], [], [], 0.2)[0]
        if ready:
            try:
                chunk = os.read(master, 65536)
            except OSError:  # EIO once the child has exited
                break
            if not chunk:
                break
            buf += chunk
        elif p.poll() is not None:
            break
    return p.wait(timeout_s)


def test_invoke_on_a_tty_asks_for_nothing(offline, tmp_path):
    """R9: one role and no second factor, so invoke on a TTY goes on to the AWS session (no credentials offline)
    without a prompt of any kind."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    p, master = _pty_popen(offline, "invoke", "-d", dep, "--data", GLINER2_BODY)
    buf = bytearray()
    try:
        code = _drain(master, buf, p)
    finally:
        if p.poll() is None:
            p.kill()
        os.close(master)
    out = bytes(buf).decode(errors="replace")
    assert code == 10, out
    assert "preflight/no-credentials" in out and out.split("preflight/no-credentials")[0].strip() == ""  # no prompt


POLL_SYSCALLS = {"x86_64": {"7", "271"}, "aarch64": {"73"}}.get(os.uname().machine, set())  # poll(2), ppoll(2)


def _until_a_thread_polls(pid: int, timeout_s: float = 30) -> None:
    """Wait until a thread other than the main one sleeps in poll(2) or ppoll(2): the apply thread parked in
    botocore's Popen.communicate, waiting on the credential helper. An interrupt sent sooner can land on the way
    there instead, and the apply ends at once (O1). Linux's /proc says where each thread sleeps, as
    test_cli_sagemaker.py's _until_it_reads reads it; without it, no wait."""
    deadline = time.time() + timeout_s
    while POLL_SYSCALLS and time.time() < deadline:
        try:
            tasks = [t for t in Path(f"/proc/{pid}/task").iterdir() if t.name != str(pid)]
        except FileNotFoundError:  # no /proc here, or the process is gone
            return
        for task in tasks:
            try:
                state = (task / "stat").read_text(encoding="latin-1").rsplit(")", 1)[1].split()[0]
                call = (task / "syscall").read_text(encoding="latin-1").split()
            except (OSError, IndexError):  # the thread ended, or is mid-change: look again
                continue
            if state == "S" and call and call[0] in POLL_SYSCALLS:
                return
        time.sleep(0.005)
    raise AssertionError(f"no thread of {pid} waited in poll(2) within {timeout_s} s")


def _wait_for(path: Path, timeout_s: float = 30) -> bool:
    deadline = time.time() + timeout_s
    while not path.exists() and time.time() < deadline:
        time.sleep(0.05)
    return path.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may bind any port")
def test_gpubox_ui_on_a_port_it_may_not_bind_stops_before_any_link(gpubox_home):
    """A port below the unprivileged start (EACCES, not EADDRINUSE) isn't port-in-use: it's preflight/port-not-allowed,
    with a fix to choose a port above 1023, before any token is printed or redirect page written."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", 1))
    except PermissionError:
        pass
    else:
        pytest.skip("this machine lets an unprivileged process bind port 1")
    finally:
        probe.close()
    p, master = _pty_popen(gpubox_home, "ui", "--port", "1")
    buf = bytearray()
    try:
        code = _drain(master, buf, p)
    finally:
        if p.poll() is None:
            p.kill()
        os.close(master)
    out = bytes(buf).decode(errors="replace")
    assert code == 10, out
    assert out.splitlines() == [
        "preflight/port-not-allowed: this user may not bind port 1 (permission denied)",
        "fix: choose a port above 1023, or omit --port",
    ], out
    assert "internal error" not in out and "token=" not in out
    assert not (gpubox_home / ".gpubox" / "ui-1.html").exists()


def test_gpubox_ui_hung_up_mid_apply_interrupts_the_apply_and_waits_for_it(offline, tmp_path, monkeypatch):
    """gpubox ui lists the playground of a deployment that serves, and an approval in it starts the apply in a thread.
    When the terminal hangs up while that apply still runs (here it waits in the AWS credential helper, as an SSO
    helper waits for a login), gpubox ui interrupts the apply, says it waits for it, and exits once it has ended with
    its one terminal event; the plan is consumed and the lock released."""
    started, release = tmp_path / "helper-started", tmp_path / "helper-release"
    helper = tmp_path / "credential-helper.sh"
    helper.write_text(
        "#!/bin/sh\n"
        f": > {shlex.quote(str(started))}\n"
        "i=0\n"
        f"while [ ! -e {shlex.quote(str(release))} ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done\n"
        "exit 1\n"
    )
    helper.chmod(0o700)
    aws_config = tmp_path / "aws-config-with-helper"
    aws_config.write_text(f"[default]\ncredential_process = {shlex.quote(str(helper))}\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(aws_config))

    dep, _ = blank(offline, tmp_path)
    deployed(dep)  # state "serving": the UI links its playground
    agent = run(offline, "stop", "-d", dep, "--json")
    assert agent.exit_code == 3, agent.stdout
    h = lines_of(agent.stdout)[-1]["detail"]["plan_hash"]

    p, master = _pty_popen(offline, "ui", "--port", "0")
    buf = bytearray()
    try:
        link = _read_until(master, buf, rb"(http://127\.0\.0\.1:(\d+))/\?token=([A-Za-z0-9_-]+)\r?\n")
        assert link, bytes(buf)
        base, port, token = link[1].decode(), link[2].decode(), link[3].decode()
        playground = f"playground for {dep}: {base}/d/{dep}/playground".encode()
        assert _read_until(master, buf, re.escape(playground)), bytes(buf)
        with httpx.Client(base_url=base, timeout=10) as c:
            assert c.get(f"/?token={token}").status_code == 200
            headers = {"origin": base, CSRF_HEADER: c.cookies[f"{CSRF_COOKIE}_{port}"], "sec-fetch-site": "same-origin"}
            nonce = next(x["nonce"] for x in c.get("/api/consent").json()["pending"] if x["plan_hash"] == h)
            r = c.post(f"/api/consent/{dep}/{h}", json={"approve": True, "nonce": nonce}, headers=headers)
            assert r.status_code == 202, r.text
            assert r.json()["status"] == "applying"
        assert _wait_for(started), "the apply never reached the credential helper"
        _until_a_thread_polls(p.pid)  # O1: the apply waits in the helper's pipe, as it does on a real SSO login
        os.kill(p.pid, signal.SIGHUP)
        waiting = rb"waiting for 1 running apply to finish \(follow it with gpubox events --follow\)"
        assert _read_until(master, buf, waiting), bytes(buf)
        assert p.poll() is None  # it waits for the apply
        release.touch()
        code = _drain(master, buf, p)
    finally:
        release.touch()
        if p.poll() is None:
            p.kill()
        os.close(master)
    assert code == 0, bytes(buf).decode(errors="replace")
    events = read_events(state.events_path(dep))
    failed = [e for e in events if e["status"] == "failed"]
    assert [(e["phase"], e["error"]["code"]) for e in failed] == [("stop", "interrupted")], events
    assert ("consent", "succeeded") in [(e["phase"], e["status"]) for e in events]
    assert not consent.PendingPlan(dep, h).path.exists()  # consumed: a partial apply needs a new consent
    consent.ApplyLock(dep).acquire().release()  # the lock went with the apply
    assert not (offline / ".gpubox" / f"ui-{port}.html").exists()

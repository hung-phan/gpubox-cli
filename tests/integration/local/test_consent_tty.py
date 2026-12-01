"""R10 on a real pty: a gated command never prompts, whatever its stdin is. It files the plan (deployments/<id>/
pending/), writes `needs-approval` and exits 3, with "yes" waiting unread on its terminal; the person approves in a
process they started (gpubox approve, test_approve; or gpubox ui, test_ui)."""

import json
import os
import select
import socket
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gpubox import consent, state
from gpubox.card import view as card_view
from gpubox.cli import app
from gpubox.events import read_events
from tests.harness.helpers import DEP, PLANTS, deployed, printable

REPO = Path(__file__).resolve().parents[3]
CHILD = [sys.executable, "-m", "tests.integration.local.consent_child"]


def _in_pty(home: Path, typed: bytes, argv: list[str] = CHILD, env: dict | None = None) -> tuple[int, bytes]:
    """`argv` on a real pty (stdin, stdout and stderr), with `typed` already waiting on its terminal before it starts
    reading (as a person who types ahead). The pty's output processing is off (no ONLCR), so every byte read is one
    the program wrote: a CR is the program's own."""
    master, slave = os.openpty()
    attrs = termios.tcgetattr(slave)
    attrs[1] &= ~termios.ONLCR
    termios.tcsetattr(slave, termios.TCSANOW, attrs)
    os.write(master, typed)
    p = subprocess.Popen(
        argv,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        cwd=REPO,
        env={**os.environ, "HOME": str(home), **(env or {})},
        close_fds=True,
    )
    os.close(slave)
    buf, deadline = b"", time.time() + 60
    while time.time() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # EIO once the child has exited
                break
            if not chunk:
                break
            buf += chunk
        if p.poll() is not None and not ready:
            break
    os.close(master)
    return p.wait(10), buf


def test_the_gate_on_a_real_pty_files_the_plan_and_exits_3_without_reading_stdin(gpubox_home):
    code, out = _in_pty(gpubox_home, b"yes\n")
    assert code == 3, out.decode(errors="replace")
    assert b'Type "yes"' not in out and b"APPROVED" not in out
    result = json.loads(out.decode().split("NEEDS ", 1)[1])
    assert result["approve_at"] == ["gpubox ui", "gpubox approve"]
    rec = consent.PendingPlan(DEP, result["plan_hash"]).load()
    assert rec["status"] == "pending"  # the "yes" typed ahead approved nothing
    assert [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))] == [("consent", "needs-approval")]


def test_no_tty_exits_3_and_leaves_a_pending_plan(gpubox_home):
    p = subprocess.run(
        CHILD,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        cwd=REPO,
        env={**os.environ, "HOME": str(gpubox_home)},
        timeout=60,
    )
    assert p.returncode == 3, p.stderr
    result = json.loads(p.stdout.decode().split("NEEDS ", 1)[1])
    assert result["approve_at"] == ["gpubox ui", "gpubox approve"]
    assert consent.PendingPlan(DEP, result["plan_hash"]).path.exists()


def test_a_gated_cli_command_on_a_real_pty_says_where_to_approve(gpubox_home, tmp_path):
    """The real CLI on a terminal: `gpubox stop` with "yes" typed ahead plans, files the plan and exits 3 with the
    needs-approval line, and never shows a card or a prompt."""
    runner = CliRunner()
    r = runner.invoke(
        app, ["init", "--blank", "--dir", str(tmp_path / "hero"), "--json"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 0, r.stderr
    dep = json.loads(r.stdout)["deployment"]
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    deployed(dep)
    argv = [sys.executable, "-m", "gpubox", "stop", "-d", dep, "--no-color"]
    code, out = _in_pty(gpubox_home, b"yes\n", argv, {"TERM": "dumb"})
    text = out.decode(errors="replace")
    assert code == 3, text
    assert (
        f"Needs approval: the stop of {dep} waits until" in text and f"`gpubox approve -d {dep} --command stop`" in text
    ), text
    assert 'Type "yes"' not in text and "  cost:" not in text
    (rec,) = consent.list_pending()
    assert (rec["deployment"], rec["command"], rec["status"]) == (dep, "stop", "pending")


@pytest.mark.parametrize("command", ["stop", "start"])
def test_a_gated_stop_or_start_prints_its_plan_hash_and_no_cost_with_json(gpubox_home, tmp_path, command):
    """What the skill tells the agent a gated stop or start prints (salvage T4 review I1). Neither has a read-only plan
    (`gpubox plan` always plans a deploy), so the agent runs the command itself. With --json it prints four lines:
    `plan` started; `plan` succeeded, whose detail is the command, the plan hash and a count of resources; `consent`
    needs-approval; and the `result`. No cost and no deletes: the card gpubox approve and gpubox ui render shows those."""
    r = CliRunner().invoke(
        app, ["init", "--blank", "--dir", str(tmp_path / "hero"), "--json"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 0, r.stderr
    dep = json.loads(r.stdout)["deployment"]
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    deployed(dep, wake="start")
    p = subprocess.run(
        [sys.executable, "-m", "gpubox", command, "-d", dep, "--json"],
        cwd=REPO,
        env={**os.environ, "HOME": str(gpubox_home)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p.returncode == 3, p.stderr
    lines = [json.loads(x) for x in p.stdout.splitlines()]
    assert [(e["phase"], e["status"]) for e in lines] == [
        ("plan", "started"),
        ("plan", "succeeded"),
        ("consent", "needs-approval"),
        ("result", "needs-approval"),
    ]
    planned, asked, result = lines[1]["detail"], lines[2]["detail"], lines[3]["detail"]
    assert set(planned) == {"command", "plan_hash", "resources"} and planned["command"] == command
    assert isinstance(planned["resources"], int) and planned["resources"] > 0
    assert set(asked) == {"plan_hash", "expires_at", "approve_at"} and asked["plan_hash"] == planned["plan_hash"]
    assert (result["command"], result["deployment"], result["plan_hash"]) == (command, dep, planned["plan_hash"])
    assert result["expires_at"] == asked["expires_at"]
    for word in ("cost", "price", "usd", "delete", "card"):
        assert word not in p.stdout.lower(), word


def _printable(text: str) -> bool:
    return printable(text)


@pytest.mark.parametrize(
    "view",
    [
        {"v": 1, "route": "/predict" + "".join(PLANTS.values()), "examples": [{"text": "Ada"}]},
        {"v": 1, "route": "/predict", "examples": {"a": 1}},  # M2: once a KeyError
        {"v": 1, "route": ["/predict"], "examples": "Ada"},
    ],
    ids=["plants", "examples-not-a-list", "nothing-usable"],
)
def test_starts_card_falls_back_to_the_generic_smoke_and_prints_only_printable_ascii(gpubox_home, tmp_path, view):
    """C1 and M2: `gpubox start` of a deployment from before plans carried a smoke request sends what the indexed app
    dir's playground.json says, which the project (an agent) can write. A view with a plant in its route, or that
    isn't usable (examples not a non-empty list), is the generic smoke: the filed plan's card (what gpubox approve and
    the page print) shows it, in printable ASCII only."""
    runner = CliRunner()
    r = runner.invoke(
        app, ["init", "--blank", "--dir", str(tmp_path / "hero"), "--json"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 0, r.stderr
    dep = json.loads(r.stdout)["deployment"]
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    deployed(dep)
    facts = state.last_plan(dep) or {}
    facts.pop("smoke")  # a deploy from before 2026-10-13
    state.atomic_write_json(state.plan_path(dep), facts)
    (tmp_path / "hero" / "playground.json").write_text(json.dumps(view), encoding="utf-8")
    argv = [sys.executable, "-m", "gpubox", "start", "-d", dep, "--no-color"]
    code, out = _in_pty(gpubox_home, b"", argv, {"TERM": "dumb"})  # gpubox's own output has no styles either
    assert code == 3, out
    (rec,) = consent.list_pending()
    fresh = consent.rendered(rec)  # what gpubox approve and the page show: their own render of it (P6 T2)
    lines, recap = card_view.card_lines(fresh, state.last_plan(dep), state.last_deploy(dep))
    card = "\n".join([*lines, recap])
    assert "smoke request: application/json; body 2 bytes, sha256 44136fa355b3" in card, card
    assert _printable(card) and _printable(out.decode("utf-8", errors="replace")), card


# ---- a person's own AWS profile that asks for a one-time code -----------------------------------------------------
# gpubox never prompts (R10, R9): an assumed-role profile with mfa_serial would have botocore ask for a code with
# getpass, on the terminal (blocking a command an agent runs on a pty) or on stdin (an EOFError without one). gpubox
# refuses it, classified, before any request. Each run is in its own session, so it can never reach the terminal that
# runs the tests; AWS_ENDPOINT_URL is a local port nothing listens on, and the source keys are not keys.
MFA_REFUSAL = "this AWS profile asks for a one-time code at the terminal; gpubox never prompts"
MFA_FIX = (  # N3: true with [aws] profile set too, where botocore ignores exported credentials
    "run `gpubox config set aws.profile <profile>` with a profile that asks for no code (IAM Identity Center, a "
    "credential_process, or stored session credentials); or run `gpubox config unset aws.profile`, pass no --profile, and export the "
    "profile's session credentials before you start gpubox or your agent (aws configure export-credentials "
    "--profile <your profile> --format env prints them)"
)
CTTY = "import fcntl, os, sys, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); os.execv(sys.argv[1], sys.argv[1:])"


def _dead_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _mfa_profile(home: Path, tmp_path: Path) -> dict:
    """A scratch AWS config, never ~/.aws: `mfa` assumes a role from `src` with mfa_serial, and is [aws] profile."""
    config, creds = tmp_path / "aws-config", tmp_path / "aws-credentials"
    config.write_text(
        "[profile src]\nregion = us-east-1\n[profile mfa]\nrole_arn = arn:aws:iam::123456789012:role/gpubox\n"
        "source_profile = src\nmfa_serial = arn:aws:iam::123456789012:mfa/me\nregion = us-east-1\n"
    )
    creds.write_text("[src]\naws_access_key_id = gpubox-test-not-a-key\naws_secret_access_key = not-a-secret\n")
    root = home / ".gpubox"
    root.mkdir(mode=0o700, exist_ok=True)
    (root / "config.toml").write_text('[aws]\nprofile = "mfa"\nregion = "us-east-1"\n')
    return {
        "HOME": str(home),
        "AWS_CONFIG_FILE": str(config),
        "AWS_SHARED_CREDENTIALS_FILE": str(creds),
        "AWS_ENDPOINT_URL": f"http://127.0.0.1:{_dead_port()}",
        "TERM": "dumb",
    }


def _on_its_own_pty(argv: list[str], env: dict, typed: bytes = b"", timeout_s: float = 20) -> tuple[int | None, str]:
    """`argv` in a new session whose controlling terminal is a fresh pty (as a coding agent's pty is): /dev/tty, where
    getpass asks, is that pty. None if it was still running after `timeout_s` (it is then killed, by its PID)."""
    master, slave = os.openpty()
    os.write(master, typed)
    p = subprocess.Popen(
        [sys.executable, "-c", CTTY, *argv],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        cwd=REPO,
        env={**os.environ, **env},
        close_fds=True,
        start_new_session=True,
    )
    os.close(slave)
    buf, deadline = b"", time.time() + timeout_s
    while time.time() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # EIO once the child has exited
                break
            if not chunk:
                break
            buf += chunk
        elif p.poll() is not None:
            break
    os.close(master)
    try:  # the pty can close (EIO) a moment before the process is gone
        return p.wait(max(1.0, deadline - time.time())), buf.decode(errors="replace")
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(10)
        return None, buf.decode(errors="replace")


def _refused(code: int | None, out: str) -> None:
    flat = " ".join(out.split())
    assert code == 10, out[-2000:]  # preflight, within seconds: never left waiting for a code
    assert "Enter MFA code" not in out and "internal" not in flat, out[-2000:]
    assert f"preflight/no-credentials: {MFA_REFUSAL}" in flat and MFA_FIX in flat, out[-2000:]


def test_a_read_on_an_mfa_profile_is_refused_never_prompted_on_a_pty(gpubox_home, tmp_path):
    env = _mfa_profile(gpubox_home, tmp_path)
    _refused(*_on_its_own_pty([sys.executable, "-m", "gpubox", "bootstrap", "status", "--no-color"], env))


def test_a_read_on_an_mfa_profile_with_no_terminal_at_all_is_refused_not_a_crash(gpubox_home, tmp_path):
    """No controlling terminal and stdin /dev/null (an agent's shell): getpass would raise EOFError, an internal
    error. It is the same classified refusal."""
    env = _mfa_profile(gpubox_home, tmp_path)
    p = subprocess.run(
        [sys.executable, "-m", "gpubox", "bootstrap", "status", "--json"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        cwd=REPO,
        env={**os.environ, **env},
        timeout=60,
        start_new_session=True,
    )
    err = json.loads(p.stdout)["error"]
    assert p.returncode == 10 and b"Enter MFA code" not in p.stderr, (p.stdout, p.stderr[-2000:])
    assert (err["class"], err["code"], err["fix"]) == ("preflight", "no-credentials", MFA_FIX)
    assert MFA_REFUSAL in err["cause"]


def test_a_gated_command_on_an_mfa_profile_files_its_plan_and_its_approval_is_refused_never_prompted(
    gpubox_home, tmp_path
):
    """`gpubox stop` plans from the ledger (no AWS call), so it still files its plan and exits 3. Its approval, in
    the person's own terminal, reaches AWS: the operator session's source is the same profile, refused the same way,
    with "yes" typed: nothing is applied and nothing waits for a code."""
    env = _mfa_profile(gpubox_home, tmp_path)
    r = CliRunner().invoke(app, ["init", "--blank", "--dir", str(tmp_path / "hero"), "--json"], env=env)
    assert r.exit_code == 0, r.stderr
    dep = json.loads(r.stdout)["deployment"]
    deployed(dep)
    filed = subprocess.run(
        [sys.executable, "-m", "gpubox", "stop", "-d", dep, "--json"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        cwd=REPO,
        env={**os.environ, **env},
        timeout=60,
        start_new_session=True,
    )
    assert filed.returncode == 3, filed.stderr[-2000:]
    argv = [sys.executable, "-m", "gpubox", "approve", "-d", dep, "--command", "stop", "--no-color"]
    _refused(*_on_its_own_pty(argv, env, typed=b"yes\n"))
    assert not [e for e in read_events(state.events_path(dep)) if e["phase"] == "stop" and e["status"] == "started"]

"""Merge re-review N3: what the deployed app returns or logs (the project writes its code) reaches the person's terminal
only escaped. A load-failed detail, a ModelError message, a log line and a reply that carry OSC 52, a scroll region, a
C1 CSI and a bidi override print as printable ASCII on a real pty, through gpubox events, gpubox invoke's error and
reply, gpubox status's last-apply line and gpubox logs' line printing. On a terminal, gpubox invoke refuses a binary
reply unless --output names a file for it; piped, every reply goes out as its bytes, as before."""

import json
import os
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.events import Emitter
from gpubox.invoke.errors import classify
from tests.harness.helpers import APP_PLANT, APP_PNG as PNG, LOAD_FAILED_BODY, MODEL_ERROR_MESSAGE, printable
from tests.integration.local.test_consent_tty import REPO, _in_pty

CHILD = [sys.executable, "-m", "tests.integration.local.sinks_child"]
PLAIN = {"TERM": "dumb"}  # gpubox's own output has no styles either: any escape on the pty is a planted one


def _text(out: bytes) -> str:
    return out.decode("utf-8", errors="replace")


def test_gpubox_events_prints_an_app_s_load_failure_and_model_error_escaped(gpubox_home, tmp_path):
    """The deploy's (and start's) smoke ends on the app's own words: its load-failed detail or its ModelError message.
    gpubox events (and the deploy's TTY echo, through the same render) prints them escaped."""
    r = CliRunner().invoke(
        app, ["init", "--blank", "--dir", str(tmp_path / "a"), "--json"], env={"HOME": str(gpubox_home)}
    )
    assert r.exit_code == 0, r.stderr
    dep = json.loads(r.stdout)["deployment"]
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    em.emit("smoke", "failed", error=classify(424, "ModelError", LOAD_FAILED_BODY))
    em.emit("smoke", "failed", error=classify(424, "ModelError", MODEL_ERROR_MESSAGE))
    code, out = _in_pty(gpubox_home, b"", [sys.executable, "-m", "gpubox", "events", "-d", dep, "--no-color"], PLAIN)
    text = _text(out)
    flat = " ".join(text.split())  # Rich wraps the long lines at the pty's width
    assert code == 0 and "model-load/load-failed: the model failed to load: boom \\u{001B}]52" in flat, text
    assert "invoke/ModelError: the app refused the request body: " in flat and printable(text), text


ESCAPED = "\\u{001B}]52;c;cHduZWQ="  # the plant's OSC 52, as escape.printable shows it


@pytest.mark.parametrize(
    ("case", "code", "shown"),
    [
        ("report", 14, ESCAPED),  # gpubox invoke's error: the load-failed detail
        ("report-model-error", 15, ESCAPED),  # gpubox invoke's error: the ModelError message
        ("status", 0, ESCAPED),  # gpubox status's fix line
        ("logs", 0, ESCAPED),  # a gpubox logs line
        ("reply-text", 0, ESCAPED),  # gpubox invoke's text reply
        ("reply-json", 0, "\\u001b]52;c;cHduZWQ="),  # gpubox invoke's JSON reply, ensure_ascii
    ],
)
def test_the_cli_prints_what_the_app_said_as_printable_ascii_on_a_terminal(gpubox_home, case, code, shown):
    got, out = _in_pty(gpubox_home, b"", [*CHILD, case], PLAIN)
    text = _text(out)
    assert printable(text) and shown in text, (case, text)
    assert ":smile:" in text, (case, text)  # an emoji code stays as the app wrote it (merge re-review R4)
    assert got == code, (case, text)


def test_a_reply_on_a_terminal_is_escaped_or_refused_and_piped_is_its_bytes(gpubox_home, tmp_path):
    """Like curl: on a terminal, an image (or any reply that isn't text) is refused, with how to get it (--output, or
    a pipe), and nothing of it is printed. --output writes its bytes to the file. Piped, every reply is as before: its
    bytes, and JSON as it came."""
    code, out = _in_pty(gpubox_home, b"", [*CHILD, "reply-binary"], PLAIN)
    text = _text(out)
    assert code == 15 and "invoke/binary-reply: " in text and "--output" in text and printable(text), text
    assert b"PNG" not in out
    target = tmp_path / "reply.png"
    code, out = _in_pty(gpubox_home, b"", [*CHILD, "reply-output", str(target)], PLAIN)
    assert code == 0 and target.read_bytes() == PNG and b"PNG" not in out and printable(_text(out)), out
    assert target.stat().st_mode & 0o777 == 0o600  # the app's bytes, the person's alone
    env = {**os.environ, "HOME": str(gpubox_home)}
    for case, body in (("reply-binary", PNG), ("reply-text", f"text {APP_PLANT}\nsecond line".encode())):
        p = subprocess.run([*CHILD, case], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
        assert p.returncode == 0 and p.stdout == body + b"DONE\n", (case, p.stdout, p.stderr)
    p = subprocess.run([*CHILD, "reply-json"], cwd=REPO, env=env, capture_output=True, timeout=60, check=True)
    assert json.loads(p.stdout.decode().removesuffix("DONE\n")) == {"t": APP_PLANT}
    assert "--output" in CliRunner().invoke(app, ["invoke", "--help"]).stdout


def test_invoke_stream_prints_the_apps_events_escaped_on_a_terminal_and_as_they_came_piped(gpubox_home):
    """Task 11: gpubox invoke --stream on a terminal prints each event's lines through shown() (so the app's OSC 52,
    C1 controls and bidi override print as escapes), each event ending with a blank line; piped, its bytes, event by
    event. Spike V's recorded stream comes out piped exactly as it parsed; one cut short of [DONE] ends with its error
    event and exits 15, naming stream-broken."""
    code, out = _in_pty(gpubox_home, b"", [*CHILD, "stream-planted"], PLAIN)
    text = _text(out)
    assert code == 0 and printable(text) and f"data: text {ESCAPED}" in text and ":smile:" in text, text
    assert "\n\ndata: [DONE]\n\n" in text, text
    env = {**os.environ, "HOME": str(gpubox_home)}
    p = subprocess.run([*CHILD, "stream-planted"], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
    assert p.returncode == 0 and p.stdout == b"data: " + f"text {APP_PLANT}".encode() + b"\n\ndata: [DONE]\n\nDONE\n"
    p = subprocess.run([*CHILD, "stream-recorded"], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
    events = p.stdout.removesuffix(b"DONE\n").split(b"\n\n")[:-1]
    assert p.returncode == 0 and len(events) > 1 and events[-1] == b"data: [DONE]", p.stderr
    assert all(json.loads(e.removeprefix(b"data: ")) for e in events[:-1])
    p = subprocess.run([*CHILD, "stream-cut"], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
    last = json.loads(p.stdout.split(b"\n\n")[-2].removeprefix(b"data: "))
    assert p.returncode == 15 and last["error"]["code"] == "stream-broken", (p.stdout[-500:], p.stderr)
    assert b"invoke/stream-broken" in p.stderr and b"DONE\n" not in p.stdout


def test_invoke_stream_shows_a_terminal_only_the_capped_start_of_a_huge_event(gpubox_home):
    """Fix round 1, M3: as gpubox invoke's reply (SHOW_CAP, merge re-review M4), each streamed event shows a terminal
    at most its first SHOW_CAP characters (lowered here to 100), and says how to get all of it; piped, it all goes."""
    code, out = _in_pty(gpubox_home, b"", [*CHILD, "stream-long"], PLAIN)
    text = _text(out)
    assert code == 0 and "data: " + "a" * 94 in text and "a" * 94 + "b" not in text, text
    assert "the first 100 of 110 characters of this event" in text and "pipe" in text and "data: [DONE]" in text
    env = {**os.environ, "HOME": str(gpubox_home)}
    p = subprocess.run([*CHILD, "stream-long"], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
    assert p.returncode == 0 and b"a" * 94 + b"b" * 10 in p.stdout


@pytest.mark.parametrize(
    "case",
    ["report-json", "status-json", "logs-json", "emit-json"],
)
def test_every_json_printer_is_ascii_on_a_terminal_and_as_before_piped(gpubox_home, case):
    """Merge re-review R2: on a terminal, gpubox's --json printers (invoke's error, status, logs, the deploy and start
    event stream and its result) \\u-escape everything outside ASCII, so the app's C1 controls (a DECSTBM as C1 CSI)
    and bidi overrides never reach it raw. Piped, the JSON is as before: those characters as they are."""
    _, out = _in_pty(gpubox_home, b"", [*CHILD, case], PLAIN)
    text = _text(out)
    assert printable(text) and "\\u009b2J" in text and "\\u202e" in text, (case, text)
    env = {**os.environ, "HOME": str(gpubox_home)}
    p = subprocess.run([*CHILD, case], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
    assert "\x9b2J \u202e" in p.stdout.decode(), (case, p.stdout)


def test_gpubox_events_json_and_a_usage_error_are_printable_with_emoji_codes_kept(gpubox_home, tmp_path):
    """Merge re-review R2 and R4, with the real commands: gpubox events --json on a terminal is ASCII; Rich never turns
    an emoji code in the app's text (or in an argument quoted back by a usage error) into a glyph."""
    r = CliRunner().invoke(
        app, ["init", "--blank", "--dir", str(tmp_path / "a"), "--json"], env={"HOME": str(gpubox_home)}
    )
    dep = json.loads(r.stdout)["deployment"]
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit(
        "smoke", "failed", error=classify(424, "ModelError", LOAD_FAILED_BODY)
    )
    argv = [sys.executable, "-m", "gpubox", "events", "-d", dep, "--no-color"]
    code, out = _in_pty(gpubox_home, b"", [*argv, "--json"], PLAIN)
    assert code == 0 and printable(_text(out)) and "\\u009b2J" in _text(out), out
    code, out = _in_pty(gpubox_home, b"", argv, PLAIN)
    assert code == 0 and ":smile:" in _text(out) and printable(_text(out)), out
    code, out = _in_pty(gpubox_home, b"", [*argv, "--since", ":x: soon"], PLAIN)
    assert code == 2 and ":x: soon" in _text(out) and printable(_text(out)), out


@pytest.mark.parametrize("case", ["status-forged", "logs-forged"])
def test_app_text_never_forges_a_line_of_gpubox_s_own(gpubox_home, case):
    """Merge re-review R3: the app's text goes on one line of gpubox's output, its line breaks escaped (newline, CR,
    VT, FF, NEL, U+2028), so it can't print a fake `fix:` line in gpubox status, a fake last-apply line, or a log line
    with gpubox's own timestamp and source columns."""
    code, out = _in_pty(gpubox_home, b"", [*CHILD, case], PLAIN)
    text = _text(out).removesuffix("DONE\n")
    lines = text.splitlines()
    assert code == 0 and printable(text), text
    if case == "status-forged":  # main's status: the state line and the fix, no last-apply line
        assert [x.split(":", 1)[0] for x in lines] == ["gliner2-base-v1-3fa9c2", "fix"], lines
        assert sum("nothing bills" in x for x in lines) == 1 and "\\u{000A}fix: nothing bills" in lines[1], lines
    else:
        assert len(lines) == 1 and lines[0].startswith("2026-10-14T00:00:00.000Z  app      a"), lines


def test_a_reply_deeper_than_json_reads_is_its_bytes_not_an_internal_error(gpubox_home):
    """Main-sec review I3: a JSON reply nested past what json.loads takes (RecursionError) is bytes like any other:
    piped, it goes out as it came; on a terminal, escaped; never an internal error (exit 1). sinks_child's reply-deep
    reaches the parser's limit with an 8 KB reply, in a small-stack thread."""
    env = {**os.environ, "HOME": str(gpubox_home)}
    p = subprocess.run([*CHILD, "reply-deep"], cwd=REPO, env=env, capture_output=True, timeout=60, check=False)
    assert p.returncode == 0 and p.stdout == b"[" * 4000 + b"]" * 4000 + b"DONE\n", (p.returncode, p.stderr[-500:])
    code, out = _in_pty(gpubox_home, b"", [*CHILD, "reply-deep"], PLAIN)
    assert code == 0 and "internal error" not in _text(out) and printable(_text(out)), _text(out)[-500:]


def test_a_terminal_is_shown_the_first_characters_of_a_long_text_reply(gpubox_home):
    """Merge re-review 2, nit a, and main-sec review M4: a text reply over the cap prints its first characters on a
    terminal, with how to get all of it, so the escaper never runs over a whole 6 MiB reply. sinks_child's reply-long
    lowers the cap to 100 and sends 101 characters, so no big input is escaped here (the human's rule: P6's version
    sent SHOW_CAP + 1 and scanned 1 MiB of output); the real command's cap is SHOW_CAP, 1 MiB, by default."""
    import inspect

    from gpubox.cli.invoke import SHOW_CAP, _print_reply

    assert inspect.signature(_print_reply).parameters["show_cap"].default == SHOW_CAP == 1 << 20
    code, out = _in_pty(gpubox_home, b"", [*CHILD, "reply-long"], PLAIN)
    text = _text(out)
    assert code == 0 and "a" * 100 in text and "ab" not in text and "--output" in text, text

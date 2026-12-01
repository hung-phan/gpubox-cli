"""`gpubox approve` (design 2.2 step 3, 5.4 steps 7 to 12; P6 salvage section 3) on a real pty: one plan, oldest first,
rendered again by approve itself (the record is untrusted: only its identity fields are read), escaped, applied in
this process after "yes", through the one apply path gpubox ui's apply thread runs (consent.PendingPlan.run_claimed: the target's
_approved checks). The temp HOME has no AWS credentials, so a real SageMaker apply stops at the operator assume after
the re-render matched; that proves it applies here and uses the plan up. A stop plans offline from the ledger, so the
real target renders it; stand-in targets that plan offline (tests/harness/stand_in.py) render the rest, and one that writes a
cloud of local files runs a deploy to its end."""

import fcntl
import json
import os
import select
import signal
import subprocess
import sys
import termios
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from gpubox import consent, state, targets
from gpubox.card import lines as card_text, view as card_view
from gpubox.config import APP_FILE, AppConfig, TargetName, UserConfig, load_app, write_app
from gpubox.events import read_events
from gpubox.ledger import Ledger
from gpubox.ship import leases
from gpubox.targets.sagemaker import card as sm_card
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.templates.render import render_app
from tests.harness.helpers import DEP, HERO_SMOKE, OTHER, PLANTS, RECORDS_CHILD, deployed, printable, set_warm
from tests.harness.stand_in import LocalCloud, PlannedTarget, RecordsTarget, file_plan

REPO = Path(__file__).resolve().parents[3]
YES = (b'Type "yes"', b"yes\n")
PLANNED_CHILD = "tests.integration.local.planned_child"
READ_SYSCALL = {"x86_64": "0", "aarch64": "63"}.get(os.uname().machine)  # read(2)'s number in /proc/<pid>/syscall
NOT_YET = b"\n"  # an answer other than yes or no: nothing is decided, and the plan still waits
Answer = bytes | int | Callable[[], bytes]


def _pending_stop(dep: str, home: Path, command="stop") -> dict:
    """A stop plan (or `command`'s) of a serving deployment, rendered and filed as a gated `gpubox stop` files one."""
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\nstack = "gpubox"\n')
    state.put_deployment(dep, {"target": "sagemaker", "state": "serving", "app_dir": str(home / dep)})
    deployed(dep)
    doc = targets.make_plan(command, SageMakerTarget().config_for(command, dep), UserConfig.load(), region="us-east-1")
    return consent.write_pending(doc)


def planned(home: Path, tmp_path: Path, **fields) -> tuple[dict, Path]:
    """A plan of a PlannedTarget with `fields` (tests/harness/stand_in.py), filed as the gate files it, and the file
    planned_child reads them from: gpubox approve run there renders that plan again, to itself."""
    (home / ".gpubox").mkdir(exist_ok=True)
    targets.register(PlannedTarget(**fields))
    try:
        rec = file_plan()
    finally:
        targets.unregister("sagemaker")
    path = tmp_path / "fields.json"
    path.write_text(json.dumps(fields), encoding="utf-8")
    return rec, path


def _controlling_tty() -> None:
    """In the child, after setsid: the pty on stdin becomes its controlling terminal, as a login shell's is, so ^C
    sends it SIGINT."""
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


def _until_it_reads(p: subprocess.Popen, ttys: set[str], deadline: float) -> None:
    """Wait until the child sleeps in read(2) on its terminal, as it does at a prompt, so an interrupt lands on a
    prompt that waits, as a person's does (test_cli_sagemaker's _until_it_reads). Without Linux's /proc: no wait."""
    while READ_SYSCALL is not None and p.poll() is None and time.time() < deadline:
        proc = Path(f"/proc/{p.pid}")
        try:
            st = (proc / "stat").read_text(encoding="latin-1").rsplit(")", 1)[1].split()[0]
            call = (proc / "syscall").read_text(encoding="latin-1").split()
            if st == "S" and call[0] == READ_SYSCALL and str((proc / "fd" / str(int(call[1], 16))).readlink()) in ttys:
                return
        except FileNotFoundError:
            return
        except (OSError, ValueError, IndexError):  # mid-change: look again
            pass
        time.sleep(0.005)


def _approve_on_pty(
    home: Path,
    answers: Sequence[tuple[bytes, Answer]],
    *args: str,
    code: str | None = None,
    module: str = "gpubox",
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """`gpubox approve` (or a test child: `module` with -m, `code` with -c) on a real pty, with the pty's output
    processing off (no ONLCR: every byte read is one the program wrote). Each answer is typed once its prompt shows:
    bytes, a signal (an int, sent once the prompt waits, as a closed terminal's SIGHUP is), or a callable that does
    something first and returns the bytes. The child is killed, by its own Popen, if it outlives the test's wait."""
    master, slave = os.openpty()
    attrs = termios.tcgetattr(slave)
    attrs[1] &= ~termios.ONLCR
    termios.tcsetattr(slave, termios.TCSANOW, attrs)
    ttys = {os.ttyname(slave), "/dev/tty"}
    argv = [*(["-c", code] if code is not None else ["-m", module]), *args]
    if code is None and module == "gpubox":
        argv.insert(2, "approve")
    p = subprocess.Popen(
        [sys.executable, *argv],
        cwd=REPO,
        env={**os.environ, "HOME": str(home), "TERM": "dumb", "AWS_EC2_METADATA_DISABLED": "true", **(env or {})},
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
        start_new_session=True,
        preexec_fn=_controlling_tty,  # noqa: PLW1509  runs between fork and exec of this test's own child only
    )
    os.close(slave)
    buf, todo, deadline = b"", list(answers), time.time() + 60
    try:
        while time.time() < deadline:
            ready, _, _ = select.select([master], [], [], 0.2)
            if ready:
                try:
                    chunk = os.read(master, 65536)
                except OSError:  # EIO once the child has exited
                    break
                if not chunk:
                    break
                buf += chunk
            if todo and todo[0][0] in buf:
                answer = todo.pop(0)[1]
                if isinstance(answer, int) or answer == b"\x03":
                    _until_it_reads(p, ttys, deadline)
                if isinstance(answer, int):
                    os.kill(p.pid, answer)
                else:
                    os.write(master, answer() if callable(answer) else answer)
            if p.poll() is not None and not ready:
                break
        rc = p.wait(15)
    finally:
        os.close(master)
        if p.poll() is None:
            p.kill()
            p.wait(10)
    return rc, buf.decode(errors="replace")


def _consent_events(dep: str) -> list[dict]:
    return [x for x in read_events(state.events_path(dep)) if x["phase"] == "consent"]


def _unmarked(rec: dict) -> dict:
    """A record without the plan-changed mark an approving process writes (fix 3, M-b: consent.CHANGED_MARK)."""
    return {k: v for k, v in rec.items() if k != consent.CHANGED_MARK}


def _flat(out: str) -> str:
    """The output with each run of whitespace as one space: an error's words, however the terminal's width wrapped
    them (handle's report is Rich's, which wraps at the width)."""
    return " ".join(out.split())


def _waits(rc: int, out: str) -> bool:
    return rc == 10 and "preflight/refused: the plan was not approved; it still waits" in _flat(out)


def test_approve_applies_the_oldest_plan_after_yes(gpubox_home):
    """The oldest plan, rendered by approve itself: the header line first, then its card, its (capped) expiry, how
    many more wait, the recap and the prompt; "yes" applies it here through run_claimed."""
    first = _pending_stop(DEP, gpubox_home)
    _pending_stop(OTHER, gpubox_home)
    rc, out = _approve_on_pty(gpubox_home, [YES])
    assert f"gpubox stop {DEP}" in out and "  (1 more waiting)" in out and f"gpubox stop {OTHER}" not in out
    assert f"plan {first['plan_hash'][:12]}" in out  # the 5.5 card's recap line (Task 17)
    lines = out.splitlines()
    head = lines.index(card_view.HEADER_LINE)  # P6 salvage T2: the header line, on its own, right above the card
    assert lines[head + 1] == f"gpubox stop {DEP}" and f"  expires:   {first['expires_at']}" in lines
    assert lines.index(f"  expires:   {first['expires_at']}") < next(i for i, x in enumerate(lines) if "1 more" in x)
    assert "boundary" not in out.lower() and "agent box" not in out  # P6 salvage: no source or boundary words
    assert rc == 10 and "preflight/no-credentials" in out, out  # the operator assume failed: no credentials here
    assert _flat(out).count("preflight/no-credentials") == 1, out  # its event's lines only, not again (trial 23)
    e = _consent_events(DEP)
    assert [(x["status"], x["detail"].get("via")) for x in e[-2:]] == [("succeeded", "approve"), ("failed", None)]
    assert not consent.PendingPlan(DEP, first["plan_hash"]).path.exists()  # used up: its approval is spent
    assert [r["deployment"] for r in consent.list_pending()] == [OTHER]  # the other plan still waits
    consent.ApplyLock(DEP).acquire().release()  # the lock went with the run


def test_no_refuses_and_anything_else_leaves_it_waiting(gpubox_home):
    rec = _pending_stop(DEP, gpubox_home)
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', b"maybe\n")])
    assert _waits(rc, out), out  # review (d): it ends like a refusal (exit 10), but nothing is decided
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == rec  # untouched: same nonce, still pending
    assert _consent_events(DEP) == []  # and nothing is written: an agent following the events keeps waiting
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', b"no\n")])
    assert rc == 10 and "preflight/refused" in out and not consent.PendingPlan(DEP, rec["plan_hash"]).path.exists()
    last = read_events(state.events_path(DEP))[-1]
    assert (last["phase"], last["error"]["code"], last["detail"]["via"]) == ("consent", "refused", "approve")
    assert last["error"]["cause"] == f"plan {rec['plan_hash'][:12]} was refused in gpubox approve"


def test_a_record_planted_after_its_render_shows_nothing_of_the_plant(gpubox_home):
    """A record whose plan an agent changed after its render (a bidi override in a request's name: the plan no longer
    matches its hash) is refused plan-changed before anything of it shows: neither the plant nor its escape reaches the
    terminal, and the record stays as it is (P6 salvage section 3: approve shows its own render, never the record).
    Fix 1: nothing is rendered for it (N2), and its one plan-changed event says so to the agent (I2), with gpubox's
    words only."""
    rec = _pending_stop(DEP, gpubox_home)
    stored = consent.PendingPlan(DEP, rec["plan_hash"]).load()
    rlo = chr(0x202E)
    for key in ("resources", "requests"):
        stored["plan"][key][0]["name"] = f"gpubox-{DEP}{rlo}txt.exe"
    state.atomic_write_json(consent.PendingPlan(DEP, rec["plan_hash"]).path, stored)
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', b"maybe\n")])
    assert rc == 10 and "preflight/plan-changed" in out, out
    assert rlo not in out and "202E" not in out and "txt.exe" not in out and 'Type "yes"' not in out
    assert "no longer has the hash it was filed under" in _flat(out), out
    marked = consent.PendingPlan(DEP, rec["plan_hash"]).load()
    assert {k: v for k, v in marked.items() if k != consent.CHANGED_MARK} == stored  # fix 3: marked, else as it was
    (event,) = _consent_events(DEP)
    assert (event["status"], event["error"]["code"], event["detail"]["via"]) == ("failed", "plan-changed", "approve")
    assert "txt.exe" not in json.dumps(event) and "202E" not in json.dumps(event)


def test_a_plans_plants_reach_the_terminal_escaped(gpubox_home, tmp_path):
    """N6, merge review C1, on a real pty: a plan whose project-written fields carry every plant (cursor-up and erase,
    a bare CR, OSC 52, a bidi override, a C1 CSI): the smoke request's headers (from the app's [invoke], which an agent
    can write), a warning, the instance type. Approve renders it again (a stand-in target that plans offline from those
    fields: a real deploy's render needs AWS, which this suite never reaches), and the person's terminal gets
    printable ASCII only, so the card can't be redrawn after it prints, and the clipboard isn't set; "no" refuses it."""
    plants = "".join(PLANTS.values())
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    smoke = {**HERO_SMOKE, "custom_attributes": f"route=/predict{plants}", "accept": f"application/json{plants}"}
    rec, fields = planned(
        gpubox_home,
        tmp_path,
        smoke=smoke,
        instance_type=f"ml.c7i.xlarge{plants}",
        warnings=[{"code": "invoke-defaults", "message": f"playground.json says {plants}"}],
    )
    rc, out = _approve_on_pty(
        gpubox_home, [(b'Type "yes"', b"no\n")], str(fields), "approve", "--no-color", module=PLANNED_CHILD
    )
    assert rc == 10 and "preflight/refused" in out, out
    assert printable(out), out
    assert "accept application/json\\u{001B}[2A\\u{001B}[2K\\u{000D}\\u{001B}]52;c;cHduZWQ=\\u{001B}\\\\" in out
    assert "\\u{202E}\\u{009B}2J" in out and "warning invoke-defaults: playground.json says \\u{001B}" in out
    assert not consent.PendingPlan(DEP, rec["plan_hash"]).path.exists()


# What an agent can change in a record without changing its hash (none of it is hashed): gpubox approve shows the plan
# it renders itself, so none of it reaches the person (P6 salvage section 3).
HAND_EDITS = {
    "warnings removed": lambda rec: rec["plan"].update(warnings=[]),
    "idle_tail shrunk": lambda rec: rec["plan"].update(idle_tail={"to_zero_copies_s": 1, "to_zero_instances_s": 2}),
    "plan.resources rewritten": lambda rec: rec["plan"].update(
        resources=[{"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "none"}]
    ),
    "a source added": lambda rec: rec.update(source="terminal"),
}
WARNING = {"code": "redeploy-outage", "message": "the inference component is recreated, so requests fail"}
TAIL = IDLE_TAIL_CPU  # the product's own tail, never re-typed here


def test_a_hand_edited_record_changes_nothing_gpubox_approve_shows(gpubox_home, tmp_path):
    """The brief's first T2 test, for the terminal: with the record's warnings removed, its idle_tail shrunk, its
    plan.resources rewritten or a `source` added, gpubox approve's output is byte-identical to the unedited run's."""
    rec, fields = planned(gpubox_home, tmp_path, warnings=[WARNING], idle_tail=TAIL)
    path = consent.PendingPlan(DEP, rec["plan_hash"]).path
    answers, run = [(b'Type "yes"', NOT_YET)], (str(fields), "approve", "--no-color")
    rc, unedited = _approve_on_pty(gpubox_home, answers, *run, module=PLANNED_CHILD)
    assert _waits(rc, unedited), unedited
    lines = unedited.splitlines()
    assert f"  {card_text.warning_line(WARNING)}" in lines and f"  {sm_card.idle_line(rec['plan'])}" in lines
    assert any(x.startswith("    create  endpoint ") and x.endswith(f" gpubox-{DEP}") for x in lines), lines
    for name, edit in HAND_EDITS.items():
        edited = json.loads(json.dumps(rec))
        edit(edited)
        state.atomic_write_json(path, edited)
        rc, out = _approve_on_pty(gpubox_home, answers, *run, module=PLANNED_CHILD)
        assert (rc, out) == (10, unedited), name
    assert _consent_events(DEP) == []


def test_a_plan_whose_fresh_render_differs_is_refused_plan_changed(gpubox_home):
    """Section 3: when the render approve makes isn't the plan filed (what is deployed changed since: here gpubox's
    record of the deploy now names another instance type, so a stop plans another plan), approve refuses plan-changed
    before it shows a card or asks anything, naming the field that differs (M7). Fix round 1, I2: that first finding
    writes the plan's one `consent failed plan-changed` event (via approve, fix "plan again"), so an agent's
    `gpubox events --follow`, started before, ends on it; approve again finds it again and writes no second one. The
    record still waits (the agent's new plan of the command supersedes it)."""
    rec = _pending_stop(DEP, gpubox_home)
    last = state.last_plan(DEP)
    assert last is not None
    state.atomic_write_json(state.plan_path(DEP), {**last, "instance_type": "ml.g6.xlarge"})
    follow = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "events", "-d", DEP, "--follow", "--json"],
        cwd=REPO,
        env={**os.environ, "HOME": str(gpubox_home)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        rc, out = _approve_on_pty(gpubox_home, [YES])
        followed, _ = follow.communicate(timeout=60)
    finally:
        if follow.poll() is None:  # only the follow this test started, by its handle
            follow.kill()
            follow.wait(10)
    cause = (
        f"the stop plan your agent filed (plan {rec['plan_hash'][:12]}) isn't the plan gpubox renders for it now: its "
        "instance_type differs"
    )
    assert rc == 10 and "preflight/plan-changed" in out and "fix: ask your agent to plan again" in _flat(out), out
    assert cause in _flat(out)
    assert 'Type "yes"' not in out and "  cost:" not in out and card_view.HEADER_LINE not in out
    assert follow.returncode == 0, followed
    ended = json.loads(followed.splitlines()[-1])
    assert (ended["phase"], ended["status"], ended["detail"]) == (
        "consent",
        "failed",
        {"plan_hash": rec["plan_hash"], "via": "approve"},
    )
    assert (ended["error"]["code"], ended["error"]["cause"], ended["error"]["fix"]) == (
        "plan-changed",
        cause,
        "plan again",
    )
    rc, out = _approve_on_pty(gpubox_home, [YES])
    assert rc == 10 and "preflight/plan-changed" in out, out
    assert _consent_events(DEP) == [ended]  # exactly one, however often it is found
    # fix 3: marked plan-changed, else as filed
    assert _unmarked(consent.PendingPlan(DEP, rec["plan_hash"]).load()) == rec


def test_with_json_a_plan_changed_since_its_filing_ends_with_its_result_line(gpubox_home, tmp_path):
    """The same refusal with --json, for a plan whose target now plans it differently (the stand-in's price moved): the
    last stdout line is the failed result naming the plan's own command, and the plan still waits."""
    price = {"usd": 0.1, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    rec, fields = planned(gpubox_home, tmp_path, price_per_hour=price)
    fields.write_text(json.dumps({"price_per_hour": {**price, "usd": 0.2}}), encoding="utf-8")
    rc, out = _approve_on_pty(gpubox_home, [YES], str(fields), "approve", "--json", module=PLANNED_CHILD)
    assert rc == 10 and 'Type "yes"' not in out, out
    result = _json_lines(out)[-1]
    assert (result["status"], result["error"]["code"], result["detail"]) == (
        "failed",
        "plan-changed",
        {"command": "deploy", "via": "approve"},
    )
    assert result["error"]["cause"].endswith(": its price_per_hour differs")
    assert _unmarked(consent.PendingPlan(DEP, rec["plan_hash"]).load()) == rec
    assert [(x["status"], x["error"]["code"]) for x in _consent_events(DEP)] == [("failed", "plan-changed")]


def _records_deploy(home: Path, tmp_path: Path) -> tuple[dict, LocalCloud]:
    """A deploy of a blank app, planned by the stand-in that writes a cloud of local files (tests/harness/stand_in.py
    RecordsTarget) and filed as the gate files it; run approve on it through RECORDS_CHILD with the cloud's root."""
    hero = tmp_path / "proj" / "hero"
    render_app(hero)
    write_app(hero / APP_FILE, AppConfig(DEP, "hero", "", "", "", TargetName.SAGEMAKER, "us-east-1"))
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(hero)})
    cloud = LocalCloud(tmp_path / "cloud")
    targets.register(RecordsTarget(cloud))
    try:
        doc = targets.make_plan(
            "deploy", load_app(hero / APP_FILE), UserConfig.load(), region="us-east-1", app_dir=hero
        )
    finally:
        targets.unregister("sagemaker")
    consent.write_pending(doc)
    return doc, cloud


def test_a_record_whose_command_changed_since_its_card_showed_runs_nothing(gpubox_home, tmp_path):
    """Fix round 1, I1: approve shows a deploy's card; before "yes" the agent edits the record's command to `down`
    (not hashed, and what decides apply or teardown). The claim finds the record damaged (its command isn't its
    plan's), so nothing runs: the stand-in's cloud stays empty, nothing is written, and the record is as the agent
    left it."""
    doc, cloud = _records_deploy(gpubox_home, tmp_path)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path

    def edited() -> bytes:
        rec = json.loads(path.read_text(encoding="utf-8"))
        state.atomic_write_json(path, {**rec, "command": "down"})
        return b"yes\n"

    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', edited)], str(cloud.root), "approve", module=RECORDS_CHILD)
    assert f"gpubox deploy {DEP}" in out  # the card it showed
    assert rc == 10 and "preflight/damaged-record" in out and "its command isn't its plan's" in _flat(out), out
    assert cloud.live() == set() and read_events(state.events_path(DEP)) == []
    assert json.loads(path.read_text(encoding="utf-8"))["command"] == "down"
    consent.ApplyLock(DEP).acquire().release()


def test_a_renders_refusal_quoting_the_record_reaches_the_terminal_escaped_and_capped(gpubox_home, tmp_path):
    """Fix round 1, M1: a forged deploy record (its hash recomputed, as an agent can) whose instance type is a bidi
    override and 5000 characters. The real SageMaker target's render refuses it offline (instance-not-allowed),
    quoting it; approve prints that refusal as printable ASCII, cut to its start, its end and its length."""
    from tests.harness.helpers import sample_doc

    hero = tmp_path / "proj" / "hero"
    render_app(hero)
    write_app(hero / APP_FILE, AppConfig(DEP, "hero", "", "", "", TargetName.SAGEMAKER, "us-east-1"))
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(hero)})
    plant = "ml.c7i.xlarge" + chr(0x202E) + "exe.txt" + "A" * 5000
    consent.write_pending(sample_doc(instance_type=plant))
    rc, out = _approve_on_pty(gpubox_home, [YES], "--no-color")
    assert rc == 10 and "preflight/instance-not-allowed" in out, out
    assert printable(out) and "\\u{202E}" in out and "A" * 600 not in out and "characters)" in _flat(out), out
    assert 'Type "yes"' not in out and _consent_events(DEP) == []


PROMPT = (b'Type "', NOT_YET)  # the first prompt, whichever it is, answered so that nothing is decided


def _damaged(dep: str, rec: dict, n: int) -> list[Path]:
    """`n` damaged records in `dep`'s pending folder, each named by a plan hash (so refusable): `rec` edited to name
    another deployment, as an agent's loop that writes bad records leaves them."""
    paths = [state.pending_dir(dep) / f"{i + 1:064x}.json" for i in range(n)]
    for p in paths:
        state.atomic_write_json(p, {**rec, "deployment": OTHER})
    return paths


def _lines_with(out: str, word: str) -> list[str]:
    return [x for x in out.splitlines() if word in x]


def test_a_damaged_record_is_never_shown_and_approve_says_it_skipped_it(gpubox_home):
    """Each identity check (consent.PendingPlan.check_record): a record that fails one is damaged. gpubox approve shows none of
    it, not even its file's name (an agent chose it): one line counts what it skipped (fix 4, N-1), below the next
    sound plan's card and its count of plans waiting, and above the recap, so the recap stays right above the prompt."""
    rec = _pending_stop(DEP, gpubox_home)
    other = _pending_stop(OTHER, gpubox_home)
    _pending_stop("next-0a1b2c", gpubox_home)
    path = consent.PendingPlan(DEP, rec["plan_hash"]).path
    state.atomic_write_json(path, {**rec, "deployment": OTHER})  # filed under DEP's folder, naming another
    rc, out = _approve_on_pty(gpubox_home, [PROMPT])
    assert _waits(rc, out) and f"gpubox stop {OTHER}" in out and f"gpubox stop {DEP}" not in out, out
    note = (
        "  1 damaged request skipped: gpubox shows and applies none of it (gpubox approve --refuse-damaged removes it)"
    )
    lines = out.splitlines()
    assert _lines_with(out, "damaged") == [note] and lines.index(note) == lines.index("  (1 more waiting)") + 1
    assert lines.index(note) > lines.index(card_view.HEADER_LINE) and 'Type "yes"' in lines[lines.index(note) + 2]
    assert consent.PendingPlan(OTHER, other["plan_hash"]).load() == other and path.exists()
    rc, out = _approve_on_pty(gpubox_home, [], "-d", DEP)
    assert rc == 10 and "no plan waits for approval for" in _flat(out) and _lines_with(out, "damaged") == [note], out
    rc, out = _approve_on_pty(gpubox_home, [PROMPT], "-d", OTHER)  # -d: that deployment's folder only
    assert _waits(rc, out) and "damaged" not in out, out
    assert _consent_events(DEP) == []
    third = "third-0a1b2c"  # a file an agent named to forge a card row: none of it reaches the terminal
    (state.pending_dir(third) / "  cost:\x1b[2Ax.json").write_text("{not json", encoding="utf-8")
    rc, out = _approve_on_pty(gpubox_home, [], "-d", third)
    assert rc == 10 and "no plan waits for approval for third-0a1b2c" in _flat(out), out
    note = "  1 damaged request skipped: gpubox shows and applies none of it (it goes 30 minutes after it was written)"
    assert _lines_with(out, "damaged") == [note] and "cost" not in out and printable(out), out


def test_forty_damaged_requests_never_delay_the_real_card(gpubox_home):
    """Fix 4, N-1: gpubox approve never asks about a damaged request. Forty of them in the plan's own folder (so -d
    can't leave them out) are one line, their count, and the first prompt is the real plan's own; nothing of them is
    decided or written."""
    rec = _pending_stop(DEP, gpubox_home)
    paths = _damaged(DEP, rec, 40)
    rc, out = _approve_on_pty(gpubox_home, [PROMPT])
    assert _waits(rc, out) and f"gpubox stop {DEP}" in out and out.count('Type "') == 1, out
    note = "  40 damaged requests skipped: gpubox shows and applies none of them (gpubox approve --refuse-damaged "
    assert _lines_with(out, "damaged") == [f"{note}removes them)"]
    assert all(p.exists() for p in paths) and _consent_events(DEP) == []
    assert _unmarked(consent.PendingPlan(DEP, rec["plan_hash"]).load()) == rec


def test_refuse_damaged_refuses_them_then_shows_the_real_card(gpubox_home):
    """Fix 4, N-1: the person's one opt-in refusal: gpubox approve --refuse-damaged refuses every damaged request a
    refusal can name (its file named by a plan hash), in the -d deployment's folder when given, each by its folder and
    file name with its `consent failed refused` under that folder, says so in one line, and goes on to the oldest real
    plan's card. What it can't name stays, counted, and goes at its TTL."""
    rec = _pending_stop(DEP, gpubox_home)
    paths = _damaged(DEP, rec, 3)
    junk = state.pending_dir(DEP) / "junk.json"
    junk.write_text("{not json", encoding="utf-8")
    rc, out = _approve_on_pty(gpubox_home, [], "--refuse-damaged", "-d", OTHER)  # another folder: nothing of DEP's
    assert rc == 10 and "no plan waits for approval for" in _flat(out) and all(p.exists() for p in paths), out
    assert _lines_with(out, "damaged") == ["  no damaged request to refuse"], out
    with consent.ApplyLock(DEP):  # fix 4, N-2: while an apply of DEP runs, each is left, in the refusal's own words
        rc, out = _approve_on_pty(gpubox_home, [PROMPT], "--refuse-damaged")
    assert _waits(rc, out) and all(p.exists() for p in paths) and _consent_events(DEP) == [], out
    left = f"  left a damaged request of {DEP}: an apply for {DEP} is running, so its damaged pending record "
    lefts = _lines_with(out, "left a damaged")
    assert len(lefts) == 3 and all(x.startswith(left) for x in lefts), out
    note = "  4 damaged requests skipped: gpubox shows and applies none of them (gpubox approve --refuse-damaged "
    assert {f"{note}removes 3 of them)", "  refused 0 damaged requests"} <= set(out.splitlines()), out
    rc, out = _approve_on_pty(gpubox_home, [PROMPT], "--refuse-damaged")
    assert _waits(rc, out) and f"gpubox stop {DEP}" in out and out.count('Type "') == 1, out
    note = "  1 damaged request skipped: gpubox shows and applies none of it (it goes 30 minutes after it was written)"
    assert _lines_with(out, "damaged") == ["  refused 3 damaged requests: gpubox removed their files", note], out
    assert not any(p.exists() for p in paths) and junk.exists()
    events = _consent_events(DEP)
    assert sorted(e["detail"]["plan_hash"] for e in events) == sorted(p.stem for p in paths)
    assert {(e["status"], e["error"]["code"], e["detail"]["via"]) for e in events} == {("failed", "refused", "approve")}
    assert _consent_events(OTHER) == [] and _unmarked(consent.PendingPlan(DEP, rec["plan_hash"]).load()) == rec


# gpubox approve on the pty, where the damaged record named by argv[1] is gone just before its refusal (gpubox ui's
# Refuse, or the sweep, took it meanwhile): python -c GONE_CHILD <file stem> <gpubox args...>.
GONE_CHILD = """
import sys
from gpubox import cli, consent

gone, refuse = sys.argv[1], consent.PendingPlan.refuse


def gone_first(self, **kwargs):
    if self.plan_hash == gone:
        self.path.unlink()
    return refuse(self, **kwargs)


consent.PendingPlan.refuse = gone_first
sys.argv = ["gpubox", *sys.argv[2:]]
cli.main()
"""


def test_a_damaged_request_gone_before_its_refusal_lets_approve_go_on(gpubox_home):
    """Fix 4, Nit 3: a damaged request that is gone by the time gpubox approve --refuse-damaged refuses it is counted
    as gone, never an error: approve refuses the rest and goes on to the real plan's card."""
    rec = _pending_stop(DEP, gpubox_home)
    first, second = _damaged(DEP, rec, 2)
    rc, out = _approve_on_pty(gpubox_home, [PROMPT], first.stem, "approve", "--refuse-damaged", code=GONE_CHILD)
    assert _waits(rc, out) and f"gpubox stop {DEP}" in out, out
    assert _lines_with(out, "damaged") == ["  refused 1 damaged request: gpubox removed its file; 1 was already gone"]
    assert not first.exists() and not second.exists()
    assert [e["detail"]["plan_hash"] for e in _consent_events(DEP)] == [second.stem]


def test_an_interrupt_while_refusing_damaged_requests_lands_once_the_refusal_is_made(gpubox_home):
    """Fix 4, N-1: each refusal of --refuse-damaged is one step no signal cuts: a Ctrl-C once its event is written
    waits until its file is gone too, then ends approve with its interrupted words; the real plan still waits."""
    rec = _pending_stop(DEP, gpubox_home)
    (path,) = _damaged(DEP, rec, 1)
    rc, out = _approve_on_pty(
        gpubox_home, [], "refusing", str(int(signal.SIGINT)), "approve", "--refuse-damaged", code=GAP_CHILD
    )
    assert rc == 1 and "\ninternal/interrupted: gpubox approve was interrupted" in out and 'Type "' not in out, out
    assert not path.exists() and [(e["status"], e["error"]["code"]) for e in _consent_events(DEP)] == [
        ("failed", "refused")
    ]
    assert _unmarked(consent.PendingPlan(DEP, rec["plan_hash"]).load()) == rec


def test_approve_needs_a_tty_and_a_plan(gpubox_home):
    rec = _pending_stop(DEP, gpubox_home)
    p = subprocess.run(
        [sys.executable, "-m", "gpubox", "approve"],
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env={**os.environ, "HOME": str(gpubox_home)},
        timeout=60,
    )
    assert p.returncode == 10 and b"no-tty" in p.stderr and b"gpubox stop" not in p.stderr
    fix = "fix: run it in your own terminal, not through your agent (and not with Claude Code's `!`)"  # section 3
    assert fix in _flat(p.stderr.decode()) and card_view.HEADER_LINE.encode() not in p.stderr
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == rec
    consent.PendingPlan(DEP, rec["plan_hash"]).refuse(via="ui")
    rc, out = _approve_on_pty(gpubox_home, [YES])
    assert rc == 10 and "preflight/no-pending-plan: no plan waits for approval" in _flat(out), out
    assert 'Type "yes"' not in out


def test_approve_picks_by_deployment_and_command(gpubox_home):
    _pending_stop(DEP, gpubox_home)
    other = _pending_stop(OTHER, gpubox_home)
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', NOT_YET)], "-d", OTHER)
    assert _waits(rc, out) and f"gpubox stop {OTHER}" in out and f"gpubox stop {DEP}" not in out, out
    assert "more waiting" not in out
    assert consent.PendingPlan(OTHER, other["plan_hash"]).load() == other
    rc, out = _approve_on_pty(gpubox_home, [YES], "--command", "start")
    assert rc == 10 and "no plan waits for approval for a start" in _flat(out), out
    rc, out = _approve_on_pty(gpubox_home, [YES], "-d", "third-0a1b2c")
    assert rc == 10 and "no plan waits for approval for third-0a1b2c" in _flat(out), out
    rc, out = _approve_on_pty(gpubox_home, [YES], "-d", OTHER, "--command", "down")
    assert rc == 10 and f"no plan waits for approval for a down of {OTHER}" in _flat(out), out
    rc, out = _approve_on_pty(gpubox_home, [YES], "--command", "rotate")
    assert rc == 2 and "Invalid value for '--command'" in out, out
    rc, out = _approve_on_pty(gpubox_home, [YES], "--profile", "elsewhere")
    assert rc == 2 and "drop --profile" in _flat(out), out  # the apply assumes as [aws] profile, as gpubox ui's does
    assert len(consent.list_pending()) == 2


def test_command_picks_its_plan_past_an_older_plan_of_another_command(gpubox_home):
    """Review N3: --command skips an older plan of another command and shows the one it names, and counts only its
    own command's plans as waiting after it."""
    stop = _pending_stop(DEP, gpubox_home)  # the older plan
    start = consent.write_pending(
        targets.make_plan("start", SageMakerTarget().config_for("start", DEP), UserConfig.load(), region="us-east-1")
    )
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', NOT_YET)], "--command", "start")
    assert _waits(rc, out) and f"gpubox start {DEP}" in out and f"gpubox stop {DEP}" not in out, out
    assert f"plan {start['plan_hash'][:12]}" in out and "more waiting" not in out
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', NOT_YET)])  # no filter: the older one, and one more
    assert _waits(rc, out) and f"gpubox stop {DEP}" in out and f"plan {stop['plan_hash'][:12]}" in out, out
    assert "  (1 more waiting)" in out


# Salvage T2 fix round 2 (t2-rereview-1.md): R1, R2.


@pytest.mark.parametrize("events", ["corrupt", "unwritable"])
def test_a_corrupt_events_file_leaves_approves_plan_changed_as_it_is(gpubox_home, events):
    """R1: the agent edited its record's own plan, and its deployment's events hold a line that isn't JSON
    (`corrupt`) or can't be written at all (`unwritable`: the file is a folder). gpubox approve still refuses
    plan-changed (exit 10), never an internal error of the plan's. Corrupt, the one event is still appended (fix 3);
    unwritable, the person's terminal gets one plain line saying so, with its traceback ID and no traceback (Nit b)."""
    rec = _pending_stop(DEP, gpubox_home)
    path = consent.PendingPlan(DEP, rec["plan_hash"]).path
    state.atomic_write_json(path, {**rec, "plan": {**rec["plan"], "warm_s": 2 * 3600}})
    if events == "corrupt":
        state.events_path(DEP).write_text("{not json\n", encoding="utf-8")
    else:
        state.events_path(DEP).mkdir()
    rc, out = _approve_on_pty(gpubox_home, [YES])
    assert rc == 10 and "preflight/plan-changed" in out and 'Type "yes"' not in out, out
    logged = [line for line in out.splitlines() if "couldn't write the plan-changed event" in line]
    if events == "corrupt":
        lines = state.events_path(DEP).read_text(encoding="utf-8").splitlines()
        assert lines[0] == "{not json" and len(lines) == 2 and logged == [], out
    else:
        assert len(logged) == 1 and "internal error" in logged[0] and "Traceback" not in out, out


def _replan(hero: Path, cloud: LocalCloud) -> dict:
    """The agent's `gpubox deploy` again: its plan made by the same stand-in from the project as it is now, filed as
    the gate files it."""
    targets.register(RecordsTarget(cloud))
    try:
        doc = targets.make_plan(
            "deploy", load_app(hero / APP_FILE), UserConfig.load(), region="us-east-1", app_dir=hero
        )
    finally:
        targets.unregister("sagemaker")
    return consent.write_pending(doc)


@pytest.mark.parametrize("edited", ["record", "project"])
def test_once_the_agent_plans_again_approve_shows_the_fresh_card_and_applies_it(gpubox_home, tmp_path, edited):
    """R2, in gpubox approve. `record`: the agent edited its pending record's own plan (it no longer has its hash).
    `project`: the agent edited the project's gpubox.toml after it filed the plan, so approve's render isn't that plan
    (its warm_s differs), then put it back. Either way approve refuses plan-changed, with the one event; then the
    agent plans again, to the same hash, and approve shows the fresh card and applies it on "yes" (fix 3, M-b: a new
    filing for the edited record, the same filing for the unchanged plan)."""
    doc, cloud = _records_deploy(gpubox_home, tmp_path)
    hero, path = Path(doc["app_dir"]), consent.PendingPlan(DEP, doc["plan_hash"]).path
    rec = json.loads(path.read_text(encoding="utf-8"))
    if edited == "record":
        state.atomic_write_json(path, {**rec, "plan": {**rec["plan"], "warm_s": 2 * 3600}})
    else:
        set_warm(hero, "2h")
    rc, out = _approve_on_pty(gpubox_home, [YES], str(cloud.root), "approve", module=RECORDS_CHILD)
    assert rc == 10 and "preflight/plan-changed" in out and 'Type "yes"' not in out, out
    if edited == "project":
        assert "its warm_s differs" in _flat(out), out
        set_warm(hero, "4h")  # as it was filed
    again = _replan(hero, cloud)  # fix 3, M-b: the edited record is filed afresh; the unchanged plan keeps its filing
    assert (again["plan_hash"], again["nonce"] == rec["nonce"]) == (doc["plan_hash"], edited == "project")
    rc, out = _approve_on_pty(gpubox_home, [YES], str(cloud.root), "approve", module=RECORDS_CHILD)
    assert rc == 0 and f"gpubox deploy {DEP}" in out and card_view.HEADER_LINE in _flat(out), out
    assert cloud.live() and not path.exists()
    codes = [(x["status"], (x.get("error") or {}).get("code")) for x in _consent_events(DEP)]
    ended = [("failed", "superseded")] if edited == "record" else []
    assert codes == [("failed", "plan-changed"), *ended, ("succeeded", None)], codes


@pytest.mark.parametrize("interrupt", [b"\x03", signal.SIGTERM, signal.SIGHUP], ids=["ctrl-c", "sigterm", "sighup"])
def test_an_interrupt_at_the_prompt_leaves_the_plan_waiting(gpubox_home, interrupt):
    """Controller ruling: Ctrl-C at approve's prompt (or a closed terminal's SIGHUP, or SIGTERM) leaves the plan
    waiting, its record and nonce untouched, and writes no consent failure: nothing was approved, so an agent
    following the events keeps waiting for the person. The words say so."""
    rec = _pending_stop(DEP, gpubox_home)
    before = read_events(state.events_path(DEP))
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', interrupt)])
    assert rc == 1, out
    assert "\ninternal/interrupted: gpubox approve was interrupted" in out, out  # on its own line, not the prompt's
    assert "the plan was not approved; nothing was applied, and the plan still waits" in _flat(out), out
    assert "fix: run gpubox approve again, or approve it in gpubox ui" in _flat(out)  # review R4: no "gpubox tab"
    assert read_events(state.events_path(DEP)) == before
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == rec
    consent.ApplyLock(DEP).acquire().release()


# A gpubox approve that gets a real signal at one point of a decision: once the approval is on record (`consent
# succeeded`), inside begin_apply's emit after the line landed (`appended`), as that emit returns (`claiming`: before
# the claim), or as begin_apply returns (`claimed`); once a refusal is written, inside its emit (`refusing`: before the
# record goes) or as PendingPlan.refuse returns (`refused`). `unrecordable` sends no signal: once `consent succeeded` has
# landed it makes the plan's pending folder and the events record read-only for real, so neither the claim nor its own
# `consent failed` can be written (review minor 2). `python -c GAP_CHILD <where> <signal number, or 0> <gpubox
# args...>`.
GAP_CHILD = """
import os, signal, sys
from gpubox import cli, consent, ndjson, state
from gpubox.events import Emitter

where, sig = sys.argv[1], int(sys.argv[2])  # 0: no signal (chmod-events)
emit, append = Emitter.emit, ndjson.append
begin_apply, refuse = consent.PendingPlan.begin_apply, consent.PendingPlan.refuse


def is_(record, phase, status, code=None):
    if not isinstance(record, dict) or (record.get("phase"), record.get("status")) != (phase, status):
        return False
    return code is None or (record.get("error") or {}).get("code") == code


def emit_then_signal(self, *args, **kwargs):
    e = emit(self, *args, **kwargs)
    if where == "claiming" and is_(e, "consent", "succeeded"):
        signal.raise_signal(sig)  # handled as this call returns: before begin_apply writes its claim
    return e


def append_then_signal(events, record, **kwargs):
    out = append(events, record, **kwargs)
    if where == "appended" and is_(record, "consent", "succeeded"):
        signal.raise_signal(sig)  # the line has landed; emit hasn't returned (em.last isn't set yet)
    if where == "refusing" and is_(record, "consent", "failed", "refused"):
        signal.raise_signal(sig)  # the refusal is written; its record isn't deleted yet
    if where == "unrecordable" and is_(record, "consent", "succeeded"):
        os.chmod(events, 0o400)  # the claim's own `consent failed` can't be written: EACCES, for real
        os.chmod(state.pending_dir(record["deployment"]), 0o500)  # nor can its record: EACCES, for real
    return out


def begin_then_signal(self, **kwargs):
    out = begin_apply(self, **kwargs)
    if where == "claimed-unusable":  # the plan can't be used up: a file stands where its pending folder was
        pdir = state.pending_dir(self.dep)
        pdir.rename(pdir.with_name("pending.aside"))
        pdir.write_text("not a folder")
    if where.startswith("claimed") and sig:
        signal.raise_signal(sig)  # handled as this call returns: claimed, the apply not started
    return out


def refuse_then_signal(self, **kwargs):
    out = refuse(self, **kwargs)
    if where == "refused":
        signal.raise_signal(sig)  # handled as this call returns: refused, before approve reports it
    return out


Emitter.emit, ndjson.append = emit_then_signal, append_then_signal
consent.PendingPlan.begin_apply, consent.PendingPlan.refuse = begin_then_signal, refuse_then_signal
sys.argv = ["gpubox", *sys.argv[3:]]
cli.main()
"""


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP], ids=["ctrl-c", "sigterm", "sighup"])
@pytest.mark.parametrize("where", ["appended", "claiming", "claimed"])
def test_a_signal_once_the_plan_is_approved_ends_the_run_approved_and_uses_the_plan_up(gpubox_home, where, sig):
    """Task 11 re-review N2 for gpubox approve: a signal after "yes" (Ctrl-C's SIGINT, a closed terminal's SIGHUP,
    SIGTERM) lands once the approval is on record (`consent succeeded`, which begin_apply writes before its claim), so
    the words are the true ones: approved, nothing applied, a new approval needed. The run ends with exactly one
    terminal `failed` event, so an agent's follow ends, and the plan is used up (its record gone): its approval is
    spent. Review minor 1: the claim is one decision (its signals wait until begin_apply returns), so even a signal
    inside its emit, after the line landed and before em.last was set (`appended`), or before the claim was written
    (`claiming`), never leaves `consent succeeded` on record beside a plan that still waits, or the words "not
    approved". The child is gpubox's own process on the test's pty, waited for by its handle (no stray process)."""
    rec = _pending_stop(DEP, gpubox_home)
    rc, out = _approve_on_pty(gpubox_home, [YES], where, str(int(sig)), "approve", code=GAP_CHILD)
    assert rc == 1, out
    events = read_events(state.events_path(DEP))
    after = events[[x["phase"] for x in events].index("consent") :]
    assert [(x["phase"], x["status"]) for x in after] == [("consent", "succeeded"), ("stop", "failed")], events
    err = after[-1]["error"]
    assert (err["class"], err["code"]) == ("internal", "interrupted")
    assert err["cause"] == "the run was interrupted before the apply, after the plan was approved; nothing was applied"
    assert err["fix"] == "run the command again; its plan needs a new approval"
    assert "not yet approved" not in _flat(out) and err["cause"] in _flat(out)
    assert not consent.PendingPlan(DEP, rec["plan_hash"]).path.exists()
    consent.ApplyLock(DEP).acquire().release()  # the lock went with the process
    follow = subprocess.run(
        [sys.executable, "-m", "gpubox", "events", "-d", DEP, "--follow", "--json", "--since", after[0]["ts"]],
        cwd=REPO,
        env={**os.environ, "HOME": str(gpubox_home)},
        capture_output=True,
        timeout=30,
    )
    assert follow.returncode == 0 and json.loads(follow.stdout.splitlines()[-1]) == after[-1], follow.stderr
    assert read_events(state.events_path(DEP)) == events  # the follow had nothing to add


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP], ids=["ctrl-c", "sigterm", "sighup"])
@pytest.mark.parametrize("where", ["refusing", "refused"])
def test_a_signal_once_the_plan_is_refused_ends_the_run_refused(gpubox_home, where, sig):
    """Review minor 1: a refusal is one decision too. A signal inside it, once its event is written and before its
    record goes (`refusing`), or as it returns (`refused`), waits for it to end, and the run reports the refusal, its
    true outcome (exit 10): never "the plan still waits" beside a refused event, nor a record left behind it."""
    rec = _pending_stop(DEP, gpubox_home)
    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', b"no\n")], where, str(int(sig)), "approve", code=GAP_CHILD)
    assert rc == 10 and "preflight/refused: you refused the plan" in _flat(out), out
    assert "still waits" not in _flat(out) and "interrupted" not in out
    assert not consent.PendingPlan(DEP, rec["plan_hash"]).path.exists()
    assert [(x["status"], x["error"]["code"]) for x in _consent_events(DEP)] == [("failed", "refused")]


@pytest.mark.parametrize("sig", [0, int(signal.SIGTERM)], ids=["after-the-apply", "before-the-apply"])
def test_a_plan_that_can_t_be_used_up_never_hides_the_outcome(gpubox_home, sig):
    """As gpubox ui's apply (test_ui's test_the_apply_lock_goes_even_when_using_the_plan_up_fails): once the plan is
    claimed, a file stands where its pending folder was, so the plan can't be used up. Its record stays claimed
    (`applying`), so it is never applied again; the bug goes to stderr under a traceback ID; the run still ends with
    its own outcome (the apply's no-credentials, or the signal's interrupted, never an internal error) and the lock
    goes."""
    rec = _pending_stop(DEP, gpubox_home)
    pdir = consent.PendingPlan(DEP, rec["plan_hash"]).path.parent
    aside = pdir.with_name("pending.aside")
    try:
        rc, out = _approve_on_pty(gpubox_home, [YES], "claimed-unusable", str(sig), "approve", code=GAP_CHILD)
    finally:
        if aside.exists():
            pdir.unlink(missing_ok=True)
            aside.rename(pdir)
    if sig:
        assert rc == 1 and "after the plan was approved; nothing was applied" in _flat(out), out
    else:
        assert rc == 10 and "preflight/no-credentials" in _flat(out), out
    assert "internal error " in out and "FileExistsError" in out and "internal/internal-error" not in _flat(out), out
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load()["status"] == "applying"
    consent.ApplyLock(DEP).acquire().release()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only file and folder anyway")
def test_a_claim_that_can_t_be_recorded_leaves_the_plan_waiting(gpubox_home):
    """Review minor 2: once `consent succeeded` landed, the claim's record can't be written (its pending folder made
    read-only for real) and neither can its own `consent failed` (the events record, read-only too), so `consent
    succeeded` is the last event. The claim's own refusal (write-failed) is no interrupt: gpubox approve never takes it
    for an approval that was spent. Nothing is used up and no terminal event is made, and the words are true: the plan
    still waits, as gpubox ui leaves it in the same case."""
    rec = _pending_stop(DEP, gpubox_home)
    pdir, events = consent.PendingPlan(DEP, rec["plan_hash"]).path.parent, state.events_path(DEP)
    try:
        rc, out = _approve_on_pty(gpubox_home, [YES], "unrecordable", "0", "approve", code=GAP_CHILD)
    finally:
        pdir.chmod(0o700)
        if events.exists():
            events.chmod(0o600)
    assert rc == 10 and "preflight/write-failed" in out and "the plan still waits" in _flat(out), out
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == rec
    assert [x["status"] for x in _consent_events(DEP)] == ["succeeded"]  # no terminal event for an apply never begun


def _json_lines(out: str) -> list[dict]:
    """The --json lines in a pty's mixed output (the card, the prompt and its typed answer share the terminal)."""
    return [json.loads(x[x.index('{"v":1') :]) for x in out.splitlines() if '{"v":1' in x]


@pytest.mark.parametrize(
    ("answers", "rc", "code"),
    [
        ([(b'Type "yes"', b"no\n")], 10, "refused"),
        ([(b'Type "yes"', b"maybe\n")], 10, "refused"),
        ([YES], 10, "no-credentials"),
        ([(b'Type "yes"', b"\x03")], 1, "interrupted"),
    ],
    ids=["no", "anything-else", "apply-failed", "ctrl-c"],
)
def test_with_json_every_outcome_ends_with_a_result_line_naming_the_plan_s_command(gpubox_home, answers, rc, code):
    """Review important (d): with --json, gpubox approve's last stdout line is one terminal `result` event (interfaces
    section 3), and every one names the plan's own command with via "approve", however the run ended: the same as
    the success's (test_approve_runs_a_deploy_to_its_end). An answer other than yes or no ends like a refusal (exit
    10, refused), but the plan still waits."""
    rec = _pending_stop(DEP, gpubox_home)
    got, out = _approve_on_pty(gpubox_home, answers, "--json")
    assert got == rc, out
    last = _json_lines(out)[-1]
    assert (last["phase"], last["status"], last["deployment"]) == ("result", "failed", DEP), last
    assert last["detail"] == {"command": "stop", "via": "approve"} and last["error"]["code"] == code
    if answers[0][1] in {b"maybe\n", b"\x03"}:
        assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == rec  # still waits


def test_with_json_no_plan_loaded_names_approve(gpubox_home):
    """Before a plan is loaded there is no plan command to name: the error document says "approve"."""
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    rc, out = _approve_on_pty(gpubox_home, [], "--json")
    assert rc == 10, out
    doc = _json_lines(out)[-1]
    assert (doc["command"], doc["error"]["code"]) == ("approve", "no-pending-plan") and "deployment" not in doc


def test_a_record_without_a_nonce_is_never_shown(gpubox_home):
    """Review minor 5: approve binds the card to its claim by the record's nonce, so a record without one (written
    by hand, or before nonces) is never shown: there would be nothing to bind."""
    rec = _pending_stop(DEP, gpubox_home)
    path = consent.PendingPlan(DEP, rec["plan_hash"]).path
    state.atomic_write_json(path, {k: v for k, v in rec.items() if k != "nonce"})
    rc, out = _approve_on_pty(gpubox_home, [])  # fix 4, N-1: damaged, so counted, and never asked about
    assert rc == 10 and "no-pending-plan" in out and 'Type "' not in out, out
    state.atomic_write_json(path, {**rec, "nonce": 7})
    rc, out = _approve_on_pty(gpubox_home, [])
    assert rc == 10 and "no-pending-plan" in out and path.exists(), out
    assert _consent_events(DEP) == []


def test_a_plan_filed_again_since_its_card_showed_is_not_applied(gpubox_home):
    """Design 5.6: the record approve showed carries its nonce into the claim. A plan filed again (a new record, a new
    nonce) while the card was up is refused stale-nonce, in a terminal's words, and nothing is claimed."""
    rec = _pending_stop(DEP, gpubox_home)
    path = consent.PendingPlan(DEP, rec["plan_hash"]).path
    fresh = {**rec, "nonce": "0" * 32}

    def filed_again() -> bytes:
        state.atomic_write_json(path, fresh)
        return b"yes\n"

    rc, out = _approve_on_pty(gpubox_home, [(b'Type "yes"', filed_again)])
    assert rc == 10 and "preflight/stale-nonce" in out, out
    flat = _flat(out)
    assert "since gpubox approve showed it" in flat and "run gpubox approve again" in flat and "page" not in flat
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == fresh
    assert _consent_events(DEP) == []


def test_an_apply_already_running_is_named_and_the_plan_waits(gpubox_home):
    """The per-deployment apply lock (design 5.6, concurrent applies): held by another apply, "yes" claims nothing."""
    rec = _pending_stop(DEP, gpubox_home)
    with consent.ApplyLock(DEP):
        rc, out = _approve_on_pty(gpubox_home, [YES])
    assert rc == 10 and "preflight/applying" in out, out
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == rec and _consent_events(DEP) == []


def test_approve_runs_a_deploy_to_its_end(gpubox_home, tmp_path):
    """The whole path with a stand-in target that writes a cloud of local files (tests/harness/stand_in.py RecordsTarget): a
    deploy, filed as the gate files it, is approved here and runs to `ready` in this process, its bundle built again
    from app/ (R1); the result line and the serving line follow, and the plan is used up (gpubox ui's apply does the
    same: one apply path)."""
    from tests.harness.stand_in import deploy_steps

    doc, cloud = _records_deploy(gpubox_home, tmp_path)
    rc, out = _approve_on_pty(gpubox_home, [YES], str(cloud.root), "approve", "--json", module=RECORDS_CHILD)
    assert rc == 0, out
    lines = _json_lines(out)
    assert lines[-1]["phase"] == "result" and lines[-1]["status"] == "succeeded", lines
    assert lines[-1]["detail"]["deployment"] == DEP
    assert (lines[-1]["detail"]["command"], lines[-1]["detail"]["via"]) == ("deploy", "approve")  # review (d)
    assert cloud.live() == {r for _, made in deploy_steps(DEP) for r in made}
    events = [(x["phase"], x["status"]) for x in read_events(state.events_path(DEP))]
    assert events[0] == ("consent", "succeeded") and events[-1] == ("ready", "succeeded"), events
    assert consent.list_pending() == [] and not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
    assert (state.get_deployment(DEP) or {})["state"] == "serving"


BLOBS_CHILD = "tests.integration.local.blobs_child"


def _shared_blobs(home: Path, tmp_path: Path, **inputs) -> tuple[LocalCloud, dict[str, str]]:
    """The cloud the SharedBlobsTarget stand-in renders against (tests/harness/stand_in.py), and the shared weights prefix and
    bundle every deployment of its one model names, by kind."""
    from gpubox.targets.sagemaker import render
    from tests.harness.stand_in import shared_inputs

    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    names = {
        r["kind"]: r["name"]
        for r in render.deploy_requests(shared_inputs(DEP, **inputs))
        if r["kind"] in leases.BLOB_KINDS
    }
    return LocalCloud(tmp_path / "cloud"), names


def _file_shared(cloud: LocalCloud, dep: str, **inputs) -> dict:
    from tests.harness.stand_in import SharedBlobsTarget

    targets.register(SharedBlobsTarget(cloud, **inputs))
    try:
        return file_plan(dep=dep)
    finally:
        targets.unregister("sagemaker")


def _blob_actions(plan: dict) -> set[str]:
    return {r["action"] for r in plan["requests"] if r["kind"] in leases.BLOB_KINDS}


def test_approve_applies_its_own_render_so_a_blob_removed_after_filing_is_uploaded(gpubox_home, tmp_path):
    """Shared blobs in the consent hash (2026-10-16): a plan filed while the shared weights and bundle were staged
    (`none`); another deployment's down then removed them. gpubox approve renders it again (the blobs are `create`
    now, the hash the same), shows that render's card and applies it, not the record: the blobs are uploaded."""
    cloud, names = _shared_blobs(gpubox_home, tmp_path)
    for kind, name in names.items():
        cloud.create(kind, name)
    rec = _file_shared(cloud, DEP)
    assert _blob_actions(rec["plan"]) == {"none"}
    for kind, name in names.items():
        cloud.delete(kind, name)
    rc, out = _approve_on_pty(gpubox_home, [YES], str(cloud.root), "approve", "--json", module=BLOBS_CHILD)
    assert rc == 0, out
    assert _json_lines(out)[-1]["detail"]["deployment"] == DEP
    assert cloud.blobs() == set(names.items())
    staged = [x for x in read_events(state.events_path(DEP)) if x["phase"] in {"stage-weights", "bundle"}]
    assert [x["detail"].get("reused") for x in staged if x["status"] == "succeeded"] == [False, False], staged


def test_two_pending_plans_of_one_model_are_both_approved_in_turn(gpubox_home, tmp_path):
    """The T2 finding (2026-10-16): filed A, filed B (both stage the blobs: `create`), approve A, then approve B. B's
    approval renders the blobs `none` (A staged them), passes, and reuses them, where it was refused plan-changed
    ("its requests differs") while the hash bound create or reuse."""
    cloud, names = _shared_blobs(gpubox_home, tmp_path)
    a = _file_shared(cloud, DEP)
    time.sleep(0.01)  # B is filed after A, to the millisecond: approve takes the oldest first
    b = _file_shared(cloud, OTHER)
    assert _blob_actions(a["plan"]) == _blob_actions(b["plan"]) == {"create"}
    for dep in (DEP, OTHER):
        rc, out = _approve_on_pty(gpubox_home, [YES], str(cloud.root), "approve", "--json", module=BLOBS_CHILD)
        assert rc == 0 and _json_lines(out)[-1]["detail"]["deployment"] == dep, out
    assert cloud.blobs() == set(names.items()) and consent.list_pending() == []
    reused = [
        x["detail"].get("reused")
        for x in read_events(state.events_path(OTHER))
        if x["status"] == "succeeded" and x["phase"] in {"stage-weights", "bundle"}
    ]
    assert reused == [True, True], reused
    assert b["plan_hash"] in {x["detail"].get("plan_hash") for x in _consent_events(OTHER)}


def _nothing_written(cloud: LocalCloud, dep: str, held: frozenset = frozenset()) -> None:
    """No blob uploaded (`held`: the ones the cloud held before), no lease, and none of apply.deploy's first writes:
    plan.json, deployed.json, the ledger."""
    assert cloud.blobs() == set(held) and not {k for k, _ in cloud.live()} & {"lease"}, cloud.live()
    assert not state.plan_path(dep).exists() and not state.deployed_path(dep).exists()
    assert not state.ledger_path(dep).exists() or Ledger(state.ledger_path(dep)).records() == []


def test_a_blob_removed_between_the_card_and_yes_is_refused_before_any_write(gpubox_home, tmp_path):
    """Round 1, consent-1: the card renders the shared blobs `none` (staged); before "yes", another deployment's down
    removes them. The apply's own re-render (aws.fresh_check, aws.approve_operator's) finds them `create`
    where the approved plan reuses them: plan-changed, with still_there's cause, before plan.json, deployed.json, the
    ledger or a lease is written, and nothing is uploaded."""
    cloud, names = _shared_blobs(gpubox_home, tmp_path)
    for kind, name in names.items():
        cloud.create(kind, name)
    rec = _file_shared(cloud, DEP)
    assert _blob_actions(rec["plan"]) == {"none"}

    def removed() -> bytes:
        for kind, name in names.items():
            cloud.delete(kind, name)
        return b"yes\n"

    rc, out = _approve_on_pty(
        gpubox_home, [(b'Type "yes"', removed)], str(cloud.root), "approve", "--json", module=BLOBS_CHILD
    )
    assert rc == 10 and "plan-changed" in out, out
    assert "removed after the plan was approved" in _flat(out), out
    _nothing_written(cloud, DEP)
    assert not consent.PendingPlan(DEP, rec["plan_hash"]).path.exists()  # the approval is spent (spec 7.6)


def test_a_benchmarks_card_shows_its_bound_and_yes_runs_it_on_the_one_apply_path(gpubox_home):
    """The benchmark plan's R1 and review focus 5: gpubox approve --command benchmark shows its own render's card
    (what it runs on, its caps, that it changes no AWS resource, and the bound, again in the recap right above the
    prompt); "yes" applies it through run_claimed, whose apply stops at the operator role here (no credentials)
    before any describe or call, and the plan is used up."""
    rec = _pending_stop(DEP, gpubox_home, command="benchmark")
    rc, out = _approve_on_pty(gpubox_home, [YES], "--command", "benchmark")
    flat = _flat(out)
    assert f"gpubox recommend --benchmark {DEP}" in out and "it creates, changes and deletes no AWS resource" in flat, (
        out
    )
    assert "up to 20 warm-up calls, then 1, 2, 4, 8 calls in flight, 15 s or 300 calls each" in flat
    # the bound follows the idle tail the run would leave behind (IDLE_TAIL_CPU, 30 min since 2026-11-23)
    assert f"at $0.204/h, up to about $0.13 (estimate); 0 deletes; plan {rec['plan_hash'][:12]}" in flat  # recap
    assert rc == 10 and "preflight/no-credentials" in out, out  # the operator assume failed: no credentials here
    assert _flat(out).count("preflight/no-credentials") == 1, out  # its event's lines only, not again (trial 23)
    assert not consent.PendingPlan(DEP, rec["plan_hash"]).path.exists()  # used up: its approval is spent


OVERRIDE_PROMPT = b'Type "deploy anyway"'


def test_yes_on_a_failed_gate_leaves_the_plan_waiting(gpubox_home, tmp_path):
    """R9, Review Focus 4: a "yes" typed out of habit on a plan whose eval gate failed applies nothing; the plan still
    waits, and the refusal names the override words."""
    rec, fields = planned(gpubox_home, tmp_path, gate={"verdict": "insufficient-evidence", "why": "9 units < 50"})
    run = (str(fields), "approve", "--no-color")
    rc, out = _approve_on_pty(gpubox_home, [(OVERRIDE_PROMPT, b"yes\n")], *run, module=PLANNED_CHILD)
    assert _waits(rc, out) and 'type "deploy anyway" or "no" (its eval gate failed' in _flat(out), out
    assert consent.PendingPlan(DEP, rec["plan_hash"]).path.exists() and _consent_events(DEP) == []  # nothing decided


def test_deploy_anyway_spends_the_approval_of_a_failed_gate_plan(gpubox_home, tmp_path):
    rec, fields = planned(gpubox_home, tmp_path, gate={"verdict": "failed", "why": "lower bound -0.01"})
    run = (str(fields), "approve", "--no-color")
    _, out = _approve_on_pty(gpubox_home, [(OVERRIDE_PROMPT, b"deploy anyway\n")], *run, module=PLANNED_CHILD)
    assert "eval gate: failed" in out, out
    assert ("succeeded", "approve") in [(x["status"], x["detail"].get("via")) for x in _consent_events(DEP)]
    assert not consent.PendingPlan(DEP, rec["plan_hash"]).path.exists()  # claimed before the (stand-in's) apply

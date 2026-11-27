"""Final review item 4, in-process: an apply that died without its terminal event (SIGKILL) is ended once by the
next follow (consent.end_dead_apply), never while its lock is held, and never twice. Local files only."""

import io
import json
import threading

import pytest
from typer.testing import CliRunner

from gpubox import consent, state, terminal
from gpubox.cli import app
from gpubox.events import Emitter, read_events
from tests.harness.helpers import DEP, sample_doc


def _emitter() -> Emitter:
    return Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)


def _approved_then_killed(command: str = "deploy") -> None:
    em = _emitter()
    em.emit("plan", "started", {"command": command})
    em.emit("consent", "needs-approval", {"plan_hash": "0" * 64, "expires_at": "x", "approve_at": ["gpubox ui"]})
    em.emit("consent", "succeeded", {"plan_hash": "0" * 64, "via": "ui"})
    em.emit("down-stop-billing" if command == "down" else "stage-weights", "started", {})


def test_what_counts_as_an_unfinished_apply():
    def ev(phase, status, **detail):
        return {"phase": phase, "status": status, "detail": detail}

    plan = ev("plan", "started", command="deploy")
    ok = ev("consent", "succeeded", plan_hash="0")
    assert consent.unfinished([plan, ok, ev("stage-weights", "started")]) == "deploy"
    assert consent.unfinished([plan, ok, ev("ready", "succeeded")]) is None
    assert consent.unfinished([plan, ok, ev("bundle", "failed")]) is None
    assert consent.unfinished([plan, ok, ev("consent", "failed")]) is None  # the re-render refused it
    assert consent.unfinished([plan, ev("consent", "needs-approval")]) is None  # nothing was approved
    assert consent.unfinished([plan, ok, ev("ready", "succeeded"), ev("plan", "started", command="down"), ok]) == "down"
    assert consent.unfinished([ev("stage-weights", "started")]) is None  # the library path: no consent event


def test_a_dead_apply_is_ended_once_and_never_while_its_lock_is_held(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "deploying", "app_dir": ""})
    doc = sample_doc()
    consent.write_pending(doc)
    pending = consent.PendingPlan(DEP, doc["plan_hash"])
    path, rec = pending.path, pending.load()
    state.atomic_write_json(path, {**rec, "status": "applying"})  # gpubox ui claimed it, then was SIGKILLed
    _approved_then_killed()
    lock = consent.ApplyLock(DEP).acquire()  # an apply that is alive holds it
    try:
        assert consent.end_dead_apply(DEP) is False
    finally:
        lock.release()
    assert [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"] == []
    assert consent.end_dead_apply(DEP) is True
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [(e["phase"], e["error"]["class"], e["error"]["code"]) for e in failed] == [
        ("ready", "internal", "interrupted")
    ]
    assert "may still bill" in failed[0]["error"]["fix"] and "resume from the ledger" in failed[0]["error"]["fix"]
    assert not path.exists()  # the claimed plan is used up: a partial apply needs a new consent
    assert consent.end_dead_apply(DEP) is False  # exactly one
    consent.ApplyLock(DEP).acquire().release()  # the check released the lock it took


def test_two_followers_write_one_event(gpubox_home):
    _approved_then_killed("down")
    results: list[bool] = []
    threads = [threading.Thread(target=lambda: results.append(consent.end_dead_apply(DEP))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert sorted(results) == [False, False, False, True] and len(failed) == 1
    assert failed[0]["phase"] == "receipt" and "gpubox down again" in failed[0]["error"]["fix"]
    assert terminal.abandoned("down")["fix"] == failed[0]["error"]["fix"]


def test_gpubox_events_follow_ends_a_dead_apply(gpubox_home):
    """The CLI's follow runs the check on every idle poll, then ends on the event it wrote."""
    state.put_deployment(DEP, {"target": "sagemaker", "state": "deploying", "app_dir": ""})
    _approved_then_killed()
    r = CliRunner().invoke(app, ["events", "-d", DEP, "--follow", "--json"], env={"HOME": str(gpubox_home)})
    assert r.exit_code == 0, r.output
    last = json.loads(r.stdout.splitlines()[-1])
    assert (last["phase"], last["status"], last["error"]["code"]) == ("ready", "failed", "interrupted")


def test_an_echo_that_fails_leaves_the_event_in_the_file(gpubox_home):
    """A terminal that hung up answers writes with EIO: the event is still appended (the file is the record), and the
    OSError never replaces the failure being reported (so _gated writes no second event)."""

    class HungUp(io.StringIO):
        def write(self, s):
            raise OSError(5, "Input/output error")

    em = Emitter(DEP, path=state.events_path(DEP), json_out=True, echo=True, out=HungUp())
    em.emit("model-load", "failed", {}, error=terminal.interrupted("model-load"))
    em.emit("state", "succeeded", {"state": "serving"})  # later lines go to the file only
    assert [e["phase"] for e in read_events(state.events_path(DEP))] == ["model-load", "state"]
    assert em.emit_if("ready", "succeeded", {}, when=lambda _lines: False) is None  # emit_if: skipped, nothing written
    assert len(read_events(state.events_path(DEP))) == 2
    assert Emitter(DEP, path=None, json_out=False, echo=False).emit_if("ready", "succeeded", {}, when=bool) is None


def test_hangup_handlers_only_install_in_the_main_thread():
    import signal

    seen: list = []
    before = signal.getsignal(signal.SIGTERM)

    def worker():
        with terminal.interrupt_on_hangup():
            seen.append(signal.getsignal(signal.SIGTERM))

    t = threading.Thread(target=worker)
    t.start()
    t.join(5)
    assert seen == [before]  # a worker thread can't set handlers: nothing changes
    with terminal.interrupt_on_hangup():
        assert signal.getsignal(signal.SIGTERM) is not before
    assert signal.getsignal(signal.SIGTERM) is before


@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_a_signal_during_a_decision_waits_for_it_to_end(sig):
    """Task 13 review minor 1: gpubox approve's claim and refusal each write an event and then a record. A real
    signal that lands inside one (deferred_interrupts: blocked for the main thread) is delivered once it ends, as a
    KeyboardInterrupt from where it ends, so the event and the record always agree when it is handled. In a worker
    thread it does nothing (no signal handlers there), and the mask is put back after."""
    import signal

    done: list[str] = []
    before = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    old_int = signal.signal(signal.SIGINT, signal.default_int_handler)  # Ctrl-C's, as in a person's gpubox
    try:
        with terminal.interrupt_on_hangup(), pytest.raises(KeyboardInterrupt):
            with terminal.deferred_interrupts():
                signal.raise_signal(getattr(signal, sig))
                done.append("event")
                done.append("record")  # still running: the signal waits
            done.append("after")  # never: it is raised as the decision ends
    finally:
        signal.signal(signal.SIGINT, old_int)
    assert done == ["event", "record"]
    assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == before
    seen: list = []

    def worker():
        with terminal.deferred_interrupts():
            seen.append(signal.pthread_sigmask(signal.SIG_BLOCK, []))

    t = threading.Thread(target=worker)
    t.start()
    t.join(5)
    assert seen == [before]


def test_a_second_hangup_that_lands_while_the_first_handler_starts_is_ignored():
    """The cause of test_apply_signals' back-to-back hang (`p.wait(15)` timing out under load). Python runs a signal
    handler at the next safe point, and when a sys.monitoring tool (coverage's sysmon core, Python 3.14's default,
    under `make test-local`) watches the handler's start, the tool's callback is Python code: a second signal that
    lands then is handled inside it, before the first handler's body has marked the run. The old handler raised
    KeyboardInterrupt there, inside the tool's code: coverage's lock leaked, and the child hung on the next function
    coverage measured. Here a tool of the test's own plays coverage's part, with real signals: at the handler's start
    it holds a lock and takes the second signal. That signal is ignored: the first one is heard and raised once, from
    the handler's own frame, and the tool finishes its work."""
    import signal
    import sys
    import traceback

    import pytest

    mon = getattr(sys, "monitoring", None)
    if mon is None:
        pytest.skip("sys.monitoring needs Python 3.12+")
    tool = next((i for i in range(6) if mon.get_tool(i) is None), None)
    if tool is None:
        pytest.skip("no free sys.monitoring tool ID")
    heard: list[int] = []
    held, disable = threading.Lock(), mon.DISABLE

    def at_start(code, offset):
        held.acquire()  # a tool's own state, held across Python code (coverage's sysmon_py_start holds its lock)
        signal.raise_signal(signal.SIGHUP)  # the second signal: Python handles it here, inside the tool's callback
        held.release()
        return disable

    mon.use_tool_id(tool, "gpubox-test")
    code = None
    try:
        mon.register_callback(tool, mon.events.PY_START, at_start)
        with terminal.interrupt_on_hangup(on_signal=heard.append):
            code = signal.getsignal(signal.SIGTERM).__code__  # pyrefly: ignore[missing-attribute]  our handler
            mon.set_local_events(tool, code, mon.events.PY_START)
            with pytest.raises(KeyboardInterrupt) as raised:
                signal.raise_signal(signal.SIGTERM)
    finally:
        if code is not None:
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)
    assert heard == [signal.SIGTERM]  # the first signal, once; the second, landing inside the tool, was ignored
    assert not held.locked()  # the tool's callback ran to its end: nothing was raised inside it
    assert "at_start" not in [f.name for f in traceback.extract_tb(raised.value.__traceback__)]


def test_a_failure_raised_while_a_reported_one_unwinds_writes_no_second_event(gpubox_home):
    """The flakes report's third need for _gated's one try: a second Ctrl-C that lands while the first one's handler
    or cleanup runs (its context is the reported first) adds no event. Each kind of reported failure counts: an
    interrupt with its marker, an emitted GpuboxError, and a bug whose traceback ID an event carries. A failure with
    an unreported one in its context is reported as usual."""
    from gpubox.errors import GpuboxError

    em = _emitter()

    def second_after(first: BaseException, report) -> None:
        try:
            try:
                raise first
            except BaseException as e:
                report(e)
                raise KeyboardInterrupt from None  # `from None` hides it from tracebacks; __context__ is still set
        except KeyboardInterrupt as second:
            assert second.__context__ is first
            terminal.end_failed(em, "stop", second)

    second_after(KeyboardInterrupt(), lambda e: terminal.end_failed(em, "consent", e, {"plan_hash": "0" * 64}))
    second_after(GpuboxError("preflight", "refused", "no"), lambda e: terminal.end_failed(em, "stop", e))
    second_after(RuntimeError("a bug"), lambda e: terminal.end_failed(em, "stop", e))
    events = read_events(state.events_path(DEP))
    assert [(e["phase"], e["error"]["code"]) for e in events] == [
        ("consent", "interrupted"),
        ("stop", "refused"),
        ("stop", "internal-error"),
    ]
    second_after(ValueError("not reported"), lambda _e: None)  # nothing carried the first: the second is the report
    assert [(e["phase"], e["error"]["code"]) for e in read_events(state.events_path(DEP))][-1] == (
        "stop",
        "interrupted",
    )


def test_where_a_stopped_gated_run_ends():
    """lifecycle._ends_at, from the last event the run wrote: nothing to end before its first event; the plan step's
    event until the plan succeeded; then the consent step's (with the plan's hash), until the gate files the plan; and
    nothing more once a `failed` event or the needs-approval it raised is its outcome. A gated run never applies
    (R10: the approving process does), so it has no apply step to end."""
    from gpubox.cli.lifecycle import _ends_at

    def ev(phase, status, **detail):
        return {"phase": phase, "status": status, "detail": detail}

    assert _ends_at(None, "stop") is None
    assert _ends_at(ev("plan", "started", command="stop"), "stop") == ("plan", {"command": "stop"}, "plan")
    assert _ends_at(ev("plan", "succeeded", plan_hash="a" * 64), "stop") == (
        "consent",
        {"plan_hash": "a" * 64},
        "before-approval",  # nothing was filed yet, so the words name no approval
    )
    for status in ("failed", "needs-approval"):
        assert _ends_at(ev("consent", status, plan_hash="a" * 64), "stop") is None
    assert _ends_at(ev("consent", "succeeded", plan_hash="a" * 64), "down") is None  # an approving run's own event
    assert _ends_at(ev("smoke", "failed"), "start") is None


def test_the_interrupt_words_name_where_the_run_stopped():
    """Fix round 1, M3: between two steps the words say where the run stopped, and each says nothing was applied. A
    gated command has no prompt to interrupt (R10); gpubox approve's own is `approve-waiting`."""
    before, after = terminal.interrupted("before-approval"), terminal.interrupted("before-apply")
    assert (
        before["cause"]
        == "the run was interrupted before the apply, with the plan not yet approved; nothing was applied"
    )
    assert (
        after["cause"] == "the run was interrupted before the apply, after the plan was approved; nothing was applied"
    )
    assert (before["fix"], after["fix"]) == (
        "run the command again",
        "run the command again; its plan needs a new approval",
    )
    waiting = terminal.interrupted("approve-waiting")
    assert "the plan was not approved; nothing was applied, and the plan still waits" in waiting["cause"]
    assert all(e["code"] == "interrupted" and e["class"] == "internal" for e in (before, after, waiting))

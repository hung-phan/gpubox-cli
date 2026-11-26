"""One terminal `failed` event per run (spec 8.2): whatever ends a plan, an approval or an apply early lands in
events.ndjson once, so `gpubox events --follow` always ends. The CLI's gated path, gpubox approve and gpubox ui's
apply thread share it; the CLI's `result` line reuses the same error. SIGHUP and SIGTERM end a run the way Ctrl-C does
(interrupt_on_hangup), and an apply killed outright (SIGKILL) is ended by the next follow (consent.end_dead_apply)."""

from __future__ import annotations

import contextlib
import ctypes
import signal
import threading
from typing import TYPE_CHECKING

import typer

from gpubox.errors import GpuboxError, internal_error

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

    from gpubox.events import Emitter

HANGUPS = (signal.SIGHUP, signal.SIGTERM)  # a closed terminal or a dropped SSH session; `kill`, systemd, a reboot


@contextlib.contextmanager
def interrupt_on_hangup(on_signal: Callable[[int], object] | None = None) -> Generator[None, None, None]:
    """While it's active, SIGHUP and SIGTERM raise KeyboardInterrupt in the main thread, as Ctrl-C does, so the
    interrupted phase (or the gated step) writes its one terminal event instead of the process dying with none.
    `on_signal` hears which signal came first. It fires once: a second signal while the first unwinds is ignored, so
    it can't cut the terminal event short. So is one that lands while the first signal's handler is still starting:
    Python handles it inside whatever runs there, such as a sys.monitoring tool's callback (coverage's), and a
    KeyboardInterrupt raised inside a tool's code can leave it holding a lock, which hangs the process. Outside the
    main thread (no signal handlers there) it does nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    fired = False

    def starting(frame) -> bool:
        """Whether a signal landed inside this handler's own run for an earlier signal, before its body ran."""
        while frame is not None:
            if frame.f_code is handler.__code__:
                return True
            frame = frame.f_back
        return False

    def handler(signum: int, frame) -> None:
        nonlocal fired
        if fired or starting(frame):  # the earlier signal's run goes on and raises from its own frame
            return
        fired = True
        if on_signal is not None:
            on_signal(signum)
        raise KeyboardInterrupt

    old = {s: signal.signal(s, handler) for s in HANGUPS}
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


@contextlib.contextmanager
def deferred_interrupts() -> Generator[None, None, None]:
    """While it's active, SIGINT, SIGHUP and SIGTERM wait: they are blocked for the main thread, so a decision that
    writes an event and then a record (gpubox approve's claim, its refusal) is never cut between the two, nor between
    an event's line and the Emitter's note of it (Task 13 review minor 1). One that came meanwhile is delivered as it
    ends, and handled where it ends, when the event and the record agree. Keep it short: nothing inside may wait on a
    person (a prompt, a terminal write). Outside the main thread (no signal handlers there) it does nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, *HANGUPS})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def interrupt_threads(threads: Iterable[threading.Thread]) -> int:
    """Raise KeyboardInterrupt in each running thread (gpubox ui's apply threads on SIGHUP or SIGTERM), so each ends
    the way a CLI apply does: its phase's one terminal event. CPython delivers it at the thread's next bytecode, so a
    thread inside a poll's sleep gets it when the sleep returns (at most 15 s). Returns how many were signalled."""
    n = 0
    for t in threads:
        if t.is_alive() and t.ident is not None:
            n += ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(t.ident), ctypes.py_object(KeyboardInterrupt)
            )
    return n


def interrupted(phase: str | None = None) -> dict:
    """The `internal`/`interrupted` error for Ctrl-C in `phase`, saying what that step leaves behind: the plan step
    changes nothing; an apply stops part way and resumes from the ledger. None: before any step started.
    `before-approval` is a gated run stopped once it planned, before its plan was filed (_gated); `before-apply` is
    gpubox approve stopped once the approval was on record, before the apply started. `approve-waiting` is `gpubox
    approve` stopped before the approval was on record (at its prompt, or before its claim): no event is written, and
    the pending plan still waits for the person."""
    if phase == "approve-waiting":
        cause = (
            "gpubox approve was interrupted: the plan was not approved; nothing was applied, and the plan still waits"
        )
        fix = "run gpubox approve again, or approve it in gpubox ui"
    elif phase == "plan":
        cause, fix = "the plan step was interrupted; nothing was created or approved", "run the command again"
    elif phase == "before-approval":
        cause = "the run was interrupted before the apply, with the plan not yet approved; nothing was applied"
        fix = "run the command again"
    elif phase == "before-apply":
        cause = "the run was interrupted before the apply, after the plan was approved; nothing was applied"
        fix = "run the command again; its plan needs a new approval"
    elif phase == "receipt" or (phase or "").startswith("down-"):  # down's phases
        cause, fix = "the teardown was interrupted", "run gpubox down again; it resumes from the ledger"
    elif phase is None:
        cause, fix = "the command was interrupted", "run it again; gpubox status and gpubox events show where it was"
    else:
        cause = "the apply was interrupted"
        fix = "run the command again to resume from the ledger, or gpubox down to remove what it made"
    return {"class": "internal", "code": "interrupted", "cause": cause, "fix": fix, "logs_tail": ""}


def abandoned(command: str | None, dep: str | None = None, *, held: bool = False, until: str | None = None) -> dict:
    """The `interrupted` error for an apply whose process died without a word (SIGKILL, a crash, a stopped machine),
    written once by the next `gpubox events --follow` (consent.end_dead_apply). It can't know what was made, so it
    says the deployment may still bill and points to status. `held`: the ledger records a start's hold on its copy
    (min 1 copy, for its smoke) with no release after it (N5), from the dead start itself, or from a killed start
    whose release the dead deploy carried (N-2). Nothing here may call AWS, so it says what releases the hold:
    `gpubox stop`, another `gpubox start` (its first call sets min copies 0), another `gpubox deploy` (it releases it
    after its smoke) or `gpubox down`. `until`: the hold is a serving apply's through the idle tail, whose scheduled
    end sets min copies back then (fix 6 review I2): it keeps the copy until then, not around the clock."""
    again = (
        "run gpubox down again; it resumes from the ledger"
        if command == "down"
        else ("run the command again to resume from the ledger, or gpubox down")
    )
    fix = f"gpubox status shows what exists (it may still bill); {again}"
    d = f" -d {dep}" if dep else ""
    if held and until is not None:
        who = "deploy" if command == "deploy" else "start"
        fix = (
            f"the {who} ended while a hold kept its copy up (min copies 1) until {until}, when its scheduled end sets "
            f"min copies back and scale to zero can release the idle copy: run `gpubox stop{d}` to release it now, "
            f"`gpubox {who}{d}` again, or `gpubox down`"
        )
    elif held and command == "deploy":
        fix = (
            "the deploy ended before it released the hold on its copy (a killed start's, or its own update's), so "
            "scale to zero can't "
            f"release the copy and it bills around the clock until the hold is released: run `gpubox stop{d}` to "
            f"release it now, `gpubox deploy{d}` again (it releases the hold after its smoke), or `gpubox down`"
        )
    elif held:
        fix = (
            "the start ended while it held its copy for the smoke (min 1 copy), so scale to zero can't release the "
            f"copy and it bills around the clock until the hold is released: run `gpubox stop{d}` to release it now, "
            f"`gpubox start{d}` again (it releases the hold first, then holds and releases it around its smoke), or "
            "`gpubox down`"
        )
    return {
        "class": "internal",
        "code": "interrupted",
        "cause": "the apply ended without finishing: its process was killed or its machine stopped",
        "fix": fix,
        "logs_tail": "",
    }


def interruption(e: BaseException, phase: str | None = None) -> dict:
    """The error a Ctrl-C ends with, made once per interrupt: the one its terminal event carried (the step it hit),
    which the CLI's `result` line repeats."""
    found = getattr(e, "gpubox_interrupted", None)
    if found is None:
        found = interrupted(phase)
        e.gpubox_interrupted = found  # pyrefly: ignore[missing-attribute]  a marker on the exception, read back above
    return found


def internal(e: BaseException) -> tuple[str, dict]:
    """A bug's traceback ID and error, made once per exception: its `failed` event and the CLI's stderr line and
    result carry the same ID."""
    found = getattr(e, "gpubox_internal", None)
    if found is None:
        found = internal_error(e)
        found[1]["fix"] += getattr(e, "gpubox_note", "")  # what run_claimed knows of what changed
        e.gpubox_internal = found  # pyrefly: ignore[missing-attribute]  a marker on the exception, read back above
    return found


def _reported(e: BaseException) -> bool:
    """Whether an event carries this failure already (or the run's report of it is done: the CLI's last word)."""
    if isinstance(e, GpuboxError):
        return e.emitted
    return getattr(e, "gpubox_interrupted", None) is not None or getattr(e, "gpubox_internal", None) is not None


def _unwinding(e: BaseException) -> bool:
    """Whether `e` was raised while a reported failure unwound (a second Ctrl-C in the first one's handler or
    cleanup): its context chain holds one. The run has its one terminal event then."""
    seen: set[int] = set()
    c = e.__context__
    while c is not None and id(c) not in seen:
        if _reported(c):
            return True
        seen.add(id(c))
        c = c.__context__
    return False


def end_failed(
    em: Emitter, phase: str, e: BaseException, detail: dict | None = None, *, step: str | None = None
) -> None:
    """One `failed` event in events.ndjson for a failure no event carries yet, so an agent waiting with
    `gpubox events --follow` always sees the run end: an unmarked GpuboxError, a bug (with its traceback ID), or
    Ctrl-C (typer.Abort is Ctrl-C at a typer prompt). Each failure is written once, however often it's reported, and
    none for one raised while a reported one unwinds (_unwinding). The `result` line goes to stdout only (the CLI's).
    `step` is where a Ctrl-C hit, for its text, when that isn't `phase` (gpubox approve stopped after its approval and
    before the apply applies nothing, though its event is the apply's terminal one)."""
    if _unwinding(e):
        return
    detail = detail or {}
    if isinstance(e, GpuboxError):
        if not e.emitted:
            em.emit(phase, "failed", detail, error=e)
            e.emitted = True
    elif isinstance(e, (KeyboardInterrupt, typer.Abort)):
        if getattr(e, "gpubox_interrupted", None) is None:
            em.emit(phase, "failed", detail, error=interruption(e, step or phase))
    elif isinstance(e, Exception) and getattr(e, "gpubox_internal", None) is None:
        tb_id, err = internal(e)
        em.emit(phase, "failed", {**detail, "traceback_id": tb_id}, error=err)

"""Final review item 4: an apply that ends on SIGHUP (a closed terminal, a dropped SSH session), SIGTERM or SIGKILL
still ends `gpubox events --follow`. Real child processes and real signals (tests/integration/local/apply_child.py); no AWS."""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox import consent, state
from gpubox.events import Emitter, follow, read_events, until_terminal
from gpubox.phases import BILLING_NOTE
from tests.harness.helpers import DEP, NO_AWS

REPO = Path(__file__).resolve().parents[3]


def _env(home: Path) -> dict:
    import os

    env = {k: v for k, v in os.environ.items() if k not in NO_AWS}
    return {**env, "HOME": str(home), "AWS_EC2_METADATA_DISABLED": "true"}


def _child(home: Path, how: str) -> subprocess.Popen:
    p = subprocess.Popen(
        [sys.executable, "-m", "tests.integration.local.apply_child", how],
        cwd=REPO,
        env=_env(home),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p.stdout is not None and p.stdout.readline().strip() == "READY", p.stderr and p.stderr.read()
    return p


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM])
def test_a_hangup_or_sigterm_mid_phase_ends_with_one_terminal_event(gpubox_home, sig):
    p = _child(gpubox_home, "hangup")
    p.send_signal(sig)
    assert p.wait(15) != 0
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [(e["phase"], e["error"]["code"]) for e in failed] == [("model-load", "interrupted")], failed
    assert BILLING_NOTE in failed[0]["error"]["fix"] and "$0.204/h" in failed[0]["error"]["fix"]


def test_sigterm_and_sighup_back_to_back_still_end_with_one_event_that_has_the_billing_note(gpubox_home):
    """Minor 6: the second signal, arriving while the first unwinds, is ignored; it doesn't cut the unwinding short."""
    for order in ((signal.SIGTERM, signal.SIGHUP), (signal.SIGHUP, signal.SIGTERM)):
        for path in state.events_path(DEP).parent.glob("events.ndjson"):
            path.unlink()
        p = _child(gpubox_home, "hangup")
        for sig in order:
            p.send_signal(sig)
        assert p.wait(15) != 0
        failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
        assert [(e["phase"], e["error"]["code"]) for e in failed] == [("model-load", "interrupted")], (order, failed)
        assert BILLING_NOTE in failed[0]["error"]["fix"], order


def _follow_cli(home: Path, *args: str, timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "gpubox", "events", "-d", DEP, "--follow", "--json", *args],
        cwd=REPO,
        env=_env(home),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_a_follow_over_a_killed_apply_ends_with_one_interrupted_event(gpubox_home):
    """SIGKILL runs no handler, so the apply writes nothing more. A follow that finds the apply lock free, the last
    consent succeeded and no terminal line after it appends exactly one failed `interrupted` event and ends."""
    state.put_deployment(DEP, {"target": "sagemaker", "state": "deploying", "app_dir": ""})
    p = _child(gpubox_home, "killed")
    try:
        # While the apply lives (its lock is held), a follow never declares it dead.
        alive = list(
            follow(
                state.events_path(DEP),
                until=until_terminal(),
                timeout_s=1.5,
                on_idle=lambda: consent.end_dead_apply(DEP),
            )
        )
        assert [e["status"] for e in alive if e["status"] == "failed"] == []
    finally:
        p.send_signal(signal.SIGKILL)
        p.wait(10)
    since = read_events(state.events_path(DEP))[0]["ts"]
    r = _follow_cli(gpubox_home, "--since", since)
    assert r.returncode == 0, r.stderr
    lines = [json.loads(x) for x in r.stdout.splitlines()]
    last = lines[-1]
    assert (last["phase"], last["status"], last["error"]["code"]) == ("ready", "failed", "interrupted"), lines
    assert "gpubox status" in last["error"]["fix"] and "may still bill" in last["error"]["fix"]
    # Exactly one: a second follow (or two at once) ends on that line and appends nothing.
    again = _follow_cli(gpubox_home, "--since", since)
    assert again.returncode == 0 and json.loads(again.stdout.splitlines()[-1]) == last
    assert [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"] == [last]
    consent.ApplyLock(DEP).acquire().release()  # the follow released the lock it took to write the event


def test_a_follow_since_a_finished_command_ends_on_its_outcome(gpubox_home):
    """Final review item 4 (the minor "--follow --since <ts> never ends"): with --since, a terminal line already in
    the window ends the follow at once. A needs-approval in the window doesn't: it's the line the agent's <ts> names."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "deploy"})
    asked = em.emit(
        "consent", "needs-approval", {"plan_hash": "0" * 64, "expires_at": "x", "approve_at": ["gpubox ui"]}
    )
    em.emit("consent", "succeeded", {"plan_hash": "0" * 64, "via": "ui"})
    em.emit("stage-weights", "started", {})
    em.emit("ready", "succeeded", {"seconds": 600.0})
    em.emit("state", "succeeded", {"state": "serving"})
    t0 = time.monotonic()
    got = list(follow(state.events_path(DEP), _ts(asked["ts"]), until=until_terminal(), timeout_s=10))
    assert time.monotonic() - t0 < 5 and got[-1]["phase"] == "ready", got  # ended on the outcome, not the timeout
    assert "needs-approval" in [e["status"] for e in got]  # in the window (with any line of the same millisecond)
    pending = Emitter("other-app-0a0a0a", path=state.events_path("other-app-0a0a0a"), json_out=False, echo=False)
    pending.emit("plan", "started", {"command": "deploy"})
    asked = pending.emit(
        "consent", "needs-approval", {"plan_hash": "0" * 64, "expires_at": "x", "approve_at": ["gpubox ui"]}
    )
    waited = list(follow(state.events_path("other-app-0a0a0a"), _ts(asked["ts"]), until=until_terminal(), timeout_s=1))
    # Still waiting for the human: only the timeout ended it.
    assert [e["status"] for e in waited if e["phase"] == "consent"] == ["needs-approval"]


def _ts(ts: str):
    from gpubox.events import parse_ts

    return parse_ts(ts)


def test_a_follow_since_ignores_an_older_plans_failure_in_the_same_millisecond(gpubox_home):
    """Re-review I1: on a re-plan, the old plan's `superseded` line is written just before the new plan's
    needs-approval, often in the same millisecond, so it falls inside the agent's --since window. It must not end
    the follow: the newer plan is still waiting for the human. Only a terminal line after the window's last
    needs-approval is an outcome."""
    from gpubox.errors import GpuboxError

    path = state.events_path(DEP)
    em = Emitter(DEP, path=path, json_out=False, echo=False)
    em.emit("plan", "started", {"command": "deploy"})
    err = GpuboxError("preflight", "superseded", "plan 111111111111 was replaced by a newer plan", "plan again")
    em.emit("consent", "failed", {"plan_hash": "1" * 64}, error=err)
    asked = em.emit(
        "consent", "needs-approval", {"plan_hash": "2" * 64, "expires_at": "x", "approve_at": ["gpubox ui"]}
    )
    lines = path.read_text().splitlines()
    superseded = json.loads(lines[-2])
    superseded["ts"] = asked["ts"]  # the same millisecond, as on a tmpfs home
    lines[-2] = json.dumps(superseded)
    path.write_text("\n".join(lines) + "\n")
    t0 = time.monotonic()
    got = list(follow(path, _ts(asked["ts"]), until=until_terminal(), poll_s=0.1, timeout_s=1.5))
    assert time.monotonic() - t0 >= 1.4, got  # only the timeout ended it: the human hasn't answered the new plan
    assert got[-1]["status"] == "needs-approval", got

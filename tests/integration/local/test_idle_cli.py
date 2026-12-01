"""gpubox idle on|off: consent-gated like stop (T0: the plan reads the ledger only, so no AWS call is made)."""

import json

import pytest

from gpubox import consent, state, targets
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from tests.harness.helpers import deployed
from tests.integration.local.test_cli_sagemaker import blank, lines_of, offline, run  # noqa: F401  (offline: a fixture)


@pytest.mark.parametrize("verb", ["on", "off"])
def test_idle_files_a_pending_plan_and_exits_3(offline, tmp_path, verb):  # noqa: F811
    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")
    r = run(offline, "idle", verb, "-d", dep, "--json")
    assert r.exit_code == 3, r.stdout + r.stderr
    last = lines_of(r.stdout)[-1]
    assert (last["phase"], last["status"]) == ("result", "needs-approval")
    rec = consent.PendingPlan(dep, last["detail"]["plan_hash"]).load()
    plan = rec["plan"]
    assert (plan["command"], plan["idle"]) == ("idle", verb)
    targets_ = [x for x in plan["requests"] if x["kind"] == "scalable-target"]
    assert len(targets_) == 1 and targets_[0]["action"] == "update"
    assert "Tags" not in targets_[0]["request"]
    # the approval's re-render (consent.rendered, aws.approve_operator) makes this same plan from the record
    assert targets.rerender(rec)["plan_hash"] == plan["plan_hash"]
    want = {"off": (1, 1), "on": (0, 1)}[verb]
    assert (targets_[0]["request"]["MinCapacity"], targets_[0]["request"]["MaxCapacity"]) == want


def test_idle_off_deletes_the_recorded_window_before_it_raises_min(offline, tmp_path):  # noqa: F811
    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")  # the ledger holds the warm window's two scheduled actions
    r = run(offline, "idle", "off", "-d", dep, "--json")
    plan = consent.PendingPlan(dep, lines_of(r.stdout)[-1]["detail"]["plan_hash"]).load()["plan"]
    kinds = [(x["kind"], x["action"]) for x in plan["requests"]]
    assert kinds == [("scheduled-action", "delete")] * 2 + [("scalable-target", "update")]


def test_idle_after_a_stop_is_refused_naming_start_and_files_nothing(offline, tmp_path):  # noqa: F811
    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")
    Ledger(state.ledger_path(dep)).append("plan", plan_hash="1" * 64, command="stop")
    r = run(offline, "idle", "on", "-d", dep, "--json")
    assert r.exit_code == 10, r.stdout + r.stderr
    err = json.loads(r.stdout.splitlines()[-1])["error"]
    assert err["code"] == "stopped" and "gpubox start" in err["fix"]
    assert not (state.pending_dir(dep).exists() and any(state.pending_dir(dep).iterdir()))  # nothing was filed


def test_idle_refuses_a_profile_and_an_undeployed_app(offline, tmp_path):  # noqa: F811
    dep, _ = blank(offline, tmp_path)
    assert run(offline, "idle", "off", "-d", dep, "--profile", "other").exit_code == 2
    r = run(offline, "idle", "off", "-d", dep, "--json")  # nothing deployed
    assert r.exit_code == 10, r.stdout + r.stderr
    err = json.loads(r.stdout.splitlines()[-1])["error"]
    assert err["code"] == "not-deployed" and "gpubox deploy" in err["fix"]


def test_approve_accepts_the_idle_command(offline, tmp_path):  # noqa: F811
    dep, _ = blank(offline, tmp_path)
    r = run(offline, "approve", "--command", "idle", "-d", dep)
    assert "Invalid value" not in r.stderr and r.exit_code != 2, r.stderr


# ---- fix round 1 ----------------------------------------------------------------------------------------------


def _settings(dep: str, idle: str, lo: int, hi: int = 1) -> None:
    """What arm_scaling or idle.run records for the applied setting."""
    led = Ledger(state.ledger_path(dep))
    for key, value in (("idle", idle), ("min_copies", lo), ("max_copies", hi)):
        led.append("setting", key=key, value=value)


def _start_plan(dep: str) -> dict:
    from gpubox.config import UserConfig

    return targets.make_plan("start", targets.config_for("start", dep), UserConfig.load(), region="us-east-1")


def test_a_start_after_idle_off_plans_always_on_with_no_window(offline, tmp_path):  # noqa: F811
    """I1: idle off keeps the last window's 4h in the deployed config, so the start put a window whose end caps the
    warm copy at 0, under a card that priced it always on."""
    from gpubox.card.view import ConsentView

    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")  # the default demo deploy: a 4h window in the ledger
    _settings(dep, "off", 1)
    doc = _start_plan(dep)
    assert (doc["idle"], doc["warm_s"]) == ("off", None)
    kinds = [(r["kind"], r["action"], r.get("step")) for r in doc["requests"]]
    assert ("scheduled-action", "delete", None) in kinds and ("scheduled-action", "update", None) not in kinds
    text = "\n".join(ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None).summary_lines())
    assert "warm window 4h" not in text and "always on" in text and "min copies stays 1" in text
    assert "idle tail" not in text and "billing stops" not in text  # I4: nothing scales it in


def test_a_start_after_idle_on_plans_the_default_window(offline, tmp_path):  # noqa: F811
    """The mirror: a warm deploy (window-less record) then `idle on`: the next start puts a window, the card says so."""
    from gpubox.card.view import ConsentView

    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")
    state.atomic_write_json(
        state.plan_path(dep), {**(state.last_plan(dep) or {}), "wake": "start", "warm_s": None, "idle": "off"}
    )
    Ledger(state.ledger_path(dep)).append(
        "plan", plan_hash="2" * 64, command="start", wake="start", warm_s=None, idle="off"
    )
    _settings(dep, "on", 0)
    doc = _start_plan(dep)
    assert (doc["idle"], doc["warm_s"]) == ("on", 14400)
    assert [r for r in doc["requests"] if r["kind"] == "scheduled-action" and r["action"] == "update"]
    text = "\n".join(ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None).summary_lines())
    assert "warm window 4h" in text and "always on" not in text


def test_an_idle_off_card_has_no_idle_tail_and_an_idle_on_card_has_one(offline, tmp_path):  # noqa: F811
    from gpubox.card.view import ConsentView
    from gpubox.config import UserConfig

    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")

    def card(verb: str) -> str:
        cfg = targets.config_for("idle", dep)
        cfg.idle = verb
        doc = targets.make_plan("idle", cfg, UserConfig.load(), region="us-east-1")
        return "\n".join(ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None).summary_lines())

    off, on = card("off"), card("on")
    assert "always on" in off and "billing stops" not in off and "idle tail" not in off
    # over a floor of 0 already (this deployment's): no hold, so the tail is an upper bound (2026-10-17)
    copies_min = IDLE_TAIL_CPU["to_zero_copies_s"] / 60  # the product's measured tail, never re-typed here
    assert f"the copy goes within about {copies_min:.0f} min" in on and "warm window" in on


def test_approving_an_idle_plan_reaches_a_clean_result(gpubox_home, tmp_path):
    """C1, through the real CLI path: filed as the gate files it, approved on a pty with a stand-in whose plan is the
    real idle render and whose apply returns idle.outcome. `_done` prints the line; the run ends 0, no internal error."""
    from tests.harness.stand_in import IdleTarget, file_plan
    from tests.integration.local.test_approve import YES, _approve_on_pty

    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    dep = "my-app-0a1b2c"
    targets.register(IdleTarget("off"))
    try:
        rec = file_plan(dep=dep, command="idle")
    finally:
        targets.unregister("sagemaker")
    assert rec["plan"]["idle"] == "off"
    rc, out = _approve_on_pty(gpubox_home, [YES], "off", module="tests.integration.local.idle_child")
    assert rc == 0, out
    assert f"{dep}: idle off done; min copies 1, max copies 1" in out and "internal error" not in out


# ---- Task 4: gpubox start --hold ------------------------------------------------------------------------------


def test_start_hold_files_a_hashed_plan_its_approval_renders_again(offline, tmp_path):  # noqa: F811
    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")  # the default 4h window
    r = run(offline, "start", "--hold", "3h", "-d", dep, "--json")
    assert r.exit_code == 3, r.stdout + r.stderr
    rec = consent.PendingPlan(dep, lines_of(r.stdout)[-1]["detail"]["plan_hash"]).load()
    assert rec["plan"]["hold_s"] == 10800
    assert targets.rerender(rec)["plan_hash"] == rec["plan"]["plan_hash"]  # the approval's render keeps the hold
    plain = _start_plan(dep)
    assert "hold_s" not in plain and plain["plan_hash"] != rec["plan"]["plan_hash"]  # Q3: only --hold holds


@pytest.mark.parametrize("span", ["30h", "10m", "90s", "soon"])
def test_start_hold_outside_15m_to_24h_is_a_usage_error_before_any_event(offline, tmp_path, span):  # noqa: F811
    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")
    r = run(offline, "start", "--hold", span, "-d", dep)
    assert r.exit_code == 2 and "--hold must be from" in r.stdout + r.stderr, r.stdout + r.stderr
    events = state.events_path(dep)
    assert not events.exists() or events.read_text() == ""  # review: no event at all, not just no "start" one


def test_start_hold_on_a_warm_floor_or_over_the_window_exits_10_with_its_code(offline, tmp_path):  # noqa: F811
    """Task 4 review: the hold-on-warm and hold-over-window refusals, as the CLI exits on them (preflight, 10)."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep, wake="start")  # the default 4h window
    r = run(offline, "start", "--hold", "5h", "-d", dep, "--json")
    assert r.exit_code == 10 and "hold-over-window" in r.stdout + r.stderr, r.stdout + r.stderr
    Ledger(state.ledger_path(dep)).append("setting", key="min_copies", value=1)  # [scale] min = 1, say
    r = run(offline, "start", "--hold", "1h", "-d", dep, "--json")
    assert r.exit_code == 10 and "hold-on-warm" in r.stdout + r.stderr, r.stdout + r.stderr

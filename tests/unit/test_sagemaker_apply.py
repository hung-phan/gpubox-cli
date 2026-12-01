import io
import json
import os
import select
from pathlib import Path

import pytest
import typer
from botocore.exceptions import ClientError

from gpubox import state, terminal
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, SchemaError, read_events, validate_event
from gpubox.ledger import Ledger
from gpubox.phases import (
    BILLING_NOTE,
    FIX,
    Phases,
    emit_state,
    from_client_error,
    still_billing,
    with_alternative,
)
from gpubox.targets import blobs
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.apply import (
    IC_DEADLINE_S,
    AttemptClock,
    deploy_billing,
    deploy_phases,
    ic_failure,
    wake_policy_arn,
)
from gpubox.targets.sagemaker.aws import role_error
from gpubox.targets.sagemaker.logs import newest, started_since, tail_text
from tests.unit.test_sagemaker_writer import recorded

DEP = "gliner2-base-v1-3fa9c2"
PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
M0 = Path(__file__).resolve().parents[2] / "docs/spikes/m0"


def test_ic_failures_are_classified():
    placement = json.loads((M0 / "e-attempt2.json").read_text())["error"].split("IC failed: ", 1)[
        1
    ]  # a real M0 refusal
    assert (ic_failure("container-start", placement, "").cls, ic_failure("container-start", placement, "").code) == (
        "capacity",
        "placement",
    )
    assert ic_failure("model-load", "The primary container failed the ping health check", "").cls == "health"
    assert ic_failure("container-start", "CannotStartContainerError: exec format error", "").cls == "container"
    e = ic_failure("model-load", "Worker died: out of memory", "tail line")
    assert (e.cls, e.code, e.exit_code, e.logs_tail) == ("model-load", "model-load", 14, "tail line")


def test_phases_emit_started_then_succeeded_or_one_failure(gpubox_home):
    ph = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    with ph.run("create-model") as out:
        out["reused"] = True
    with pytest.raises(GpuboxError) as raised, ph.run("smoke"):
        raise GpuboxError("invoke", "ModelError", "the app returned an error", "gpubox logs")
    evs = read_events(state.events_path(DEP))
    assert [(e["phase"], e["status"]) for e in evs] == [
        ("create-model", "started"),
        ("create-model", "succeeded"),
        ("smoke", "started"),
        ("smoke", "failed"),
    ]
    assert evs[1]["detail"] == {"reused": True} and evs[3]["error"]["code"] == "ModelError"
    assert raised.value.emitted  # so no terminal `failed` event repeats it


def test_a_failure_after_create_endpoint_says_the_endpoint_still_bills(gpubox_home):
    e = still_billing(GpuboxError("invoke", "ModelError", "the app returned an error", FIX["invoke"]), PRICE)
    assert e.fix.startswith(FIX["invoke"]) and "still billing at $0.204/h" in e.fix and "gpubox down" in e.fix
    assert still_billing(e, PRICE).fix == e.fix  # said once
    ph = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    ph.on_failure = lambda err: still_billing(err, PRICE)
    with pytest.raises(GpuboxError), ph.run("model-load"):
        raise GpuboxError("model-load", "timeout", "the inference component wasn't InService", FIX["model-load"])
    assert "still billing at $0.204/h" in read_events(state.events_path(DEP))[-1]["error"]["fix"]  # in the event too


def test_an_endpoint_that_failed_for_capacity_says_it_bills_nothing():
    msg = "the endpoint failed: InsufficientInstanceCapacity"
    e = still_billing(GpuboxError("capacity", "endpoint-failed", msg, FIX["capacity"]), PRICE)
    assert BILLING_NOTE not in e.fix and "No instance came up, so the endpoint bills nothing" in e.fix
    assert "`gpubox down` removes what was made" in e.fix and still_billing(e, PRICE).fix == e.fix  # said once
    other = still_billing(
        GpuboxError("container", "endpoint-failed", "the endpoint failed: x", FIX["container"]), PRICE
    )
    assert BILLING_NOTE in other.fix  # an instance may have come up


def test_state_is_emitted_only_when_it_changes(gpubox_home):
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    for s in ("serving", "serving", "scaled-to-zero", "scaled-to-zero", "serving"):
        emit_state(em, DEP, s)
    assert [e["detail"]["state"] for e in read_events(state.events_path(DEP))] == [
        "serving",
        "scaled-to-zero",
        "serving",
    ]


def test_phase_details_never_carry_names():
    ok = {
        "v": 1,
        "ts": "2026-10-11T09:30:12.345Z",
        "deployment": DEP,
        "phase": "create-endpoint",
        "status": "succeeded",
        "detail": {"seconds": 137.0},
    }
    validate_event(ok)
    with pytest.raises(SchemaError):
        validate_event({**ok, "detail": {"endpoint": f"gpubox-{DEP}"}})


def test_progress_lines_are_for_humans_on_a_tty_only():
    """Global Constraints: a progress line on a TTY. A real pty is the TTY here; a pipe (an agent) and --json get none."""
    master, slave = os.openpty()
    tty = os.fdopen(slave, "w")
    try:
        Phases(Emitter(DEP, path=None, json_out=False), stderr=tty).progress("create-endpoint", "Creating for 4 min")
        assert select.select([master], [], [], 2)[0] == [master]  # written, so no hang
        assert os.read(master, 1024).replace(b"\r\n", b"\n") == b"  create-endpoint: Creating for 4 min\n"
        quiet = io.StringIO()
        Phases(Emitter(DEP, path=None, json_out=True, out=quiet), stderr=tty).progress("create-endpoint", "Creating")
        assert select.select([master], [], [], 0.2)[0] == [] and quiet.getvalue() == ""  # --json: never
    finally:
        tty.close()
        os.close(master)
    piped = io.StringIO()
    Phases(Emitter(DEP, path=None, json_out=False), stderr=piped).progress("create-endpoint", "Creating for 4 min")
    assert piped.getvalue() == ""  # not a TTY


def test_logs_tail_keeps_the_newest_lines_across_streams():
    """The ordering behind logs.tail: two streams' GetLogEvents pages (each chronological, as CloudWatch returns them
    from the end with startFromHead=False). The tail is the newest lines overall, printed oldest first."""
    ic = [{"timestamp": t, "ingestionTime": t + 1, "message": f"ic {t}\n"} for t in (1, 4, 6)]
    endpoint = [{"timestamp": t, "ingestionTime": t + 1, "message": f"ep {t}"} for t in (2, 3, 5, 7)]
    assert newest(ic + endpoint, 3) == ["ep 5", "ic 6", "ep 7"]
    assert newest(endpoint + ic, 50) == ["ic 1", "ep 2", "ep 3", "ic 4", "ep 5", "ic 6", "ep 7"]
    assert newest([], 50) == []


def _plan(live: render.Live) -> dict:
    """A deploy plan's request set, reconciled against what exists (pure: render, no AWS)."""
    inp = render.Inputs(
        deployment=DEP,
        app="test-run",
        model="fastino/gliner2-base-v1",
        revision="f" * 40,
        instance_type="ml.c6i.xlarge",
        engine=images.for_instance("ml.c6i.xlarge"),
        bucket="gpubox-123456789012-us-east-1",
        runtime_role_arn="arn:aws:iam::123456789012:role/r",
        weights_files=("config.json",),
        bundle_sha256="ab" * 32,
    )
    reqs = render.deploy_requests(inp)
    return {"deployment": DEP, "price_per_hour": PRICE, "requests": render.reconcile(reqs, live)}


def test_a_deploy_over_a_live_endpoint_says_it_bills_from_the_first_phase(gpubox_home):
    """Fix 1: a redeploy or a resumed deploy finds its endpoint live (`none`), and so does a replace (d1: its old
    endpoint is deleted only in create-endpoint), so even a stage-weights failure says the endpoint still bills; a
    replace's at "its hourly rate", since the plan's rate is the new type's. A fresh deploy says so only once
    create-endpoint has run (deploy sets it there)."""
    fresh = _plan(render.Live())
    config = next(r["name"] for r in fresh["requests"] if r["kind"] == "endpoint-config")
    live = _plan(render.Live(endpoint_config=config, endpoint_status="InService"))
    assert [r["action"] for r in live["requests"] if r["kind"] == "endpoint"] == ["none"]
    moved = _plan(render.Live(endpoint_config=f"gpubox-{DEP}-ffffffff", endpoint_status="InService"))
    assert [r["action"] for r in moved["requests"] if r["kind"] == "endpoint"] == ["delete", "create"]
    for doc, rate in ((live, "$0.204/h"), (moved, "its hourly rate"), (fresh, None)):
        ph = deploy_phases(doc, Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
        with pytest.raises(GpuboxError), ph.run("stage-weights"):
            raise GpuboxError("ship", "hub-download", "the Hub timed out", FIX["ship"])
        fix = read_events(state.events_path(DEP))[-1]["error"]["fix"]
        assert f"still billing at {rate}" in fix if rate else "still billing" not in fix, fix


def test_an_invalid_request_is_a_gpubox_bug_not_capacity():
    """Fix 3: the refusal Task 8's first T2 deploy met at create-ic is preflight (a render bug to report), with no
    "retry later". Placement and busy refusals keep their phase's class."""
    invalid = ClientError(
        {
            "Error": {
                "Code": "ValidationException",
                "Message": (
                    "AdditionalModelDataSources are not supported for Inference Components with Data Caching Enabled."
                ),
            }
        },
        "CreateInferenceComponent",
    )
    e = from_client_error("create-ic", invalid)
    assert (e.cls, e.code, e.exit_code) == ("preflight", "ValidationException", 10)
    assert "retry" not in e.fix and "another allowlisted instance type" not in e.fix and "report" in e.fix
    placement = json.loads((M0 / "e-attempt2.json").read_text())["error"].split("IC failed: ", 1)[1]
    no_room = ClientError({"Error": {"Code": "ValidationException", "Message": placement}}, "CreateInferenceComponent")
    assert from_client_error("create-ic", no_room).cls == "capacity"
    assert (
        from_client_error("stop", recorded("h-attempt4.json", "UpdateInferenceComponentRuntimeConfig")).cls
        == "capacity"
    )


def test_an_access_denied_fix_names_the_command_that_failed():
    """Minor 5: a `down` whose stuck-IC delete is still refused at its deadline is not told to deploy again."""
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}}, "Delete")
    for phase in ("down-stop-billing", "down-delete", "down-sweep", "receipt"):
        e = from_client_error(phase, denied)
        assert (e.cls, e.code) == ("preflight", "AccessDeniedException"), phase
        assert "run `gpubox down` again" in e.fix and "deploy" not in e.fix, phase
    for phase in ("create-model", "create-ic", "smoke"):
        assert from_client_error(phase, denied).fix == FIX["preflight"], phase
        assert "then deploy again" in from_client_error(phase, denied).fix


def test_container_start_needs_a_stream_from_this_ic():
    """Fix 5: a redeployed IC keeps its name and log group, so the old IC's streams don't count: only one created at
    or after this create-ic (DescribeLogStreams' creationTime, in ms)."""
    created = 1_760_000_000_000
    old = [{"logStreamName": "AllTraffic/i-0/a", "creationTime": created - 3_600_000}]
    assert not started_since(old, created) and not started_since([], created)
    assert started_since([*old, {"logStreamName": "AllTraffic/i-0/b", "creationTime": created + 40_000}], created)
    assert started_since(old, 0)  # no create time: any stream (the old behaviour)


def test_log_tails_carry_no_names_arns_or_accounts():
    """Fix 6: a logs_tail reaches `failed` events, which never carry names, ARNs, URLs or account IDs (spec 6)."""
    lines = [
        {"timestamp": 1, "message": f"loading s3://gpubox-123456789012-us-east-1/weights/x for gpubox-{DEP}\n"},
        {"timestamp": 2, "message": "role arn:aws:iam::123456789012:role/gpubox-runtime token hf_" + "a" * 34},
        {"timestamp": 3, "message": "see https://console.aws.amazon.com/cloudwatch/home account 123456789012"},
    ]
    text = tail_text(lines, 50)
    assert "gpubox-" not in text and "arn:aws" not in text and "123456789012" not in text and "https://" not in text
    assert "hf_" not in text and text.splitlines()[0].startswith("loading s3://<name>")


def test_operator_role_failures_name_the_role_step_not_the_re_render():
    """Fix 7: an AssumeRole refusal (here the trust policy's) is about the role or the credentials; "re-render" is
    for the plan."""
    denied = ClientError(
        {
            "Error": {
                "Code": "AccessDenied",
                "Message": "User: arn:aws:iam::123456789012:user/me is not authorized to perform: sts:AssumeRole on "
                "resource: arn:aws:iam::123456789012:role/gpubox",
            }
        },
        "AssumeRole",
    )
    e = role_error(denied)
    assert (e.cls, e.code) == ("preflight", "AccessDenied") and "re-render" not in e.cause
    assert e.cause.startswith("assume the gpubox operator role") and "arn:aws" not in e.cause
    assert "may assume the gpubox role" in e.fix and "credentials" in e.fix


def test_an_unreadable_wake_policy_is_a_gpubox_error():
    """Fix 8: no TypeError past the smoke-failure path's suppress(GpuboxError): a missing wake policy is preflight."""
    assert wake_policy_arn({"PolicyARN": "arn:aws:autoscaling:x"}) == "arn:aws:autoscaling:x"
    for described in (None, {}):
        with pytest.raises(GpuboxError) as e:
            wake_policy_arn(described)
        assert (e.value.cls, e.value.code) == ("preflight", "scaling-not-armed") and "gpubox-" not in e.value.cause


def test_fill_alarm_actions_fills_the_policy_placeholders_for_creates_and_updates():
    """Review I2: one pure helper fills an alarm's policy ARN, for arm_scaling's creates and raise_floor's updates."""
    from gpubox.targets.sagemaker import apply
    from tests.unit.test_sagemaker_render import inputs

    n = render.ResourceNames.of(DEP)
    alarm = next(r for r in render.deploy_requests(inputs(idle_after_s=3600)) if r["name"] == n.idle_alarm)
    rows: list[dict] = [alarm, {**alarm, "action": "update"}]
    for row in rows:
        filled = apply.fill_alarm_actions(row, n, lambda name: f"arn-of-{name}")
        assert filled["request"]["AlarmActions"] == [f"arn-of-{n.idle_policy}"]
        assert row["request"]["AlarmActions"] == [render.IDLE_POLICY_ARN]  # the plan's own row, which is hashed
    other = {"api": "application-autoscaling:PutScalingPolicy", "request": {}}
    assert apply.fill_alarm_actions(other, n, lambda _name: "x") is other


def test_each_ic_attempt_gets_its_own_deadline():
    """Fix 9: the startup timeouts apply to each IC, so a GPU placement retry starts a new deadline window (the
    attempts stay capped by PLACEMENT_TRIES)."""
    now = [0.0]
    clock = AttemptClock(now=lambda: now[0])
    now[0] = IC_DEADLINE_S - 1
    assert not clock.overdue()
    clock.retry()  # a placement retry recreated the IC
    now[0] = 2 * IC_DEADLINE_S - 2
    assert not clock.overdue()  # overdue already without the reset
    now[0] = 2 * IC_DEADLINE_S
    assert clock.overdue()


def test_the_ic_wait_follows_the_plans_startup_timeout_and_a_fatal_start_names_down():
    """Task 10: the IC wait's deadline is the render's own startup timeout plus IC_MARGIN_S (per engine:
    render.STARTUP_BY_ENGINE), and the start watch's stop keeps the IC (SageMaker refuses to delete one that is
    Creating, M0 (f)) and names gpubox down, which deletes the endpoint."""
    from gpubox.targets.sagemaker.apply import IC_MARGIN_S, ic_deadline, start_failed

    vllm = next(r for r in render.deploy_requests(_engine_inputs()) if r["kind"] == "inference-component")
    timeouts = ("ModelDataDownloadTimeoutInSeconds", "ContainerStartupHealthCheckTimeoutInSeconds")
    assert (
        ic_deadline(vllm)
        == sum(vllm["request"]["Specification"]["StartupParameters"][k] for k in timeouts) + IC_MARGIN_S
    )
    assert IC_DEADLINE_S == 2 * render.STARTUP_S + IC_MARGIN_S  # both default timeouts (audit render.1)
    err = start_failed("ValueError: No available memory for the cache blocks. arn:aws:iam::123456789012:role/x", "tail")
    assert (err.cls, err.code, err.logs_tail) == ("container", "engine-start-failed", "tail")
    assert "123456789012" not in err.cause and "No available memory" in err.cause
    assert "gpubox down" in err.fix and "max_model_len" in err.fix
    # Task 10 review M8: the instance bills while the IC starts, until down; never "until its startup timeout"
    assert "bills until you run gpubox down" in err.fix and "startup timeout" not in err.fix
    # Task 10 re-review N4: true of TEI's exit and Ray's failed load alike (the IC stays Creating), not "restarting"
    assert "stays Creating" in err.fix and "restarting" not in err.fix


def _engine_inputs():
    from tests.unit.test_render_engines import engine_inputs

    return engine_inputs("vllm", startup_s=render.STARTUP_BY_ENGINE["vllm"])


def _deploy_ledger(*made: str) -> Ledger:
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    n = render.ResourceNames.of(DEP)
    names = {"endpoint": n.endpoint, "scalable-target": n.resource_id, "scaling-policy": n.tt_policy}
    for kind in made:
        led.append("intent", resource_kind=kind, name=names[kind])
        led.append("created", resource_kind=kind, name=names[kind])
    return led


@pytest.mark.parametrize("stop", [KeyboardInterrupt, typer.Abort, lambda: RuntimeError("a bug")])
def test_a_ctrl_c_or_a_bug_after_create_endpoint_says_what_still_bills_in_one_terminal_event(gpubox_home, stop):
    """Final review item 3: Ctrl-C (or an internal error) inside a phase once the endpoint exists is the phase's one
    failed event, and its fix says the endpoint still bills, with the rate, and that scale to zero isn't armed yet.
    The CLI's _gated (and gpubox ui's apply thread) then add no second event (terminal.end_failed)."""
    led = _deploy_ledger("endpoint")  # create-endpoint ran; scaling-armed never did
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    ph = deploy_phases({"deployment": DEP, "price_per_hour": PRICE, "requests": []}, em)
    deploy_billing(ph, {"deployment": DEP, "price_per_hour": PRICE}, led)  # what create-endpoint sets
    with pytest.raises(BaseException) as raised, ph.run("model-load"):
        raise stop()
    terminal.end_failed(em, "ready", raised.value)  # what _gated does with it
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [e["phase"] for e in failed] == ["model-load"], failed
    err = failed[0]["error"]
    code = "interrupted" if isinstance(raised.value, (KeyboardInterrupt, typer.Abort)) else "internal-error"
    assert (err["class"], err["code"]) == ("internal", code)
    assert BILLING_NOTE in err["fix"] and "$0.204/h" in err["fix"] and "gpubox down" in err["fix"]
    assert "scale to zero isn't armed" in err["fix"].lower()
    if code == "internal-error":  # the bug's traceback ID is the one the CLI prints, in the event's detail too
        tb_id, again = terminal.internal(raised.value)
        assert failed[0]["detail"]["traceback_id"] == tb_id and again == err
    else:
        assert terminal.interruption(raised.value) == err  # the CLI's result line repeats the event's error
    # Once scale to zero is armed the note says so instead.
    n = render.ResourceNames.of(DEP)
    for kind, name in (("scalable-target", n.resource_id), ("scaling-policy", n.tt_policy)):
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    with pytest.raises(KeyboardInterrupt), ph.run("smoke"):
        raise KeyboardInterrupt
    last = read_events(state.events_path(DEP))[-1]["error"]
    assert BILLING_NOTE in last["fix"] and "isn't armed" not in last["fix"].lower()


def test_a_ctrl_c_before_anything_bills_is_the_phases_plain_interruption(gpubox_home):
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    ph = Phases(em)
    with pytest.raises(KeyboardInterrupt) as raised, ph.run("stage-weights"):
        raise KeyboardInterrupt
    terminal.end_failed(em, "ready", raised.value)
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [(e["phase"], e["error"]["code"]) for e in failed] == [("stage-weights", "interrupted")]
    assert BILLING_NOTE not in failed[0]["error"]["fix"] and "resume from the ledger" in failed[0]["error"]["fix"]


def test_a_ctrl_c_mid_down_says_what_still_bills_in_its_cause(gpubox_home):
    """Final review item 3: teardown's with_billing applies to an interrupt too (the minor "A Ctrl-C'd down")."""
    from gpubox.targets.sagemaker.teardown import with_billing

    led = _deploy_ledger("endpoint", "scalable-target", "scaling-policy")
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    ph = Phases(em)
    ph.on_failure = lambda err: with_billing(err, led, PRICE)
    with pytest.raises(KeyboardInterrupt) as raised, ph.run("down-delete"):
        raise KeyboardInterrupt
    terminal.end_failed(em, "receipt", raised.value)
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [e["phase"] for e in failed] == ["down-delete"]
    err = failed[0]["error"]
    assert err["cause"].startswith("the teardown was interrupted") and BILLING_NOTE in err["cause"]
    assert "scale to zero is still armed" in err["cause"] and "gpubox down again" in err["fix"]


def test_the_ticker_is_true_once_each_period():
    """phases.Ticker throttles a long wait's progress lines: a period of 0 is every call; within a long period, no
    call is true (the first period starts when it is made)."""
    from gpubox.phases import Ticker

    assert [Ticker(every_s=0)() for _ in range(3)] == [True, True, True]
    slow = Ticker(every_s=3600)
    assert [slow() for _ in range(3)] == [False, False, False]


def test_an_ic_wait_timeout_says_what_sagemaker_last_reported():
    """T2 2026-10-17: a CPU copy sat Creating for 3900 s with no log line in either group, and the timeout said only
    that it wasn't InService. Its cause now carries the IC's last status and copies and the endpoint's instances
    (statuses and counts only: events carry no names), so a copy that never got an instance reads apart from one that
    started and never got healthy."""
    from gpubox.targets.sagemaker.apply import wait_cause

    ic = {"InferenceComponentStatus": "Creating", "RuntimeConfig": {"DesiredCopyCount": 1, "CurrentCopyCount": 0}}
    ep = {"ProductionVariants": [{"CurrentInstanceCount": 0, "DesiredInstanceCount": 1}]}
    assert wait_cause(3900, ic, ep) == (
        "the inference component wasn't InService after 3900 s (last seen Creating, 0 of 1 copies; the endpoint had 0 "
        "of 1 instances)"
    )
    assert wait_cause(3900, ic, None).endswith(
        "the endpoint's instances unread)"
    )  # its describe failed: still a timeout


def test_a_removed_dataset_is_named_when_a_reuse_finds_it_gone():

    with pytest.raises(GpuboxError) as e:
        blobs.still_there("dataset", False)
    assert e.value.code == "plan-changed" and "training data" in e.value.cause


C7I = ClientError(
    {
        "Error": {
            "Code": "ValidationException",
            "Message": "The instance type ml.c7i.xlarge is not supported for an inference component supported endpoint.",
        }
    },
    "CreateEndpointConfig",
)
NO_ROOM = ClientError({"Error": {"Code": "InsufficientCapacity", "Message": "no ml.g6.xlarge left"}}, "CreateEndpoint")
ALTS = ["ml.m7i.xlarge", "ml.c6i.xlarge"]
WHERE = ("us-east-1", "ray")  # the plan's region and engine family: gpubox has run Ray on c6i, never on m7i
FIX_ALT = 'set instance_type = "ml.m7i.xlarge" in gpubox.toml ($0.242/h, not run by gpubox), then run gpubox deploy'


def test_a_refused_type_or_no_capacity_names_the_plans_next_alternative():
    for raised, code in ((C7I, "instance-not-allowed"), (NO_ROOM, "InsufficientCapacity")):
        e = from_client_error("create-endpoint-config", raised)
        assert (with_alternative(e, ALTS, *WHERE).code, with_alternative(e, ALTS, *WHERE).fix) == (code, FIX_ALT)
        assert "name another instance type in gpubox.toml" in with_alternative(e, [], *WHERE).fix
    assert with_alternative(from_client_error("x", C7I), ALTS, *WHERE).cls == "preflight"
    assert with_alternative(from_client_error("x", NO_ROOM), ALTS, *WHERE).cls == "capacity"
    for code in ("endpoint-failed", "placement"):  # the wait path's shortages
        e = GpuboxError("capacity", code, "the endpoint failed: InsufficientInstanceCapacity", FIX["capacity"])
        assert with_alternative(e, ALTS, *WHERE).fix == FIX_ALT
    run = with_alternative(from_client_error("x", NO_ROOM), ALTS[1:], *WHERE).fix  # a family gpubox has run: no label
    assert run == 'set instance_type = "ml.c6i.xlarge" in gpubox.toml ($0.204/h), then run gpubox deploy'
    assert "($0.242/h)" in with_alternative(from_client_error("x", NO_ROOM), ALTS, "us-east-1", "image").fix  # yours
    for e in (
        GpuboxError("capacity", "timeout", "slow", FIX["capacity"]),
        from_client_error("x", ClientError({"Error": {"Code": "AccessDenied", "Message": "no"}}, "X")),
    ):
        assert with_alternative(e, ALTS, *WHERE) is e
    # audit 2026-11-17: `alternatives` isn't hashed and these were raw lookups, so a type this build's catalog or
    # this region's rates don't hold raised KeyError inside the mapper. The capacity error, whose fix is what tells
    # the person what to do while the endpoint still bills, was then replaced by the "report a bug" internal error.
    shortage = from_client_error("create-endpoint-config", NO_ROOM)
    for odd in (["ml.made-up.type"], ["ml.p5.48xlarge"], "ml.c6i.xlarge", None, [None], ["ml.made-up", *ALTS]):
        got = with_alternative(shortage, odd, "eu-west-1", "vllm")  # pyrefly: ignore[bad-argument-type]
        assert got.code == "InsufficientCapacity" and got.cause == shortage.cause, odd
        assert got.fix.startswith(("name another instance type", "set instance_type")), odd


def test_only_a_deploys_phases_map_and_a_wait_failure_is_mapped_before_its_event(gpubox_home):
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    plan = {
        "deployment": DEP,
        "price_per_hour": PRICE,
        "requests": [],
        "alternatives": ALTS,
        "region": WHERE[0],
        "engine": {"family": WHERE[1]},
    }
    ph = deploy_phases(plan, em)
    with pytest.raises(GpuboxError) as raised, ph.run("create-endpoint-config"):
        raise C7I
    assert (raised.value.code, raised.value.fix) == ("instance-not-allowed", FIX_ALT)
    for code in ("endpoint-failed", "placement"):  # the wait path's shortages, through the deploy's phases too
        with pytest.raises(GpuboxError) as raised, ph.run("create-endpoint"):
            raise GpuboxError("capacity", code, "the endpoint failed: InsufficientInstanceCapacity", "x")
        assert FIX_ALT in raised.value.fix
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert FIX_ALT in failed[-1]["error"]["fix"]
    bare = Phases(em)  # start, stop, train, idle, teardown, bench: no plan alternatives, so the default advice
    with pytest.raises(GpuboxError) as raised, bare.run("start"):
        raise NO_ROOM
    assert raised.value.fix == FIX["capacity"]


def test_a_smoke_request_with_no_body_is_refused_never_sent_empty():
    """N2: the apply sends the body the plan holds; a smoke request that carries only its summary is plan-changed."""
    from gpubox.invoke.defaults import GENERIC_SMOKE
    from gpubox.plan import smoke_summary
    from gpubox.targets.smoke import smoke_of
    from tests.harness.helpers import HERO_SMOKE

    assert smoke_of({"smoke": HERO_SMOKE}) is HERO_SMOKE
    assert smoke_of({}) == GENERIC_SMOKE  # a plan from before plans carried one
    with pytest.raises(GpuboxError) as e:
        smoke_of({"smoke": smoke_summary(HERO_SMOKE)})
    assert (e.value.code, e.value.fix) == ("plan-changed", "plan again and approve the new plan")

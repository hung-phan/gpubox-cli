"""Explicit wake (ruling R15, revised): a call at 0 copies to a wake = "traffic" deployment asks for one copy itself.
The render doesn't change: today's 60 s alarm and the same MetricsConfig for every deployment. render.Inputs carries no file
version, so this holds for v1, v2 and v 3 files alike, and a live traffic-wake deployment's next deploy keeps its
endpoint config (D7)."""

import dataclasses
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from gpubox.errors import GpuboxError
from gpubox.invoke import sagemaker as invoke
from gpubox.invoke.errors import no_capacity_error
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.view import SageMakerView
from gpubox.targets.sagemaker.wake import Wake, wants_wake
from tests.harness.helpers import BLANK, deployed
from tests.unit.test_skill import pack

TRAFFIC = dataclasses.replace(BLANK, wake="traffic", warm_s=None)


def by(reqs, kind):
    return [r for r in reqs if r["kind"] == kind]


@pytest.mark.parametrize("inp", [TRAFFIC, BLANK], ids=["traffic", "start"])
def test_every_deployment_sends_the_same_metrics_config(inp):
    assert by(render.deploy_requests(inp), "endpoint-config")[0]["request"]["MetricsConfig"] == render.METRICS_CONFIG


def test_a_traffic_wake_deployment_keeps_todays_60s_alarm():
    assert by(render.deploy_requests(TRAFFIC), "alarm")[0]["request"]["Period"] == 60
    assert not by(render.deploy_requests(BLANK), "alarm")  # start wake: no alarm, as today


@pytest.mark.parametrize(
    ("wake", "current", "desired", "cap", "asks"),
    [
        ("traffic", 0, 0, 1, True),  # scaled to zero, cap as consented: one copy asked for
        ("traffic", 0, 0, 3, True),  # auto: one copy, target tracking adds the rest
        ("traffic", 0, 0, 0, False),  # gpubox stop (MaxCapacity 0), or a warm window that ended: never woken
        ("traffic", 0, 0, None, False),  # no scalable target to read
        ("traffic", 0, 1, 1, False),  # one already asked for: waking
        ("traffic", 1, 1, 1, False),
        ("start", 0, 0, 1, False),
    ],
    ids=["zero", "auto", "stopped-or-window-ended", "no-target", "waking", "serving", "start-wake"],
)
def test_only_a_traffic_wake_deployment_at_zero_under_a_cap_asks_for_a_copy(wake, current, desired, cap, asks):
    """Review E-1: a direct runtime-config update is not bounded by MaxCapacity, so the cap decides."""
    assert wants_wake(wake, current, desired, cap) is asks


def test_the_proxy_answers_a_wake_503_with_retry_after_and_a_refusal_409():
    from gpubox.ui import answers

    waking = answers.answer(no_capacity_error(1), "openai")
    assert (waking.status_code, waking.headers.get("retry-after")) == (503, "30")
    refused = answers.answer(no_capacity_error(0), "openai")
    assert refused.status_code == 409 and "retry-after" not in refused.headers
    assert b"gpubox start" in refused.body


def test_an_endpoint_defaults_to_the_start_wake_and_carries_the_deployments_wake():
    assert invoke.Endpoint("e", "ic", engine="").wake == "start"
    assert invoke.Endpoint("e", "ic", engine="", wake="traffic").wake == "traffic"


def test_a_start_wake_deployment_at_zero_is_refused_without_a_cap_read_or_a_wake():
    """The default wake costs no extra call: no client is touched (these would raise if used)."""
    clients = invoke.Clients(control=None, runtime=None, scaling=None)
    err = invoke.CopyCount(clients, invoke.Endpoint("e", "ic", engine="", wake_copies=8)).at_zero(0, 0)
    assert err.code == "zero-copies" and "gpubox start" in err.fix
    waking = invoke.CopyCount(clients, invoke.Endpoint("e", "ic", engine="")).at_zero(0, 1)
    assert waking.code == "waking"


def test_an_unreadable_cap_never_wakes_on_a_guess_and_says_so():
    """A real client whose endpoint refuses the connection (a closed local port, never AWS): the cap can't be read, so
    nothing is woken (the control client is None: a wake would raise) and the answer is the AWS failure to retry, not
    `zero-copies` (which would send a caller to a consent-gated start while a sibling call wakes it)."""
    import boto3
    from botocore.config import Config

    scaling = boto3.client(
        "application-autoscaling",
        region_name="us-east-1",
        endpoint_url="http://127.0.0.1:9",
        aws_access_key_id="x",
        aws_secret_access_key="x",
        config=Config(retries={"max_attempts": 0}, connect_timeout=1),
    )
    clients = invoke.Clients(control=None, runtime=None, scaling=scaling)
    with pytest.raises(GpuboxError) as e:
        invoke.CopyCount(clients, invoke.Endpoint("e", "ic", engine="", wake="traffic")).at_zero(0, 0)
    assert e.value.code != "zero-copies" and e.value.code == "aws-unreachable"


def refusal(code="ValidationException", message="the inference component is being updated"):
    return ClientError({"Error": {"Code": code, "Message": message}}, "UpdateInferenceComponentRuntimeConfig")


def described(status, desired=0, **extra):
    return {
        "InferenceComponentStatus": status,
        "RuntimeConfig": {"CurrentCopyCount": 0, "DesiredCopyCount": desired},
        **extra,
    }


@pytest.mark.parametrize(
    ("ic", "code"),
    [
        (described("InService", desired=1), "waking"),  # a concurrent call's wake, or the alarm, won the race
        (described("Updating"), "waking"),  # an update in place: any retry serves
        (described("Creating"), "waking"),
        (described("Failed", FailureReason="the model failed to start"), "ic-failed"),
        (described("InService", desired=0), "ValidationException"),  # nothing explains it: the refusal's own answer
        (described("Deleting"), "ValidationException"),
        (None, "ValidationException"),  # the IC could not be read: the refusal stands
    ],
    ids=["won-race", "updating", "creating", "failed", "unexplained", "deleting", "unread"],
)
def test_a_refused_wake_is_busy_only_when_the_ic_says_so(ic, code):
    """The decision is a pure function of the refusal and one DescribeInferenceComponent reply: waking when a copy is
    already asked for or the IC is Updating or Creating, capacity/ic-failed (lifecycle.settled's) when it Failed,
    else the refusal as aws_failure says it (never retried forever behind a 503)."""
    err = invoke.refused_wake(refusal(), ic)
    assert err.code == code
    if code == "ic-failed":
        assert err.cls == "capacity" and "the model failed to start" in err.cause


def test_the_wake_goes_out_on_a_one_attempt_client_with_short_timeouts():
    """A wake lands within WAKE_SPAN_S of its cap read or fails (stop's re-check relies on it)."""
    assert invoke.WAKE.retries["total_max_attempts"] == 1
    assert invoke.WAKE.connect_timeout + invoke.WAKE.read_timeout <= invoke.WAKE_SPAN_S


def test_stop_undoes_only_a_late_wake_on_a_traffic_deployment():
    from gpubox.targets.sagemaker import lifecycle

    late, quiet = described("Updating", desired=1), described("InService", desired=0)
    assert lifecycle.late_wake({"wake": "traffic"}, late) is True
    assert lifecycle.late_wake({"wake": "traffic"}, quiet) is False
    assert lifecycle.late_wake({"wake": "start"}, late) is False  # nothing can have woken a start-wake deployment
    assert lifecycle.late_wake({"wake": "traffic"}, None) is False


DEP = "gliner2-base-v1-3fa9c2"


@pytest.mark.parametrize(
    ("made", "want"),
    [("traffic", ("traffic", 1)), ("start", ("start", 1)), ("legacy", ("start", 1))],
)
def test_wake_of_reads_the_approved_wake(gpubox_home, made, want):
    deployed(DEP, wake=made)
    assert Wake.of(DEP) == Wake(*want)


def test_wake_of_is_start_for_a_deployment_that_down_has_begun_taking_away(gpubox_home):
    from gpubox import state

    deployed(DEP, wake="traffic")
    for st in ("down-incomplete", "deleted"):
        state.update_deployment(DEP, state=st)
        assert Wake.of(DEP) == Wake("start", 1), st


@pytest.mark.parametrize(
    "gone",
    [("alarm", "wake-alarm"), ("scaling-policy", "tt"), ("scalable-target", None)],
    ids=["alarm", "policy", "target"],
)
def test_wake_of_is_start_once_the_wake_path_or_scale_to_zero_is_gone(gpubox_home, gone):
    """down's first phase deletes the alarm (STOP_BILLING); start's own precondition is an armed scale to zero."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.render import ResourceNames

    deployed(DEP, wake="traffic")
    n = ResourceNames.of(DEP)
    kind, _ = gone
    name = n.resource_id if kind == "scalable-target" else n.alarm if kind == "alarm" else n.tt_policy
    Ledger(state.ledger_path(DEP)).append("deleted", resource_kind=kind, name=name)
    assert Wake.of(DEP) == Wake("start", 1)


def test_wake_of_answers_one_instances_copies(gpubox_home):
    from gpubox import state
    from gpubox.ledger import Ledger

    deployed(DEP, wake="traffic")
    assert Wake.of(DEP) == Wake("traffic", 1)  # a ledger from before fill the node
    Ledger(state.ledger_path(DEP)).append("setting", key="per_instance", value=8)
    assert Wake.of(DEP) == Wake("traffic", 8)
    state.update_deployment(DEP, state="down-incomplete")
    assert Wake.of(DEP) == Wake("start", 1)


ROOT = Path(__file__).resolve().parents[2]
BILLED = "wakes one billed instance and its copies"


def test_no_agent_or_person_facing_text_says_a_call_never_wakes_a_traffic_deployment():
    """Under wake = "traffic" a call at 0 copies wakes one billed instance and its copies (the consent line says so): the skill, the README,
    the playground, the snippets' proxy note and `gpubox invoke --help` must not tell anyone a call is free."""
    from gpubox import snippets
    from gpubox.cli.invoke import invoke

    skill = pack()
    page = (ROOT / "src/gpubox/ui/static/playground.html").read_text()
    for stale in (
        "never wake one)",
        "It never wakes a deployment\n  at 0 copies",
        "`/r/` never wake one",
        "never wakes a deployment at 0 copies (409",
    ):
        assert stale not in skill, stale
    assert skill.count(BILLED) >= 3
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "never wakes a deployment that has scaled to zero" not in readme and BILLED in readme
    assert "this page never wakes" not in page and "never wakes a deployment that is scaled" not in page
    assert BILLED in page
    assert BILLED in snippets.PROXY_NOTE and "never wakes" not in snippets.PROXY_NOTE
    assert BILLED in " ".join((invoke.__doc__ or "").split()) and "Never wakes one" not in (invoke.__doc__ or "")


def test_the_playgrounds_invoke_route_reads_the_wake_at_call_time_not_with_the_deployment(gpubox_home):
    """N6, as /r/: the wake is read after the body, right before the call, never in invoke_target (which runs before
    the body, and a body read can take minutes). InvokeTarget carries no wake, so it can't be stale; the call's Endpoint is
    built from Wake.of's answer then (proxy.call_endpoint, the one builder both routes use)."""
    import inspect

    from gpubox.ui import playground, proxy

    deployed(DEP, wake="traffic")
    assert "wake" not in inspect.signature(playground.invoke_target).parameters
    t, _defaults = playground.invoke_target(DEP)
    assert not hasattr(t, "wake")
    assert proxy.call_endpoint(DEP, "ray", Wake.of(DEP)).wake == "traffic"
    from gpubox import state
    from gpubox.ledger import Ledger

    Ledger(state.ledger_path(DEP)).append("plan", plan_hash="2" * 64, command="deploy", wake="start", warm_s=14400)
    assert proxy.call_endpoint(DEP, "ray", Wake.of(DEP)).wake == "start"  # read now, so never an earlier answer


# ---- fix round 2 ---------------------------------------------------------------------------------------------------


def test_a_newer_start_wake_deploy_over_a_traffic_one_is_start(gpubox_home):
    """last_window is the newest approved deploy or start: a deploy that switched the deployment back to start wins."""
    from gpubox import state
    from gpubox.ledger import Ledger

    deployed(DEP, wake="traffic")
    assert Wake.of(DEP) == Wake("traffic", 1)
    Ledger(state.ledger_path(DEP)).append("plan", plan_hash="1" * 64, command="deploy", wake="start", warm_s=14400)
    assert Wake.of(DEP) == Wake("start", 1)


def test_the_proxy_builds_the_endpoint_with_the_wake_it_read_after_the_body(gpubox_home):
    from gpubox.ui import proxy

    ep = proxy.call_endpoint(DEP, "ray", Wake("traffic", 8))
    assert (ep.wake, ep.wake_copies, ep.engine, ep.ic) == ("traffic", 8, "ray", f"gpubox-{DEP}")
    assert proxy.call_endpoint(DEP, "ray", Wake()).wake == "start"


def test_the_span_covers_the_cap_read_and_the_wake_on_one_short_client():
    """The wake lands within WAKE_SPAN_S of the server-side cap read: both calls are one attempt on WAKE's timeouts, and
    stop waits out their sum plus a margin. Changing a timeout can't silently reopen the race."""
    import boto3

    both = 2 * (invoke.WAKE.connect_timeout + invoke.WAKE.read_timeout)
    assert both + invoke.WAKE_MARGIN_S <= invoke.WAKE_SPAN_S and invoke.WAKE_MARGIN_S > 0
    clients = invoke.Clients.of(
        boto3.Session(region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
    )
    for client in (clients.scaling, clients.waker):
        cfg = client.meta.config
        assert (cfg.connect_timeout, cfg.read_timeout) == (invoke.WAKE.connect_timeout, invoke.WAKE.read_timeout)
        assert cfg.retries["total_max_attempts"] == 1


def test_a_failed_ic_is_ic_failed_even_with_a_copy_asked_for_and_is_not_retried():
    from gpubox.ui import answers

    err = invoke.refused_wake(refusal(), described("Failed", desired=1, FailureReason="the image expired"))
    assert err.code == "ic-failed" and "the image expired" in err.cause
    assert "ic-failed" in answers.NO_RETRY


def test_a_traffic_stop_settles_without_a_copy_count_so_a_wake_during_it_is_undone():
    from gpubox.targets.sagemaker import lifecycle

    assert lifecycle.final_copies({"command": "stop", "wake": "traffic"}, 0) is None
    assert lifecycle.final_copies({"command": "stop", "wake": "start"}, 0) == 0
    assert lifecycle.final_copies({"command": "start", "wake": "traffic"}, 1) == 1


def test_the_undo_has_a_start_sized_deadline_and_every_failure_carries_the_fix():
    from botocore.exceptions import EndpointConnectionError

    from gpubox.targets.sagemaker import lifecycle

    assert lifecycle.DEADLINE_S["start"] == lifecycle.UNDO_DEADLINE_S
    for e in (
        GpuboxError("capacity", "timeout", "the inference component didn't settle in time", "wait"),
        refusal("ThrottlingException", "slow down"),
        EndpointConnectionError(endpoint_url="http://127.0.0.1:9"),
    ):
        err = lifecycle.undo_failure(e)
        assert isinstance(err, GpuboxError) and err.fix == lifecycle.LATE_WAKE_FIX, e


def test_a_timed_out_wake_says_it_may_still_have_gone_through():
    from botocore.exceptions import ConnectTimeoutError, ReadTimeoutError

    err = invoke.wake_failure(ReadTimeoutError(endpoint_url="http://127.0.0.1:9"))
    text = f"{err.cause} {err.fix}"
    assert err.code == "timeout" and "may still have gone through" in text and "gpubox status" in text
    assert "70 s" not in text and "stream" not in text
    plain = invoke.wake_failure(ConnectTimeoutError(endpoint_url="http://127.0.0.1:9"))
    assert "may still have gone through" not in f"{plain.cause} {plain.fix}"  # never sent


def test_the_specs_and_comments_no_longer_say_a_call_never_wakes_a_traffic_deployment():
    for rel in ("docs/specs/2026-10-11-gpubox-interfaces.md", "docs/specs/2026-10-11-gpubox-design.md"):
        text = (ROOT / rel).read_text()
        assert (
            "never wake a deployment at 0 copies" not in text and "never wakes a deployment at 0 copies" not in text
        ), rel
    skill = pack()
    assert "wakes nothing at 0 copies (409" not in skill  # the CLI has no HTTP status


@pytest.mark.parametrize(
    ("ic", "settles"),
    [
        (described("InService", desired=0), True),  # drained
        ({**described("InService", desired=0), "RuntimeConfig": {"CurrentCopyCount": 1, "DesiredCopyCount": 0}}, False),
        (described("InService", desired=1), True),  # a late wake: settled, so late_wake's check can undo it
        (described("Updating", desired=1), True),  # R1 (fix round 4): at any status; the undo waits for InService
        (described("Updating", desired=0), False),  # the stop's own update, still under way
    ],
    ids=["drained", "draining", "late-wake", "late-wake-updating", "updating"],
)
def test_a_traffic_stops_wait_settles_when_drained_or_when_a_wake_got_in(ic, settles):
    from gpubox.targets.sagemaker import lifecycle

    assert (lifecycle.settled(ic, None, converged=True) is True) is settles


# ---- fix round 4 (task-18-rereview-2.md) ---------------------------------------------------------------------------

PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
INTERFACES = ROOT / "docs/specs/2026-10-11-gpubox-interfaces.md"
T2 = ROOT / "tests/integration/aws/test_t2_explicit_wake.py"
WAKE_OF = "await run_in_threadpool(Wake.of, dep)"


def _wakes_passed(path: Path, func: str) -> list[tuple[str, ...]]:
    """For each call_endpoint(...) inside the function `func` of `path` (nested defs included): its wake argument, as
    source; a name, as every distinct expression the function binds it to, joined by " | "."""
    import ast

    fn = next(
        n
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func
    )
    bound: dict[str, list[str]] = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                for name in [t] if isinstance(t, ast.Name) else getattr(t, "elts", []):
                    bound.setdefault(name.id, []).append(ast.unparse(n.value))
    found: list[tuple[str, ...]] = []
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call):
            continue
        name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
        if name != "call_endpoint":
            continue
        got = []
        for arg in n.args[2:3]:
            named = " | ".join(sorted(set(bound.get(arg.id, ["<unbound>"])))) if isinstance(arg, ast.Name) else None
            got.append(named or ast.unparse(arg))
        found.append(tuple(got))
    return found


def test_every_route_passes_wake_ofs_answer_read_at_call_time_into_the_calls_endpoint():
    """Minor 7, the routes' own wiring: /r/ (proxy.endpoint's serve) and the page's invoke route (server's
    invoke_route, its stream and buffered paths) build the call's Endpoint (proxy.call_endpoint) with the wake that
    Wake.of(dep) answers right then, never "start", a constant or a value read earlier. No offline call reaches 0 copies
    without SageMaker, so this is the structural pin; the explicit-wake T2 sends its waking call through /r/."""
    src = ROOT / "src/gpubox/ui"
    at = WAKE_OF.replace("dep)", "dep, at)")  # part D: the ?model= slot's wake
    assert _wakes_passed(src / "proxy.py", "serve") == [(at,)]
    # audit 2026-11-17: the page's own call also names the slot it asks for (t.at(None): the main model's), so the
    # wake it reads is that slot's, not slot 0's by accident.
    assert _wakes_passed(src / "playground.py", "invoke_route") == [(WAKE_OF.replace("dep)", "dep, t.slot)"),)] * 2


def test_the_explicit_wake_t2s_waking_call_goes_through_r_and_the_cli_retries():
    """Minor 7: the one call that wakes the deployment from 0 copies goes through a local gpubox ui's /r/ (503 waking,
    Retry-After 30), so a route that passed the wrong wake fails the T2; the retries that wait for a 200 stay the CLI's."""
    text = T2.read_text(encoding="utf-8")
    waking = text.index("/r/{dep}/predict")
    assert text.index("harness.proxy()") < waking < text.index('served = t2.cli("invoke"')
    assert '"error_type"] == "waking"' in text and '"retry-after"' in text


def test_a_late_wake_in_converged_mode_settles_at_any_status_so_the_undo_waits_on_its_own_deadline():
    """R1: a stop's own drain never has copies asked for, so desired > 0 settles at any status (Updating while the
    copy starts from 0 instances, say): the undo's update_ic then waits for InService under UNDO_DEADLINE_S, and a
    failure there carries LATE_WAKE_FIX, not WAIT_FIX on what is left of the stop's 900 s."""
    from gpubox.targets.sagemaker import lifecycle

    for status in ("Updating", "Creating", "InService"):
        assert lifecycle.settled(described(status, desired=1), None, converged=True) is True, status
    assert lifecycle.settled(described("Updating", desired=0), None, converged=True) is False  # the stop's own update
    assert lifecycle.settled(described("Updating", desired=1), None) is False  # unconverged waits stay as they were


def test_a_late_wake_undone_is_a_late_wake_phase_inside_stop_with_counts_only():
    """R3: the undo's wait is an event, which --json, an agent's pipe and a consent-page approval (events.ndjson) all
    see, in its own phase within stop, as rollback-ic is within the smoke: stop stays the terminal phase."""
    from gpubox import events, phases

    assert events.FLOWS["stop"] == ["plan", "consent", "stop", "late-wake"]
    assert events.TERMINAL_PHASE["stop"] == "stop"
    assert phases.CLASS_OF["late-wake"] == "capacity"
    for status, detail in (("started", {}), ("succeeded", {"seconds": 412.3, "copies": 0})):
        events.validate_event(
            {"v": 1, "ts": events.now_ts(), "deployment": DEP, "phase": "late-wake", "status": status, "detail": detail}
        )
    with pytest.raises(events.SchemaError):  # counts and timings only, never a name
        events.validate_event(
            {
                "v": 1,
                "ts": events.now_ts(),
                "deployment": DEP,
                "phase": "late-wake",
                "status": "succeeded",
                "detail": {"ic": f"gpubox-{DEP}"},
            }
        )


def test_the_undo_reports_its_wait_on_every_output_and_its_failure_once_through_the_stop(gpubox_home):
    """R3, on a real boto3 session with no credentials (no stub, no network): the undo's first describe fails. Its
    `late-wake started` went out first, to events.ndjson (a consent-page approval's follow) and to --json's stdout; the
    failure adds no late-wake event of its own: stop's one `failed` event carries it, with LATE_WAKE_FIX and the rate,
    and "run `gpubox stop` again" once."""
    import io
    import json

    import boto3

    from gpubox import state
    from gpubox.events import Emitter, read_events
    from gpubox.phases import Phases
    from gpubox.targets.sagemaker import lifecycle
    from gpubox.targets.sagemaker.aws import Aws, Stack

    out = io.StringIO()
    phases = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=True, out=out))
    phases.on_failure = lambda err: lifecycle.billing(err, PRICE, "stop")
    stack = Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        "gpubox-123456789012-us-east-1",
        "0.9-draft",
    )
    aws = Aws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)
    with pytest.raises(GpuboxError) as raised, phases.run("stop"):
        lifecycle.undo_late_wake(aws, f"gpubox-{DEP}", phases)
    seen = [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))]
    assert seen == [("stop", "started"), ("late-wake", "started"), ("stop", "failed")]
    shown = [(e["phase"], e["status"]) for e in map(json.loads, out.getvalue().splitlines())]
    assert shown == seen  # --json shows the wait as it starts
    err = raised.value
    assert err.fix.startswith(lifecycle.LATE_WAKE_FIX) and "$0.204/h" in err.fix
    assert err.fix.count("run `gpubox stop` again") == 1


def test_a_stops_result_says_a_late_wake_was_undone(capsys):
    """R3: the result line (gpubox approve --json) has `late_wake_undone`, and the TTY says it in a line of its own."""
    from gpubox.cli.base import Globals
    from gpubox.cli.lifecycle import _done
    from gpubox.targets.sagemaker import lifecycle

    plan = {"command": "stop", "deployment": DEP, "idle_tail": "unknown"}
    assert "late_wake_undone" not in lifecycle.outcome(plan, 9.0)
    undone = lifecycle.outcome(plan, 9.0, late_wake_undone=True)
    assert undone["late_wake_undone"] is True
    _done(Globals(), SageMakerView(), undone)
    assert capsys.readouterr().out.splitlines() == [f"{DEP}: stop done; 0 copies now.", lifecycle.LATE_WAKE_UNDONE]


def test_a_cap_read_that_failed_says_nothing_was_woken_and_a_throttled_one_retries_later():
    """R4: the cap read comes before any wake, so its timeout never says a wake may have gone through (only the wake
    call's does), nor RUNTIME's 70 s. It goes out once (the span depends on it), so a ThrottlingException is not
    retried there: it is aws_failure's, retry after a few seconds (the proxy's 429, Retry-After 5)."""
    from botocore.exceptions import ConnectTimeoutError, ReadTimeoutError

    from gpubox.ui import answers

    for e in (
        ReadTimeoutError(endpoint_url="http://127.0.0.1:9"),
        ConnectTimeoutError(endpoint_url="http://127.0.0.1:9"),
    ):
        err = invoke.cap_failure(e)
        text = f"{err.cause} {err.fix}"
        assert "may still have gone through" not in text and "nothing was woken" in text and "70 s" not in text, e
    throttled = invoke.cap_failure(refusal("ThrottlingException", "Rate exceeded"))
    assert (throttled.code, throttled.fix) == ("ThrottlingException", "retry after a few seconds")
    answered = answers.answer(throttled, "raw")
    assert (answered.status_code, answered.headers.get("retry-after")) == (429, "5")
    woke = invoke.wake_failure(ReadTimeoutError(endpoint_url="http://127.0.0.1:9"))
    assert "may still have gone through" in f"{woke.cause} {woke.fix}"  # the wake call's own timeout still says it


def test_at_zero_answers_a_cap_read_that_timed_out_without_saying_a_wake_went_out():
    """R4 through at_zero itself: a real client against a local socket that accepts and never answers (no AWS, no
    stub), so the cap read times out. The control and waker clients are None: a wake or a describe would raise."""
    import socket

    import boto3
    from botocore.config import Config

    with socket.socket() as stalled:
        stalled.bind(("127.0.0.1", 0))
        stalled.listen(1)  # the kernel completes the connection; nothing ever reads or answers it
        scaling = boto3.client(
            "application-autoscaling",
            region_name="us-east-1",
            endpoint_url=f"http://127.0.0.1:{stalled.getsockname()[1]}",
            aws_access_key_id="x",
            aws_secret_access_key="x",
            config=Config(retries={"mode": "standard", "total_max_attempts": 1}, connect_timeout=1, read_timeout=1),
        )
        with pytest.raises(GpuboxError) as raised:
            invoke.CopyCount(
                invoke.Clients(control=None, runtime=None, scaling=scaling),
                invoke.Endpoint("e", "ic", engine="", wake="traffic"),
            ).at_zero(0, 0)
    text = f"{raised.value.cause} {raised.value.fix}"
    assert raised.value.code == "timeout" and "nothing was woken" in text and "may still have gone through" not in text


def test_the_undo_keeps_their_own_fix_where_stop_again_meets_the_same_refusal_and_names_stop_again_once():
    """Nits: ic-failed and not-deployed are NOT_AGAIN codes, so "run `gpubox stop` again" would meet the same
    refusal: they keep their own fix (IC_FIX for ic-failed, "run gpubox deploy" for not-deployed). Every other undo
    failure names stopping again once (billing's), not twice."""
    from gpubox.targets.sagemaker import lifecycle

    for code in ("ic-failed", "not-deployed"):
        err = lifecycle.undo_failure(GpuboxError("capacity", code, "the inference component failed: x", "own fix"))
        assert err.fix == "own fix", code
        assert "run `gpubox stop` again" not in lifecycle.billing(err, PRICE, "stop").fix
    late = lifecycle.billing(lifecycle.undo_failure(GpuboxError("capacity", "timeout", "x", "wait")), PRICE, "stop")
    assert late.fix.startswith(lifecycle.LATE_WAKE_FIX) and late.fix.count("run `gpubox stop` again") == 1


def test_the_interfaces_doc_lists_the_late_wake_phase_code_and_result_field():
    text = INTERFACES.read_text(encoding="utf-8")
    capacity = next(x for x in text.splitlines() if x.startswith("| `capacity` |")).split("|")
    assert "`late-wake`" in capacity[2] and "`late-wake`" in capacity[3]  # its phases, and its codes
    stop_flow = next(x for x in text.splitlines() if x.startswith("| `stop`, `start`, `idle` |"))
    assert "`late-wake`" in stop_flow
    result = next(x for x in text.splitlines() if x.startswith("- `stop`, `start`: `command`"))
    assert "`late_wake_undone`" in result


def test_the_skill_and_the_interfaces_say_a_late_call_is_undone_and_to_check_status_after_a_stop():
    """N1's residual, documented (the code fix is parked): on a traffic deployment a call landing as stop runs is
    undone within the wake span; a stall in the caller longer than that (a credential refresh, DNS) can still start a
    copy, which gpubox status shows and target tracking scales in. After a stop with calls in flight, check status."""
    stop = (ROOT / "skills/gpubox-deploy/references/lifecycle.md").read_text(encoding="utf-8")  # moved there in M3a
    deadlines = INTERFACES.read_text(encoding="utf-8").split("### 5.9 Wait deadlines", 1)[1].split("\n## ", 1)[0]
    for text in (stop, deadlines):
        flat = " ".join(text.split())
        for words in ("wake span", "credential refresh", "DNS", "target tracking", "in flight", "gpubox status"):
            assert words in flat, words

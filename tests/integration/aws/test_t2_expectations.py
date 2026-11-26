"""The T2 tests' own expectations, run offline (the tooling tier: no AWS call, no network). A T2 runs only at the end
of a branch, so an expectation that drifts from what gpubox now does (a client-side refusal, a plan line, an app name)
fails there, hours and dollars later. Each check here runs a T2's own check, or reads its own constants and markers,
against what gpubox does offline (the T2 run of 2026-10-15)."""

import ast
import inspect
import json
from pathlib import Path

import pytest
import yaml
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.cli.lifecycle import _plan_lines
from gpubox.contracts import catalog
from gpubox.errors import GpuboxError
from gpubox.invoke.reply import Reply
from gpubox.invoke.sagemaker import aws_failure
from gpubox.plan import public_view
from gpubox.targets.sagemaker.logs import fatal_line
from gpubox.ui.server import UiServer
from tests.harness.helpers import DEP, GLINER2_FIXTURE, NO_AWS, deployed, sample_doc
from tests.harness.ui_client import client, post
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_apply_paths import SHAPES
from tests.integration.aws.test_t2_cli_text import listed_lines
from tests.integration.aws.test_t2_e2e_cli import check_snippets
from tests.integration.aws.test_t2_skeleton import check_route_refused
from tests.integration.aws.test_t2_tei import engines_own_422, over_limit_finding

HERE = Path(__file__).resolve().parent
V_JSON = HERE.parents[2] / "docs/spikes/te/v.json"  # spike V: vLLM and TEI on a GPU IC, its calls recorded
runner = CliRunner()


@pytest.fixture
def offline(gpubox_home, tmp_path, monkeypatch):
    """No AWS credentials or config anywhere, so a stray AWS call stops locally at no-credentials."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    for name, var in (("aws-config", "AWS_CONFIG_FILE"), ("aws-credentials", "AWS_SHARED_CREDENTIALS_FILE")):
        (tmp_path / name).write_text("")
        monkeypatch.setenv(var, str(tmp_path / name))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    return gpubox_home


def test_the_skeleton_t2s_unknown_route_check_holds_offline(offline, tmp_path):
    """test_t2_skeleton: `gpubox invoke --route /nope` on the generic skeleton's deployed custom contract is refused
    before any AWS call (interfaces doc, Calls: unknown-route), never sent for the runtime's own 404 to come back as
    SageMaker's ModelError. No credentials here: a call that went out would stop at no-credentials instead."""
    d = tmp_path / "skeleton"
    r = runner.invoke(app, ["init", "--blank", "--dir", str(d), "--json"], env={"HOME": str(offline)})
    assert r.exit_code == 0, r.stderr
    dep = json.loads(r.stdout)["deployment"]
    deployed(dep, contract=catalog.load().contract("custom", "ray", deployment=dep).to_dict())
    nope = runner.invoke(
        app, ["invoke", "--dir", str(d), "--data", "{}", "--route", "/nope", "--json"], env={"HOME": str(offline)}
    )
    check_route_refused(nope.exit_code, json.loads(nope.stdout)["error"], "/nope", "/predict")


def test_the_cli_text_t2s_plan_lines_are_what_gpubox_plan_prints(gpubox_home):
    """test_t2_cli_text: the indented lines of `gpubox plan` for a hero-shaped deploy plan (a custom Ray app: its task
    line, engine line and routes, then its resources) are the ones the T2 expects from the same plan's --json."""
    contract = catalog.load().contract("custom", "ray", deployment="gliner2-base-v1-3fa9c2").to_dict()
    doc = public_view(sample_doc(instance_type="ml.c6i.xlarge", contract=contract))
    doc["selection"] = {
        "task": "custom",
        "task_reason": "no Hub tag and no library that names a task: your own code serves it",
        "engine_reason": "Ray Serve on CPU: your own code",
        "goal": "balanced",
    }
    doc["engine"] = {"family": "ray", "version": "2.59.0", "accelerator": "cpu", "network": "open"}
    out = _plan_lines(doc)
    assert [x for x in out if x.startswith("  ")] == listed_lines(doc), out


def test_the_apply_paths_t2s_ray_fatal_line_names_the_fixture_app():
    """test_t2_apply_paths[ray]: the hero deploys the GLiNER2 fixture as its own code, and Ray Serve names the app
    its config.yaml names in the failed-app line the start watch stops at (logs.ENGINE_FATAL["ray"]). The T2's
    expected cause starts with that line."""
    name = yaml.safe_load((GLINER2_FIXTURE / "config.yaml").read_text(encoding="utf-8"))["applications"][0]["name"]
    line = (
        "#033[36m(ServeController pid=301)#033[0m ERROR 2026-10-15 00:23:00,000 controller 301 -- "
        f"Deploying app '{name}' failed with exception:"
    )
    got = fatal_line(["Starting Ray Serve for SageMaker...", line], engine="ray")
    assert got is not None and got.startswith(SHAPES["ray"]), (got, SHAPES["ray"])


def _calls(fn: ast.FunctionDef) -> set[str]:
    """The names a test calls: f(...) and x.f(...)."""
    out = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            f = node.func
            out.add(f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else "")
    return out


def _markers(fn: ast.FunctionDef) -> set[str]:
    out = set()
    for d in fn.decorator_list:
        node = d.func if isinstance(d, ast.Call) else d
        if isinstance(node, ast.Attribute):
            out.add(node.attr)
    return out


def test_a_hero_t2_that_approves_through_a_consent_surface_runs_alone():
    """A plan filed by one process and rendered again by the one that approves it (gpubox ui, gpubox approve on a
    pty) must render to the same hash; the hero's weights and bundle are shared, content-addressed blobs, and while
    their create or reuse actions were hashed, another hero test's stage or down between the two renders made the plan
    plan-changed, naming its requests (test_cli_end_to_end_hero, 2026-10-15, Approve off). Since 2026-10-16 the hash
    no longer binds create or reuse (plan.hashed_requests, the worker's ruling), so that cause is gone; such a test
    still runs alone (aws_exclusive), as the tests comparing two hero plans do, until a T2 run shows it passes beside
    the others. gpubox approve driven on a pty by t2.on_pty is that surface too (M1c Task 13: a filed plan answered
    twice), as t2.pty's is."""
    exposed = []
    for path in sorted(HERE.glob("test_t2_*.py")):
        for fn in ast.parse(path.read_text(encoding="utf-8")).body:
            if not (isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_")):
                continue
            calls = _calls(fn)
            if "init_hero" in calls and calls & {"UiServer", "pty", "on_pty"} and "aws_exclusive" not in _markers(fn):
                exposed.append(f"{path.name}::{fn.name}")
    assert exposed == [], exposed


def test_the_reaper_deletes_a_stuck_ics_endpoint_before_waiting_on_the_ic():
    """An IC that is Creating refuses DeleteInferenceComponent (M0 (f)), so it goes with its endpoint, as gpubox down's
    stuck-IC rule does (teardown.ic_step): the per-test reap of test_t2_apply_paths[ray] (2026-10-15) spent its
    15 min deadline on the IC first, and two items were still there after it. An Updating one is deleted in place:
    SageMaker refuses DeleteEndpoint while it is associated (T2 2026-10-17), so it can't go last."""
    from gpubox.targets.sagemaker.teardown import ENDPOINT_FIRST
    from tests.reaper import reap
    from tests.reaper.reap import reap_sequence

    assert tuple(reap.ENDPOINT_FIRST) == tuple(ENDPOINT_FIRST) == ("Creating",)  # the reaper's copy of gpubox's rule
    ic = {"kind": "inference-component", "name": "gpubox-x"}
    items = [
        {"kind": "alarm", "name": "a"},
        ic,
        {"kind": "endpoint", "name": "gpubox-x"},
        {"kind": "model", "name": "m"},
    ]
    assert [i["kind"] for i in reap_sequence(items, stuck={"gpubox-x"})] == [
        "alarm",
        "endpoint",
        "inference-component",
        "model",
    ]
    assert reap_sequence(items, stuck=set()) == items  # an IC that takes its delete goes first, as before
    alone = [ic, {"kind": "model", "name": "m"}]
    assert reap_sequence(alone, stuck={"gpubox-x"}) == alone  # no endpoint to take it: tried in place


# Round 2: the rerun of 2026-10-16.

HERO_BODY = json.dumps({"text": "Ada", "labels": ["person"]})


@pytest.fixture
def ui(offline, tmp_path):
    """A local gpubox ui over a finished hero-shaped deploy (helpers.deployed: a custom Ray app on /predict, in the
    made-up account), its app dir holding the GLiNER2 fixture's view. No AWS call: there are no credentials."""
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "playground.json").write_text((GLINER2_FIXTURE / "playground.json").read_text(), encoding="utf-8")
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    deployed(DEP)
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()


def test_the_t2_harness_page_client_passes_the_pages_own_checks(ui):
    """test_t2_vllm posts to the page's invoke route with harness.page, "as a browser tab would": gpubox ui refuses a
    POST that doesn't say Sec-Fetch-Site: same-origin (interfaces doc section 6, the page's checks; main's P6 rule),
    which every current browser sends on the page's own fetch. The rerun's vLLM T2 got 403 sec-fetch-site-required."""
    r = harness.page(ui).post(f"/api/d/{DEP}/snippets", json={"body": HERO_BODY, "content_type": "application/json"})
    assert r.status_code == 200, r.text


def test_the_e2e_t2s_snippet_check_holds_for_what_the_script_panel_gives(ui):
    """test_cli_end_to_end_hero: the script panel's code for a custom Ray app, as gpubox ui's /snippets gives it with
    the deployed contract (interfaces doc, POST /api/d/<id>/snippets)."""
    body = {"body": HERO_BODY, "content_type": "application/json", "custom_attributes": "route=/predict"}
    r = post(client(ui), ui, f"/api/d/{DEP}/snippets", body)
    assert r.status_code == 200, r.text
    code = {s["id"]: s["code"] for s in r.json()["snippets"]}
    check_snippets(code, DEP, region="us-east-1", attrs="route=/predict", port=ui.launch.port, account="123456789012")


def test_the_tei_t2s_check_of_the_engines_own_422_holds_for_what_sagemaker_caller_call_raises():
    """test_tei_on_cpu_embeds...: a batch of 33 sent as it is (`gpubox invoke` and SageMakerCaller.call send the body
    as it is: plan, Review Focus 3) gets TEI's own 422, which SageMaker wraps in a ModelError. Spike V recorded that
    answer (v.json c.over_batch); botocore's ClientError carries it as here, and call() raises aws_failure's error
    for it (only gpubox ui's /r/ refuses the batch first, 413 too-many-inputs). The rerun's T2 expected a Reply."""
    rec = json.loads(V_JSON.read_text(encoding="utf-8"))["c"]["over_batch"]
    response = {
        "Error": {"Code": rec["code"], "Message": rec["message"]},
        "ResponseMetadata": {"HTTPStatusCode": rec["status"]},
        "OriginalStatusCode": rec["original_status"],
        "OriginalMessage": rec["original_message"],
    }
    err = aws_failure(ClientError(response, "InvokeEndpoint"), engine="tei")  # type: ignore[arg-type]
    assert engines_own_422(err, 32), err


def test_the_tei_t2s_over_limit_probe_records_a_finding_instead_of_stopping():
    """test_tei_on_cpu_embeds...: what SageMaker does with the over-limit batch is a finding, so the reranker half
    still runs (review N4, final delta review tests-2): TEI's own 422 is none; a Reply, or another error, is one."""
    rec = json.loads(V_JSON.read_text(encoding="utf-8"))["c"]["over_batch"]
    response = {
        "Error": {"Code": rec["code"], "Message": rec["message"]},
        "ResponseMetadata": {"HTTPStatusCode": rec["status"]},
        "OriginalStatusCode": rec["original_status"],
        "OriginalMessage": rec["original_message"],
    }
    own = aws_failure(ClientError(response, "InvokeEndpoint"), engine="tei")  # type: ignore[arg-type]

    def raises(err: GpuboxError):
        def send() -> Reply:
            raise err

        return send

    assert over_limit_finding(raises(own), 32) is None
    other = over_limit_finding(raises(GpuboxError("invoke", "timeout", "slow")), 32)
    assert other == {"code": "timeout", "cause": "slow"}, other
    served = over_limit_finding(lambda: Reply(200, b"[[0.1]]", "application/json"), 32)
    assert served == {"code": "no-error", "status": 200, "body": "[[0.1]]"}, served


def test_start_seconds_reads_the_starts_own_phase_after_the_events_already_there():
    """test_t2_one_prefix times the start, not the deploy: the events file holds both, so the helper reads only what
    came after the count taken before the start."""
    deploy = [{"phase": "ic-in-service", "status": "succeeded", "detail": {"seconds": 300.0}}]
    start = [
        {"phase": "start", "status": "started", "detail": {}},
        {"phase": "start", "status": "succeeded", "detail": {"seconds": 64.2, "copies": 1}},
        {"phase": "smoke", "status": "succeeded", "detail": {"seconds": 9.0}},
    ]
    assert harness.phase_seconds([*deploy, *start], since=len(deploy), phase="start") == 64.2
    with pytest.raises(AssertionError):
        harness.phase_seconds(deploy, since=len(deploy), phase="start")


# Round 3: the CPU run of 2026-10-17.


def _without_load(src: str) -> list[str]:
    return [ast.dump(n) for n in ast.parse(src).body if not (isinstance(n, ast.FunctionDef) and n.name == "load")]


def test_the_redeploy_t2_breaks_the_hero_fixtures_load_and_keeps_the_rest():
    """test_t2_redeploy breaks the hero's load() so its smoke fails load-failed. Its edit replaced one source line,
    which the fixture lost when it moved onto the contract runtime (M1b Task 7), so the T2 stopped at its first
    assert (2026-10-17). It now replaces the function's body (tests.harness.helpers.write_function)."""
    from tests.integration.aws.test_t2_redeploy import WHY, broken_load

    original = (GLINER2_FIXTURE / "deployment.py").read_text(encoding="utf-8")
    broken = broken_load(original)
    fn = next(n for n in ast.parse(broken).body if isinstance(n, ast.FunctionDef) and n.name == "load")
    namespace: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "load", "exec"), namespace)  # noqa: S102  the fixture's own code
    with pytest.raises(RuntimeError, match=WHY):
        namespace["load"]("/opt/ml/model/gpubox-weights")
    assert _without_load(broken) == _without_load(original)  # predict, the App and the rest as deployed


def test_the_rolling_t2_names_each_failed_call_by_when_and_how():
    """The rolling T2's serving check failed on real AWS with 30 calls that got no version (ReadTimeoutError and
    InternalFailure during the update, 2026-10-17), and pytest cut its message to two. `outage` lists each one by its
    seconds from the update's start, status, HTTP code and original status, so the next run says when the gap opened."""
    from tests.integration.aws.test_t2_rolling import outage

    calls = [
        {"t": 10.0, "status": 200, "reply": {"version": "1"}},
        {"t": 25.0, "status": "ReadTimeoutError", "reply": "Read timeout"},
        {"t": 30.0, "status": "ModelError", "http": 424, "original": 503, "reply": "loading"},  # still starting
        {"t": 31.5, "status": "InternalFailure", "http": 500, "original": None, "reply": "internal"},
        {"t": 40.0, "status": 200, "reply": {"version": "2"}},
    ]
    assert outage(calls, 5.0) == [(20.0, "ReadTimeoutError", None, None), (26.5, "InternalFailure", 500, None)]


def test_the_one_prefix_t2s_start_bound_is_the_measured_start_with_margin():
    """test_t2_one_prefix's bound is M1b's measured start on a kept instance (controller ruling, 2026-10-17): 6 runs at
    200-205 s, network isolated and open alike, so 120 s from PS1 (d)'s warm wakes (62.7 and 64.7 s, still recorded)
    failed every run. The bound sits above the slowest measured start, with a stated margin of at most a quarter, so a
    slower start still fails; PS1's 63 s stays an open question in the plan's Task 20 list."""
    from tests.integration.aws.test_t2_one_prefix import MEASURED_START_S, START_BOUND_S

    assert len(MEASURED_START_S) == 6  # the six runs the ruling rests on
    assert max(MEASURED_START_S) < START_BOUND_S  # the bound covers every start they recorded
    record = json.loads((HERE.parents[2] / "docs/spikes/perf/ps1.json").read_text(encoding="utf-8"))
    warm = [w["first_200_s"] for w in record["cpu-single-prefix-cache"]["wakes"] if w["state"] == "warm"]
    # PS1's warm wakes are still recorded and are still faster than the bound: why the question stays open
    assert len(warm) == 2 and max(warm) < min(MEASURED_START_S)
    plan = (HERE.parents[2] / "docs/plans/2026-10-16-m1b-own-code.md").read_text(encoding="utf-8")
    assert "PS1 (d)'s 63 s" in plan[plan.index("### Task 20:") :]


def test_the_rolling_t2_records_each_call_beside_what_sagemaker_did():
    """The rolling T2's update lost every call from 41.7 s to its first v2 answer at 424.9 s (54 of 210; the rerun of
    2026-10-17), and the run kept no state of the endpoint or the IC, so the cause couldn't be read. A failing update
    now writes every call, every Watch state (as spike K's, every 5 s) and the IC's log streams to its evidence."""
    from tests.integration.aws.test_t2_rolling import WATCH_S, update_record

    calls = [
        {"t": 105.0, "status": 200, "reply": {"version": "1"}},
        {"t": 141.7, "status": "ReadTimeoutError", "reply": "Read timeout on endpoint URL"},
        {"t": 211.7, "status": "InternalFailure", "http": 500, "original": None, "reply": "An internal error"},
        {"t": 524.9, "status": 200, "reply": {"version": "2"}},
    ]
    states = [
        {
            "t": 118.1,
            "wall": 1.0,
            "endpoint": "Updating",
            "instances": (1, 2),
            "ic": "Updating",
            "copies": (1, 1),
            "model": "v1",
        },
    ]
    rec = update_record(calls, states, 100.0, 1_000.0, [{"stream": "AllTraffic/i-0", "created_s": -300.0}])
    assert [(c["t"], c["status"], c["version"], c["reply"]) for c in rec["calls"]] == [
        (5.0, 200, "1", None),
        (41.7, "ReadTimeoutError", None, "Read timeout on endpoint URL"),
        (111.7, "InternalFailure", None, "An internal error"),
        (424.9, 200, "2", None),
    ]
    assert rec["states"] == [
        {"endpoint": "Updating", "instances": (1, 2), "ic": "Updating", "copies": (1, 1), "model": "v1", "t": 18.1}
    ]
    assert rec["streams"] == [{"stream": "AllTraffic/i-0", "created_s": -300.0}] and rec["start_wall"] == 1_000.0
    json.dumps(rec)  # the evidence file's own form
    assert WATCH_S <= 5


def test_the_rolling_and_one_prefix_t2s_record_what_sagemaker_did_beside_the_copy():
    """The rolling T2's old copy's log just ends 5 s into the update, and every start took a cold copy's time (the
    runs of 2026-10-17): neither log says why. Both T2s now record the endpoint's own log group and the copy's and
    the instances' CPU, memory and disk (t2.platform_record), which name an out-of-memory kill or an image pulled
    again."""
    from tests.integration.aws import test_t2_one_prefix, test_t2_rolling

    for module in (test_t2_rolling, test_t2_one_prefix):
        assert "t2.platform_record(dep, " in inspect.getsource(module), module.__name__
    harness_source = inspect.getsource(harness.T2)
    for name in ("MemoryUtilizationNormalized", "MemoryUtilization", "DiskUtilization", "endpoint=True"):
        assert name in harness_source, name


def test_the_network_ab_switch_reaches_the_apps_gpubox_toml(offline, tmp_path, monkeypatch):
    """Task 20 fix 7's A/B: GPUBOX_T2_NETWORK=open writes network = "open" into the app's gpubox.toml before the
    rolling and one-prefix T2s plan; unset, the file is init's, byte for byte (v 3: isolated); a typo is refused."""
    from gpubox.config import APP_FILE, load_app

    d = tmp_path / "ab"
    r = runner.invoke(app, ["init", "--blank", "--dir", str(d), "--json"], env={"HOME": str(offline)})
    assert r.exit_code == 0, r.stderr
    before = (d / APP_FILE).read_bytes()
    monkeypatch.delenv(harness.NETWORK, raising=False)
    assert harness.network_switch(d) == "isolated" and (d / APP_FILE).read_bytes() == before
    monkeypatch.setenv(harness.NETWORK, "opne")
    with pytest.raises(ValueError, match="set it to open"):
        harness.network_switch(d)
    monkeypatch.setenv(harness.NETWORK, "open")
    assert harness.network_switch(d) == "open" and load_app(d / APP_FILE).network == "open"


def test_a_delete_refusal_says_whether_to_wait_or_take_the_ics_first():
    """Both refusals cost a whole sweep on 2026-11-18, on one gliner endpoint and its inference component, and both
    are read from the message because a status snapshot is what raced: reap_sequence had put the IC after the
    endpoint while it was Creating, and it reached InService before the endpoint's delete ran."""
    from tests.reaper.reap import TAKE_ICS, WAIT, ics_of, refusal

    assert (
        refusal(
            'Cannot delete inference component "arn:aws:sagemaker:us-east-1:123456789012:inference-component/gpubox-x"'
            ' while it is in state "DELETE_IN_PROGRESS".'
        )
        == WAIT
    )
    assert (
        refusal(
            "Cannot delete endpoint with inference component associated. Please delete inference component and "
            "try it again."
        )
        == TAKE_ICS
    )
    assert refusal("Could not find endpoint") == ""  # an ordinary retry: the loop re-issues as before
    assert refusal("") == ""

    endpoint = {"kind": "endpoint", "name": "gpubox-x", "deployment": "x"}
    items = [
        {"kind": "inference-component", "name": "gpubox-x", "deployment": "x"},
        {"kind": "inference-component", "name": "gpubox-y", "deployment": "y"},  # another deployment's: left alone
        endpoint,
        {"kind": "model", "name": "m", "deployment": "x"},
    ]
    assert [i["name"] for i in ics_of(items, endpoint)] == ["gpubox-x"]
    assert ics_of(items, {"kind": "endpoint", "name": "z", "deployment": "z"}) == []

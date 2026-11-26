"""T2, library level: apply's create, adopt, recreate and delete paths against the real test account, on resources that
cost nothing. An endpoint config (CreateEndpointConfig and DeleteEndpointConfig are free) goes through every ledger
state create() and delete() meet: a killed run's intent, a resource removed behind the ledger, a name SageMaker still
holds, a resumed create, the read-only profile's AccessDenied, and a deadline that passes. The waits read an endpoint
and an IC that were never created, a recreate of that IC is refused at once, and a delete meets a Delete that answers
"not found". The bundle guard refuses code changed after the plan before any create. Nothing billable is created
there: $0. One test bills, in two shapes: the start watch (preflight R10) stops a real TEI crash loop (M0 (f)'s) and a
Ray app that can't be built, each one ml.c6i.xlarge ($0.204/h) for about 15 minutes, about $0.05."""

import time
from pathlib import Path

import boto3
import pytest
import yaml
from botocore.exceptions import ClientError

from gpubox import state, targets
from gpubox.errors import GpuboxError
from gpubox.events import parse_ts, read_events
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.targets.sagemaker import apply as sm_apply, render, writer as sm_writer
from gpubox.targets.sagemaker.aws import Aws
from gpubox.targets.sagemaker.resources import describe
from gpubox.targets.sagemaker.writer import LedgeredWriter
from tests.harness import testenv
from tests.harness.helpers import GLINER2_FIXTURE
from tests.integration.aws import t2 as harness


def _ro_profile() -> str:
    """The read-only test profile (Describe works, every Delete is AccessDenied), from `.env`. It's optional: without
    it, or without such a profile in your AWS config, the test skips and says why."""
    if reason := harness.missing(("GPUBOX_AWS_RO_PROFILE",)):
        pytest.skip(reason)
    return testenv.get("GPUBOX_AWS_RO_PROFILE")


def _read_only(profile: str, op: Aws) -> Aws:
    """The read-only profile as gpubox's own session type, pinned to the test account like the admin one."""
    s = boto3.Session(profile_name=profile, region_name=harness.REGION)  # AWS_CONFIG_FILE: the copy (t2.setup)
    got = s.client("sts").get_caller_identity()["Account"]
    assert got == harness.ACCOUNT, "identity pin failed: the read-only profile isn't in the test account"
    return Aws(s, op.account, op.region, op.stack, as_operator=False)


def _until_gone(aws, kind: str, name: str, timeout_s: float = 120) -> None:
    deadline = time.time() + timeout_s
    while describe(aws, kind, name) is not None:
        assert time.time() < deadline, f"the {kind} was still there after {timeout_s} s"
        time.sleep(3)


@pytest.mark.aws
def test_create_and_delete_through_every_ledger_state_on_a_free_endpoint_config(t2):
    profile = _ro_profile()
    dep, app_dir = t2.init_hero("paths")
    try:
        doc = harness.plan("deploy", app_dir)
        ec = next(r for r in doc["requests"] if r["kind"] == "endpoint-config")
        assert ec["action"] == "create"  # this run's own name: nothing has it yet
        kind, name, gone = ec["kind"], ec["name"], render.delete_request(ec["kind"], ec["name"])
        ledger = Ledger(state.ledger_path(dep))
        LedgeredWriter(None, ledger).record_plan(doc)
        op = harness.operator(dep)
        ro = _read_only(profile, op)

        def statuses() -> list[str]:
            return [r["kind"] for r in ledger.records() if (r.get("resource_kind"), r.get("name")) == (kind, name)]

        # 1. A run killed between its create call and `created`: the resumed plan reuses it (`none`), and
        # adopt_reused records it `created` with the ARN Describe returns.
        ledger.append("intent", resource_kind=kind, name=name)
        arn = sm_writer.call(op, ec)["EndpointConfigArn"]
        LedgeredWriter(op, ledger).adopt_reused([{**ec, "action": "none"}])
        assert statuses() == ["intent", "created"]
        assert ledger.replay().resources[kind, name].ref == {"arn": arn}
        # 2. Created and still there: create() calls nothing and records nothing.
        assert LedgeredWriter(op, ledger).create(ec) == {}
        assert statuses() == ["intent", "created"]
        # 3. Removed behind the ledger's back: Describe's "not found" records it gone, then it's made again. The
        # Delete may be refused AccessDenied while IAM doesn't see the new config's tags yet (T2, 2026-10-13):
        # retry_new_denied retries that on what was made moments ago. Step 1's `created` is an adoption, aged from the
        # intent before it (the killed run's write-ahead record), so it reads as made seconds ago (N-1).
        sm_writer.retry_new_denied(lambda: sm_writer.call(op, gone), ledger, kind, name)
        _until_gone(op, kind, name)
        assert LedgeredWriter(op, ledger).create(ec)["EndpointConfigArn"] == arn
        assert statuses() == ["intent", "created", "deleted", "intent", "created"]
        # 4. A recreate under a name SageMaker still holds (as an IC's can be for a while after delete() saw it go):
        # "already exists" is retried a poll later, then raised at the deadline. It's never taken as created, and
        # never recorded `deleted` either, since Describe still finds it.
        ledger.append("deleted", resource_kind=kind, name=name)
        t0 = time.monotonic()
        with pytest.raises(ClientError) as held:
            LedgeredWriter(op, ledger).create_fresh(ec, deadline_s=10)
        assert sm_writer.already_exists(held.value), held.value.response["Error"]
        assert time.monotonic() - t0 >= sm_writer.POLL_S  # one retry, then past the deadline
        assert statuses()[-2:] == ["deleted", "intent"]
        # 5. The same refusal on a resumed apply (not fresh): the intent made it, so it counts as created. AWS's
        # refusal carries no ARN to record.
        assert LedgeredWriter(op, ledger).create(ec) == {}
        last = ledger.records()[-1]
        assert (last["kind"], last["name"], "arn" in last, last.get("adopted")) == ("created", name, False, True)
        # 6. The read-only profile can Describe it, but its Delete is refused: a real permission gap, raised as
        # AccessDenied, the ledger untouched. Its last `created` is step 5's adoption, aged from step 4's intent
        # moments ago, so the denial is raised once the window for a new resource's tags has passed
        # (retry_new_denied), not at once; on anything older it would be at once. Step 8's own Delete is then
        # retried the same way if IAM still lags.
        before = ledger.records()
        t0 = time.monotonic()
        with pytest.raises(ClientError) as denied:
            LedgeredWriter(ro, ledger).delete(gone)
        assert denied.value.response["Error"]["Code"].startswith("AccessDenied"), denied.value.response["Error"]
        assert ledger.records() == before
        assert time.monotonic() - t0 < sm_writer.NEW_DENIED_S + 60  # bounded by the window, never a delete's 15 min
        # 7. The stuck IC's re-check (endpoint_gone) waits an AccessDenied out: it sends the Delete again a poll later,
        # and only at its deadline raises the last refusal, so a real IAM gap still shows as AccessDenied. A deadline
        # of one poll makes the wait show: raising at once would take a second or two.
        t0 = time.monotonic()
        with pytest.raises(ClientError) as settled:
            LedgeredWriter(ro, ledger).delete(gone, deadline_s=sm_writer.POLL_S, endpoint_gone=True)
        assert time.monotonic() - t0 >= sm_writer.POLL_S
        assert settled.value.response["Error"]["Code"].startswith("AccessDenied"), settled.value.response["Error"]
        assert ledger.records() == before and describe(op, kind, name) is not None
        # 8. The Delete goes through, but the deadline passes before Describe is asked again: delete-timeout, and the
        # ledger doesn't say `deleted`.
        with pytest.raises(GpuboxError) as late:
            LedgeredWriter(op, ledger).delete(gone, deadline_s=0)
        assert (late.value.cls, late.value.code, late.value.exit_code) == ("teardown", "delete-timeout", 16)
        assert "gpubox down again" in late.value.fix and statuses()[-1] == "created"
        # 9. Asked again once it's gone: nothing to delete (it returns False), and now the ledger records it.
        _until_gone(op, kind, name)
        assert LedgeredWriter(op, ledger).delete(gone) is False
        assert statuses()[-1] == "deleted" and ledger.replay().live() == []
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_waits_on_what_was_never_made_and_a_delete_answered_not_found(t2):
    dep, app_dir = t2.init_hero("gone")
    n = render.ResourceNames.of(dep)
    try:
        doc = harness.plan("deploy", app_dir)
        ic = next(r for r in doc["requests"] if r["kind"] == "inference-component")
        ledger = Ledger(state.ledger_path(dep))
        LedgeredWriter(None, ledger).record_plan(doc)
        op = harness.operator(dep)
        phases = Phases(harness.emitter(dep))
        # An endpoint that isn't there (Describe: "not found") ends the wait as a failure at once, never a 1 h wait.
        with pytest.raises(GpuboxError) as missing:
            sm_apply.wait_endpoint(op, n.endpoint, phases)
        assert (missing.value.cls, missing.value.code) == ("container", "endpoint-failed")
        assert missing.value.cause == "the endpoint failed: the endpoint disappeared"
        # The same for the IC: container-start fails with ic-missing, in one failed event.
        with pytest.raises(GpuboxError) as no_ic:
            sm_apply.wait_ic(op, ledger, ic, phases, dep=dep, gpu=False, since_ms=sm_apply.now_ms())
        assert (no_ic.value.cls, no_ic.value.code) == ("container", "ic-missing")
        failed = [e for e in read_events(state.events_path(dep)) if e["status"] == "failed"]
        assert [(e["phase"], e["error"]["code"]) for e in failed] == [("container-start", "ic-missing")]
        # A recreate that AWS refuses for anything but "already exists" (here the IC's endpoint was never created, as
        # in test_t2_deploy.py's refused create) is raised on its first attempt, never retried until create_fresh's
        # deadline, and Describe's "not found" records its intent deleted. Nothing is created: $0. The ledger shows
        # the one attempt (a retry writes a second intent); the clock only that it didn't wait the deadline out:
        # T2 (2026-10-13) measured the refusal and its Describe at 17.6 s, against 15 s it once asserted.
        deadline_s = 300
        t0 = time.monotonic()
        with pytest.raises(ClientError) as refused:
            LedgeredWriter(op, ledger).create_fresh(ic, deadline_s=deadline_s)
        assert sm_writer.refused(refused.value) and not sm_writer.already_exists(refused.value), refused.value.response
        assert time.monotonic() - t0 < deadline_s  # ended on the refusal, not at the deadline
        ic_records = [
            r["kind"] for r in ledger.records() if (r.get("resource_kind"), r.get("name")) == (ic["kind"], ic["name"])
        ]
        assert ic_records == ["intent", "deleted"]  # one attempt: no retry
        # A Delete that answers "not found" after Describe found the resource (another `down` removed it in
        # between) ends the delete: the resource is gone. That race is made deterministic here with an empty log
        # group (free; created as admin, tagged as this test's) and a delete whose call names this deployment's IC
        # log group, which was never created. The operator may delete both names (LogsOwnNames), so the answer is
        # AWS's own ResourceNotFoundException.
        endpoint_group, ic_group = n.log_groups
        t2.admin.client("logs").create_log_group(logGroupName=endpoint_group, tags={"gpubox:app": f"test-{dep}"})
        assert describe(op, "log-group", endpoint_group) is not None
        raced = {**render.delete_request("log-group", endpoint_group), "request": {"logGroupName": ic_group}}
        assert LedgeredWriter(op, ledger).delete(raced) is True  # it existed when Describe looked
        assert describe(op, "log-group", endpoint_group) is not None  # only the Delete's answer ended the wait
        assert describe(op, "log-group", ic_group) is None
        assert LedgeredWriter(op, ledger).delete(render.delete_request("log-group", endpoint_group)) is True
        assert describe(op, "log-group", endpoint_group) is None
        assert ledger.replay().live() == []  # nothing was ever created
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_deploy_refuses_code_changed_after_its_plan_before_any_create(t2):
    """deploy()'s own bundle check, behind the approval's re-render (test_t2_deploy.py's changed plan): app/ edited
    between the plan and the bundle phase is plan-changed, before any Model or endpoint exists. The weights phase ran
    first (it reuses or stages the shared weights, and writes this deployment's lease, which the reaper removes)."""
    dep, app_dir = t2.init_hero("changed")
    try:
        doc = harness.plan("deploy", app_dir)
        code = app_dir / "app" / "deployment.py"
        code.write_text(code.read_text() + "\n# edited after the plan\n")
        op = harness.operator(dep)
        with pytest.raises(GpuboxError) as changed:
            sm_apply.deploy(doc, harness.emitter(dep), aws=op, app_dir=app_dir)
        assert (changed.value.cls, changed.value.code, changed.value.exit_code) == ("preflight", "plan-changed", 10)
        assert changed.value.cause == "app/ changed after the plan was approved"
        assert "still billing" not in changed.value.fix  # no endpoint exists, so nothing bills
        failed = [e for e in read_events(state.events_path(dep)) if e["status"] == "failed"]
        assert [(e["phase"], e["error"]["code"]) for e in failed] == [("bundle", "plan-changed")]
        records = Ledger(state.ledger_path(dep)).records()
        assert not [r for r in records if r["kind"] in {"intent", "created"}], records  # nothing was created
        assert [b["role"] for b in Ledger(state.ledger_path(dep)).replay().blobs] == ["weights"]
    finally:
        assert t2.reap(dep) == []


PROBE = "gpubox start-watch probe"
WATCH_BOUND_S = 600  # about 10 min from the IC's create: the container's start and the watch's minute, not the timeout
MISSING_DIR = "/opt/ml/model/does-not-exist"  # M0 (f)'s crash loop: TEI's HF_MODEL_ID at a dir that isn't there
# The Ray app the hero deploys is the GLiNER2 fixture (init_hero), named by its own config.yaml, which Ray Serve's
# failed-app line quotes (never init's skeleton's "app": checked offline by test_t2_expectations)
FIXTURE_APP = yaml.safe_load((GLINER2_FIXTURE / "config.yaml").read_text(encoding="utf-8"))["applications"][0]["name"]
SHAPES = {  # the failure, and what the watch's cause names (logs.ENGINE_FATAL)
    "tei": "Error: Could not download model artifacts",  # TEI v1.9.4 router/src/lib.rs:108, once per container start
    "ray": f"Deploying app '{FIXTURE_APP}' failed with exception:",  # Ray Serve 2.59 application_state.py:901/914, once
}


def _tei_start_that_cant_succeed(t2) -> tuple[str, Path, dict]:
    """A TEI plan (bge-small on ml.c6i.xlarge) with M0 (f)'s fault put in its CreateModel body after the plan, so it
    is deployed at library level (deploy(), as test_deploy_refuses_code_changed_after_its_plan does): gpubox's own
    plan never renders it."""
    dep, app_dir = t2.init_model("watch-tei", "BAAI/bge-small-en-v1.5")
    doc = harness.plan("deploy", app_dir)
    assert doc["engine"]["family"] == "tei" and doc["instance_type"] == "ml.c6i.xlarge"
    harness.model_request(doc)["PrimaryContainer"]["Environment"]["HF_MODEL_ID"] = MISSING_DIR
    return dep, app_dir, doc


def _ray_app_that_cant_be_built(t2) -> tuple[str, Path, dict]:
    """A custom Ray app whose app/deployment.py raises at import: Ray Serve can't build it and its controller logs the
    failed app once, while the IC stays Creating."""
    dep, app_dir = t2.init_hero("watch-ray")
    code = app_dir / "app" / "deployment.py"
    code.write_text(f'raise RuntimeError("{PROBE}")\n' + code.read_text())
    doc = harness.plan("deploy", app_dir)
    assert doc["engine"]["family"] == "ray" and doc["instance_type"] == "ml.c6i.xlarge"
    return dep, app_dir, doc


@pytest.mark.aws
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_start_that_cant_succeed_stops_at_its_first_fatal_line(t2, approve_plan, shape):
    """R10's start watch on real starts (Task 10 review I3, I5): TEI's exit line, the recorded M0 (f) loop, and Ray's
    failed-app line each stop the deploy with engine-start-failed within about 10 min of the IC's create, not at its
    startup timeout plus apply's margin. The fix names gpubox down, which deletes the endpoint (SageMaker refuses an IC
    delete while it is Creating), and `down` leaves nothing. Cost: about 15 min of ml.c6i.xlarge each, about $0.05."""
    prefixes: tuple[str, ...] = ()
    dep = ""
    try:
        dep, app_dir, doc = (_tei_start_that_cant_succeed if shape == "tei" else _ray_app_that_cant_be_built)(t2)
        prefixes = harness.blob_prefixes(doc)
        with pytest.raises(GpuboxError) as failed:
            if shape == "tei":  # the body changed after the plan: library level, no consent re-render
                op = harness.operator(dep)
                sm_apply.deploy(doc, harness.emitter(dep), aws=op, app_dir=app_dir)
            else:
                harness.deploy(doc, approve_plan)
        err = failed.value
        assert (err.cls, err.code) == ("container", "engine-start-failed"), err
        assert err.cause.startswith(f"the engine can't start: {SHAPES[shape]}"), err.cause
        assert shape == "tei" or PROBE in err.cause + err.logs_tail
        assert "gpubox down" in err.fix and harness.ACCOUNT not in err.logs_tail
        evs = read_events(state.events_path(dep))
        created = next(e for e in evs if (e["phase"], e["status"]) == ("create-ic", "succeeded"))
        stopped = [e for e in evs if e["status"] == "failed"]
        assert [e["error"]["code"] for e in stopped] == ["engine-start-failed"], stopped
        took = (parse_ts(stopped[0]["ts"]) - parse_ts(created["ts"])).total_seconds()
        assert took < WATCH_BOUND_S < render.STARTUP_BY_ENGINE[shape] + sm_apply.IC_MARGIN_S, took
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        standing = t2.standing(dep, harness.gone_prefixes(prefixes, rec))
        # The one thing `down` cannot promise: CloudWatch can make a log group again from late delivery after the
        # sweep has already found nothing (teardown.recheck_log_groups' race, seen three times since 2026-10-13, this
        # test's own failure on 2026-11-19 among them). Such a group holds nothing and bills nothing, and the next
        # sweep takes it (reap.old_enough). Spike N deleted one after a failed start and watched for half an hour
        # without a single return (docs/spikes/logs/n-recheck.json), so no window can be measured that would close
        # the race -- and a group this `down` reported deleted, standing again, is not a leftover of down's.
        remade = {r["name"].rsplit("/", 1)[-1] for r in rec["deleted"] if r["kind"] == "log-group"}
        assert [s for s in standing if not (s["kind"] == "log-group" and s["name"].rsplit("/", 1)[-1] in remade)] == (
            []
        ), standing
    finally:
        if dep:
            assert t2.reap(dep) == []

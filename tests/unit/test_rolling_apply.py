"""Task 17A's apply, its pure parts on spike K's real Describe documents (docs/spikes/m1b/rolling.json): the request
sent for the live copies, the live check, the wait's bound, SageMaker's verdict and its errors, the hold's release and
the record put back after a rollback, the update's own event flow, and the phases' classes. roll(), send_update(),
roll_wait() and roll_back() call AWS: test_t2_rolling.py runs them (Task 20)."""

import copy
import time
from datetime import datetime, timedelta, timezone

import pytest
from botocore.exceptions import ClientError

from gpubox import events, phases, state
from gpubox.card import view as card_view
from gpubox.errors import GpuboxError
from gpubox.ledger import HOLD_KEY, Ledger
from gpubox.targets.sagemaker import apply, render, writer
from tests.harness.helpers import BLANK, HERO_SMOKE, PRICE
from tests.unit.test_rolling_render import V2, K, ic_of, serving, step, surged

# The record's IC Describes by (status, version, FailureReason set): v1 before and during B, v2 after B and during C,
# and v2 again once SageMaker kept it over C's bad Model
ICS = {
    (
        d["ic"]["InferenceComponentStatus"],
        d["ic"]["Specification"]["ModelName"].rsplit("-", 1)[1],
        bool(d["ic"].get("FailureReason")),
    ): d["ic"]
    for d in K["documents"]
    if (d.get("ic") or {}).get("Specification")
}
M1, M2, BAD = (f"gpubox-m1bk-b469ef-{v}" for v in ("v1", "v2", "bad"))
# Each version's Specification as the plan sends it: v1 and v2 as Describe returned them, C's bad one as the spike sent
S1, S2 = ICS["InService", "v1", False]["Specification"], ICS["InService", "v2", False]["Specification"]
SBAD = K["phases"]["C_bad"]["spec"]


def auto_plan():
    return render.reconcile(
        surged(V2, max_copies=2, instance_ceiling=3),
        serving(surged(max_copies=2), bounds=(0, 2)),
        wake=BLANK.wake,
        can_roll=True,
    )


def test_the_record_holds_the_five_ic_documents_these_tests_read():
    assert set(ICS) == {
        ("InService", "v1", False),
        ("Updating", "v1", False),
        ("InService", "v2", False),
        ("Updating", "v2", False),
        ("InService", "v2", True),
    }


def test_the_rolling_policy_goes_only_to_an_ic_with_two_or_more_desired_copies():
    roll = ic_of(auto_plan())
    assert "DeploymentConfig" not in apply.roll_call(roll, 1)["request"]  # SageMaker's blue/green (spike K)
    assert apply.roll_call(roll, 2)["request"]["DeploymentConfig"] == roll["rolling_policy"]
    assert "DeploymentConfig" not in roll["request"]  # the approved entry itself is left as it is
    one = ic_of(render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True))
    assert apply.roll_call(one, 3) == one  # no policy rendered (max 1): nothing to add


def test_spike_k_s_batch_size_refusal_is_known_and_nothing_else_is():
    """Review R1-5: the copies falling below 2 between the Describe and the call bring spike K's refusal back;
    send_update then sends the update once more without the policy, and re-raises any other error."""
    a = K["phases"]["A_rolling"]["error"]
    refused = ClientError({"Error": {"Code": a["code"], "Message": a["message"]}}, "UpdateInferenceComponent")
    assert apply.BATCH_REFUSED in a["message"] and apply.batch_refused(refused)
    other = ClientError({"Error": {"Code": "ValidationException", "Message": "bad StartupParameters"}}, "x")
    throttled = ClientError({"Error": {"Code": "ThrottlingException", "Message": a["message"]}}, "x")
    assert not apply.batch_refused(other) and not apply.batch_refused(throttled)


def test_two_copies_are_the_fewest_a_one_copy_batch_is_valid_for():
    """Spike K's refusal (phases.A_rolling): the batch must be 5% to 50% of the desired copies."""
    a = K["phases"]["A_rolling"]
    assert (a["accepted"], a["error"]["http"], a["error"]["code"]) == (False, 400, "ValidationException")
    rule = "greater than or equal to 5% and less than or equal to 50% of the desired copy count 1"
    assert rule in a["error"]["message"]
    assert min(n for n in range(1, 21) if 0.05 * n <= 1 <= 0.5 * n) == render.ROLLING_MIN_COPIES == 2


def test_the_update_starts_only_on_the_ic_the_plan_read():
    d = ICS["InService", "v1", False]
    spec = {k: v for k, v in d["Specification"].items() if k in render.SPEC_READ}
    back = {**render.roll_request(d["InferenceComponentName"], spec), "step": render.ROLLBACK}
    assert apply.check_live(d, back) == 1  # its desired copies
    zero = copy.deepcopy(d)
    zero["RuntimeConfig"].update(CurrentCopyCount=0, DesiredCopyCount=0)
    retimed = copy.deepcopy(d)  # the same Model, other startup timeouts: not what the rollback restores (R1-1)
    retimed["Specification"]["StartupParameters"] = {
        "ModelDataDownloadTimeoutInSeconds": 300,
        "ContainerStartupHealthCheckTimeoutInSeconds": 300,
    }
    for live in (zero, ICS["InService", "v2", False], retimed, None):  # scaled to zero, another Model or spec, gone
        with pytest.raises(GpuboxError) as e:
            apply.check_live(live, back)
        assert e.value.code == "plan-changed" and "plan again" in e.value.fix


def test_a_zero_copies_recreate_stops_if_a_call_woke_the_copy_since_the_plan():
    """Review R1-7: the plan said nothing serving goes down; right before the IC's delete, its copies are read again."""
    apply.check_idle(None)  # gone: nothing serving
    zero = copy.deepcopy(ICS["InService", "v1", False])
    zero["RuntimeConfig"].update(CurrentCopyCount=0, DesiredCopyCount=0)
    apply.check_idle(zero)
    with pytest.raises(GpuboxError) as e:
        apply.check_idle(ICS["InService", "v1", False])  # one copy: woken since the plan
    assert e.value.code == "plan-changed" and "serving copy" in e.value.cause


def test_the_wait_is_bounded_by_the_launch_and_the_new_copy_s_start():
    roll = ic_of(auto_plan())
    one, two = apply.roll_call(roll, 1), apply.roll_call(roll, 2)
    assert apply.roll_wait_s(one) == render.launch_s(one) + render.ic_deadline(one) == 600 + 3900
    timeout = roll["rolling_policy"]["RollingUpdatePolicy"]["MaximumExecutionTimeoutInSeconds"]
    assert apply.roll_wait_s(two) == 2 * timeout  # a rollout, then a rollback
    gpu = copy.deepcopy(one)  # review R1-6: a g6 endpoint took 27 min to come up (M0 (e)), so a GPU's launch bound
    gpu["request"]["Specification"]["ComputeResourceRequirements"]["NumberOfAcceleratorDevicesRequired"] = 1
    assert render.launch_s(gpu) == render.ROLL_LAUNCH_S["gpu"] == apply.ENDPOINT_DEADLINE_S
    assert apply.roll_wait_s(gpu) == 3600 + 3900
    per_copy = render.ic_deadline(gpu) + render.ROLL_BAKE_S + render.ROLL_LAUNCH_S["gpu"]
    assert render.roll_policy(gpu, 2)["RollingUpdatePolicy"]["MaximumExecutionTimeoutInSeconds"] == 2 * per_copy
    short = copy.deepcopy(one)  # spike K's bad Model: both startup timeouts 300 s
    short["request"]["Specification"]["StartupParameters"] = {
        "ModelDataDownloadTimeoutInSeconds": 300,
        "ContainerStartupHealthCheckTimeoutInSeconds": 300,
    }
    assert apply.roll_wait_s(short) == 1500 > K["phases"]["C_bad"]["events"]["ic_in_service_again_s"]
    assert apply.roll_wait_s(one) > K["phases"]["B_default"]["events"]["ic_in_service_again_s"]


def test_the_verdict_reads_the_whole_specification_and_never_the_failure_reason_alone():
    def out(doc, ep, new=S2, old=S1, seen=True, **kw):
        return apply.roll_outcome(doc, ep, new=new, old=old, seen_updating=seen, **kw)

    assert out(ICS["InService", "v1", False], "InService", seen=False) == "updating"  # not begun
    assert out(ICS["Updating", "v1", False], "Updating") == "updating"  # the old Specification shown
    assert out(ICS["InService", "v2", False], "InService") == "done"  # B
    assert out(ICS["InService", "v2", False], "InService", seen=False) == "updating"  # a first poll before Updating
    assert out(ICS["InService", "v2", True], "InService", new=SBAD, old=S2) == "rolled-back"  # C
    assert out(ICS["InService", "v2", True], "InService") == "done"  # a stale FailureReason
    assert out(ICS["InService", "v2", False], "UpdateRollbackFailed") == "rollback-failed"
    assert out(None, "InService") == "failed"
    assert out(ICS["InService", "v1", False], "InService", new=SBAD, old=S2) == "failed"  # a third Specification
    assert out(ICS["Updating", "v1", False], "Updating", elapsed=4501.0, limit=4500) == "timeout"


def test_an_update_that_keeps_the_model_is_judged_on_its_specification():
    """Review R1-1: a startup_timeout-only update has new and old of one ModelName. C's bad Specification with v2's
    Model is that case: SageMaker kept v2 with its 900 s StartupParameters (final_ic), never the sent 300 s."""
    same = {**SBAD, "ModelName": M2}
    kept = K["final_ic"]
    assert render.spec_differs(same, kept["Specification"]) and not render.spec_differs(S2, kept["Specification"])
    assert apply.roll_outcome(kept, "InService", new=same, old=S2, seen_updating=True) == "rolled-back"
    assert apply.roll_outcome(kept, "InService", new=same, old=S2, seen_updating=False) == "updating"
    assert apply.roll_outcome(kept, "InService", new=S2, old=same, seen_updating=True) == "done"  # a rollback that took


def test_a_swap_on_an_ic_sagemaker_cached_by_default_is_done_once_the_cache_is_off():
    """The vLLM T2 on ml.p4d.24xlarge (2026-10-18): gpubox made the IC with no DataCacheConfig and SageMaker cached it
    by default, so the live (old) Specification held EnableCaching true and the swap ended update-failed. The update
    sends false; Describe then says false or nothing, and off is one value on either side: `done`, whether the sent
    Specification has gpubox's false or (an older plan's) no block. A cache SageMaker kept is no Specification sent."""
    old = {**S1, "DataCacheConfig": {"EnableCaching": True}}
    bare = {k: v for k, v in S2.items() if k != "DataCacheConfig"}
    off = {**bare, "DataCacheConfig": {"EnableCaching": False}}
    for new in (off, bare):
        for after in (off, bare):
            done = {"InferenceComponentStatus": "InService", "Specification": after}
            assert apply.roll_outcome(done, "InService", new=new, old=old, seen_updating=True) == "done", (new, after)
        during = {"InferenceComponentStatus": "Updating", "Specification": old}
        assert apply.roll_outcome(during, "Updating", new=new, old=old, seen_updating=True) == "updating"
    kept = {
        "InferenceComponentStatus": "InService",
        "Specification": {**bare, "DataCacheConfig": {"EnableCaching": True}},
    }
    assert apply.roll_outcome(kept, "InService", new=off, old=old, seen_updating=True) == "failed"


def test_an_update_has_begun_once_seen_updating_or_modified_after_the_call():
    """The first poll can come before SageMaker marks the IC Updating; an update between two polls still counts."""
    upd = ICS["Updating", "v1", False]
    called = datetime.fromisoformat(upd["LastModifiedTime"]) - timedelta(seconds=1)  # B's call, just before it began
    assert apply.began(upd, called)
    assert not apply.began(ICS["InService", "v1", False], called)  # last changed before the call
    assert apply.began(ICS["InService", "v2", False], called)  # done between two polls: LastModifiedTime is later
    assert not apply.began(None, called)


def test_sagemaker_keeping_the_old_version_is_classed_from_its_reason():
    kept = apply.roll_error(
        "rolled-back",
        ICS["InService", "v2", True],
        first="Error: Could not download model artifacts",
        limit=1500,
        logs_tail="tail",
    )
    assert (kept.cls, kept.code) == ("health", "rolled-back")  # "did not pass the ping health check": ic_failure's rule
    assert "SageMaker kept the previous version, which still serves" in kept.cause and "ping health check" in kept.cause
    assert "Could not download model artifacts" in kept.cause and kept.logs_tail == "tail"
    failed = apply.roll_error("rollback-failed", None, first=None, limit=1, logs_tail="")
    assert failed.code == "rollback-failed" and "AWS Support" in failed.cause and "gpubox down" in failed.fix
    late = apply.roll_error("timeout", ICS["Updating", "v1", False], first=None, limit=4500, logs_tail="")
    assert (late.cls, late.code) == ("capacity", "timeout") and "4500 s" in late.cause and "gpubox status" in late.fix
    assert apply.roll_error("failed", None, first=None, limit=1, logs_tail="").code == "update-failed"
    assert apply.ROLLED_BACK == "gpubox rolled back: the previous version serves again"


def test_the_first_window_outlasts_the_update_its_smoke_and_its_rollback():
    """Review R1-2, R2-6: the hold sets MinCapacity only, and the last deploy's window (Min 0 / Max 0 at its time)
    overrides it, so update-ic puts the plan's own window first, counted from the update's longest end; scaling-armed
    puts it again from the smoke's end, as start's rewindow does. The window puts stay `update` in a rolling plan."""
    out = render.reconcile(
        surged(V2, instance_ceiling=2, warm_s=14400), serving(surged(warm_s=14400)), wake=BLANK.wake, can_roll=True
    )
    roll, back = ic_of(out), step(out, render.ROLLBACK)
    longest = apply.roll_wait_s(roll) + apply.SMOKE_DEADLINE_S + apply.roll_wait_s(back)
    assert apply.update_bound_s(roll, back) == longest
    n = render.ResourceNames.of(BLANK.deployment)
    window = apply.window_of({"deployment": BLANK.deployment, "requests": out})
    assert [r["name"] for r in window] == [n.warm_until, n.warm_until_2]
    auto = ic_of(auto_plan())  # with a rolling policy: its longer, policy-bounded wait counts
    assert apply.update_bound_s(auto, step(auto_plan(), render.ROLLBACK)) == (
        2 * apply.roll_wait_s(apply.roll_call(auto, 2)) + apply.SMOKE_DEADLINE_S
    )


def test_the_update_s_hold_is_pending_only_once_sent_and_goes_back_to_the_old_floor_when_nothing_changed():
    """Review R1-12: before its hold is sent, a rolling plan's failure says no hold may be in place, and then it says
    the update's. Review R1-9: when SageMaker kept the old version (or never got the update, R1-4), the release puts
    back the min copies the plan read, not the new plan's."""
    warm = serving(surged(), bounds=(1, 1))  # a warm deployment (min 1) updated to demo (min 0)
    out = render.reconcile(surged(V2, instance_ceiling=2), warm, wake=BLANK.wake, can_roll=True)
    plan = {"deployment": BLANK.deployment, "requests": out}
    assert step(out, render.HOLD)["kept_min"] == 1
    assert step(out, render.RELEASE)["request"]["MinCapacity"] == 0  # done: the new plan's floor
    kept, hold = apply.kept_release(plan), step(out, render.HOLD)
    assert kept is not None
    assert (kept["request"]["MinCapacity"], kept["step"], kept["name"]) == (1, render.RELEASE, hold["name"])
    assert apply.kept_release({"requests": render.deploy_requests(BLANK)}) is None  # a create holds nothing
    rel = apply.PendingRelease.of(plan)
    err = GpuboxError("capacity", "timeout", "c", "f")
    assert not rel.pending and rel.note(err) is err  # nothing held yet: no hold words
    rel.held = True
    assert rel.pending and "for the update and its smoke" in rel.note(GpuboxError("capacity", "timeout", "c", "f")).fix
    start = apply.PendingRelease.of(
        {
            "deployment": BLANK.deployment,
            "requests": [
                render.target_update(
                    render.ResourceNames.of(BLANK.deployment).resource_id, min_copies=0, step=render.RELEASE
                )
            ],
        }
    )
    assert start.pending  # a deploy releasing a killed start's hold: pending from its first phase, as today


def test_a_rollback_puts_back_the_record_of_what_serves(gpubox_home):
    """Review R1-3, R2-5: deploy writes plan.json and deployed.json before any phase; once SageMaker kept the old
    version, or gpubox rolled back, the old one serves, so they are put back. The ledger isn't touched."""
    dep = BLANK.deployment
    before = ({"command": "deploy", "plan_hash": "1" * 64}, {"v": 1, "plan_hash": "1" * 64, "requests": []})
    state.atomic_write_json(state.plan_path(dep), before[0])
    state.atomic_write_json(state.deployed_path(dep), before[1])
    kept = apply.Previous.read(dep)
    state.atomic_write_json(state.plan_path(dep), {"command": "deploy", "plan_hash": "2" * 64})  # what deploy writes
    state.atomic_write_json(state.deployed_path(dep), {"v": 1, "plan_hash": "2" * 64, "requests": []})
    kept.restore()
    assert (state.last_plan(dep), state.last_deploy(dep)) == before
    assert not state.ledger_path(dep).exists()
    apply.Previous.read("other-0a1b2c").restore()  # nothing recorded before: nothing written
    assert state.last_plan("other-0a1b2c") is None


def test_an_update_has_its_own_flow_and_its_phases_hold_counts_only():
    assert events.FLOWS["sagemaker-update"] == [
        *events.FLOWS["sagemaker-deploy"][:7],
        "update-ic",
        "smoke",
        "rollback-ic",
        "scaling-armed",
        "ready",
    ]
    assert "update-ic" not in events.FLOWS["sagemaker-deploy"]  # a first deploy's phases stay its flow (test_t2_deploy)
    for phase in ("update-ic", "rollback-ic"):
        ok = {"seconds": 476.7, "instances": 2, "rolling": False}
        events.validate_event(
            {
                "v": 1,
                "ts": events.now_ts(),
                "deployment": BLANK.deployment,
                "phase": phase,
                "status": "succeeded",
                "detail": ok,
            }
        )
        with pytest.raises(events.SchemaError):  # counts and timings only, never a name
            events.validate_event(
                {
                    "v": 1,
                    "ts": events.now_ts(),
                    "deployment": BLANK.deployment,
                    "phase": phase,
                    "status": "succeeded",
                    "detail": {"model": M2},
                }
            )
    assert phases.CLASS_OF["update-ic"] == phases.CLASS_OF["rollback-ic"] == "capacity"


# ---- fix round 1 (task-17A-review.md) ------------------------------------------------------------------------------


def rolling_plan() -> dict:
    out = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    return {
        "deployment": BLANK.deployment,
        "command": "deploy",
        "requests": out,
        "price_per_hour": PRICE,
        "idle_tail": "unknown",
        "smoke": HERO_SMOKE,
        "plan_hash": "2" * 64,
    }


def failure() -> GpuboxError:
    return GpuboxError("capacity", "timeout", "c", "f")


def test_a_deploy_over_a_recorded_hold_says_so_from_its_first_phase_in_the_hold_s_own_words():
    """Review I2: an update in place over a hold the ledger already records (a killed start's, a timed-out update's)
    is pending from its first phase: that hold may keep the copy whatever the update does. Review Minor 9: a deploy
    that releases an earlier update's hold says it is an update's, never start's."""
    rolling = rolling_plan()
    assert not apply.PendingRelease.of(rolling).pending  # no hold recorded: pending once roll sends its own
    over = apply.PendingRelease.of(rolling, hold="held")
    assert over.pending and "for the update and its smoke" in over.note(failure()).fix
    rid = render.ResourceNames.of(BLANK.deployment).resource_id
    release_only = {
        "deployment": BLANK.deployment,
        "requests": [render.target_update(rid, min_copies=0, step=render.RELEASE)],
    }
    left = apply.PendingRelease.of(release_only, hold="held-update").note(failure()).fix
    assert "an earlier update in place's" in left and "start's smoke" not in left
    assert "start's smoke" in apply.PendingRelease.of(release_only, hold="held").note(failure()).fix
    assert "start's smoke" in apply.PendingRelease.of(release_only).note(failure()).fix  # a ledger with no record


def test_the_update_s_time_is_the_attempt_sagemaker_accepted():
    """Review Minor 4: send_update's busy retries can outlast a copy change, whose end leaves the IC InService with
    the old Specification and a LastModifiedTime after the first attempt. Counted from the accepted attempt (stamped:
    the time right before the try that returned) the update hasn't begun, so the first poll reads `updating`;
    counted from the first attempt it would read rolled-back."""
    tries: list[datetime] = []

    def busy_once() -> None:
        tries.append(datetime.now(timezone.utc))
        if len(tries) == 1:
            raise ClientError({"Error": {"Code": "ValidationException", "Message": "Status is in-progress"}}, "x")

    called = writer.retry_busy(apply.stamped(busy_once), deadline=time.monotonic() + 60, poll_s=0)
    assert len(tries) == 2 and tries[0] < called <= tries[1]
    d = ICS["InService", "v1", False]
    modified = datetime.fromisoformat(d["LastModifiedTime"])
    first, accepted = modified - timedelta(seconds=30), modified + timedelta(seconds=1)
    assert apply.began(d, first) and not apply.began(d, accepted)
    assert apply.roll_outcome(d, "InService", new=S2, old=S1, seen_updating=apply.began(d, accepted)) == "updating"
    assert apply.roll_outcome(d, "InService", new=S2, old=S1, seen_updating=apply.began(d, first)) == "rolled-back"


def offline(plan: dict, release: apply.PendingRelease):
    """A real deploy's ledger and phases from create-endpoint on (deploy_billing with this `release`), for the
    offline tier: no credentials anywhere, so every AWS call stops at signing (test_smoke_arming's session)."""
    from gpubox.events import Emitter
    from gpubox.ledger import Ledger

    ledger = Ledger(state.ledger_path(plan["deployment"]))
    ledger.append(
        "header",
        deployment=plan["deployment"],
        target="sagemaker",
        account="1" * 12,
        region="us-east-1",
        plan_hash="0" * 64,
    )
    ph = phases.Phases(
        Emitter(plan["deployment"], path=state.events_path(plan["deployment"]), json_out=False, echo=False)
    )
    apply.deploy_billing(ph, plan, ledger, release)
    return ledger, ph


def hash_of(record: dict | None) -> str | None:
    return (record or {}).get("plan_hash")


def recorded(dep: str) -> apply.Previous:
    """What deploy keeps before it rewrites plan.json and deployed.json, then what it writes (the new plan's)."""
    state.atomic_write_json(state.plan_path(dep), {"command": "deploy", "plan_hash": "1" * 64})
    state.atomic_write_json(state.deployed_path(dep), {"v": 1, "plan_hash": "1" * 64, "requests": []})
    kept = apply.Previous.read(dep)
    state.atomic_write_json(state.plan_path(dep), {"command": "deploy", "plan_hash": "2" * 64})
    state.atomic_write_json(state.deployed_path(dep), {"v": 1, "plan_hash": "2" * 64, "requests": []})
    return kept


def test_an_update_that_stops_at_its_first_check_says_no_hold_and_puts_the_record_back(gpubox_home):
    """Review Minor 10 and 7: roll's first Describe can't be made (no credentials), so nothing was held or sent:
    its one failed event says no hold may be in place, the ledger has no held-update, and the record is the version
    that serves again (plan.json and deployed.json as they were)."""
    from tests.unit.test_smoke_arming import session

    plan, dep = rolling_plan(), BLANK.deployment
    release = apply.PendingRelease.of(plan)
    ledger, ph = offline(plan, release)
    previous = recorded(dep)
    with pytest.raises(GpuboxError) as e:
        apply.roll(session(), ledger, ph, plan, ic_of(plan["requests"]), deletes=[], release=release, previous=previous)
    assert e.value.emitted and "may still be in place" not in e.value.fix, e.value.fix
    assert [(x["phase"], x["status"]) for x in events.read_events(state.events_path(dep))] == [
        ("update-ic", "started"),
        ("update-ic", "failed"),
    ]
    assert "scale_hold" not in ledger.replay().settings and not release.held
    assert (hash_of(state.last_plan(dep)), hash_of(state.last_deploy(dep))) == ("1" * 64, "1" * 64)


def test_a_ctrl_c_before_the_update_is_sent_puts_the_record_back(gpubox_home):
    """Review N5: a Ctrl-C before UpdateInferenceComponent is being sent (here at roll's first Describe, raised by
    botocore's before-call hook, test_t2_skeleton's way) changed nothing in SageMaker, so the record is the version
    that serves again. Only a Ctrl-C at the update's own call may come after SageMaker accepted it, and keeps the
    record (test_t2_rolling's)."""
    from tests.unit.test_smoke_arming import session

    plan, dep = rolling_plan(), BLANK.deployment
    release = apply.PendingRelease.of(plan)
    ledger, ph = offline(plan, release)
    previous = recorded(dep)
    aws, fired = session(), []

    def ctrl_c(**kw) -> None:
        fired.append(kw["model"].name)
        raise KeyboardInterrupt

    aws.session.events.register("before-call.sagemaker.DescribeInferenceComponent", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        apply.roll(aws, ledger, ph, plan, ic_of(plan["requests"]), deletes=[], release=release, previous=previous)
    assert fired == ["DescribeInferenceComponent"]
    assert "scale_hold" not in ledger.replay().settings and not release.held  # nothing held either
    assert (hash_of(state.last_plan(dep)), hash_of(state.last_deploy(dep))) == ("1" * 64, "1" * 64)


@pytest.mark.parametrize("hold", [None, "held", "held-update"])
def test_deploy_reads_the_ledger_s_hold_so_an_update_over_one_says_it_from_its_first_failure(
    gpubox_home, tmp_path, hold
):
    """Review N1, I2's wiring in apply.deploy: the PendingRelease it makes reads the hold the ledger records (a
    killed start's, a timed-out update's), so an update in place over one says that hold may still be in place from
    the first phase that fails, here `bundle` (app/ isn't the approved bundle: plan-changed before any AWS call; the
    endpoint is live, so it bills from the first phase). With no hold recorded, an update says none until roll sends
    its own."""
    from tests.unit.test_smoke_arming import session

    plan = {**rolling_plan(), "account": "1" * 12, "region": "us-east-1"}
    dep = plan["deployment"]
    ledger = Ledger(state.ledger_path(dep))
    ledger.append(
        "header", deployment=dep, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64
    )
    for kind in ("intent", "created"):  # a live endpoint: the ledger's generation isn't finished, so it isn't rotated
        ledger.append(kind, resource_kind="endpoint", name=render.ResourceNames.of(dep).endpoint)
    if hold is not None:
        ledger.append("setting", key=HOLD_KEY, value=hold)
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "deployment.py").write_text("print('not the approved bundle')\n")
    emit = events.Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        apply.deploy(plan, emit, aws=session(), app_dir=tmp_path)
    assert e.value.code == "plan-changed", e.value
    assert [x["phase"] for x in events.read_events(state.events_path(dep)) if x["status"] == "failed"] == ["bundle"]
    assert ("may still be in place" in e.value.fix) is (hold is not None), e.value.fix
    if hold is not None:
        assert apply.UPDATE_HOLD in e.value.fix and "the update ended before releasing it" in e.value.fix


@pytest.mark.parametrize("step", [render.ROLLBACK, render.HOLD])
def test_an_update_whose_plan_has_no_rollback_or_hold_is_refused_before_any_call(gpubox_home, step):
    """Review Minor 10: roll is only for a plan render._rolled made, which always has both; any other is
    plan-changed, with no AWS call (the session would fail at signing)."""
    from tests.unit.test_smoke_arming import session

    plan = {**rolling_plan(), "requests": [r for r in rolling_plan()["requests"] if r.get("step") != step]}
    release = apply.PendingRelease.of(plan)
    ledger, ph = offline(plan, release)
    with pytest.raises(GpuboxError) as e:
        apply.roll(session(), ledger, ph, plan, ic_of(plan["requests"]), deletes=[], release=release)
    assert e.value.code == "plan-changed" and "plan again" in e.value.fix


def test_a_rollback_that_fails_too_says_the_new_version_serves_and_keeps_its_record(gpubox_home):
    """Review Minor 10: a failed smoke on an update in place sends the rollback, here unreadable (no credentials):
    the smoke's error says the rollback failed too and the new version still serves, rollback-ic has its started
    event only, and the record stays the new version's (it serves). The hold roll sent may still be in place."""
    from tests.unit.test_smoke_arming import session

    plan, dep = rolling_plan(), BLANK.deployment
    release = apply.PendingRelease.of(plan)
    release.held = True  # as roll leaves it once its hold is sent
    ledger, ph = offline(plan, release)
    previous = recorded(dep)
    with pytest.raises(GpuboxError) as e:
        apply.smoke_and_arm(session(), ledger, ph, plan, release=release, previous=previous)
    fix = e.value.fix
    assert "gpubox's rollback to the previous version failed too" in fix and "the new version still serves" in fix
    assert apply.ROLLED_BACK not in fix and "may still be in place" in fix
    seen = [(x["phase"], x["status"]) for x in events.read_events(state.events_path(dep))]
    assert ("rollback-ic", "started") in seen and ("rollback-ic", "succeeded") not in seen, seen
    assert hash_of(state.last_plan(dep)) == hash_of(state.last_deploy(dep)) == "2" * 64


def test_after_a_passed_smoke_the_hold_is_released_before_an_arming_failure_is_raised():
    """Review Minor 6: since Task 17A every update in place carries a hold. scaling-armed tries its release before it
    raises scaling-not-armed (as the failed-smoke path does), so an arming failure never also keeps min copies 1;
    the error says the hold only when the release failed too (PendingRelease.note). Armed, the hold is kept through
    the idle tail and held_error comes only when that fails."""
    assert apply.armed_steps(False) == ["release", "not-armed"]
    assert apply.armed_steps(True) == ["tail-hold", "held"]


def test_the_raw_requests_show_each_update_s_rolling_policy():
    """Review Minor 11 (c): "Show raw requests" names the DeploymentConfig each update may send."""

    out = auto_plan()
    raw = [r for r in card_view.raw_requests({"requests": out}) if r["api"] == render.ROLL_API]
    assert [r.get("rolling_policy") for r in raw] == [
        ic_of(out)["rolling_policy"],
        step(out, render.ROLLBACK)["rolling_policy"],
    ]
    assert all(r["rolling_policy"]["RollingUpdatePolicy"]["MaximumBatchSize"]["Value"] == 1 for r in raw)

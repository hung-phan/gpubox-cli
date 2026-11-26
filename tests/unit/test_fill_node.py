"""Fill the node (2026-10-23), task 1: k copies an instance (render.per_instance), the requests that use it (the IC's
copy count and BINPACK, the wake and hold sizes, the surge ceiling), the update's batches and the apply's holds. Pure:
no AWS call."""

import dataclasses

import pytest

from gpubox import instances
from gpubox.card import cost as card_cost, lines as card_text
from gpubox.card.lines import EngineCard
from gpubox.card.view import ConsentView
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import apply, card as sm_card, render
from gpubox.targets.sagemaker.lifecycle import DEADLINE_S, settled
from gpubox.targets.sagemaker.render import ScalingBounds
from gpubox.targets.sagemaker.view import SageMakerView
from tests.harness.helpers import live_of
from tests.unit.test_multi_gpu import G6, P4D
from tests.unit.test_rolling_render import serving
from tests.unit.test_sagemaker_render import DEP, inputs

C6I = "ml.c6i.xlarge"
BINPACK = render.PACKED


def p4d(n: int = 1, **kw):
    return inputs(instance_type=P4D, engine=images.for_instance(P4D), ic=render.gpu_ic(P4D, n), **kw)


def one(reqs, kind):
    return next(r for r in reqs if r["kind"] == kind and not r.get("step"))["request"]


def step(reqs, name):
    found = render.step_of(reqs, name)
    assert found is not None, name
    return found


def graviton() -> str:
    return next(t for t, i in instances.load().items() if i.arch == "arm64")


def test_per_instance_divides_the_gpus_by_a_copys_reservation():
    assert [render.per_instance(P4D, render.gpu_ic(P4D, n)) for n in (1, 2, 3, 5, 8)] == [8, 4, 2, 1, 1]
    assert render.per_instance("ml.g6.12xlarge", None) == 4
    assert render.per_instance(P4D, None) == 8
    assert render.per_instance(G6, None) == render.per_instance(C6I, None) == 1
    assert render.per_instance(graviton(), render.cpu_ic(graviton())) == 1
    assert render.per_instance(P4D, {**render.gpu_ic(P4D, 1), "NumberOfAcceleratorDevicesRequired": 1.0}) == 8
    assert render.per_instance(P4D, render.CPU_IC) == 1  # a CPU reservation on a GPU type
    for t, i in instances.load().items():
        if not i.gpu or i.gpu["count"] == 1:
            assert render.per_instance(t, None) == 1


def test_k_copies_fit_every_gpu_type_of_the_catalog():
    for t, row in instances.load().items():
        count = int(row.gpu["count"]) if row.gpu else 0
        for n in range(1, count + 1):
            ic, k = render.gpu_ic(t, n), render.per_instance(t, render.gpu_ic(t, n))
            assert k * n <= count, (t, n)
            assert k * ic["NumberOfCpuCoresRequired"] <= row.cores, (t, n)
            assert k * ic["MinMemoryRequiredInMb"] <= row.memory_gib * 1024, (t, n)


def test_instances_for_rounds_up_and_fixed_means_two_or_more_instances():
    assert [render.instances_for(c, 8) for c in (1, 8, 9, 16)] == [1, 1, 2, 2]
    assert not render.fixed((8, 8), 8) and render.fixed((16, 16), 8) and render.fixed((2, 2), 1)
    assert not render.fixed((0, 16), 8) and not render.fixed((1, 1), 1)


def test_a_packed_deploy_asks_for_one_instances_copies():
    reqs = render.deploy_requests(p4d(1, min_copies=0, max_copies=8, surge=1, wake="traffic"))
    target = one(reqs, "scalable-target")
    assert (target["MinCapacity"], target["MaxCapacity"]) == (0, 8)
    variant = one(reqs, "endpoint-config")["ProductionVariants"][0]
    assert variant["ManagedInstanceScaling"]["MaxInstanceCount"] == 2
    assert one(reqs, "inference-component")["RuntimeConfig"]["CopyCount"] == 8
    wake = next(r for r in reqs if r["kind"] == "scaling-policy" and r["name"].endswith("-wake"))
    assert wake["request"]["StepScalingPolicyConfiguration"]["StepAdjustments"][0]["ScalingAdjustment"] == 8
    assert step(reqs, render.HOLD)["request"]["MinCapacity"] == 8
    for max_copies, ceiling in ((16, 2), (24, 4)):
        got = render.deploy_requests(p4d(1, max_copies=max_copies, surge=1, instance_ceiling=2))
        assert (
            one(got, "endpoint-config")["ProductionVariants"][0]["ManagedInstanceScaling"]["MaxInstanceCount"]
            == ceiling
        )
    render.validate(reqs)


@pytest.mark.parametrize("instance", [G6, C6I])
def test_a_one_copy_instance_renders_today_s_requests(instance):
    reqs = render.deploy_requests(
        inputs(instance_type=instance, engine=images.for_instance(instance), max_copies=3, surge=1, wake="traffic")
    )
    ic = one(reqs, "inference-component")
    assert ic["RuntimeConfig"]["CopyCount"] == 1 and "SchedulingConfig" not in ic["Specification"]
    assert one(reqs, "endpoint-config")["ProductionVariants"][0]["ManagedInstanceScaling"]["MaxInstanceCount"] == 4
    wake = next(r for r in reqs if r["kind"] == "scaling-policy" and r["name"].endswith("-wake"))
    assert wake["request"]["StepScalingPolicyConfiguration"]["StepAdjustments"][0]["ScalingAdjustment"] == 1
    assert step(reqs, render.HOLD)["request"]["MinCapacity"] == 1


def test_a_packed_ic_binpacks_and_a_single_copy_ic_is_unchanged():
    packed = render.deploy_requests(p4d(1, max_copies=8))
    assert one(packed, "inference-component")["Specification"]["SchedulingConfig"] == BINPACK
    assert BINPACK["AvailabilityZoneBalance"] == {
        "EnforcementMode": "PERMISSIVE"
    }  # SageMaker refuses BINPACK without it
    render.validate(packed)
    for reqs in (render.deploy_requests(p4d(8)), render.deploy_requests(inputs())):
        assert "SchedulingConfig" not in one(reqs, "inference-component")["Specification"]


def test_a_start_never_holds_or_asks_over_its_max():
    def start(**kw):
        return render.lifecycle_requests(DEP, "start", has_target=True, per_instance=8, **kw)

    def copies(reqs):
        return one(reqs, "inference-component")["DesiredRuntimeConfig"]["CopyCount"]

    reqs = start(min_copies=0, max_copies=1)
    assert copies(reqs) == 1 and step(reqs, render.HOLD)["request"]["MinCapacity"] == 1
    assert next(r for r in reqs if r["kind"] == "scalable-target")["request"]["MaxCapacity"] == 1
    reqs = start(min_copies=0, max_copies=8)
    assert copies(reqs) == 8 and step(reqs, render.HOLD)["request"]["MinCapacity"] == 8
    assert step(reqs, render.RELEASE)["request"]["MinCapacity"] == 0
    warm = start(min_copies=8, max_copies=8)
    assert copies(warm) == 8 and render.step_of(warm, render.RELEASE_AT) is None
    stop = render.lifecycle_requests(DEP, "stop", has_target=True, per_instance=8, min_copies=0, max_copies=8)
    assert copies(stop) == 0


def test_a_redeploy_hold_is_capped_at_the_live_max():
    old = render.deploy_requests(p4d(1, max_copies=8))
    new = render.deploy_requests(p4d(1, max_copies=8, wake="traffic"))
    for copies, live_max, held in (((0, 0), 1, 1), ((0, 0), 8, 8), ((1, 1), 1, 1), ((1, 1), 8, 8), ((2, 4), 1, 1)):
        live = live_of(old, copies=copies, bounds=(0, live_max))
        hold = step(render.reconcile(new, live, wake="traffic"), render.HOLD)
        assert hold["request"]["MinCapacity"] == held and bool(hold.get("wakes")) == (copies == (0, 0))


def test_a_waking_holds_wait_settles_at_or_above_its_copies_and_a_scale_down_wait_stays_exact():
    d = {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 9, "DesiredCopyCount": 9}}
    assert settled(d, 8, at_least=True) and not settled(d, 8)
    assert not settled(d, 10, at_least=True)
    assert settled(d, None, at_least=True) and settled(
        {**d, "RuntimeConfig": {"CurrentCopyCount": 8, "DesiredCopyCount": 8}}, 8
    )


def test_starts_wait_settles_at_one_copy_or_more_and_a_stops_wait_stays_exact():
    """Final review M1: start's last wait is InService with at least one copy. InService means every copy asked for is
    up, so with no scale-in it still waits for all k, and after one (8 asked for, 3 left) it settles instead of timing
    out; the hold then asks for k again. A stop's wait matches 0 exactly."""
    from gpubox.targets.sagemaker import lifecycle

    def ic(status, current, desired):
        return {
            "InferenceComponentStatus": status,
            "RuntimeConfig": {"CurrentCopyCount": current, "DesiredCopyCount": desired},
        }

    start, stop = {"command": "start", "wake": "traffic"}, {"command": "stop", "wake": "start"}
    last = lifecycle.final_copies(start, 8)
    assert last == 1 and lifecycle.final_copies(start, 0) == 0 and lifecycle.final_copies(stop, 0) == 0
    assert not settled(ic("Updating", 3, 8), last, at_least=True)  # still loading the k-th: wait
    assert settled(ic("InService", 3, 3), last, at_least=True) and not settled(ic("InService", 3, 3), 8)
    assert settled(ic("InService", 8, 8), last, at_least=True) and settled(ic("InService", 2, 2), 1, at_least=True)
    assert not settled(ic("InService", 0, 0), last, at_least=True)  # read before the copies' update took
    assert not settled(ic("InService", 1, 1), 0)  # a stop's wait
    plan = {"requests": render.lifecycle_requests(DEP, "start", has_target=True)}
    waits = {
        c: [r for s, r in lifecycle.steps({**plan, "command": c}) if s in {"settle", "wait"}] for c in ("start", "stop")
    }
    assert waits == {
        "start": [{}, {"at_least": True, "asked": True}],  # only the last wait, and only start's
        "stop": [{"at_least": False, "asked": False}],
    }, waits


def test_an_update_goes_blue_green_up_to_one_instance_then_in_batches_of_half():
    def req(batch: int):
        entry = render.roll_request("gpubox-x", {"ModelName": "m"})
        policy = render.roll_policy({"request": {"Specification": {}}}, 16, per_instance=batch)
        return {**entry, "rolling_policy": policy}

    def sent(r, desired):
        cfg = apply.roll_call(r, desired)["request"].get("DeploymentConfig")
        return cfg and (
            cfg["RollingUpdatePolicy"]["MaximumBatchSize"],
            cfg["RollingUpdatePolicy"]["RollbackMaximumBatchSize"],
        )

    r = req(8)
    assert apply.batch_of(r) == 8 and sent(r, 8) is None
    for desired, batch in ((14, 7), (9, 4), (16, 8)):
        want = {"Type": "COPY_COUNT", "Value": batch}
        assert sent(r, desired) == (want, want)
    r = req(1)
    assert sent(r, 1) is None
    assert apply.roll_call(r, 2) == {**r, "request": {**r["request"], "DeploymentConfig": r["rolling_policy"]}}
    assert apply.batch_of({"request": {}}) == 1
    wait = r["rolling_policy"]["RollingUpdatePolicy"]["MaximumExecutionTimeoutInSeconds"]
    assert apply.update_bound_s(r, r) == 2 * (2 * wait) + apply.SMOKE_DEADLINE_S


def test_a_rolled_packed_update_keeps_the_old_floor_and_times_an_extra_batch():
    old = render.deploy_requests(p4d(1, max_copies=16, surge=1))
    new = render.deploy_requests(
        dataclasses.replace(p4d(1, max_copies=16, surge=1, instance_ceiling=3), bundle_sha256="cd" * 32)
    )
    spec = old[[r["kind"] for r in old].index("inference-component")]["request"]["Specification"]
    live = dataclasses.replace(
        live_of(old, bounds=(0, 16)), ic_spec={k: spec[k] for k in render.SPEC_READ if k in spec}
    )
    out = render.reconcile(new, live, wake="start", can_roll=True)
    update = next(r for r in out if r["api"] == render.ROLL_API and not r.get("step"))
    policy = update["rolling_policy"]["RollingUpdatePolicy"]
    per_batch = render.ic_deadline(update) + render.ROLL_BAKE_S + render.launch_s(update)
    assert policy["MaximumBatchSize"] == policy["RollbackMaximumBatchSize"] == {"Type": "COPY_COUNT", "Value": 8}
    assert policy["MaximumExecutionTimeoutInSeconds"] == min(render.ROLL_TIMEOUT_MAX_S, 3 * per_batch)
    assert step(out, render.HOLD)["request"]["MinCapacity"] == 1  # the live 1 copy: never k (final I1)
    rollback = step(out, render.ROLLBACK)
    assert rollback["request"]["Specification"]["SchedulingConfig"] == BINPACK  # the live IC's placement


def test_an_update_in_place_holds_the_live_desired_copies_at_k_and_the_old_floor_at_1():
    """Idle release review I1 (lead ruling): at k > 1 the update's hold is the live desired copies, capped at the live
    Max, so neither the all-at-once scale-in nor target tracking cuts what serves mid-update; k = 1 keeps the old
    floor (at least 1)."""

    def held(fresh, new, copies, bounds):
        spec = fresh[[r["kind"] for r in fresh].index("inference-component")]["request"]["Specification"]
        live = dataclasses.replace(live_of(fresh, copies=copies, bounds=bounds), ic_spec=dict(spec))
        return step(render.reconcile(new, live, wake="start", can_roll=True), render.HOLD)["request"]["MinCapacity"]

    old = render.deploy_requests(p4d(1, max_copies=16, surge=1))
    new = render.deploy_requests(dataclasses.replace(p4d(1, max_copies=16, surge=1), bundle_sha256="cd" * 32))
    assert held(old, new, (8, 8), (0, 16)) == 8  # 8 idle copies: all 8 held
    assert held(old, new, (3, 3), (0, 16)) == 3
    assert held(old, new, (16, 16), (0, 8)) == 8  # never over the live Max
    one = render.deploy_requests(inputs(max_copies=3))
    one_new = render.deploy_requests(dataclasses.replace(inputs(max_copies=3), bundle_sha256="cd" * 32))
    assert held(one, one_new, (3, 3), (0, 3)) == 1 and held(one, one_new, (3, 3), (2, 3)) == 2  # k = 1: the floor


def test_the_update_hold_sent_is_lowered_to_the_live_copies_at_apply():
    """Idle release re-review N1: a scale-in between the plan and the apply (16 desired planned, 15 at apply) lowers
    the hold sent to 15, so it starts no old-version copy that would make the update busy; it never raises it, and
    never goes below 1. roll sends live_hold of the live copies its first check read (roll_steps: check, then hold)."""
    hold = render.target_update(render.ResourceNames.of(DEP).resource_id, min_copies=16, step=render.HOLD)
    assert apply.live_hold(hold, 15)["request"]["MinCapacity"] == 15
    assert (
        apply.live_hold(hold, 16)["request"]["MinCapacity"] == 16 == apply.live_hold(hold, 24)["request"]["MinCapacity"]
    )
    assert apply.live_hold(hold, 0)["request"]["MinCapacity"] == 1
    assert hold["request"]["MinCapacity"] == 16  # the approved request itself is left as it is
    steps = [name for name, _, _ in apply.roll_steps({"requests": [hold]}, {}, [])]
    assert steps == ["check", "window", "held", "hold", "check", "update"]  # the hold sent at the first check's copies


def card(reqs: list[dict]) -> dict:
    from gpubox import plan

    resources = [plan.resource(r) for r in reqs]
    return {"command": "deploy", "per_instance": 8, "instance_type": P4D, "requests": reqs, "resources": resources}


def test_a_rolled_update_under_k_live_copies_holds_them_and_the_card_says_both_holds():
    """Final review I1 and M2, idle release review I1: target tracking left 3 of 8 copies; the update's hold keeps
    those 3 (the live desired copies), so it starts none of the version it replaces right before the update (which
    would then be refused as busy) and nothing scales them in mid-update. The hold through the idle tail fills the
    instance after it, and the card says both numbers, the second the one tail_floor sends."""
    old = render.deploy_requests(p4d(1, max_copies=16, surge=1))
    new = render.deploy_requests(dataclasses.replace(p4d(1, max_copies=16, surge=1), bundle_sha256="cd" * 32))
    spec = old[[r["kind"] for r in old].index("inference-component")]["request"]["Specification"]
    live = dataclasses.replace(
        live_of(old, copies=(3, 3), bounds=(0, 16)), ic_spec={k: spec[k] for k in render.SPEC_READ if k in spec}
    )
    out = render.reconcile(new, live, wake="start", can_roll=True)
    assert step(out, render.ROLLBACK) and step(out, render.HOLD)["request"]["MinCapacity"] == 3
    line = sm_card.hold_line(card(out)) or ""
    assert "(min copies at least 3, and never below" in line and "and min copies 8 until" in line
    assert apply.tail_floor(card(out)) == 8


def test_a_capped_hold_on_an_upgrade_from_one_copy_says_the_tails_floor_too():
    """Final review M2: a k = 1 deployment's live Max is 1, so the hold before the smoke is 1; arming raises the Max,
    and the hold through the idle tail is then one instance's 8 copies, which the card says too."""
    fresh = render.deploy_requests(p4d(1, max_copies=8))
    out = render.reconcile(fresh, live_of(fresh, bounds=(0, 1)), wake="start")
    assert step(out, render.HOLD)["request"]["MinCapacity"] == 1 and apply.tail_floor(card(out)) == 8
    then = ", then min copies 8 once it is done, until"
    line = sm_card.hold_line(card(out)) or ""
    assert f"min copies stays 1 from this deploy's smoke request{then}" in line
    assert "so the copies never scale to zero before then" in line  # the tail's 8, not the hold's 1
    doc = card(out)
    doc["resources"] = [{**r, "wakes": True} if r.get("step") == render.HOLD else r for r in doc["resources"]]
    assert f"wakes one copy, which bills from then, and keeps it{then}" in (sm_card.hold_line(doc) or "")
    k1 = {**card(render.deploy_requests(inputs())), "per_instance": 1}  # k = 1: one number, today's words
    k1_line = sm_card.hold_line(k1) or ""
    assert "hold: min copies stays 1 from this deploy's smoke request until " in k1_line
    assert "so the copy never scales to zero before then" in k1_line


def test_a_deploys_waking_hold_waits_for_the_holds_min_copies():
    wait, copies = apply.hold_wait({"wakes": True, "request": {"MinCapacity": 8}})
    assert (wait, copies) == (DEADLINE_S["start"], 8)
    assert apply.hold_wait({"request": {"MinCapacity": 8}}) == (0, 0)


def test_the_tail_hold_after_arming_keeps_one_instances_copies():
    def floor(max_copies, **plan):
        return apply.tail_floor({"requests": render.deploy_requests(p4d(1, max_copies=max_copies)), **plan})

    assert floor(8, per_instance=8) == 8 and floor(1, per_instance=8) == 1 and floor(8) == 1
    assert ScalingBounds.from_requests(render.deploy_requests(p4d(1, max_copies=8))) == (0, 8)


def test_the_holds_wait_and_floor_come_from_their_helpers():
    """R3: a waking hold's wait is for at least the copies hold_wait reads; a raised floor's wait is a floor too (a
    rising floor of lo x k copies may overshoot under load); the tail hold's min copies is tail_floor's answer."""
    plan = {"deployment": DEP, "requests": render.deploy_requests(p4d(1, max_copies=8)), "per_instance": 8}
    hold = {"wakes": True, "request": {"MinCapacity": 8}}
    *_, wait = apply.hold_steps(plan, hold, end_s=60, wait=apply.hold_wait(hold))
    assert wait == ("settle", {"after_s": DEADLINE_S["start"], "copies": 8, "at_least": True}), wait
    raised = {"wait_copies": 3}
    assert apply.floor_steps([raised]) == [("send", raised), ("settle", {"copies": 3, "at_least": True})]
    held = [r for s, r in apply.tail_steps(plan, ended=True) if s == "hold"]
    assert [r["request"]["MinCapacity"] for r in held] == [apply.tail_floor(plan)] == [8]


def test_a_rollback_keeps_the_live_ics_placement_and_a_rendered_one_is_compared():
    """Final review Minor 6: Describe returns SchedulingConfig (the p4d T2's run 2 read BINPACK and PERMISSIVE back),
    so a packed render differs from a live IC without it or with another; a k = 1 render sets none and ignores it."""
    assert "SchedulingConfig" in render.SPEC_READ and "SchedulingConfig" in render.SPEC_BLOCKS
    spec = {"ModelName": "m", "ComputeResourceRequirements": {"NumberOfCpuCoresRequired": 3}}
    packed = {**spec, "SchedulingConfig": BINPACK}
    assert not render.spec_differs(packed, packed) and not render.spec_differs(spec, packed)
    assert not render.spec_differs(spec, spec)
    assert render.spec_differs(packed, spec)
    assert render.spec_differs(packed, {**spec, "SchedulingConfig": {**BINPACK, "PlacementStrategy": "SPREAD"}})


def test_a_packed_deploy_renders_the_idle_release_and_one_copy_renders_none():
    """The all-at-once scale-in (render.idle_release): at k = 8, a step policy that sets 0 copies and its alarm on
    target tracking's own metric, Maximum < 0.001 for 15 minutes, missing data not breaching, with exactly these values;
    each alarm after the policy apply reads its ARN from (ResourceNames.policy_of). At k = 1 neither is rendered, and plan
    reads them as unrendered, so a redeploy that leaves k > 1 deletes them."""
    n = render.ResourceNames.of(DEP)
    target = {"ServiceNamespace": "sagemaker", "ResourceId": n.resource_id, "ScalableDimension": render.DIM}
    for wake in ("start", "traffic"):
        reqs = render.deploy_requests(p4d(1, max_copies=8, wake=wake))
        by = {r["name"]: r for r in reqs}
        policy, alarm = by[n.idle_policy], by[n.idle_alarm]
        assert (policy["kind"], policy["action"], policy["api"]) == (
            "scaling-policy",
            "create",
            "application-autoscaling:PutScalingPolicy",
        )
        assert policy["request"] == {
            "PolicyName": n.idle_policy,
            **target,
            "PolicyType": "StepScaling",
            "StepScalingPolicyConfiguration": {
                "AdjustmentType": "ExactCapacity",
                "MetricAggregationType": "Maximum",
                "Cooldown": 60,
                "StepAdjustments": [{"MetricIntervalUpperBound": 0, "ScalingAdjustment": 0}],
            },
        }
        assert (alarm["kind"], alarm["action"], alarm["api"]) == ("alarm", "create", "cloudwatch:PutMetricAlarm")
        metric = {
            "MetricName": "ConcurrentRequestsPerCopy",
            "Namespace": "AWS/SageMaker",
            "Dimensions": [{"Name": "InferenceComponentName", "Value": n.ic}],
        }
        assert alarm["request"] == {  # Task 0's F2: FILL(m1, 1), so an IC at 0 copies reads busy, never idle
            "AlarmName": n.idle_alarm,
            "Metrics": [
                {"Id": "m1", "ReturnData": False, "MetricStat": {"Metric": metric, "Period": 60, "Stat": "Maximum"}},
                {"Id": "e1", "ReturnData": True, "Expression": "FILL(m1, 1)", "Label": "per-copy, gaps busy"},
            ],
            "EvaluationPeriods": 15,
            "Threshold": 0.001,
            "ComparisonOperator": "LessThanThreshold",
            "TreatMissingData": "notBreaching",
            "AlarmActions": [render.IDLE_POLICY_ARN],
            "Tags": one(reqs, "endpoint")["Tags"],
        }
        made: list[str] = []
        for r in reqs:
            for a in r["request"].get("AlarmActions", []) if r["kind"] == "alarm" else []:
                assert n.policy_of(a) in made, (r["name"], a)
            made.append(r["name"])
        assert not {("scaling-policy", n.idle_policy), ("alarm", n.idle_alarm)} & render.unrendered(DEP, reqs, wake)
        render.validate(reqs)
    for reqs in (render.deploy_requests(p4d(8)), render.deploy_requests(inputs(max_copies=3, wake="traffic"))):
        assert not {n.idle_policy, n.idle_alarm} & {r["name"] for r in reqs}
        assert {("scaling-policy", n.idle_policy), ("alarm", n.idle_alarm)} <= render.unrendered(DEP, reqs, "start")


def tracking(reqs: list[dict]) -> dict[str, dict]:
    """Each target tracking policy's configuration, by name."""
    return {
        r["name"]: r["request"]["TargetTrackingScalingPolicyConfiguration"]
        for r in reqs
        if r["kind"] == "scaling-policy" and r["request"].get("PolicyType") == "TargetTrackingScaling"
    }


def test_at_k_target_tracking_only_scales_out_and_k_1_keeps_its_scale_in():
    """Run 3 (2026-10-23): Application Auto Scaling takes the policy with the largest capacity, so target tracking's
    one copy fewer beat the all-at-once 0. At k > 1 both target tracking policies (the copies one and the guard) get
    DisableScaleIn; at k = 1 neither carries the key."""
    n = render.ResourceNames.of(DEP)
    packed = tracking(render.deploy_requests(p4d(1, max_copies=16, surge=1)))
    assert set(packed) == {n.tt_policy, n.guard_policy}
    assert all(c["DisableScaleIn"] is True for c in packed.values())
    for reqs in (render.deploy_requests(p4d(8, max_copies=3)), render.deploy_requests(inputs(max_copies=3))):
        configs = tracking(reqs)
        assert set(configs) == {n.tt_policy, n.guard_policy} and not any(
            "DisableScaleIn" in c for c in configs.values()
        )
    render.validate(render.deploy_requests(p4d(1, max_copies=16, surge=1)))


def test_a_redeploy_turns_scale_in_off_on_a_live_k_policy_and_a_k_change_recreates_the_ic():
    """A k > 1 deployment from before run 3's fix: its live target tracking still scales in, so the redeploy updates
    both policies in place (an upsert with DisableScaleIn); one that has it is left alone. A k change (gpus) differs
    in the IC's Specification, so spec_differs recreates the IC and its scaling with the new k's DisableScaleIn."""
    n = render.ResourceNames.of(DEP)
    packed = render.deploy_requests(p4d(1, max_copies=16, surge=1))
    live = live_of(packed, copies=(8, 8), bounds=(0, 16))
    policies = {n.tt_policy: 5.0, n.guard_policy: render.GUARD_PER_MIN}
    before = dataclasses.replace(live, policy_targets=policies)
    out = render.reconcile(packed, before, wake="start")
    updated = {r["name"] for r in out if r["kind"] == "scaling-policy" and r["action"] == "update"}
    assert updated == {n.tt_policy, n.guard_policy}
    assert all(tracking([r])[r["name"]]["DisableScaleIn"] for r in out if r["name"] in updated)
    after = dataclasses.replace(before, no_scale_in={n.tt_policy, n.guard_policy})
    assert not [
        r
        for r in render.reconcile(packed, after, wake="start")
        if r["action"] == "update" and r["kind"] == "scaling-policy"
    ]
    one = render.deploy_requests(p4d(8, max_copies=16, surge=1))  # every GPU a copy: k = 1
    new, old = (
        next(r for r in x if r["kind"] == "inference-component")["request"]["Specification"] for x in (one, packed)
    )
    assert render.spec_differs(new, old) and render.spec_differs(old, new)
    recreated = render.reconcile(one, dataclasses.replace(after, ic_spec=dict(old)), wake="start")
    made = [r for r in recreated if r["kind"] == "scaling-policy" and r["action"] == "create"]
    assert made and not any("DisableScaleIn" in c for c in tracking(made).values())


def test_a_pre_fix_packed_deployment_at_0_copies_is_told_why_it_needs_a_start():
    """Run 3 fix review M3: at 0 copies, a deploy whose only change is DisableScaleIn (a k > 1 deployment made before
    the fix) is refused like a new [scale] target, with its own cause and fix; a real target change keeps its words."""
    from gpubox.errors import GpuboxError

    n = render.ResourceNames.of(DEP)
    packed = render.deploy_requests(p4d(1, max_copies=16, surge=1))
    idle = live_of(packed, copies=(0, 0), bounds=(0, 16))
    for targets, cause, fix in (
        (
            {n.tt_policy: 5.0, n.guard_policy: render.GUARD_PER_MIN},
            "still scales in one copy at a time",
            "turn it off",
        ),
        (
            {n.tt_policy: 4.0, n.guard_policy: render.GUARD_PER_MIN},
            "the [scale] target changed",
            "apply the new target",
        ),
    ):
        with pytest.raises(GpuboxError) as e:
            render.reconcile(packed, dataclasses.replace(idle, policy_targets=targets), wake="start")
        assert e.value.code == "scaled-to-zero" and cause in e.value.cause and e.value.fix.endswith(fix), e.value.cause


def test_a_plan_reads_the_all_at_once_scale_in_only_where_the_ledger_records_it(gpubox_home):
    """Idle release review M5: a k = 1 plan makes no extra read for the pair unless a k > 1 deploy made it (the
    ledger's intent or create); then it reads it, and reconcile deletes it."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.models import extra_reads

    pair, one = render.idle_pair(DEP), render.deploy_requests(inputs())
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    assert not pair & set(extra_reads(DEP, one, "start", led.replay()))
    for kind, name in sorted(pair):
        led.append("intent", resource_kind=kind, name=name)
    assert set(extra_reads(DEP, one, "start", led.replay())) == render.unrendered(DEP, one, "start") >= pair


def test_a_redeploy_keeps_a_live_idle_release_and_one_back_at_k_1_deletes_it():
    n = render.ResourceNames.of(DEP)
    packed = render.deploy_requests(p4d(1, max_copies=8))
    live = live_of(packed, copies=(8, 8), bounds=(0, 8))
    again = render.reconcile(packed, live, wake="start")
    assert {r["action"] for r in again if r["name"] in {n.idle_policy, n.idle_alarm}} == {"none"}
    out = render.reconcile(render.deploy_requests(p4d(8)), live, wake="start")  # every GPU a copy: k = 1
    gone = [(r["kind"], r["name"], r["api"]) for r in out if r["action"] == "delete"]
    pair = [
        ("alarm", n.idle_alarm, "cloudwatch:DeleteAlarms"),
        ("scaling-policy", n.idle_policy, "application-autoscaling:DeleteScalingPolicy"),
    ]
    assert [g for g in gone if g in pair] == pair  # the alarm first (DELETE_ORDER)
    render.validate([r for r in out if r["action"] == "delete"])


def test_idle_after_renders_the_idle_pair_at_k_1_with_its_minutes_and_no_target_tracking_scale_in():
    n = render.ResourceNames.of(DEP)
    for k_inputs in (inputs(idle_after_s=3600, max_copies=3), p4d(1, max_copies=8, idle_after_s=3600)):
        by = {r["name"]: r for r in render.deploy_requests(k_inputs)}
        alarm = by[n.idle_alarm]["request"]
        assert (alarm["Metrics"][0]["MetricStat"]["Period"], alarm["EvaluationPeriods"]) == (60, 60)
        for policy in (n.tt_policy, n.guard_policy):
            assert by[policy]["request"]["TargetTrackingScalingPolicyConfiguration"]["DisableScaleIn"] is True
    by = {r["name"]: r for r in render.deploy_requests(inputs(idle_after_s=86400))}
    assert by[n.idle_alarm]["request"]["EvaluationPeriods"] == 1440  # PutMetricAlarm's limit: 86 400 s of periods
    render.validate(render.deploy_requests(inputs(idle_after_s=86400)))
    assert render.idle_periods(inputs()) is None and render.idle_periods(p4d(1, max_copies=8)) == 15


def test_without_idle_after_k_1_has_no_idle_pair_and_keeps_target_tracking_scale_in():
    # byte-identity with main comes from the existing pinned renders and plan hashes (test_sagemaker_render.py,
    # test_plan_binding.py), which must pass unchanged; this pins what must be absent (review L6)
    reqs = render.deploy_requests(inputs(max_copies=3))
    assert not {r["name"] for r in reqs} & {n for _, n in render.idle_pair(DEP)}
    for r in reqs:
        assert "DisableScaleIn" not in r["request"].get("TargetTrackingScalingPolicyConfiguration", {})


def test_a_redeploy_that_changes_idle_after_updates_the_live_alarm_in_place():
    reqs = render.deploy_requests(inputs(idle_after_s=3600))
    live = serving(reqs)  # tests.unit.test_rolling_render.serving: everything live and InService
    live.alarm_periods = {render.ResourceNames.of(DEP).idle_alarm: 15}
    out = render.reconcile(reqs, live, wake="start")
    alarm = next(r for r in out if r["name"] == render.ResourceNames.of(DEP).idle_alarm)
    assert alarm["action"] == "update" and alarm["request"]["EvaluationPeriods"] == 60
    live.alarm_periods = {render.ResourceNames.of(DEP).idle_alarm: 60}
    out = render.reconcile(reqs, live, wake="start")
    assert next(r for r in out if r["name"] == render.ResourceNames.of(DEP).idle_alarm)["action"] == "none"


def test_a_pre_f2_packed_alarm_is_updated_in_place_and_the_wake_alarm_never_is():
    """Task 0's F2: a k > 1 deployment made before it has the plain alarm, which preflight.live_state reads as -1
    periods (no Metrics), so its next deploy upserts the FILL alarm; the wake alarm (never metric math) stays."""
    n = render.ResourceNames.of(DEP)
    reqs = render.deploy_requests(p4d(1, max_copies=8, wake="traffic"))
    live = live_of(reqs, copies=(8, 8), bounds=(0, 8))
    live.alarm_periods = {n.idle_alarm: -1, n.alarm: -1}
    out = {r["name"]: r["action"] for r in render.reconcile(reqs, live, wake="traffic")}
    assert (out[n.idle_alarm], out[n.alarm]) == ("update", "none")
    live.ic_copies = (0, 0)  # at 0 copies: refused with the upgrade's own words, not idle_after's (review M2)
    with pytest.raises(GpuboxError) as e:
        render.reconcile(reqs, live, wake="traffic")
    assert e.value.code == "scaled-to-zero" and "gpubox start" in e.value.fix and e.value.fix.endswith("upgrade it")
    assert "idle alarm is from before" in e.value.cause and "idle_after" not in e.value.cause


def _at_zero_refusal(reqs, live) -> GpuboxError:
    live.ic_copies = (0, 0)
    with pytest.raises(GpuboxError) as e:  # a GpuboxError, never the KeyError `same` raised on an alarm row (I3)
        render.reconcile(reqs, live, wake="start")
    assert e.value.code == "scaled-to-zero" and "gpubox start" in e.value.fix
    assert "idle tail (`idle_after`)" in e.value.cause
    return e.value


def test_an_idle_after_change_alone_at_0_copies_is_refused_with_start_first():
    reqs = render.deploy_requests(inputs(idle_after_s=3600))
    live = serving(reqs)
    live.alarm_periods = {render.ResourceNames.of(DEP).idle_alarm: 15}
    _at_zero_refusal(reqs, live)


def test_adding_idle_after_at_0_copies_is_refused_not_woken():
    live = serving(render.deploy_requests(inputs(max_copies=3)), bounds=(0, 3))  # live: no idle pair, scale-in on
    _at_zero_refusal(render.deploy_requests(inputs(idle_after_s=3600, max_copies=3)), live)


def test_taking_idle_after_out_at_0_copies_is_refused_with_its_own_words():
    live = serving(render.deploy_requests(inputs(idle_after_s=3600, max_copies=3)), bounds=(0, 3))
    live.no_scale_in = {render.ResourceNames.of(DEP).tt_policy, render.ResourceNames.of(DEP).guard_policy}
    live.policy_targets = {
        render.ResourceNames.of(DEP).tt_policy: 5.0,
        render.ResourceNames.of(DEP).guard_policy: render.GUARD_PER_MIN,
    }
    e = _at_zero_refusal(render.deploy_requests(inputs(max_copies=3)), live)
    assert "made before gpubox turned that off" not in e.cause  # not the k > 1 upgrade's text


def test_taking_idle_after_out_at_k_1_deletes_the_pair_and_turns_scale_in_back_on():
    n = render.ResourceNames.of(DEP)
    before = render.deploy_requests(inputs(idle_after_s=3600, max_copies=3))
    live = serving(before, bounds=(0, 3))
    live.no_scale_in = {n.tt_policy, n.guard_policy}
    live.policy_targets = {n.tt_policy: 5.0, n.guard_policy: render.GUARD_PER_MIN}
    out = render.reconcile(render.deploy_requests(inputs(max_copies=3)), live, wake="start")
    deleted = {(r["kind"], r["name"]) for r in out if r["action"] == "delete"}
    assert render.idle_pair(DEP) <= deleted
    tt = next(r for r in out if r["name"] == n.tt_policy)
    assert (
        tt["action"] == "update" and "DisableScaleIn" not in tt["request"]["TargetTrackingScalingPolicyConfiguration"]
    )


# --- task 2: the plan bounds, carries and records k


def test_update_mode_counts_instances_at_k():
    from gpubox.targets.sagemaker import preflight
    from gpubox.targets.sagemaker.update import surge_checks, update_mode
    from tests.unit.test_rolling_render import STACK, serving, surged

    check = preflight.quota_check(C6I, "us-east-1", 8, 0, needed=1)  # the plan's hi = 1 instance

    def mode(live_max):  # 8 copies an instance, max 8 copies, an endpoint that allows 2 instances
        live = dataclasses.replace(serving(surged()), target_max=live_max)
        surge = surge_checks([check], live_max=render.instances_for(live_max, 8))
        return update_mode(
            live,
            stack_version=STACK,
            region="us-east-1",
            surge=surge,
            max_instances=2,
            max_copies=8,
            per_instance=8,
            live_per=8,
        )

    assert mode(8)["mode"] == "rolling"  # need 1 instance + the surge
    sixteen = mode(16)
    assert sixteen["reason"] == "no-spare-instance" and "needs 3" in sixteen["why"]
    assert [c["needed"] for c in surge_checks([check], live_max=render.instances_for(8, 8))] == [2]


def test_a_change_of_copies_per_instance_recreates():
    from tests.unit.test_rolling_render import mode, serving, surged

    live = serving(surged())
    for live_per, k in ((8, 4), (4, 8)):  # k falls, and k grows
        got = mode(live, live_per=live_per, per_instance=k)
        assert got["mode"] == "recreate" and got["reason"] == "gpus-changed", got
        assert f"from {live_per} to {k}" in got["why"] and "the old size's units" in got["why"]
    assert mode(live, live_per=2, per_instance=2)["mode"] == "rolling"  # gpus 3 to 4 on P4D: k stays 2
    assert mode(live, live_per=None, per_instance=4)["mode"] == "rolling"  # a first deploy
    assert mode(dataclasses.replace(live, ic_model=None), live_per=8, per_instance=4)["mode"] == "rolling"
    assert "gpus-changed" in card_text.UPDATE_WHY


def test_a_type_change_is_a_replace_never_gpus_changed():
    """Final review M3: a live CPU IC under a P4D render is a new endpoint config (d1: a replace), so there is no
    live_per and no gpus-changed reason; a gpus change keeps the config and reads the live IC's k."""
    from gpubox.targets.sagemaker.update import live_per_of
    from tests.unit.test_rolling_render import mode, serving, surged

    def config(reqs):
        return next(r for r in reqs if r["kind"] == "endpoint-config")

    cpu, packed = serving(surged()), render.deploy_requests(p4d(1, surge=render.SURGE))
    assert live_per_of(cpu, config(packed)) is None
    assert mode(cpu, live_per=live_per_of(cpu, config(packed)), per_instance=8)["reason"] != "gpus-changed"
    halves = render.deploy_requests(p4d(2, surge=render.SURGE))
    assert config(halves)["name"] == config(packed)["name"]
    assert live_per_of(serving(halves), config(packed)) == 4
    assert live_per_of(dataclasses.replace(serving(halves), ic_spec=None), config(packed)) is None


def test_availability_counts_copies_at_k():
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.target import availability, engine_doc
    from gpubox.targets.sagemaker.update import update_facts

    a = availability("vllm", "gpu", bounds=(0, 1), per_instance=8)
    assert (a["copies"], a["instances"]) == (8, 1)
    assert availability("vllm", "gpu", bounds=(0, 2))["copies"] == 2
    ic = next(r for r in render.deploy_requests(p4d(1)) if r["kind"] == "inference-component")
    got = update_facts({"mode": "rolling"}, instance=P4D, region="us-east-1", ic_req=ic, max_copies=8, per_instance=8)
    assert got["per_instance"] == 8
    from tests.unit.test_multi_gpu import CHAT, SMALL, cfg, files

    eng = engine_render(CHAT, cfg(), files(SMALL), instance=P4D, weights_bytes=1_500_000_000)

    def scale(idle_after_s=None, **kw):
        doc = {
            "selection": {"task": "chat", "task_reason": "r", "engine_reason": "e", "notes": []},
            "engine": engine_doc(eng, CHAT, **kw),
            **({"idle_after_s": idle_after_s} if idle_after_s else {}),
        }
        return next(x for x in EngineCard.of(doc).lines() if x.startswith("scale:"))

    assert "up to 8 copies on one instance" in scale(per_instance=8) and "not highly available" in scale(per_instance=8)
    assert "up to 16 copies on up to 2 instances, 8 per instance" in scale(bounds=(0, 2), per_instance=8)
    assert "up to 2 copies, one per instance" in scale(bounds=(0, 2))
    words = (
        "(with 8 copies an instance, it scales out with load and scales in only when idle: {} at once after 15 min "
        "with no calls{})"
    )
    light = "; a light load keeps every instance it scaled out to until then"  # several instances: plainer (M5)
    assert f"scales to zero when idle {words.format('all copies go', '')}" in scale(per_instance=8)
    assert words.format("all copies go", light) in scale(bounds=(0, 2), per_instance=8)
    assert f"never scales to zero {words.format('the copies above its floor go', light)}" in scale(
        bounds=(1, 2), per_instance=8
    )
    for kw in ({"bounds": (0, 2)}, {"bounds": (2, 2), "per_instance": 8}):  # k = 1, or no room to scale: no line
        assert "scales in only when idle" not in scale(**kw)
    # keep-warm carry 1: the deployment's own quiet minutes, idle_after's at any k (render.idle_periods)
    assert "all copies go at once after 1h with no calls)" in scale(3600, per_instance=8)
    assert "scales to zero when idle (all copies go at once after 2h with no calls):" in scale(7200)  # k = 1


def test_per_instance_is_written_hashed_and_only_above_one():
    from gpubox import plan
    from gpubox.events import SchemaError, validate_doc
    from tests.unit.test_plan_binding import APP, SHA, tp

    base = plan.build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp())
    packed = plan.build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(per_instance=8))
    assert "per_instance" in plan.HASHED and "per_instance" not in base and packed["per_instance"] == 8
    assert base["plan_hash"] != packed["plan_hash"]
    validate_doc("plan", packed)
    validate_doc("plan", base)
    with pytest.raises(SchemaError):
        validate_doc("plan", {**packed, "per_instance": 1})
    # a k = 1 plan hashes as it did before this field (test_plan_binding's golden hash)
    assert base["plan_hash"] == "6febdf400708cb6d3dea0938ed2c8bc76709daedd7ea5a5f3666bc2f3701d1e8"


def test_idle_bounds_and_requests_take_k():
    from gpubox.errors import GpuboxError
    from gpubox.targets.sagemaker.idle import check_bounds, idle_requests

    check_bounds((8, 8), per_instance=8)  # one instance, warm: nothing fixed to refuse
    with pytest.raises(GpuboxError) as e:
        check_bounds((16, 16), per_instance=8)
    assert e.value.code == "fixed-count"
    with pytest.raises(GpuboxError):
        check_bounds((2, 2))  # k = 1: today's rule

    def target_of(reqs):
        return next(r for r in reqs if r["kind"] == "scalable-target")["request"]

    off = target_of(idle_requests(DEP, on=False, bounds=(0, 8), warm_s=None, window_made=[], per_instance=8))
    assert (off["MinCapacity"], off["MaxCapacity"]) == (8, 8)
    on = target_of(idle_requests(DEP, on=True, bounds=(0, 8), warm_s=60, window_made=[], per_instance=8))
    assert (on["MinCapacity"], on["MaxCapacity"]) == (0, 8)
    warm = idle_requests(DEP, on=True, bounds=(8, 8), warm_s=60, window_made=[], warm=True, per_instance=8)
    assert (target_of(warm)["MinCapacity"], target_of(warm)["MaxCapacity"]) == (8, 8)


def test_lifecycle_and_idle_plans_read_k_from_the_ledger(offline):
    from gpubox import plan, state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.lifecycle import plan_lifecycle
    from gpubox.targets.sagemaker.wake import scaling_armed
    from tests.unit.test_sagemaker_lifecycle import CFG, ctx

    def started():
        reqs = plan_lifecycle(ctx("start"))
        return reqs, one(reqs.requests, "inference-component")["DesiredRuntimeConfig"]["CopyCount"]

    old, copies = started()  # a ledger from before: no per_instance
    assert old.per_instance == 1 and copies == 1
    led = Ledger(state.ledger_path(DEP))
    for key, value in (("min_copies", 0), ("max_copies", 8), ("per_instance", 8)):
        led.append("setting", key=key, value=value)
    packed, copies = started()
    assert packed.per_instance == 8 and copies == 8
    assert step(packed.requests, render.HOLD)["request"]["MinCapacity"] == 8
    doc = plan.build_plan(command="start", app=CFG, revision_sha="", tp=packed)
    assert doc["per_instance"] == 8
    st = DeployedRecord(DEP).ledger()
    from gpubox.targets.sagemaker.idle import plan_idle

    idle = plan_idle(ctx("idle"), on=False, facts=DeployedRecord(DEP).facts(), armed=scaling_armed(st, DEP), st=st)
    assert idle.per_instance == 8
    floor = one(idle.requests, "scalable-target")
    assert (floor["MinCapacity"], floor["MaxCapacity"]) == (8, 8)


def test_arming_carries_k_to_the_ledger():
    plan = {"deployment": DEP, "requests": render.deploy_requests(p4d(1, max_copies=8)), "per_instance": 8}
    assert apply.Arming.of(plan).per_instance == 8
    assert apply.Arming.of({**plan, "per_instance": 1}).per_instance == 1
    del plan["per_instance"]
    assert apply.Arming.of(plan).per_instance == 1


def test_the_card_prices_instances_not_copies():
    from tests.harness.helpers import sample_doc

    def cost(copies, per=8, **kw):
        doc = sample_doc(instance_type=P4D)
        doc.update(wake="traffic", warm_s=None, idle_tail={"to_zero_copies_s": 883, "to_zero_instances_s": 1644}, **kw)
        if per is not None:
            doc["per_instance"] = per
        return card_cost.plan_cost(doc, render.deploy_requests(p4d(1, min_copies=copies[0], max_copies=copies[1])))

    usd = cost((0, 8))["usd_per_hour"]
    c = cost((0, 8))
    assert c["per_wake_usd"] == round(usd * 1 * (card_cost.WAKE_S["gpu"] + 1644) / 3600, 2)
    assert (c["instances"], c["per_instance"], c["copies"]) == ([0, 1], 8, [0, 8])
    assert cost((0, 16))["instances"] == [0, 2]
    assert cost((0, 16))["per_wake_usd"] == round(usd * 2 * (card_cost.WAKE_S["gpu"] + 1644) / 3600, 2)
    for bad in ("8", 0, 1, True, None):
        assert cost((0, 8), per=bad)["instances"] == [0, 8] and cost((0, 8), per=bad)["per_instance"] == 1
    warm = cost((8, 16), idle="off")
    assert warm["instances"] == [1, 2] and warm["per_month_usd"] == round(usd * card_cost.HOURS_PER_MONTH, 2)
    assert warm["per_month_max_usd"] == round(usd * 2 * card_cost.HOURS_PER_MONTH, 2)


def test_the_cards_cost_lines_name_instances_when_copies_share_one():
    from tests.harness.helpers import sample_doc

    def lines(copies, per):
        doc = sample_doc(
            instance_type=P4D, requests=render.deploy_requests(p4d(1, min_copies=copies[0], max_copies=copies[1]))
        )
        doc.update(wake="traffic", warm_s=None, idle_tail={"to_zero_copies_s": 883, "to_zero_instances_s": 1644})
        doc["per_instance"] = per
        v = ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None)
        return "\n".join(v.summary_lines())

    assert " an instance, its 8 copies" in lines((0, 8), 8)
    two = lines((0, 16), 8)
    assert " an instance, 8 copies each, 0..2 instances ($0.000/h at min, $" in two and "/h at max)" in two
    assert " a copy, 0..8 copies (" in lines((0, 8), 1)
    warm = lines((8, 16), 8).replace("\n", " ")
    assert "always on" not in warm  # a window is on: not an always-warm card
    doc = sample_doc(instance_type=P4D, requests=render.deploy_requests(p4d(1, min_copies=8, max_copies=16)))
    doc.update(idle="off", wake="start", warm_s=None, per_instance=8)
    on = "\n".join(ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None).summary_lines())
    assert "(1 always on; up to " in on and "at 2, as calls add instances)" in on


def hold_doc(command, per, held, *, tail=True):
    from gpubox import plan

    reqs = render.lifecycle_requests(DEP, command, has_target=True, per_instance=per, min_copies=0, max_copies=held)
    reqs = [r for r in reqs if tail or r.get("step") != render.RELEASE_AT]
    return {"command": command, "per_instance": per, "requests": reqs, "resources": [plan.resource(r) for r in reqs]}


def test_hold_lines_name_one_instances_copies():
    def line(*a, **kw):
        return sm_card.hold_line(hold_doc(*a, **kw)) or ""

    assert "start holds one instance's 8 copies (min copies 8) through its smoke request and until" in line(
        "start", 8, 8
    )
    assert "start holds one instance's 8 copies through its smoke request (min copies 8)" in line(
        "start", 8, 8, tail=False
    )
    assert "start holds one copy through its smoke request (min copies 1)" in line("start", 8, 1, tail=False)  # capped
    assert "start holds one copy (min copies 1) through" in line("start", 8, 1)
    for per in (1, 8):
        for tail in (True, False):
            assert "copy" in line("start", per, 1, tail=tail) and "instance" not in line("start", per, 1, tail=tail)
    one = sm_card.hold_words({})
    assert line("start", 1, 1, tail=False) == sm_card.HOLD_LINES["hold"].format(**one)
    for bad in ("8", 0, -1, True, 2.5, None):  # an untrusted doc: its MinCapacity is not trusted
        doc = hold_doc("start", 8, 8, tail=False)
        next(r for r in doc["requests"] if r.get("step") == render.HOLD)["request"]["MinCapacity"] = bad
        assert "one instance's 8 copies" in (sm_card.hold_line(doc) or "")
    assert sm_card.hold_words({"per_instance": "8; rm"})["one"] == "one copy"  # per_instance is untrusted too
    assert sm_card.hold_words({"per_instance": True})["n"] == 1
    warm = {**hold_doc("start", 8, 8, tail=False), "idle": "off"}
    assert "stays 8 after it and the copies bill around the clock" in (sm_card.hold_line(warm) or "")
    release = {"per_instance": 8, "resources": [{"kind": "scalable-target", "step": "release"}], "requests": []}
    assert "hold on the copies (min copies 8) is still" in (sm_card.hold_line(release) or "")


def test_held_fix_names_the_live_min_copies():
    from gpubox.targets.sagemaker import status

    assert "min copies is 1:" in status.held_fix(DEP, "held")
    assert "min copies is 8:" in status.held_fix(DEP, "held", min_copies=8)


def test_a_warm_packed_deployment_can_go_idle_on():
    from gpubox.phases import armed_note, warm_note

    assert "`gpubox idle on`" in warm_note((8, 8), per_instance=8)
    assert "`gpubox idle on`" in armed_note(None, bounds=(8, 8), per_instance=8)
    two = warm_note((16, 16), 8)
    assert "`gpubox idle on`" not in two and "`gpubox stop`" in two
    assert "`gpubox idle on`" not in warm_note((2, 2)) and "`gpubox idle on`" in warm_note((1, 1))


def test_the_rolling_warning_counts_instances_at_k():
    from gpubox.targets.sagemaker.plan_warnings import rolling_warning
    from gpubox.targets.sagemaker.update import update_facts

    ic = next(r for r in render.deploy_requests(p4d(1)) if r["kind"] == "inference-component")

    def msg(per, copies):
        u = update_facts(
            {"mode": "rolling"}, instance=P4D, region="us-east-1", ic_req=ic, max_copies=copies, per_instance=per
        )
        return rolling_warning(u, "gpu", "vllm")["message"]

    one = msg(8, 8)
    assert (
        "at one instance SageMaker starts the new version's copies on a second" in one
        and "while the current ones serve" in one
    )
    assert "at 2 or more" not in one
    many = msg(8, 16)
    assert "at 2 or more instances it replaces up to one instance's copies at a time" in many
    assert "At 2 or more instances the second instance stays up" in many
    assert "at one copy SageMaker starts the new version on a second" in msg(
        1, 1
    ) and "at 2 or more copies it replaces one copy" in msg(1, 2)


def test_the_deploy_result_and_idle_line_name_instances(capsys):
    from gpubox.cli.base import Globals
    from gpubox.cli.lifecycle import _done

    base = {"command": "deploy", "deployment": DEP, "instance_type": P4D, "min_copies": 8, "max_copies": 8}
    _done(Globals(), SageMakerView(), {**base, "per_instance": 8})
    assert "`gpubox idle on`" in capsys.readouterr().out
    _done(Globals(), SageMakerView(), {**base, "min_copies": 16, "max_copies": 16, "per_instance": 8})
    assert "`gpubox idle on`" not in capsys.readouterr().out
    plan = {"deployment": DEP, "idle": "off"}
    from gpubox.targets.sagemaker import idle

    _done(Globals(), SageMakerView(), idle.outcome(plan, 8, 8))
    assert "8 copies stay up around the clock and bill until gpubox idle on" in capsys.readouterr().out
    _done(Globals(), SageMakerView(), idle.outcome(plan, 1, 1))
    assert "One copy stays up around the clock and bills until" in capsys.readouterr().out


def test_an_updates_hold_names_its_min_copies():
    doc = {"per_instance": 8, "requests": [], "resources": [{"kind": "scalable-target", "step": "rollback"}]}
    assert "(min copies at least 8, and never" in (sm_card.hold_line(doc) or "")
    assert "(min copies at least 1, and never" in (sm_card.hold_line({"resources": doc["resources"]}) or "")


def test_one_reader_of_an_untrusted_per_instance():
    doc = {"instance_type": P4D}
    for bad in (float("inf"), float("nan"), -3, 8.9, "8", 0, 1, True, None, [8]):
        assert card_cost.per_of({**doc, "per_instance": bad}) == 1, bad
    assert card_cost.per_of({**doc, "per_instance": 8}) == card_cost.per_of({**doc, "per_instance": 8.0}) == 8
    assert card_cost.per_of({**doc, "per_instance": 1000}) == 8  # at most the type's GPUs
    assert card_cost.per_of({**doc, "per_instance": 10**400}) == 8  # an int too big for a float still reads
    assert card_cost.per_of({"instance_type": C6I, "per_instance": 8}) == 1  # a CPU type has no GPUs to share
    assert card_cost.per_of({"per_instance": 4}) == 4  # no type: the doc's word
    assert sm_card.hold_words({**doc, "per_instance": 8.0})["n"] == 8
    from tests.harness.helpers import sample_doc

    d = sample_doc(instance_type=P4D)
    d["per_instance"] = float("inf")
    assert card_cost.plan_cost(d, render.deploy_requests(p4d(1, max_copies=8)))["per_instance"] == 1

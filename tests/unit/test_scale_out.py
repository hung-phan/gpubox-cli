"""auto and fixed with max > 1 (perf design 2.3; PS8): bounds, render, quotas, the deployed bounds through stop and
start, runtime changes in place, and the card's cost for every copy (review E-5, E-6, E-7)."""

import dataclasses

import pytest

from gpubox.card.cost import WAKE_S
from gpubox.card.view import ConsentView
from gpubox.config import bounds, load_app_bytes
from gpubox.errors import GpuboxError
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import apply, idle, preflight, render, target
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from tests.harness.helpers import BLANK, ledger, live_of, sample_doc
from tests.unit.test_config_v3 import HEAD, P

DEP = BLANK.deployment


def cfg(scale: str):
    return load_app_bytes((HEAD + "[scale]\n" + scale).encode(), P)


def test_auto_and_fixed_bounds():
    assert bounds(cfg('preset = "auto"\nmax = 3\n')) == (0, 3)
    assert bounds(cfg('preset = "auto"\nmin = 1\nmax = 2\n')) == (1, 2)
    assert bounds(cfg('preset = "fixed"\nmax = 2\n')) == (2, 2)
    for bad in ('preset = "auto"\nmax = 5\n', 'preset = "auto"\nmin = 3\nmax = 2\n', 'preset = "demo"\nmax = 2\n'):
        with pytest.raises(GpuboxError):
            cfg(bad)
    with pytest.raises(GpuboxError):  # idle = "off" keeps a copy: a floor of 0 contradicts it
        load_app_bytes((HEAD + 'idle = "off"\n[scale]\npreset = "auto"\nmax = 2\n').encode(), P)


def test_a_floor_of_one_or_more_has_no_window():
    """Review E-7: the window's Min 0 / Max 0 would scale a fixed N to zero after 4 h."""
    for scale in ('preset = "fixed"\nmax = 2\n', 'preset = "auto"\nmin = 1\nmax = 3\n'):
        c = cfg(scale)
        assert (c.idle, c.warm_s) == ("off", None)
    windowed = cfg('preset = "auto"\nmax = 3\n')
    assert windowed.idle == "on" and windowed.warm_s is not None
    fixed = render.deploy_requests(dataclasses.replace(BLANK, min_copies=2, max_copies=2, warm_s=None))
    assert not [r for r in fixed if r["kind"] == "scheduled-action" or r["name"].endswith("-guard")]
    # bounded 2..2: it never moves the count
    assert [r for r in fixed if r["name"] == render.ResourceNames.of(DEP).tt_policy]


def test_auto_renders_n_instances_the_guard_and_the_wake_path_as_wake_says():
    reqs = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=3, wake="traffic"))
    variant = next(r for r in reqs if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]
    assert variant["ManagedInstanceScaling"]["MaxInstanceCount"] == 3
    target = next(r for r in reqs if r["kind"] == "scalable-target")["request"]
    assert (target["MinCapacity"], target["MaxCapacity"]) == (0, 3)
    guard = next(r for r in reqs if r["name"].endswith("-guard"))["request"]
    spec = guard["TargetTrackingScalingPolicyConfiguration"]
    assert (
        spec["PredefinedMetricSpecification"]["PredefinedMetricType"] == "SageMakerInferenceComponentInvocationsPerCopy"
    )
    assert spec["TargetValue"] == render.GUARD_PER_MIN
    assert [r for r in reqs if r["kind"] == "alarm"]
    floor = render.deploy_requests(dataclasses.replace(BLANK, min_copies=1, max_copies=3, wake="traffic", warm_s=None))
    ic = next(r for r in floor if r["kind"] == "inference-component")["request"]
    assert ic["RuntimeConfig"]["CopyCount"] == 1 and [r for r in floor if r["kind"] == "alarm"]


def test_start_after_stop_comes_back_at_the_deployed_bounds():
    """Review E-7: start's min came from the idle flag alone, so fixed 2 and auto 1..3 came back at min 0."""
    for lo, hi in ((2, 2), (1, 3)):
        reqs = render.lifecycle_requests(DEP, "start", has_target=True, min_copies=lo, max_copies=hi)
        lift = next(r for r in reqs if r["kind"] == "scalable-target" and not r.get("step"))["request"]
        ic = next(r for r in reqs if r["api"] == "sagemaker:UpdateInferenceComponentRuntimeConfig")["request"]
        assert (lift["MinCapacity"], lift["MaxCapacity"], ic["DesiredRuntimeConfig"]["CopyCount"]) == (lo, hi, lo)
        hold, release = render.step_of(reqs, render.HOLD), render.step_of(reqs, render.RELEASE)
        assert hold and release and hold["request"]["MinCapacity"] == release["request"]["MinCapacity"] == lo
        assert not [r for r in reqs if r["kind"] == "scheduled-action" and r["action"] != "delete"]  # warm_s None


def test_the_idle_verbs_refuse_a_fixed_count():
    with pytest.raises(GpuboxError) as e:
        idle.check_bounds((2, 2))
    assert e.value.code == "fixed-count" and "[scale]" in e.value.fix
    for ok in ((0, 1), (1, 1), (0, 3), (1, 3)):
        idle.check_bounds(ok)


def test_lowering_max_within_the_deployed_ceiling_is_a_runtime_change():
    three = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=3))
    two = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=2, instance_ceiling=3))

    def config_name(reqs):
        return next(r for r in reqs if r["kind"] == "endpoint-config")["name"]

    assert config_name(two) == config_name(three)  # MaxInstanceCount stays the deployed 3: no endpoint replace
    out = render.reconcile(two, live_of(three, bounds=(0, 3)), wake=BLANK.wake)
    t = next(r for r in out if r["kind"] == "scalable-target" and not r.get("step"))
    assert (t["action"], t["request"]["MaxCapacity"], "wait_copies" in t) == ("update", 2, False)
    more = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=4, instance_ceiling=3))
    out = render.reconcile(more, live_of(three, bounds=(0, 3)), wake=BLANK.wake)  # d1: a new config replaces it
    at = [(r["kind"], r["action"]) for r in out]
    assert at.index(("endpoint", "delete")) < at.index(("endpoint", "create"))


def test_the_deployed_ceiling_is_recorded_for_the_next_render(tmp_path):
    three = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=3))
    arming = apply.Arming.of({"deployment": DEP, "requests": three, "idle": "on", "warm_s": None})
    assert (arming.bounds, arming.ceiling) == ((0, 3), 3)
    led = ledger(tmp_path / "auto")
    apply.arm_scaling(None, led, [], DEP, idle=arming.idle, bounds=arming.bounds, ceiling=arming.ceiling)
    assert led.replay().settings["instance_ceiling"] == 3  # plan_deploy passes it as Inputs.instance_ceiling
    assert led.replay().settings["instance_base"] == 3  # the instances max copies take: no extra one granted


def test_the_base_instances_are_recorded_apart_from_the_surge_instance_for_the_receipt(tmp_path):
    surged = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=3, surge=1))
    arming = apply.Arming.of({"deployment": DEP, "requests": surged, "idle": "on", "warm_s": None})
    led = ledger(tmp_path / "surged")
    apply.arm_scaling(None, led, [], DEP, bounds=arming.bounds, ceiling=arming.ceiling)
    apply.arm_scaling(None, led, [], DEP, bounds=(0, 4), ceiling=3, per_instance=2)  # 4 copies, 2 an instance: 2
    apply.arm_scaling(None, led, [], DEP, bounds=(0, 4), ceiling=3, slot=1)  # a [models] slot: no base recorded
    values = [(r["key"], r["value"]) for r in led.records() if r.get("key", "").startswith("instance_")]
    assert values == [
        ("instance_ceiling", 4),
        ("instance_base", 3),
        ("instance_ceiling", 3),
        ("instance_base", 2),
        ("instance_ceiling", 3),
    ]


def test_a_changed_target_updates_the_policy_in_place():
    reqs = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=2, target=4.0))
    tt = render.ResourceNames.of(DEP).tt_policy
    for live_value, action in ((2.0, "update"), (4.0, "none")):
        live = dataclasses.replace(live_of(reqs, bounds=(0, 2)), policy_targets={tt: live_value})
        assert next(r for r in render.reconcile(reqs, live, wake=BLANK.wake) if r["name"] == tt)["action"] == action


def test_quota_checks_count_max_instances():
    ok = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 4, 1, needed=3)
    no = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 3, 1, needed=3)
    assert (ok["ok"], no["ok"], no["needed"]) == (True, False, 3)
    # the two account-wide quotas, in quota_check's shape (Task 17A's surge_checks reads these keys)
    across, per = preflight.account_checks(
        "us-east-1", {"instances_across_endpoints": 20, "instances_per_endpoint": 5}, 3, needed=4
    )
    assert set(across) == set(per) == set(ok)
    assert [(c["needed"], c["available"], c["ok"]) for c in (across, per)] == [(4, 17, True), (4, 5, True)]
    assert target.availability("ray", "cpu") == target.availability("ray", "cpu", bounds=(0, 1))  # today's one copy
    assert (
        target.availability("ray", "cpu", bounds=(1, 3))["copies"],
        target.availability("ray", "cpu", bounds=(1, 3))["scale_to_zero"],
    ) == (3, False)


def cost_of(reqs, **fields):
    doc = sample_doc(requests=reqs)
    doc.update(**fields)
    v = ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None)
    return v.view["first"]["cost"], v.summary_lines()


def test_the_card_prices_every_copy_up_to_max():
    """Review E-5: _cost priced one instance, so auto max 3 and fixed 2 showed a third and a half of their spend."""
    tail = IDLE_TAIL_CPU  # the product's own tail and wake, so this test never re-types a measured figure
    auto = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=3, wake="traffic", warm_s=None))
    c, lines = cost_of(auto, wake="traffic", warm_s=None, idle="on", idle_tail=tail)
    assert c["copies"] == [0, 3]
    assert c["per_wake_usd"] == round(0.204 * 3 * (WAKE_S["cpu"] + tail["to_zero_instances_s"]) / 3600, 2)
    assert c["per_month_usd"] == round(0.204 * 3 * 730, 2)
    assert "a copy, 0..3 copies ($0.000/h at min, $0.612/h at max)" in lines[1]
    fixed = render.deploy_requests(dataclasses.replace(BLANK, min_copies=2, max_copies=2, wake="start", warm_s=None))
    c2, _ = cost_of(fixed, wake="start", warm_s=None, idle="off", idle_tail=None)
    assert (c2["always_on"], c2["per_month_usd"], c2["per_month_max_usd"]) == (True, round(0.204 * 2 * 730, 2), None)
    floor = render.deploy_requests(dataclasses.replace(BLANK, min_copies=1, max_copies=3, wake="start", warm_s=None))
    c3, lines3 = cost_of(floor, wake="start", warm_s=None, idle="off", idle_tail=None)
    assert (c3["per_month_usd"], c3["per_month_max_usd"]) == (round(0.204 * 730, 2), round(0.204 * 3 * 730, 2))
    assert any(f"up to ${c3['per_month_max_usd']}/month at 3" in line for line in lines3)
    one = render.deploy_requests(BLANK)  # a demo deploy: one copy, priced as before
    assert cost_of(one, warm_s=14400, wake="start", idle_tail=tail)[0]["copies"] == [0, 1]


def test_scale_keys_are_checked_and_round_trip():
    from gpubox.config import dump_app

    for bad in (
        'preset = "auto"\n',  # needs max
        'preset = "fixed"\nmin = 1\nmax = 2\n',
        'preset = "auto"\nmax = true\n',
        'preset = "auto"\nmax = 2\ntarget = 0\n',
        'preset = "auto"\nmax = 2\nrouting = "nearest"\n',
    ):
        with pytest.raises(GpuboxError):
            cfg(bad)
    with pytest.raises(GpuboxError):  # v 2 files know none of the new keys
        load_app_bytes(
            b'v = 2\ndeployment = "my-app-0a1b2c"\napp = "a"\nmodel = ""\nrevision = ""\ntarget = "sagemaker"\n'
            b"[scale]\nmax = 2\n",
            P,
        )
    for scale in (
        'preset = "auto"\nmin = 1\nmax = 3\ntarget = 4.0\nrouting = "random"\n',
        'preset = "fixed"\nmax = 2\n',
    ):
        c = cfg(scale)
        assert load_app_bytes(dump_app(c).encode(), P) == c


def test_the_guard_goes_down_with_the_target_and_has_an_exact_name():
    from gpubox.targets.sagemaker import names_lint, teardown

    guard = render.delete_request("scaling-policy", render.ResourceNames.of(DEP).guard_policy)
    assert teardown.slot(guard) == "guard-policy" and "guard-policy" in teardown.ORDER
    assert ("scaling-policy", render.ResourceNames.of(DEP).guard_policy) in names_lint.exact(DEP)
    assert set(preflight.allowlist.account_quotas()) == {"instances_across_endpoints", "instances_per_endpoint"}


def test_the_deployed_ceiling_is_read_from_a_ledger_with_a_live_endpoint(gpubox_home):
    from gpubox import state
    from gpubox.ledger import Ledger

    assert DeployedRecord(DEP).ceiling() is None  # no ledger: a first deploy
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header",
        deployment=DEP,
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    led.append("setting", key="instance_ceiling", value=3)
    assert DeployedRecord(DEP).ceiling() is None  # no endpoint created yet
    led.append("intent", resource_kind="endpoint", name=render.ResourceNames.of(DEP).endpoint)
    led.append("created", resource_kind="endpoint", name=render.ResourceNames.of(DEP).endpoint)
    assert DeployedRecord(DEP).ceiling() == 3
    # after down the endpoint is gone: the next deploy renders a first deploy's ceiling (the layout T2 redeploys so)
    led.append("deleted", resource_kind="endpoint", name=render.ResourceNames.of(DEP).endpoint)
    assert DeployedRecord(DEP).ceiling() is None


# Fix round 1
def test_a_dropped_guard_is_deleted_in_place():
    """Review spec + Important 1: auto 0..3 redeployed as fixed 3, demo or max 1 keeps the endpoint config, so reconcile
    must delete the live guard the fresh render no longer names."""
    auto = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=3))
    guard = render.ResourceNames.of(DEP).guard_policy
    assert ("scaling-policy", guard) in {(r["kind"], r["name"]) for r in auto}
    for lo, hi in ((3, 3), (0, 1)):
        fresh = render.deploy_requests(dataclasses.replace(BLANK, min_copies=lo, max_copies=hi, instance_ceiling=3))
        assert ("scaling-policy", guard) in render.unrendered(DEP, fresh, "start")
        extra = {("scaling-policy", guard)}
        live = live_of(auto, bounds=(0, 3))
        assert (("scaling-policy", guard)) in live.scaling and extra <= live.scaling
        out = render.reconcile(fresh, live, wake=BLANK.wake)
        assert [(r["action"], r["api"]) for r in out if r["name"] == guard] == [
            ("delete", "application-autoscaling:DeleteScalingPolicy")
        ]
    assert ("scaling-policy", guard) not in render.unrendered(DEP, auto, "start")


def test_the_ceiling_needs_a_created_endpoint_not_an_intent(gpubox_home):
    from gpubox import state
    from gpubox.ledger import Ledger

    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header",
        deployment=DEP,
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    led.append("setting", key="instance_ceiling", value=3)
    led.append("intent", resource_kind="endpoint", name=render.ResourceNames.of(DEP).endpoint)
    assert DeployedRecord(DEP).ceiling() is None  # intent only: the endpoint may not exist


def test_the_account_refusal_states_the_real_number_for_every_failing_code():
    """Review Important 2: quota 4, 3 used elsewhere, max 2 -> raise to 5 (3 + 2), not 'at least 2'."""
    checks = preflight.account_checks(
        "us-east-1", {"instances_across_endpoints": 4, "instances_per_endpoint": 1}, 3, needed=2
    )
    bad = [c for c in checks if not c["ok"]]
    assert len(bad) == 2
    err = preflight.quota_error(bad)
    text = f"{err.cause} {err.fix}"
    assert "no endpoint quota left" not in text and "default to 0" not in text
    for c in bad:
        assert c["quota_code"] in text
    assert "to at least 5" in text and "to at least 2" in text  # across: 3 + 2; per endpoint: needs 2
    assert "3 other" in text or "3 used" in text or "used 3" in text
    type_check = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 4, 3, needed=2)
    assert type_check["raise_to"] == 5


def test_a_missing_account_quota_falls_back_to_the_default_then_skips_with_a_warning():
    applied = {"Quota": {"Value": 20.0}}
    default = {"Quota": {"Value": 10.0}}
    assert preflight.pick_quota(applied, default) == 20.0
    assert preflight.pick_quota(None, default) == 10.0
    assert preflight.pick_quota(None, None) is None
    codes = {"instances_across_endpoints": "L-7A3DF611", "instances_per_endpoint": "L-ED8DEE9B"}
    checks, warnings = preflight.account_checks_or_skip(
        "us-east-1", {"instances_across_endpoints": 4.0, "instances_per_endpoint": None}, 0, needed=2
    )
    assert [c["quota_code"] for c in checks] == ["L-7A3DF611"]
    assert [w["code"] for w in warnings] == ["quota-unread"] and codes["instances_per_endpoint"] in warnings[0][
        "message"
    ]


def test_a_target_only_change_on_a_zero_copy_deployment_still_says_start():
    reqs = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=1, target=4.0))
    tt = render.ResourceNames.of(DEP).tt_policy
    live = dataclasses.replace(live_of(reqs, copies=(0, 0), bounds=(0, 0)), policy_targets={tt: 2.0})
    with pytest.raises(GpuboxError) as e:
        render.reconcile(reqs, live, wake="start")
    assert e.value.code == "stopped"
    idle_live = dataclasses.replace(live_of(reqs, copies=(0, 0), bounds=(0, 1)), policy_targets={tt: 2.0})
    with pytest.raises(GpuboxError) as e2:
        render.reconcile(reqs, idle_live, wake="start")
    assert e2.value.code == "scaled-to-zero"


def test_the_target_error_names_its_cap():
    with pytest.raises(GpuboxError) as e:
        cfg('preset = "auto"\nmax = 2\ntarget = 2000\n')
    assert "1000" in str(e.value)


# Fix round 3
def test_a_target_only_change_at_zero_copies_says_start_then_deploy_again():
    reqs = render.deploy_requests(dataclasses.replace(BLANK, min_copies=0, max_copies=1, target=4.0))
    tt = render.ResourceNames.of(DEP).tt_policy
    for bounds_, code in (((0, 0), "stopped"), ((0, 1), "scaled-to-zero")):
        live = dataclasses.replace(live_of(reqs, copies=(0, 0), bounds=bounds_), policy_targets={tt: 2.0})
        with pytest.raises(GpuboxError) as e:
            render.reconcile(reqs, live, wake="start")
        assert e.value.code == code
        assert "target changed" in e.value.cause and "nothing to change" not in e.value.cause
        assert "gpubox start" in e.value.fix and "deploy again" in e.value.fix
    same = dataclasses.replace(live_of(reqs, copies=(0, 0), bounds=(0, 1)), policy_targets={tt: 4.0})
    with pytest.raises(GpuboxError) as e2:
        render.reconcile(reqs, same, wake="start")
    assert "nothing to change" in e2.value.cause  # no target change: the old text


def test_the_refusal_offers_max_only_when_max_is_above_one():
    """`needed` is the plan's max (plan_deploy's quota checks), so a refusal at max 2 or more offers lowering it."""
    for needed in (1, 2):
        checks = preflight.account_checks(
            "us-east-1", {"instances_across_endpoints": 4, "instances_per_endpoint": 4}, 4, needed=needed
        )
        bad = [c for c in checks if not c["ok"]]
        assert ("lower `max` in [scale]" in preflight.quota_error(bad).fix) is (needed > 1)


def test_a_type_quota_refusal_at_max_above_one_says_what_it_needs_and_offers_max():
    """Final review plan.2: quota 8, 6 used elsewhere, max 3: 2 are free, so the refusal says the plan needs 3 and
    that `max` = 2 deploys now, through choose() too (it never passed lower_max)."""
    check = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 8, 6, needed=3)
    with pytest.raises(GpuboxError) as e:
        preflight.choose(["ml.c6i.xlarge"], {"ml.c6i.xlarge": check}, None)
    assert "2 free, this plan needs 3" in e.value.cause and "no endpoint quota left" not in e.value.cause, e.value
    assert "L-28FF72CA to at least 9" in e.value.fix and "lower `max` in [scale]" in e.value.fix, e.value.fix
    one = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 0, 0)
    assert "`max`" not in preflight.quota_error([one]).fix


def test_a_redeploy_keeps_its_deployed_type_while_it_has_quota():
    """Final review plan.1: with no instance_type the pick is the first candidate with quota, so a redeploy could
    switch type (an endpoint replace: an outage and a cold start). The deployed type comes first while it has quota.
    choose is generic over candidates; the allowlist ships one CPU type now, so c6i and g6 stand in for two."""
    both = {t: preflight.quota_check(t, "us-east-1", 8, 0) for t in ("ml.c6i.xlarge", "ml.g6.xlarge")}
    candidates = list(both)
    assert preflight.choose(candidates, both, None) == "ml.c6i.xlarge"
    assert preflight.choose(candidates, both, None, deployed="ml.g6.xlarge") == "ml.g6.xlarge"
    full = {**both, "ml.g6.xlarge": preflight.quota_check("ml.g6.xlarge", "us-east-1", 8, 8)}
    assert preflight.choose(candidates, full, None, deployed="ml.g6.xlarge") == "ml.c6i.xlarge"
    assert preflight.choose(candidates, both, None, deployed="ml.p4d.24xlarge") == "ml.c6i.xlarge"  # not a candidate


def test_which_quota_errors_mean_no_value_to_read():
    from botocore.exceptions import ClientError

    def err(code):
        return ClientError({"Error": {"Code": code, "Message": "m"}}, "GetServiceQuota")

    assert preflight.missing_quota(err("NoSuchResourceException")) and preflight.missing_quota(
        err("AccessDeniedException")
    )
    assert not preflight.missing_quota(err("ThrottlingException"))


def test_prefix_aware_routing_is_offered_and_warns_when_one_copy_makes_it_do_nothing():
    """`routing = "prefix-aware"` parses, round-trips and renders; and because SageMaker does NOT refuse an endpoint
    with fewer than two copies (every request just goes to the one copy), a maximum of one copy is a card warning and
    never a refusal. gpubox's default maximum is one copy, so that is the common case."""
    from gpubox.config import dump_app
    from gpubox.targets.sagemaker.plan_warnings import routing_warning

    c = cfg('preset = "auto"\nmax = 2\nrouting = "prefix-aware"\n')
    assert c.routing == "prefix-aware" and load_app_bytes(dump_app(c).encode(), P) == c
    with pytest.raises(GpuboxError, match="prefix-aware"):  # the refusal lists every value it takes
        cfg('preset = "auto"\nmax = 2\nrouting = "nearest"\n')

    two = render.deploy_requests(dataclasses.replace(BLANK, routing="prefix-aware", max_copies=2))
    assert routing_warning(two) is None  # two copies to choose between: the strategy works
    one = render.deploy_requests(dataclasses.replace(BLANK, routing="prefix-aware"))
    warning = routing_warning(one)
    assert warning is not None and warning["code"] == "routing-needs-two-copies"
    assert "`[scale] max`" in warning["message"]
    assert routing_warning(render.deploy_requests(dataclasses.replace(BLANK, routing="random"))) is None

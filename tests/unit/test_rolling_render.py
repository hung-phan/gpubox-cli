"""Task 17A: zero-downtime updates (.scratch/sdd/zdu-design.md as spike K measured it:
docs/spikes/2026-10-16-m1b-spikes-results.md, record docs/spikes/m1b/rolling.json). The surge instance, the update in
place with its hold, rollback and release, the rolling policy at 2 or more copies, a spec change with the same Model,
the reasons that keep the recreate path, and the words plan prints."""

import dataclasses
import json
from pathlib import Path

import pytest

from gpubox import events, instances, plan
from gpubox.card import view as card_view
from gpubox.errors import GpuboxError
from gpubox.targets.deployed import LedgerView
from gpubox.targets.sagemaker import card as sm_card, preflight, render, status, target
from gpubox.targets.sagemaker.plan_warnings import COPY_START_ERRORS, rolling_warning, update_warning
from gpubox.targets.sagemaker.update import (
    COLD_START_MIN,
    SURGE_MIN,
    UPDATE_DOWN_MIN,
    UPDATE_REASONS,
    ZERO_COPIES,
    surge_checks,
    update_facts,
    update_mode,
)
from tests.harness.helpers import BLANK, ledger, live_of, sample_doc

K = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/m1b/rolling.json").read_text(encoding="utf-8"))
V2 = dataclasses.replace(BLANK, bundle_sha256="cd" * 32)  # new code: a new bundle, so a new Model
STACK = "0.10.0-draft"


def variant(reqs):
    return next(r for r in reqs if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]


def config_name(reqs):
    return next(r for r in reqs if r["kind"] == "endpoint-config")["name"]


def ic_of(reqs):
    return next(r for r in reqs if r["kind"] == "inference-component" and not r.get("step"))


def model_name(reqs):
    return ic_of(reqs)["request"]["Specification"]["ModelName"]


def step(reqs, name):
    """render.step_of, for a plan that has the step."""
    found = render.step_of(reqs, name)
    assert found is not None, name
    return found


def warning(*args, **kw) -> dict:
    """plan_warnings.update_warning, for a plan that has one."""
    found = update_warning(*args, **kw)
    assert found is not None
    return found


def surged(inp=BLANK, **kw):
    return render.deploy_requests(dataclasses.replace(inp, surge=render.SURGE, **kw))


def serving(reqs, **kw):
    """`reqs` live and serving one copy (tests.harness.helpers.live_of), with the IC's Specification as
    DescribeInferenceComponent returns it: the SPEC_READ keys, its cores a float (spike K's final_ic)."""
    spec = json.loads(json.dumps(ic_of(reqs)["request"]["Specification"]))
    cores = spec["ComputeResourceRequirements"]["NumberOfCpuCoresRequired"]
    spec["ComputeResourceRequirements"]["NumberOfCpuCoresRequired"] = float(cores)
    return dataclasses.replace(live_of(reqs, **kw), ic_spec={k: spec[k] for k in render.SPEC_READ if k in spec})


def mode(live, *, stack=STACK, quota_ok=True, max_instances=2, max_copies=1, quota=None, per_instance=1, live_per=None):
    value = quota if quota is not None else 8 if quota_ok else 1
    checks = [preflight.quota_check("ml.c6i.xlarge", "us-east-1", value, 0, needed=max_copies)]
    surge = surge_checks(checks, live_max=live.target_max or 0)
    return update_mode(
        live,
        stack_version=stack,
        region="us-west-2",
        surge=surge,
        max_instances=max_instances,
        max_copies=max_copies,
        per_instance=per_instance,
        live_per=live_per,
    )


def facts(m, *, instance="ml.c6i.xlarge", max_copies=1):
    ic = ic_of(render.deploy_requests(BLANK))  # a Ray app's: ic_deadline 1800 + 1800 + 300 = 3900 s
    return update_facts(m, instance=instance, region="us-east-1", ic_req=ic, max_copies=max_copies)


def test_describe_returns_the_specification_the_update_compares():
    """Spike K's InService IC: its Specification holds SPEC_READ keys only, its cores 2.0 for render.CPU_IC's 2."""
    spec = K["final_ic"]["Specification"]
    assert set(spec) <= set(render.SPEC_READ) and spec["ModelName"] == "gpubox-m1bk-b469ef-v2"
    assert spec["ComputeResourceRequirements"] == {"NumberOfCpuCoresRequired": 2.0, "MinMemoryRequiredInMb": 4096}
    assert render.CPU_IC == {"NumberOfCpuCoresRequired": 2, "MinMemoryRequiredInMb": 4096}  # what it reserved


def test_a_new_endpoint_gets_one_surge_instance_when_the_quota_allows():
    plain = render.deploy_requests(BLANK)  # surge 0: Task 17's render, unchanged
    assert variant(plain)["ManagedInstanceScaling"]["MaxInstanceCount"] == 1
    assert variant(surged())["ManagedInstanceScaling"]["MaxInstanceCount"] == 2
    assert variant(surged(max_copies=3))["ManagedInstanceScaling"]["MaxInstanceCount"] == 4
    assert config_name(surged()) != config_name(plain)  # in the config's body: in its name and the plan hash
    render.validate(surged())


def test_a_live_endpoint_keeps_its_ceiling_while_max_copies_fit_under_it():
    """A pre-17A endpoint (MaxInstanceCount 1) keeps its config, so no endpoint replace: its updates recreate (reason
    no-spare-instance, below). A max above the ceiling is a new config, as in Task 17, which replaces the endpoint
    (d1), never rolls."""
    plain = render.deploy_requests(BLANK)
    assert config_name(surged(instance_ceiling=1)) == config_name(plain)
    assert config_name(surged(instance_ceiling=2)) == config_name(surged())
    grown = surged(max_copies=2, instance_ceiling=1)
    assert variant(grown)["ManagedInstanceScaling"]["MaxInstanceCount"] == 3
    out = render.reconcile(grown, serving(plain), wake=BLANK.wake, can_roll=True)
    assert ("endpoint", "delete") in [(r["kind"], r["action"]) for r in out]
    assert not any(r["api"] == render.ROLL_API for r in out)
    assert variant(out)["ManagedInstanceScaling"]["MaxInstanceCount"] == 3


def test_the_live_ceiling_is_the_running_config_s_max_instances():
    config = next(r for r in surged() if r["kind"] == "endpoint-config")["request"]  # DescribeEndpointConfig's shape
    assert preflight.ceiling_of(config) == 2
    assert preflight.ceiling_of(None, recorded=1) == 1  # deleted under its endpoint: Task 17's ledger setting
    assert preflight.ceiling_of({"ProductionVariants": [{"VariantName": "AllTraffic"}]}, recorded=3) == 3


def test_surge_checks_ask_for_one_instance_more():
    room = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 2, 0)
    full = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 1, 0)
    assert [(c["needed"], c["ok"]) for c in surge_checks([room, full])] == [(2, True), (2, False)]
    assert (room["needed"], full["ok"]) == (1, True)  # the plan's own checks are unchanged


def test_a_lower_max_with_more_copies_live_needs_the_live_copies_plus_one():
    """Review R1-11: lowering max from 3 to 1 with 3 copies live briefly needs 4 instances, not 2 (the rolling policy
    is sized on the live max too, _rolled)."""
    room = preflight.quota_check("ml.c6i.xlarge", "us-east-1", 3, 0)
    assert [(c["needed"], c["ok"]) for c in surge_checks([room], live_max=3)] == [(4, False)]
    live = serving(surged(max_copies=3), copies=(3, 3), bounds=(0, 3))
    short = mode(live, quota=3, max_instances=4)
    assert (short["reason"], "needs 4 instances" in short["why"]) == ("quota", True)
    assert mode(live, max_instances=4)["mode"] == "rolling"  # quota 8: room for the live 3 and the surge
    spare = mode(live, max_instances=3)
    assert spare["reason"] == "no-spare-instance" and "a zero-downtime update needs 4" in spare["why"]


def test_a_serving_ic_whose_model_changed_is_updated_in_place():
    live = serving(surged())
    out = render.reconcile(surged(V2, instance_ceiling=2), live, wake=BLANK.wake, can_roll=True)
    assert not [r for r in out if r["action"] == "delete"]
    kinds = {"inference-component", "scalable-target"}
    seq = [(r["kind"], r["action"], r.get("step")) for r in out if r["kind"] in kinds]
    assert seq == [
        ("scalable-target", "update", "hold"),
        ("inference-component", "update", None),
        ("inference-component", "update", "rollback"),
        ("scalable-target", "none", None),
        ("scalable-target", "update", "release"),
    ]
    roll, back = ic_of(out), step(out, render.ROLLBACK)
    assert roll["api"] == back["api"] == render.ROLL_API == "sagemaker:UpdateInferenceComponent"
    assert set(roll["request"]) == {"InferenceComponentName", "Specification"}  # no RuntimeConfig, no Tags
    assert roll["request"]["Specification"] == ic_of(surged(V2))["request"]["Specification"]
    assert back["request"]["Specification"] == live.ic_spec  # what the plan read is what a failed smoke restores
    assert "rolling_policy" not in roll and "rolling_policy" not in back  # max 1: never valid at one copy (spike K)
    assert step(out, render.HOLD)["request"]["MinCapacity"] == 1
    assert step(out, render.RELEASE)["request"]["MinCapacity"] == 0
    assert len([r for r in out if r.get("step") == render.RELEASE]) == 1  # N5's release, once
    assert {r["action"] for r in out if r["kind"] in render.SCALING_KINDS and not r.get("step")} == {"none"}
    assert {r["action"] for r in out if r["kind"] in {"endpoint-config", "endpoint"}} == {"none"}
    render.validate(out)
    render.lint(out)


@pytest.mark.parametrize(("startup_s", "per_copy"), [(1800, 4620), (900, 2820), (1200, 3420)])  # Ray, TEI, vLLM
def test_at_two_or_more_copies_an_update_moves_one_copy_at_a_time(startup_s, per_copy):
    """Per copy: ic_deadline (both startup timeouts plus 5 min, R6) plus the 2 min bake plus the 10 min launch."""
    ic = ic_of(render.deploy_requests(dataclasses.replace(BLANK, startup_s=startup_s)))
    for copies in (2, 3, 4):
        assert render.roll_policy(ic, copies) == {
            "RollingUpdatePolicy": {
                "MaximumBatchSize": {"Type": "COPY_COUNT", "Value": 1},
                "WaitIntervalInSeconds": 120,
                "MaximumExecutionTimeoutInSeconds": copies * per_copy,
                "RollbackMaximumBatchSize": {"Type": "COPY_COUNT", "Value": 1},
            }
        }
    longest = ic_of(render.deploy_requests(dataclasses.replace(BLANK, startup_s=3600)))  # startup_timeout = "60m"
    assert render.roll_policy(longest, 4)["RollingUpdatePolicy"]["MaximumExecutionTimeoutInSeconds"] == 28800


def test_an_auto_deployment_s_updates_carry_the_policy_and_it_validates():
    out = render.reconcile(
        surged(V2, max_copies=2, instance_ceiling=3),
        serving(surged(max_copies=2), bounds=(0, 2)),
        wake=BLANK.wake,
        can_roll=True,
    )
    roll, back = ic_of(out), step(out, render.ROLLBACK)
    assert roll["rolling_policy"] == render.roll_policy(roll, 2)
    assert back["rolling_policy"] == render.roll_policy(back, 2)  # the old Specification's own timeout
    assert "DeploymentConfig" not in roll["request"]  # apply adds it at 2 or more live copies (apply.roll_call)
    render.validate(out)  # each request with its DeploymentConfig, against botocore's model too


def test_a_spec_change_with_the_same_model_updates_and_an_unchanged_spec_does_not():
    """Design open question 8: a startup_timeout-only change never reached the IC."""
    old = surged()
    slower = surged(instance_ceiling=2, startup_s=900)
    assert model_name(slower) == model_name(old)  # startup_s is in the IC, not the Model
    assert ic_of(render.reconcile(slower, serving(old), wake=BLANK.wake, can_roll=True))["api"] == render.ROLL_API
    recreated = render.reconcile(slower, serving(old), wake=BLANK.wake)  # can_roll False: today's path, now taken
    assert ("inference-component", "delete") in [(r["kind"], r["action"]) for r in recreated]
    kept = render.reconcile(surged(instance_ceiling=2), serving(old), wake=BLANK.wake, can_roll=True)
    assert ic_of(kept)["action"] == "none" and render.step_of(kept, render.ROLLBACK) is None  # 2.0 cores == 2
    unread = dataclasses.replace(serving(old), ic_spec=None)  # a Live that read no Specification: the Model decides
    assert ic_of(render.reconcile(slower, unread, wake=BLANK.wake, can_roll=True))["action"] == "none"


def test_each_reason_keeps_the_recreate_path_and_says_why():
    live = serving(surged())
    failed, zero = dataclasses.replace(live, ic_status="Failed"), dataclasses.replace(live, ic_copies=(0, 0))
    assert mode(live) == {"mode": "rolling", "reason": None, "why": None}
    # a copy still draining under a cap of 0 (a window that just ended) is none: its hold, Min 1 over Max 0, is refused
    assert mode(dataclasses.replace(live, target_max=0))["reason"] == "zero-copies"  # review R2-6
    # review I1: a deploy that ended before arming (a Ctrl-C in its smoke, a failed arming) left a serving IC with no
    # scalable target, which an update in place's hold and window can't act on: the recreate puts its scaling back
    unarmed = dataclasses.replace(live, scaling=set(), target_min=None, target_max=None)
    cases = {
        "stack-too-old": mode(live, stack="0.9.1-draft"),
        "ic-failed": mode(failed),
        "zero-copies": mode(zero),
        "no-scaling": mode(unarmed),
        "gpus-changed": mode(live, per_instance=4, live_per=8),
        "quota": mode(live, quota_ok=False),
        "no-spare-instance": mode(live, max_instances=1),
    }
    assert list(cases) == list(UPDATE_REASONS)  # the order the checks run in
    for reason, m in cases.items():
        assert (m["mode"], m["reason"]) == ("recreate", reason) and m["why"], m
    assert "gpubox bootstrap print --region us-west-2" in cases["stack-too-old"]["why"]
    quota = cases["quota"]["why"]
    assert instances.load()["ml.c6i.xlarge"].quota_code in quota and "needs 2 instances" in quota
    assert cases["no-spare-instance"]["why"].startswith(
        "this endpoint allows 1 instance and a zero-downtime update needs 2"
    )
    assert "no scalable target" in cases["no-scaling"]["why"]
    assert mode(render.Live())["mode"] == "rolling"  # a first deploy: what a later update does while it has a copy
    assert mode(render.Live(), quota_ok=False)["reason"] == "quota"
    for bad in (failed, zero, live):  # can_roll False (any reason): today's delete and create
        out = render.reconcile(surged(V2, instance_ceiling=2), bad, wake=BLANK.wake)
        assert ("inference-component", "delete") in [(r["kind"], r["action"]) for r in out]
    # reconcile never rolls an IC with no scalable target, whatever it is told: no hold on a target that isn't there
    out = render.reconcile(surged(V2, instance_ceiling=2), unarmed, wake=BLANK.wake, can_roll=True)
    assert ("inference-component", "delete") in [(r["kind"], r["action"]) for r in out]
    assert render.step_of(out, render.ROLLBACK) is None and "kept_min" not in (render.step_of(out, render.HOLD) or {})
    assert ("scalable-target", "create") in [
        (r["kind"], r["action"]) for r in out
    ]  # its hold is the tail's (2026-10-17)


def test_the_rolling_warning_says_one_step_its_cost_and_the_rollback():
    out = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    u = facts(mode(serving(surged())))
    cpu_surge = SURGE_MIN["cpu"]  # the card bills the surge instance for this long: the product's own figure
    assert (u["extra_min"], u["extra_usd"], u["fail_min"], u["fail_usd"]) == (cpu_surge, 0.07, 85, 0.29)
    w = warning(out, "ray", "cpu", update=u)
    assert w["code"] == "update-rolling"
    for words in (
        "keeps the deployment serving while a copy runs",
        "on a second ml.c6i.xlarge",
        "in one step",
        "never answer side by side",
        f"about {cpu_surge} min (about $0.07, an estimate",
        "measured once, on TEI at one copy",
        "up to about 85 min (about $0.29)",
        "keeps the current version serving",
        "gpubox rolls back the same way",
        f"then about {COLD_START_MIN['cpu']} min",
        "releases the second instance",
    ):
        assert words in w["message"], words
    assert "bake" not in w["message"]  # max 1: no batches and no bake (spike K)
    two = warning(out, "ray", "cpu", update=facts(mode(serving(surged())), max_copies=2))
    assert "at 2 or more copies it replaces one copy at a time, each after a 2 min bake" in two["message"]
    assert "the second instance stays up for every batch" in two["message"]  # review R1-10: no number for it
    gpu = facts(mode(serving(surged())), instance="ml.g6.xlarge")
    assert (gpu["extra_min"], gpu["extra_usd"]) == (SURGE_MIN["gpu"], 0.56)
    measured = round(K["phases"]["B_default"]["instance_minutes"]["beyond_one_instance"])
    extra_gpu = COLD_START_MIN["gpu"] - COLD_START_MIN["cpu"]
    # the minutes the card bills for must not be fewer than the run measured; more only over-quotes the cost
    assert SURGE_MIN["cpu"] >= measured and SURGE_MIN["gpu"] >= measured + extra_gpu


def test_the_recreate_warning_says_why_an_update_in_place_does_not_apply():
    live = serving(surged())
    new = surged(V2, instance_ceiling=2)
    zero = dataclasses.replace(live, ic_copies=(0, 0))
    w = warning(render.reconcile(new, zero, wake=BLANK.wake), "ray", "cpu", update=facts(mode(zero)))
    assert w == {
        "code": "update-downtime",
        "message": ZERO_COPIES.format(minutes=f"{UPDATE_DOWN_MIN['ray', 'cpu']} min"),
    }
    assert w["message"].startswith(
        f"no copy is running, so nothing serving goes down: gpubox replaces the inference component "
        f"(about {UPDATE_DOWN_MIN['ray', 'cpu']} min)"
    )
    out = render.reconcile(new, live, wake=BLANK.wake)
    short = mode(live, quota_ok=False)
    q = warning(out, "ray", "cpu", update=facts(short))
    assert q["code"] == "update-downtime" and q["message"].startswith("this update recreates the inference component")
    assert q["message"].endswith(f"; zero-downtime updates don't apply here: {short['why']}")
    assert "zero-downtime" not in warning(out, "ray", "cpu")["message"]  # no update given: today's words


def test_availability_says_how_an_update_goes():
    live = serving(surged())
    a = target.availability("ray", "cpu", update=facts(mode(live)))
    assert (a["update"], a["update_extra_min"], a["update_extra_usd"]) == ("rolling", SURGE_MIN["cpu"], 0.07)
    assert "update_reason" not in a
    r = target.availability("ray", "cpu", update=facts(mode(live, stack="0.9.1-draft")))
    assert (r["update"], r["update_reason"]) == ("recreate", "stack-too-old") and "update_extra_min" not in r
    assert not {"update", "update_reason"} & set(target.availability("ray", "cpu"))  # no update given: today's keys


def test_copy_start_errors_says_it_applies_to_updates_too():
    """Spike K: calls move to the new copy once it passes /ping, which a Ray copy does about 85 s before its app loads."""
    assert "a zero-downtime update too" in COPY_START_ERRORS["message"]


def test_an_endpoint_whose_rollback_failed_is_refused_and_status_reads_an_update():
    old = surged()
    with pytest.raises(GpuboxError) as e:
        render.reconcile(
            old, dataclasses.replace(serving(old), endpoint_status="UpdateRollbackFailed"), wake=BLANK.wake
        )
    assert e.value.code == "rollback-failed" and "AWS Support" in e.value.cause and "gpubox down" in e.value.fix
    assert status.state_of("UpdateRollbackFailed", "InService", 1, 1) == "failed"  # status.BROKEN, unchanged
    assert status.state_of("InService", "Updating", 1, 1) == "updating"  # either copy serves (spike K)
    assert status.state_of("Updating", "InService", 1, 1) == "serving"  # the surge instance's idle release after
    # review R2-4: whose hold it is, in status and on the card (never "start holds one copy" for a deploy)
    assert status.held_fix(BLANK.deployment, "held-update").startswith("an update's hold on the copy is still in place")
    assert status.held_fix(BLANK.deployment, "held").startswith("a start's hold on the copy is still in place")
    out = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    line = sm_card.hold_line({"command": "deploy", "resources": [plan.resource(r) for r in out]}) or ""
    assert line == sm_card.TAIL_HOLD_LINES["update"].format(
        until="until the measured minutes after the deploy is done (the idle tail)", **sm_card.hold_words({})
    )
    assert "start" not in line and "update in place" in line and "after the deploy is done" in line  # 2026-10-17
    assert "start" not in sm_card.HOLD_LINES["update"] and "update in place" in sm_card.HOLD_LINES["update"]


def test_the_surge_instance_s_release_is_named_when_a_plan_meets_it():
    """Review R2-11: about 600 s after an update the endpoint is Updating while the surge instance goes (spike K)."""
    old = surged()
    with pytest.raises(GpuboxError) as e:
        render.reconcile(old, dataclasses.replace(serving(old), endpoint_status="Updating"), wake=BLANK.wake)
    assert e.value.code == "busy" and "second instance" in e.value.fix and "gpubox status" in e.value.fix


def test_a_creating_or_deleting_ic_reads_as_busy_never_a_key_error():
    """Review R1-8: spike K's Creating and Deleting Describes have no Specification."""
    for status_ in ("Creating", "Deleting"):
        d = next(x["ic"] for x in K["documents"] if (x.get("ic") or {}).get("InferenceComponentStatus") == status_)
        assert "Specification" not in d
        fields = preflight.ic_fields(d)
        assert (fields["ic_model"], fields["ic_status"], fields["ic_spec"]) == (None, status_, {})
        with pytest.raises(GpuboxError) as e:
            render.reconcile(
                surged(V2, instance_ceiling=2),
                dataclasses.replace(serving(surged()), **fields),
                wake=BLANK.wake,
                can_roll=True,
            )
        assert e.value.code == "busy"
    assert preflight.ic_fields(K["final_ic"])["ic_spec"] == K["final_ic"]["Specification"]  # SPEC_READ keys only


def test_an_update_plan_s_public_document_passes_the_plan_schema_and_shows_its_steps():
    """Review R2-1: gpubox plan validates every plan document (cli/lifecycle.py), and the step enum knew hold and release
    only, so every update in place stopped plan with a SchemaError. Review R2-4: the raw requests say which update is
    the rollback, sent only after a failed smoke."""
    out = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
    doc = plan.public_view(sample_doc(requests=out))
    # the hold's end at the idle tail stays where tail_hold put it, before the release (2026-10-17)
    assert [r["step"] for r in doc["resources"] if r.get("step")] == ["hold", "rollback", "release-at", "release"]
    events.validate_doc("plan", doc)
    raw = [r for r in card_view.raw_requests({"requests": out}) if r["api"] == render.ROLL_API]
    assert [r.get("step") for r in raw] == [None, "rollback"]


def test_the_hold_never_asks_for_more_copies_than_the_live_max():
    """Controller carry (plan fix 2): a deploy that raises the floor above the live max (fixed 1 to fixed 2, with new
    code) holds at the live max, since RegisterScalableTarget refuses MinCapacity 2 over the live MaxCapacity 1. The
    new bounds go in place as before (the raised floor's update waits for its copy before the smoke), and the release
    sets the new floor."""
    live = serving(surged(min_copies=1, instance_ceiling=3), copies=(1, 1), bounds=(1, 1))
    out = render.reconcile(
        surged(V2, min_copies=2, max_copies=2, instance_ceiling=3), live, wake=BLANK.wake, can_roll=True
    )
    hold = step(out, render.HOLD)
    assert (hold["request"]["MinCapacity"], hold["kept_min"]) == (1, 1) and "MaxCapacity" not in hold["request"]
    target = next(r for r in out if r["kind"] == "scalable-target" and not r.get("step"))
    assert (target["action"], target["request"]["MinCapacity"], target["request"]["MaxCapacity"]) == ("update", 2, 2)
    assert target["wait_copies"] == 2
    assert step(out, render.RELEASE)["request"]["MinCapacity"] == 2
    assert ic_of(out)["rolling_policy"] == render.roll_policy(ic_of(out), 2)  # max 2: the policy goes at 2 live copies
    render.validate(out)
    warm = render.reconcile(surged(V2, min_copies=1, instance_ceiling=3), live, wake=BLANK.wake, can_roll=True)
    assert step(warm, render.HOLD)["request"]["MinCapacity"] == 1  # fixed 1 to fixed 1: max(1, lo)


def test_a_block_the_render_sets_that_describe_lacks_is_a_change():
    """Describe returns every Specification block the IC has (spike ds/c's readback), so a block the render sets that
    Describe lacks differs. DataCacheConfig is one value, on or off: absent, {} and EnableCaching false are off on
    either side (Describe may leave off out), and on (an IC SageMaker cached by default, as the p4d vLLM swap of
    2026-10-18 found, or one made before spike K2) differs from off in both directions."""
    spec = ic_of(surged())["request"]["Specification"]
    read = serving(surged()).ic_spec
    assert not render.spec_differs(spec, read)
    assert render.spec_differs(spec, {k: v for k, v in read.items() if k != "StartupParameters"})

    def cache(d: dict, block: dict | None) -> dict:
        out = {k: v for k, v in d.items() if k != "DataCacheConfig"}
        return out if block is None else {**out, "DataCacheConfig": block}

    on, offs = {"EnableCaching": True}, (None, {}, {"EnableCaching": False})
    for a in offs:
        for b in offs:
            assert not render.spec_differs(cache(spec, a), cache(read, b)), (a, b)
        assert render.spec_differs(cache(spec, a), cache(read, on)) and render.spec_differs(
            cache(spec, on), cache(read, a)
        )
    assert not render.spec_differs(cache(spec, on), cache(read, on))
    assert render.spec_differs(spec, None)  # nothing read: not the plan's IC


def test_no_rendered_inference_component_caches_and_a_cached_live_one_is_updated_away():
    """Spike K2 (docs/spikes/m1b/k2-on.json, k2-off.json): with DataCacheConfig the old Ray copy stopped answering
    within seconds of an update at one copy (165 of 680 calls failed); without it the switch was clean (0 of 698). So
    every IC gpubox renders says EnableCaching false, at create and at update (leaving it out let SageMaker cache by
    default on p4d), and a serving IC that caches is a changed Specification: the next deploy updates it in place."""
    reqs = surged()
    assert ic_of(reqs)["request"]["Specification"]["DataCacheConfig"] == {"EnableCaching": False}
    live = serving(reqs)
    cached = dataclasses.replace(live, ic_spec={**live.ic_spec, "DataCacheConfig": {"EnableCaching": True}})
    out = render.reconcile(surged(), cached, wake=BLANK.wake, can_roll=True)
    update = next(r for r in out if r["api"] == render.ROLL_API and not r.get("step"))
    assert update["request"]["Specification"]["DataCacheConfig"] == {"EnableCaching": False}
    assert ic_of(render.reconcile(surged(), live, wake=BLANK.wake, can_roll=True))["action"] == "none"


def test_a_leftover_hold_is_not_the_old_version_s_floor():
    """Review I2: a demo deployment (min 0) whose target still has a hold (a killed start, or an update that timed
    out) reads MinCapacity 1. The ledger records the hold and the floor last applied (0), so kept_min is 0: what puts
    back the old version's own floor if SageMaker keeps it. LedgerView.applied_floor reads that from a real ledger."""
    held = dataclasses.replace(serving(surged(), bounds=(1, 1)), applied_min=0)
    out = render.reconcile(surged(V2, instance_ceiling=2), held, wake=BLANK.wake, can_roll=True)
    hold = step(out, render.HOLD)
    assert (hold["kept_min"], hold["request"]["MinCapacity"]) == (0, 1)  # held at 1 through the update
    assert step(out, render.RELEASE)["request"]["MinCapacity"] == 0
    no_hold = render.reconcile(
        surged(V2, instance_ceiling=2), serving(surged(), bounds=(1, 1)), wake=BLANK.wake, can_roll=True
    )
    assert step(no_hold, render.HOLD)["kept_min"] == 1  # a warm floor (min 1) the ledger applied: kept as it was


def test_the_ledger_s_applied_floor_counts_only_while_it_records_a_hold(tmp_path):
    from gpubox.ledger import HOLD_KEY

    led = ledger(tmp_path / "dep")
    led.append("setting", key="min_copies", value=0)
    assert LedgerView(led.replay()).applied_floor() is None  # no hold recorded: the live MinCapacity is the floor
    for value in ("held", "held-update", "release-failed"):
        led.append("setting", key=HOLD_KEY, value=value)
        assert LedgerView(led.replay()).applied_floor() == 0, value
    led.append("setting", key=HOLD_KEY, value="released")
    assert LedgerView(led.replay()).applied_floor() is None


@pytest.mark.parametrize(
    ("live_bounds", "copies", "new", "held"),
    [
        ((1, 3), (1, 1), (2, 3), 1),  # a raised floor: the hold keeps the old one; raise_floor sets 2 before the smoke
        ((2, 3), (2, 2), (1, 3), 2),  # a lowered floor: the old version keeps its 2 until the release sets 1
    ],
)
def test_the_update_s_hold_keeps_the_old_floor(live_bounds, copies, new, held):
    """Controller ruling on review Minor 3: the hold never changes the old version's copy count right before
    UpdateInferenceComponent (a raised MinCapacity would scale it out, the IC would go Updating and the update meet
    busy refusals): MinCapacity max(1, kept_min), never over the live max."""
    live = serving(surged(min_copies=live_bounds[0], max_copies=3), copies=copies, bounds=live_bounds)
    out = render.reconcile(
        surged(V2, min_copies=new[0], max_copies=new[1], instance_ceiling=4), live, wake=BLANK.wake, can_roll=True
    )
    hold = step(out, render.HOLD)
    assert (hold["request"]["MinCapacity"], hold["kept_min"]) == (held, live_bounds[0])
    assert hold["request"]["MinCapacity"] <= live_bounds[1]
    assert step(out, render.RELEASE)["request"]["MinCapacity"] == new[0]
    render.validate(out)


def test_a_lower_max_under_the_live_copies_says_the_update_moves_a_copy_at_a_time():
    """Review Minor 5: lowering max from 3 to 1 with 3 copies live rolls 3 copies (render._rolled sizes the policy
    on the live max), so plan and consent say the batches, never one step."""
    ic = ic_of(render.deploy_requests(BLANK))
    u = update_facts(
        mode(serving(surged())), instance="ml.c6i.xlarge", region="us-east-1", ic_req=ic, max_copies=1, live_max=3
    )
    assert u["max_copies"] == 3
    assert "one copy at a time, each after a 2 min bake" in rolling_warning(u, "cpu")["message"]
    one = update_facts(mode(serving(surged())), instance="ml.c6i.xlarge", region="us-east-1", ic_req=ic, max_copies=1)
    assert "one copy at a time" not in rolling_warning(one, "cpu")["message"]


def test_validate_refuses_a_rolling_policy_botocore_s_model_refuses():
    """Review Minor 11 (b): render.validate checks the DeploymentConfig apply may add, not only the request."""
    out = render.reconcile(
        surged(V2, max_copies=2, instance_ceiling=3),
        serving(surged(max_copies=2), bounds=(0, 2)),
        wake=BLANK.wake,
        can_roll=True,
    )
    roll = ic_of(out)
    bad = {
        **roll,
        "rolling_policy": {
            "RollingUpdatePolicy": {"WaitIntervalInSeconds": 120, "MaximumExecutionTimeoutInSeconds": 1200}
        },
    }
    with pytest.raises(ValueError, match="malformed"):
        render.validate([bad])
    render.validate([roll])

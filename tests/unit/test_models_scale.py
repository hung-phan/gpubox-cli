"""Spec F2 (2026-11-04): each [models.<name>] model may scale on its own. Its `scale` parses like the top-level key,
the render gives each IC its own bounds and the endpoint a ceiling for every model's max copies by GPUs, the ledger
keeps each slot's bounds, and stop, start, idle, status, down and the card read them. A model without `scale` keeps
the main model's (part D, unchanged). Pure: no AWS call."""

import dataclasses

import pytest

from gpubox import config, plan, state
from gpubox.card import view as card_view
from gpubox.card.view import ConsentView
from gpubox.config import AppConfig, TargetName
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.base import TargetPlan
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.sagemaker import apply, render
from gpubox.targets.sagemaker.idle import plan_idle
from gpubox.targets.sagemaker.lifecycle import plan_lifecycle
from gpubox.targets.sagemaker.models import models_fit, models_inputs
from gpubox.targets.sagemaker.status import with_models
from gpubox.targets.sagemaker.teardown import left_billing
from tests.unit.test_models_lifecycle import PRICE, _slots
from tests.unit.test_sagemaker_lifecycle import DEP, ctx
from tests.unit.test_several_models import TOML, load, planning, refused, three


def test_a_models_scale_is_a_preset_or_a_table_and_round_trips():
    both = TOML.replace('engine = "tei"', 'engine = "tei"\nscale = "warm"', 1).replace(
        "gpus = 1", 'gpus = 1\nscale = { preset = "auto", min = 1, max = 3 }', 1
    )
    refused(both, r"\[models.embed\] keeps a copy .* one idle state")  # the main model scales to zero
    cfg = load(both.replace('target = "sagemaker"', 'target = "sagemaker"\nidle = "off"', 1))
    embed, rerank = cfg.models
    assert (embed.preset, config.bounds(embed)) == ("warm", (1, 1))
    assert config.bounds(rerank) == (1, 3)
    assert config.bounds(cfg) == (1, 1)
    assert load(config.dump_app(cfg)) == cfg
    shorthand = load(TOML.replace("gpus = 1", "gpus = 1\nscale = { min = 0, max = 2 }", 1))  # min: auto
    assert shorthand.models[1].preset == "auto" and config.bounds(shorthand.models[1]) == (0, 2)
    assert shorthand.idle == "on"
    assert all(not m.preset for m in load().models)  # no `scale`: the main model's bounds


@pytest.mark.parametrize(
    ("scale", "match"),
    [
        ('"often"', "must be one of demo"),
        ('{ preset = "auto" }', "needs `scale.max`"),
        ("{ min = 3, max = 2 }", "above `scale.max`"),
        ("{ max = 9 }", "whole number from 1 to 4"),
        ('{ preset = "warm", target = 3 }', r"unknown keys .*target.* in scale"),
        ("1", "must be a table"),
    ],
)
def test_a_bad_models_scale_is_bad_config_and_names_its_table(scale, match):
    refused(TOML.replace('engine = "tei"', f'engine = "tei"\nscale = {scale}', 1), match)
    with pytest.raises(GpuboxError) as e:
        load(TOML.replace('engine = "tei"', f'engine = "tei"\nscale = {scale}', 1))
    assert "[models.embed]" in e.value.cause


def test_the_ceiling_covers_every_models_max_copies_by_gpus():
    assert render.models_nodes([(2, 2), (2, 1), (2, 1)], 8) == 2  # uniform: part D's max copies
    assert render.models_nodes([(1, 4), (4, 4)], 8) == 4  # one model's max copies
    assert render.models_nodes([(3, 4), (3, 4), (1, 2)], 8) == 4  # by GPUs: 26 of 8 a node
    assert render.models_nodes([(1, 1)], 0) == 1
    uniform = three(max_copies=2, surge=1)
    own = dataclasses.replace(
        uniform, models=(dataclasses.replace(uniform.models[0], min_copies=1, max_copies=4), uniform.models[1])
    )
    for inp, ceiling in ((uniform, 3), (own, 5)):  # main 2 GPUs x2, embed 1 x4, rerank 1 x2: 4 instances, + surge
        reqs = render.deploy_requests(inp)
        render.validate(reqs)
        variant = next(r for r in reqs if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]
        assert variant["ManagedInstanceScaling"]["MaxInstanceCount"] == ceiling
    reqs = render.deploy_requests(own)
    bounds = {
        r["name"]: (r["request"]["MinCapacity"], r["request"]["MaxCapacity"])
        for r in reqs
        if r["kind"] == "scalable-target" and not r.get("step")
    }
    assert bounds == {
        render.ResourceNames.of(DEP, s).resource_id: b for s, b in ((0, (0, 2)), (1, (1, 4)), (3, (0, 2)))
    }
    copies = {r["name"]: r["request"]["RuntimeConfig"]["CopyCount"] for r in reqs if r["kind"] == "inference-component"}
    assert copies == {
        render.ResourceNames.of(DEP, 0).ic: 1,
        render.ResourceNames.of(DEP, 1).ic: 1,
        render.ResourceNames.of(DEP, 3).ic: 1,
    }
    live = dataclasses.replace(own, instance_ceiling=6)  # a live ceiling above the need is kept, never lowered
    config = next(r for r in render.deploy_requests(live) if r["kind"] == "endpoint-config")["request"]
    assert config["ProductionVariants"][0]["ManagedInstanceScaling"]["MaxInstanceCount"] == 6


def test_the_fit_check_counts_each_models_own_min_copies():
    assert models_fit([4, 2], 8, ["a"], [1, 2]) is None
    assert models_fit([4, 2], 8, ["a"], [0, 0]) is None  # at least one copy each
    err = models_fit([4, 2], 8, ["a"], [1, 3])
    assert err is not None and "10 GPUs (the main model 4, a 3x2)" in err.cause


def test_a_model_with_its_own_scale_renders_its_bounds_and_records_them_in_the_plan(gpubox_home, tmp_path):
    ctx_, main, eng = planning(gpubox_home, tmp_path, "embeddings", "embeddings")
    own = dataclasses.replace(ctx_.app.models[0], preset="auto", scale_min=0, scale_max=3)
    ctx_ = dataclasses.replace(ctx_, app=dataclasses.replace(ctx_.app, models=(own, ctx_.app.models[1])))
    inp, docs = models_inputs(ctx_, main, eng, None, "us-east-1")
    assert [(x.min_copies, x.max_copies) for x in inp.models] == [(0, 3), (main.min_copies, main.max_copies)]
    assert (docs[0]["min_copies"], docs[0]["max_copies"]) == (0, 3) and "max_copies" not in docs[1]
    tight = dataclasses.replace(own, preset="auto", scale_min=4, scale_max=4)
    ctx_ = dataclasses.replace(ctx_, app=dataclasses.replace(ctx_.app, models=(tight, ctx_.app.models[1])))
    with pytest.raises(GpuboxError) as e:  # 1 + 4 + 1 copies of 1 GPU fit; 8 GPUs, so raise one: main_gpus
        models_inputs(
            ctx_,
            dataclasses.replace(main, ic=render.gpu_ic(main.instance_type, 4)),
            dataclasses.replace(eng, ic=render.gpu_ic(main.instance_type, 4)),
            None,
            "us-east-1",
        )
    assert e.value.code == "models-dont-fit"


def test_the_ledger_keeps_a_slots_own_bounds_apart_and_clears_them(gpubox_home):
    led = _slots(0, 1)
    apply.record_bounds(led, (0, 2), 0, own=False)
    apply.record_bounds(led, (1, 4), 1, own=True)
    st = led.replay()
    view = LedgerView(st)
    assert (view.bounds(), view.bounds(0), view.bounds(1)) == ((0, 2), (0, 2), (1, 4))
    apply.record_bounds(led, (0, 2), 1, own=False)  # its `scale` removed: the main model's again
    assert LedgerView(led.replay()).bounds(1) == (0, 2) and led.replay().settings["bounds:m1"] is None
    single = [r for r in Ledger(state.ledger_path(DEP)).replay().settings if r.startswith("bounds:m")]
    assert single == ["bounds:m1"]
    arming = apply.Arming.of({"deployment": DEP, "requests": [], "slot": 1, "models": [{"slot": 1, "max_copies": 4}]})
    assert (
        arming.own and not apply.Arming.of({"deployment": DEP, "requests": [], "slot": 1, "models": [{"slot": 1}]}).own
    )


def test_start_stop_idle_status_and_down_use_each_slots_own_bounds(gpubox_home):
    led = _slots(0, 1)
    led.append("setting", key="min_copies", value=0)
    led.append("setting", key="max_copies", value=1)
    led.append("setting", key="bounds:m1", value=[1, 3])
    state.atomic_write_json(
        state.plan_path(DEP),
        {
            "instance_type": "ml.p4d.24xlarge",
            "price_per_hour": PRICE,
            "models": [{"name": "embed", "slot": 1, "gpus": 1, "min_copies": 1, "max_copies": 3}],
        },
    )
    caps = {
        r["name"]: (r["request"]["MinCapacity"], r["request"].get("MaxCapacity"))
        for r in plan_lifecycle(ctx("start")).requests
        if r["kind"] == "scalable-target" and not r.get("step")
    }
    assert caps == {
        render.ResourceNames.of(DEP, 0).resource_id: (0, 1),
        render.ResourceNames.of(DEP, 1).resource_id: (1, 3),
    }
    held = dataclasses.replace(ctx("start"), app=dataclasses.replace(ctx("start").app, hold_s=900))
    assert plan_lifecycle(held).requests  # slot 0 is at 0: a hold has a copy to hold
    st = DeployedRecord(DEP).ledger()
    tp = plan_idle(ctx("idle"), on=False, facts=DeployedRecord(DEP).facts(), armed=True, st=st)
    assert [
        (r["request"]["MinCapacity"], r["request"]["MaxCapacity"])
        for r in tp.requests
        if r["kind"] == "scalable-target"
    ] == [(1, 1), (1, 3)]
    assert tp.models and tp.models[0]["max_copies"] == 3  # the card prices the model's own copies
    assert "min copies 1" in left_billing(st, PRICE)  # the model's floor keeps a copy up
    led.append("setting", key="bounds:m1", value=[2, 2])
    with pytest.raises(GpuboxError) as e:  # a fixed slot has no idle setting, and idle changes every slot
        plan_idle(ctx("idle"), on=True, facts=DeployedRecord(DEP).facts(), armed=True, st=DeployedRecord(DEP).ledger())
    assert e.value.code == "fixed-count"
    doc = {"state": "serving", "endpoint_status": "InService", "copies": {"current": 1, "desired": 1}}
    ic = {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 2, "DesiredCopyCount": 2}}
    rows = with_models(doc, {1: ic}, [{"name": "embed", "slot": 1}], bounds={1: (2, 2)})["models"]
    assert rows[1]["bounds"] == [2, 2] and "bounds" not in rows[0]
    assert "bounds" not in with_models(doc, {1: ic}, [{"name": "embed", "slot": 1}])["models"][1]


def test_a_warm_main_and_slot_refuse_a_hold(gpubox_home):
    led = _slots(0, 1)
    led.append("setting", key="min_copies", value=1)
    led.append("setting", key="bounds:m1", value=[1, 2])
    held = dataclasses.replace(ctx("start"), app=dataclasses.replace(ctx("start").app, hold_s=900))
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(held)
    assert e.value.code == "hold-on-warm"


def _ic(slot: int, gpus: int) -> dict:
    name = render.ResourceNames.of(DEP, slot).ic
    spec = {"ComputeResourceRequirements": {"NumberOfAcceleratorDevicesRequired": gpus}}
    return {
        "kind": "inference-component",
        "name": name,
        "action": "create",
        "api": "sagemaker:CreateInferenceComponent",
        "request": {"InferenceComponentName": name, "Specification": spec},
    }


def _target(slot: int, lo: int, hi: int) -> dict:
    rid = render.ResourceNames.of(DEP, slot).resource_id
    return {
        "kind": "scalable-target",
        "name": rid,
        "action": "create",
        "api": "application-autoscaling:RegisterScalableTarget",
        "request": {"ResourceId": rid, "MinCapacity": lo, "MaxCapacity": hi},
    }


def _card(models: list[dict], reqs: list[dict]) -> tuple[str, dict]:
    app = AppConfig(
        deployment=DEP,
        app="chat",
        model="org/m",
        revision="",
        template="",
        target=TargetName.SAGEMAKER,
        region="us-east-1",
        idle="off",
    )
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=reqs,
        instance_type="ml.p4d.24xlarge",
        price_per_hour={"usd": 32.0, "source": "list", "as_of": "x"},
        idle_tail="unknown",
        contract={"task": "chat", "engine": "vllm", "routes": []},
        models=models,
        warm_s=None,
    )
    doc = plan.build_plan(command="deploy", app=app, revision_sha="", tp=tp)
    return "\n".join(card_view.card_lines(doc, None)[0]), doc


def test_the_card_prints_each_models_bounds_and_prices_their_instances():
    embed = {
        "name": "embed",
        "slot": 1,
        "model": "org/e",
        "engine": "tei",
        "gpus": 4,
        "ic": "x",
        "smoke": {"method": "POST", "path": "/embed", "body": {}},
    }
    reqs = [_target(0, 1, 1), _ic(0, 4), _target(1, 0, 3), _ic(1, 4)]
    text, doc = _card([{**embed, "min_copies": 0, "max_copies": 3}], reqs)
    assert "  model:     main: vllm, 4 of 8 GPUs, 1 to 1 copies" in text
    assert "  model:     embed: tei, 4 of 8 GPUs, 0 to 3 copies" in text
    assert ConsentView({"plan": doc}, None).view["first"]["cost"]["instances"] == [
        1,
        3,
    ]  # main 1x4 + embed 3x4 GPUs: 2, but 3 copies
    plain, doc = _card([embed], [*reqs[:2], _ic(1, 4)])  # no own bounds: part D's lines and instances
    assert "  model:     embed: tei, 4 of 8 GPUs\n" in plain + "\n" and ConsentView({"plan": doc}, None).view["first"][
        "cost"
    ]["instances"] == [1, 1]
    from_doc, _ = _card([{**embed, "min_copies": 0, "max_copies": 2}], [_target(0, 1, 1), _ic(0, 4)])
    assert "embed: tei, 4 of 8 GPUs, 0 to 2 copies" in from_doc  # no slot target in the plan: its doc's bounds


def test_the_plan_text_prints_a_models_own_bounds():
    from gpubox.cli.lifecycle import _plan_lines

    app = AppConfig(
        deployment=DEP,
        app="chat",
        model="org/m",
        revision="",
        template="",
        target=TargetName.SAGEMAKER,
        region="us-east-1",
    )
    m = {
        "name": "embed",
        "slot": 1,
        "model": "org/e",
        "revision": "0" * 40,
        "engine": "tei",
        "gpus": 1,
        "ic": "x",
        "smoke": {"method": "POST", "path": "/embed", "body": {}},
        "min_copies": 0,
        "max_copies": 2,
    }
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=[],
        instance_type="ml.p4d.24xlarge",
        price_per_hour=PRICE,
        idle_tail="unknown",
        models=[m],
    )
    text = (
        "\n".join(_plan_lines(plan.public_view(plan.build_plan(command="deploy", app=app, revision_sha="", tp=tp))))
        + "\n"
    )
    assert "  model:    embed: org/e, tei, 1 of 8 GPUs, 0 to 2 copies" in text

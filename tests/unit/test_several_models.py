"""Part D (spec 2026-11-04): several engine models on one SageMaker endpoint, one inference component each in its
own slot. [models.<name>] parsing and dump, the slot names, the session policy's variant, the render, reconcile and
the plan's pure checks. Pure: no AWS call."""

import dataclasses
import fnmatch
import json

import pytest

from gpubox import config, instances
from gpubox.engines import images, planners
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import names_lint, render, session_policy
from gpubox.targets.sagemaker.models import mode_change, model_slots, models_fit, models_inputs
from tests.harness.helpers import live_of
from tests.unit.test_multi_gpu import P4D
from tests.unit.test_sagemaker_render import DEP, SHA, inputs

LONGEST = "a" * 24 + "-0a1b2c"
SIBLING = f"{DEP}-m1-d4e5f6"  # a valid ID that starts with DEP's slot name
TOML = f"""v = 3
deployment = "{DEP}"
app = "stack"
model = "org/chat"
revision = "{SHA}"
task = "chat"
target = "sagemaker"
instance_type = "{P4D}"

[models.embed]
model = "org/embed"
revision = "{SHA}"
task = "feature-extraction"
engine = "tei"

[models.rerank]
model = "org/rerank"
revision = "{SHA}"
task = "text-ranking"
gpus = 1
model_files = ["*.safetensors", "*.json"]

[models.rerank.engine_args]
max_batch_tokens = 8192
"""


def load(text: str = TOML) -> config.AppConfig:
    return config.load_app_bytes(text.encode(), config.Path("gpubox.toml"))


def refused(text: str, match: str) -> None:
    with pytest.raises(GpuboxError, match=match) as e:
        load(text)
    assert e.value.code == "bad-config"


def test_models_tables_parse_in_order_and_dump_round_trips():
    cfg = load()
    assert [m.name for m in cfg.models] == ["embed", "rerank"]
    embed, rerank = cfg.models
    assert (embed.model, embed.engine, embed.gpus, embed.task) == ("org/embed", "tei", None, "feature-extraction")
    assert (rerank.engine, rerank.gpus, rerank.engine_args) == ("", 1, {"max_batch_tokens": 8192})
    assert rerank.model_files == ("*.safetensors", "*.json")
    assert load(config.dump_app(cfg)) == cfg
    assert "[models.embed]" in config.dump_app(cfg)
    assert "models" not in config.dump_app(dataclasses.replace(cfg, models=()))


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ('target = "sagemaker"', 'target = "eks"', "only to target sagemaker"),
        (f'instance_type = "{P4D}"\n', "", "needs `instance_type`"),
        ("[models.embed]", "[models.Embed]", "lowercase letters"),
        ('engine = "tei"', 'engine = "ray"', "must be one of vllm, tei, sglang"),
        ('task = "feature-extraction"', 'task = "feature-extraction"\nport = 1', "unknown keys"),
        ('model = "org/embed"', 'model = "org/rerank"', "served already"),
        ('model = "org/embed"', 'model = "org/chat"', "served already"),
        ('model = "org/embed"', 'model = "not a repo"', "not a Hugging Face model ID"),
        (f'revision = "{SHA}"\ntask = "feature-extraction"', 'task = "feature-extraction"', "needs `revision`"),
    ],
)
def test_each_refusal_is_bad_config(old, new, match):
    assert old in TOML
    refused(TOML.replace(old, new, 1), match)


def test_more_than_three_tables_and_a_non_table_are_refused():
    four = TOML + "".join(f'\n[models.m{i}]\nmodel = "org/x{i}"\nrevision = "{SHA}"\ntask = "chat"\n' for i in range(2))
    refused(four, "1 to 3")
    refused(TOML.split("[models.embed]", maxsplit=1)[0] + "models = 1\n", "1 to 3")
    refused(TOML.split("[models.embed]", maxsplit=1)[0] + "[models]\nembed = 1\n", "must be a table")


def test_models_need_v3_and_are_for_deployments_only():
    refused(TOML.replace("v = 3", "v = 2", 1), "need v = 3")
    training = TOML.replace('target = "sagemaker"', 'target = "sagemaker-training"').replace('task = "chat"\n', "", 1)
    refused(training, "`models` is for deployments")


def test_slot_names_fit_and_a_single_model_keeps_its_names():
    assert render.ResourceNames.of(DEP) == render.ResourceNames.of(DEP, None)
    n = render.ResourceNames.of(LONGEST, 3)
    assert n.endpoint == f"gpubox-{LONGEST}-m0" and n.ic == f"gpubox-{LONGEST}-m3"
    assert len(n.ic) <= 41 and len(n.warm_until_2) <= 63
    assert n.log_groups == (
        f"/aws/sagemaker/Endpoints/gpubox-{LONGEST}-m0",
        f"/aws/sagemaker/InferenceComponents/gpubox-{LONGEST}-m3",
    )
    assert render.slot_of(DEP, f"inference-component/gpubox-{DEP}-m2") == 2
    assert render.slot_of(DEP, f"gpubox-{DEP}-m1-tt") == 1
    assert render.slot_of(DEP, f"gpubox-{DEP}-m1x") is None and render.slot_of(DEP, f"gpubox-{DEP}") is None
    made = {("inference-component", f"gpubox-{DEP}-m2"), ("inference-component", f"gpubox-{DEP}-m0")}
    assert render.live_slots(DEP, made) == [0, 2]
    assert render.live_slots(DEP, {("inference-component", f"gpubox-{DEP}")}) == [None]
    assert render.live_slots(DEP, {("endpoint", f"gpubox-{DEP}-m0")}) == [0]  # failed before its first IC
    assert render.live_slots(DEP, {("endpoint", f"gpubox-{DEP}")}) == [None]


def test_a_multi_model_down_passes_the_names_lint_and_a_near_name_is_refused():
    own = sorted(kn for kn in render.own_names(DEP, 1) if kn[0] != "endpoint")
    reqs = [render.delete_request(k, n) for k, n in own]
    names_lint.check(reqs, DEP, account="123456789012", region="us-east-1")
    for bad in (f"gpubox-{DEP}-m1x", f"gpubox-{DEP}-m4"):
        with pytest.raises(GpuboxError, match=r"isn't exactly"):
            names_lint.check(
                [render.delete_request("inference-component", bad)], DEP, account="1" * 12, region="us-east-1"
            )


@pytest.mark.parametrize("region", instances.shipped())
def test_the_models_policy_fits_the_longest_id_in_every_region_and_names_only_this_deployment(region):
    args = {"bucket": f"gpubox-123456789012-{region}", "account": "123456789012", "region": region}
    typ, runs = max(instances.load(), key=len), f"runs/{LONGEST}/{'j' * 47}/output/model/"
    kws: list[dict] = [{}, {"runs": runs}]
    for kw in kws:
        single = session_policy.build(LONGEST, **args, instance_type=typ, **kw)
        multi = session_policy.build(LONGEST, **args, instance_type=typ, models=True, **kw)
        assert len(multi) == len(single) + 15 and len(multi) < session_policy.MAX_CHARS
    first = json.loads(session_policy.build(DEP, **args, models=True))["Statement"][0]["Resource"]
    sm, logs = f"arn:aws:sagemaker:{region}:123456789012", f"arn:aws:logs:{region}:123456789012:log-group:"
    alarm = f"arn:aws:cloudwatch:{region}:123456789012:alarm:"
    for s in range(render.SLOTS):
        n = render.ResourceNames.of(DEP, s)
        for arn in (
            f"{sm}:endpoint/{n.endpoint}",
            f"{sm}:inference-component/{n.ic}",
            f"{alarm}{n.alarm}",
            f"{alarm}{n.idle_alarm}",
            *(f"{logs}{g}" for g in n.log_groups),
        ):
            assert any(fnmatch.fnmatchcase(arn, p) for p in first), arn
    for s in (None, 1):
        n = render.ResourceNames.of(SIBLING, s)
        for arn in (
            f"{sm}:endpoint/{n.endpoint}",
            f"{sm}:inference-component/{n.ic}",
            f"{alarm}{n.alarm}",
            *(f"{logs}{g}:*" for g in n.log_groups),
        ):
            assert not [p for p in first if fnmatch.fnmatchcase(arn, p)], arn


def three(**kw):
    vllm, tei = images.for_instance(P4D, "vllm"), images.for_instance(P4D, "tei")
    main = inputs(
        instance_type=P4D,
        engine=vllm,
        ic=render.gpu_ic(P4D, 2),
        bundle_sha256=None,
        bundle_files=(),
        model="org/chat",
        isolated=True,
        slot=0,
        **kw,
    )
    extras = tuple(
        dataclasses.replace(main, model=f"org/{name}", engine=tei, ic=render.gpu_ic(P4D, 1), slot=slot)
        for name, slot in (("embed", 1), ("rerank", 3))
    )
    return dataclasses.replace(main, models=extras)


def test_a_three_model_render_has_one_endpoint_and_an_ic_block_each():
    reqs = render.deploy_requests(three(max_copies=2, surge=1, wake="traffic", min_copies=0))
    render.validate(reqs)
    render.lint(reqs)
    kinds = [r["kind"] for r in reqs]
    assert kinds.count("model") == 3 and kinds.count("endpoint-config") == kinds.count("endpoint") == 1
    assert kinds.count("weights") == 3 and kinds.index("endpoint") < kinds.index("inference-component")
    assert kinds[:6] == ["weights"] * 3 + ["model"] * 3
    ics = [r for r in reqs if r["kind"] == "inference-component"]
    assert [r["name"] for r in ics] == [f"gpubox-{DEP}-m{s}" for s in (0, 1, 3)]
    assert {r["request"]["EndpointName"] for r in ics} == {f"gpubox-{DEP}-m0"}
    assert [r["request"]["Specification"]["ModelName"] for r in ics] == [
        r["name"] for r in reqs if r["kind"] == "model"
    ]
    for r in ics:  # uniform copies, never packed: the models share each instance
        assert (
            r["request"]["RuntimeConfig"]["CopyCount"] == 1 and "SchedulingConfig" not in r["request"]["Specification"]
        )
    variant = next(r for r in reqs if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]
    assert variant["ManagedInstanceScaling"]["MaxInstanceCount"] == 3  # max copies plus the surge
    assert render.is_multi(reqs, DEP) and not render.is_multi(render.deploy_requests(inputs()), DEP)
    for s in (0, 1, 3):  # each slot's view: its own Model, the shared config and endpoint, its block
        sub = render.slot_requests(reqs, DEP, s)
        assert [r["kind"] for r in sub].count("model") == 1
        assert all(render.slot_of(DEP, r["name"]) == s for r in sub if r["kind"] in render.SLOT_KINDS)


def test_slot_plans_carry_each_models_smoke_and_contract():
    reqs = render.deploy_requests(three())
    plan = {
        "deployment": DEP,
        "requests": reqs,
        "smoke": "main",
        "contract": "c0",
        "models": [{"slot": 3, "smoke": "s3", "contract": "c3"}, {"slot": 1, "smoke": "s1", "contract": "c1"}],
    }
    assert render.plan_slots(plan) == [0, 1, 3] and render.plan_slots({"models": []}) == [None]
    zero, one = render.slot_plan(plan, 0), render.slot_plan(plan, 1)
    assert (zero["smoke"], zero["slot"], one["smoke"], one["contract"]) == ("main", 0, "s1", "c1")
    assert render.is_multi(one["requests"], DEP)


def lives_of(reqs, slots, **kw):
    return {s: live_of(render.slot_requests(reqs, DEP, s), **kw) for s in slots}


def test_reconcile_keeps_whats_there_and_recreates_only_the_changed_ic():
    inp = three()
    reqs = render.deploy_requests(inp)
    lives = lives_of(reqs, (0, 1, 3))
    same = render.reconcile_models(reqs, lives, dep=DEP, wake="start")
    assert {r["action"] for r in same if not r.get("step")} == {"none"}
    new = dataclasses.replace(inp.models[0], revision="0" * 40)
    changed = render.reconcile_models(
        render.deploy_requests(dataclasses.replace(inp, models=(new, inp.models[1]))), lives, dep=DEP, wake="start"
    )
    deleted = [r["name"] for r in changed if r["action"] == "delete"]
    assert f"gpubox-{DEP}-m1" in deleted and not [n for n in deleted if render.slot_of(DEP, n) in {0, 3}]
    created = [r for r in changed if r["action"] == "create" and r["kind"] == "inference-component"]
    assert [r["name"] for r in created] == [f"gpubox-{DEP}-m1"]
    render.validate(changed)


def test_at_0_copies_an_unchanged_slot_is_left_idle_and_only_a_deploy_with_no_change_is_refused():
    inp = three()
    reqs = render.deploy_requests(inp)
    lives = lives_of(reqs, (0, 1, 3), copies=(0, 0))
    with pytest.raises(GpuboxError) as e:  # nothing changes anywhere: single-model mode's refusal
        render.reconcile_models(reqs, lives, dep=DEP, wake="start")
    assert e.value.code == "scaled-to-zero"
    new = dataclasses.replace(inp.models[0], revision="0" * 40)
    for models in ((new, inp.models[1]), inp.models[:1]):  # another model changed, or one removed
        out = render.reconcile_models(
            render.deploy_requests(dataclasses.replace(inp, models=models)), lives, dep=DEP, wake="start"
        )
        idle = {render.slot_of(DEP, r["name"]) for r in out if r.get("idle")}
        assert idle == ({0, 3} if len(models) == 2 else {0, 1}), models
        assert all(
            r["action"] == "none" and not r.get("step")
            for r in out
            if r["kind"] in render.SLOT_KINDS and render.slot_of(DEP, r["name"]) in idle
        )
        assert any(r["kind"] == "weights" and r["action"] == "create" for r in out) == (len(models) == 2)
        render.validate(out)


def test_a_removed_model_s_block_is_deleted_and_an_endpoint_change_is_refused():
    inp = three()
    reqs = render.deploy_requests(inp)
    lives = lives_of(reqs, (0, 1, 3))
    fewer = render.deploy_requests(dataclasses.replace(inp, models=inp.models[:1]))
    out = render.reconcile_models(fewer, lives, dep=DEP, wake="start")
    gone = [r for r in out if r["action"] == "delete"]
    assert gone and {render.slot_of(DEP, r["name"]) for r in gone} == {3}
    assert gone[-1]["kind"] == "inference-component"  # the IC after its scaling
    lives[3].ic_status = None
    lives[3].scaling = set()
    assert not [r for r in render.reconcile_models(fewer, lives, dep=DEP, wake="start") if r["action"] == "delete"]
    lives[0].endpoint_config = "gpubox-other-config"
    with pytest.raises(GpuboxError) as e:
        render.reconcile_models(reqs, lives, dep=DEP, wake="start")
    assert e.value.code == "models-endpoint-change"


def test_slots_are_kept_by_name_and_new_ones_take_the_lowest_free():
    deployed = [{"name": "embed", "slot": 2}, {"name": "gone", "slot": 1}]
    assert model_slots(["rerank", "embed", "asr"], deployed) == {"rerank": 1, "embed": 2, "asr": 3}
    assert model_slots(["a"], [{"name": "a", "slot": 9}]) == {"a": 1}


def test_the_fit_check_sums_every_copy_s_gpus():
    assert models_fit([4, 2, 2], 8, ["a", "b"]) is None
    err = models_fit([8, 1], 8, ["embed"])
    assert err is not None and err.code == "models-dont-fit" and "the main model 8, embed 1" in err.cause


def test_a_live_endpoint_in_the_other_mode_is_refused():
    single, multi = render.ResourceNames.of(DEP).endpoint, render.ResourceNames.of(DEP, 0).endpoint
    assert mode_change(DEP, {("endpoint", single)}, multi=False) is None
    assert mode_change(DEP, {("endpoint", multi)}, multi=True) is None
    for made, now in (({("endpoint", single)}, True), ({("endpoint", multi)}, False)):
        err = mode_change(DEP, made, now)
        assert err is not None and err.code == "models-mode-change" and "gpubox down" in err.fix


def planning(gpubox_home, tmp_path, *extra_tasks, instance=P4D, main_gpus=1):
    """models_inputs' inputs, as plan_deploy has them after its walk: a TEI main model and one extra per task. The
    region's images are in the lock's checked regions, so images.served reads nothing."""
    from gpubox import state
    from gpubox.config import ModelSpec, UserConfig
    from gpubox.contracts.select import Selection
    from gpubox.detect import Detection
    from gpubox.targets.base import PlanContext
    from tests.unit.test_plan_engine_lines import cfg
    from tests.unit.test_select import encoder, meta

    models = tuple(ModelSpec(f"m{i}", f"org/x{i}", SHA, t) for i, t in enumerate(extra_tasks))
    app = cfg(task="embeddings", instance_type=instance, models=models)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    accel = "gpu" if instances.load()[instance].gpu else "cpu"
    sel = Selection("embeddings", "tei", accel, "why", "tag", pooling="cls")
    eng = planners.engine_render(sel, app, encoder(), instance=instance, weights_bytes=100_000_000)
    if accel == "gpu":
        eng = dataclasses.replace(eng, ic=render.gpu_ic(instance, main_gpus))
    found = Detection(dataclasses.replace(meta("feature-extraction"), sha=SHA), "embeddings", accel, encoder())
    ctx = PlanContext(
        "deploy", app, UserConfig(), "us-east-1", found, app_dir=tmp_path, model_reads=tuple(found for _ in models)
    )
    main = inputs(instance_type=instance, engine=eng.engine, ic=eng.ic, bundle_sha256=None, isolated=True)
    return ctx, main, eng


def test_each_extra_model_renders_as_its_own_engine_copy_in_its_slot(gpubox_home, tmp_path):
    ctx, main, eng = planning(gpubox_home, tmp_path, "embeddings", "embeddings")
    inp, docs = models_inputs(ctx, main, eng, None, "us-east-1")
    assert inp.slot == 0 and [x.slot for x in inp.models] == [1, 2]
    assert [d["ic"] for d in docs] == [f"gpubox-{DEP}-m1", f"gpubox-{DEP}-m2"]
    assert {d["engine"] for d in docs} == {eng.engine.key} and [d["gpus"] for d in docs] == [1, 1]
    assert all(d["smoke"]["body_base64"] and d["contract"]["engine"] == "tei" for d in docs)
    assert [x.model for x in inp.models] == ["org/x0", "org/x1"] and not inp.models[0].user_env
    reqs = render.deploy_requests(inp)
    render.validate(reqs)
    assert [r["kind"] for r in reqs].count("inference-component") == 3
    # the main model's own [weights], trust_remote_code and rerank_template are its own: an extra takes none of them.
    # rerank_template: without that, a slot's own prepare refused the main model's template ("plan serves this
    # <slot task> model on <slot engine>"), because a slot is never the Ray rerank app that reads it.
    own = dataclasses.replace(
        ctx.app,
        weights={"x": config.WeightsConfig("org/w", SHA)},
        trust_remote_code=True,
        rerank_template="query: {query}\n\npassage: {text}",
    )
    assert models_inputs(dataclasses.replace(ctx, app=own), main, eng, None, "us-east-1")[1] == docs
    # audit 2026-11-17: nor the main model's own weights source. Every [models] repo is a Hub read, so an extra that
    # inherited it staged from the main's prefix with its own Hub oids, and the apply refused every file.
    source = {"Source": "s3://a-bucket/main/", "SourceFiles": 2, "SourceKeys": ["config.json"]}
    sourced, _ = models_inputs(ctx, dataclasses.replace(main, weights_source=source), eng, None, "us-east-1")
    assert sourced.weights_source == source and [x.weights_source for x in sourced.models] == [{}, {}]
    weights = [r["request"] for r in render.deploy_requests(sourced) if r["kind"] == "weights"]
    extras = {x.model for x in sourced.models}
    assert [w["Repo"] for w in weights if w.get("Repo") in extras and "Source" in w] == []
    assert [w for w in weights if w.get("Repo") == main.model and w.get("Source")]  # the main's own still carries it


def test_the_plan_refuses_what_one_endpoint_cant_serve(gpubox_home, tmp_path):
    for args, kw, code in (
        (("embeddings",), {"main_gpus": 8}, "models-dont-fit"),
        (("embeddings",), {"instance": "ml.c6i.xlarge"}, "models-need-gpu"),
        (("custom",), {}, "models-need-engine"),
    ):
        ctx, main, eng = planning(gpubox_home, tmp_path, *args, **kw)
        with pytest.raises(GpuboxError) as e:
            models_inputs(ctx, main, eng, None, "us-east-1")
        assert e.value.code == code, (args, kw)
    ctx, main, eng = planning(gpubox_home, tmp_path, "embeddings")
    with pytest.raises(GpuboxError) as e:
        models_inputs(ctx, main, dataclasses.replace(eng, isolated=False), None, "us-east-1")
    assert e.value.code == "models-isolation-mismatch"

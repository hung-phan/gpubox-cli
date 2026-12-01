"""Plan's instance walk (instance_walk.InstanceWalk.pick; research 2026-10-22-instance-types section 5, steps 2-9): the engine and the fit
before any quota read, quotas read lazily by rank position up to the pick and its next 2, and the stack's split.
Made-up rows and a plain quota function stand in for the catalog and Service Quotas: the function is the walk's own
seam."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from gpubox import engines, instances
from gpubox.card.lines import EngineCard
from gpubox.contracts import catalog, sizing
from gpubox.contracts.select import Selection
from gpubox.detect.configs import RepoFiles
from gpubox.engines.planners import VllmPlanner, engine_render
from gpubox.errors import GpuboxError
from gpubox.instances import Instance
from gpubox.plan import HASHED
from gpubox.targets.prepare import DeployPrepared
from gpubox.targets.sagemaker import preflight
from gpubox.targets.sagemaker.instance_walk import (
    ALT_READS,
    PICK_READS,
    InstanceWalk,
    admin_step,
    check_fit,
    engine_error,
    gpu_float32,
    recommended_rows,
    recommender_types,
    row_quotas,
    usable,
)
from gpubox.targets.sagemaker.plan_warnings import not_enabled_warning, plan_warnings
from gpubox.targets.sagemaker.target import fit_error, walk_prefer
from tests.harness.helpers import DENSE_8B, MOE_FP8, cheapest_fits, fit_fix_types, fixture
from tests.unit.test_multi_gpu import CHAT, LARGE, cfg as llm_cfg, files as llm_files
from tests.unit.test_plan_engine_lines import cfg
from tests.unit.test_recommend_plan import meta, planned
from tests.unit.test_sagemaker_preflight import stack
from tests.unit.test_sagemaker_target_paths import HERO
from tests.unit.test_select import LLM, encoder, meta as hub_meta, repo

# (type, GPU memory in GB, compute capability, $/h), cheapest first: "old" is a g4dn-like row (CC 7.5)
ROWS = [
    ("ml.old.xlarge", 16, "7.5", 0.7),
    ("ml.a.xlarge", 24, "8.9", 1.0),
    ("ml.b.xlarge", 24, "8.6", 1.2),
    ("ml.c.xlarge", 48, "8.9", 1.5),
    ("ml.d.xlarge", 48, "8.9", 2.0),
    ("ml.e.xlarge", 80, "9.0", 3.0),
    ("ml.f.xlarge", 80, "9.0", 4.0),
    ("ml.g.xlarge", 80, "9.0", 5.0),
    ("ml.h.xlarge", 80, "9.0", 6.0),
]
CATALOG = {
    t: Instance(t, "amd64", 8, 32, {"count": 1, "model": "X", "memory_gb": gb, "compute_capability": cc}, f"L-{i:08X}")
    for i, (t, gb, cc, _) in enumerate(ROWS)
}
RATES = {t: usd for t, *_, usd in ROWS}
GB = {t: gb for t, gb, *_ in ROWS}
TYPES = list(RATES)
ALL = dict.fromkeys(TYPES, 4)  # 4 free instances of every type


def quota_fn(free: dict[str, int], reads: list[str]):
    """The plain quota function: `free` instances of each type (AWS's default 0 otherwise), each read recorded."""

    def quota_of(t: str) -> dict:
        reads.append(t)
        return preflight.quota_check(t, "us-east-1", free.get(t, 0), 0, code=CATALOG[t].quota_code)

    return quota_of


def fits(gb: int):
    """A fit_error for weights that need `gb` of one GPU."""
    return lambda t: (
        None if GB[t] >= gb else GpuboxError("preflight", "model-too-large", f"{t} holds less than {gb} GB")
    )


def run(free=ALL, *, reads=None, need=1, allowed=None, catalog=CATALOG, rates=RATES, deployed=None, **kw):
    reads = [] if reads is None else reads
    s = stack() if allowed is None else stack(AllowedInstanceTypes=", ".join(allowed))
    w = InstanceWalk(TYPES, region="us-east-1", fit_check=fits(need), catalog=catalog, rates=rates, **kw).pick(
        stack=s, quota_of=quota_fn(free, reads), deployed=deployed
    )
    return w, reads


def test_a_too_big_model_skips_the_small_types_with_quota_and_lands_on_the_cheapest_that_fits():
    w, reads = run(need=40)
    assert w.instance == "ml.c.xlarge" and reads[0] == "ml.c.xlarge"  # a and b have quota: never read, never picked
    assert w.alternatives == ["ml.d.xlarge", "ml.e.xlarge"] and w.ranked[0] == "ml.c.xlarge"
    with pytest.raises(GpuboxError) as e:  # no type holds it: the cheapest one plan may pick says why
        run(need=100)
    assert e.value.code == "model-too-large" and "ml.a.xlarge" in e.value.cause


def test_quota_reads_stop_at_the_pick_plus_2():
    w, reads = run(dict.fromkeys(("ml.c.xlarge", "ml.d.xlarge", "ml.e.xlarge", "ml.f.xlarge"), 4))
    assert reads == ["ml.a.xlarge", "ml.b.xlarge", "ml.c.xlarge", "ml.d.xlarge", "ml.e.xlarge"]
    assert (w.instance, w.alternatives) == ("ml.c.xlarge", ["ml.d.xlarge", "ml.e.xlarge"])
    reads = []
    with pytest.raises(GpuboxError) as e:  # a new account, every type at AWS's default 0: each read once, refused
        run({}, reads=reads)
    assert reads == TYPES[1:] and e.value.code == "quota" and "cheapest" not in e.value.fix  # under PICK_READS
    codes = [CATALOG[t].quota_code for t in ("ml.a.xlarge", "ml.b.xlarge", "ml.c.xlarge")]
    assert e.value.cause.index(codes[0]) < e.value.cause.index(codes[1]) < e.value.cause.index(codes[2])
    assert CATALOG["ml.d.xlarge"].quota_code not in e.value.cause  # the 3 cheapest, the cheapest first


def test_the_pick_search_reads_far_down_the_rank_and_the_alternatives_4_past_it():
    """Decision B: plan considers every type the stack and quotas allow, so an account whose only quota is on its 20th
    cheapest type is served; the search stops at PICK_READS types, the alternatives at ALT_READS past the pick."""
    many = [f"ml.t{i:02d}.xlarge" for i in range(30)]
    catalog = {
        t: Instance(t, "amd64", 8, 32, {"count": 1, "memory_gb": 80, "compute_capability": "9.0"}, f"L-{i:08X}")
        for i, t in enumerate(many)
    }
    rates = {t: 1.0 + i for i, t in enumerate(many)}

    def go(free: dict[str, int], reads: list[str] | None = None):
        reads = [] if reads is None else reads

        def quota_of(t: str) -> dict:
            reads.append(t)
            return preflight.quota_check(t, "us-east-1", free.get(t, 0), 0, code=catalog[t].quota_code)

        w = InstanceWalk(many, region="us-east-1", catalog=catalog, rates=rates).pick(stack=stack(), quota_of=quota_of)
        return w, reads

    w, reads = go(dict.fromkeys([many[19], many[22], many[23], many[24]], 4))
    assert (w.instance, w.alternatives) == (many[19], [many[22], many[23]]) and reads == many[:24]
    w, reads = go(dict.fromkeys([many[19], many[24]], 4))  # nothing with quota in the 4 past it
    assert (w.alternatives, reads) == ([], many[: 20 + ALT_READS])
    reads = []
    with pytest.raises(GpuboxError) as e:  # every one at 0: PICK_READS reads, then refused, the cheapest first
        go({}, reads)
    assert (
        reads == many[:PICK_READS]
        and e.value.code == "quota"
        and e.value.cause.index("L-00000000") < e.value.cause.index("L-00000001")
    )
    assert f"read only the best-ranked types' quotas ({PICK_READS} of" in e.value.fix


def test_a_blocked_better_type_is_the_one_recommended_not_enabled_row():
    w, reads = run(allowed=["ml.b.xlarge", "ml.c.xlarge", "ml.d.xlarge"])
    assert (w.instance, w.not_enabled, w.alternatives) == ("ml.b.xlarge", "ml.a.xlarge", ["ml.c.xlarge", "ml.d.xlarge"])
    assert "ml.a.xlarge" not in reads + w.ranked  # never read, never deployed
    assert run(allowed=["ml.a.xlarge", "ml.b.xlarge"])[0].not_enabled is None  # the blocked ones rank below the pick
    reads = []
    with pytest.raises(GpuboxError) as e:  # every one blocked: refused before any read, naming the 3 best
        run(allowed=["ml.c6i.xlarge"], reads=reads)
    assert e.value.code == "instance-not-allowed" and reads == []
    assert "ml.a.xlarge, ml.b.xlarge, ml.c.xlarge out of" in e.value.cause and "ml.d.xlarge" not in e.value.cause
    row = not_enabled_warning("ml.c6i.xlarge", "ml.g6.xlarge", "us-east-1")
    assert row["code"] == "instance-not-enabled" and row["recommended_not_enabled"]["quota_code"] == "L-28FF72CA"
    assert row["message"].startswith("Recommended, not enabled: ml.c6i.xlarge ($0.204/h, quota: L-28FF72CA): ")
    assert row["message"].endswith(admin_step(["ml.c6i.xlarge"]))
    assert "it holds the model and costs $0.92/h less than ml.g6.xlarge," in row["message"]  # trial 3: how much
    same = not_enabled_warning("ml.g6.xlarge", "ml.g6.xlarge", "us-east-1")["message"]
    assert "costs the same as ml.g6.xlarge" in same
    assert "this stack leaves it out" in row["message"]  # an exact-names stack's default was narrow itself
    patterns = replace(stack(AllowedInstanceTypes="ml.g6.*"), version="0.14.0-draft")
    narrowed = not_enabled_warning("ml.c6i.xlarge", "ml.g6.xlarge", "us-east-1", stack=patterns)["message"]
    assert narrowed.endswith("(an admin narrowed this stack's AllowedInstanceTypes from the default, every type)")


def test_the_cheapest_better_type_that_lacks_quota_is_a_recommended_not_enabled_row():
    """Final review I2: quota only far up the rank (ml.g5.12xlarge's, in the review's probe): the walk climbs to it,
    and the cheapest type it read below that fits but has no quota is shown with its code and request URL, never
    deployed."""
    w, reads = run({"ml.e.xlarge": 4})
    assert (w.instance, w.no_quota) == ("ml.e.xlarge", "ml.a.xlarge") and reads[:4] == TYPES[1:5]
    assert run()[0].no_quota is None and run({"ml.a.xlarge": 4})[0].no_quota is None  # the cheapest has quota
    check = preflight.quota_check("ml.g6.xlarge", "us-east-1", 0, 0)
    row = not_enabled_warning("ml.g6.xlarge", "ml.g5.12xlarge", "us-east-1", check)
    code = instances.load()["ml.g6.xlarge"].quota_code
    assert row["code"] == "instance-not-enabled" and row["recommended_not_enabled"]["quota_code"] == code
    assert row["message"].startswith(f"Recommended, not enabled: ml.g6.xlarge ($1.1267/h, quota: {code}): ")
    assert row["message"].endswith(f"raises {code} to at least 1 (approval can take days): {check['request_url']}")


def test_the_deployed_type_wins_and_a_cheaper_new_one_is_only_an_alternative():
    w, reads = run(deployed="ml.d.xlarge")
    assert (w.instance, reads[0], w.alternatives) == ("ml.d.xlarge", "ml.d.xlarge", ["ml.a.xlarge", "ml.b.xlarge"])
    assert run({**ALL, "ml.d.xlarge": 0}, deployed="ml.d.xlarge")[0].instance == "ml.a.xlarge"  # no quota left for it
    assert run(deployed="ml.old.xlarge")[0].instance == "ml.a.xlarge"  # not a candidate: no effect


def test_a_g4dn_like_row_is_skipped_unless_named():
    w, reads = run()
    assert w.instance == "ml.a.xlarge" and "ml.old.xlarge" not in reads + w.ranked  # the cheapest, at CC 7.5
    w, reads = run(explicit="ml.old.xlarge")
    assert (w.instance, reads[0]) == ("ml.old.xlarge", "ml.old.xlarge")
    with pytest.raises(GpuboxError) as e:  # nothing else: refused, with the fix that names it
        InstanceWalk(["ml.old.xlarge"], region="us-east-1", catalog=CATALOG, rates=RATES).pick(
            stack=stack(), quota_of=quota_fn(ALL, [])
        )
    assert e.value.code == "instance-not-allowed" and "compute capability 7.5" in e.value.cause
    assert "to ml.old.xlarge" in e.value.fix


def test_the_same_inputs_read_the_same_quotas_so_plan_and_approve_render_alike():
    free = {"ml.c.xlarge": 4, "ml.e.xlarge": 4, "ml.f.xlarge": 4}
    plan, plan_reads = run(free, allowed=TYPES[2:])  # a (and old) blocked
    assert run(free, allowed=TYPES[2:]) == (plan, plan_reads)
    # approve's re-render pins the planned type (targets.rerender): the same pick, alternatives, row and quota set
    pinned, pinned_reads = run(free, allowed=TYPES[2:], explicit=plan.instance)
    assert (pinned.instance, pinned.alternatives, pinned.not_enabled, pinned.no_quota, pinned.ranked) == (
        plan.instance,
        plan.alternatives,
        plan.not_enabled,
        "ml.b.xlarge",
        plan.ranked,
    )
    assert set(pinned_reads) == set(plan_reads) and pinned.checks == plan.checks
    # a redeploy whose deployed type, ranked last, has no quota left: both renders read it first, and alike (review)
    plan, plan_reads = run(free, deployed="ml.h.xlarge")
    pinned, pinned_reads = run(free, deployed="ml.h.xlarge", explicit=plan.instance)
    assert plan_reads[0] == pinned_reads[0] == "ml.h.xlarge" and set(pinned_reads) == set(plan_reads)
    assert (
        (plan.instance, plan.alternatives)
        == (pinned.instance, pinned.alternatives)
        == ("ml.c.xlarge", ["ml.e.xlarge", "ml.f.xlarge"])
    )
    # two types at the same $/h: the rank never depends on which one is named (re-review I-A)
    tie, free = {**RATES, "ml.b.xlarge": RATES["ml.c.xlarge"]}, dict.fromkeys(["ml.c.xlarge", "ml.g.xlarge"], 4)
    for allowed, alternatives, not_enabled in (
        (None, ["ml.g.xlarge"], None),
        ([t for t in TYPES if t != "ml.b.xlarge"], ["ml.g.xlarge"], "ml.b.xlarge"),
    ):
        plan, plan_reads = run(free, rates=tie, allowed=allowed)
        pinned, pinned_reads = run(free, rates=tie, allowed=allowed, explicit=plan.instance)
        assert set(pinned_reads) == set(plan_reads) and pinned.ranked == plan.ranked
        assert (plan.instance, plan.alternatives, plan.not_enabled) == ("ml.c.xlarge", alternatives, not_enabled)
        assert (pinned.instance, pinned.alternatives, pinned.not_enabled) == ("ml.c.xlarge", alternatives, not_enabled)


def test_a_named_type_never_falls_back_and_is_refused_with_its_own_problem():
    with pytest.raises(GpuboxError) as e:
        run({"ml.a.xlarge": 4}, explicit="ml.c.xlarge")
    assert e.value.code == "quota" and CATALOG["ml.c.xlarge"].quota_code in e.value.cause
    assert CATALOG["ml.a.xlarge"].quota_code not in e.value.cause
    with pytest.raises(GpuboxError) as e:
        run(need=40, explicit="ml.a.xlarge")
    assert e.value.code == "model-too-large" and "ml.a.xlarge" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        run(explicit="ml.a.xlarge", allowed=["ml.b.xlarge"])
    assert e.value.code == "instance-not-allowed" and "leaves ml.a.xlarge out" in e.value.cause


def test_a_failed_read_leaves_an_alternative_out_and_fails_a_pick():
    def flaky(t: str) -> dict:
        if t == "ml.b.xlarge":
            raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow"}}, "GetServiceQuota")
        return quota_fn(ALL, [])(t)

    w = InstanceWalk(TYPES, region="us-east-1", catalog=CATALOG, rates=RATES).pick(stack=stack(), quota_of=flaky)
    assert (w.instance, w.alternatives) == ("ml.a.xlarge", ["ml.c.xlarge", "ml.d.xlarge"])
    with pytest.raises(ClientError):  # plan_deploy's reads() makes it preflight with the AWS code
        InstanceWalk(TYPES, region="us-east-1", catalog=CATALOG, rates=RATES, explicit="ml.b.xlarge").pick(
            stack=stack(), quota_of=flaky
        )
    # a named plan: another type's failed read (the search's, the deployed one's) is advice, never its refusal
    w = InstanceWalk(TYPES, region="us-east-1", catalog=CATALOG, rates=RATES, explicit="ml.c.xlarge").pick(
        stack=stack(), quota_of=flaky, deployed="ml.b.xlarge"
    )
    assert w.instance == "ml.c.xlarge" and "ml.b.xlarge" not in w.checks
    with pytest.raises(ClientError):  # unnamed, the search's read is the pick's own
        InstanceWalk(TYPES, region="us-east-1", catalog=CATALOG, rates=RATES).pick(
            stack=stack(), quota_of=flaky, deployed="ml.b.xlarge"
        )


def test_a_step_that_drops_every_type_refuses_with_the_first_ones_error_and_ties_go_to_a_type_gpubox_ran():
    err = GpuboxError("preflight", "quantization-unsupported", "the scheme needs a newer GPU", "pick another variant")
    with pytest.raises(GpuboxError) as e:
        run(engine_check=lambda _t: err)
    assert e.value is err
    w, _ = run(engine_check=lambda t: err if t == "ml.a.xlarge" else None)
    assert w.instance == "ml.b.xlarge"  # only the type it can't serve on is dropped
    ran = {**CATALOG, "ml.b.xlarge": replace(CATALOG["ml.b.xlarge"], tested=("vllm",))}
    assert run(catalog=ran, rates={**RATES, "ml.b.xlarge": 1.0})[0].instance == "ml.b.xlarge"  # a tie at $1/h


def test_fit_error_is_check_fits_refusal_and_vllm_layouts_for_vllm():
    tei = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="cls")
    p = DeployPrepared(tei, encoder(), Path(), {}, None, [], 5 * 10**9)
    app = cfg(task="embeddings")
    e = fit_error(app, p, meta(), "ml.c6i.xlarge", cpu_size=5 * 10**9, accept=False)
    assert e is not None and e.code == "model-too-large"
    assert fit_error(app, p, meta(), "ml.g6.xlarge", cpu_size=5 * 10**9, accept=False) is None
    assert fit_error(app, p, None, "ml.c6i.xlarge", cpu_size=0, accept=False) is None  # a blank app: nothing to size
    big = DeployPrepared(CHAT, llm_files(LARGE), Path(), {}, None, [], 60 * 10**9)
    e = fit_error(llm_cfg(), big, meta(), "ml.g6.xlarge", cpu_size=0, accept=False)
    assert e is not None and e.code == "model-too-large"
    assert fit_error(llm_cfg(), big, meta(), "ml.p4d.24xlarge", cpu_size=0, accept=False) is None  # engine_render ran
    with pytest.raises(GpuboxError) as raised:  # not a fit problem: the plan's own refusal, on any type
        fit_error(llm_cfg(engine_args={"pooling": "mean"}), big, meta(), "ml.p4d.24xlarge", cpu_size=0, accept=False)
    assert raised.value.code != "model-too-large"


def test_engine_error_skips_an_own_image_and_a_blank_apps_select_but_not_the_image_rules():
    image = Selection("custom", "image", "cpu", "why", "tag")
    assert engine_error(cfg(), image, meta(), RepoFiles.EMPTY, 1, True, "us-east-1", "ml.g6.xlarge") is None
    tei = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="cls")
    assert engine_error(cfg(), tei, None, RepoFiles.EMPTY, 1, True, "us-east-1", "ml.g6.xlarge") is None
    # with no model to select for, the image still has to run on the type (images.for_instance: here no CPU image)
    vllm = Selection("chat", "vllm", "gpu", "why", "tag")
    e = engine_error(cfg(), vllm, None, RepoFiles.EMPTY, 1, True, "us-east-1", "ml.c6i.xlarge")
    assert e is not None and e.code == "engine-needs-gpu"


def test_the_recommender_reads_quotas_lazily_in_the_walks_order():
    known = {
        t: preflight.quota_check(t, "us-east-1", 4, 0) for t in ("ml.c6i.xlarge", "ml.g6.xlarge", "ml.p4d.24xlarge")
    }

    def never(t: str) -> float:
        raise AssertionError(f"read {t}")

    order = [*known, "ml.made-up.xlarge"]  # 3 pass: the 4th is never read
    assert row_quotas(never, "us-east-1", {}, 1, known=known, engine="tei", order=order) == known
    reads: list[str] = []
    table = row_quotas(
        lambda t: reads.append(t) or 4.0, "us-east-1", {}, 1, known={}, engine="tei", order=["ml.g6.xlarge"]
    )
    assert reads == ["ml.g6.xlarge"] and list(table) == ["ml.g6.xlarge"]


def test_no_type_left_to_rank_gets_a_clear_note_not_a_blank_one(tmp_path):
    sel = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="cls")
    rows, note = recommended_rows(
        cfg(task="embeddings"), sel, encoder(), 133_000_000, 0, region="us-east-1", meta=meta(), types=[]
    )
    assert rows == [] and note.endswith("(no default type is left after the region, engine and fit checks)")
    _, doc = planned(tmp_path, row_types=[])
    assert "recommended: none: " + note in EngineCard.of(doc).lines()


def test_the_plan_records_the_alternatives_outside_its_hash(tmp_path):
    from gpubox.events import validate_doc
    from gpubox.plan import public_view

    tp, doc = planned(tmp_path, alternatives=["ml.g6.xlarge"])
    assert tp.alternatives == doc["alternatives"] == ["ml.g6.xlarge"] and "alternatives" not in HASHED
    validate_doc("plan", public_view(doc))
    _, without = planned(tmp_path)
    assert "alternatives" not in without and without["plan_hash"] == doc["plan_hash"]


def test_the_recommender_adds_the_other_accelerators_types_that_pass_the_walks_checks():
    def none(_t: str) -> None:
        return None

    def kw(**more):  # a stack that allows the two sample rows, as an admin may narrow it
        base = {
            "region": "us-east-1",
            "stack": stack(AllowedInstanceTypes="ml.c6i.xlarge,ml.g6.xlarge"),
            "goal": "balanced",
            "accelerator": "gpu",
            "engine": "tei",
            "engine_check": none,
            "fit_check": none,
        }
        return {**base, **more}

    assert recommender_types(["ml.g6.xlarge"], **kw()) == ["ml.g6.xlarge", "ml.c6i.xlarge"]  # the hint's first
    assert recommender_types(["ml.g6.xlarge"], **kw(goal="cost")) == ["ml.c6i.xlarge", "ml.g6.xlarge"]  # $/h only
    assert recommender_types(["ml.c6i.xlarge"], **kw(goal="latency", accelerator="cpu")) == [
        "ml.g6.xlarge",
        "ml.c6i.xlarge",
    ]
    too_big = GpuboxError("preflight", "model-too-large", "too big")
    assert recommender_types(["ml.g6.xlarge"], **kw(fit_check=lambda t: too_big if t == "ml.c6i.xlarge" else None)) == [
        "ml.g6.xlarge"
    ]
    assert recommender_types(["ml.g6.xlarge"], **kw(stack=stack(AllowedInstanceTypes="ml.g6.xlarge"))) == [
        "ml.g6.xlarge"
    ]
    assert recommender_types(["ml.p4d.24xlarge"], **kw()) == ["ml.p4d.24xlarge", "ml.c6i.xlarge"]  # nothing named-only
    wide = recommender_types(["ml.g6.xlarge"], **kw(stack=stack()))  # every CPU type the checks pass, cheapest first
    assert wide[0] == "ml.g6.xlarge" and len(wide) == 1 + len(instances.of_accelerator("cpu"))

    def never(t: str) -> None:
        raise AssertionError(f"checked {t}")

    # an engine the recommender doesn't rank (vLLM, an own image) runs nothing on the other accelerator
    assert recommender_types(["ml.g6.xlarge"], **kw(engine="vllm", engine_check=never, fit_check=never)) == [
        "ml.g6.xlarge"
    ]


def golden(accelerator: str, sel: Selection, files: RepoFiles, m, size: int, app) -> str:
    """plan_deploy's walk on the shipped catalog, with plan's own engine and fit checks, every type allowed and every
    quota free (a plain quota function): the type the deployment gets."""
    p = DeployPrepared(sel, files, Path(), {}, None, [], size)
    cpu = sizing.cpu_bytes(dict(m.dtypes), files.config, size) if m else 0
    layouts: dict = {}
    return (
        InstanceWalk(
            instances.of_accelerator(accelerator),
            region="us-east-1",
            engine_check=lambda t: engine_error(app, sel, m, files, size, True, "us-east-1", t),
            fit_check=lambda t: fit_error(app, p, m, t, cpu_size=cpu, accept=True, layouts=layouts),
            prefer=walk_prefer(sel, app.goal, layouts),
        )
        .pick(stack=stack(), quota_of=lambda t: preflight.quota_check(t, "us-east-1", 4.0, 0))
        .instance
    )


def test_the_generated_catalog_still_gives_todays_fixtures_todays_types():
    """Research 7.1's golden test: with every type in the catalog, today's fixtures still get ml.g6.xlarge on a GPU
    (TEI CUDA, Ray CUDA, vLLM) and ml.c6i.xlarge on a CPU (TEI, Ray). The cheaper GPUs are T4s, which plan picks only
    when named (decision B); the cheaper CPUs are Graviton, which no pinned image runs yet; ml.c5.xlarge costs what
    c6i does, and the tie goes to the family gpubox has run."""
    tei = {a: Selection("embeddings", "tei", a, "why", "tag", pooling="cls") for a in ("cpu", "gpu")}
    ray = {a: Selection("custom", "ray", a, "why", "tag") for a in ("cpu", "gpu")}
    embed, chat = (
        cfg(task="embeddings"),
        replace(hub_meta("text-generation"), files=(("model.safetensors", 2 * 10**9),)),
    )
    assert golden("gpu", tei["gpu"], encoder(), meta(), 133_000_000, embed) == "ml.g6.xlarge"
    assert golden("cpu", tei["cpu"], encoder(), meta(), 133_000_000, embed) == "ml.c6i.xlarge"
    assert golden("gpu", ray["gpu"], RepoFiles.EMPTY, None, 0, cfg()) == "ml.g6.xlarge"
    assert golden("cpu", ray["cpu"], RepoFiles.EMPTY, None, 0, cfg()) == "ml.c6i.xlarge"
    llm = repo(LLM, chat_template_dot_jinja=b"x")
    assert golden("gpu", CHAT, llm, chat, 2 * 10**9, llm_cfg(task="chat")) == "ml.g6.xlarge"
    rates = instances.rates("us-east-1")
    assert rates["ml.c5.xlarge"] == rates["ml.c6i.xlarge"] and min(rates[t] for t in instances.picks("cpu")) == 0.204


def test_a_7b_model_of_15_gb_stays_on_the_l4_by_ec2s_bytes():
    """Final review I1: EC2's L4 is 22,888 MiB, 24.0e9 bytes, not 22e9. A Qwen2.5-7B-like checkpoint (15.23 GB of
    bfloat16 weights, sized from its meta: no Hub call) needs 22.8 GB at 1.5x, so it stays on ml.g6.xlarge."""
    qwen = {
        **LLM,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "hidden_size": 3584,
        "torch_dtype": "bfloat16",
    }
    size = 15_230_000_000
    m = replace(hub_meta("text-generation"), files=(("model.safetensors", size),))
    assert instances.fit(size, "ml.g6.xlarge")["have_gb"] == 24.0
    files = repo(qwen, chat_template_dot_jinja=b"x")
    assert golden("gpu", CHAT, files, m, size, llm_cfg(task="chat")) == "ml.g6.xlarge"


# --- the vLLM layout picker in the walk (docs/plans/2026-10-23-vllm-layout.md, I2, I3, N6)
DENSE_BYTES, MOE_BYTES = 16_381_470_720, 31_170_000_000  # one copy as stored (the fixtures' per-dtype counts)


def vllm_checks(config: dict, size: int, goal: str, *, ep: bool | None = None, explicit: str | None = None):
    """plan_deploy's engine and fit checks and its vLLM preference for a chat model of `config` (a Hub-copied
    fixture), with the layouts fit_error records."""
    app = llm_cfg(
        task="chat", goal=goal, instance_type=explicit, engine_args={} if ep is None else {"enable_expert_parallel": ep}
    )
    files = repo(config, chat_template_dot_jinja=b"x")
    m = replace(hub_meta("text-generation"), files=(("model.safetensors", size),))
    p = DeployPrepared(CHAT, files, Path(), {}, None, [], size)
    layouts: dict = {}
    return (
        {
            "engine_check": lambda t: engine_error(app, CHAT, m, files, size, True, "us-east-1", t),
            "fit_check": lambda t: fit_error(app, p, m, t, cpu_size=0, accept=True, layouts=layouts),
            "prefer": walk_prefer(CHAT, goal, layouts),  # plan_deploy's own
        },
        layouts,
        app,
        files,
    )


def vllm_ranked(config: dict, size: int, goal: str, **kw) -> tuple[list[str], dict]:
    checks, layouts, *_ = vllm_checks(config, size, goal, **kw)
    return InstanceWalk(instances.of_accelerator("gpu"), region="us-east-1", **checks).ranked(), layouts


def test_the_walk_skips_types_where_expert_parallel_cant_run():
    """I2: a one-GPU type can't run expert parallel, so the walk drops it, as it drops a type too small; the first
    type left has 2 or more GPUs and its render has expert parallel. A dense model has nothing to spread: refused."""
    ranked, layouts = vllm_ranked(fixture(MOE_FP8), MOE_BYTES, "balanced", ep=True)
    assert instances.gpu_count(ranked[0]) >= 2 and layouts[ranked[0]].ep
    with pytest.raises(GpuboxError) as e:
        vllm_ranked(fixture(DENSE_8B), DENSE_BYTES, "balanced", ep=True)
    assert e.value.code == "expert-parallel-unusable"


def test_the_walk_prefers_types_that_meet_the_goals_kv_target(gpubox_home):
    """I3, N1, N5: the types whose layout holds the goal's KV target a GPU (at least balanced's 4) first, the cheapest
    of them first; ml.g6.xlarge holds 2.96 sequences, so it comes after all of them, but first at goal cost. A named
    type is picked whatever its rank, and plan says it falls short (N7)."""
    g6, g6e = "ml.g6.xlarge", "ml.g6e.xlarge"
    dense = fixture(DENSE_8B)
    for goal in ("balanced", "latency"):
        ranked, layouts = vllm_ranked(dense, DENSE_BYTES, goal)
        met = [t for t in ranked if VllmPlanner().prefers(layouts.get(t), goal)]
        assert ranked[0] == g6e and g6 in ranked and g6 not in met and ranked.index(g6) >= len(met)
    assert vllm_ranked(dense, DENSE_BYTES, "cost")[0][0] == g6
    checks, _, app, files = vllm_checks(dense, DENSE_BYTES, "balanced", explicit=g6)
    w = InstanceWalk(instances.of_accelerator("gpu"), region="us-east-1", explicit=g6, **checks).pick(
        stack=stack(), quota_of=lambda t: preflight.quota_check(t, "us-east-1", 4.0, 0)
    )
    assert w.instance == g6
    out = engine_render(CHAT, app, files, instance=g6, weights_bytes=DENSE_BYTES)
    assert out.layout is not None and not out.layout.meets
    contract = catalog.load().contract("chat", "vllm", deployment=app.deployment, models=(app.deployment, "org/m"))
    got = plan_warnings(app.deployment, CHAT, out, g6, [], contract, {}, region="us-east-1", goal="balanced")
    assert [w["message"] for w in got if w["code"] == "vllm-kv-under-target"] == [
        "its KV cache holds 2.9 full sequences a GPU, under goal balanced's 4: a type with more GPU memory holds more"
    ]


def test_the_preferred_types_never_hide_the_cheap_type_with_quota(gpubox_home):
    """Final review I1: a Llama-2-7B-shaped MHA model (13.48 GB) at the default goal holds 3.1 sequences on
    ml.g6.xlarge, under balanced's 4, so more than PICK_READS types rank ahead of it. An account whose only quota is on
    ml.g6.xlarge still gets it, not a `quota` refusal."""
    g6 = "ml.g6.xlarge"
    llama = {
        **fixture(DENSE_8B),
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "head_dim": 128,
        "hidden_size": 4096,
        "max_position_embeddings": 4096,
    }
    size = 13_480_000_000
    checks, layouts, *_ = vllm_checks(llama, size, "balanced")
    ranked = InstanceWalk(instances.of_accelerator("gpu"), region="us-east-1", **checks).ranked()
    assert ranked.index(g6) >= PICK_READS and not VllmPlanner().prefers(layouts[g6], "balanced")  # the review's premise
    reads: list[str] = []
    free = {g6: 4}

    def quota_of(t: str) -> dict:
        reads.append(t)
        return preflight.quota_check(t, "us-east-1", free.get(t, 0), 0, code=instances.load()[t].quota_code)

    w = InstanceWalk(instances.of_accelerator("gpu"), region="us-east-1", **checks).pick(
        stack=stack(), quota_of=quota_of
    )
    assert w.instance == g6 and len(reads) <= 2 * PICK_READS + 1
    nq = w.no_quota
    assert nq is not None
    row = not_enabled_warning(nq, g6, "us-east-1", w.checks[nq])  # M1: a preferred type that costs more says how much
    assert f"/h more than {g6}, for a copy that meets the goal's KV target" in row["message"]


def test_an_int_gpus_pin_that_doesnt_split_is_refused_before_the_walk(gpubox_home, tmp_path):
    """N6: a pin's split doesn't depend on the type, so plan refuses it once, before any AWS call, naming the heads it
    doesn't split, never a type's GPU count."""
    from gpubox import state
    from gpubox.config import UserConfig
    from gpubox.detect import Detection
    from gpubox.targets.base import PlanContext
    from gpubox.targets.sagemaker.target import plan_deploy

    app = llm_cfg(task="chat", gpus=3)
    state.put_deployment(app.deployment, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    files = repo(fixture(DENSE_8B), chat_template_dot_jinja=b"x")
    m = replace(hub_meta("text-generation"), files=(("config.json", 1), ("model.safetensors", DENSE_BYTES)))
    ctx = PlanContext("deploy", app, UserConfig(), "us-east-1", Detection(m, "text-generation", "gpu", files))
    with pytest.raises(GpuboxError) as e:
        plan_deploy(ctx)
    assert (e.value.code, e.value.cause) == ("gpus-dont-split", "gpus = 3: its 32 attention heads don't split over 3")


def test_a_model_the_chosen_type_cant_hold_names_the_types_it_fits():

    check_fit(HERO, 833938108, "ml.c6i.xlarge", cpu_size=833938108)  # fits: no error
    with pytest.raises(GpuboxError) as e:
        check_fit(HERO, 5 * 10**9, "ml.c6i.xlarge", cpu_size=5 * 10**9)
    assert e.value.code == "model-too-large"
    assert fit_fix_types(e.value.fix) == cheapest_fits(5 * 10**9, 5 * 10**9)  # bigger CPU types first: cheaper
    assert "ml.c6i.xlarge has 6.44 GB of instance memory" in e.value.cause
    with pytest.raises(GpuboxError) as e:  # a Ray app: one GPU, or a big CPU type
        check_fit(HERO, 20 * 10**9, "ml.g6.xlarge", cpu_size=20 * 10**9)
    assert fit_fix_types(e.value.fix) == cheapest_fits(20 * 10**9, 20 * 10**9)
    with pytest.raises(GpuboxError) as e:
        check_fit(HERO, 2000 * 10**9, "ml.p4d.24xlarge", cpu_size=2000 * 10**9, family="vllm")
    assert e.value.fix == "pick a smaller or quantized variant of the model: no allowlisted instance type holds it"
    assert "309.24 GB of gpu memory (8 GPUs) at 0.90 utilization" in e.value.cause


def test_a_cpu_type_holds_the_float32_its_copy_runs():
    """Task 16 review I1: a CPU copy runs float32 (sizing.cpu_bytes), so on a CPU type the fit is that size (and never
    less than the staged bytes: instances.run_bytes), and on a GPU type the staged one: 3 GB of half-precision weights
    stage under the CPU type's memory but run as 6 GB."""

    with pytest.raises(GpuboxError) as e:
        check_fit(HERO, 3 * 10**9, "ml.c6i.xlarge", cpu_size=6 * 10**9)
    assert "needs about 9.0 GB" in e.value.cause
    assert fit_fix_types(e.value.fix) == cheapest_fits(3 * 10**9, 6 * 10**9)
    check_fit(HERO, 3 * 10**9, "ml.g6.xlarge", cpu_size=6 * 10**9)  # the GPU holds the staged dtype
    check_fit(HERO, 2 * 10**9, "ml.c6i.xlarge", cpu_size=2 * 10**9)  # float32 as staged: it fits


def test_teis_gpu_holds_a_half_precision_checkpoint_it_serves_at_float32():
    """Final review F7: TEI CUDA serves a bfloat16 checkpoint of a type it runs on CPU too at float32
    (engine_env.tei_dtype), twice its staged bytes, so a GPU type's fit is the float32 size there; a float16 checkpoint
    it serves as stored, and every other engine's GPU holds the staged dtype."""
    from gpubox.contracts.select import Selection
    from gpubox.detect.configs import parse
    from gpubox.targets.sagemaker import engine_env

    mt = sorted(engines.TeiCaps.load().model_types("cpu") & engines.TeiCaps.load().model_types("gpu"))[0]
    tei = Selection("embeddings", "tei", "gpu", "r", "t")

    def repo(dtype: str):
        return parse({"config.json"}, {"config.json": json.dumps({"model_type": mt, "torch_dtype": dtype}).encode()})

    assert engine_env.tei_dtype("bfloat16", "gpu", mt) == "float32" and gpu_float32(tei, repo("bfloat16"))
    assert not gpu_float32(tei, repo("float16"))
    assert not gpu_float32(Selection("chat", "vllm", "gpu", "r", "t"), repo("bfloat16"))
    check_fit(HERO, 12 * 10**9, "ml.g6.xlarge", cpu_size=24 * 10**9)  # held as staged: fits 24 GB at 1.5x
    with pytest.raises(GpuboxError) as e:
        check_fit(HERO, 12 * 10**9, "ml.g6.xlarge", cpu_size=24 * 10**9, gpu_float32=True)
    assert e.value.code == "model-too-large" and "needs about 36.0 GB" in e.value.cause


def test_a_type_without_a_quota_code_is_refused_when_named_and_dropped_otherwise():
    from dataclasses import replace

    rows = instances.load()
    bare = {**rows, "ml.g6.xlarge": replace(rows["ml.g6.xlarge"], quota_code="")}  # a catalog row with no code
    with pytest.raises(GpuboxError) as e:
        usable(["ml.g6.xlarge"], "us-east-1", named=True, catalog=bare)
    assert e.value.code == "instance-not-allowed" and "no Service Quotas code for ml.g6.xlarge" in e.value.cause
    assert usable(["ml.g6.xlarge", "ml.c6i.xlarge"], "us-east-1", named=False, catalog=bare) == ["ml.c6i.xlarge"]
    assert usable(["ml.g6.xlarge"], "us-east-1", named=False) == ["ml.g6.xlarge"]  # the real row has its code
    with pytest.raises(GpuboxError) as e:  # none left: a clear refusal, not an empty quota error
        usable(["ml.g6.xlarge"], "eu-west-1", named=False)
    assert e.value.code == "instance-not-offered"


# A diffusers repo as trial 14's SDXL-Turbo one: every precision beside the single-file checkpoints (about 62 GB)
DIFFUSERS = (
    ("model_index.json", 500),
    ("unet/config.json", 800),
    ("unet/diffusion_pytorch_model.safetensors", 10_270_000_000),
    ("unet/diffusion_pytorch_model.fp16.safetensors", 5_140_000_000),
    ("text_encoder/config.json", 600),
    ("text_encoder/model.safetensors", 246_000_000),
    ("text_encoder/model.fp16.safetensors", 123_000_000),
    ("sd_xl_turbo_1.0.safetensors", 13_900_000_000),
    ("sd_xl_turbo_1.0_fp16.safetensors", 6_900_000_000),
)
FP16 = ("*.json", "*.fp16.safetensors")


def test_a_custom_gpu_apps_size_is_what_model_files_stages_and_its_too_large_fix_names_gpu_types_and_model_files():
    """Trial 14: the default selection stages every precision of a diffusers repo, and model_files stages one (`*`
    crosses `/`); the fix for a GPU app never suggests a CPU type, and names model_files while none is set."""
    from gpubox.ship import weights

    everything = sum(n for _, n in weights.select(DIFFUSERS))
    one = sum(n for _, n in weights.select(DIFFUSERS, patterns=FP16))
    assert one < everything / 2 and everything == sum(n for _, n in DIFFUSERS)  # the default stages all of them
    ray = Selection("custom", "ray", "gpu", "why", "tag")
    big = DeployPrepared(ray, RepoFiles.EMPTY, Path(), {}, None, [], everything)
    e = fit_error(
        cfg(model="org/diffusers", instance_type="ml.g6.xlarge"),
        big,
        meta(),
        "ml.g6.xlarge",
        cpu_size=everything,
        accept=False,
    )
    assert e is not None and e.code == "model-too-large" and "model_files" in e.fix
    named_types = e.fix.split("fits: ", 1)[1].split(";", 1)[0].split(", ")
    assert named_types and all(instances.gpu_count(t) for t in named_types)  # a GPU app: no CPU type
    chosen = replace(big, size=one)
    assert fit_error(cfg(model="org/diffusers"), chosen, meta(), "ml.g6.xlarge", cpu_size=one, accept=False) is None
    named = cfg(model="org/diffusers", model_files=FP16)  # it set model_files already: nothing more to suggest
    e = fit_error(named, big, meta(), "ml.g6.xlarge", cpu_size=everything, accept=False)
    assert e is not None and "model_files" not in e.fix
    with pytest.raises(GpuboxError) as raised:  # an app with no accelerator named keeps both kinds of type
        check_fit("org/m", 20 * 10**9, "ml.g6.xlarge", cpu_size=20 * 10**9)
    assert not set(fit_fix_types(raised.value.fix)) <= {t for t in instances.load() if instances.gpu_count(t)}

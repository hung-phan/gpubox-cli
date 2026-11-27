"""The recommender on the plan side (Task 19), through plan_deploy's own step (finish), TargetPlan and build_plan: a
test here fails when the wiring is removed. Pure; plan_deploy's AWS reads are the T2 tests'."""

import base64
from dataclasses import replace

import pytest

from gpubox import engines, instances
from gpubox.card.cost import WAKE_S  # the product's own start figure: a test never re-types it
from gpubox.card.lines import EngineCard
from gpubox.config import UserConfig
from gpubox.contracts import sizing
from gpubox.contracts.select import Selection
from gpubox.detect import Detection
from gpubox.detect.configs import RepoFiles
from gpubox.detect.hub import HubMeta
from gpubox.engines.planners import engine_render
from gpubox.plan import HASHED, build_plan, plan_hash
from gpubox.targets.base import PlanContext
from gpubox.targets.prepare import DeployPrepared, select_engine
from gpubox.targets.sagemaker import preflight, render
from gpubox.targets.sagemaker.instance_walk import (
    IMAGE_NOTE,
    ROW_READS,
    InstanceWalk,
    engine_error,
    recommended_rows,
    recommender_types,
    row_quotas,
)
from gpubox.targets.sagemaker.target import Picked, finish, fit_error
from tests.unit.test_plan_engine_lines import CAT, cfg
from tests.unit.test_render_engines import engine_inputs
from tests.unit.test_sagemaker_preflight import stack
from tests.unit.test_select import encoder, meta as hub_meta, repo as hub_repo


def meta(size: int = 133_000_000) -> HubMeta:
    return replace(hub_meta("feature-extraction"), files=(("config.json", 10), ("model.safetensors", size)))


def planned(
    tmp_path,
    *,
    size=133_000_000,
    instance="ml.c6i.xlarge",
    accel="cpu",
    checks=(),
    app=None,
    quotas=None,
    region="us-east-1",
    reqs_of=lambda reqs: reqs,
    **more,
):
    """finish() on a TEI embeddings render, as plan_deploy calls it after its AWS reads, then build_plan. `reqs_of`:
    what reconcile would make of the requests; `more`: finish's other keywords."""
    sel = Selection("embeddings", "tei", accel, "why", "tag", pooling="cls")
    app, repo = app or cfg(task="embeddings"), encoder()
    eng = engine_render(sel, app, repo, instance=instance, weights_bytes=size)
    reqs = reqs_of(
        render.deploy_requests(
            engine_inputs("tei", instance, env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
        )
    )
    smoke = {"body_base64": base64.b64encode(CAT.filled("embed.json")).decode(), "content_type": "application/json"}
    p = DeployPrepared(sel, repo, tmp_path, smoke, None, [("model.safetensors", size)], size)
    ctx = PlanContext("deploy", app, UserConfig(), region, Detection(meta(size), "embeddings", accel, repo))
    tp = finish(
        ctx,
        p,
        eng,
        reqs,
        {"region": region, "account": "1"},
        Picked(instance, list(checks), 0, row_quotas=quotas, **more),
    )
    return tp, build_plan(command="deploy", app=app, revision_sha="0" * 40, tp=tp)


def quota(t, value):
    return preflight.quota_check(t, "us-east-1", value, 0)


SAMPLE = ("ml.c6i.xlarge", "ml.g6.xlarge", "ml.p4d.24xlarge")  # catalog rows: the stack these plans run on allows them
NARROW = stack(AllowedInstanceTypes=",".join(SAMPLE))


def test_the_ranking_says_it_read_neither_the_quotas_nor_the_stacks_allowed_types():
    """Measured 2026-11-22, by following the ranking by hand in an account whose gpubox stack allows two types: every
    row recommend put first was one the stack leaves out of AllowedInstanceTypes, and plan then refused it with
    instance-not-allowed. The ranking makes no AWS call by design, so it cannot know that list - it has to say so,
    or an agent sets instance_type from a row and the deploy stops."""
    from gpubox.cli.setup import _recommend_lines

    doc = {
        "deployment": "d",
        "goal": "balanced",
        "rows": [
            {
                "instance_type": "ml.g6.xlarge",
                "preset": "demo",
                "usd_per_hour": 1.1267,
                "price_source": "static us-east-1 rate",
                "price_as_of": "2026-10-31",
                "price_evidence": "AWS-published",
                "feasible": True,
                "reason": "fits",
                "fit_evidence": "estimate",
                "quota": "unknown",
                "first_200_s": WAKE_S["gpu"],
                "start_evidence": "measured",
                "start_basis": "timed",
                "idle_usd_per_hour": 0.0,
                "idle_hour_evidence": "estimate",
                "idle_basis": "$0 once billing stops",
            }
        ],
    }
    lines = _recommend_lines(doc)
    said = next(x for x in lines if "AllowedInstanceTypes" in x)
    assert "no AWS call" in said and "gpubox plan reads both" in said
    assert lines.index(said) == 1  # right under the header, before the rows a reader would act on


def test_the_plan_carries_a_feasible_pick_and_its_hash_leaves_it_out(tmp_path):
    """Final review plan.3: the pick is advice that changes no request, and the card a person approves is the
    approving process's own render, so a quota read that moves (a throttled one reads "unknown") never refuses the
    approval as plan-changed."""
    tp, doc = planned(tmp_path)
    assert tp.recommendation is not None and tp.recommendation["instance_type"] == "ml.c6i.xlarge"
    assert (doc["recommendation"], "recommendation_note" in doc) == (tp.recommendation, False)
    assert tp.recommendation["feasible"] and tp.recommendation["quota"] == "unknown"  # plan read no quota here
    without = {k: v for k, v in doc.items() if k != "recommendation"}
    assert plan_hash(without) == doc["plan_hash"] and "recommendation" not in HASHED


def test_a_pick_that_is_the_planned_type_adds_no_card_line_and_another_one_names_both(tmp_path):
    _, doc = planned(tmp_path)
    assert not [x for x in EngineCard.of(doc).lines() if x.startswith("recommended:")]
    other = {**doc, "instance_type": "ml.g6.xlarge"}
    line = next(x for x in EngineCard.of(other).lines() if x.startswith("recommended:"))
    assert line.startswith("recommended: ml.c6i.xlarge: $0.204/h [AWS-published], fits (")
    assert f"first reply ~{WAKE_S['cpu']} s after a cold start [measured]" in line and line.endswith(
        "this plan deploys ml.g6.xlarge"
    )


def renders(tmp_path, values, instance="ml.g6.xlarge", *, size=133_000_000, goal="cost"):
    """plan_deploy's quota step and finish for a TEI GPU plan whose gpubox.toml names `instance` (approve's re-render,
    targets.rerender, pins the planned type the same way): plan_deploy's own walk, recommender_types and row_quotas,
    with its engine and fit checks, fed the quota values AWS holds (`values`, a plain table), then finish. A cost goal
    makes the cheaper CPU row the pick whenever its quota allows: the recommender ranks the other accelerator's types
    too, so a plan that names a GPU type still shows the cheaper CPU one. The stack allows the SAMPLE rows only."""
    app = cfg(task="embeddings", goal=goal)
    sel, m, repo = Selection("embeddings", "tei", "gpu", "why", "tag", pooling="cls"), meta(size), encoder()
    p = DeployPrepared(sel, repo, tmp_path, {}, None, [("model.safetensors", size)], size)
    cpu_size = sizing.cpu_bytes(dict(m.dtypes), repo.config, size)

    def value(t):  # a type the table leaves out has AWS's default, 0
        return values.get(t, 0.0)

    def engine_check(t):
        return engine_error(app, sel, m, repo, size, False, "us-east-1", t)

    def fit_check(t):
        return fit_error(app, p, m, t, cpu_size=cpu_size, accept=False)

    w = InstanceWalk(
        instances.of_accelerator("gpu"),
        region="us-east-1",
        engine_check=engine_check,
        fit_check=fit_check,
        explicit=instance,
    ).pick(stack=NARROW, quota_of=lambda t: quota(t, value(t)))
    types = recommender_types(
        w.ranked,
        region="us-east-1",
        stack=NARROW,
        goal=goal,
        accelerator="gpu",
        engine="tei",
        engine_check=engine_check,
        fit_check=fit_check,
    )
    table = row_quotas(value, "us-east-1", {}, 1, known=w.checks, engine="tei", order=types)
    return planned(
        tmp_path,
        size=size,
        instance=instance,
        accel="gpu",
        app=app,
        checks=[w.checks[w.instance]],
        quotas=table,
        row_types=types,
        alternatives=w.alternatives,
    )


def test_20_gb_on_the_8_gpu_type_is_the_pick_it_plans(tmp_path):
    """gpubox.toml names ml.p4d.24xlarge for a 20 GB model: plan's walk keeps only it (no other allowed type holds
    the model), and the recommender offers it like any other type (decision B: nothing is named-only), so the pick is
    the planned type and the card adds no "recommended:" line."""
    tp, doc = renders(tmp_path, {"ml.p4d.24xlarge": 4.0}, "ml.p4d.24xlarge", size=20_000_000_000, goal="balanced")
    assert tp.recommendation is not None and tp.recommendation["instance_type"] == "ml.p4d.24xlarge"
    assert "recommendation_note" not in doc and "recommendation_note" not in HASHED  # advice, not what is approved
    assert not [x for x in EngineCard.of(doc).lines() if x.startswith("recommended:")]


def test_the_table_keeps_every_quota_the_walk_read_past_row_reads():
    """Task 5 review: the walk may read past the recommender's ROW_READS (its pick ranked 10th, the cheaper ones out
    of quota); its checks stay in the table, so the planned type's row never reads "unknown"."""
    order = list(instances.load())[:10]
    known = {order[9]: quota(order[9], 4.0)}
    table = row_quotas(lambda _t: 0.0, "us-east-1", {}, 1, known=known, engine="tei", order=order)
    assert table[order[9]] == known[order[9]] and len(table) == ROW_READS + 1


def test_a_named_gpu_type_still_shows_the_cheaper_cpu_pick_on_the_card(tmp_path):
    """Task 5 review: plan's recommender ranks the other accelerator's types too (recommender_types), so the card's
    one saving with today's catalog stays: a small embedder on a named ml.g6.xlarge, at goal cost."""
    tp, doc = renders(tmp_path, {"ml.c6i.xlarge": 4.0, "ml.g6.xlarge": 4.0})
    line = next(x for x in EngineCard.of(doc).lines() if x.startswith("recommended:"))
    assert line.startswith("recommended: ml.c6i.xlarge: $0.204/h") and line.endswith("this plan deploys ml.g6.xlarge")
    assert tp.recommendation is not None and tp.recommendation["quota"] == "ok"


def test_the_pick_reads_every_row_types_quota_not_only_the_planned_ones(tmp_path):
    """Round 2 Critical: the plan deploys ml.g6.xlarge and ml.c6i.xlarge has no free quota. A render that read only the
    planned type's quota left c6i "unknown", so the pick flipped to it (cheaper) and a re-render's hash could differ:
    approve refused plan-changed for good. Every render now reads one quota per row type."""
    values = {"ml.c6i.xlarge": 0.0, "ml.g6.xlarge": 4.0}
    first, first_doc = renders(tmp_path, values)
    again, again_doc = renders(tmp_path, values)
    assert first.recommendation is not None and first.recommendation["instance_type"] == "ml.g6.xlarge"
    assert first.recommendation["quota"] == "ok"
    assert again.recommendation == first.recommendation and again_doc["plan_hash"] == first_doc["plan_hash"]


def test_a_quota_that_changes_between_plan_and_approve_keeps_the_hash(tmp_path):
    """Final review plan.3: c6i's quota is raised (or its read throttled) after plan: the pick moves to c6i, but the
    plan still deploys g6, so nothing apply sends changed and the hash holds; the fresh card shows the new pick."""
    values = {"ml.c6i.xlarge": 0.0, "ml.g6.xlarge": 4.0}
    first, before = renders(tmp_path, values)
    moved, after = renders(tmp_path, {**values, "ml.c6i.xlarge": 4.0})  # approve's re-render pins the planned g6
    assert moved.recommendation is not None and first.recommendation is not None
    assert moved.recommendation["instance_type"] == "ml.c6i.xlarge" != first.recommendation["instance_type"]
    assert after["plan_hash"] == before["plan_hash"]


def test_a_bare_finish_reads_no_quota_so_every_row_says_unknown(tmp_path):
    tp, _ = planned(tmp_path)
    assert tp.recommendation is not None and tp.recommendation["quota"] == "unknown"


def test_the_plan_s_start_estimate_counts_the_weights_it_stages_and_none_it_reuses(tmp_path):
    """Trial fixes (c): finish hands engine_doc the bytes of the weights request when plan stages it (action create),
    none when reconcile found it staged (none); a live endpoint (none) makes the start the new copy's."""

    def actions(weights: str, endpoint: str = "create"):
        sized = {"model.safetensors": 9 * 10**9}
        return lambda reqs: [
            {**r, "action": weights, "request": {**r["request"], "Sizes": sized}}
            if r["kind"] == "weights"
            else {**r, "action": endpoint}
            if r["kind"] == "endpoint"
            else r
            for r in reqs
        ]

    a = planned(tmp_path, reqs_of=actions("create"))[0].engine["availability"]
    assert (a["weights_bytes"], a["stage_min"], a["copy_min"], a["start"]) == (9 * 10**9, 2, 0, "cold")
    assert planned(tmp_path, reqs_of=actions("create", "none"))[0].engine["availability"]["start"] == "update"
    assert "deploy_min" not in planned(tmp_path, reqs_of=actions("none"))[0].engine["availability"]


def test_a_head_only_the_cpu_build_loads_keeps_a_gpu_row_infeasible_for_a_latency_goal():
    caps = engines.TeiCaps.load()
    (model_type,) = sorted(caps.classifiers("cpu") - caps.classifiers("gpu"))  # data from tei.json, not a model name
    config = {
        "architectures": ["XForSequenceClassification"],
        "model_type": model_type,
        "id2label": {"0": "a", "1": "b", "2": "c"},
    }
    repo = hub_repo(config)
    app = cfg(task="text-classification", goal="latency")
    sel = select_engine(app, meta(), repo, 133_000_000, False)
    assert (sel.engine, sel.accelerator) == ("tei", "cpu")  # select keeps the head on the CPU build
    out, note = recommended_rows(app, sel, repo, 133_000_000, 0, region="us-east-1", meta=meta(), types=SAMPLE)
    assert out[0].accelerator == "cpu" and out[0].feasible and note == ""
    g6 = next(r for r in out if r.instance_type == "ml.g6.xlarge")
    assert not g6.feasible and out.index(g6) > 0 and g6.reason  # why, not a silent drop


def test_an_own_image_selection_gets_no_rows_and_says_why():
    image = Selection("custom", "image", "cpu", "why", "tag")
    assert recommended_rows(cfg(), image, RepoFiles.EMPTY, 1, 1, region="us-east-1") == ([], IMAGE_NOTE)


def test_a_vllm_selection_is_ranked_on_gpu_types_so_a_price_exists_before_the_account_does():
    """Cold-start trial, 2026-11-19: the recommender returned an empty list for a chat model and pointed at `gpubox
    plan`, which a first-time user cannot run (no credentials, no stack), so nothing could answer "what will this
    cost?" for the flagship case. The rows are GPU only (RANKLESS keeps a vLLM deployment off CPU types) and carry
    no note, because there is nothing left to explain."""
    vllm = Selection("chat", "vllm", "gpu", "why", "tag")
    rows, note = recommended_rows(cfg(), vllm, RepoFiles.EMPTY, 1, 1, region="us-east-1", types=SAMPLE)
    assert note == "" and rows, (note, rows)
    assert all(r.usd_per_hour > 0 for r in rows)
    assert all(r.feasible for r in rows if r.accelerator == "gpu")
    # The CLI never walks CPU types for vLLM (RANKLESS), and one handed in anyway is refused with its reason, not
    # offered: there is no CPU image for the engine in the lock.
    cpu = [r for r in rows if r.accelerator == "cpu"]
    assert cpu and not any(r.feasible for r in cpu) and all(r.reason for r in cpu)


def test_a_plan_with_no_rows_shows_the_note_and_carries_no_pick(tmp_path):
    image = Selection("custom", "image", "cpu", "why", "tag")
    rows, note = recommended_rows(cfg(), image, RepoFiles.EMPTY, 1, 1, region="us-east-1")
    doc = {"selection": {"task": "t", "task_reason": "r", "engine_reason": "e"}, "recommendation_note": note}
    assert not rows and note == IMAGE_NOTE
    # --json has it; the card doesn't
    assert not [x for x in EngineCard.of(doc).lines() if x.startswith("recommended:")]


def test_a_model_type_only_the_gpu_build_serves_makes_the_cpu_rows_infeasible_even_for_a_cost_goal():
    caps = engines.TeiCaps.load()
    model_type = sorted(caps.model_types("gpu") - caps.model_types("cpu"))[0]  # data from tei.json, not a model name
    repo = encoder(config_dot_json={"architectures": ["XModel"], "model_type": model_type, "torch_dtype": "float16"})
    app = cfg(task="embeddings", goal="cost")
    sel = select_engine(app, meta(), repo, 100_000_000, False)
    assert sel.accelerator == "gpu"
    out, note = recommended_rows(app, sel, repo, 100_000_000, 0, region="us-east-1", meta=meta(), types=SAMPLE)
    assert out[0].instance_type == "ml.g6.xlarge" and out[0].feasible and note == ""
    cpu = [r for r in out if r.accelerator == "cpu"]
    assert cpu and not any(r.feasible for r in cpu) and all("can't serve it on" in r.reason for r in cpu)


def test_the_card_line_says_when_the_picks_quota_is_unknown(tmp_path):
    _, doc = planned(tmp_path)
    line = next(
        x for x in EngineCard.of({**doc, "instance_type": "ml.g6.xlarge"}).lines() if x.startswith("recommended:")
    )
    assert "quota unknown" in line


def test_recommend_applies_nothing_so_a_quality_risk_in_engine_args_is_plan_s_to_gate(tmp_path):
    """recommend_for passes accept=True: an app whose [engine_args] differ from the repo's pooling would be refused by
    plan without --accept-quality-risk, which gpubox recommend has no flag for. A mutation to accept=False fails here."""
    from gpubox.errors import GpuboxError
    from gpubox.targets.sagemaker.instance_walk import recommend_for

    app = cfg(task="embeddings", engine_args={"pooling": "mean"})
    repo = encoder()
    with pytest.raises(GpuboxError):  # the control: plan's own call, without the flag, refuses
        select_engine(app, meta(), repo, 133_000_000, False)
    rows, note = recommend_for(app, Detection(meta(), "embeddings", "cpu", repo), "us-east-1")
    assert rows and rows[0].feasible and note == ""


def client_error(code: str):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": "no"}}, "GetServiceQuota")


@pytest.mark.parametrize("code", ["AccessDeniedException", "ThrottlingException", "TooManyRequestsException"])
def test_a_failed_read_for_a_row_that_is_not_planned_leaves_that_row_unknown_and_the_plan_intact(tmp_path, code):
    """The recommendation is advice: a Service Quotas read that fails for a type plan isn't deploying drops that type
    from the table (its row reads "unknown") and never fails plan, approve, the ui or the apply's re-render."""
    planned_type = "ml.c6i.xlarge"
    known = {planned_type: quota(planned_type, 4.0)}

    def value_of(t):
        if t == "ml.g6.xlarge":
            raise client_error(code)
        return 4.0

    table = row_quotas(value_of, "us-east-1", {}, 1, known=known, engine="tei", order=SAMPLE[:2])
    assert set(table) == {"ml.c6i.xlarge"} and table[planned_type] == known[planned_type]
    tp, _ = planned(tmp_path, instance=planned_type, checks=list(known.values()), quotas=table)
    assert tp.recommendation is not None and tp.recommendation["quota"] == "ok"
    rows, _ = recommended_rows(
        cfg(task="embeddings", goal="latency"),
        Selection("embeddings", "tei", "gpu", "w", "t", pooling="cls"),
        encoder(),
        133_000_000,
        0,
        region="us-east-1",
        meta=meta(),
        quotas=table,
        types=SAMPLE[:2],
    )
    g6 = next(r for r in rows if r.instance_type == "ml.g6.xlarge")
    assert g6.quota == "unknown"  # not "fail", not dropped


def test_a_missing_quota_still_reads_awss_default_zero():
    """NoSuchResourceException is quota_value's own answer (0.0, AWS's default), so that row reads "fail"."""
    table = row_quotas(lambda _t: 0.0, "us-east-1", {}, 1, known={}, engine="tei")
    assert {c["ok"] for c in table.values()} == {False}


@pytest.mark.parametrize("engine", ["vllm", "image"])
def test_a_plan_that_ranks_nothing_makes_no_extra_quota_reads(engine):
    reads = []

    def value_of(t):
        reads.append(t)
        return 4.0

    assert row_quotas(value_of, "us-east-1", {}, 1, known={}, engine=engine) == {} and reads == []
    row_quotas(value_of, "us-east-1", {}, 1, known={}, engine="tei")
    assert reads  # the control: a ranked engine does read


def test_the_shown_rows_keep_one_feasible_row_of_the_other_accelerator():
    """Cold-start trial, 2026-11-19: the person asked for a GPU, init chose a CPU for the model, and all four shown
    rows were CPU -- the ranking tool answered the one question it exists for with no GPU price at all. The last
    shown slot goes to the other class when every shown row is one class and a feasible row of the other exists."""
    from gpubox.targets.sagemaker.recommend import ROWS_SHOWN, Row, with_other_accelerator

    def row(t: str, acc: str, usd: float, *, feasible: bool = True) -> Row:
        return Row(t, acc, "demo", usd, True, "why", 1, "AWS-published", "estimate", "estimate", feasible=feasible)

    cpus = [row(f"ml.c{n}.xlarge", "cpu", 0.1 + n / 100) for n in range(ROWS_SHOWN + 1)]
    gpu = row("ml.g6.xlarge", "gpu", 1.1267)
    out = with_other_accelerator([*cpus, gpu])
    assert [r.accelerator for r in out[:ROWS_SHOWN]] == ["cpu"] * (ROWS_SHOWN - 1) + ["gpu"]
    assert out[ROWS_SHOWN - 1].instance_type == "ml.g6.xlarge"  # the cheapest feasible one of its class

    # Nothing to swap in: an infeasible other class (vLLM has no CPU image) leaves the list exactly as it was.
    only = [*cpus, row("ml.g6.xlarge", "gpu", 1.1267, feasible=False)]
    assert with_other_accelerator(only) == only
    assert with_other_accelerator([]) == []
    mixed = [*cpus[: ROWS_SHOWN - 1], gpu, *cpus[ROWS_SHOWN - 1 :]]
    assert with_other_accelerator(mixed) == mixed  # already both classes: untouched

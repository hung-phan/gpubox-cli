from functools import partial

from gpubox.card.cost import WAKE_S  # the product's own figures: a test reads them, never re-types them
from gpubox.targets.sagemaker import recommend
from gpubox.targets.sagemaker.instance_walk import copy_fit
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU

TEI_MEASURED = frozenset({("ml.c6i.xlarge", "tei"), ("ml.g6.xlarge", "vllm")})
SAMPLE = ("ml.c6i.xlarge", "ml.g6.xlarge")  # two catalog rows, as plan's walk hands them over (item 20)


def rows(goal, hint="cpu", size=1 << 30, **kw):
    kw.setdefault("engine", "tei")
    kw.setdefault("types", SAMPLE)
    return recommend.rank(
        goal=goal,
        region="us-east-1",
        accelerator_hint=hint,
        run_bytes_of=lambda _t: size,
        fit_of=partial(copy_fit, size=size, cpu_size=size),
        measured=recommend.MEASURED,
        **kw,
    )


def test_three_or_four_rows_each_number_labelled():
    out = rows("balanced")
    assert 3 <= len(out) <= 4
    for r in out:
        assert {r.price_evidence, r.fit_evidence} <= set(recommend.EVIDENCE)
        assert r.start_evidence in {*recommend.EVIDENCE, None} and (r.start_evidence is None) == (r.preset == "warm")
        assert (r.price_evidence, r.fit_evidence) == ("AWS-published", "estimate")  # a list price; FIT_HEADROOM
        assert r.price_source and r.price_as_of  # the rate's region and date travel with it
    assert out[0].instance_type == "ml.c6i.xlarge" and (out[0].start_evidence, out[0].first_200_s) == (
        "measured",
        WAKE_S["cpu"],
    )
    assert out[0].start_basis == "timed with TEI on ml.c6i.xlarge"  # the source, named in plain words (trial 2)
    g6 = next(r for r in out if r.instance_type == "ml.g6.xlarge")
    # the GPU start figure (M0 (j) timed vLLM, rounded up), carried over to TEI
    assert (g6.start_evidence, g6.first_200_s) == ("estimate", WAKE_S["gpu"])
    assert "carried over to ml.g6.xlarge with tei" in g6.start_basis


def test_measured_needs_the_same_type_and_the_same_engine():
    """M0 (b) timed TEI's CPU image: the same type serving a Ray app's own code, or any other engine, is an estimate."""
    assert rows("balanced", engine="ray")[0].start_evidence == "estimate"
    assert rows("balanced", engine="tei")[0].start_evidence == "measured"
    g6 = next(r for r in rows("latency") if r.instance_type == "ml.g6.xlarge")
    assert (g6.start_evidence, g6.first_200_s) == (
        "estimate",
        WAKE_S["gpu"],
    )  # M0 (j) timed vLLM, which the recommender never ranks


def test_goals_order_the_rows():
    assert rows("cost")[0].usd_per_hour == min(r.usd_per_hour for r in rows("cost") if r.fits)
    assert rows("latency")[0].accelerator == "gpu"
    assert rows("throughput")[0].accelerator == "gpu"
    assert rows("balanced", hint="gpu")[0].accelerator == "gpu"  # balanced keeps the task's accelerator first


def test_the_warm_row_has_no_cold_start_and_prices_keeping_the_pick_up():
    out = rows("balanced")
    demo, warm = out[0], out[1]
    assert [demo.preset, warm.preset] == ["demo", "warm"] and demo.instance_type == warm.instance_type
    assert (demo.first_200_s, demo.idle_usd_per_hour, demo.idle_usd_per_month) == (
        WAKE_S["cpu"],
        0.0,
        0.0,
    )  # scales to zero
    assert (warm.first_200_s, warm.start_evidence, warm.start_basis) == (None, None, "no cold start")
    assert warm.idle_usd_per_hour == warm.usd_per_hour == 0.204
    assert warm.idle_usd_per_month == round(0.204 * 730, 2)
    assert (warm.idle_hour_evidence, warm.idle_month_evidence) == ("AWS-published", "estimate")  # each its own label
    assert "x 730 hours" in warm.idle_basis
    # trial 2: when billing stops (the product's CPU tail, in whole minutes), never as if the warm window billed
    tail_min = round(IDLE_TAIL_CPU["to_zero_instances_s"] / 60)
    assert demo.idle_basis == (
        f"$0 once billing stops, about {tail_min} min after the last call (the idle tail); calls bill the rate"
    )
    assert "warm window" not in demo.idle_basis
    assert all(r.preset == "demo" for r in out[2:])


def test_a_model_too_big_for_every_type_marks_every_row_unfit():
    out = rows("balanced", size=60 << 30)
    assert not [r for r in out if r.fits or r.feasible]  # nothing on the default allowlist holds 60 GB
    assert all(r.reason.startswith("too small") for r in out)


def test_a_blank_app_s_fit_is_unknown_not_an_estimate_of_zero():
    out = rows("balanced", size=0, engine="ray")
    assert {r.fit_evidence for r in out} == {"unknown"} and all(r.feasible for r in out)
    assert all(r.reason.startswith("fit unknown") for r in out if r.preset == "demo")


def test_a_type_that_cannot_serve_the_engine_is_infeasible_and_last_with_its_reason():
    """A classifier head only TEI's CPU build loads: the GPU row stays in the list, last, with why, even for latency."""
    out = rows("latency", engine_problem=lambda t: "tei can't serve it on a gpu" if "g6" in t else "")
    assert out[0].accelerator == "cpu" and out[-1].instance_type == "ml.g6.xlarge"
    assert not out[-1].feasible and out[-1].reason == "tei can't serve it on a gpu"


def test_no_quota_makes_a_row_infeasible_and_unread_quota_is_unknown():
    free = {"ok": True, "name": "q", "available": 4, "needed": 1}
    none = {"ok": False, "name": "ml.c6i.xlarge for endpoint usage", "available": 0, "needed": 1}
    out = rows("balanced", quota_of={"ml.c6i.xlarge": none, "ml.g6.xlarge": free}.get)
    assert out[0].instance_type == "ml.g6.xlarge" and out[0].quota == "ok"  # ahead of the CPU hint: the one feasible
    c6i = next(r for r in out if r.instance_type == "ml.c6i.xlarge")
    assert (c6i.feasible, c6i.quota) == (False, "fail") and c6i.reason.startswith("no quota")
    unread = rows("balanced", quota_of={"ml.c6i.xlarge": none}.get)
    assert {r.quota for r in unread if r.instance_type == "ml.g6.xlarge"} == {"unknown"}  # plan read none for it
    assert {r.quota for r in rows("balanced")} == {"unknown"}  # gpubox recommend has no credentials: none read


def test_a_fail_on_every_type_leaves_no_pick_and_a_note_with_each_reason():
    none = {"ok": False, "name": "x", "available": 0, "needed": 1}
    out = rows("balanced", quota_of=lambda _t: none)
    assert not any(r.feasible for r in out) and all(r.preset == "demo" for r in out)
    note = recommend.pick_note(out)
    assert note.startswith("no feasible instance type") and "ml.c6i.xlarge: no quota" in note


def test_with_no_types_given_no_row_is_a_gpu_plan_picks_only_when_named():
    """gpubox recommend (no walk: types None) ranks every type plan may pick with nothing named (instances.picks): a
    GPU below compute capability 8.0 (ml.g4dn.*, the cheapest GPU rows) is plan's only when gpubox.toml or
    --instance-type names it (decision B), and plan picks no arm64 host on its own (ml.c7g.xlarge, the cheapest CPU
    row: only vLLM's Graviton image runs there), so no goal and no size makes either a row."""
    from gpubox import instances

    named = {t for t, i in instances.load().items() if not instances.auto(i) or i.arch != "amd64"}
    assert {"ml.g4dn.xlarge", "ml.c7g.xlarge"} <= named  # the check means something: the table has some
    for goal in ("balanced", "cost", "latency", "throughput"):
        for size in (1 << 30, 60 << 30):
            assert not {r.instance_type for r in rows(goal, size=size, types=None)} & named, (goal, size)


def test_measured_names_the_pairs_with_real_sagemaker_timings_and_their_sources():
    assert frozenset({("ml.c6i.xlarge", "tei"), ("ml.g6.xlarge", "vllm")}) == recommend.MEASURED
    assert all("M0" not in src and "timed with" in src for src in recommend.MEASURED_SOURCES.values())  # user-facing


def test_a_row_is_json_ready_and_validates_against_the_doc_schema():
    from gpubox.events import validate_doc

    doc = {"v": 1, "deployment": "my-app-0a1b2c", "goal": "balanced", "rows": [r.to_dict() for r in rows("balanced")]}
    validate_doc("recommend", doc)


def test_a_row_s_reason_lists_every_failing_check_in_a_fixed_order():
    none = {"ok": False, "name": "q", "available": 0, "needed": 1}
    out = rows("balanced", size=60 << 30, engine_problem=lambda _t: "tei can't serve it here", quota_of=lambda _t: none)
    for r in (x for x in out if x.preset == "demo"):
        parts = r.reason.split("; ")
        assert [p.split(":")[0] for p in parts] == ["too small", ["tei can't serve it here"][0], "no quota"]
        assert not r.feasible
    assert "too small" in recommend.pick_note(out) and "no quota" in recommend.pick_note(out)

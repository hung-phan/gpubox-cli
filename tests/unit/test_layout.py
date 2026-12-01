"""The vLLM layout picker (VllmPlanner.layout; docs/plans/2026-10-23-vllm-layout.md section 2): a copy's GPUs, expert
parallel, and so the copies an instance runs, by divisibility, fit, the goal's KV target and the interconnect, on the
Hub-copied fixtures (tests/fixtures/configs). Then the p4d benchmark's pure half (plan Task 4; the T2 is
tests/integration/aws/test_t2_vllm_layout.py): its matrix, budget and prompts (tests/harness/helpers.py), and `derive`, which
turns its evidence into the rule. Pure: no AWS call."""

import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from gpubox import instances
from gpubox.config import GOALS
from gpubox.contracts import catalog, sizing
from gpubox.contracts.select import Selection
from gpubox.engines import images
from gpubox.engines.planners import EP_FIRST, LAYOUT_MEASURED, LAYOUT_RULE, PCIE_WHY, Layout, VllmPlanner, engine_render
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.instance_walk import check_fit
from gpubox.targets.sagemaker.plan_warnings import plan_warnings
from gpubox.targets.sagemaker.target import walk_prefer
from tests.harness.helpers import (
    DENSE_8B,
    DENSE_8B_PARAMS,
    LAYOUTS,
    MOE_BLOCK_FP8_256X1536,
    MOE_BLOCK_FP8_256X1536_PARAMS,
    MOE_FP8,
    MOE_FP8_PARAMS,
    RUN_ORDER,
    fixture,
    layouts_within,
    prompt,
)
from tests.unit.test_multi_gpu import CHAT, DEP, G6, G6E48, LARGE, P4D, SMALL, cfg, files

DENSE, MOE = fixture(DENSE_8B), fixture(MOE_FP8)
DENSE_BYTES = 16_381_470_720
G5 = "ml.g5.12xlarge"  # PCIe, 4 x A10G
TP, EP = "SM_VLLM_TENSOR_PARALLEL_SIZE", "SM_VLLM_ENABLE_EXPERT_PARALLEL"
EP_ON, EP_OFF = {"enable_expert_parallel": True}, {"enable_expert_parallel": False}

# The p4d benchmark's rule from its evidence (Task 4): derive's thresholds, and the default it keeps
BALANCED_P50 = 1.2  # balanced: the most tokens/s among layouts whose low-load p50 is within this of the best (opinion)
CLOSE = 0.10  # a runner-up within this of the winner shows as close (opinion)
EP_WIN = 0.05  # expert parallel goes first where it beats tensor parallel by more than this; below is noise (opinion)
DEFAULT_RULE: dict[tuple[str, bool], dict] = {
    (g, moe): {"span": 8, "close": ()} for g in GOALS for moe in (False, True)
}
EVIDENCE = Path(__file__).resolve().parents[2] / "docs/spikes/te/vllm-layout.json"


def _measured(x: dict) -> bool:
    """A layout with both loads measured (a start that failed, or a run cut short, has neither or one)."""
    return bool((x.get("low") or {}).get("p50_ms") and (x.get("high") or {}).get("tok_s"))


def _metric(x: dict, goal: str) -> float:
    """A measured layout's number for `goal`: latency's low-load p50 (lower is better), else high-load tokens/s."""
    return x["low"]["p50_ms"] if goal == "latency" else x["high"]["tok_s"]


def _within(x: dict, win: dict, goal: str) -> bool:
    """Whether `x` is within CLOSE of the winner: p50 <= 1.10 x for latency, tokens/s >= 0.90 x for the rest."""
    r = _metric(x, goal) / _metric(win, goal)
    return r <= 1 + CLOSE if goal == "latency" else r >= 1 - CLOSE


def _beats(a: dict, b: dict, goal: str) -> bool:
    """Whether `a` beats `b` on the goal's number by more than EP_WIN."""
    r = _metric(a, goal) / _metric(b, goal)
    return r < 1 - EP_WIN if goal == "latency" else r > 1 + EP_WIN


def derive(evidence: dict) -> dict:
    """The rule the benchmark's evidence sets (pure): per goal and kind (the dense fixture gives moe False, the MoE
    True), over the layouts with both loads measured, the winner's span over the goal's fewest GPUs (at least 1: a
    winner under the goal's KV floor can't be picked, and the fewest is the nearest that can) and the others within
    CLOSE as spans. Latency's winner has the lowest low-load p50; throughput's and cost's the most high-load tokens/s
    (one type at a whole-instance rate, so tokens a dollar follow); balanced's the most tokens/s within BALANCED_P50 of
    the best p50. EP_FIRST: the goals where the MoE's EP 2 beats its TP 2 by more than EP_WIN. A kind with nothing
    measured keeps the default; with nothing measured at all LAYOUT_MEASURED stays empty."""
    rule, ep_first, measured = dict(DEFAULT_RULE), set(), False
    for kind, moe in (("dense", False), ("moe", True)):
        fx = evidence.get("fixtures", {}).get(kind) or {}
        done = [x for x in fx.get("layouts", []) if _measured(x)]
        if not done:
            continue
        measured, best = True, min(x["low"]["p50_ms"] for x in done)
        for goal in GOALS:
            pool = [x for x in done if x["low"]["p50_ms"] <= BALANCED_P50 * best] if goal == "balanced" else done
            win = (min if goal == "latency" else max)(pool, key=lambda x, g=goal: _metric(x, g))
            spans = {x["gpus"] // fx["fewest"][goal] or 1 for x in pool if x is not win and _within(x, win, goal)}
            span = win["gpus"] // fx["fewest"][goal] or 1
            rule[goal, moe] = {"span": span, "close": tuple(sorted(spans - {span}))}
        pair = {x["ep"]: x for x in done if x["gpus"] == 2}
        if moe and len(pair) == 2:
            ep_first |= {g for g in GOALS if _beats(pair[True], pair[False], g)}
    at = f"{evidence['instance_type']}, {evidence['at'][:10]}" if measured else ""
    return {"LAYOUT_RULE": rule, "EP_FIRST": frozenset(ep_first), "LAYOUT_MEASURED": at}


def dense(instance: str, **kw: Any):
    return engine_render(
        CHAT, cfg(**kw), files(DENSE), instance=instance, weights_bytes=DENSE_BYTES, params=DENSE_8B_PARAMS
    )


def moe(instance: str, **kw: Any):
    return engine_render(
        CHAT, cfg(**kw), files(MOE), instance=instance, weights_bytes=31_170_000_000, params=MOE_FP8_PARAMS
    )


def shape(out, instance: str) -> tuple[int, bool, int]:
    """(GPUs a copy, expert parallel, copies an instance)."""
    assert out.layout is not None
    return out.layout.gpus, out.layout.ep, render.per_instance(instance, out.ic)


def refusal(fn, *a, **kw) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        fn(*a, **kw)
    return e.value


def kv_warnings(out, instance: str, goal: str) -> list[str]:
    contract = catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m"))
    got = plan_warnings(DEP, CHAT, out, instance, [], contract, {}, region="us-east-1", goal=goal)
    return [w["message"] for w in got if w["code"] == "vllm-kv-under-target"]


def test_the_measured_rule_splits_an_nvlink_node_by_goal():
    """The p4d benchmark's rule (LAYOUT_RULE, derived from docs/spikes/te/vllm-layout.json): the dense fixture takes
    TP 4 (2 copies) at balanced, throughput and cost, with TP 8 close, and TP 8 at latency; the MoE takes TP 2 at
    balanced, throughput (its fewest) and cost, and 8 copies of 1 GPU at latency, with 2 close."""
    out = dense(P4D)
    assert out.env[TP] == "4" and out.ic == render.gpu_ic(P4D, 4) and render.per_instance(P4D, out.ic) == 2
    assert out.layout is not None and out.layout.fewest == 1 and out.layout.close == (8,) and EP not in out.env
    assert (
        out.layout.why
        == "NVLink between GPUs: goal balanced's best split in the benchmark (ml.p4d.24xlarge, 2026-10-23)"
    )
    assert out.target == 32.0  # 8 in flight a GPU of the copy
    assert [shape(dense(P4D, goal=g), P4D) for g in ("latency", "throughput", "cost")] == [
        (8, False, 1),
        (4, False, 2),
        (4, False, 2),
    ]
    assert [shape(moe(P4D, goal=g), P4D) for g in ("balanced", "latency", "throughput", "cost")] == [
        (2, False, 4),
        (1, False, 8),
        (2, False, 4),
        (2, False, 4),
    ]
    latency = moe(P4D, goal="latency").layout
    assert latency is not None and latency.close == (2,)


def test_pcie_nodes_take_copies(gpubox_home):
    """On PCIe a copy takes the fewest GPUs that fit, whatever the KV target: a shortfall means copies and plan's
    note, never a wider split over PCIe (the lead's ruling; wiki: ml-training/inference-optimization "12.
    Anti-Patterns": tensor parallelism over PCIe)."""
    assert shape(dense(G6E48), G6E48) == (1, False, 8)
    assert shape(dense(G5, goal="cost"), G5) == (1, False, 4)  # 1.5 x refused TP 1 here
    assert shape(dense(G5), G5) == (1, False, 4) and kv_warnings(dense(G5), G5, "balanced")  # 3.0 sequences, under 4
    # N8: a 14B shape at goal throughput. TP 1 holds 7.98 sequences, under 8: counted unrounded, and said rounded down
    fourteen = {
        **SMALL,
        "num_hidden_layers": 40,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 5120,
    }
    one = sizing.size_vllm(fourteen, 29_540_000_000, float((instances.load()[G6E48].gpu or {})["memory_gb"]))
    assert one.kv_tokens is not None and one.concurrency == 8.0 and one.kv_tokens / one.max_model_len < 8  # rounded
    out = engine_render(CHAT, cfg(goal="throughput"), files(fourteen), instance=G6E48, weights_bytes=29_540_000_000)
    assert shape(out, G6E48) == (1, False, 8) and out.layout is not None and out.layout.why == PCIE_WHY
    assert not out.layout.meets and kv_warnings(out, G6E48, "throughput") == [
        "its KV cache holds 7.9 full sequences a GPU, under goal throughput's 8: a type with more GPU memory holds more"
    ]
    # a 70B-class dense shape: 4 L40S hold its weights and 1.6 sequences a GPU, under balanced's 4; never TP 8 here
    big = engine_render(CHAT, cfg(), files(LARGE), instance=G6E48, weights_bytes=141_000_000_000)
    assert shape(big, G6E48) == (4, False, 2) and big.layout is not None and big.layout.fewest == 4
    assert not big.layout.meets and kv_warnings(big, G6E48, "balanced")
    on_nvlink = engine_render(CHAT, cfg(), files(LARGE), instance=P4D, weights_bytes=141_000_000_000)
    assert on_nvlink.layout is not None and on_nvlink.layout.gpus == 8  # NVLink: the span


def test_gpus_pins_the_split():
    one, two, every = (dense(P4D, gpus=g) for g in (1, 2, "all"))
    assert TP not in one.env and render.per_instance(P4D, one.ic) == 8
    assert two.env[TP] == "2" and render.per_instance(P4D, two.ic) == 4
    assert every.env[TP] == "8"
    assert one.layout is not None and one.layout.why == "gpus = 1 in gpubox.toml" and one.layout.close == ()
    assert every.layout is not None and every.layout.why == 'gpus = "all" in gpubox.toml'


def test_a_block_fp8_moe_takes_expert_parallel_where_tensor_parallel_cuts_its_experts():
    out = moe(P4D, gpus=8)
    assert (out.env[EP], out.env[TP], render.per_instance(P4D, out.ic)) == ("true", "8", 1)
    assert out.layout is not None and "partial quantization blocks" in out.layout.why  # 768 / 8 = 96
    default = moe(P4D)  # the measured span 2, where both split it: EP 2 measured within 2 % of TP 2, so not EP_FIRST
    assert EP not in default.env and default.env[TP] == "2" and render.per_instance(P4D, default.ic) == 4
    four = moe(P4D, gpus=4)  # 768 / 4 = 192
    assert (four.env[EP], four.env[TP], render.per_instance(P4D, four.ic)) == ("true", "4", 2)
    two = moe(P4D, gpus=2)  # 384: TP only splits it too, and EP_FIRST is empty
    assert EP not in two.env and two.env[TP] == "2" and render.per_instance(P4D, two.ic) == 4
    two_ep = moe(P4D, gpus=2, engine_args=EP_ON)
    assert (two_ep.env[EP], two_ep.env[TP]) == ("true", "2")
    one = moe(P4D, gpus=1)
    assert TP not in one.env and render.per_instance(P4D, one.ic) == 8
    assert one.size is not None and one.size.concurrency == 5.4


def test_refusals():
    e = refusal(moe, P4D, gpus=4, engine_args=EP_OFF)
    assert e.code == "gpus-dont-split" and e.cause.startswith("gpus = 4: a quantized layer of 768")
    assert e.fix == (
        "set gpus to a size that splits it (1 or 2; 2, 4 or 8 with expert parallel), or remove gpus to let plan pick"
    )
    e = refusal(dense, P4D, engine_args=EP_ON)
    assert (e.code, e.cause) == (
        "expert-parallel-unusable",
        "enable_expert_parallel = true, and it has no experts to spread",
    )
    assert e.fix == "remove enable_expert_parallel from [engine_args]"
    e = refusal(moe, P4D, gpus=1, engine_args=EP_ON)
    assert e.code == "expert-parallel-unusable" and "needs 2 or more GPUs" in e.cause and "128 experts" in e.fix
    graviton = next(t for t, i in instances.load().items() if i.gpu is None and images.vllm_key(t) != "vllm")  # M14
    cpu = Selection("chat", "vllm", "cpu", "r", "t")
    e = refusal(engine_render, cpu, cfg(engine_args=EP_ON), files(SMALL), instance=graviton, weights_bytes=10**9)
    assert e.code == "expert-parallel-unusable" and "vllm-cpu" in e.cause
    tei = Selection("embeddings", "tei", "gpu", "r", "t", pooling="cls")
    bert = {
        "architectures": ["BertModel"],
        "model_type": "bert",
        "hidden_size": 384,
        "torch_dtype": "float16",
        "max_position_embeddings": 512,
    }
    e = refusal(engine_render, tei, cfg(gpus=2), files(bert), instance=P4D, weights_bytes=133_000_000)
    assert (e.code, e.fix) == ("gpus-not-for-engine", "remove gpus: TEI runs on one GPU")
    e = refusal(dense, P4D, gpus=3)
    assert (e.code, e.cause) == ("gpus-dont-split", "gpus = 3: its 32 attention heads don't split over 3")
    assert "(1, 2, 4 or 8)" in e.fix
    # a pin that splits it but doesn't hold it: the size's own refusal, with a fix about the pin ("all" can't go up)
    e = refusal(engine_render, CHAT, cfg(gpus=1), files(LARGE), instance=P4D, weights_bytes=60_000_000_000)
    assert (e.code, e.fix) == ("model-too-large", "raise gpus or remove it")
    e = refusal(engine_render, CHAT, cfg(gpus="all"), files(LARGE), instance=G6, weights_bytes=60_000_000_000)
    assert (e.code, e.fix) == ("model-too-large", "pick a smaller or quantized variant of the model")
    # 2 GPUs split it but are too small, and 4 and 8 don't split it: the refusal names the splits
    odd = {**LARGE, "num_attention_heads": 40, "num_key_value_heads": 10}
    e = refusal(engine_render, CHAT, cfg(), files(odd), instance=P4D, weights_bytes=72_000_000_000)
    assert e.code == "model-too-large" and e.cause.startswith(
        "the model fits ml.p4d.24xlarge only across more GPUs "
        "than 2, and no larger tensor parallel size splits it: "
        "its 10 KV heads don't split over 4;"
    )


def test_the_human_example_fits_a_named_p4d():
    """I1: 256 block-FP8 experts of width 1536, 230.07 GB stored, KV unknown (a hybrid attention list). 1.5 x refused
    it on the A100 type, and TP 8 cuts its experts to 192: expert parallel over all 8 GPUs serves it."""
    weights, params = 230_066_110_464, MOE_BLOCK_FP8_256X1536_PARAMS

    def named(t: str):
        check_fit("org/m", weights, t, cpu_size=weights, family="vllm")
        return engine_render(
            CHAT, cfg(instance_type=t), files(MOE_BLOCK_FP8_256X1536), instance=t, weights_bytes=weights, params=params
        )

    p4d = named(P4D)
    assert (p4d.env[EP], p4d.env[TP], render.per_instance(P4D, p4d.ic)) == ("true", "8", 1)
    assert p4d.size is not None and any("unknown" in n for n in p4d.size.notes)
    assert p4d.layout is not None and p4d.layout.per_gpu is None and p4d.layout.meets
    p5 = named("ml.p5.48xlarge")
    assert p5.layout is not None and (p5.layout.gpus, p5.layout.ep, p5.layout.fewest) == (8, True, 4)
    g7e = named("ml.g7e.24xlarge")  # 1536 / 4 = 384: whole blocks over 4
    assert g7e.env[TP] == "4" and EP not in g7e.env and g7e.layout is not None and g7e.layout.why == PCIE_WHY


def test_a_layout_that_cuts_the_context_misses_the_kv_target(gpubox_home):
    """I4: a layout whose max_model_len is below the longest another keeps doesn't meet the target. On NVLink (here
    with a span of 1) TP 1, cut to 20480, is out, and TP 2 keeps 40960. On PCIe TP 1 stays, cut to 16384, and plan
    says it holds 0.74 sequences of the 32768 asked a GPU; `gpus = 2` keeps 32768."""
    wide, rule = {**DENSE, "num_key_value_heads": 32}, {**LAYOUT_RULE, ("cost", False): {"span": 1, "close": ()}}

    def size_on(n: int) -> sizing.Sizing:
        memory = float((instances.load()[P4D].gpu or {})["memory_gb"])
        return sizing.size_vllm(wide, DENSE_BYTES, memory, cap=40960, gpus=n)

    assert size_on(1).max_model_len == 20480
    layout, size = VllmPlanner(rule).layout(P4D, wide, size_on, goal="cost")
    assert (layout.gpus, layout.meets, size.max_model_len) == (2, True, 40960)
    long = {"max_model_len": 32768}
    out = dense(G5, goal="cost", engine_args=long)
    assert shape(out, G5) == (1, False, 4) and out.size is not None and out.size.max_model_len == 16384
    assert (
        out.layout is not None
        and not out.layout.meets
        and kv_warnings(out, G5, "cost")
        == [
            (
                "its KV cache holds 0.7 full sequences a GPU, under goal cost's 1: a type with more GPU memory holds "
                "more, or set gpus = 2, which keeps the full context"
            )
        ]
    )
    pinned = dense(G5, goal="cost", gpus=2, engine_args=long)
    assert shape(pinned, G5) == (2, False, 2) and pinned.size is not None and pinned.size.max_model_len == 32768
    # a cut pick whose KV gpubox can't size (a sliding window: only the full-attention bound): no KV count to warn
    # with, and the lowered-length note says why
    windowed = {
        **SMALL,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 4096,
        "sliding_window": 4096,
    }
    six = "ml.g6.12xlarge"
    cut = engine_render(CHAT, cfg(engine_args=long), files(windowed), instance=six, weights_bytes=16_000_000_000)
    assert cut.layout is not None and (cut.layout.gpus, cut.layout.meets, cut.layout.per_gpu) == (1, False, None)
    assert cut.size is not None and cut.size.max_model_len == 16384 and kv_warnings(cut, six, "balanced") == []
    assert any(n.startswith("max_model_len lowered from 32768 to 16384") for n in cut.size.notes)


def test_the_kv_target_falls_back_and_says_so(gpubox_home):
    """I5: TP 2 is cut to 4096, TP 4 holds 1.02 sequences a GPU and TP 8 1.38: none holds throughput's 8, so the pick
    is the longest length, then the most KV a GPU, and plan warns (N7)."""
    wide = {**LARGE, "num_key_value_heads": 64}
    out = engine_render(CHAT, cfg(goal="throughput"), files(wide), instance=P4D, weights_bytes=60_000_000_000)
    assert out.layout is not None and out.layout.gpus == 8 and not out.layout.meets
    assert kv_warnings(out, P4D, "throughput") == [
        "its KV cache holds 1.3 full sequences a GPU, under goal throughput's 8: a type with more GPU memory holds more"
    ]
    assert kv_warnings(dense(P4D), P4D, "balanced") == []


def test_the_goal_moves_the_span_when_the_rule_says_so():
    rule = {**DEFAULT_RULE, ("throughput", False): {"span": 1, "close": (8,)}}

    def size_on(n: int) -> sizing.Sizing:
        return sizing.size_vllm(DENSE, DENSE_BYTES, float((instances.load()[P4D].gpu or {})["memory_gb"]), gpus=n)

    layout, size = VllmPlanner(rule).layout(P4D, DENSE, size_on, goal="throughput")
    assert (layout.gpus, instances.gpu_count(P4D) // layout.gpus, layout.close) == (
        1,
        8,
        (8,),
    ) and size.concurrency == 17.1
    assert VllmPlanner(rule).layout(P4D, DENSE, size_on, goal="balanced")[0].gpus == 8  # its own rule


def test_one_gpu_types_are_unchanged():
    out = engine_render(CHAT, cfg(), files(SMALL), instance=G6, weights_bytes=1_500_000_000)
    assert out.layout is not None and out.layout.gpus == 1 and TP not in out.env and EP not in out.env
    assert out.size is not None and out.target == sizing.target(out.size) == 8.0


def test_the_walk_prefers_a_layout_that_meets_at_least_balanceds_floor():
    """N1: every goal but cost wants at least balanced's 4 sequences a GPU; a layout of unknown KV, or no layout (a
    type not rendered), is preferred."""

    def at(per_gpu: float | None) -> Layout:
        return Layout(1, False, 1, True, per_gpu, "")

    assert [VllmPlanner().prefers(at(3.0), g) for g in ("cost", "latency", "balanced", "throughput")] == [
        True,
        False,
        False,
        False,
    ]
    assert (
        VllmPlanner().prefers(at(4.0), "latency")
        and VllmPlanner().prefers(at(4.0), "balanced")
        and not VllmPlanner().prefers(at(4.0), "throughput")
    )
    assert VllmPlanner().prefers(at(None), "throughput") and VllmPlanner().prefers(None, "throughput")
    # plan_deploy's own preference (walk_prefer): vLLM on a GPU only
    short = {"t": at(3.0)}
    assert not walk_prefer(CHAT, "balanced", short)("t") and walk_prefer(CHAT, "balanced", short)("other")
    assert walk_prefer(CHAT, "cost", short)("t")
    tei = Selection("embeddings", "tei", "gpu", "r", "t", pooling="cls")
    assert walk_prefer(Selection("chat", "vllm", "cpu", "r", "t"), "balanced", short)("t")
    assert walk_prefer(tei, "balanced", short)("t")


def test_the_kv_warning_offers_the_span_that_keeps_the_full_context_on_pcie():
    """Task 3: besides a type with more GPU memory, a multi-GPU PCIe type can set gpus = N; a pinned copy, an NVLink
    one and a copy that has the full context offer none."""
    long = {"max_model_len": 32768}
    out = dense(G5, goal="cost", engine_args=long)  # one GPU cuts the context to 16384; two keep 32768
    assert out.layout is not None and (out.layout.gpus, out.layout.full) == (1, 2)
    assert kv_warnings(out, G5, "cost")[0].endswith("holds more, or set gpus = 2, which keeps the full context")
    pinned = dense(G5, goal="cost", gpus=1, engine_args=long)
    assert pinned.layout is not None and pinned.layout.full == 0
    big = engine_render(CHAT, cfg(), files(LARGE), instance=G6E48, weights_bytes=141_000_000_000)
    assert (
        big.layout is not None
        and big.layout.full == 0
        and kv_warnings(big, G6E48, "balanced")[0].endswith("holds more")
    )


def test_the_layout_rule_matches_its_evidence():
    """target's rule is what the benchmark's tracked evidence (docs/spikes/te/vllm-layout.json) derives, else the
    default. After the run: print derive's output for that file and paste it into target.py."""
    want = derive(json.loads(EVIDENCE.read_text(encoding="utf-8"))) if EVIDENCE.exists() else derive({})
    assert want == {"LAYOUT_RULE": LAYOUT_RULE, "EP_FIRST": EP_FIRST, "LAYOUT_MEASURED": LAYOUT_MEASURED}


def test_derive_on_hand_built_evidence():
    """Copies win throughput and TP 8 latency on the dense fixture; on the MoE, EP 2 beats TP 2 on tokens/s by 7.7 %
    and loses on p50, and 1-GPU copies win throughput under its fewest of 2 (span 1). Then the MoE skipped, and nothing
    measured."""

    def at(gpus: int, p50: int, tok: float, ep: bool = False) -> dict:
        return {"gpus": gpus, "ep": ep, "copies": 8 // gpus, "low": {"p50_ms": p50}, "high": {"tok_s": tok}}

    ones = dict.fromkeys(GOALS, 1)
    dense = {"fewest": ones, "layouts": [at(1, 9000, 9000), at(8, 5000, 6000), at(4, 6000, 7000), at(2, 7500, 8500)]}
    moe_at = [at(1, 8000, 7200), at(2, 7000, 6500), at(8, 6000, 5000, True), at(2, 6900, 7000, True)]
    moe = {"fewest": {**ones, "throughput": 2}, "layouts": moe_at}
    evidence = {"at": "2026-10-24T01:02:03+00:00", "instance_type": P4D, "fixtures": {"dense": dense, "moe": moe}}
    got = derive(evidence)
    assert got["LAYOUT_RULE"] == {
        ("latency", False): {"span": 8, "close": ()},
        ("throughput", False): {"span": 1, "close": (2,)},
        ("cost", False): {"span": 1, "close": (2,)},
        ("balanced", False): {"span": 4, "close": ()},  # within 1.2 x the best p50: TP 8 and TP 4; TP 4 has more
        ("latency", True): {"span": 8, "close": ()},
        ("throughput", True): {"span": 1, "close": ()},  # 1 GPU wins under the fewest of 2: 2 is the nearest
        ("cost", True): {"span": 1, "close": (2,)},
        ("balanced", True): {"span": 2, "close": ()},
    }
    assert got["EP_FIRST"] == {"balanced", "throughput", "cost"}
    assert got["LAYOUT_MEASURED"] == "ml.p4d.24xlarge, 2026-10-24"

    def size_on(n: int) -> sizing.Sizing:
        return sizing.size_vllm(DENSE, DENSE_BYTES, float((instances.load()[P4D].gpu or {})["memory_gb"]), gpus=n)

    layout = VllmPlanner(got["LAYOUT_RULE"]).layout(P4D, DENSE, size_on, goal="throughput")[0]
    assert (layout.gpus, layout.close) == (1, (2,))  # the picker reads the spans as derived
    failed = {
        "fewest": moe["fewest"],
        "layouts": [{"gpus": 8, "ep": True, "copies": 1, "failed": "the engine..."}],
        "skipped": [{"gpus": 2, "ep": True, "why": "budget"}],
    }
    skipped = derive({**evidence, "fixtures": {"dense": dense, "moe": failed}})
    assert all(skipped["LAYOUT_RULE"][g, True] == {"span": 8, "close": ()} for g in GOALS)
    assert skipped["LAYOUT_RULE"]["throughput", False] == {"span": 1, "close": (2,)}
    assert skipped["EP_FIRST"] == frozenset() and skipped["LAYOUT_MEASURED"] == "ml.p4d.24xlarge, 2026-10-24"
    nothing = {"LAYOUT_RULE": DEFAULT_RULE, "EP_FIRST": frozenset(), "LAYOUT_MEASURED": ""}
    assert derive({**evidence, "fixtures": {"moe": failed}}) == derive({}) == nothing


def test_the_matrix_changes_k_at_every_step_and_measures_moe_copies():
    """I6 and N3: the MoE's 8 copies x 1 GPU and its same-span pair (TP 2, EP 2) are in; whatever a budget keeps,
    each fixture's run order changes the copies at every step; the budget's cuts at the p4d's rate."""
    assert {("moe", 1, None), ("moe", 2, False), ("moe", 2, True)} <= set(LAYOUTS)
    assert sorted(itertools.chain(*RUN_ORDER.values())) == list(range(1, len(LAYOUTS) + 1))
    assert all(LAYOUTS[p - 1][0] == kind for kind, order in RUN_ORDER.items() for p in order)
    rate, gpus = float(instances.price(P4D, "us-east-1")["usd"]), instances.gpu_count(P4D)
    assert rate == 25.2513
    for budget in range(70):
        kept = layouts_within(budget, rate)
        for order in RUN_ORDER.values():
            copies = [gpus // LAYOUTS[p - 1][1] for p in order if p in kept]
            assert all(a != b for a, b in itertools.pairwise(copies)), (budget, copies)
    assert layouts_within(65, rate) == list(range(1, 9))  # 134 min, $56.4
    assert layouts_within(45, rate) == list(range(1, 7))  # 102 min, $42.9
    assert layouts_within(8, rate) == [1] and layouts_within(7, rate) == []  # 16 + 3 = 19 min, $7.996


def test_every_benchmark_prompt_has_its_own_first_line_and_one_length():
    """I7: vLLM's prefix caching can't answer one call from another's blocks."""
    assert len(prompt(0)) == len(prompt(999_999)) and prompt(0).splitlines()[0] != prompt(999_999).splitlines()[0]
    assert len({prompt(i)[:16] for i in range(1000)}) == 1000


def test_expert_parallel_is_warned_as_never_run_on_sagemaker():
    """Final review M2: a layout with expert parallel plans the warning where no T2 has run it (EP_RUN_ON: the p4d
    benchmark served EP 8 and EP 2 on A100), and one without it plans none."""

    def codes(out, instance):
        contract = catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m"))
        got = plan_warnings(DEP, CHAT, out, instance, [], contract, {}, region="us-east-1", goal="balanced")
        return [w["code"] for w in got]

    p5 = "ml.p5.48xlarge"
    ep = moe(p5, engine_args=EP_ON)
    assert ep.layout is not None and ep.layout.ep and "vllm-ep-not-run" in codes(ep, p5)
    on_p4d = moe(P4D, engine_args=EP_ON)
    assert on_p4d.layout is not None and on_p4d.layout.ep and "vllm-ep-not-run" not in codes(on_p4d, P4D)
    assert "vllm-ep-not-run" not in codes(dense(P4D), P4D)

"""engines/planners: one planner per engine family behind engine_render, and the layout protocol only where a copy
is laid out over the type's GPUs (vLLM, SGLang)."""

from gpubox.contracts import sizing
from gpubox.engines.planners import PLANNERS, EngineFamily, LayoutPlanner, SglangPlanner, VllmPlanner


def test_every_family_has_a_planner_and_only_vllm_and_sglang_lay_a_copy_out():
    assert set(PLANNERS) == set(EngineFamily)
    assert f"{EngineFamily.VLLM}" == "vllm" and PLANNERS.get("vllm") is PLANNERS[EngineFamily.VLLM]
    laid = {f for f, p in PLANNERS.items() if isinstance(p, LayoutPlanner)}
    assert laid == {EngineFamily.VLLM, EngineFamily.SGLANG}


def test_sglang_prefers_a_layout_that_holds_the_weights_on_the_gpus():
    fits, offload = (sizing.SglangLayout(1, 1, None, False, fits, "balanced", "") for fits in (True, False))
    planner = SglangPlanner()
    assert planner.prefers(fits, "balanced") and not planner.prefers(offload, "balanced")
    assert planner.prefers(offload, "cost") and planner.prefers(None, "throughput")
    assert VllmPlanner().prefers(None, "throughput")  # no layout recorded: always

"""A multi-GPU instance type (the human, 2026-10-15: ml.p4d.24xlarge for the LLM and embedding tests): a copy reserves
only the GPUs it needs (1 when the model fits one GPU), vLLM's tensor parallel size is the GPUs reserved, the CPU and
memory reservations follow the GPUs reserved, and the plan says the instance is billed whole. Pure: no AWS call."""

import json
from typing import Any

import pytest

from gpubox import instances
from gpubox.card import view as card_view
from gpubox.card.lines import EngineCard
from gpubox.config import AppConfig
from gpubox.contracts import sizing
from gpubox.contracts.select import Selection
from gpubox.detect.configs import parse
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.instance_walk import check_fit
from gpubox.targets.sagemaker.plan_warnings import billed_whole_warning
from gpubox.targets.sagemaker.target import engine_doc

P4D, G6, G6E48 = "ml.p4d.24xlarge", "ml.g6.xlarge", "ml.g6e.48xlarge"
DEP = "dep-1a2b3c"
AMI = "al2-ami-sagemaker-inference-gpu-3-1"
# config.json fields of a small and of a large full-attention decoder (heads and layers as such configs write them)
SMALL = {
    "architectures": ["XForCausalLM"],
    "model_type": "x",
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 1024,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}
LARGE = {**SMALL, "num_hidden_layers": 80, "num_attention_heads": 64, "hidden_size": 8192}
CHAT = Selection("chat", "vllm", "gpu", "r", "t")


def cfg(**kw: Any) -> AppConfig:
    fields: dict[str, Any] = {
        "deployment": DEP,
        "app": "a",
        "model": "org/m",
        "revision": "r",
        "template": "",
        "target": "sagemaker",
    }
    return AppConfig(**{**fields, **kw})


def files(config: dict):
    return parse({"config.json"}, {"config.json": json.dumps(config).encode()})


def test_the_p4d_entry_is_the_humans_and_its_rate_is_dated_and_billed_whole():
    i = instances.load()[P4D]
    assert (i.arch, i.vcpu, i.cores, i.memory_gib, i.quota_code) == ("amd64", 96, 48, 1152, "L-09F79647")
    assert i.gpu == {
        "count": 8,
        "model": "A100",
        "memory_gb": 40960 * 2**20 / 1e9,
        "bandwidth_gbs": 1555,
        "compute_capability": "8.0",
    }  # EC2's 40 GiB, in GB
    # SageMaker hosting, us-east-1, read from the AWS Pricing API: the rate's own date
    whole = "static us-east-1 rate, for the whole instance (8 GPUs)"
    as_of = instances.data()["rates"]["us-east-1"]["hosting"][P4D]["as_of"]
    assert instances.price(P4D, "us-east-1") == {"usd": 25.2513, "as_of": as_of, "source": whole}
    assert instances.price(G6, "us-east-1")["source"] == "static us-east-1 rate"  # one GPU: nothing more to say
    assert i.tested == ("ray-cuda", "sglang", "tei-cuda", "vllm")  # Ray CUDA apps ran there 2026-11-04


def test_plan_picks_from_every_catalog_type_the_8_gpu_one_included():
    """Decision B (2026-10-22): nothing is named-only; the 8-GPU type is a candidate like any other, and the cheapest
    GPU plan picks on its own is still ml.g6.xlarge."""
    assert P4D in instances.of_accelerator("gpu") and instances.picks("gpu")[0] == G6
    assert not hasattr(instances, "named_only") and not hasattr(instances, "defaults")


def test_the_fit_check_counts_the_gpus_a_copy_may_reserve():
    assert instances.max_gpus(P4D, "vllm") == 8  # tensor parallel
    assert instances.max_gpus(P4D, "tei") == instances.max_gpus(P4D, "ray") == 1  # one device each
    assert (instances.max_gpus(G6, "vllm"), instances.max_gpus("ml.c6i.xlarge", "vllm")) == (1, 0)
    assert instances.fit(30 * 10**9, P4D)["ok"] is False  # one A100: 45 GB with headroom against 42.95 (40 GiB)
    f = instances.fit(30 * 10**9, P4D, gpus=2)
    assert (f["ok"], f["have_gb"], f["against"]) == (True, 85.9, "gpu memory (2 GPUs)")
    assert instances.fit(30 * 10**9, G6, gpus=1)["against"] == "gpu memory"  # unchanged on one GPU


def fix_types(fix: str) -> list[str]:
    return fix.split("fits: ", 1)[1].split(", ")


def test_a_model_that_fits_only_across_gpus_is_refused_on_one_and_told_where_it_fits():
    """vLLM's fix names GPU types only, the cheapest 3 that hold the model across their GPUs, and no admin step:
    nothing is named-only."""
    big = 60 * 10**9
    with pytest.raises(GpuboxError) as e:
        check_fit("org/m", big, G6, cpu_size=2 * big, family="vllm")
    named = fix_types(e.value.fix)
    assert e.value.code == "model-too-large" and len(named) == 3 and "AllowedInstanceTypes" not in e.value.fix
    assert all(instances.load()[t].gpu and instances.fit(big, t, gpus=8)["ok"] for t in named)
    assert named == [t for t in instances.picks("gpu") if t in named]  # cheapest first
    check_fit("org/m", big, P4D, cpu_size=2 * big, family="vllm")  # 90 GB with headroom: 3 of the 8 A100s
    with pytest.raises(GpuboxError) as e:  # TEI and a Ray app run on one device
        check_fit("org/m", big, P4D, cpu_size=2 * big, family="tei")
    assert "42.95 GB" in e.value.cause


def test_a_cpu_types_fix_names_the_cheapest_types_of_either_accelerator_it_fits():
    with pytest.raises(GpuboxError) as e:
        check_fit("org/m", 5 * 10**9, "ml.c6i.xlarge", cpu_size=5 * 10**9)
    named = fix_types(e.value.fix)
    assert named == [t for t in instances.picks("cpu") if instances.fit(5 * 10**9, t)["ok"]][:3], e.value.fix


def test_the_ic_reserves_cpu_and_memory_in_proportion_to_the_gpus():
    """A quarter of each reserved GPU's share of the vCPUs and a 32nd of its share of the memory: on ml.g6.xlarge
    exactly M0's GPU_IC (1 core, 512 MB), on the A100 type 3 cores (vLLM's want for one GPU) and 4608 MB per GPU."""
    assert render.gpu_ic(G6, 1) == render.GPU_IC
    assert render.gpu_ic(P4D, 1) == {
        "NumberOfCpuCoresRequired": 3,
        "MinMemoryRequiredInMb": 4608,
        "NumberOfAcceleratorDevicesRequired": 1,
    }
    assert render.gpu_ic(P4D, 8) == {
        "NumberOfCpuCoresRequired": 24,
        "MinMemoryRequiredInMb": 36864,
        "NumberOfAcceleratorDevicesRequired": 8,
    }
    with pytest.raises(ValueError):
        render.gpu_ic(P4D, 9)
    with pytest.raises(ValueError):
        render.gpu_ic("ml.c6i.xlarge", 1)


def test_tensor_parallel_sizes_are_powers_of_two_that_split_the_heads():
    assert list(sizing.tp_sizes(8)) == [1, 2, 4, 8] and list(sizing.tp_sizes(1)) == [1]
    assert sizing.tp_ok(SMALL, 8) and sizing.tp_ok(SMALL, 2)  # 16 heads, 8 KV heads
    assert not sizing.tp_ok({**SMALL, "num_attention_heads": 12, "num_key_value_heads": 4}, 8)
    assert sizing.tp_ok({**SMALL, "num_key_value_heads": 2}, 8)  # KV heads replicated: 8 is a multiple of 2
    assert not sizing.tp_ok({**SMALL, "num_key_value_heads": 3, "num_attention_heads": 24}, 2)
    assert not sizing.tp_ok({"num_hidden_layers": 2}, 2)  # no head count: no split gpubox can check
    assert sizing.tp_ok({"num_hidden_layers": 2}, 1)


def test_a_quantized_checkpoints_shards_must_align_with_its_group_size():
    """Fix round 1, multigpu-3: vLLM 0.31.1 refuses a TP size whose row-parallel input shard isn't a whole number of
    quant groups (auto_awq.create_weights, marlin_utils, moe_wna16: "The input size is not aligned with the quantized
    weight shape. This can be caused by too large tensor parallel size"). So a group_size in quantization_config also
    needs (intermediate_size / n) % group_size == 0, moe_intermediate_size for a MoE's experts; group_size -1 (one
    group per channel) adds nothing."""
    q = {**LARGE, "intermediate_size": 29568, "quantization_config": {"quant_method": "awq", "group_size": 128}}
    assert sizing.tp_ok(q, 1) and not sizing.tp_ok(q, 2)  # 29568 / 2 = 14784 = 115.5 groups of 128
    assert sizing.tp_ok({**q, "intermediate_size": 28672}, 8)  # 3584 = 28 groups
    assert sizing.tp_ok({**q, "quantization_config": {"quant_method": "gptq", "group_size": -1}}, 2)
    moe = {**q, "intermediate_size": 28672, "moe_intermediate_size": 768}
    assert sizing.tp_ok(moe, 8) is False and sizing.tp_ok(moe, 2)  # 768 / 8 = 96: not 128-aligned; / 2 = 384 is
    ct = {
        **LARGE,
        "intermediate_size": 29568,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 128}}},
        },
    }
    assert not sizing.tp_ok(ct, 2)
    assert sizing.tp_skip_reason(q, 2) == "a quantized layer of 29568 doesn't split into whole groups of 128 over 2"
    assert sizing.tp_skip_reason(q, 1) == ""
    from gpubox.engines.planners import VllmPlanner

    def one_only(n):
        assert n == 1, "no larger size is sized"
        raise GpuboxError("preflight", "model-too-large", "one A100 is too small", "x")

    with pytest.raises(GpuboxError) as e:  # one A100 is too small, and no larger size splits its groups
        VllmPlanner().layout(P4D, {**q, "num_attention_heads": 64}, one_only, goal="balanced")
    assert e.value.code == "model-too-large" and "whole groups of 128" in e.value.cause, e.value.cause


def test_the_attention_output_and_an_fp8_checkpoints_blocks_must_split_whole_too():
    """Fix round 2, N-5. The attention output projection is row-parallel too: its input shard, (heads / n) x head_dim
    (hidden_size / n when they match), must be whole groups. A block-FP8 checkpoint's weight_block_size [block_n,
    block_k] (or compressed-tensors' block_structure) is checked by vLLM 0.31.1 (fp8_utils.validate_fp8_block_shape and
    _moe): every row-parallel input shard by block_k, every column-parallel output shard (the MLP's, an MoE's, and the
    q, k and v heads' with a replicated KV head counted once) by block_n."""
    small = {
        **SMALL,
        "num_attention_heads": 12,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "hidden_size": 768,
        "intermediate_size": 4096,
        "quantization_config": {"quant_method": "gptq", "group_size": 128},
    }
    assert sizing.tp_ok(small, 2)  # o_proj: 6 heads x 64 = 384, 3 groups; the MLP 2048, 16 groups
    assert sizing.tp_skip_reason(small, 4) == "a quantized layer of 768 doesn't split into whole groups of 128 over 4"
    fp8 = {
        **LARGE,
        "intermediate_size": 29568,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    assert sizing.tp_skip_reason(fp8, 2) == "a quantized layer of 29568 doesn't split into whole groups of 128 over 2"
    assert sizing.tp_ok({**fp8, "intermediate_size": 28672}, 8)  # 3584 is 28 blocks; o_proj 1024; q 1024, k and v 128
    narrow = {
        **fp8,
        "intermediate_size": 28672,
        "head_dim": 64,
        "hidden_size": 4096,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 64]},
    }
    assert sizing.tp_ok(narrow, 4)  # k and v: 2 heads x 64 = 128 per GPU
    assert sizing.tp_skip_reason(narrow, 8) == (
        "a block-quantized layer's output shard of 64 isn't whole blocks of 128 at tensor parallel size 8"
    )  # one KV head of 64 per GPU
    ct = {
        **LARGE,
        "intermediate_size": 29568,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {"g": {"weights": {"num_bits": 8, "type": "float", "block_structure": [128, 128]}}},
        },
    }
    assert not sizing.tp_ok(ct, 2) and sizing.tp_ok({**ct, "intermediate_size": 28672}, 8)
    assert sizing.tp_ok({**fp8, "quantization_config": {"quant_method": "fp8"}}, 2)  # per-tensor FP8: no blocks


def test_sizing_across_gpus_pools_their_memory_and_replicates_kv_heads_past_their_count():
    one = sizing.size_vllm(SMALL, 1_500_000_000, 40)
    two = sizing.size_vllm(SMALL, 1_500_000_000, 40, gpus=2)
    # room: 2 x 40 GB x 0.90 - weights - 2 x 1.5 GB of overhead (one per GPU)
    assert two.kv_tokens == int((2 * 40e9 * 0.9 - 1.5e9 - 2 * 1.5e9) // (112 * 1024))
    assert two.kv_tokens is not None and one.kv_tokens is not None and two.kv_tokens > one.kv_tokens
    few = {**SMALL, "num_key_value_heads": 2}
    per = sizing.kv_per_token(few)
    eight = sizing.size_vllm(few, 1_500_000_000, 40, gpus=8)
    assert per is not None and eight.kv_per_token == per * 4  # 8 GPUs over 2 KV heads: each head cached on 4 of them
    with pytest.raises(GpuboxError, match=r"2 x 40.0 GB"):
        sizing.size_vllm(LARGE, 140_000_000_000, 40, gpus=2)


def test_the_decode_estimate_scales_with_the_gpus_and_keeps_the_l4_calibration_on_the_l4():
    s = sizing.size_vllm(SMALL, 1_500_000_000, 40)
    l4 = sizing.non_stream_tokens(s, bandwidth_gbs=1555, calibration=sizing.decode_calibration("L4"))
    a100 = sizing.non_stream_tokens(s, bandwidth_gbs=1555, calibration=sizing.decode_calibration("A100"))
    assert sizing.decode_calibration("L4") == sizing.DECODE_CALIBRATION and sizing.decode_calibration("A100") == 1.0
    assert a100 <= l4  # an unmeasured GPU never gets the L4's measured lift: a lower cap errs safe
    big = sizing.size_vllm(LARGE, 60_000_000_000, 40, gpus=4)
    four = sizing.non_stream_tokens(big, bandwidth_gbs=1555, gpus=4, calibration=1.0)
    assert big.kv_per_token is not None
    kv = big.kv_per_token * sizing.target(big, gpus=4) * big.max_model_len // 2
    per_stream = sizing.DECODE_SHARE * 4 * 1555e9 * sizing.TP_EFFICIENCY / (big.gpu_weights_bytes + kv)
    want = max(sizing.MIN_OUTPUT, min(big.max_model_len, int(per_stream * sizing.NON_STREAM_S)))
    assert sizing.TP_EFFICIENCY == 0.8 and four == want  # multigpu-5: the exact cap, the 0.8 pinned
    assert four < sizing.non_stream_tokens(big, bandwidth_gbs=1555 * 4, calibration=1.0)  # n x one GPU, less 20 %


def test_a_model_that_fits_one_gpu_reserves_one_on_pcie_and_runs_without_tensor_parallel():
    out = engine_render(CHAT, cfg(), files(SMALL), instance=G6E48, weights_bytes=1_500_000_000)
    assert out.ic == render.gpu_ic(G6E48, 1)
    assert "SM_VLLM_TENSOR_PARALLEL_SIZE" not in out.env  # vLLM's default, 1
    doc = engine_doc(out, CHAT)
    assert doc["gpus"] == {"reserved": 1, "instance": 8}
    g6 = engine_render(CHAT, cfg(), files(SMALL), instance=G6, weights_bytes=1_500_000_000)
    assert g6.ic == render.GPU_IC and "gpus" not in engine_doc(g6, CHAT)  # one-GPU types: as before


def test_a_model_too_big_for_one_gpu_reserves_the_gpus_its_layout_takes_with_tp_equal_to_them():
    out = engine_render(CHAT, cfg(), files(LARGE), instance=P4D, weights_bytes=60_000_000_000)
    assert out.layout is not None and (out.layout.gpus, out.layout.fewest) == (8, 4)  # NVLink: one copy of all 8
    assert out.env["SM_VLLM_TENSOR_PARALLEL_SIZE"] == "8"
    four = engine_render(CHAT, cfg(gpus=4), files(LARGE), instance=P4D, weights_bytes=60_000_000_000)
    assert four.ic is not None
    n = four.ic["NumberOfAcceleratorDevicesRequired"]
    assert n == 4  # the fewest that hold its 4 sequences a GPU at balanced: 2 hold 2.1
    assert four.env["SM_VLLM_TENSOR_PARALLEL_SIZE"] == str(n)
    assert four.ic == render.gpu_ic(P4D, n) and four.size is not None and four.size.kv_tokens
    assert engine_doc(four, CHAT)["gpus"] == {"reserved": 4, "instance": 8}


def test_the_tp_search_fits_one_copy_of_the_weights_not_every_staged_variant():
    """Fix round 1, multigpu-1: a repo that stages a second weight variant (a consolidated file beside the shards)
    stages about twice what one copy holds. The TP search checks the fit on the stored bytes engine_render sizes on
    (sizing.stored_bytes: one copy, from the Hub's per-dtype counts), so 24.4 GB of weights stay on one A100 even
    though 49 GB are staged."""
    config = {**LARGE, "num_hidden_layers": 40, "num_attention_heads": 32, "hidden_size": 5120}
    out = engine_render(
        CHAT, cfg(), files(config), instance=P4D, weights_bytes=49_000_000_000, params={"BF16": 12_200_000_000}
    )
    assert out.layout is not None and out.layout.fewest == 1, out.layout
    staged_only = engine_render(CHAT, cfg(), files(config), instance=P4D, weights_bytes=49_000_000_000)
    assert staged_only.layout is not None and staged_only.layout.fewest == 2  # no counts: the staged bytes


def test_a_head_count_no_power_of_two_splits_is_refused_once_one_gpu_is_too_small():
    odd = {**LARGE, "num_attention_heads": 40, "num_key_value_heads": 5}
    with pytest.raises(GpuboxError) as e:
        engine_render(CHAT, cfg(), files(odd), instance=P4D, weights_bytes=60_000_000_000)
    assert e.value.code == "model-too-large" and "attention heads" in e.value.cause


def test_the_tp_search_raises_a_bad_file_at_once_and_the_last_sizes_refusal_past_every_size():
    from gpubox.engines.planners import VllmPlanner

    def bad(_n):
        raise GpuboxError("preflight", "bad-repo-file", "x", "y")

    with pytest.raises(GpuboxError) as e:
        VllmPlanner().layout(P4D, SMALL, bad, goal="balanced")
    assert e.value.code == "bad-repo-file"
    tried = []

    def small_kv(n):
        tried.append(n)
        raise GpuboxError("preflight", "kv-too-small", f"at {n}", "z")

    with pytest.raises(GpuboxError) as e:
        VllmPlanner().layout(P4D, SMALL, small_kv, goal="balanced")
    assert (e.value.code, e.value.cause, tried) == ("kv-too-small", "at 8", [1, 2, 4, 8])

    def on_g6(n: int) -> sizing.Sizing:
        return sizing.size_vllm(SMALL, 15_000_000_000, 24, gpus=n)

    assert VllmPlanner().layout(G6, SMALL, on_g6, goal="balanced")[0].gpus == 1  # one GPU: nothing to split


@pytest.mark.parametrize("family", ["tei", "ray"])
def test_tei_and_a_ray_app_reserve_one_gpu(family, tmp_path):
    sel = Selection(
        "embeddings" if family == "tei" else "custom", family, "gpu", "r", "t", pooling="cls" if family == "tei" else ""
    )
    config = {
        "architectures": ["BertModel"],
        "model_type": "bert",
        "hidden_size": 384,
        "torch_dtype": "float16",
        "max_position_embeddings": 512,
    }
    out = engine_render(sel, cfg(), files(config), instance=P4D, weights_bytes=133_000_000, where=tmp_path)
    assert out.ic == render.gpu_ic(P4D, 1)


def test_a_ray_copy_on_the_a100_type_gets_its_reserved_gpus_and_cores():
    from gpubox.engines import images
    from tests.unit.test_sagemaker_render import inputs

    cuda = images.for_instance(P4D)
    assert cuda.key == "ray-cuda"
    reqs = render.deploy_requests(inputs(instance_type=P4D, engine=cuda, ic=render.gpu_ic(P4D, 1)))
    model = next(r["request"] for r in reqs if r["kind"] == "model")
    env = model["PrimaryContainer"]["Environment"]
    assert (env["GPUBOX_GPUS"], env["GPUBOX_CPUS"]) == ("1", "3")
    ic = next(r["request"] for r in reqs if r["kind"] == "inference-component")
    assert ic["Specification"]["ComputeResourceRequirements"] == render.gpu_ic(P4D, 1)
    # no IC from plan: one GPU's share, never all 8
    plain = render.deploy_requests(inputs(instance_type=P4D, engine=cuda))
    ic = next(r["request"] for r in plain if r["kind"] == "inference-component")
    assert ic["Specification"]["ComputeResourceRequirements"] == render.gpu_ic(P4D, 1)


def test_the_engine_line_says_how_many_of_the_instances_gpus_the_copy_reserves():

    out = engine_render(CHAT, cfg(gpus=4), files(LARGE), instance=P4D, weights_bytes=60_000_000_000)
    doc = {
        "selection": {"task": "chat", "task_reason": "r", "engine_reason": "e", "notes": []},
        "engine": engine_doc(out, CHAT),
    }
    lines = EngineCard.of(doc).lines()
    assert any(x.startswith("engine:") and "4 of the instance's 8 GPUs, tensor parallel 4" in x for x in lines)
    one = engine_render(CHAT, cfg(gpus=1), files(SMALL), instance=P4D, weights_bytes=1_500_000_000)
    lines = EngineCard.of({**doc, "engine": engine_doc(one, CHAT)}).lines()
    assert any(x.startswith("engine:") and "1 of the instance's 8 GPUs" in x and "tensor" not in x for x in lines)
    g6 = engine_render(CHAT, cfg(), files(SMALL), instance=G6, weights_bytes=1_500_000_000)
    assert not any("of the instance's" in x for x in EngineCard.of({**doc, "engine": engine_doc(g6, CHAT)}).lines())


def test_billed_whole_warns_only_when_gpus_sit_idle():
    out = engine_render(CHAT, cfg(), files(SMALL), instance=P4D, weights_bytes=1_500_000_000)
    assert billed_whole_warning(P4D, out, "us-east-1") is None  # 2 copies of 4 GPUs fill the instance
    g6 = engine_render(CHAT, cfg(), files(SMALL), instance=G6, weights_bytes=1_500_000_000)
    assert billed_whole_warning(G6, g6, "us-east-1") is None


# --- the `gpus` key: an own image or a Ray app reserves several or all GPUs of a multi-GPU type
def refusal(fn, *a, **kw) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        fn(*a, **kw)
    return e.value


def test_gpus_parses_round_trips_and_refuses_a_bad_value():
    from pathlib import Path

    from gpubox.config import dump_app, load_app_bytes
    from tests.unit.test_config_v3 import HEAD

    def load(extra: str):
        return load_app_bytes((HEAD + extra).encode(), Path("/apps/x/gpubox.toml"))

    assert load("").gpus is None
    for value in ('"all"', "2"):
        cfg = load(f"gpus = {value}\n")
        assert load_app_bytes(dump_app(cfg).encode(), Path("/apps/x/gpubox.toml")).gpus == cfg.gpus
    for bad in ("0", "-1", "1.5", "true", '"two"', '"ALL"'):
        assert refusal(load, f"gpus = {bad}\n").code == "bad-config"
    v2 = HEAD.replace("v = 3", "v = 2") + "gpus = 2\n"
    assert "need v = 3" in refusal(load_app_bytes, v2.encode(), Path("/apps/x/gpubox.toml")).cause


def test_an_own_image_and_a_ray_app_reserve_the_gpus_gpus_names(tmp_path):
    from gpubox.targets.sagemaker.target import image_render
    from tests.unit.test_image_render import PINNED

    ray = Selection("custom", "ray", "gpu", "r", "t")
    for gpus, n in (("all", 8), (2, 2), (None, 1)):
        c = cfg(gpus=gpus, instance_type=P4D, gpu_ami=AMI)
        img = image_render(PINNED, c, instance=P4D, isolated=True)
        out = engine_render(ray, c, files(SMALL), instance=P4D, weights_bytes=1_000_000, where=tmp_path)
        want = render.gpu_ic(P4D, n)
        assert img.ic == out.ic == want
        assert img.ic is not None
        assert (img.ic["NumberOfCpuCoresRequired"], img.ic["MinMemoryRequiredInMb"]) == (
            max(3, 96 * n // 32),
            max(4608, 1152 * 1024 * n // 256),
        )
    # a Ray app with "all" gets GPUBOX_GPUS = the type's count
    from gpubox.engines import images
    from tests.unit.test_sagemaker_render import inputs

    ic = engine_render(ray, cfg(gpus="all"), files(SMALL), instance=P4D, weights_bytes=1_000_000, where=tmp_path).ic
    reqs = render.deploy_requests(inputs(instance_type=P4D, engine=images.for_instance(P4D), ic=ic))
    env = next(r["request"] for r in reqs if r["kind"] == "model")["PrimaryContainer"]["Environment"]
    assert env["GPUBOX_GPUS"] == "8"
    # an own image on a CPU type keeps the CPU default
    assert image_render(PINNED, cfg(), instance="ml.c6i.xlarge", isolated=True).ic == render.CPU_IC


def test_gpus_is_refused_on_vllm_on_a_cpu_type_and_above_the_types_count():
    from gpubox.targets.sagemaker.instance_walk import check_gpus

    check_gpus(cfg(), "vllm", G6)  # unset: nothing to check
    check_gpus(cfg(gpus="all"), "ray", P4D)
    check_gpus(cfg(gpus=8), "image", P4D)
    check_gpus(cfg(gpus=2), "vllm", P4D)  # vLLM's GPUs a copy (VllmPlanner.layout)
    e = refusal(check_gpus, cfg(gpus=2), "tei", P4D)
    assert (e.cls, e.code, e.fix) == ("preflight", "gpus-not-for-engine", "remove gpus: TEI runs on one GPU")
    for engine in ("ray", "vllm"):
        e = refusal(check_gpus, cfg(gpus="all"), engine, "ml.c6i.xlarge")
        assert (e.cls, e.code) == ("preflight", "gpus-on-cpu") and instances.picks("gpu")[0] in e.fix
    e = refusal(check_gpus, cfg(gpus=9), "image", P4D)
    assert (e.cls, e.code) == ("preflight", "too-many-gpus") and "has 8 GPUs" in e.cause and '"all"' in e.fix


def test_the_fit_check_spreads_a_copy_over_the_reserved_gpus_and_skips_types_with_fewer():
    big = 144 * 10**9  # x1.5 = 216 GB: past one A100 (40 GB), inside 8 (327 GB)
    kw: dict[str, Any] = {"cpu_size": big, "family": "image"}
    assert refusal(check_fit, "org/m", big, P4D, **kw).code == "model-too-large"  # unset: one GPU
    check_fit("org/m", big, P4D, gpus="all", **kw)
    assert refusal(check_fit, "org/m", big, P4D, gpus=4, **kw).code == "model-too-large"  # 4 x 40 GB = 160 GB
    # on a 2-GPU-wanted app the fix names only types with at least 2 GPUs
    e = refusal(check_fit, "org/m", 20 * 10**9, G6, gpus=2, **{**kw, "family": "ray"})
    assert fix_types(e.fix) and all(instances.gpu_count(t) >= 2 for t in fix_types(e.fix))


def test_the_plan_says_gpus_all_reserves_every_gpu_of_the_billed_instance():
    from gpubox.targets.sagemaker.target import image_render
    from tests.unit.test_image_render import PINNED

    def warn(gpus):
        return billed_whole_warning(
            P4D, image_render(PINNED, cfg(gpus=gpus, gpu_ami=AMI), instance=P4D, isolated=True), "us-east-1"
        )

    assert warn("all") is None and warn(2) is None  # 1 copy of 8, 4 copies of 2: no GPU sits idle
    three = warn(3)["message"]
    assert "$25.2513/h" in three and "2 copies on it, 3 GPUs each, and the other 2 sit idle" in three
    five = warn(5)["message"]
    assert "reserves 5 of its 8 GPUs" in five and "other 3 sit idle and are billed too" in five


def test_a_ray_app_or_an_own_image_with_gpus_says_its_code_spreads_the_work_not_tensor_parallel(tmp_path):
    """Trial fixes (a), 2026-10-23: only vLLM splits a copy over its GPUs; for a Ray app or an own image gpubox only
    reserves them, so the engine line says the app's code must spread the work."""
    from gpubox.targets.sagemaker.target import image_render
    from tests.unit.test_image_render import PINNED

    ray, c = Selection("custom", "ray", "gpu", "r", "t"), cfg(gpus="all", instance_type=P4D, gpu_ami=AMI)
    sel = {"task": "custom", "task_reason": "r", "engine_reason": "e", "notes": []}
    for eng in (
        engine_render(ray, c, files(SMALL), instance=P4D, weights_bytes=1_000_000, where=tmp_path),
        image_render(PINNED, c, instance=P4D, isolated=True),
    ):
        (line,) = [
            x
            for x in EngineCard.of({"selection": sel, "engine": engine_doc(eng, ray)}).lines()
            if x.startswith("engine:")
        ]
        assert "(8 of the instance's 8 GPUs; your code must spread the work over them)" in line, line
        assert "parallel" not in line


def test_a_144_gb_ray_app_with_gpus_all_fits_the_8_gpu_type_and_is_recommended_there():
    """Trial fixes (b), 2026-10-23: about 144 GB of weights, task custom, gpus = "all" on ml.p4d.24xlarge: 216 GB
    with the headroom is past one A100 (42.95 GB) and inside 8 (343.6 GB). The recommender counts the GPUs the copy
    reserves, as plan's fit check does, so the type the plan deploys is the pick, not "too small"."""
    from gpubox.detect.configs import RepoFiles
    from gpubox.targets.sagemaker.instance_walk import recommended_rows

    size = 144 * 10**9
    app, ray = cfg(task="custom", gpus="all", instance_type=P4D), Selection("custom", "ray", "gpu", "r", "t")
    check_fit("org/m", size, P4D, cpu_size=2 * size, family="ray", gpus="all")  # the plan deploys there
    rows, note = recommended_rows(app, ray, RepoFiles.EMPTY, size, 2 * size, region="us-east-1", types=[P4D])
    assert note == "" and (rows[0].instance_type, rows[0].feasible) == (P4D, True)
    assert rows[0].reason == "fits (216.0 of 343.6 GB of gpu memory (8 GPUs))"
    # gpubox recommend ranks every default type: a CPU type holds no copy that wants GPUs
    rows, _ = recommended_rows(app, ray, RepoFiles.EMPTY, size, 2 * size, region="us-east-1")
    assert rows[0].feasible and not any(r.feasible for r in rows if r.accelerator == "cpu")
    assert all("GPUs (all wanted)" in r.reason for r in rows if r.accelerator == "cpu")


def test_a_blank_app_with_gpus_is_never_recommended_a_type_short_of_them():
    """Review finding 1: with no model the fit is unknown, but a type with fewer GPUs than `gpus` asks for still fails
    (copy_fit's refusal), as plan refuses it there (too-many-gpus, gpus-on-cpu)."""
    from gpubox.detect.configs import RepoFiles
    from gpubox.targets.prepare import blank_selection
    from gpubox.targets.sagemaker.instance_walk import recommend_for, recommended_rows

    four = cfg(model="", gpus=4, instance_type=P4D)
    rows, _ = recommended_rows(four, blank_selection(four), RepoFiles.EMPTY, 0, 0, region="us-east-1", types=[G6, P4D])
    assert (rows[0].instance_type, rows[0].feasible) == (P4D, True)
    g6 = next(r for r in rows if r.instance_type == G6)
    assert not g6.feasible and g6.reason == "too small: has 0 GB of GPUs (4 wanted)"
    # gpubox recommend with "all" and no type ranks every default type: a CPU type is never the pick
    rows, note = recommend_for(cfg(model="", gpus="all"), None, "us-east-1")
    assert note == "" and rows[0].feasible and rows[0].accelerator == "gpu"
    assert not any(r.feasible for r in rows if r.accelerator == "cpu")


def test_gpus_set_on_a_cpu_type_never_fits_so_no_fix_names_one():
    big = 600 * 10**9
    for family in ("ray", "image"):
        e = refusal(check_fit, "org/m", big, P4D, cpu_size=big, family=family, gpus="all")
        assert e.code == "model-too-large"
        assert fix_types(e.fix) and all(instances.gpu_count(t) >= 1 for t in fix_types(e.fix))


def test_the_renders_refuse_gpus_where_the_plan_would_so_plan_needs_no_second_check(tmp_path):
    from gpubox.detect.configs import RepoFiles
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.target import fit_error, image_render
    from tests.unit.test_image_render import PINNED

    cpu = "ml.c6i.xlarge"
    ray, vllm = Selection("custom", "ray", "cpu", "r", "t"), Selection("chat", "vllm", "gpu", "r", "t")
    assert refusal(image_render, PINNED, cfg(gpus=2), instance=cpu, isolated=True).code == "gpus-on-cpu"
    assert refusal(image_render, PINNED, cfg(gpus=9, gpu_ami=AMI), instance=P4D, isolated=True).code == "too-many-gpus"
    assert (
        refusal(engine_render, ray, cfg(gpus=2), files(SMALL), instance=cpu, weights_bytes=1, where=tmp_path).code
        == "gpus-on-cpu"
    )
    assert refusal(engine_render, vllm, cfg(gpus=2), files(SMALL), instance=cpu, weights_bytes=1).code == "gpus-on-cpu"
    # the named type's own refusal comes before a fit message about memory
    p = DeployPrepared(ray, RepoFiles.EMPTY, tmp_path, {}, None, [], 0)
    assert (
        refusal(fit_error, cfg(gpus="all", instance_type=cpu), p, None, cpu, cpu_size=0, accept=False).code
        == "gpus-on-cpu"
    )
    assert fit_error(cfg(gpus="all"), p, None, cpu, cpu_size=0, accept=False) is None  # not named: the walk goes on


def test_the_card_costs_gpus_all_at_the_whole_instances_rate():
    from gpubox.targets.sagemaker.target import image_render
    from tests.harness.helpers import sample_doc
    from tests.unit.test_image_render import PINNED

    eng = image_render(PINNED, cfg(gpus=5, gpu_ami=AMI), instance=P4D, isolated=True)
    doc = sample_doc(instance_type=P4D)
    doc["price_per_hour"] = instances.price(P4D, "us-east-1")
    doc["warnings"] = [billed_whole_warning(P4D, eng, "us-east-1")]
    lines, recap = card_view.card_lines(doc, None)
    assert any("$25.2513/h" in x for x in [*lines, recap])
    assert any("reserves 5 of its 8 GPUs" in x for x in lines)


def test_vllms_fit_is_its_own_overhead_not_one_and_a_half():
    assert instances.fit(230_066_110_464, P4D, gpus=8, family="vllm")["ok"]
    assert not instances.fit(230_066_110_464, P4D, gpus=8)["ok"]  # 345.1 > 343.6
    assert instances.fit(31_170_895_872, P4D, gpus=1, family="vllm")["ok"]  # 34.29 <= 38.65
    assert not instances.fit(31_170_895_872, P4D, gpus=1)["ok"]
    for t in (G6, "ml.c6i.xlarge"):  # TEI and Ray rows keep weights x 1.5
        assert instances.fit(10**9, t, family="tei") == instances.fit(10**9, t)


def test_max_gpus_honors_vllms_gpus():
    assert instances.max_gpus(P4D, "vllm", 2) == 2
    assert instances.max_gpus(P4D, "vllm", "all") == 8
    assert instances.max_gpus(P4D, "vllm") == 8

"""The checkpoint's quantization as the pinned vLLM reads it (its method and FP4 scheme), and the dtype and GPU rules
its kernels set."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox.contracts.select.request import _gpu_has
from gpubox.contracts.sizing import (
    AUTO,
    QUANT_ACT_DTYPES,
    checkpoint_dtype,
    vllm_dtype,
)
from gpubox.detect import rules
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from gpubox.detect.configs import RepoFiles

# Quantization methods (config.json's quant_method) the pinned vLLM 0.31.1 maps to a kernel the allowlisted GPU (L4,
# compute capability 8.9) runs: its quantization package's method table, each with a minimum capability of 8.0 or
# less (mxfp4.py's is 8.0; modelopt.py's NVFP4 config 7.5). It has no bitsandbytes method; the others are refused, not
# left to crash at start.
VLLM_QUANT = frozenset(
    {"awq", "awq_marlin", "gptq", "gptq_marlin", "fp8", "compressed-tensors", "modelopt", "modelopt_fp4", "mxfp4"}
)
# _normalize_quantization_config: a ModelOpt config (producer.name, or the legacy modelopt_quant_config) gets its
# method from the algo; vLLM raises for any other algo.
MODELOPT_PRODUCER = "modelopt"
MODELOPT_METHODS = {
    "FP8": "modelopt",
    "FP8_PER_CHANNEL_PER_TOKEN": "modelopt",
    "FP8_PB_WO": "modelopt",
    "NVFP4": "modelopt_fp4",
}
# FP4 schemes inside an allowed method (I2, per the pinned vLLM 0.31.1). W4A4 (4-bit float activations too) has native
# kernels on compute capability 10.0 and later (vLLM's SM100 and SM120 CUTLASS FP4 kernels, 12.0 included); on less,
# vLLM runs it with weight-only kernels, so the activations aren't the FP4 the checkpoint was made for. Weight-only FP4
# (W4A16) runs as made on Marlin: NVFP4 from 7.5 (compressed_tensors_w4a4_nvfp4.py with use_a16, modelopt.py's
# W4A16_NVFP4), MXFP4 from 8.0 (mxfp4.py, compressed_tensors_w4a4_mxfp4.py).
W4A4 = "w4a4-fp4"
SCHEME_MIN_CC = {W4A4: (10, 0), "w4a16-mxfp4": (8, 0), "w4a16-nvfp4": (7, 5)}
# vLLM runs bfloat16 from compute capability 8.0 (vllm/platforms/cuda.py at the pinned commit): below it, dtype auto
# serves a bfloat16 checkpoint as float16 (a quality change gpubox never makes silently) and an explicit bfloat16 doesn't
# start (research 2026-10-22-instance-types 4(a)). TEI never serves bfloat16 (engine_env.tei_dtype), so the rule is vLLM's.
BF16_CC = (8, 0)
BF16_FIX = (
    'set dtype = "float16" in [engine_args] (a quality change: plan with --accept-quality-risk), or "float32" '
    "if vLLM refuses float16 for this model (twice the GPU memory); or set instance_type to a GPU type of "
    "compute capability 8.0 or more"
)
SCHEME_NAMES = {
    W4A4: "W4A4 FP4 (4-bit float weights and activations)",
    "w4a16-mxfp4": "weight-only MXFP4",
    "w4a16-nvfp4": "weight-only NVFP4",
}
MODELOPT_FP4 = {"NVFP4": W4A4, "W4A16_NVFP4": "w4a16-nvfp4"}  # modelopt.py LINEAR_ALGOS' FP4 rows
MXFP4_GROUP = 32  # compressed_tensors.py _is_mxfp4; NVFP4's group is 16


def _quant(files: RepoFiles) -> object:
    """The quantization config as the pinned vLLM 0.31.1 finds it (re-review N2; its config utilities' get_config,
    model_arch_config_convertor.py _normalize_quantization_config): config.json's quantization_config, else
    hf_quant_config.json (ModelOpt 0.29 and before), else the older compressed-tensors compression_config; a
    multimodal config's under text_config last (gpubox's rule since phase 1)."""
    config = files.config
    for q in (
        config.get("quantization_config"),
        files.docs.get("hf_quant_config.json"),
        config.get("compression_config"),
    ):
        if q is not None:
            return q
    return rules.text_quant(config)


def quant_method(files: RepoFiles) -> str:
    """The quant_method vLLM 0.31.1 uses: ModelOpt's, from producer.name (or the legacy modelopt_quant_config) and the
    algo; else the config's own, lower-cased, compressed_tensors as compressed-tensors. "unknown" for a config that
    isn't a table, names none or names an algo vLLM refuses; "" for an unquantized checkpoint."""
    q = _quant(files)
    if not q:
        return ""
    if not isinstance(q, dict):
        return "unknown"
    producer, nested = q.get("producer"), q.get("quantization")
    nested = nested if isinstance(nested, dict) else {}
    if (isinstance(producer, dict) and producer.get("name") == MODELOPT_PRODUCER) or "modelopt_quant_config" in nested:
        algo = nested.get("quant_algo")
        if algo is not None:  # vLLM raises "Unknown ModelOpt quant algo" for any other
            return MODELOPT_METHODS.get(str(algo).upper(), "unknown")
    return str(q.get("quant_method", "unknown")).lower().replace("compressed_tensors", "compressed-tensors")


def _fp4(group: object) -> str:
    """A compressed-tensors config group's FP4 scheme (compressed_tensors.py _get_scheme_from_parts): 4-bit float
    weights are W4A4 when the activations are quantized too, else weight-only, MXFP4 at group size 32, NVFP4 at 16."""
    w = group.get("weights") if isinstance(group, dict) else None
    if not (isinstance(w, dict) and w.get("num_bits") == 4 and w.get("type") == "float"):
        return ""
    if isinstance(group, dict) and group.get("input_activations") is not None:
        return W4A4
    return "w4a16-mxfp4" if w.get("group_size") == MXFP4_GROUP else "w4a16-nvfp4"


def quant_scheme(files: RepoFiles) -> str:
    """The FP4 scheme inside the method, from quantization_config's own fields as the pinned vLLM reads them: the
    mxfp4 method; modelopt's quant_algo (on the table or under "quantization", upper-cased; NVFP4 with no input
    activations in any config group is W4A16, modelopt.py), or MIXED_PRECISION's per-layer algos; compressed-tensors'
    config groups. The one needing the newest GPU wins; "" when none of SCHEME_MIN_CC applies."""
    q = _quant(files)
    q = q if isinstance(q, dict) else {}
    method = quant_method(files)
    groups = q.get("config_groups")
    groups = list(groups.values()) if isinstance(groups, dict) else []
    found = ["w4a16-mxfp4"] if method == "mxfp4" else []
    if method.startswith("modelopt"):
        nested = q.get("quantization")
        source = nested if isinstance(nested, dict) else q
        algo = str(source.get("quant_algo", "")).upper()
        layers = source.get("quantized_layers")
        if algo == "MIXED_PRECISION" and isinstance(layers, dict):
            found += [
                MODELOPT_FP4.get(str(v.get("quant_algo", "")).upper(), "")
                for v in layers.values()
                if isinstance(v, dict)
            ]
        elif (
            algo == "NVFP4"
            and groups
            and all(isinstance(g, dict) and g.get("input_activations") is None for g in groups)
        ):
            found.append("w4a16-nvfp4")
        else:
            found.append(MODELOPT_FP4.get(algo, ""))
    if method == "compressed-tensors":
        found += [_fp4(g) for g in groups]
    return max((s for s in found if s), key=lambda s: SCHEME_MIN_CC[s], default="")


def _quant_dtype(method: str, dtype: str, version: str) -> None:
    """Re-review 2 M-b: vLLM refuses to start when the served dtype isn't one the quantization method's kernels take
    (config/vllm.py, sizing.QUANT_ACT_DTYPES), so a declared [engine_args] dtype outside them is refused at plan."""
    takes = QUANT_ACT_DTYPES.get(method)
    if takes is not None and dtype and dtype != AUTO and dtype not in takes:
        raise GpuboxError(
            "preflight",
            "dtype-unsupported",
            f"[engine_args] dtype = {shown(dtype)}, and vLLM {version}'s {method} kernels "
            f"run only in {' or '.join(takes)}, so it wouldn't start",
            "remove [engine_args] dtype: vLLM runs the checkpoint in its kernels' precision",
        )


def _bf16(loaded: RepoFiles, dtype: str, cc: tuple[int, ...], instance_type: str, version: str) -> None:
    """BF16_CC: bfloat16 served (an explicit [engine_args] dtype, else the checkpoint's under vLLM's auto) on a GPU of
    compute capability `cc` below 8.0 is refused (`gpu-no-bf16`), so vLLM never casts it in silence nor fails at start."""
    runs_in = vllm_dtype(loaded.config, dtype, quant_method(loaded)) or checkpoint_dtype(loaded.config)
    if runs_in != "bfloat16" or cc >= BF16_CC:
        return
    what = (
        '[engine_args] dtype = "bfloat16", which vLLM refuses to start with'
        if dtype == "bfloat16"
        else "the checkpoint is bfloat16, which vLLM would serve as float16, a quality change gpubox never makes "
        "silently"
    )
    raise GpuboxError(
        "preflight",
        "gpu-no-bf16",
        f"{what}: vLLM {version} runs bfloat16 only on a GPU of compute capability 8.0 or more, "
        f"and {_gpu_has(instance_type, cc)}",
        BF16_FIX,
    )

"""vLLM sizing at plan (performance study 3.2): how many KV-cache tokens a model's config leaves on the GPU, the
max_model_len that fits, and the default output cap that keeps a non-streaming reply inside SageMaker's 60 s. Pure:
config.json in (after [engine_args] hf_overrides: engine_args.overridden), numbers out.

The formula holds only for full-attention decoders with one K and one V per KV head. Where a windowed or multimodal
model's cache can't be counted exactly, the full-attention formula still bounds it, so it bounds the fit. Where nothing
bounds it (latent, state-space or linear-attention layers, cross-attention over an encoder) the size is "unknown" and
the default cap stays. vLLM itself refuses to start when one sequence doesn't fit, or when max_model_len is above the
length it derives from the model's files, and its image's supervisor restarts it, so the IC would sit in Creating:
plan stays under both, and apply's start watch (Task 10) stops at the first fatal log line otherwise."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox import engines
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Sequence

UTILIZATION = 0.90  # SM_VLLM_GPU_MEMORY_UTILIZATION, set explicitly so the estimate and the engine agree
DEFAULT_CAP = 8192  # product-decisions: reasoning models too, with a consent warning
LENGTH_CEILING = 2**53  # far past any context length, and exact as a float: lengths and factors are held under it
MIN_LEN = 2048  # max_model_len is never lowered below this: a model that can't hold one such sequence is refused
OVERHEAD_MIN = 1.5e9  # activations, CUDA graphs, the runtime (heuristic; PS5 calibrates)
OVERHEAD_SHARE = 0.10
HALF = 2  # bytes per weight or K/V element at a half-precision dtype
FULL = 4  # at float32: kv_cache_dtype "auto" caches at the served dtype
FULL_PRECISION = "float32"
AUTO = "auto"  # [engine_args] dtype's "vLLM decides": gpubox reads it as unset (vllm_dtype)
# The activation dtypes each quantization method gpubox allows takes in the pinned vLLM 0.31.1
# (get_supported_act_dtypes: auto_awq.py:229, auto_gptq.py:178, fp8.py:142, modelopt.py:437 and 760, mxfp4.py:76,
# compressed_tensors.py:113; the method table in quantization/__init__.py). vLLM refuses to start on any other
# (config/vllm.py). select's VLLM_QUANT is these methods.
QUANT_ACT_DTYPES = {
    "awq": ("float16", "bfloat16"),
    "awq_marlin": ("float16", "bfloat16"),
    "gptq": ("float16", "bfloat16"),
    "gptq_marlin": ("float16", "bfloat16"),
    "fp8": ("bfloat16", "float16"),
    "modelopt": ("bfloat16", "float16"),
    "modelopt_fp4": ("bfloat16", "float16"),
    "mxfp4": ("bfloat16",),
    "compressed-tensors": ("float32", "float16", "bfloat16"),
}
# vLLM 0.31.1's length keys, of which it takes the least (model_arch_config_convertor.py derive_max_model_len_and_key);
# model_max derives the rest of its maximum length as it does.
LENGTH_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "seq_length",
    "model_max_length",
    "max_target_positions",
    "max_sequence_length",
    "max_seq_length",
    "seq_len",
)
# vLLM 0.31.1's KV-head keys, the first present wins (get_total_num_kv_heads); none: as many as attention heads.
KV_HEAD_KEYS = ("n_head_kv", "num_kv_heads", "num_key_value_heads", "multi_query_group_num", "num_attention_groups")
# Config keys whose cache the formula neither counts nor bounds: a latent cache (kv_lora_rank), and the per-layer
# kinds of hybrid state-space or linear-attention models under the names vLLM 0.31.1 reads (layers_block_type,
# attn_type_list, and the configs that derive layer kinds from hybrid_override_pattern, full_attention_interval or
# linear_attn_config), whose constant state per sequence isn't K and V.
UNKNOWN_KEYS = (
    "kv_lora_rank",
    "layers_block_type",
    "attn_type_list",
    "hybrid_override_pattern",
    "full_attention_interval",
    "linear_attn_config",
)
UNKNOWN_PREFIXES = ("mamba_",)  # a state-space block's own settings
# layer_types entries whose cache the full formula bounds (it never grows past the window or chunk); any other kind
# than these and full attention is a hybrid layer, unbounded.
FULL_ATTENTION = "full_attention"
WINDOWED = frozenset({"sliding_attention", "chunked_attention"})
# A vision or audio tower: the text model's KV is countable from text_config, the tower's activations and vLLM's
# multimodal cache aren't, so the formula bounds the KV only.
TOWER_KEYS = ("vision_config", "audio_config")
NON_STREAM_S = 55  # SageMaker's 60 s for a non-streaming reply, less a margin
MIN_OUTPUT = 256  # never a default cap below this: such a model is for streaming, and plan says so
DECODE_SHARE = 0.5  # expected share of the bandwidth ceiling (heuristic, perf study 3.2: 50-70%)
# A Graviton copy's memory bandwidth ceiling for decode, GB/s (estimate, not measured: tens of GB/s on a small slice;
# wiki ml-training/inference-optimization's CPU DRAM tier is 25-50 GB/s)
CPU_DECODE_GBS = 40
# Measured over estimated per-stream decode at concurrency 8, from spike V (docs/spikes/te/v.json a.decode: 1017.5
# tok/s over 8 streams of 256-token completions); tests/unit/test_sizing.py pins it to that evidence file. It holds for
# the GPU it was measured on (decode_calibration): on any other (the A100, 2026-10-15) the estimate is DECODE_SHARE's
# alone, a lower rate, so the default output cap errs short of the 60 s, never past it.
DECODE_CALIBRATION = 1.3  # the measured 1.37 rounded DOWN (human, 2026-11-23): an estimate may not over-claim
DECODE_MEASURED_ON = "spike V, measured on ml.g6.xlarge (L4)"
DECODE_MEASURED_GPU = "L4"
# Tensor parallel (2026-10-15): one copy's weights and KV split over n GPUs of one instance, NVLink-connected on the
# 8-GPU type (wiki: ml-training/inference-optimization, "Tensor / Pipeline / Expert Parallelism at Serving Time": TP
# within a node). Each step all-reduces twice per layer, so n GPUs decode at less than n times one's bandwidth:
# TP_EFFICIENCY of it (heuristic), which only lowers the default output cap.
TP_EFFICIENCY = 0.8
TP_MAX = 8  # vLLM's sizes gpubox tries: powers of two up to the instance's GPUs
EXPERT_KEYS = ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
SHARED_KEYS = ("shared_expert_intermediate_size", "shared_intermediate_size")
TARGET_PER_GPU = 8  # the in-flight cap a GPU of a copy carries (perf study 2.4's 8, for one GPU)
KV_SEQS = {"cost": 1, "latency": 2, "balanced": 4, "throughput": 8}  # full sequences per GPU of a copy (opinion)


@dataclass(frozen=True)
class Sizing:
    max_model_len: int
    model_max: int  # the length vLLM derives from the model's files (model_max)
    kv_per_token: int | None  # bytes; None: unknown
    kv_tokens: int | None
    concurrency: float | None  # full-length sequences at once
    gpu_weights_bytes: int
    notes: tuple[str, ...] = ()
    kv_bound: int | None = None  # bytes per token at most, where kv_per_token is unknown but the formula bounds it


def _count(v: object) -> int | None:
    """A positive integer from config.json (untrusted JSON), else None; a JSON true isn't a count."""
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def _length(v: object) -> float | None:
    """A positive length or factor, as vLLM takes it raw: an integer or a finite number (tokenizers write a 1e30
    sentinel), held under LENGTH_CEILING so a 400-digit integer from untrusted JSON can't overflow the arithmetic."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if isinstance(v, float) and not math.isfinite(v):  # an int never goes through a float: a 400-digit one overflows
        return None
    return min(v, LENGTH_CEILING) if v > 0 else None


def _raw(v: object, where: str, *, skip_nonfinite: bool, allow_null: bool = True) -> float | None:
    """A length or factor as vLLM 0.31.1 takes it raw (re-review N4). A null is no value where vLLM skips it
    (`allow_null`); a NaN or infinite float is skipped where vLLM's min passes over it (`skip_nonfinite`). Anything else
    that isn't a positive number (a boolean, a string, zero or less) is a bad-repo-file: vLLM would start on a 1-token
    length or not at all."""
    if v is None and allow_null:
        return None
    if isinstance(v, float) and not math.isfinite(v) and skip_nonfinite:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
        raise _bad_length(where, v)
    if v <= 0:
        raise _bad_length(where, v)
    return min(v, LENGTH_CEILING)


def _bad_length(where: str, v: object) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "bad-repo-file",
        f"{where} is {shown(repr(v))}, not a positive length: the pinned vLLM reads it raw and would refuse to start",
        "pick another revision of the model, or a model whose files name its length",
    )


def text_config(config: dict) -> dict:
    tc = config.get("text_config")
    return tc if isinstance(tc, dict) else config


def _rope_factor(config: dict, caps: engines.VllmCaps) -> float:
    """The RoPE factor vLLM 0.31.1 multiplies the derived length by (config/model.py _get_and_verify_max_len): the
    text config's rope parameters (rope_parameters, else the older rope_scaling the Hub library standardizes into it,
    its legacy "type" read as rope_type), one table per layer type when nested; the last factor of a rope type not in
    caps.rope_unscaled_types (YaRN, LongRoPE and the like leave max_position_embeddings already scaled); none for
    a model type caps.rope_prescaled_model_types names (the text config's, else the config's). A legacy rope type
    vLLM renames (caps.rope_type_renames, patch_legacy_rope_type) is read as renamed. A null factor is 1, as vLLM falls
    back, and so is true, which it multiplies by; any other that isn't a positive number is a bad-repo-file."""
    tc = text_config(config)
    rope = tc.get("rope_parameters")
    rope = rope if isinstance(rope, dict) and rope else tc.get("rope_scaling")
    model_type = str(tc.get("model_type") or config.get("model_type") or "")
    if not isinstance(rope, dict) or any(m in model_type for m in caps.rope_prescaled_model_types):
        return 1.0
    nested = bool(rope) and all(isinstance(v, dict) or v is None for v in rope.values())  # keyed by layer type
    factor: object = 1.0
    for rp in rope.values() if nested else [rope]:
        kind = str(rp.get("rope_type") or rp.get("type") or "default") if isinstance(rp, dict) else ""
        if isinstance(rp, dict) and caps.rope_type_renames.get(kind, kind) not in caps.rope_unscaled_types:
            factor = rp.get("factor", factor)
    if factor is True:  # vLLM multiplies the length by it, x 1, and starts (re-review 2 nit 2); False is x 0
        return 1.0
    n = _raw(factor, "config.json's RoPE factor", skip_nonfinite=False)
    return 1.0 if n is None else float(n)


def model_max(
    config: dict,
    tokenizer_config: dict | None = None,
    encoder_config: dict | None = None,
    *,
    pooling: bool = False,
    image: str = "vllm",
) -> tuple[int, bool]:
    """The maximum length the pinned vLLM 0.31.1 derives from the model's files (I1), exactly as it does
    (model_arch_config_convertor.py derive_max_model_len_and_key, config/model.py get_and_verify_max_len and
    _get_and_verify_max_len), in its order: the least of its length keys on the text config, which a config
    model_max_length replaces; for the pooling runner on absolute position embeddings only, at most
    tokenizer_config.json's model_max_length; vLLM's default when nothing names one; times the RoPE factor; and the
    sentence-encoder config's max_seq_length, replacing all of it. vLLM refuses to start
    above it. With whether a file named it (False: vLLM's default). A model type whose arch-config convertor reads the
    length from a sub-config (caps.length_subconfigs) takes it from there when it names one. A length vLLM would
    refuse to start on is a bad-repo-file (_raw). `image`: the vLLM image's lock key (engines.VllmCaps.load)."""
    caps, tc = engines.VllmCaps.load(image), text_config(config)
    derived = _convertor_length(config, caps)
    if derived is None:
        raw = [_raw(tc.get(k), f"config.json's {k}", skip_nonfinite=True) for k in LENGTH_KEYS]
        found = [n for n in raw if n is not None]
        derived = min(found) if found else math.inf
        if (n := _length(tc.get("model_max_length"))) is not None:
            derived = n  # replaces the least of the others (derive_max_model_len_and_key)
    absolute = pooling and config.get("position_embedding_type") == "absolute"  # get_and_verify_max_len's condition
    tokenizer = tokenizer_config if absolute and isinstance(tokenizer_config, dict) else {}
    if "model_max_length" in tokenizer:  # vLLM's min over a null would raise
        where = "tokenizer_config.json's model_max_length"
        n = _raw(tokenizer["model_max_length"], where, skip_nonfinite=True, allow_null=False)
        derived = derived if n is None else min(derived, n)
    named = derived != math.inf
    derived = (derived if named else caps.max_len_default) * _rope_factor(config, caps)
    enc = encoder_config if isinstance(encoder_config, dict) else {}
    if "max_seq_length" in enc:  # replaces, last (with or without do_lower_case since vllm#60289)
        where = "the sentence-encoder config's max_seq_length"
        derived = _raw(enc["max_seq_length"], where, skip_nonfinite=False, allow_null=False) or derived
        named = True
    return int(derived), named


def _convertor_length(config: dict, caps: engines.VllmCaps) -> float | None:
    """The length a model type's own arch-config convertor reads from a sub-config (such as
    `language_config.max_position_embeddings`, vendored as caps.length_subconfigs), or None: the length keys."""
    sub, key = caps.length_subconfigs.get(str(config.get("model_type") or ""), ("", ""))
    table = config.get(sub) if sub else None
    value = table.get(key) if isinstance(table, dict) else None
    return _raw(value, f"config.json's {sub}.{key}", skip_nonfinite=False)


def unknown_reason(config: dict) -> str:
    """The config key that puts the model outside the exact formula, or "" when the formula counts it."""
    tc = text_config(config)
    for key in UNKNOWN_KEYS:
        if key in config or key in tc:
            return key
    prefixed = next((k for k in (*config, *tc) if k.startswith(UNKNOWN_PREFIXES)), "")
    if prefixed:
        return prefixed
    kinds = tc.get("layer_types")
    if kinds is not None and (not isinstance(kinds, list) or any(k != FULL_ATTENTION for k in kinds)):
        return "layer_types"
    if config.get("is_encoder_decoder") is True or tc.get("is_encoder_decoder") is True:
        return "is_encoder_decoder"
    if tc.get("sliding_window") and tc.get("use_sliding_window", True):
        return "sliding_window"
    return next((k for k in TOWER_KEYS if k in config), "")


def bounded(config: dict) -> bool:
    """Whether the full-attention formula is an upper bound where it isn't exact (M2): windowed or chunked layers
    (their cache never grows past the window; wiki: ml-architectures/attention, "Sliding Window Attention"), or a
    vision or audio tower over a countable text model."""
    reason = unknown_reason(config)
    if reason == "layer_types":
        kinds = text_config(config).get("layer_types")
        return isinstance(kinds, list) and all(k == FULL_ATTENTION or k in WINDOWED for k in kinds)
    return reason in {"sliding_window", *TOWER_KEYS}


def _dtype(config: object) -> str:
    """One config's dtype as the Hub library keeps it: `dtype`, else the older `torch_dtype`."""
    if not isinstance(config, dict):
        return ""
    return str(config.get("dtype") or config.get("torch_dtype") or "")


def checkpoint_dtype(config: dict) -> str:
    """The config's dtype as vLLM 0.31.1 reads it (model_arch_config_convertor.py get_torch_dtype): the config's own,
    else its text config's, vision config's or encoder config's. "" when none names one (vLLM then reads the weights'
    dtype, else assumes float32, and its auto casts both to half)."""
    sub = [text_config(config), config.get("vision_config"), config.get("encoder_config")]
    return next((d for c in (config, *sub) if (d := _dtype(c))), "")


def _method(config: dict) -> str:
    """The quantization method a config names, as select.quant_method normalizes it ("" unquantized); Task 10 passes
    select.quant_method's own, which also reads hf_quant_config.json."""
    tc = text_config(config)
    q = config.get("quantization_config") or config.get("compression_config") or tc.get("quantization_config")
    if not q:
        return ""
    method = str(q.get("quant_method", "unknown")).lower() if isinstance(q, dict) else "unknown"
    return method.replace("compressed_tensors", "compressed-tensors")


def vllm_dtype(config: dict, dtype: str = "", quant: str | None = None) -> str:
    """SM_VLLM_DTYPE as gpubox renders it (re-review N3; Task 10 renders it through engine_args.merge, its one writer):
    [engine_args] dtype when set to a dtype; else "float32" for a float32 config, an explicit "auto" included (vLLM's
    auto would cast it to half, float16 on the pooling runner: a quality change gpubox never makes silently;
    re-review 2 M-a); else "" (unset: vLLM's auto keeps a half-precision config as it is). A quantized checkpoint
    whose method's kernels don't take float32 (QUANT_ACT_DTYPES) is left to vLLM's auto, which runs them at their half
    precision (re-review 2 M-b). `config` is the loaded one (hf_overrides applied), so an override of the dtype is
    what vLLM serves; `quant` is select.quant_method's (None: read from config)."""
    if dtype and dtype != AUTO:
        return dtype
    method = _method(config) if quant is None else quant
    takes = QUANT_ACT_DTYPES.get(method, ())
    if len(takes) == 1:  # one dtype (mxfp4): vLLM's auto may pick another, which its kernels refuse at start
        return takes[0]
    takes_float32 = not method or FULL_PRECISION in takes
    return FULL_PRECISION if checkpoint_dtype(config) == FULL_PRECISION and takes_float32 else ""


# The safetensors dtype names of the float dtypes vLLM's auto may serve as they are (safetensors.torch _TYPES).
WEIGHT_DTYPES = {"F32": FULL_PRECISION, "BF16": "bfloat16", "F16": "float16"}
WIDE = "F64"  # vLLM's auto casts it to half itself (_resolve_auto_dtype: not a supported dtype)


def weights_dtype(params: dict[str, int]) -> str:
    """The checkpoint's own dtype when config.json names none, from the weights: `params` is the Hub API's parameter
    count per safetensors dtype (integer tensors and 8-bit floats aside). float32 when F32 holds most of the float
    parameters; else its one half dtype. Task 10 review M3: vLLM 0.31.1 itself reads the dtype every tensor casts to
    without loss (get_torch_dtype, common_broadcastable_dtype), so a few F32 buffers in a bf16 checkpoint read as
    float32, which its auto then serves at half; gpubox renders a dtype, and float32 would double the weights' bytes
    for no precision the weights have (decode is bandwidth-bound: wiki ml-training/inference-optimization §1). "" when
    it is no dtype gpubox renders: none, float64, or float16 with bfloat16 (neither holds the other)."""
    floats = {d: n for d, n in params.items() if d in WEIGHT_DTYPES or d == WIDE}
    if WIDE in floats:
        return ""
    if floats.get("F32", 0) * 2 > sum(floats.values()):
        return FULL_PRECISION
    half = [d for d in floats if d != "F32"]
    return WEIGHT_DTYPES[half[0]] if len(half) == 1 else ""


def with_weights_dtype(config: dict, params: dict[str, int]) -> dict:
    """config.json as vLLM reads its dtype: with the weights' (weights_dtype) as torch_dtype when it names none."""
    found = weights_dtype(params)
    return {**config, "torch_dtype": found} if found and not checkpoint_dtype(config) else config


HALF_DTYPES = ("float16", "bfloat16")  # checkpoint_dtype's half-precision names: 2 bytes a weight as stored


def cpu_bytes(params: dict[str, int], config: dict, staged: int) -> int:
    """The bytes a CPU copy holds and computes its weights in (Task 16 review I1). Every CPU copy runs float32: a Ray
    copy loads so (serve_runtime.stubs.weights_dtype), and TEI's CPU image runs only float32 (engine_env.tei_dtype). So
    4 x the tensor elements the Hub counts in the weights (`params`: HubMeta.dtypes), whatever dtype they are stored
    in and however many weight variants the repo stages. Every element counts, the integer ones too (re-review I-1):
    a quantized checkpoint's weights are packed integer tensors, which a CPU copy that dequantizes them holds at
    least, so it is never sized by its scales and norms alone; an ordinary model's integer buffers are a few hundred
    elements. Without that count, `staged` (the bytes plan stages: rules.staged_bytes, the weights and the few small
    files beside them) x 4 / the width of the checkpoint's dtype (checkpoint_dtype: 2 for float16 or bfloat16, else
    4). Every CPU-side size check uses it: the speech bound (select.ASR_GPU_BYTES), the CPU fit (instances.run_bytes,
    which never takes less than the staged bytes) and TEI's CPU rate (engine_env.tei_sizes)."""
    elements = sum(params.values())
    if elements:
        return FULL * elements
    return staged * FULL // (HALF if checkpoint_dtype(config) in HALF_DTYPES else FULL)


# A safetensors dtype's name says its bits (F32, BF16, I8, an 8-bit float's F8_...): the stored width of the Hub's count
DTYPE_BITS = re.compile(r"[A-Z]+?(\d+)(?:_\w+)?")


def element_bytes(dtype: str) -> int | None:
    """Bytes an element of a safetensors dtype takes, from its name (BOOL: 1); None for a sub-byte or unknown one."""
    if dtype == "BOOL":
        return 1
    m = DTYPE_BITS.fullmatch(dtype)
    bits = int(m.group(1)) if m else 0
    return bits // 8 if bits >= 8 and bits % 8 == 0 else None


def stored_bytes(params: dict[str, int], staged: int) -> int:
    """The bytes of one copy of the weights as stored (final review F9): the Hub's per-dtype count (HubMeta.dtypes) x
    each dtype's width, so a second weight variant the repo stages beside the shards isn't counted twice. `staged`
    without the count, or when it names a dtype of unknown width."""
    widths = {d: element_bytes(d) for d in params}
    if not params or any(w is None for w in widths.values()):
        return staged
    return sum((widths[d] or 0) * n for d, n in params.items())


def served_float32(config: dict, dtype: str = "", quant: str | None = None) -> bool:
    """Whether vLLM serves the model at float32: only when gpubox renders float32."""
    return vllm_dtype(config, dtype, quant) == FULL_PRECISION


def _kv_heads(tc: dict, heads: int | None) -> int | None:
    if tc.get("multi_query") is True and tc.get("new_decoder_architecture") is not True:
        return 1  # multi-query attention: one KV head (vLLM's convertor for the configs that write it this way)
    return next((n for k in KV_HEAD_KEYS if (n := _count(tc.get(k))) is not None), heads)


FP8_KV = ("fp8", "fp8_e4m3", "fp8_e5m2")  # [engine_args] kv_cache_dtype values that cache an element in 1 byte


def _kv_element(config: dict, dtype: str, quant: str | None, kv_cache_dtype: str) -> int:
    if kv_cache_dtype in FP8_KV:  # final review F6
        return 1
    return FULL if served_float32(config, dtype, quant) else HALF


def full_kv(config: dict, dtype: str = "", quant: str | None = None, kv_cache_dtype: str = "") -> int | None:
    """Bytes of K and V one token takes across the layers if every layer were full attention: 2 x layers x KV heads x
    head size x element bytes (wiki: ml-architectures/attention, "KV-Cache Memory Formula"), from the names vLLM 0.31.1
    reads, at the served dtype (kv_cache_dtype "auto" or unset), or 1 byte for an fp8 kv_cache_dtype (FP8_KV). None
    when the config lacks the counts."""
    tc = text_config(config)
    layers, heads = _count(tc.get("num_hidden_layers")), _count(tc.get("num_attention_heads"))
    kv_heads = _kv_heads(tc, heads)
    hidden = _count(tc.get("hidden_size"))
    head_dim = _count(tc.get("head_dim")) or _count(tc.get("hidden_size_per_head"))
    if head_dim is None and hidden and heads:  # hidden / heads only without a head size (perf study 3.2)
        head_dim = _count(hidden // heads)
    if layers is None or kv_heads is None or head_dim is None:
        return None
    return 2 * layers * kv_heads * head_dim * _kv_element(config, dtype, quant, kv_cache_dtype)


def kv_per_token(config: dict, dtype: str = "", quant: str | None = None, kv_cache_dtype: str = "") -> int | None:
    """full_kv where the formula is exact, else None."""
    return None if unknown_reason(config) else full_kv(config, dtype, quant, kv_cache_dtype)


def tp_sizes(gpus: int):
    """The tensor parallel sizes a copy may take on a type with `gpus` GPUs, fewest first: 1, 2, 4, ... (TP_MAX)."""
    n = 1
    while n <= min(gpus, TP_MAX):
        yield n
        n *= 2


def attention_heads(config: dict) -> tuple[int | None, int | None]:
    """(attention heads, KV heads) of the text model, as full_kv reads them; None where the config lacks one."""
    tc = text_config(config)
    heads = _count(tc.get("num_attention_heads"))
    return heads, _kv_heads(tc, heads)


def quant_group_sizes(config: dict) -> list[int]:
    """The positive group sizes of a quantized checkpoint's quantization_config (gptq's and awq's group_size, or
    compressed-tensors' config_groups' weights), from untrusted JSON; -1 (one group per channel) is none."""
    q = config.get("quantization_config")
    if not isinstance(q, dict):
        return []
    found = [q.get("group_size")]
    groups = q.get("config_groups")
    if isinstance(groups, dict):
        found += [
            g["weights"].get("group_size")
            for g in groups.values()
            if isinstance(g, dict) and isinstance(g.get("weights"), dict)
        ]
    return sorted({g for g in (_count(v) for v in found) if g is not None})


def quant_blocks(config: dict) -> list[tuple[int, int]]:
    """The [block_n, block_k] weight blocks of a block-quantized (FP8) checkpoint: quantization_config's
    weight_block_size, or compressed-tensors' config_groups' weights block_structure, from untrusted JSON."""
    q = config.get("quantization_config")
    if not isinstance(q, dict):
        return []
    found = [q.get("weight_block_size")]
    groups = q.get("config_groups")
    if isinstance(groups, dict):
        found += [
            g["weights"].get("block_structure")
            for g in groups.values()
            if isinstance(g, dict) and isinstance(g.get("weights"), dict)
        ]
    pairs = {(_count(v[0]), _count(v[1])) for v in found if isinstance(v, list) and len(v) == 2}
    return sorted((bn, bk) for bn, bk in pairs if bn is not None and bk is not None)


def _head_dim(tc: dict, heads: int) -> int | None:
    """The text model's head_dim, else hidden_size / heads when that divides; None when neither says."""
    if dim := _count(tc.get("head_dim")):
        return dim
    hidden = _count(tc.get("hidden_size"))
    return hidden // heads if hidden and hidden % heads == 0 else None


def experts(config: dict) -> int | None:
    """The MoE's expert count: the first EXPERT_KEYS count present and positive, None below 2."""
    tc = text_config(config)
    e = next((c for k in EXPERT_KEYS if (c := _count(tc.get(k)))), None)
    return e if e is not None and e >= 2 else None


def ep_skip_reason(config: dict, n: int) -> str:
    """Why expert parallel itself can't run over `n` GPUs, or "": each GPU holds whole experts, so the model needs
    experts and their count must divide by n (2 or more)."""
    count = experts(config)
    if count is None:
        return "it has no experts to spread"
    if n == 1:
        return "expert parallel needs 2 or more GPUs"
    if count % n:
        return f"its {count} experts don't split evenly over {n} GPUs"
    return ""


def tp_skip_reason(config: dict, n: int, *, ep: bool = False) -> str:
    """Why vLLM can't split the model over `n` GPUs, or "" when it can. Its attention heads must divide by n, and its
    KV heads either divide by n or divide n (vLLM replicates a KV head over the GPUs past their count); a config
    without a head count never splits (gpubox can't check it). A quantized checkpoint's row-parallel input shards must
    also be whole quant groups (fix round 1, multigpu-3; fix round 2, N-5): the MLP's (intermediate_size / n), an
    MoE's experts' (moe_intermediate_size / n), its shared experts' and the attention output's ((heads / n) x
    head_dim), by group_size (vLLM 0.31.1 auto_awq.create_weights, marlin_utils, moe_wna16: "The input size is not
    aligned with the quantized weight shape") and by a block-FP8 checkpoint's block_k; and a block-FP8 checkpoint's
    column-parallel output shards (the MLP's, the experts', and the q, k and v heads', a replicated KV head once) by
    its block_n (vLLM 0.31.1 fp8_utils.validate_fp8_block_shape and validate_fp8_block_shape_moe). `ep` (expert
    parallel): each GPU holds whole experts (ep_skip_reason), and their width isn't split."""
    if ep and (why := ep_skip_reason(config, n)):
        return why
    if n == 1:
        return ""
    heads, kv = attention_heads(config)
    if heads is None or heads % n:
        return f"its {heads or 'unknown'} attention heads don't split over {n}"
    if not (kv is None or kv % n == 0 or n % kv == 0):
        return f"its {kv} KV heads don't split over {n}"
    tc = text_config(config)
    dim = _head_dim(tc, heads)
    blocks = quant_blocks(config)
    moe = _count(tc.get("moe_intermediate_size"))
    widths = [_count(tc.get("intermediate_size")), moe]
    if ep:
        # shortcut: an MoE with dense layers of its experts' width and no moe_intermediate_size is checked as all-MoE
        # under expert parallel; vLLM's own check refuses it at start
        widths[1 if moe else 0] = None
    shared = [_count(tc.get(k)) for k in SHARED_KEYS]
    if moe and (n_shared := _count(tc.get("n_shared_experts"))):
        shared.append(moe * n_shared)
    mlp = [s for s in (*widths, *shared) if s]
    rows = [*mlp, *([heads * dim] if dim else [])]
    for size in rows:
        for g in sorted(set(quant_group_sizes(config)) | {bk for _, bk in blocks}):
            if size % n or (size // n) % g:
                return f"a quantized layer of {size} doesn't split into whole groups of {g} over {n}"
    columns = [s // n for s in mlp] + ([heads // n * dim, max((kv or heads) // n, 1) * dim] if dim else [])
    for bn, _ in blocks:
        for shard in columns:
            if shard % bn:
                at = f"at tensor parallel size {n}"
                return f"a block-quantized layer's output shard of {shard} isn't whole blocks of {bn} {at}"
    return ""


def tp_ok(config: dict, n: int, *, ep: bool = False) -> bool:
    """Whether vLLM splits the model over `n` GPUs (tp_skip_reason)."""
    return not tp_skip_reason(config, n, ep=ep)


def kv_copies(config: dict, n: int) -> int:
    """How many GPUs hold each KV head at tensor parallel size `n`: 1 until n passes the KV heads' count."""
    _, kv = attention_heads(config)
    return max(1, n // kv) if kv else 1


def decode_calibration(gpu_model: str) -> float:
    """DECODE_CALIBRATION on the GPU spike V measured it on, 1 (DECODE_SHARE's estimate alone) on any other."""
    return DECODE_CALIBRATION if gpu_model == DECODE_MEASURED_GPU else 1.0


def gpu_weights(
    config: dict, weights_bytes: int, dtype: str = "", *, repo_config: dict | None = None, quant: str | None = None
) -> int:
    """GPU bytes of the weights at the served dtype (M1, re-review N3): an unquantized checkpoint scales by served
    over stored bytes per element. The stored size is the repo's own config's (`repo_config`; the bytes on disk), the
    served one the loaded config's plus [engine_args] dtype (vllm_dtype), so dtype = "float32" doubles a half-precision
    checkpoint and a half-precision dtype halves a float32 one (both eval-gated). Quantized weights stay packed as
    stored (`quant`: select.quant_method's, which also reads hf_quant_config.json; None: the repo config's)."""
    repo = config if repo_config is None else repo_config
    if _method(repo) if quant is None else quant:
        return weights_bytes
    stored = FULL if checkpoint_dtype(repo) == FULL_PRECISION else HALF
    served = FULL if served_float32(config, dtype, quant) else HALF
    return weights_bytes * served // stored


def size_vllm(
    config: dict,
    weights_bytes: int,
    gpu_memory_gb: float,
    *,
    utilization: float = UTILIZATION,
    cap: int = DEFAULT_CAP,
    dtype: str = "",
    tokenizer_config: dict | None = None,
    encoder_config: dict | None = None,
    pooling: bool = False,
    repo_config: dict | None = None,
    quant: str | None = None,
    kv_cache_dtype: str = "",
    gpus: int = 1,
    kv_bytes: int | None = None,
    image: str = "vllm",
) -> Sizing:
    """The sizing for a model. `config` is config.json as vLLM loads it (engine_args.overridden) and `repo_config`
    the repo's own (the stored bytes); `dtype` is [engine_args] dtype ("" unset); `cap` is the user's ([engine_args]
    max_model_len, engine_args.length_cap); the files are RepoFiles.tokenizer_config and RepoFiles.encoder_config;
    `pooling` is the pooling runner (Selection.runner); `quant` is select.quant_method(loaded files);
    `kv_cache_dtype` is [engine_args] kv_cache_dtype (F6: fp8 caches at 1 byte an element). `gpus`: the tensor
    parallel size (each GPU of `gpu_memory_gb`): the weights split over them, each keeps its own runtime overhead,
    and a KV head past their count is cached on more than one (kv_copies), so kv_per_token is the group's.
    `kv_bytes`: the KV cache's room as given (vllm-cpu on a Graviton type: instances.cpu_kv_bytes) in place of the
    GPU's; `image`: the vLLM image's lock key (engines.VllmCaps.load)."""
    weights = gpu_weights(config, weights_bytes, dtype, repo_config=repo_config, quant=quant)
    room = gpus * gpu_memory_gb * 1e9 * utilization - weights - max(gpus * OVERHEAD_MIN, OVERHEAD_SHARE * weights)
    room = room if kv_bytes is None else kv_bytes
    if room <= 0:
        memory = f"{gpus} x {gpu_memory_gb:.1f} GB" if gpus > 1 else f"{gpu_memory_gb:.1f} GB"
        raise GpuboxError(
            "preflight",
            "model-too-large",
            f"the weights ({weights / 1e9:.1f} GB on the GPU) leave no room for the KV cache in {memory} at "
            f"{utilization:.2f} utilization",
            "pick a smaller or quantized variant of the model",
        )
    longest, named = model_max(config, tokenizer_config, encoder_config, pooling=pooling, image=image)
    want = min(cap, longest)
    default = engines.VllmCaps.load(image).max_len_default
    after = () if named else (f"no file names the model's maximum length: planned at vLLM's own {default}",)
    copies = kv_copies(config, gpus)
    per, reason = kv_per_token(config, dtype, quant, kv_cache_dtype), unknown_reason(config)
    per = per * copies if per is not None else None
    bound = full_kv(config, dtype, quant, kv_cache_dtype) if per is None and bounded(config) else None
    bound = bound * copies if bound is not None else None
    if per is None and bound is None:
        why = reason or "config.json lacks the layer and head counts"
        note = f"KV: unknown ({why}), measured at first start"
        return Sizing(want, longest, None, None, None, weights, (note, *after))
    counted = per or bound or 1  # one of them is set
    tokens, length = int(room // counted), want
    while tokens < length and length > MIN_LEN:
        length = max(MIN_LEN, length // 2)
    if tokens < length and bound is not None:  # a bound that doesn't fit isn't a refusal: the real cache is smaller
        note = (
            f"KV: unknown ({reason}); the full-attention bound ({bound} bytes per token) fits only about {tokens} "
            f"tokens, under one {length}-token sequence: measured at first start"
        )
        return Sizing(length, longest, None, None, None, weights, (note, *after), kv_bound=bound)
    if tokens < length:
        raise GpuboxError(
            "preflight",
            "kv-too-small",
            f"the KV cache fits about {tokens} tokens, less than one {length}-token sequence",
            "pick a smaller or quantized variant of the model",
        )
    by = " by the full-attention bound" if bound else ""
    drop = f"max_model_len lowered from {want} to {length}{by}: the KV cache fits {tokens} tokens"
    lowered = () if length == want else (drop,)
    if bound is not None:
        note = (
            f"KV: unknown ({reason}); at most {bound} bytes per token by the full-attention formula, so at least "
            f"{tokens} tokens fit"
        )
        return Sizing(length, longest, None, None, None, weights, (note, *lowered, *after), kv_bound=bound)
    return Sizing(length, longest, per, tokens, round(tokens / length, 1), weights, (*lowered, *after))


def target(sizing: Sizing, gpus: int = 1) -> int:
    """vLLM's in-flight target per copy (perf study 2.4): min(8 x gpus, max(1, floor(0.5 x concurrency))), `gpus`
    when the concurrency is unknown. A node's target is 8 x its GPUs whatever the layout."""
    if sizing.concurrency is None:
        return gpus
    return min(TARGET_PER_GPU * gpus, max(1, int(0.5 * sizing.concurrency)))


def meets_kv(size: Sizing, goal: str, gpus: int, longest: int) -> bool:
    """Whether the copy's KV cache holds KV_SEQS[goal] full sequences per GPU at the longest length wanted, counted
    from kv_tokens: concurrency is rounded, and 7.96 would pass for 8."""
    return size.max_model_len == longest and (
        size.kv_tokens is None or size.kv_tokens / size.max_model_len >= KV_SEQS[goal] * gpus
    )


def non_stream_tokens(
    sizing: Sizing, *, bandwidth_gbs: float, gpus: int = 1, calibration: float = DECODE_CALIBRATION
) -> int:
    """The default output cap (SM_VLLM_OVERRIDE_GENERATION_CONFIG's max_new_tokens): what one stream decodes in
    NON_STREAM_S at the target concurrency, with every sequence at half of max_model_len. Decode is bound by memory
    bandwidth: a step reads the weights once plus every live sequence's KV (perf study 3.2; wiki:
    ml-training/inference-optimization, "1. Mental Model"); expected is DECODE_SHARE of that ceiling, times
    `calibration` (decode_calibration: spike V's on the GPU it measured, else 1). Over `gpus` (tensor parallel) the
    ceiling is theirs together, times TP_EFFICIENCY. The KV bound stands in where the exact KV is unknown (a lower
    cap). A request may still ask for more with max_tokens; it should stream."""
    kv = (sizing.kv_per_token or sizing.kv_bound or 0) * target(sizing, gpus) * sizing.max_model_len // 2
    ceiling = bandwidth_gbs * 1e9 * (gpus * TP_EFFICIENCY if gpus > 1 else 1)
    per_stream = DECODE_SHARE * calibration * ceiling / (sizing.gpu_weights_bytes + kv)
    return max(MIN_OUTPUT, min(sizing.max_model_len, int(per_stream * NON_STREAM_S)))


# SGLang's diffusion sizing (plan Task 4, R5): the staged weights' stored bytes per top-level folder, the DiT being the
# transformer* folders. shortcut: stored bytes count an fp32 DiT double what SGLang serves, so plan may pick more GPU
# memory or FSDP than it needs; upgrade: read each component's dtype from its safetensors header.
FSDP_SHARE = 0.5  # FSDP when the DiT is over this share of one GPU's memory (opinion)
RESIDENT_SHARE = 0.85  # what a replica's weights may take of each GPU; the rest is activations (opinion)
HOST_SHARE = 0.8  # what offloaded weights may take of the instance's memory (opinion)
# speed and manual keep every component on the GPUs, so each GPU must keep this much free of weights for NCCL's
# buffers (one set per process group), the activations and the VAE decode (opinion, ml-review: FSDP all-gathers a
# whole unit's weights before each forward, wiki ml-training/data-parallel; vLLM keeps a tenth back at 0.9 utilization,
# wiki ml-libraries/vllm; an audio+video DiT at 18 GB a 40 GB A100 ran out at 42%, the human's trial 2026-10-24). shortcut: an
# estimate, not each pipeline's measured peak; upgrade: measure the peak per task and resolution on a GPU
SPEED_RESERVE_SHARE, SPEED_RESERVE_MIN = 0.6, 8 * 2**30
HEAD_KEYS = ("num_attention_heads", "n_heads", "num_heads")  # the DiT config's head count, first positive wins
HEAD_DIM_KEYS = ("attention_head_dim", "head_dim")  # the DiT config's head dim; else width / heads (diffusion_size)
WIDTH_KEYS = ("hidden_size", "dim")
# SGLang's FlashAttention head sizes (flash_attn.py:342-343 at v0.5.22): the default backend's only ring-capable kernel
FA_HEAD_DIMS = (32, 64, 96, 128, 160, 192, 224, 256)


@dataclass(frozen=True)
class DiffusionSize:
    total: int  # the staged *.safetensors bytes, as stored
    dit: int  # the transformer* folders' bytes; total // 2 when none is staged (opinion)
    heads: int | None  # the first positive HEAD_KEYS value in transformer/config.json
    head_dim: int | None = None  # the DiT's attention head dim, None when the config doesn't say


@dataclass(frozen=True)
class SglangLayout:
    """An sglang copy's split of its instance (diffusion_layout.sglang_layout): the one copy reserves every GPU, and SGLang runs
    `replicas` engines of `gpus` GPUs each inside it."""

    gpus: int  # a replica's GPUs
    replicas: int  # --dp-size; gpus x replicas GPUs in use; 1 whenever fsdp (I5)
    split: tuple[int, int] | None  # (ulysses, ring) gpubox sets; None: SGLang's own (CFG parallel, then Ulysses)
    fsdp: bool
    fits: bool  # the weights fit on the replica's GPUs (False: offload, warning sglang-offload)
    mode: str  # --performance-mode
    why: str  # the card's reason, one clause
    total: int = 0  # the staged weights' bytes as stored (the offload warning's)
    streams: bool = False  # offloaded with the DiT too big for a GPU: SGLang streams it layer by layer


def diffusion_size(staged: Sequence[tuple[str, int]], dit_config: dict) -> DiffusionSize:
    """The staged files' sizes (pure): only *.safetensors count, and a file's folder is its path's first component."""
    weights = [(p, n) for p, n in staged if p.endswith(".safetensors")]
    total = sum(n for _, n in weights)
    dit = sum(n for p, n in weights if "/" in p and p.startswith("transformer"))
    heads = next((h for k in HEAD_KEYS if (h := _count(dit_config.get(k)))), None)
    head_dim = next((d for k in HEAD_DIM_KEYS if (d := _count(dit_config.get(k)))), None)
    width = next((w for k in WIDTH_KEYS if (w := _count(dit_config.get(k)))), None)
    if head_dim is None and heads and width and width % heads == 0:
        head_dim = width // heads
    return DiffusionSize(total, dit or total // 2, heads, head_dim)


def ring_backend(cc: tuple[int, ...], head_dim: int) -> bool:
    """Whether SGLang's default attention on a GPU of compute capability `cc` is a backend that can ring: FlashAttention
    needs sm80 or later and a head dim in FA_HEAD_DIMS, and sm10x and sm12x default to SDPA or a cuDNN SDPA wrapper, which
    expose no LSE (cuda.py:716-723 and 804-814; layer.py:866-873 refuses them). Ring is off for sm70/75 too (cuda.py:752)."""
    return 8 <= cc[0] <= 9 and head_dim in FA_HEAD_DIMS


def sp_split(heads: int | None, n: int) -> tuple[int, int] | None:
    """The (Ulysses, ring) degrees gpubox sets for a replica of `n` GPUs: None when SGLang's own split is legal (the
    heads unknown, one GPU, or heads that n divides: its Ulysses degree is the replica's GPUs, or half of them beside
    CFG parallel; at 2 GPUs a K/V gather, which splits no heads: server_args.py:1673-1681), else Ulysses the largest
    divisor of n that divides the heads (Ulysses splits heads) and ring the rest (ring splits the sequence, so any
    degree runs)."""
    # shortcut: ring replaces SGLang's auto CFG parallel for CFG models whose heads divide n / 2 (a set Ulysses or ring
    # degree turns it off: multimodal_gen/runtime/server_args/server_args.py:1613-1630 at v0.5.22), upgrade: vendor
    # each sampling class's CFG default (M1)
    if heads is None or n == 1 or heads % n == 0:
        return None
    u = max(d for d in range(1, n + 1) if n % d == 0 and heads % d == 0)
    return u, n // u


def per_gpu(size: DiffusionSize, n: int, fsdp: bool) -> float:
    """The weights' bytes on each GPU of an `n`-GPU replica: the DiT whole (its 1/n under FSDP), and 1/n of the rest."""
    # LOW risk in the rest over n: auto and memory modes keep the encoders off the GPU (server_args.py:984-1003)
    return (size.dit / n if fsdp else size.dit) + (size.total - size.dit) / n

"""vLLM sizing (performance study 3.2): the KV formula on full-attention decoders, "unknown" where it can't count,
and max_model_len lowered only as far as one sequence still fits."""

import json
from pathlib import Path

import pytest

from gpubox import engines, instances
from gpubox.contracts import sizing
from gpubox.contracts.sizing import MIN_LEN, MIN_OUTPUT, kv_per_token, non_stream_tokens, size_vllm, target
from gpubox.errors import GpuboxError
from tests.harness.helpers import DENSE_8B, MOE_BLOCK_FP8_256X1536, MOE_FP8, fixture

SMALL = {
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 1024,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}  # Qwen3-0.6B's fields
EIGHT_B = {**SMALL, "num_hidden_layers": 36, "num_attention_heads": 32, "hidden_size": 4096}  # Qwen3-8B's
V = Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json"


def test_the_kv_formula_counts_k_and_v_per_kv_head():
    assert kv_per_token(SMALL) == 112 * 1024  # 2 x 28 x 8 x 128 x 2 bytes
    assert kv_per_token({**SMALL, "head_dim": None}) == 2 * 28 * 8 * 64 * 2  # hidden / heads, only without head_dim
    assert kv_per_token({k: v for k, v in SMALL.items() if k != "num_key_value_heads"}) == 2 * 28 * 16 * 128 * 2


def test_a_float32_checkpoint_keeps_a_float32_kv_cache_unless_the_user_opts_in():
    """kv_cache_dtype "auto" is the served dtype: a float32 checkpoint served at float32 caches K and V at 4 bytes."""
    fp32 = {**SMALL, "dtype": "float32"}
    del fp32["torch_dtype"]  # the newer Hub library writes `dtype`
    assert kv_per_token(fp32) == 2 * 112 * 1024
    assert kv_per_token(fp32, dtype="bfloat16") == 112 * 1024


def test_the_gpu_weights_are_the_hubs_count_not_every_staged_variant():
    """Final review F9: vLLM loads one copy of the weights, so its GPU sizing reads the Hub's per-dtype parameter
    count x each dtype's width (sizing.stored_bytes) where the Hub has it, not the staged bytes, which hold every
    variant the repo ships (a consolidated file beside the shards); without the count, or with a dtype of unknown
    width, the staged bytes."""
    assert sizing.stored_bytes({"BF16": 1000, "F32": 10}, 99_999) == 2040
    assert sizing.stored_bytes({"I32": 100, "F16": 10}, 99_999) == 420  # packed quantized weights as stored
    assert sizing.stored_bytes({}, 99_999) == 99_999
    assert sizing.stored_bytes({"F4": 1}, 99_999) == 99_999 and sizing.stored_bytes({"WHAT": 1}, 99_999) == 99_999
    assert [sizing.element_bytes(d) for d in ("F64", "F32", "BF16", "F16", "I8", "U8", "BOOL")] == [8, 4, 2, 2, 1, 1, 1]
    assert sizing.element_bytes("F8_" + "E4M3") == 1  # an 8-bit float, by its name's bits


def test_an_fp8_kv_cache_is_sized_at_one_byte_an_element():
    """Final review F6: [engine_args] kv_cache_dtype fp8 (and its e4m3, e5m2 forms) caches K and V at 1 byte, so plan
    fits twice the tokens a half-precision cache does; "auto" is the served dtype's."""
    for fp8 in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        assert kv_per_token(SMALL, kv_cache_dtype=fp8) == 112 * 1024 // 2
    assert kv_per_token(SMALL, kv_cache_dtype="auto") == kv_per_token(SMALL) == 112 * 1024
    half = size_vllm(EIGHT_B, 15_000_000_000, 24)
    fp8 = size_vllm(EIGHT_B, 15_000_000_000, 24, kv_cache_dtype="fp8")
    assert half.kv_per_token is not None and half.kv_tokens is not None and fp8.kv_tokens is not None
    assert fp8.kv_per_token == half.kv_per_token // 2 and fp8.kv_tokens >= 2 * half.kv_tokens - 1


@pytest.mark.parametrize(
    "extra",
    [
        {"kv_lora_rank": 512},
        {"layer_types": ["full", "sliding"]},
        {"sliding_window": 4096},
        {"vision_config": {}},
        {"layers_block_type": ["mamba"]},
        {"is_encoder_decoder": True},
    ],
)
def test_shapes_the_formula_cant_count_are_unknown(extra):
    s = size_vllm({**SMALL, **extra}, 1_500_000_000, 24)
    assert s.kv_per_token is None and s.max_model_len == 8192 and "unknown" in s.notes[0]


def test_full_attention_layer_types_and_an_unused_window_still_count():
    assert kv_per_token({**SMALL, "layer_types": ["full_attention"] * 28}) == 112 * 1024
    assert kv_per_token({**SMALL, "sliding_window": 4096, "use_sliding_window": False}) == 112 * 1024


@pytest.mark.parametrize(
    "bad",
    [
        {"num_hidden_layers": True},
        {"num_hidden_layers": 0},
        {"head_dim": 128.0, "hidden_size": None},
        {"num_hidden_layers": "28"},
    ],
)
def test_counts_that_arent_positive_integers_are_unknown(bad):
    s = size_vllm({**SMALL, **bad}, 1_500_000_000, 24)
    assert s.kv_per_token is None and "lacks the layer and head counts" in s.notes[0]


def test_the_worked_examples():
    small = size_vllm(SMALL, 1_500_000_000, 24)
    assert small.kv_tokens is not None and small.concurrency is not None
    assert small.max_model_len == 8192 and 160_000 < small.kv_tokens < 165_000 and 19 < small.concurrency < 21
    big = size_vllm(EIGHT_B, 16_380_000_000, 24)
    assert big.kv_tokens is not None and big.concurrency is not None
    assert big.max_model_len == 8192 and 23_000 < big.kv_tokens < 25_500 and 2.5 < big.concurrency < 3.5
    assert (target(small), target(big)) == (8, 1)  # perf study 2.4: min(8, max(1, floor(0.5 x concurrency)))


def test_a_short_model_maximum_wins_and_fp32_stays_fp32_unless_the_user_opts_in():
    assert size_vllm({**SMALL, "max_position_embeddings": 2048}, 1_500_000_000, 24).max_model_len == 2048
    speech = {k: v for k, v in SMALL.items() if k != "max_position_embeddings"} | {"max_target_positions": 448}
    assert size_vllm(speech, 1_500_000_000, 24).max_model_len == 448  # a seq2seq decoder's own maximum (R4)
    no_max = size_vllm({**SMALL, "max_position_embeddings": None}, 1_500_000_000, 24)
    assert (no_max.model_max, no_max.max_model_len) == (2048, 2048)  # vLLM's own default when no key names one
    assert any("vLLM's own 2048" in n for n in no_max.notes)
    fp32 = {**SMALL, "torch_dtype": "float32"}
    # served at float32 (no quality change), halved only by the opt-in
    assert size_vllm(fp32, 3_000_000_000, 24).gpu_weights_bytes == 3_000_000_000
    assert size_vllm(fp32, 3_000_000_000, 24, dtype="bfloat16").gpu_weights_bytes == 1_500_000_000


def test_a_multimodal_config_is_read_from_its_text_config():
    vlm = {"text_config": {**SMALL, "max_position_embeddings": 4096}, "vision_config": {}}
    s = size_vllm(vlm, 1_500_000_000, 24)
    assert s.model_max == 4096 and s.max_model_len == 4096 and s.kv_per_token is None


def test_the_length_drops_until_a_sequence_fits_then_refuses():
    # room = 21.6e9 - 1.1 x weights; 147,456 bytes of KV per token for EIGHT_B
    tight = size_vllm(EIGHT_B, 18_800_000_000, 24)  # about 6,240 tokens of KV room: 4096 fits, 8192 doesn't
    assert tight.max_model_len == 4096 and "lowered from 8192" in tight.notes[0]
    with pytest.raises(GpuboxError) as e:
        size_vllm(EIGHT_B, 19_500_000_000, 24)  # about 1,017 tokens: not even one 2048-token sequence
    assert e.value.code == "kv-too-small" and e.value.cls == "preflight"
    with pytest.raises(GpuboxError) as e:
        size_vllm(EIGHT_B, 22_000_000_000, 24)
    assert e.value.code == "model-too-large"


def test_the_length_never_drops_below_the_floor_and_a_short_model_isnt_lowered_past_its_own_maximum():
    odd = size_vllm({**EIGHT_B, "max_position_embeddings": 3000}, 19_200_000_000, 24)  # about 3,250 tokens of room
    assert odd.max_model_len == 3000
    with pytest.raises(GpuboxError) as e:
        size_vllm({**EIGHT_B, "max_position_embeddings": 3000}, 19_400_000_000, 24)  # about 1,700: under the floor
    assert e.value.code == "kv-too-small" and f"{MIN_LEN}-token" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        size_vllm({**EIGHT_B, "max_position_embeddings": 1024}, 19_500_000_000, 24)  # 1,017 tokens: under 1024
    assert e.value.code == "kv-too-small" and "1024-token" in e.value.cause


def test_a_user_cap_is_honoured_below_the_default():
    assert size_vllm(SMALL, 1_500_000_000, 24, cap=4096).max_model_len == 4096


def test_the_non_streaming_output_cap_fits_55_seconds_at_the_target_load():
    small = size_vllm(SMALL, 1_500_000_000, 24)
    big = size_vllm(EIGHT_B, 16_380_000_000, 24)
    a = non_stream_tokens(small, bandwidth_gbs=300)
    b = non_stream_tokens(big, bandwidth_gbs=300)
    assert MIN_OUTPUT <= b < a <= small.max_model_len  # a bigger model decodes slower, so its cap is lower
    assert 1000 < a < 2500 and 300 < b < 700  # the perf study's 3.2 arithmetic, calibrated by spike V
    unknown = size_vllm({**SMALL, "sliding_window": 4096}, 1_500_000_000, 24)
    assert non_stream_tokens(unknown, bandwidth_gbs=300) >= MIN_OUTPUT  # weights only when KV is unknown
    assert non_stream_tokens(big, bandwidth_gbs=10) == MIN_OUTPUT  # never below the floor: such a model streams


def test_the_decode_calibration_follows_spike_v():
    """DECODE_CALIBRATION is spike V's measured per-stream rate at concurrency 8 over this module's estimate for the
    spike's model (SMALL is its config), rounded to 2 places; 1.0 until the spike has run."""
    if not V.exists():
        assert sizing.DECODE_CALIBRATION == 1.0
        return
    measured = json.loads(V.read_text(encoding="utf-8"))["a"]["decode"]["c8_tok_s"] / 8
    s = size_vllm(SMALL, 1_500_000_000, 24)
    assert s.kv_per_token is not None
    kv = s.kv_per_token * 8 * 128  # the spike's 256-token generations: about 128 tokens of context on average
    estimated = sizing.DECODE_SHARE * 300e9 / (s.gpu_weights_bytes + kv)
    # never above the measurement: the figure may be conservative, never optimistic
    assert round(measured / estimated, 2) >= sizing.DECODE_CALIBRATION
    assert sizing.DECODE_MEASURED_ON.endswith("ml.g6.xlarge (L4)")


def plan_len(config, **kw) -> int:
    return size_vllm(config, 1_500_000_000, 24, **kw).max_model_len


def test_the_model_maximum_is_the_least_of_every_length_key_vllm_reads():
    """I1, exactly as the pinned vLLM 0.31.1 derives it (model_arch_config_convertor.py derive_max_model_len_and_key):
    the least of its 9 length keys on the text config, which a config model_max_length then replaces. vLLM refuses
    to start above the derived length, and plan never goes above it."""
    assert plan_len({**SMALL, "max_position_embeddings": 32768, "seq_length": 2048}) == 2048
    only = {k: v for k, v in SMALL.items() if k != "max_position_embeddings"}
    for key in ("max_seq_len", "model_max_length", "max_seq_length", "seq_len", "n_positions", "max_sequence_length"):
        assert plan_len({**only, key: 3000}) == 3000, key
    # a config model_max_length replaces the least of the others, even a larger one (vLLM's rule for such configs)
    assert plan_len({**SMALL, "max_position_embeddings": 4096, "model_max_length": 131072}, cap=131072) == 131072
    vlm = {"text_config": {**SMALL, "max_position_embeddings": 32768, "seq_length": 2048}, "vision_config": {}}
    assert size_vllm(vlm, 1_500_000_000, 24).model_max == 2048


LONG = {**SMALL, "max_position_embeddings": 32768}
TOKENIZER_4K = {"model_max_length": 4096}


def test_a_stale_tokenizer_length_never_shrinks_a_long_context_llm():
    """config/model.py get_and_verify_max_len: vLLM 0.31.1 reads tokenizer_config.json's model_max_length only for the
    pooling runner on absolute position embeddings. A generative model's tokenizer often keeps a stale 2048 or 4096."""
    assert plan_len(LONG, cap=32768, tokenizer_config=TOKENIZER_4K) == 32768
    assert plan_len(LONG, cap=32768, tokenizer_config=TOKENIZER_4K, pooling=True) == 32768  # RoPE positions
    absolute = {**LONG, "position_embedding_type": "absolute"}
    assert plan_len(absolute, cap=32768, tokenizer_config=TOKENIZER_4K) == 32768  # the generate runner


def test_a_pooling_model_on_absolute_positions_is_capped_by_its_tokenizer():
    absolute = {**LONG, "position_embedding_type": "absolute"}
    capped = size_vllm(absolute, 1_500_000_000, 24, cap=32768, tokenizer_config=TOKENIZER_4K, pooling=True)
    assert (capped.model_max, capped.max_model_len) == (4096, 4096)
    sentinel = 1000000000000000019884624838656  # tokenizers write 1e30 for "no limit"
    for odd in (
        {"model_max_length": sentinel},
        {},
        {"model_max_length": float("nan")},
        {"model_max_length": float("inf")},
        {"model_max_length": 10**400},
    ):
        assert plan_len(absolute, cap=32768, tokenizer_config=odd, pooling=True) == 32768  # never a crash
    bare = {k: v for k, v in absolute.items() if k != "max_position_embeddings"}
    assert plan_len(bare, tokenizer_config={"model_max_length": 512}, pooling=True) == 512  # before the default
    assert plan_len(bare, tokenizer_config={"model_max_length": 512}) == 2048  # vLLM's default


def test_the_sentence_encoder_length_replaces_the_derived_one():
    """vLLM 0.31.1 reads the sentence-encoder config when it has max_seq_length, with or without do_lower_case
    (vllm#60289), and its max_seq_length replaces the derived length, last."""
    assert plan_len(LONG, cap=32768, encoder_config={"max_seq_length": 512, "do_lower_case": False}) == 512
    assert plan_len(LONG, cap=32768, encoder_config={"max_seq_length": 512}) == 512
    assert plan_len(LONG, cap=32768, encoder_config={"do_lower_case": True}) == 32768
    short = {**SMALL, "max_position_embeddings": 512}
    assert plan_len(short, cap=32768, encoder_config={"max_seq_length": 4096, "do_lower_case": True}) == 4096


def test_a_model_type_s_length_sub_config_is_read_where_vllm_s_convertor_reads_it():
    """Re-review N4: the model types whose arch-config convertor reads max_position_embeddings from a sub-config
    (vllm.json max_len length_subconfigs, from model_arch_config_convertor.py) take it from there, else the keys."""
    model_type, (sub, key) = next(iter(engines.VllmCaps.load().length_subconfigs.items()))
    typed = {**SMALL, "model_type": model_type, "max_position_embeddings": 32768}
    assert plan_len({**typed, sub: {key: 1024}}, cap=32768) == 1024
    assert plan_len({**typed, sub: {}}, cap=32768) == 32768  # none there: the length keys
    assert plan_len({**SMALL, "max_position_embeddings": 32768, sub: {key: 1024}}, cap=32768) == 32768  # other types


def bad_file(config, **kw) -> str:
    with pytest.raises(GpuboxError) as e:
        size_vllm(config, 1_500_000_000, 24, **kw)
    assert e.value.code == "bad-repo-file" and e.value.cls == "preflight" and e.value.fix
    return e.value.cause


@pytest.mark.parametrize("value", [True, 0, -1, "4096"])
def test_a_length_vllm_would_refuse_to_start_on_is_a_bad_repo_file(value):
    """Re-review N4: vLLM takes the lengths and the RoPE factor raw, so a boolean, a non-positive number or a string
    stops it at start (a 1-token length, or a TypeError); plan refuses the file instead."""
    only = {k: v for k, v in SMALL.items() if k != "max_position_embeddings"}
    assert "max_position_embeddings" in bad_file({**only, "max_position_embeddings": value})
    absolute = {**LONG, "position_embedding_type": "absolute"}
    assert "tokenizer" in bad_file(absolute, tokenizer_config={"model_max_length": value}, pooling=True)
    encoder = {"max_seq_length": value, "do_lower_case": False}
    assert "max_seq_length" in bad_file(LONG, encoder_config=encoder)
    rope = {**SMALL, "rope_parameters": {"rope_type": "linear", "factor": value}}
    if value is True:  # re-review 2 nit 2: vLLM multiplies by it, x 1, and starts
        assert plan_len(rope) == 8192
    elif value != "4096":  # a string factor too, below
        assert "factor" in bad_file(rope)
    model_type, (sub, key) = next(iter(engines.VllmCaps.load().length_subconfigs.items()))
    assert key in bad_file({**SMALL, "model_type": model_type, sub: {key: value}})


def test_the_odd_values_vllm_reads_past_are_read_past():
    assert "factor" in bad_file({**SMALL, "rope_parameters": {"rope_type": "linear", "factor": "4"}})
    assert "tokenizer" in bad_file(
        {**LONG, "position_embedding_type": "absolute"}, tokenizer_config={"model_max_length": None}, pooling=True
    )
    assert plan_len({**SMALL, "max_position_embeddings": None, "seq_length": 4096}) == 4096  # null: no key
    assert plan_len({**LONG, "max_position_embeddings": float("nan")}) == 2048  # vLLM's min skips a NaN
    assert plan_len({**SMALL, "max_position_embeddings": 4096, "model_max_length": float("nan")}) == 4096
    assert "factor" in bad_file({**SMALL, "rope_parameters": {"rope_type": "linear", "factor": float("inf")}})
    assert "factor" in bad_file({**SMALL, "rope_parameters": {"rope_type": "linear", "factor": False}})  # x 0
    assert "max_seq_length" in bad_file(LONG, encoder_config={"max_seq_length": None, "do_lower_case": True})


def test_rope_scaling_extends_the_length_as_vllm_applies_it():
    """config/model.py _get_and_verify_max_len: the derived length times the RoPE factor, except for the rope types
    whose max_position_embeddings is already scaled and the model types vLLM says are (both vendored in vllm.json
    from that function); the older rope_scaling key and its "type" are read as the Hub library standardizes them."""
    base = {**SMALL, "max_position_embeddings": 4096}
    assert plan_len({**base, "rope_scaling": {"type": "linear", "factor": 4.0}}, cap=32768) == 16384
    assert plan_len({**base, "rope_parameters": {"rope_type": "dynamic", "factor": 2.0}}, cap=32768) == 8192
    for kind in sorted(engines.VllmCaps.load().rope_unscaled_types):
        assert plan_len({**base, "rope_parameters": {"rope_type": kind, "factor": 4.0}}, cap=32768) == 4096, kind
    caps = engines.VllmCaps.load()  # re-review N4: a legacy type vLLM renames to an already-scaled one isn't scaled
    legacy = next(
        old
        for old, new in sorted(caps.rope_type_renames.items())
        if new in caps.rope_unscaled_types and old not in caps.rope_unscaled_types
    )
    assert plan_len({**base, "rope_scaling": {"type": legacy, "factor": 4.0}}, cap=32768) == 4096
    nested = {"full_attention": {"rope_type": "linear", "factor": 8.0}, "sliding_attention": {"rope_type": "default"}}
    assert plan_len({**base, "rope_parameters": nested}, cap=65536) == 32768  # per layer type
    prescaled = f"{engines.VllmCaps.load().rope_prescaled_model_types[0]}_text"
    assert plan_len({**base, "model_type": prescaled, "rope_parameters": nested}, cap=65536) == 4096
    assert plan_len({**base, "rope_parameters": {"rope_type": "linear", "factor": None}}, cap=32768) == 4096
    assert plan_len({**base, "rope_parameters": {"rope_type": "linear", "factor": 10**400}}, cap=32768) == 32768
    vlm_typed = {"model_type": prescaled, "text_config": {**base, "rope_parameters": nested}, "vision_config": {}}
    assert size_vllm(vlm_typed, 1_500_000_000, 24, cap=65536).model_max == 4096  # the config's type: text has none
    vlm = {"text_config": {**base, "rope_scaling": {"type": "linear", "factor": 4.0}}, "vision_config": {}}
    assert size_vllm(vlm, 1_500_000_000, 24, cap=32768).model_max == 16384
    bare = {k: v for k, v in SMALL.items() if k != "max_position_embeddings"}
    assert plan_len({**bare, "rope_scaling": {"type": "linear", "factor": 2.0}}, cap=32768) == 4096  # the default x 2


def test_a_float32_opt_in_is_sized_at_float32():
    """M1: [engine_args] dtype = "float32" on a half-precision checkpoint doubles its weights and its KV on the GPU."""
    s = size_vllm(SMALL, 1_500_000_000, 24, dtype="float32")
    assert (s.gpu_weights_bytes, s.kv_per_token) == (3_000_000_000, 2 * 112 * 1024)
    awq = {**SMALL, "torch_dtype": "float16", "quantization_config": {"quant_method": "awq"}}
    assert size_vllm(awq, 1_500_000_000, 24, dtype="float32").gpu_weights_bytes == 1_500_000_000  # packed weights
    with pytest.raises(GpuboxError) as e:
        size_vllm(EIGHT_B, 16_380_000_000, 24, dtype="float32")  # 32.8 GB of float32 weights on a 24 GB GPU
    assert e.value.code == "model-too-large"


def test_the_stored_and_served_dtypes_come_from_their_own_configs():
    """Re-review N3: the bytes on disk are the repo's own config's dtype; what vLLM serves is the loaded config's
    (hf_overrides applied) plus [engine_args] dtype, read as vLLM reads it (dtype over torch_dtype, then the text,
    vision and encoder configs). gpubox renders a float32 config's dtype (sizing.vllm_dtype); an explicit "auto" is
    vLLM's auto, which casts a float32 config to half (config/model.py _resolve_auto_dtype)."""
    loaded = {**EIGHT_B, "torch_dtype": "float32"}  # hf_overrides {"torch_dtype": "float32"} on a bf16 8B
    with pytest.raises(GpuboxError) as e:
        size_vllm(loaded, 16_380_000_000, 24, repo_config=EIGHT_B)  # vLLM would hold 32.8 GB of float32 weights
    assert e.value.code == "model-too-large"
    half = size_vllm(loaded, 16_380_000_000, 24, repo_config=EIGHT_B, dtype="bfloat16")
    assert (half.gpu_weights_bytes, half.kv_per_token) == (16_380_000_000, 147_456)
    # re-review 2 M-a: an explicit "auto" is unset, so a float32 config stays float32 (vLLM's auto would cast it)
    with pytest.raises(GpuboxError) as e:
        size_vllm(loaded, 16_380_000_000, 24, repo_config=EIGHT_B, dtype="auto")
    assert e.value.code == "model-too-large"
    assert (sizing.vllm_dtype(loaded), sizing.vllm_dtype(EIGHT_B), sizing.vllm_dtype(loaded, "auto")) == (
        "float32",
        "",
        "float32",
    )
    assert sizing.vllm_dtype(EIGHT_B, "auto") == ""
    both = {**EIGHT_B, "dtype": "float32"}  # the Hub library keeps dtype when both are set
    assert sizing.checkpoint_dtype(both) == "float32" and sizing.vllm_dtype(both) == "float32"
    assert sizing.checkpoint_dtype({"text_config": {}, "vision_config": {"dtype": "float32"}}) == "float32"
    assert sizing.checkpoint_dtype({"encoder_config": {"torch_dtype": "float16"}}) == "float16"
    fp32 = {**SMALL, "torch_dtype": "float32"}
    served_half = size_vllm({**fp32, "torch_dtype": "bfloat16"}, 3_000_000_000, 24, repo_config=fp32)
    assert served_half.gpu_weights_bytes == 1_500_000_000  # stored at 4 bytes, served at 2
    packed = size_vllm(fp32, 3_000_000_000, 24, quant="compressed-tensors")  # e.g. from hf_quant_config.json
    assert (packed.gpu_weights_bytes, packed.kv_per_token) == (3_000_000_000, 2 * 112 * 1024)  # stored; fp32 KV


def test_a_quantized_checkpoint_runs_at_its_kernels_half_precision():
    """Re-review 2 M-b: vLLM 0.31.1 refuses to start when the served dtype isn't one the quantization method's kernels
    take (config/vllm.py; get_supported_act_dtypes in auto_awq.py, auto_gptq.py, fp8.py, modelopt.py, mxfp4.py).
    Only compressed-tensors takes float32, so for the others gpubox leaves a float32 config to vLLM's auto (half)."""
    fp32 = {**SMALL, "torch_dtype": "float32"}
    awq = {**fp32, "quantization_config": {"quant_method": "awq"}}
    assert sizing.vllm_dtype(awq) == "" and sizing.vllm_dtype(fp32, quant="fp8") == ""
    assert sizing.vllm_dtype({**fp32, "quantization_config": {"quant_method": "compressed-tensors"}}) == "float32"
    assert sizing.vllm_dtype(fp32, quant="compressed-tensors") == "float32" and sizing.vllm_dtype(fp32, quant="") == (
        "float32"
    )
    takes = sizing.QUANT_ACT_DTYPES
    assert set(takes["mxfp4"]) == {"bfloat16"} and "float32" in takes["compressed-tensors"]
    from gpubox.contracts.select import VLLM_QUANT

    assert set(takes) == VLLM_QUANT  # every method select allows has its kernels' dtypes
    s = size_vllm(awq, 1_500_000_000, 24)
    assert (s.gpu_weights_bytes, s.kv_per_token) == (1_500_000_000, 112 * 1024)  # packed weights, half KV


def test_a_single_dtype_quantization_method_runs_at_its_one_dtype():
    """Task 9 re-review 3's carry: mxfp4's kernels take bfloat16 only (mxfp4.py:76), so gpubox renders bfloat16
    whatever the config says. vLLM's auto would start a float16 config at float16, and a float32 one at float16 on
    the pooling runner, and refuse to start either way (config/vllm.py:940-946)."""
    for dtype in ("float16", "float32", "bfloat16", ""):
        cfg = {**SMALL, **({"torch_dtype": dtype} if dtype else {})}
        assert sizing.vllm_dtype(cfg, quant="mxfp4") == sizing.vllm_dtype(cfg, "auto", quant="mxfp4") == "bfloat16"
    assert sizing.vllm_dtype({**SMALL, "quantization_config": {"quant_method": "mxfp4"}}) == "bfloat16"
    assert sizing.vllm_dtype(SMALL, "bfloat16", quant="mxfp4") == "bfloat16"
    assert sizing.vllm_dtype({**SMALL, "torch_dtype": "float16"}, quant="awq") == ""  # two dtypes: vLLM's auto


def test_a_config_without_a_dtype_takes_the_weights_dtype_as_vllm_reads_it():
    """Task 9 re-review 2 M-d: when config.json names no dtype, vLLM 0.31.1 reads the safetensors' own dtypes
    (model_arch_config_convertor.py get_torch_dtype) and takes the one the others cast to without loss
    (torch_utils.common_broadcastable_dtype). The Hub API's per-dtype parameter counts give the same set, so plan sizes
    and renders from it: a float32 checkpoint stays float32."""
    assert sizing.weights_dtype({"I64": 512, "F32": 33_360_000}) == "float32"
    assert sizing.weights_dtype({"BF16": 751_632_384}) == "bfloat16"
    assert sizing.weights_dtype({"F16": 10, "F8_E4M3": 20, "I32": 1}) == "float16"
    # Task 10 review M3: by parameter count, a bf16 checkpoint with a few F32 buffers (norms, rotary tables) is bf16;
    # float32 only when F32 holds most of the float parameters
    assert sizing.weights_dtype({"BF16": 751_632_384, "F32": 65_536}) == "bfloat16"
    assert sizing.weights_dtype({"BF16": 4, "F32": 1}) == "bfloat16"
    assert sizing.weights_dtype({"BF16": 1, "F32": 4}) == "float32"
    assert sizing.weights_dtype({"F16": 3, "BF16": 3, "F32": 1}) == ""  # two half dtypes: neither holds the other
    assert sizing.weights_dtype({"F16": 1, "BF16": 1}) == ""  # neither casts to the other without loss
    assert sizing.weights_dtype({"F64": 1, "F32": 2}) == ""  # vLLM's auto casts float64 itself
    assert sizing.weights_dtype({}) == sizing.weights_dtype({"I8": 3}) == ""
    bare = {k: v for k, v in SMALL.items() if k != "torch_dtype"}  # config.json names no dtype
    assert sizing.with_weights_dtype(bare, {"F32": 1}) == {**bare, "torch_dtype": "float32"}
    assert sizing.with_weights_dtype(SMALL, {"F32": 1}) is SMALL and sizing.with_weights_dtype(bare, {}) is bare
    assert sizing.vllm_dtype(sizing.with_weights_dtype(bare, {"F32": 1})) == "float32" and sizing.vllm_dtype(bare) == ""


@pytest.mark.parametrize("extra", [{"sliding_window": 4096}, {"layer_types": ["full_attention", "sliding_attention"]}])
def test_a_windowed_model_is_fit_by_the_full_attention_bound(extra):
    """M2: a windowed or mixed local/global cache never outgrows the full-attention formula (wiki:
    ml-architectures/attention, "Sliding Window Attention"), so the formula bounds the fit where it can't count."""
    roomy = size_vllm({**SMALL, **extra}, 1_500_000_000, 24)
    assert (roomy.kv_per_token, roomy.kv_bound, roomy.max_model_len) == (None, 112 * 1024, 8192)
    assert "unknown" in roomy.notes[0] and "at most" in roomy.notes[0]
    tight = size_vllm({**EIGHT_B, **extra}, 18_800_000_000, 24)  # the bound fits about 6,240 tokens
    assert tight.max_model_len == 4096 and any("lowered from 8192 to 4096" in n for n in tight.notes)
    over = size_vllm({**EIGHT_B, **extra}, 19_500_000_000, 24)  # the bound fits about 1,017: not a refusal
    assert over.max_model_len == 2048 and any("measured at first start" in n for n in over.notes)
    assert non_stream_tokens(tight, bandwidth_gbs=300) >= MIN_OUTPUT


def test_a_vlm_is_bounded_by_its_text_config():
    vlm = {"text_config": dict(EIGHT_B), "vision_config": {}}
    s = size_vllm(vlm, 18_800_000_000, 24)
    assert s.kv_bound == 147_456 and s.max_model_len == 4096


@pytest.mark.parametrize(
    "kv,want",
    [
        ({"multi_query": True}, 1),
        ({"multi_query": True, "new_decoder_architecture": True, "n_head_kv": 8}, 8),
        ({"n_head_kv": 2}, 2),
        ({"num_kv_heads": 4}, 4),
        ({"multi_query_group_num": 2}, 2),
        ({"num_attention_groups": 4}, 4),
    ],
)
def test_kv_heads_under_the_names_vllm_reads(kv, want):
    """M3: vLLM's own KV-head names (model_arch_config_convertor.py get_total_num_kv_heads), and multi-query."""
    mha = {k: v for k, v in SMALL.items() if k != "num_key_value_heads"}
    assert kv_per_token({**mha, **kv}) == 2 * 28 * want * 128 * 2


def test_the_head_size_vllm_reads_without_head_dim():
    no_dim = {k: v for k, v in SMALL.items() if k != "head_dim"}
    assert kv_per_token({**no_dim, "hidden_size_per_head": 96}) == 2 * 28 * 8 * 96 * 2


@pytest.mark.parametrize(
    "extra",
    [
        {"attn_type_list": [0, 1]},
        {"hybrid_override_pattern": "M*M*"},
        {"full_attention_interval": 4},
        {"linear_attn_config": {"kda_layers": [1]}},
        {"mamba_d_state": 16},
        {"layer_types": ["full_attention", "linear_attention"]},
    ],
)
def test_hybrid_configs_under_the_names_vllm_reads_are_unknown(extra):
    """M4: state-space or linear-attention layers keep a constant state the formula doesn't count, so no bound."""
    s = size_vllm({**SMALL, **extra}, 1_500_000_000, 24)
    assert s.kv_per_token is None and s.kv_bound is None and "unknown" in s.notes[0]


def test_a_cpu_copy_is_sized_in_the_float32_it_runs():
    """Task 16 review I1: every CPU copy computes in float32 (a Ray copy loads so, stubs.weights_dtype; TEI's CPU
    image runs only float32), so the bytes it holds are 4 x the tensor elements the Hub counts in the weights,
    whatever they are stored in and however many weight variants the repo stages. Re-review I-1: every element, the
    integer ones too, since a quantized checkpoint's weights are packed integer tensors (a GPTQ whisper-medium: 758M
    I32 elements beside 65M float ones), which a CPU copy that dequantizes them holds at least; an ordinary model's
    integer buffers are a few hundred elements. Without the count, the staged bytes x 4 / the width of the
    checkpoint's dtype."""
    from gpubox.contracts.sizing import cpu_bytes

    half = {"F16": 240_000_000}
    assert cpu_bytes(half, {}, 484_000_000) == 960_000_000  # stored at half: twice the staged bytes as it runs
    assert cpu_bytes({"BF16": 100, "F32": 20, "F64": 1, "F8_E4M3": 2, "I64": 448, "U8": 9, "BOOL": 1}, {}, 5) == 4 * 581
    assert cpu_bytes({"F32": 65_134_792, "I32": 757_752_832, "I64": 770}, {}, 641_551_965) == 3_291_553_576  # GPTQ
    assert cpu_bytes({"F32": 166_000_000}, {"torch_dtype": "float16"}, 1_001_000_000) == 664_000_000  # two variants
    assert cpu_bytes({}, {"torch_dtype": "float16"}, 500_000_000) == 1_000_000_000  # no count: the config's dtype
    assert cpu_bytes({}, {"dtype": "bfloat16"}, 500_000_000) == 1_000_000_000
    assert cpu_bytes({}, {"text_config": {"torch_dtype": "bfloat16"}}, 500_000_000) == 1_000_000_000
    assert cpu_bytes({}, {"torch_dtype": "float32"}, 500_000_000) == cpu_bytes({}, {}, 500_000_000) == 500_000_000
    assert cpu_bytes({"I32": 10}, {}, 7) == 40  # integer tensors only: each element at 4 bytes all the same


def test_expert_parallel_keeps_whole_experts_and_needs_them_to_divide():
    c = fixture(MOE_FP8)
    quant = "a quantized layer of 768 doesn't split into whole groups of 128 over"
    assert [sizing.tp_skip_reason(c, n) for n in (8, 4, 2)] == [f"{quant} 8", f"{quant} 4", ""]
    assert [sizing.tp_skip_reason(c, n, ep=True) for n in (8, 4, 2)] == ["", "", ""]
    assert "2 or more GPUs" in sizing.tp_skip_reason(c, 1, ep=True)
    assert "60 experts don't split evenly" in sizing.tp_skip_reason({**c, "num_experts": 60}, 8, ep=True)
    assert "no experts" in sizing.tp_skip_reason(fixture(DENSE_8B), 8, ep=True)
    assert sizing.experts(c) == 128 and sizing.experts(fixture(DENSE_8B)) is None
    assert sizing.experts({"num_local_experts": 1}) is None and sizing.tp_ok(c, 2) and not sizing.tp_ok(c, 8)


def test_expert_parallel_on_a_mixtral_style_config_drops_intermediate_size():
    c = MOE_BLOCK_FP8_256X1536
    assert sizing.tp_skip_reason(c, 8) == "a quantized layer of 1536 doesn't split into whole groups of 128 over 8"
    assert sizing.tp_skip_reason(c, 8, ep=True) == ""


def test_shared_experts_split_under_both_modes():
    c = {**fixture(MOE_FP8), "shared_expert_intermediate_size": 704}
    assert "layer of 704 doesn't split" in sizing.tp_skip_reason(c, 2)  # 352 isn't whole 128 blocks
    assert "layer of 704 doesn't split" in sizing.tp_skip_reason(c, 8, ep=True)  # 88 isn't either
    by_count = {**fixture(MOE_FP8), "n_shared_experts": 1}  # moe_intermediate_size x 1 = 768
    assert "layer of 768 doesn't split" in sizing.tp_skip_reason(by_count, 8, ep=True)


def test_the_scaling_target_is_per_gpu_and_unchanged_at_one():
    def sized(concurrency):
        return sizing.Sizing(8192, 8192, None, None, concurrency, 0)

    for c, want in [(None, 1), (0.5, 1), (3, 1), (17.1, 8), (40, 8)]:
        assert sizing.target(sized(c), 1) == want == target(sized(c))
    assert sizing.target(sized(232.5), 8) == 64 and sizing.target(sized(None), 8) == 8


def test_meets_kv_counts_full_sequences_per_gpu_at_the_longest_length():
    p4d, g5 = (float((instances.load()[t].gpu or {})["memory_gb"]) for t in ("ml.p4d.24xlarge", "ml.g5.12xlarge"))
    dense = fixture(DENSE_8B)
    weights = 16_381_470_720
    for n, seqs in [(1, 17.1), (2, 48.0), (4, 109.5), (8, 232.5)]:
        s = size_vllm(dense, weights, p4d, gpus=n)
        assert s.concurrency == seqs
        assert all(sizing.meets_kv(s, goal, n, 8192) for goal in sizing.KV_SEQS)
    s = size_vllm(dense, weights, g5, gpus=1)  # 3.0 sequences
    assert [sizing.meets_kv(s, g, 1, 8192) for g in ("cost", "latency", "balanced", "throughput")] == [1, 1, 0, 0]
    assert not sizing.meets_kv(size_vllm(dense, weights, p4d, cap=16384), "cost", 1, 32768)

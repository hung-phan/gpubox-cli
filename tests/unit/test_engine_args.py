"""[engine_args] (study 6.4): an allowlist per engine, the security flags never on it, values as env strings."""

import json
from importlib import resources

import pytest

from gpubox.contracts import sizing
from gpubox.contracts.engine_args import (
    DERIVED,
    FORBIDDEN,
    SGLANG,
    SGLANG_FORBIDDEN,
    TEI,
    VLLM,
    check,
    length_cap,
    merge,
    overridden,
    quality_risks,
)
from gpubox.engines import VllmCaps
from gpubox.errors import GpuboxError

RLO = chr(0x202E)  # a bidi control: an agent-written value may carry one


def code(engine, args, **kw) -> str:
    with pytest.raises(GpuboxError) as e:
        check(engine, args, **kw)
    assert e.value.cls == "preflight" and e.value.fix
    return e.value.code


def image_tokens(key: str, value: str) -> list[str] | None:
    """The argv the pinned vLLM image builds from SM_VLLM_<KEY>=value: sagemaker_args.py's build_args and tokens_for
    (Task 2's image copy, read, not run), as data. "true" is the bare flag and "false" omits it; a JSON array is the
    flag plus one token per element; a run of two or more JSON objects one token per object; anything else one token.
    None: the flag is omitted."""
    flag = "--" + key.replace("_", "-")
    stripped = value.strip()
    if stripped.lower() == "true" or not value:
        return [flag]
    if stripped.lower() == "false":
        return None
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return [flag, value]
        if not isinstance(parsed, list):
            return [flag, value]
        tokens = [json.dumps(e, separators=(",", ":")) if isinstance(e, (dict, list)) else str(e) for e in parsed]
        return [flag, *tokens] if tokens else None
    if stripped.startswith("{") and stripped.endswith("}"):
        decoder, objects, i = json.JSONDecoder(), [], 0
        while i < len(stripped):
            try:
                obj, i = decoder.raw_decode(stripped, i)
            except ValueError:
                return [flag, value]
            objects.append(obj)
            while i < len(stripped) and stripped[i].isspace():
                i += 1
        if len(objects) > 1:
            return [flag, *(json.dumps(o, separators=(",", ":")) for o in objects)]
    return [flag, value]


def test_the_image_rule_turns_an_array_into_one_argument_per_element():
    """C1's threat, on the pinned rule: an array is how a value becomes flags."""
    injected = ["--hf-overrides", "{}", "--trust-remote-code"]
    assert image_tokens("hf_overrides", '["{}","--trust-remote-code"]') == injected
    assert image_tokens("hf_overrides", '{"a":1} {"b":2}') == ["--hf-overrides", '{"a":1}', '{"b":2}']
    assert image_tokens("hf_overrides", '{"a":"--x"}') == ["--hf-overrides", '{"a":"--x"}']
    assert image_tokens("enforce_eager", "true") == ["--enforce-eager"] and image_tokens("x", "false") is None


SAMPLES = {
    "tool_call_parser": sorted(VllmCaps.load().tool_parsers)[0],
    "enable_auto_tool_choice": True,
    "reasoning_parser": sorted(VllmCaps.load().reasoning_parsers)[0],
    "hf_overrides": {"architectures": ["XForSequenceClassification"], "note": "--trust-remote-code"},
    "chat_template_content_format": "openai",
    "max_model_len": 4096,
    "max_num_seqs": 64,
    "max_num_batched_tokens": 8192,
    "kv_cache_dtype": "fp8",
    "dtype": "bfloat16",
    "limit_mm_per_prompt": {"image": 2},
    "mm_processor_kwargs": {"size": {"longest_edge": 512}},
    "pooler_config": {"seq_pooling_type": "LAST"},
    "override_generation_config": {"temperature": 0.7},
    "enable_expert_parallel": True,
}


def test_every_vllm_value_reaches_the_image_as_one_argument():
    """C1: whatever [engine_args] holds, each key renders as its own flag and at most one value token."""
    assert set(SAMPLES) == set(VLLM)
    got = check("vllm", SAMPLES, accept_quality_risk=True)
    for key, value in got.items():
        tokens = image_tokens(key, value)
        assert tokens in ([f"--{key.replace('_', '-')}"], [f"--{key.replace('_', '-')}", value], None), (key, tokens)
        assert not value.startswith("-")


@pytest.mark.parametrize(
    "key,value",
    [
        ("hf_overrides", ["{}", "--trust-remote-code"]),  # C1: one token per element
        ("limit_mm_per_prompt", ["--model", "org/other"]),
        ("pooler_config", [{"seq_pooling_type": "LAST"}, {"x": 1}]),
        ("mm_processor_kwargs", "{} {}"),  # a run of objects is many tokens
        ("max_num_seqs", "64 --trust-remote-code"),
        ("enable_auto_tool_choice", "true --trust-remote-code"),
        ("kv_cache_dtype", "auto --trust-remote-code"),
        ("tool_call_parser", f"{sorted(VllmCaps.load().tool_parsers)[0]} --trust-remote-code"),
    ],
)
def test_an_injection_attempt_per_kind_is_refused(key, value):
    assert code("vllm", {key: value}, accept_quality_risk=True) == "engine-arg-bad-value"


@pytest.mark.parametrize("value", ["--trust-remote-code", '["a","--trust-remote-code"]', '{"a": 1}', "true", " query"])
def test_a_text_value_is_one_plain_token(value):
    assert code("tei", {"default_prompt_name": value}) == "engine-arg-bad-value"


def test_values_become_env_strings():
    parser = sorted(VllmCaps.load().tool_parsers)[0]
    reasoning = sorted(VllmCaps.load().reasoning_parsers)[0]
    got = check(
        "vllm",
        {
            "tool_call_parser": parser,
            "enable_auto_tool_choice": True,
            "max_num_seqs": 64,
            "reasoning_parser": reasoning,
            "chat_template_content_format": "openai",
            "hf_overrides": {"architectures": ["XForSequenceClassification"]},
        },
        accept_quality_risk=True,
    )
    assert got == {
        "tool_call_parser": parser,
        "enable_auto_tool_choice": "true",
        "max_num_seqs": "64",
        "reasoning_parser": reasoning,
        "chat_template_content_format": "openai",
        "hf_overrides": '{"architectures":["XForSequenceClassification"]}',
    }
    assert check("tei", {"pooling": "mean", "auto_truncate": False}) == {"pooling": "mean", "auto_truncate": "false"}
    assert check("tei", {"default_prompt_name": "query"}) == {"default_prompt_name": "query"}
    assert check("vllm", {}) == {} and check("ray", {}) == {}


def test_the_security_flags_are_never_allowed():
    assert {
        "trust_remote_code",
        "allowed_local_media_path",
        "allowed_media_domains",
        "api_key",
        "middleware",
        "port",
        "host",
        "enable_lora",
    } <= FORBIDDEN
    assert {"enable_scale_out", "tokens_only"} <= FORBIDDEN  # R55: the scale-out and token-only routes stay off
    # R53: flags that load code the image would run (plugins, worker and scheduler classes, logits processors)
    assert {"tool_parser_plugin", "reasoning_parser_plugin", "worker_cls", "logits_processors"} <= FORBIDDEN
    for key in sorted(FORBIDDEN):
        assert code("vllm", {key: True}) == "engine-arg-forbidden"
        assert code("tei", {key: True}) == "engine-arg-forbidden"


@pytest.mark.parametrize(
    "value",
    [
        {"trust_remote_code": True},
        {"text_config": {"auto_map": {"AutoModel": "m.X"}}},
        {"layers": [{"api_key": "x"}]},  # inside a list inside the table
    ],
)
def test_a_json_value_never_carries_a_security_key(value):
    assert code("vllm", {"hf_overrides": value}, accept_quality_risk=True) == "engine-arg-forbidden"


def test_unknown_keys_bad_values_and_ray():
    assert code("vllm", {"enforce_eager": True}) == "engine-arg-not-allowed"
    assert code("tei", {"max_model_len": 512}) == "engine-arg-not-allowed"
    assert code("vllm", {"tool_call_parser": "no-such-parser"}) == "engine-arg-bad-value"
    assert code("vllm", {"reasoning_parser": "no-such-parser"}) == "engine-arg-bad-value"
    assert code("vllm", {"max_num_seqs": "many"}) == "engine-arg-bad-value"
    assert code("vllm", {"max_num_seqs": True}) == "engine-arg-bad-value"  # a bool isn't a count
    assert code("vllm", {"max_num_seqs": 0}) == "engine-arg-bad-value"
    assert code("vllm", {"enable_auto_tool_choice": "yes"}) == "engine-arg-bad-value"
    assert code("vllm", {"hf_overrides": "architectures"}, accept_quality_risk=True) == "engine-arg-bad-value"
    assert code("vllm", {"kv_cache_dtype": "int3"}) == "engine-arg-bad-value"
    assert code("tei", {"pooling": "max"}) == "engine-arg-bad-value"
    assert code("tei", {"default_prompt_name": "x" * 129}) == "engine-arg-bad-value"
    assert code("tei", {"default_prompt_name": f"a{RLO}b"}) == "engine-arg-bad-value"  # not printable ASCII
    assert code("ray", {"pooling": "mean"}) == "engine-args-for-ray"


def test_sglang_engine_args():
    """M10: SGLang's keys, each a ServerArgs field of the pin; the ones gpubox sets or never lets an app set are
    refused by name (the layout's with the gpus fix); one token each, and no other key."""
    got = check(
        "sglang",
        {
            "model_variant": "fl2va",
            "performance_mode": "memory",
            "use_fsdp_inference": True,
            "ulysses_degree": 4,
            "ring_degree": 2,
            "model_id": "Wan2.2-TI2V-5B-Diffusers",
        },
    )
    assert got == {
        "model_variant": "fl2va",
        "performance_mode": "memory",
        "use_fsdp_inference": "true",
        "ulysses_degree": "4",
        "ring_degree": "2",
        "model_id": "Wan2.2-TI2V-5B-Diffusers",
    }
    assert code("sglang", {"output_path": "/opt/ml/x"}) == "engine-arg-forbidden"
    for key in ("num_gpus", "dp_size"):
        with pytest.raises(GpuboxError) as e:
            check("sglang", {key: 2})
        assert e.value.code == "engine-arg-forbidden" and "set gpus in gpubox.toml" in e.value.fix, key
    with pytest.raises(GpuboxError) as e:
        check("sglang", {"performance_mode": "fast"})
    assert e.value.code == "engine-arg-bad-value" and "auto, speed, memory, manual" in e.value.fix
    assert code("sglang", {"enable_attention_backend_autotune": True}) == "engine-arg-not-allowed"
    assert code("sglang", {"model_variant": "-x"}) == "engine-arg-bad-value"  # never a flag
    assert code("vllm", {"num_gpus": 2}) == "engine-arg-not-allowed"  # SGLang's own refusals are SGLang's
    flags = set(json.loads(resources.files("gpubox.engines").joinpath("sglang.json").read_text())["flags"])
    assert (
        set(SGLANG) - {"cache_dit"} <= flags and SGLANG_FORBIDDEN - {"model_type"} <= flags
    )  # model_type: the launcher's flag; cache_dit: an env switch
    assert not set(SGLANG) & (FORBIDDEN | SGLANG_FORBIDDEN)


def test_sglangs_speed_keys_are_flags_behind_the_quality_gate():
    """spec 2026-11-09: enable_torch_compile (a bool), attention_backend (text) and cache_dit (a bool: SGLang's env
    switch, since engines take no [env]) change outputs, so they wait for --accept-quality-risk; cache_dit_config is
    refused by name (the native backend ignores it)."""
    assert code("sglang", {"enable_torch_compile": True}) == "eval-gate-required"
    assert code("sglang", {"attention_backend": "fa3"}) == "eval-gate-required"
    assert code("sglang", {"cache_dit": True}) == "eval-gate-required"
    assert check("sglang", {"enable_torch_compile": False, "cache_dit": False}) == {
        "enable_torch_compile": "false",
        "cache_dit": "false",
    }
    both = {"enable_torch_compile": True, "attention_backend": "fa3", "cache_dit": True}
    assert check("sglang", both, accept_quality_risk=True) == {
        "enable_torch_compile": "true",
        "attention_backend": "fa3",
        "cache_dit": "true",
    }
    assert quality_risks("sglang", both) == ["attention_backend", "cache_dit=true", "enable_torch_compile=true"]
    assert code("sglang", {"enable_torch_compile": "yes"}, accept_quality_risk=True) == "engine-arg-bad-value"
    assert code("sglang", {"attention_backend": "-fa3"}, accept_quality_risk=True) == "engine-arg-bad-value"
    with pytest.raises(GpuboxError) as e:
        check("sglang", {"cache_dit_config": "/opt/ml/x.yaml"}, accept_quality_risk=True)
    assert e.value.code == "sglang-cache-dit-config" and "cache_dit = true" in e.value.fix
    assert "enable_cache_dit" in e.value.fix
    flags = set(json.loads(resources.files("gpubox.engines").joinpath("sglang.json").read_text())["flags"])
    assert {"enable_torch_compile", "attention_backend", "cache_dit_config"} <= flags  # the pin's own fields


def test_a_json_value_is_a_plain_shallow_table():
    import datetime as dt

    deep: dict = {}
    for _ in range(20):
        deep = {"a": deep}
    assert code("vllm", {"limit_mm_per_prompt": [1, 2]}) == "engine-arg-bad-value"  # a table, never an array
    assert code("vllm", {"limit_mm_per_prompt": {"when": dt.date(2026, 1, 1)}}) == "engine-arg-bad-value"  # a date
    assert code("vllm", {"limit_mm_per_prompt": {1: "x"}}) == "engine-arg-bad-value"
    assert code("vllm", {"limit_mm_per_prompt": deep}) == "engine-arg-bad-value"
    assert code("vllm", {"tool_call_parser": {"name": "x"}}) == "engine-arg-bad-value"  # unhashable, still a refusal
    got = check("vllm", {"limit_mm_per_prompt": {"image": 2, "video": 0}})
    assert got == {"limit_mm_per_prompt": '{"image":2,"video":0}'}


def test_a_refusal_shows_an_agent_written_value_escaped():
    with pytest.raises(GpuboxError) as e:
        check("vllm", {"tool_call_parser": f"x{RLO}y"})
    assert RLO not in e.value.cause and "\\u{202E}" in e.value.cause


def test_every_vllm_key_is_a_flag_of_the_pinned_image():
    """vLLM's become SM_VLLM_<NAME>, which the image turns into --<name>: a key the pin has no flag for would fail at
    start, so the allowlist is held to the vendored flags (a pin bump that drops one fails here, not on AWS)."""
    assert {k.replace("_", "-") for k in VLLM} <= VllmCaps.load().flags
    assert not (set(VLLM) | set(TEI)) & FORBIDDEN


def test_quality_changing_knobs_wait_for_the_eval_gate_or_an_explicit_risk():
    """product-decisions 2026-10-12: quantization, bf16 and the like are opt-in only, behind the eval gate, and
    --accept-quality-risk is the only bypass; perf study 4.1 marks an FP8 KV cache eval-gated."""
    assert code("vllm", {"kv_cache_dtype": "fp8"}) == "eval-gate-required"
    assert code("vllm", {"dtype": "float16"}) == "eval-gate-required"
    assert check("vllm", {"kv_cache_dtype": "fp8"}, accept_quality_risk=True) == {"kv_cache_dtype": "fp8"}
    assert check("vllm", {"kv_cache_dtype": "auto", "dtype": "auto"}) == {"kv_cache_dtype": "auto", "dtype": "auto"}
    assert quality_risks("vllm", {"kv_cache_dtype": "fp8", "max_num_seqs": 8}) == ["kv_cache_dtype=fp8"]
    assert quality_risks("ray", {"dtype": "float16"}) == []


def test_overrides_and_the_pooler_change_outputs_too():
    """I3: hf_overrides reaches the config before vLLM reads its dtype, quantization, rope and head; pooler_config
    replaces the model's pooling. Both wait for --accept-quality-risk, as TEI's pooling override does."""
    assert code("vllm", {"hf_overrides": {"torch_dtype": "float16"}}) == "eval-gate-required"
    assert code("vllm", {"pooler_config": {"seq_pooling_type": "MEAN"}}) == "eval-gate-required"
    assert quality_risks("vllm", {"hf_overrides": {"a": 1}, "pooler_config": {}, "max_num_seqs": 8}) == [
        "hf_overrides",
        "pooler_config",
    ]
    assert check("vllm", {"pooler_config": {"seq_pooling_type": "MEAN"}}, accept_quality_risk=True)


def test_teis_pooling_is_a_risk_only_where_it_replaces_the_repos_own():
    """Task 10 review I1: QUALITY["tei"] records [engine_args] pooling as a risk against the repo's own pooling (select
    knows it; check() doesn't, so it never refuses a pooling the repo lacks)."""
    assert quality_risks("tei", {"pooling": "mean"}, own={"pooling": "cls"}) == ["pooling=mean"]
    assert quality_risks("tei", {"pooling": "cls"}, own={"pooling": "cls"}) == []
    assert quality_risks("tei", {"pooling": "mean"}) == []  # no repo pooling to replace (or not known here)
    assert check("tei", {"pooling": "mean"}) == {"pooling": "mean"}


def test_names_and_values_are_checked_before_the_quality_risk():
    """R3: a typo is a bad value, not a quality risk; a forbidden key is refused before either."""
    assert code("vllm", {"kv_cache_dtype": "int3", "dtype": "float16"}) == "engine-arg-bad-value"
    assert code("vllm", {"trust_remote_code": True, "dtype": "float16"}) == "engine-arg-forbidden"


def test_overrides_apply_to_the_config_as_vllm_applies_them():
    """config/model.py: a flat key is set on the config; a table for a sub-config merges into it, recursively; any
    other table (quantization_config, rope_scaling) replaces the key."""
    config = {
        "architectures": ["XForCausalLM"],
        "torch_dtype": "bfloat16",
        "text_config": {"max_position_embeddings": 4096, "rope": {"a": 1, "b": 2}},
        "quantization_config": {"quant_method": "awq", "bits": 4},
    }
    args = {
        "hf_overrides": {
            "architectures": ["XForSequenceClassification"],
            "text_config": {"rope": {"b": 3}},
            "quantization_config": {"quant_method": "fp8"},
        }
    }
    got = overridden(config, args)
    assert got["architectures"] == ["XForSequenceClassification"] and got["torch_dtype"] == "bfloat16"
    assert got["text_config"] == {"max_position_embeddings": 4096, "rope": {"a": 1, "b": 3}}
    assert got["quantization_config"] == {"quant_method": "fp8"}
    assert config["text_config"]["rope"] == {"a": 1, "b": 2}  # the repo's own config is untouched
    assert overridden(config, {}) is config and overridden(config, {"hf_overrides": ["x"]}) is config
    deep: dict = {}
    for _ in range(20):
        deep = {"text_config": deep}
    assert overridden(config, {"hf_overrides": deep}) is config  # never applied past the depth check refuses


def test_keys_gpubox_renders_itself_merge_by_one_rule():
    """M9: max_model_len and the generation config are also rendered from sizing, expert parallel from the layout,
    and TEI's pooling from the selection: the user's value is the input, gpubox renders the key once."""
    assert DERIVED["vllm"] == {"max_model_len", "override_generation_config", "dtype", "enable_expert_parallel"}
    assert DERIVED["tei"] == {"pooling"}
    assert merge("vllm", check("vllm", {"enable_expert_parallel": False}), {"enable_expert_parallel": ""}) == {}
    # re-review 2 M-a: SM_VLLM_DTYPE has one writer, sizing.vllm_dtype from the user's dtype; "" leaves it unset
    auto = check("vllm", {"dtype": "auto"})
    assert merge("vllm", auto, {"dtype": "float32"}) == {"dtype": "float32"}
    assert merge("vllm", auto, {"dtype": ""}) == {}
    assert length_cap({"max_model_len": 32768}) == 32768 and length_cap({}) == sizing.DEFAULT_CAP
    user = check("vllm", {"max_model_len": 32768, "override_generation_config": {"max_new_tokens": 9000, "top_p": 0.9}})
    got = merge("vllm", user, {"max_model_len": "16384", "override_generation_config": '{"max_new_tokens":1500}'})
    assert got["max_model_len"] == "16384"  # sizing's, from the user's cap
    assert json.loads(got["override_generation_config"]) == {"max_new_tokens": 9000, "top_p": 0.9}  # the user's keys
    assert merge("vllm", {}, {"override_generation_config": '{"max_new_tokens":1500}'}) == {
        "override_generation_config": '{"max_new_tokens":1500}'
    }
    assert merge("tei", check("tei", {"pooling": "mean"}), {"pooling": "cls"}) == {"pooling": "cls"}
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        merge("vllm", {}, {"kv_cache_dtype": "fp8"})

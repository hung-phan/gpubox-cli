"""[engine_args] (task-endpoints study 6.4): data that sets an engine's documented flags, on a per-engine allowlist.
The security flags (Global Constraints: remote code, local media paths, media domains, the API key, middleware, the
port and host, runtime LoRA; preflight R55's scale-out and token-only routes; R53's flags that load code the image
would run) are never on it, nor inside a JSON value. vLLM's become SM_VLLM_<NAME> env vars, which AWS's image turns
into argv (its sagemaker_args.py): "true" a bare flag, "false" none, a JSON array the flag plus one token per element,
a run of JSON objects one token per object, anything else one token. So every value here renders as exactly one token
that isn't a flag (preflight review C1): JSON values are tables, never arrays, and no value starts with "-". TEI's
become its env vars. Plan prints them and consent covers them (they are in the CreateModel request). A Ray app sets its
own in app/deployment.py."""

from __future__ import annotations

import json

from gpubox import engines
from gpubox.contracts.sizing import DEFAULT_CAP
from gpubox.errors import GpuboxError
from gpubox.escape import shown

FORBIDDEN = frozenset(
    {
        "trust_remote_code",
        "allowed_local_media_path",
        "allowed_media_domains",
        "api_key",
        "middleware",
        "port",
        "host",
        "enable_lora",
        "lora_modules",
        "served_model_name",
        "model",
        "allow_runtime_lora_updating",
        "profiler_config",
        "enable_fault_tolerance",
        # R55: the elastic scale-out and token-only routes stay never enabled
        "enable_scale_out",
        "tokens_only",
        # R53: each names code the image would import (a plugin file, a class or a function by qualified name)
        "tool_parser_plugin",
        "reasoning_parser_plugin",
        "io_processor_plugin",
        "worker_cls",
        "worker_extension_cls",
        "scheduler_cls",
        "logits_processors",
        "hf_config_path",
    }
)
# Keys refused anywhere inside a JSON value too: hf_overrides and the processor kwargs reach the model's config and
# loaders, and auto_map is how a repo names its own code.
NESTED_FORBIDDEN = FORBIDDEN | {"auto_map"}
JSON_DEPTH = 16
TEXT_MAX = 128
INT = "int"
BOOL = "bool"
JSON = "json"
TEXT = "text"
VLLM = {
    "tool_call_parser": "tool-parser",
    "enable_auto_tool_choice": BOOL,
    "reasoning_parser": "reasoning-parser",
    "hf_overrides": JSON,
    "chat_template_content_format": ("auto", "string", "openai"),
    "max_model_len": INT,
    "max_num_seqs": INT,
    "max_num_batched_tokens": INT,
    "kv_cache_dtype": ("auto", "fp8", "fp8_e4m3", "fp8_e5m2"),
    "dtype": ("auto", "float16", "bfloat16", "float32"),
    "limit_mm_per_prompt": JSON,
    "mm_processor_kwargs": JSON,
    "pooler_config": JSON,
    "override_generation_config": JSON,
    "enable_expert_parallel": BOOL,
}
TEI = {
    "pooling": ("cls", "mean", "splade", "last-token"),
    "max_batch_tokens": INT,
    "max_client_batch_size": INT,
    "auto_truncate": BOOL,
    "default_prompt_name": TEXT,
}
# SGLang's (M10): the ServerArgs fields a user has a reason to set (engines/sglang.json flags); the layout's, the
# model's path, the server's and the output's are gpubox's own, and SGLANG_FORBIDDEN refuses them by name
SGLANG = {
    "model_variant": TEXT,
    "model_id": TEXT,
    "performance_mode": ("auto", "speed", "memory", "manual"),
    "use_fsdp_inference": BOOL,
    "ulysses_degree": INT,
    "ring_degree": INT,
    "enable_cfg_parallel": BOOL,  # two guidance branches at once; SGLang ignores it on a distilled (unguided) model
    "cache_dit": BOOL,  # not a flag: engine_env.sglang_env sets SGLANG_CACHE_DIT_ENABLED (engines take no [env])
    "enable_torch_compile": BOOL,
    "attention_backend": TEXT,
}
SGLANG_FORBIDDEN = frozenset(
    {
        "model_path",
        "host",
        "port",
        "output_path",
        "input_save_path",
        "served_model_name",
        "num_gpus",
        "dp_size",
        "backend",
        "model_type",
        "strict_ports",
        "lora_path",
        "prompt_enhancer_config",
        "pe_server_url",
        "srt_encoder_url",
        "otlp_traces_endpoint",
        "enable_metrics",
        "webui",
    }
)
LAYOUT_KEYS = frozenset({"num_gpus", "dp_size"})  # gpubox's layout sets them from gpubox.toml's gpus
ALLOWED = {"vllm": VLLM, "tei": TEI, "sglang": SGLANG}
# Settings that change outputs (perf study 4.6): refused without the eval gate (perf design 9: with the first quality-changing knob) unless the plan is made with
# --accept-quality-risk, and then shown at consent as a risk the human accepted. Key -> the value that changes
# nothing, or ANY: every value does. hf_overrides reaches the config before vLLM reads its dtype, quantization, rope
# and head (config/model.py); pooler_config replaces the model's pooling, as TEI's [engine_args] pooling does (preflight
# review I3).
ANY = None
# OWN: a value other than the repo's own changes outputs (TEI's pooling: Task 10 review I1). Only select knows the
# repo's own, so it gates the key (select.pooling._pooling) and records the risk it accepted (Selection.accepted_risks);
# check() has no repo to compare with and never refuses it.
OWN = "the repo's own"
QUALITY = {
    "vllm": {"kv_cache_dtype": "auto", "dtype": "auto", "hf_overrides": ANY, "pooler_config": ANY},
    "tei": {"pooling": OWN},
    # torch.compile drifts precision (SGLang's own help); an attention backend is another kernel's numerics
    # Cache-DiT skips denoising compute by reusing cached activations
    "sglang": {"enable_torch_compile": "false", "attention_backend": ANY, "cache_dit": "false"},
}
# Keys gpubox also renders itself (preflight review M9): the user's value is the input to gpubox's own, and the key is
# rendered once, by merge(). max_model_len caps sizing (length_cap); the generation config gets sizing's output cap;
# dtype is sizing.vllm_dtype's, from the user's (re-review 2 M-a); enable_expert_parallel is the layout's
# (VllmPlanner.layout), from the user's; TEI's pooling is Selection.pooling, which select derives from the user's.
DERIVED = {
    "vllm": frozenset({"max_model_len", "override_generation_config", "dtype", "enable_expert_parallel"}),
    "tei": frozenset({"pooling"}),
}
SUBCONFIG = "_config"  # a nested sub-config of config.json (text_config, vision_config): overrides merge into it
NOT_SUBCONFIG = frozenset({"quantization_config"})  # a plain table on the config: an override replaces it


def quality_risks(engine: str, args: dict, own: dict | None = None) -> list[str]:
    """The [engine_args] that change the model's outputs. An OWN key counts only against `own`, the repo's own value select read (absent: nothing to replace, or not known
    here)."""
    safe, own = QUALITY.get(engine, {}), own or {}

    def text(v: object) -> str:  # a TOML bool as TOML spells it, so false matches "false"
        return str(v).lower() if isinstance(v, bool) else str(v)

    def risky(k: str) -> bool:
        if safe[k] is ANY:
            return True
        if safe[k] is OWN:
            return k in own and str(args[k]) != str(own[k])
        return text(args[k]) != safe[k]

    return [k if safe[k] is ANY else f"{k}={text(args[k])}" for k in sorted(args) if k in safe and risky(k)]


def length_cap(args: dict) -> int:
    """The max_model_len sizing starts from: [engine_args] max_model_len (checked), else DEFAULT_CAP."""
    cap = args.get("max_model_len")
    return cap if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0 else DEFAULT_CAP


def merge(engine: str, checked: dict[str, str], derived: dict[str, str]) -> dict[str, str]:
    """M9's one rule: the env for a key in both [engine_args] and gpubox's own render. gpubox's value wins where it was
    derived from the user's (max_model_len, dtype, pooling), and an empty one leaves the key unset (vLLM's own default);
    override_generation_config merges as JSON, the user's keys over gpubox's (a user's own max_new_tokens is their
    choice: such requests should stream)."""
    out = dict(checked)
    for key, value in derived.items():
        if key not in DERIVED.get(engine, ()):
            raise ValueError(f"{key} isn't a key gpubox renders for {engine}")
        if not value:
            out.pop(key, None)
        elif key == "override_generation_config" and key in checked:
            both = {**json.loads(value), **json.loads(checked[key])}
            out[key] = json.dumps(both, separators=(",", ":"), sort_keys=True)
        else:
            out[key] = value
    return out


def _merged(target: dict, updates: dict) -> dict:
    """config/model.py's _update_nested: a table merges into a table, anything else replaces."""
    out = dict(target)
    for key, value in updates.items():
        current = out.get(key)
        out[key] = _merged(current, value) if isinstance(value, dict) and isinstance(current, dict) else value
    return out


def overridden(config: dict, args: dict) -> dict:
    """config.json as vLLM sees it after [engine_args] hf_overrides (config/model.py): a flat key is set on the
    config, a table for a nested sub-config merges into it recursively, any other table replaces the key. select and
    sizing read this, so an override of the architectures, dtype, quantization or length is checked as the model.
    The repo's config unless hf_overrides is a plain table within JSON_DEPTH (check refuses it otherwise)."""
    over = args.get("hf_overrides")
    if not isinstance(over, dict) or not over or _json_keys(over) is None:
        return config
    out = dict(config)
    for key, value in over.items():
        current, sub = out.get(key), key.endswith(SUBCONFIG) and key not in NOT_SUBCONFIG
        if isinstance(value, dict) and isinstance(current, dict) and sub:
            out[key] = _merged(current, value)
        else:
            out[key] = value
    return out


def _json_keys(value: object) -> set[str] | None:
    """Every key at any depth of a JSON value, or None when it isn't plain JSON (strings, numbers, booleans, lists
    and string-keyed tables) at most JSON_DEPTH deep. Iterative: the value is agent-written."""
    keys: set[str] = set()
    stack = [(value, 0)]
    while stack:
        v, depth = stack.pop()
        if depth > JSON_DEPTH:
            return None
        if isinstance(v, dict):
            if not all(isinstance(k, str) for k in v):
                return None
            keys.update(v)
            stack.extend((x, depth + 1) for x in v.values())
        elif isinstance(v, list):
            stack.extend((x, depth + 1) for x in v)
        elif not isinstance(v, (str, int, float, bool)):
            return None
    return keys


def _one_token(kind: str | tuple[str, ...], text: str) -> bool:
    """Whether the image's rule (sagemaker_args.py tokens_for) gives `text` as one value token that isn't a flag:
    "true" and "false" only for a flag that is one; a table only for a JSON key; never an array, a leading "-" or
    surrounding blanks."""
    if kind == BOOL:
        return text in {"true", "false"}
    stripped = text.strip()
    braces = stripped.startswith("{") and stripped.endswith("}")
    return (
        bool(text)
        and stripped == text
        and not text.startswith("-")
        and text.lower() not in {"true", "false"}
        and not (stripped.startswith("[") and stripped.endswith("]"))
        and braces == (kind == JSON)
    )


def _value(engine: str, key: str, kind: str | tuple[str, ...], value: object, image: str = "vllm") -> str:
    ok, text = False, ""
    if kind == BOOL:
        ok, text = isinstance(value, bool), str(value).lower()
    elif kind == INT:
        ok, text = isinstance(value, int) and not isinstance(value, bool) and value > 0, str(value)
    elif kind == JSON:  # a table, never an array: the image turns an array into one argv token per element (C1)
        keys = _json_keys(value) if isinstance(value, dict) else None
        if keys is not None and keys & NESTED_FORBIDDEN:
            inside = ", ".join(sorted(keys & NESTED_FORBIDDEN))
            raise GpuboxError(
                "preflight",
                "engine-arg-forbidden",
                f"[engine_args] {key} sets {inside}, a security setting gpubox never lets an app set",
                f"remove {inside} from [engine_args] {key}",
            )
        ok = keys is not None
        text = json.dumps(value, separators=(",", ":"), sort_keys=True) if ok else ""
    elif kind == TEXT:
        ok = isinstance(value, str) and 0 < len(value) <= TEXT_MAX and all(" " <= c <= "~" for c in value)
        text = str(value)
    elif kind == "tool-parser":
        ok, text = isinstance(value, str) and value in engines.VllmCaps.load(image).tool_parsers, str(value)
    elif kind == "reasoning-parser":
        ok, text = isinstance(value, str) and value in engines.VllmCaps.load(image).reasoning_parsers, str(value)
    else:
        ok, text = isinstance(kind, tuple) and value in kind, str(value)
    if not ok or not _one_token(kind, text):
        allowed = ", ".join(kind) if isinstance(kind, tuple) else "table" if kind == JSON else kind
        raise GpuboxError(
            "preflight",
            "engine-arg-bad-value",
            f"[engine_args] {key} = {shown(str(value))} isn't valid for {engine}, or "
            "would reach it as more than one argument",
            f"use a {allowed} value",
        )
    return text


def check(engine: str, args: dict, *, accept_quality_risk: bool = False, image: str = "vllm") -> dict[str, str]:
    """The [engine_args] table as the env strings the engine reads, after its names and values pass (R3), then the
    quality risks: a typo is a bad value, not a risk. `image`: the vLLM image's lock key, whose parsers it takes."""
    if not args:
        return {}
    if engine not in ALLOWED:
        raise GpuboxError(
            "preflight",
            "engine-args-for-ray",
            "[engine_args] sets a TEI, vLLM or SGLang engine's flags; this app runs on Ray",
            "remove [engine_args]; a Ray app sets its own settings in app/deployment.py",
        )
    if engine == "sglang" and "cache_dit_config" in args:
        raise GpuboxError(
            "preflight",
            "sglang-cache-dit-config",
            "[engine_args] cache_dit_config is read only by another SGLang "
            "backend; gpubox runs SGLang's native one, which ignores it",
            "set cache_dit = true in [engine_args] "
            "(SGLang's SGLANG_CACHE_DIT_ENABLED), or a job's enable_cache_dit: true",
        )
    never = FORBIDDEN | (SGLANG_FORBIDDEN if engine == "sglang" else frozenset())
    forbidden = sorted(k for k in args if k in never)
    if forbidden:
        names = ", ".join(shown(k) for k in forbidden)
        gpus = "; set gpus in gpubox.toml for the GPUs each replica uses" if LAYOUT_KEYS & set(forbidden) else ""
        raise GpuboxError(
            "preflight",
            "engine-arg-forbidden",
            f"[engine_args] {names} is a security setting gpubox never lets an app set, or one gpubox sets itself",
            f"remove {names} from [engine_args]{gpus}",
        )
    out = {}
    for key, value in sorted(args.items()):
        if key not in ALLOWED[engine]:
            raise GpuboxError(
                "preflight",
                "engine-arg-not-allowed",
                f"[engine_args] {shown(key)} isn't on gpubox's {engine} allowlist",
                f"use one of: {', '.join(sorted(ALLOWED[engine]))}",
            )
        out[key] = _value(engine, key, ALLOWED[engine][key], value, image)
    risks = quality_risks(engine, args)
    if risks and not accept_quality_risk:
        named = ", ".join(f"[engine_args] {r}" for r in risks)
        raise GpuboxError(
            "preflight",
            "eval-gate-required",
            f"{named} changes the model's outputs, and gpubox's eval "
            "gate that checks it comes with the first quality-changing preset",
            "remove it, or plan and deploy with --accept-quality-risk to take the risk unevaluated (consent shows it)",
        )
    return out

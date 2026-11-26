"""An embedder's pooling, modules and prompts as TEI and vLLM run them, against what the repo's own files say."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox.contracts import engine_args as knobs
from gpubox.contracts.select.request import _names, _staged
from gpubox.detect.configs import module_prefix
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from gpubox.detect.configs import RepoFiles

TEI_POOLING = {
    "pooling_mode_cls_token": "cls",
    "pooling_mode_mean_tokens": "mean",
    "pooling_mode_lasttoken": "last-token",
}
TEI_MODULES = {"dense": ("Transformer", "Pooling", "Normalize"), "sparse": ("MLMTransformer", "SpladePooling")}
# The modules.json modules vLLM 0.31.1's pooling runner reads (its config utilities' get_pooling_config and
# try_get_dense_modules): the Pooling config, Normalize, and Dense layers it loads itself (adapters.py
# _load_st_projector). It skips any other module, and a Dense layer it can't load, with only a log line.
VLLM_MODULES = ("Transformer", "Pooling", "Normalize", "Dense")
DENSE_WEIGHTS = ("model.safetensors", "pytorch_model.bin")  # _load_dense_weights' file names, in its order
# vLLM 0.31.1's activation registry (layers/activation.py _ACTIVATION_REGISTRY); get_act_fn maps identity only under
# TORCH_MODULES (re-review 2 nit 4).
VLLM_ACTIVATIONS = frozenset(
    {
        "gelu",
        "gelu_fast",
        "gelu_new",
        "gelu_pytorch_tanh",
        "relu",
        "relu2",
        "silu",
        "swish",
        "quick_gelu",
        "tanh",
        "sigmoid",
        "xielu",
    }
)
TORCH_MODULES = "torch.nn.modules."  # an activation named by its class path: vLLM reads the last part
TORCH_IDENTITY = "identity"  # under that prefix only, get_act_fn maps it to no activation; a bare one raises
# A Pooling config's string pooling_mode, which vLLM also reads (parse_pooling_type): the names it reads as the mode
# they name. Other names it skips (max, weightedmean) or reads as plain mean (mean_sqrt_len_tokens).
STRING_POOLING = {"cls": "cls", "mean": "mean", "lasttoken": "last-token"}
PROMPTS_SHOWN = 16  # the prompt names plan and consent list (the repo's keys: any number, Task 10 review I2)
PROMPT_NAME_MAX = 64  # the longest prompt name they show (a longer one isn't listed, and is counted as not shown)
PROMPT_TEXT_SHOWN = 64  # the most of a prompt's text vLLM's warning quotes; past it, its start and its length


def _modes(cfg: dict, *, string_mode: bool = False) -> tuple[str, str]:
    """A Pooling config's one mode both engines run as the model's own library does (TEI_POOLING), else "" and what
    stands in the way: another mode (max, weightedmean, ...), several, none, or include_prompt false (both engines pool
    the prompt's tokens too). `string_mode`: vLLM also reads a string pooling_mode (re-review N5)."""
    modes = [mode for key, mode in TEI_POOLING.items() if cfg.get(key) is True]
    others = [k for k, v in cfg.items() if k.startswith("pooling_mode_") and v is True and k not in TEI_POOLING]
    named = cfg.get("pooling_mode")
    if string_mode and isinstance(named, str):
        if named in STRING_POOLING:
            modes.append(STRING_POOLING[named])
        else:
            others.append(f"pooling_mode {named}")
    if cfg.get("include_prompt") is False:
        others.append("include_prompt false")
    if not others and len(modes) == 1:
        return modes[0], ""
    return "", _names(others or modes)


def _pooling(files: RepoFiles, args: dict, accept_quality_risk: bool) -> tuple[str, tuple[str, ...]]:
    """A dense embedder's pooling on TEI, and the risk accepted for it: the repo's own (modules.json's Pooling module,
    else TEI's default place, 1_Pooling/config.json), or [engine_args] pooling where the repo gives none. Another than
    the repo's own changes its vectors (engine_args.QUALITY's OWN rule)."""
    cfg = files.module_config("Pooling")
    declared = bool(files.modules or cfg)
    own, why = _modes(cfg) if declared else ("", "")
    asked = str(args.get("pooling") or "")
    if asked:
        risks = knobs.quality_risks("tei", {"pooling": asked}, own={"pooling": own or why} if declared else None)
        if risks and not accept_quality_risk:
            raise GpuboxError(
                "preflight",
                "eval-gate-required",
                f"[engine_args] pooling = {shown(asked)} replaces the model's own "
                f"pooling ({shown(own) if own else why}), which changes its vectors, and gpubox's eval gate that "
                "checks it comes with the first quality-changing preset",
                "remove [engine_args] pooling, or plan and deploy with "
                "--accept-quality-risk to take the risk unevaluated (consent shows it)",
            )
        return asked, tuple(risks)
    if not declared:
        raise GpuboxError(
            "preflight",
            "pooling-required",
            "the repo has no modules.json or 1_Pooling/config.json, so its pooling is "
            "unknown, and TEI would pool with CLS without a word",
            '[engine_args] pooling = "cls", "mean" or "last-token", from the model card',
        )
    if not own:
        raise GpuboxError(
            "preflight",
            "pooling-unsupported",
            f"the pooling in the repo's Pooling config ({why}) isn't one TEI runs (cls, mean, last-token)",
            'set task = "custom" and pool in app/deployment.py',
        )
    return own, ()


def module_class(kind: str) -> str:
    """The class a modules.json `type` names, which is its last dotted part (audit 2026-11-17): the gates below
    allowed any type ENDING in an allowed name, so a repo's own `AttentionPooling` or `MeanPooling` passed as the
    library's own `Pooling` module and the engine then pooled its own way, which is the very thing their message
    says they prevent."""
    return kind.rsplit(".", 1)[-1]


def _modules(kind: str, files: RepoFiles) -> list[dict]:
    allowed = TEI_MODULES[kind]
    bad = [t for m in files.modules if module_class(t := str(m.get("type", ""))) not in allowed]
    if bad:
        raise GpuboxError(
            "preflight",
            "module-unsupported",
            f"modules.json has {_names(bad)}, which gpubox hasn't checked TEI runs as "
            "the model does, so its vectors could differ from the model's",
            'set task = "custom" and run the modules in app/deployment.py',
        )
    if (
        kind == "dense"
        and files.modules
        and not any(str(m.get("type", "")).endswith("Normalize") for m in files.modules)
    ):
        return [
            {
                "code": "tei-normalizes",
                "message": "modules.json has no Normalize module, but TEI normalizes "
                'embeddings unless a request sends "normalize": false',
            }
        ]
    return []


def _positive(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _dense_loads(files: RepoFiles, module: dict) -> bool:
    """Whether vLLM 0.31.1 loads a Dense module rather than skip it (adapters.py _load_st_projector): its folder's
    config.json with the layer's sizes, an activation vLLM has, and a weights file plan stages (_staged)."""
    prefix = module_prefix(str(module.get("path") or ""))  # "./2_Dense" and "2_Dense/" are both "2_Dense/"
    cfg = files.docs.get(prefix + "config.json")
    if not isinstance(cfg, dict) or not (_positive(cfg.get("in_features")) and _positive(cfg.get("out_features"))):
        return False
    act = str(cfg.get("activation_function") or "").lower()  # none: the layer has no activation
    if act.startswith(TORCH_MODULES):
        act = act.rsplit(".", 1)[-1]
        act = "" if act == TORCH_IDENTITY else act
    staged = _staged(files)
    return (not act or act in VLLM_ACTIVATIONS) and any(prefix + w in staged for w in DENSE_WEIGHTS)


def _vllm_pooling(files: RepoFiles, args: dict, version: str) -> None:
    """I4: vLLM's embeddings as the model makes them, or a refusal (TEI may still serve it, by select's fallback).
    vLLM 0.31.1 reads an embedding repo's modules only through modules.json, skips a module it doesn't run and a
    pooling mode outside CLS, MEAN and LAST, never reads include_prompt, and falls back to the architecture's default
    pooling, each with only a log line (its config utilities' get_pooling_config). [engine_args] pooler_config,
    a quality risk check() gated, replaces the pooling."""
    types = [str(m.get("type", "")) for m in files.modules]
    bad = [t for t in types if module_class(t) not in VLLM_MODULES]
    bad += [
        t
        for t, m in zip(types, files.modules, strict=True)
        if module_class(t) == "Dense" and not _dense_loads(files, m)
    ]
    if bad:
        raise GpuboxError(
            "preflight",
            "module-unsupported",
            f"modules.json has {_names(bad)}, which vLLM {version} skips (it runs a "
            "Dense layer only from its folder's config.json and weights, with an activation vLLM has), so "
            "its vectors would differ from the model's",
            'set task = "custom" and run the modules in app/deployment.py',
        )
    if "pooler_config" in args:
        return
    fix = (
        "set [engine_args] pooler_config to the model's pooling (plan and deploy with --accept-quality-risk), or "
        'set task = "custom" and pool in app/deployment.py'
    )
    if not files.modules:
        if files.has("1_Pooling/config.json"):
            raise GpuboxError(
                "preflight",
                "pooling-unsupported",
                f"vLLM {version} reads a repo's pooling only through modules.json, "
                "which this repo lacks, so it would ignore 1_Pooling/config.json and pool with the "
                "architecture's default",
                fix,
            )
        return  # the repo names no pooling: vLLM's default for the architecture is the only one there is
    pooled = any(t.endswith(".Pooling") for t in types)
    pool_cfg = files.module_config("Pooling")
    own, why = _modes(pool_cfg, string_mode=True) if pooled else ("", "modules.json has no Pooling module")
    if not own:
        raise GpuboxError(
            "preflight",
            "pooling-unsupported",
            f"vLLM {version} would replace the repo's pooling ({why}) with the "
            "architecture's default: it runs cls, mean or last-token, and pools the prompt's tokens too",
            fix,
        )


def _prompts(files: RepoFiles) -> tuple[tuple[str, str], ...]:
    p = files.st_config.get("prompts")
    return tuple(sorted((str(k), str(v)) for k, v in p.items())) if isinstance(p, dict) else ()


def _shown_prompts(texts: tuple[tuple[str, str], ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The prompt names plan and consent show (Task 10 review I2: the repo's keys, any number and length): at most
    PROMPTS_SHOWN, each at most PROMPT_NAME_MAX characters, and a note of how many more the repo names."""
    fit = [n for n, _ in texts if len(n) <= PROMPT_NAME_MAX]
    names = tuple(fit[:PROMPTS_SHOWN])
    more = len(texts) - len(names)
    note = (
        f"the repo names {more} more prompts (not shown: past {PROMPTS_SHOWN}, or longer than {PROMPT_NAME_MAX} "
        "characters)"
    )
    return names, ((note,) if more else ())


def _prompt_text(text: str) -> str:
    """A prompt's text as vLLM's warning quotes it (Task 10 re-review N1: the repo's, any length): escaped, and past
    PROMPT_TEXT_SHOWN characters its start and its length, as consent shows a long smoke header."""
    if len(text) <= PROMPT_TEXT_SHOWN:
        return shown(repr(text))
    return f"{shown(repr(text[:PROMPT_TEXT_SHOWN]))}... ({len(text)} characters)"


def _default_prompt(args: dict, texts: tuple[tuple[str, str], ...]) -> None:
    """Task 10 review M10: TEI exits at start when --default-prompt-name names no prompt of the repo's prompt config
    (RepoFiles.st_config; router/src/lib.rs:253 and :256 at v1.9.4), so plan refuses it first."""
    asked = args.get("default_prompt_name")
    if asked is None or str(asked) in {n for n, _ in texts}:
        return
    names, _ = _shown_prompts(texts)
    raise GpuboxError(
        "preflight",
        "engine-arg-bad-value",
        f"[engine_args] default_prompt_name = {shown(str(asked))} isn't a prompt "
        f"the repo names ({_names(names) if texts else 'it names none'}), so TEI wouldn't start",
        "set it to one of the repo's prompt names, or remove it",
    )

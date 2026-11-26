"""Text embeddings on TEI's /embed (spec E1): the base model (the Auto class with no head) and its tokenizer, pooled as
the repo's sentence-encoder files say, one vector per input in TEI's shape, [[float]]. For a model TEI and vLLM
don't run (its own code under trust_remote_code, or a model type neither serves).

What it reads, as the sentence-encoder library does (ml-review, embeddings): modules.json (Transformer, Pooling and Normalize
only: any other module would change the vectors, so plan refuses it, select._ray_embeddings), the Pooling module's
config (cls, mean, max, mean_sqrt_len_tokens, weightedmean or lasttoken, and include_prompt), the prompts and
default_prompt_name of its prompts config (PROMPTS), and its encoder config's (ENCODER) max_seq_length and
do_lower_case. A repo with no Pooling config pools by mean (plan warns embeddings-pooling-guessed). The request is
TEI's: `normalize` (default true, TEI's, whatever the repo's Normalize module says), `prompt_name`, `truncate`
(absent: cut, as gpubox's TEI does) and `truncation_direction`."""

from __future__ import annotations

import json
from pathlib import Path

from .errors import ContractError
from .loading import PermanentLoadError
from .stubs import (
    FORWARD_BATCH,
    TRUST,
    library,
    missing_weights,
    model_length,
    on_device,
    pad_ready,
    tei_cut,
    tei_encode,
    tei_flag,
    tei_inputs,
    weights_dtype,
)

# the sentence-encoder library's Pooling config: its legacy keys, each the one mode it names, or "pooling_mode"
MODES = {
    "pooling_mode_cls_token": "cls",
    "pooling_mode_mean_tokens": "mean",
    "pooling_mode_max_tokens": "max",
    "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens": "weightedmean",
    "pooling_mode_lasttoken": "lasttoken",
}
MODULES = ("Transformer", "Pooling", "Normalize")  # the modules.json types this app runs as the library does
POOLING = "1_Pooling/config.json"
PROMPTS = "config_sentence_transformers.json"  # prompts and default_prompt_name, as TEI reads them
ENCODER = "sentence_bert_config.json"  # max_seq_length and do_lower_case  # the Pooling config's place when modules.json names none
GUESSED = "mean"
POOLER = "pooler"  # the base model's pooling layer's parameter prefix: never read here, so weights may lack it
JSON_MAX = 1 << 20  # the most of a repo's small JSON config read


def pooling_of(cfg: dict) -> tuple[str, bool]:
    """A Pooling config's one mode and its include_prompt, or ValueError naming what stands in the way (no mode, or
    several, which the library concatenates)."""
    named = cfg.get("pooling_mode")
    modes = [mode for key, mode in MODES.items() if cfg.get(key) is True]
    modes += [named] if isinstance(named, str) else list(named) if isinstance(named, list) else []
    if any(mode not in MODES.values() for mode in modes):
        raise ValueError(f"its Pooling config names {', '.join(map(str, modes))}, which this app doesn't run")
    if len(modes) != 1:
        raise ValueError(f"its Pooling config sets {', '.join(modes) or 'no pooling mode'}, and one is run")
    return modes[0], cfg.get("include_prompt") is not False


def unknown_modules(modules: list) -> list[str]:
    """The modules.json types this app doesn't run (MODULES). A type's class is its last dotted part, and only that
    is compared (audit 2026-11-17): matching the end of the string let a repo's own `AttentionPooling` pass as the
    library's own `Pooling` module, and this app would then pool its own way."""
    types = [str(m.get("type", "")) for m in modules if isinstance(m, dict)]
    return [t for t in types if t.rsplit(".", 1)[-1] not in MODULES]


def _doc(root: Path, rel: str):
    path = root / rel
    if not path.is_file() or path.stat().st_size > JSON_MAX:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pooling_config(root: Path) -> dict | None:
    """The Pooling module's config, where modules.json puts it, else POOLING; None when the repo has neither."""
    modules = _doc(root, "modules.json")
    for m in modules if isinstance(modules, list) else ():
        if isinstance(m, dict) and str(m.get("type", "")).endswith(".Pooling"):
            folder = str(m.get("path") or "")
            found = _doc(root, f"{folder}/config.json" if folder else "config.json")
            return found if isinstance(found, dict) else {}
    found = _doc(root, POOLING)
    return found if isinstance(found, dict) else None


def load(weights: str, settings: dict, gpus: int = 0):
    lib, root = library(), Path(weights)
    modules = _doc(root, "modules.json")
    bad = unknown_modules(modules if isinstance(modules, list) else [])
    if bad:  # plan refuses it first (select._ray_embeddings); a copy whose files changed still never skips one
        raise PermanentLoadError(f"modules.json has {', '.join(bad)}, which this app doesn't run")
    cfg = _pooling_config(root)
    try:
        mode, with_prompt = pooling_of(cfg) if cfg is not None else (GUESSED, True)
    except ValueError as e:
        raise PermanentLoadError(f"the repo's pooling can't be run: {e}") from None
    model, info = lib.AutoModel.from_pretrained(weights, output_loading_info=True, dtype=weights_dtype(gpus), **TRUST)
    missing = [k for k in missing_weights(info) if k.split(".", 1)[0] != POOLER]
    if missing:
        raise PermanentLoadError(
            f"the weights lack {len(missing)} of the model's parameters (first: {missing[0]}): "
            "randomly initialised layers would answer"
        )
    tok = lib.AutoTokenizer.from_pretrained(weights, **TRUST)
    pad_ready(tok, model)
    st, enc = _doc(root, PROMPTS) or {}, _doc(root, ENCODER) or {}
    prompts = st.get("prompts") if isinstance(st.get("prompts"), dict) else {}
    length = enc.get("max_seq_length")
    limit = length if isinstance(length, int) and not isinstance(length, bool) and length > 0 else None
    return {
        "model": on_device(model.eval(), gpus),
        "tok": tok,
        "mode": mode,
        "with_prompt": with_prompt,
        "prompts": {str(k): str(v) for k, v in prompts.items()},
        "default_prompt": st.get("default_prompt_name"),
        "limit": limit or model_length(tok, model),
        "lower": enc.get("do_lower_case") is True,
    }


def pool(hidden, mask, mode: str, skip: int = 0):
    """The sentence-encoder library's pooling of one batch (float32), padding on either side: the `skip` prompt
    tokens that open each row are left out first (include_prompt false), then cls and lasttoken take each row's first
    and last token left, and the others pool over them."""
    import torch

    hidden, rows = hidden.float(), torch.arange(hidden.shape[0])
    pos = torch.arange(mask.shape[1])[None, :]
    start = mask.argmax(1)[:, None]  # each row's first real token: past any left padding
    keep = (mask.bool() & ~((pos >= start) & (pos < start + skip))).float()
    if mode == "cls":
        return hidden[rows, keep.argmax(1)]
    if mode == "lasttoken":
        return hidden[rows, mask.shape[1] - 1 - keep.flip(1).argmax(1)]
    if mode == "max":
        return hidden.masked_fill(keep[..., None] == 0, float("-inf")).max(1).values
    weights = keep * (pos + 1) if mode == "weightedmean" else keep
    total = (hidden * weights[..., None]).sum(1)
    count = weights.sum(1, keepdim=True).clamp(min=1e-9)
    return total / (count.sqrt() if mode == "mean_sqrt_len_tokens" else count)


def prompt_length(tok, prompt: str) -> int:
    """The prompt's length in tokens as the library counts it: with the tokenizer's special tokens, less a closing
    one."""
    ids = tok(prompt)["input_ids"]
    return len(ids) - (1 if ids and ids[-1] in tok.all_special_ids else 0)


def predict(m: dict, call, settings: dict):
    import torch

    doc = call.doc
    inputs = doc["inputs"]
    texts = [inputs] if isinstance(inputs, str) else list(inputs)
    tei_inputs(call, len(texts))
    name = doc.get("prompt_name") or m["default_prompt"]
    if name is not None and name not in m["prompts"]:
        known = ", ".join(sorted(m["prompts"])) or "none"
        raise ContractError(
            400,
            "invalid-request",
            f"prompt_name {str(name)[:64]!r} isn't one of the model's prompts ({known})",
            param="/prompt_name",
        )
    prompt = m["prompts"].get(name, "") if name is not None else ""
    tok, model = m["tok"], m["model"]
    skip = prompt_length(tok, prompt) if prompt and not m["with_prompt"] else 0
    texts = [prompt + (t.lower() if m["lower"] else t) for t in texts]
    cut, unit = tei_cut(doc, tok), tei_flag(doc, "normalize", True)
    out = []
    with torch.inference_mode():
        for k in range(0, len(texts), FORWARD_BATCH):
            enc = tei_encode(tok, texts[k : k + FORWARD_BATCH], None, cut, m["limit"])
            res = model(**{key: v.to(model.device) for key, v in enc.items()})
            hidden = getattr(res, "last_hidden_state", None)
            vec = pool((res[0] if hidden is None else hidden).cpu(), enc["attention_mask"], m["mode"], skip)
            out.append(torch.nn.functional.normalize(vec, p=2, dim=-1) if unit else vec)
    return torch.cat(out).tolist()

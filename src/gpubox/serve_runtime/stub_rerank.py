"""Reranking on TEI's /rerank (spec E1): a cross-encoder's one-label sequence head (the Auto class, checked) scores
each (query, text) pair as the tokenizer pairs them, in TEI's reply shape, best first: [{"index", "score", "text"?}].
For a model TEI and vLLM don't run (its own code under trust_remote_code, or a model type neither serves).

The score is TEI's: the sigmoid of the head's logit, or the logit itself with `raw_scores` (ml-review, embeddings:
cross-encoder rerankers score pairs jointly; the sentence-encoder library's cross-encoder also applies a sigmoid to one label).
A long pair is cut to the model's length unless `truncate` is false (gpubox's TEI cuts too). A generative reranker,
or one whose card joins query and text in a template of its own, needs its own app (gpubox init --custom)."""

from __future__ import annotations

import os

from .errors import ContractError
from .loading import PermanentLoadError
from .stubs import (
    FORWARD_BATCH,
    TRUST,
    checked_load,
    library,
    model_length,
    on_device,
    pad_ready,
    tei_cut,
    tei_encode,
    tei_flag,
    tei_inputs,
    weights_dtype,
)

# gpubox.toml's rerank_template: one string per pair, as the model card joins them (else the tokenizer's pair)
TEMPLATE = os.environ.get("GPUBOX_RERANK_TEMPLATE", "")


def load(weights: str, settings: dict, gpus: int = 0):
    model = checked_load("AutoModelForSequenceClassification", weights, dtype=weights_dtype(gpus))
    labels = model.config.num_labels
    if labels != 1:  # plan refuses it first (select._ray); a copy whose files changed still never ranks by label 0
        raise PermanentLoadError(f"the head has {labels} labels; a reranker scores with one")
    tok = library().AutoTokenizer.from_pretrained(weights, **TRUST)
    pad_ready(tok, model)
    return on_device(model, gpus), tok, model_length(tok, model)


def _texts(doc: dict) -> tuple[str, list[str]]:
    query, texts = doc.get("query"), doc.get("texts")
    if not isinstance(query, str):
        raise ContractError(400, "invalid-request", "query is a string", param="/query")
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise ContractError(400, "invalid-request", "texts is a list of strings", param="/texts")
    return query, texts


def predict(m, call, settings: dict):
    import torch

    model, tok, limit = m
    doc = call.doc if isinstance(call.doc, dict) else {}
    query, texts = _texts(doc)
    tei_inputs(call, len(texts))
    raw, shown, cut = tei_flag(doc, "raw_scores", False), tei_flag(doc, "return_text", False), tei_cut(doc, tok)
    scores = []
    with torch.inference_mode():
        for k in range(0, len(texts), FORWARD_BATCH):
            chunk = texts[k : k + FORWARD_BATCH]
            joined = [TEMPLATE.replace("{query}", query).replace("{text}", t) for t in chunk] if TEMPLATE else None
            enc = tei_encode(tok, joined or [query] * len(chunk), None if joined else chunk, cut, limit)
            logits = model(**{key: v.to(model.device) for key, v in enc.items()}).logits[:, 0].float()
            scores += (logits if raw else logits.sigmoid()).cpu().tolist()
    ranked = sorted(range(len(texts)), key=lambda i: -scores[i])
    return [{"index": i, "score": scores[i], **({"text": texts[i]} if shown else {})} for i in ranked]

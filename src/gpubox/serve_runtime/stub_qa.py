"""Extractive question answering (study 6.3): the Auto class for the span head and the best span over the context,
across overlapping windows of a long context. The library's QA pipeline is gone in its version 5, so this is that
pipeline's span scoring, generically: each window's start and end logits are softmaxed over its context tokens (and
the classifier token, as the pipeline did), a span scores start x end, at most max_answer_len tokens long, and with
align_to_words its characters are widened to whole words. It answers the best span by probability across windows;
v4 summed same-text duplicates (the same answer in overlapping windows, or aligned to the same words), so with
doc_stride overlap its answer can differ, and its score is at most v4's."""

from __future__ import annotations

from .errors import ContractError
from .stubs import TRUST, checked_load, library, model_length, on_device, params, weights_dtype, whole

ALLOWED = ("max_answer_len", "max_seq_len", "doc_stride", "align_to_words")
WINDOW_BATCH = 8  # windows per forward pass: memory stays flat however long the context
MASKED = -10000.0  # what the pipeline gave a token that can't be in the answer before its softmax


def load(weights: str, settings: dict, gpus: int = 0):
    model = checked_load("AutoModelForQuestionAnswering", weights, dtype=weights_dtype(gpus))
    return on_device(model, gpus), library().AutoTokenizer.from_pretrained(weights, **TRUST)


def _encode(model, tok, q: str, ctx: str, p: dict, call):
    """The question and context in windows of max_seq_len tokens (never past the model's: stubs.model_length, the
    text tasks' one rule, final re-review RT2-B), doc_stride apart, and the context's sequence index (the question
    first unless the tokenizer pads on the left, as the pipeline decided)."""
    asked = whole(p, "max_seq_len", 384, 32, 4096)
    limit = min(asked, model_length(tok, model) or asked)
    first = tok.padding_side == "right"
    room = limit - len(tok(q, add_special_tokens=False)["input_ids"]) - tok.num_special_tokens_to_add(pair=True)
    if room < 2:
        raise ContractError(
            400,
            "input-too-long",
            f"the question leaves no room for the context in a window of {limit} tokens: send a shorter question",
            param="/inputs/question",
        )
    stride = min(whole(p, "doc_stride", 128, 0, 4096), room // 2)
    enc = tok(
        *((q, ctx) if first else (ctx, q)),
        truncation="only_second" if first else "only_first",
        max_length=limit,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    most = call.route.limits.get("max_windows", 32)
    if len(enc["input_ids"]) > most:  # each window is a forward pass: bound the work inside the 60 s reply cap
        raise ContractError(
            400,
            "input-too-long",
            f"the context needs {len(enc['input_ids'])} windows of {limit} "
            f"tokens; at most {most}: send a shorter context",
            param="/inputs/context",
        )
    return enc, 1 if first else 0


def predict(m, call, settings: dict):
    import torch

    model, tok = m
    p = params(call, ALLOWED)
    q, ctx = call.doc["inputs"]["question"], call.doc["inputs"]["context"]
    longest = whole(p, "max_answer_len", 15, 1, 512)
    words = p.get("align_to_words", True) is not False
    enc, seq = _encode(model, tok, q, ctx, p, call)
    offsets = enc.pop("offset_mapping")
    enc.pop("overflow_to_sample_mapping", None)
    starts, ends = [], []
    with torch.inference_mode():
        for k in range(0, len(offsets), WINDOW_BATCH):
            out = model(**{key: v[k : k + WINDOW_BATCH].to(model.device) for key, v in enc.items()})
            starts.append(out.start_logits.float().cpu())
            ends.append(out.end_logits.float().cpu())
    start_logits, end_logits = torch.cat(starts), torch.cat(ends)
    best = None
    for i in range(len(offsets)):
        ids = enc.sequence_ids(i)
        idx = torch.tensor([j for j, s in enumerate(ids) if s == seq], dtype=torch.long)
        if not len(idx):  # the question filled the window
            continue
        keep = torch.zeros(len(ids), dtype=torch.bool)
        keep[idx] = True
        if tok.cls_token_id is not None:  # the pipeline kept the classifier token in the softmax, then zeroed it
            keep |= enc["input_ids"][i] == tok.cls_token_id
        start = torch.where(keep, start_logits[i], MASKED).softmax(-1)[idx]
        end = torch.where(keep, end_logits[i], MASKED).softmax(-1)[idx]
        grid = torch.tril(torch.triu(start[:, None] * end[None, :]), longest - 1)
        score, flat = grid.flatten().max(0)
        a, b = divmod(int(flat), len(idx))
        if best is None or float(score) > best[0]:
            best = (float(score), i, int(idx[a]), int(idx[b]))
    if best is None:
        return {"answer": "", "score": 0.0, "start": 0, "end": 0}
    score, i, a, b = best
    s, e = int(offsets[i][a][0]), int(offsets[i][b][1])
    if words and enc.is_fast:  # whole words, as the pipeline's align_to_words did
        word_a, word_b = enc.token_to_word(i, a), enc.token_to_word(i, b)
        if word_a is not None and word_b is not None:
            s = enc.word_to_chars(i, word_a, sequence_index=seq)[0]
            e = enc.word_to_chars(i, word_b, sequence_index=seq)[1]
    return {"answer": ctx[s:e], "score": score, "start": s, "end": e}

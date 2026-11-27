"""Summarization and text2text (study 6.3): the Auto class for sequence-to-sequence models, with the model's own
settings first: its task_specific_params for the task (a prefix, beams, lengths, no_repeat_ngram_size) over its
generation_config.json, then the caller's generate_parameters, each checked. With no length from the caller or the
task's settings, generation stops at the checkpoint's own max_length, else DEFAULT_NEW_TOKENS; always at max_time
(55 s, inside SageMaker's 60 s, or the checkpoint's own shorter max_time) counted from the call's arrival
(stubs.started_at), and at most MAX_NEW_TOKENS new tokens. An answer the deadline cut is marked (stubs.marked). The
library's pipelines for these tasks are gone in its version 5.

The input is cut to the model's own length by default: gpubox's choice (a long document still gets an answer, from
its start), and the app's README says so; truncation "do_not_truncate" refuses a longer one (400 input-too-long)
instead of cutting it."""

from __future__ import annotations

from .errors import ContractError
from .stubs import (
    TRUST,
    bounded,
    checked_load,
    library,
    marked,
    max_time_of,
    model_length,
    no_cut,
    on_device,
    own_length,
    params,
    started_at,
    time_bound,
    too_long,
    weights_dtype,
)

MAX_NEW_TOKENS = 1024
DEFAULT_NEW_TOKENS = 256
MAX_BEAMS = 8  # each beam is a copy of the decoder's work: 8 stays inside the 60 s reply on a CPU copy (heuristic)
# generate_parameters gpubox honours, each with its range (ints where both bounds are ints); booleans apart.
NUMBERS = {
    "max_new_tokens": (1, MAX_NEW_TOKENS),
    "min_new_tokens": (0, MAX_NEW_TOKENS),
    "num_beams": (1, MAX_BEAMS),
    "temperature": (0.01, 100.0),
    "top_p": (0.01, 1.0),
    "top_k": (0, 1000),
    "repetition_penalty": (0.01, 100.0),
    "no_repeat_ngram_size": (0, 64),
    "length_penalty": (-100.0, 100.0),
}
FLAGS = ("do_sample", "early_stopping")
OWN = (*NUMBERS, *FLAGS, "max_length", "min_length")  # what the model's own task_specific_params may set
KEY = {"summarization": "summary_text", "text2text-generation": "generated_text"}
DEFAULT_LENGTH = 1024  # a model that records no length (no tokenizer length, no max_position_embeddings)


def load(weights: str, settings: dict, gpus: int = 0):
    model = checked_load("AutoModelForSeq2SeqLM", weights, dtype=weights_dtype(gpus))
    return on_device(model, gpus), library().AutoTokenizer.from_pretrained(weights, **TRUST)


def generation(model, task: str, asked: dict) -> tuple[str, dict]:
    """The prefix and generate() settings: the model's own for the task, then the caller's (checked)."""
    own = dict((getattr(model.config, "task_specific_params", None) or {}).get(task.split("-", 1)[0], {}))
    prefix = str(own.pop("prefix", ""))
    where = "/parameters/generate_parameters"
    unknown = sorted(set(asked) - set(NUMBERS) - set(FLAGS))
    if unknown:
        raise ContractError(
            400,
            "unsupported-parameter",
            f"generate_parameters takes {', '.join([*NUMBERS, *FLAGS])}; not {', '.join(unknown)}",
            param=f"{where}/{unknown[0]}",
        )
    for flag in FLAGS:
        value = asked.get(flag, False)
        if not (isinstance(value, bool) or (flag == "early_stopping" and value == "never")):
            raise ContractError(400, "invalid-request", f"{flag} is true or false", param=f"{where}/{flag}")
    checked = {k: bounded(asked, k, 0, *NUMBERS[k], where=where) for k in asked if k in NUMBERS}
    gen = {**{k: v for k, v in own.items() if k in OWN}, **{k: asked[k] for k in FLAGS if k in asked}, **checked}
    if "max_new_tokens" not in gen:  # the model's own length: the task's, else its generation_config's, else ours
        length = gen.get("max_length")
        gen["max_new_tokens"] = length if isinstance(length, int) else own_length(model) or DEFAULT_NEW_TOKENS
    gen["max_new_tokens"] = min(int(gen["max_new_tokens"]), MAX_NEW_TOKENS)
    gen.pop("max_length", None)  # max_new_tokens holds the length: never both
    if {"max_new_tokens", "min_new_tokens"} & set(asked):  # the caller's lengths win over the model's own minimum
        gen.pop("min_length", None)
    if gen.get("min_new_tokens", 0) > gen["max_new_tokens"]:
        raise ContractError(
            400, "invalid-request", "min_new_tokens is more than max_new_tokens", param=f"{where}/min_new_tokens"
        )
    if isinstance(gen.get("num_beams"), int):
        gen["num_beams"] = min(gen["num_beams"], MAX_BEAMS)
    return prefix, gen


def predict(m, call, settings: dict):
    import torch

    model, tok = m
    task = settings["task"]
    p = params(call, ("generate_parameters", "clean_up_tokenization_spaces", "truncation"))
    asked = p.get("generate_parameters") or {}
    prefix, gen = generation(model, task, asked if isinstance(asked, dict) else {})
    strict = no_cut(p)  # the text tasks' one rule (stubs.no_cut, too_long, model_length)
    texts = call.doc["inputs"] if isinstance(call.doc["inputs"], list) else [call.doc["inputs"]]
    limit = model_length(tok, model) or DEFAULT_LENGTH
    if strict:
        n = max(len(ids) for ids in tok([prefix + t for t in texts])["input_ids"])
        if n > limit:
            raise too_long(n, limit)
    enc = tok([prefix + t for t in texts], truncation=True, max_length=limit, padding=True, return_tensors="pt")
    seconds = max_time_of(getattr(model.generation_config, "max_time", None), settings["max_time_s"])
    started = started_at(call, seconds)  # RT-3: from the call's arrival, not from when the model thread took it
    with torch.inference_mode():
        out = model.generate(**{k: v.to(model.device) for k, v in enc.items()}, **gen, **time_bound(started, seconds))
    clean = p.get("clean_up_tokenization_spaces", True) is not False
    decoded = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=clean)
    # the HF spec's output is a list, one item per input; marked when the deadline cut it (RT-4)
    return marked([{KEY[task]: t} for t in decoded], call, started=started, seconds=seconds)

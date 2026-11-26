"""The default for the tasks the Hub library's pipeline serves (study 6.3): text, token and zero-shot classification,
fill-mask, image and zero-shot image classification, object and zero-shot object detection, segmentation and audio
classification. The head is loaded with the Auto class the library's pipeline would pick and checked first
(checked_pipeline); the output is the task's HF spec shape; parameters outside the spec's list are refused, not
ignored; media is what the runtime decoded.

The text tasks hold one rule for a long input (final review RT-2, RT-5): it is cut to the model's length by default
(stubs.model_length; the app's README says so), and `"truncation": "do_not_truncate"` gets a 400 input-too-long
instead; never a 500. Token classification with `stride` and an aggregation reads the whole text in windows, so
nothing is cut; zero-shot cuts the text, never a label's hypothesis; fill-mask answers 400 when its mask falls past
the cut. A value the library would refuse with its own ValueError (a 500) is a 400 here first (RT-6)."""

from __future__ import annotations

import json
import string

from .errors import ContractError
from .loading import FATAL_PREFIXES, PermanentLoadError
from .stubs import (
    audio_input,
    bound_tokenizer,
    bounded,
    checked_pipeline,
    model_length,
    no_cut,
    params,
    png_base64,
    too_long,
    whole,
)

ENTAILMENT = "entail"  # how zero-shot classification finds the NLI head's entailment label (as the library does)
PARAMS = {
    "text-classification": ("top_k", "function_to_apply", "truncation"),
    "token-classification": ("aggregation_strategy", "ignore_labels", "stride", "truncation"),
    "zero-shot-classification": ("candidate_labels", "hypothesis_template", "multi_label", "truncation"),
    "fill-mask": ("top_k", "targets", "truncation"),
    "image-classification": ("top_k", "function_to_apply"),
    "zero-shot-image-classification": ("candidate_labels", "hypothesis_template"),
    "object-detection": ("threshold",),
    "image-segmentation": ("threshold", "mask_threshold", "overlap_mask_area_threshold", "subtask"),
    "zero-shot-object-detection": ("candidate_labels", "threshold"),
    "audio-classification": ("top_k", "function_to_apply"),
}
IMAGE = frozenset(
    {
        "image-classification",
        "zero-shot-image-classification",
        "object-detection",
        "image-segmentation",
        "zero-shot-object-detection",
    }
)
LABELS = frozenset({"zero-shot-classification", "zero-shot-image-classification", "zero-shot-object-detection"})
# One input per call and one answer per input, so Serve's dynamic batch can join calls (PS4: on a GPU, or for the
# throughput goal). Zero-shot (labels per call), detection and segmentation stay one call at a time.
BATCHABLE = frozenset(
    {"text-classification", "token-classification", "fill-mask", "image-classification", "audio-classification"}
)
THRESHOLDS = ("threshold", "mask_threshold", "overlap_mask_area_threshold")
TEXT = frozenset({"text-classification", "token-classification", "zero-shot-classification", "fill-mask"})
# RT-1: the library formats hypothesis_template once per label (str.format), so a format spec pads every label to its
# width ('{:999999999}': gigabytes from a 100-byte request) and an attribute reads the label's: one bare field only
MAX_TEMPLATE = 1000  # characters (the image route has no max_input_length to hold it)
LABEL_FIELDS = ("", "0")  # {} or {0}: the label, as str.format and the library take it
DEFAULT_TEMPLATE = "This example is {}."  # the library's zero-shot default
IMAGE_TEMPLATE = "This is a photo of {}."  # its zero-shot image classification default
NO_AGGREGATION = "none"
SUBTASKS = ("semantic", "instance", "panoptic")  # the segmentation pipeline's: each needs its post_process_* method


def checked_template(template: object) -> str:
    """hypothesis_template, or 400 invalid-request (final review RT-1): exactly one replacement field, {} or {0},
    with no conversion and no format spec (literal {{ and }} aside), at most MAX_TEMPLATE characters."""
    bad = ContractError(
        400,
        "invalid-request",
        "hypothesis_template takes one {} for the label and no format spec "
        f"or conversion, at most {MAX_TEMPLATE} characters",
        param="/parameters/hypothesis_template",
    )
    if not isinstance(template, str) or len(template) > MAX_TEMPLATE:
        raise bad
    try:
        fields = [(name, spec, conv) for _, name, spec, conv in string.Formatter().parse(template) if name is not None]
    except ValueError as e:  # an unmatched brace
        raise bad from e
    if len(fields) != 1 or fields[0][0] not in LABEL_FIELDS or fields[0][1] or fields[0][2] is not None:
        raise bad
    return template


def load(weights: str, settings: dict, gpus: int = 0):
    task = settings["pipeline_task"]
    pipe = checked_pipeline(task, weights, gpus)
    if task in TEXT:  # RT-2: the library's own cut ends where the model's positions do
        bound_tokenizer(pipe.tokenizer, pipe.model)
    labels = getattr(pipe.model.config, "label2id", None) or {}
    if task == "zero-shot-classification" and not any(str(k).lower().startswith(ENTAILMENT) for k in labels):
        # the library would score every label by the last logit (often contradiction), with only a warning
        raise PermanentLoadError(
            f"zero-shot classification scores labels by the model's entailment label, and its "
            f"labels ({', '.join(map(str, labels)) or 'none'}) name none: pick an NLI model "
            "whose config names it"
        )
    return pipe


def squash(config) -> str:
    """The function a classification head's scores take, from its config, as the library's text pipeline picks it:
    a regression head's raw value, a multi-label or one-logit head's sigmoid, else softmax (its audio pipeline always
    softmaxes)."""
    if config.problem_type == "regression":
        return "none"
    if config.problem_type == "multi_label_classification" or config.num_labels == 1:
        return "sigmoid"
    return "softmax"


def _input(pipe, call, task: str):
    if task in IMAGE:
        return call.image()
    if task == "audio-classification":
        return audio_input(call, pipe.feature_extractor.sampling_rate)
    return call.doc["inputs"]


def _invalid(message: str, param: str) -> ContractError:
    return ContractError(400, "invalid-request", message, param=param)


def _windows(pipe, kw: dict) -> None:
    """RT-6: stride as the library takes it (else its ValueError, a 500): with an aggregation other than none, under
    what a window holds (the model's length less the tokenizer's special tokens, as the library counts it: RT6-A),
    on a fast tokenizer."""
    kw["stride"] = whole(kw, "stride", 0, 0, 512)
    if str(kw.get("aggregation_strategy", NO_AGGREGATION)).lower() == NO_AGGREGATION:
        raise _invalid(
            "stride reads a long text in windows and needs an aggregation_strategy other than none",
            "/parameters/stride",
        )
    tok = getattr(pipe, "tokenizer", None)
    limit = model_length(tok, getattr(pipe, "model", None)) if tok is not None else None
    special = tok.num_special_tokens_to_add() if tok is not None and limit is not None else 0
    if limit is not None and kw["stride"] >= limit - special:
        raise _invalid(
            f"stride is under the {limit - special} tokens a window holds (the model's {limit} less "
            f"{special} special tokens)",
            "/parameters/stride",
        )
    if tok is not None and not getattr(tok, "is_fast", True):
        raise _invalid("stride needs the model's fast tokenizer, which it lacks", "/parameters/stride")


def _subtask(pipe, kw: dict) -> None:
    """RT-6: a segmentation subtask the model's image processor has a post-processing for (else the library's
    ValueError, a 500)."""
    asked = kw["subtask"]
    processor = getattr(pipe, "image_processor", None)
    has = asked in SUBTASKS and (processor is None or hasattr(processor, f"post_process_{asked}_segmentation"))
    if not has:
        found = [s for s in SUBTASKS if processor is not None and hasattr(processor, f"post_process_{s}_segmentation")]
        raise _invalid(f"subtask takes {', '.join(found) or 'none'} for this model", "/parameters/subtask")


def _hypotheses(kw: dict, default: str = DEFAULT_TEMPLATE) -> list[str]:
    labels = kw.get("candidate_labels") or []
    labels = [s.strip() for s in labels.split(",") if s.strip()] if isinstance(labels, str) else labels
    return [kw.get("hypothesis_template", default).format(label) for label in labels]


def _labels_fit(pipe, task: str, kw: dict) -> None:
    """Audit runtime.0: the zero-shot image pipelines tokenize each label (with the template, on image
    classification) uncut, and a text tower raises past its positions (a 500). Past the model's length
    (model_length): 400 input-too-long. shortcut: the one model type whose pipeline cuts at a fixed length gets the 400
    too; key on that pipeline's own cut if its callers want the cut back."""
    tok = getattr(pipe, "tokenizer", None)
    if tok is None:
        return
    limit = model_length(tok, getattr(pipe, "model", None))
    if limit is None:
        return
    texts = _hypotheses(kw, IMAGE_TEMPLATE) if task == "zero-shot-image-classification" else kw["candidate_labels"]
    n = max(len(ids) for ids in tok(texts)["input_ids"])
    if n > limit:
        raise ContractError(
            400,
            "input-too-long",
            f"a label is {n} tokens as the model reads it; it reads at most {limit}: send a shorter label",
            param="/parameters/candidate_labels",
        )


def _hypotheses_fit(tok, kw: dict, limit: int) -> None:
    """Final re-review RT5-B, in both modes: zero-shot cuts the text, never a hypothesis, so the longest hypothesis
    alone, with the pair's special tokens and one text token, must fit the model's length; past it the library retries
    the pair untruncated (a 500). 400 input-too-long naming the template when it alone is too long, else the labels.
    N-4: the library refuses a first hypothesis equal to its template (a label of "{}" under it) with a ValueError."""
    template = kw.get("hypothesis_template", DEFAULT_TEMPLATE)
    hypotheses = _hypotheses(kw) or [template.format("")]
    if hypotheses[0] == template:
        raise _invalid("a label can't be the hypothesis template's own field", "/parameters/candidate_labels")
    room = limit - tok.num_special_tokens_to_add(pair=True) - 1

    def tokens(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    n = max(tokens(h) for h in hypotheses)
    if n > room:
        param = "hypothesis_template" if tokens(template.format("")) > room else "candidate_labels"
        raise ContractError(
            400,
            "input-too-long",
            f"a label's hypothesis is {n} tokens; with the text and the special "
            f"tokens the model reads at most {room}: send a shorter {param.replace('_', ' ')}",
            param=f"/parameters/{param}",
        )


def _cut(pipe, task: str, x, kw: dict, strict: bool) -> None:
    """RT-2, RT-5: the text tasks' one rule. Cut at the model's length (text classification and fill-mask through
    the tokenizer's own truncation; token and zero-shot classification cut there themselves, with the tokenizer
    bound at load), or, `strict` (do_not_truncate), 400 input-too-long past it. A fill-mask input whose mask the cut
    would drop is a 400 too, and so is a zero-shot hypothesis too long alone (_hypotheses_fit). Without a length
    (model_length), nothing is counted."""
    tok = getattr(pipe, "tokenizer", None)
    if tok is None:
        return
    limit = model_length(tok, getattr(pipe, "model", None))
    if limit is None:
        return
    texts = x if isinstance(x, list) else [x]
    if task == "zero-shot-classification":
        _hypotheses_fit(tok, kw, limit)
    if task == "text-classification":
        kw.update(truncation=True, max_length=limit)  # the pipeline hands tokenizer arguments to its tokenizer
    elif task == "fill-mask":
        kw["tokenizer_kwargs"] = {"truncation": True, "max_length": limit}
        for t, kept in zip(texts, tok(texts, truncation=True, max_length=limit)["input_ids"], strict=True):
            if tok.mask_token_id not in kept:
                raise too_long(len(tok(t)["input_ids"]), limit, f", and the mask {tok.mask_token} falls past the cut")
    if not strict or (task == "token-classification" and "stride" in kw):  # windows read the whole text
        return
    if task == "zero-shot-classification":
        n = max(len(tok(t, h)["input_ids"]) for t in texts for h in _hypotheses(kw))
    else:
        n = max(len(ids) for ids in tok(texts)["input_ids"])
    if n > limit:
        how = (
            "; or send stride with an aggregation_strategy other than none to read it all in windows"
            if task == "token-classification"
            else ""
        )
        raise too_long(n, limit, how)


def _prepare(pipe, call, settings: dict):
    """The pipeline's input and keyword arguments for one call, every check before the model runs."""
    task = settings["pipeline_task"]
    kw = params(call, PARAMS[task])
    if "hypothesis_template" in kw:
        kw["hypothesis_template"] = checked_template(kw["hypothesis_template"])
    for key in THRESHOLDS:
        if key in kw:
            kw[key] = bounded(kw, key, 0.0, 0.0, 1.0)
    if "stride" in kw:
        _windows(pipe, kw)
    if "subtask" in kw:
        _subtask(pipe, kw)
    strict = no_cut(kw) if task in TEXT else False
    if task == "audio-classification" and "function_to_apply" not in kw:
        kw["function_to_apply"] = squash(pipe.model.config)
    if task in LABELS and not kw.get("candidate_labels"):
        raise ContractError(
            400, "invalid-request", "candidate_labels needs at least one label", param="/parameters/candidate_labels"
        )
    if task in LABELS & IMAGE:
        _labels_fit(pipe, task, kw)
    x = _input(pipe, call, task)
    if task == "fill-mask":
        mask = pipe.tokenizer.mask_token
        if any(t.count(mask) != 1 for t in (x if isinstance(x, list) else [x])):
            raise ContractError(
                400, "invalid-request", f"each input needs the mask token {mask}, once", param="/inputs"
            )
        if "targets" in kw:
            try:
                pipe.get_target_ids(kw["targets"])  # RT-6: the library's ValueError when it finds no target token
            except ValueError as e:
                raise _invalid("targets needs one with a token in the model's vocabulary", "/parameters/targets") from e
    if task in TEXT:
        _cut(pipe, task, x, kw, strict)
    return x, kw


def _shape(call, task: str, out):
    """One call's answer in the task's HF spec shape."""
    if task == "zero-shot-classification":
        rows = out if isinstance(out, list) else [out]
        shaped = [
            [{"label": label, "score": score} for label, score in zip(r["labels"], r["scores"], strict=True)]
            for r in rows
        ]
        return shaped if isinstance(out, list) else shaped[0]
    if task == "image-segmentation":
        limit = call.route.limits.get("max_masks", 32)
        out = sorted(out, key=lambda m: -(m.get("score") or 0))[:limit]
        return [{"label": m["label"], "score": m.get("score"), "mask": png_base64(m["mask"])} for m in out]
    if task in BATCHABLE and not isinstance(out, list):
        out = [out]  # in a batch, a top-1 classification is one dict per input; alone it is a list of one
    return out  # numpy and torch values: ingress._encode makes them JSON


def predict(pipe, call, settings: dict):
    x, kw = _prepare(pipe, call, settings)
    return _shape(call, settings["pipeline_task"], pipe(x, **kw))


def predict_batch(pipe, calls: list, settings: dict) -> list:
    """Serve's dynamic batch (the task app's @serve.batch method, on the model thread): calls with the same
    parameters run as one pipeline batch, and each gets the answer predict gives it alone. A call's own failure (a
    ContractError, or its own exception) is its item, which the runtime raises for that call only: when a batch fails,
    each of its calls runs alone (final review RT-2, docs M1), so one caller's input never fails the others; never
    after a CUDA failure (FATAL_PREFIXES), which leaves the copy unusable."""
    task = settings["pipeline_task"]
    out: list = [None] * len(calls)
    groups: dict[str, tuple[dict, list]] = {}
    for i, call in enumerate(calls):
        try:
            x, kw = _prepare(pipe, call, settings)
        except ContractError as e:
            out[i] = e
            continue
        groups.setdefault(json.dumps(kw, sort_keys=True, default=str), (kw, []))[1].append((i, call, x))
    for kw, items in groups.values():
        try:
            answers = pipe([x for _, _, x in items], batch_size=len(items), **kw)
        except Exception as e:  # the batch failed: each call alone, so each gets its own answer or its own error
            lost = str(e).startswith(FATAL_PREFIXES)  # the copy is gone: nothing more runs on it
            for i, call, x in items:
                if lost or len(items) == 1:
                    out[i] = e
                    continue
                try:
                    out[i] = _shape(call, task, pipe(x, **kw))
                except Exception as alone:  # this call's own failure
                    out[i] = alone
            continue
        for (i, call, _), answer in zip(items, answers, strict=True):
            out[i] = _shape(call, task, answer)
    return out

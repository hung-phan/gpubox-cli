"""Default load and predict per Ray task (task-endpoints study 6.3): generic code keyed by the task, used for every
model of that task. It reads only the model's own files and generic metadata, never a model ID. The library is the
Hub's standard model library, the one way weights load generically (study 2.1); only this module names it.

What every stub holds to (study 6.3, the contract plan showed):
- a head is loaded with its Auto class and checked (checked_load; for a task the library's pipeline serves, the class
  that pipeline would pick, checked_pipeline): weights that lack it fail `load-failed` at once, never a randomly
  initialised head answering;
- a parameter outside the task's list is refused (params), never ignored, and a number outside its range is a 400
  (bounded);
- media reaches the library only as the runtime decoded it (Call.image, Call.audio), never a path or a URL, which
  the library would open or fetch; audio keeps its own rate (audio_input), so the library's pipeline resamples it as
  its reference does.

Imports of torch, numpy and the library happen inside functions only: the runtime's other modules never pay for them,
and an own-code app that lacks them still imports the runtime."""

from __future__ import annotations

import base64
import importlib
import io
import json
import os
import re
import sys
import time
from fractions import Fraction
from typing import TYPE_CHECKING

from .errors import ContractError
from .ingress import Reply
from .loading import PermanentLoadError

if TYPE_CHECKING:
    from collections.abc import Callable

    from .ingress import Call

LIBRARY = "transformers"
MAX_TOP_K = 32
# The largest reduced numerator or denominator of an audio rate change the library's resampler gets: its windowed-sinc
# kernel holds about (new / gcd) x (old / gcd) values, so a header's odd rate (191,999 Hz to 16 kHz: 16,000 x 192,145
# values, 12 GB) would exhaust memory. Every common rate is far inside it (44.1 kHz to 16 kHz is 160 / 441); past it,
# the runtime's own bounded resampler (media.resample) takes the audio to the model's rate first.
RATIO_MAX = 1000
COUNTERS = (".num_batches_tracked",)  # BatchNorm's training-step counter: a buffer eval never reads (N3)
MAPPINGS = re.compile(r"MODEL_FOR_\w+_MAPPING_NAMES")  # how the library names a task's model-class mapping
# A tokenizer's model_max_length at or past this is the library's "no limit recorded" (it writes 1e30)
UNBOUNDED = 100_000
# How the library's encoders name their learned position table (embeddings.position_embeddings): the structure
# position_limit reads when the tokenizer records no length (RT2-A)
POSITIONS = "position_embeddings"
# One rule for every text task's long input (final review RT-2, RT-5): cut to the model's length by default (the
# app's README says so), or, with the HF spec's "truncation": "do_not_truncate", a 400 input-too-long. The values the
# spec's truncation takes for one text: there is no second sequence to cut.
TRUNCATION = ("do_not_truncate", "longest_first", "only_first")
NO_CUT = "do_not_truncate"
# RT-3: a call with less than this left of its deadline when the model thread takes it is refused (504) rather than
# run for a caller whose adapter answers 504 at 58 s anyway
DEADLINE_FLOOR_S = 2.0
# RT-4: how an answer the deadline cut is marked: SageMaker returns this one container header to the caller, as
# InvokeEndpoint's CustomAttributes
CUT_HEADER = "X-Amzn-SageMaker-Custom-Attributes"
CUT_VALUE = "gpubox-cut=max_time"
# gpubox.toml's trust_remote_code (the human's opt-in): every load here may run the repo's own code (auto_map)
TRUST = {"trust_remote_code": True} if os.environ.get("GPUBOX_TRUST_REMOTE_CODE") == "1" else {}
# The Auto classes the stubs load by name; a pipeline task's head is the class its pipeline would pick
# (checked_pipeline). The Hub tier checks each is in the pinned library (test_pipeline_tasks.py).
AUTO_CLASSES = (
    "AutoModelForQuestionAnswering",  # stub_qa
    "AutoModelForSeq2SeqLM",  # stub_seq2seq
    "AutoModelForImageTextToText",  # stub_caption
    "AutoModel",  # stub_image_features: the backbone; stub_embed: the encoder
    "AutoModelForSequenceClassification",  # stub_rerank
    "AutoImageProcessor",
    "AutoConfig",
    "AutoTokenizer",
)


def library():
    return importlib.import_module(LIBRARY)


def device(gpus: int) -> int:
    """The library's device argument: the copy's GPU (Ray gives the replica its own as device 0), or the CPU."""
    return 0 if gpus else -1


def missing_weights(info: dict) -> list[str]:
    """The parameters a load found no weights for (the library's loading info), sorted; BatchNorm's step counters
    (COUNTERS) aren't among them: eval never reads them, and many checkpoints don't save them."""
    return sorted(k for k in info.get("missing_keys") or () if not k.endswith(COUNTERS))


def checked_load(auto: str, weights: str, **kw):
    """Load with the task's Auto class and refuse weights that lack its head: the library would attach a randomly
    initialised one with only a warning, and answer with plausible noise (study 2.2, Architecture)."""
    model, info = getattr(library(), auto).from_pretrained(weights, output_loading_info=True, **TRUST, **kw)
    missing = missing_weights(info)
    if missing:  # permanent: no retry or replica restart loads a head the files don't have
        raise PermanentLoadError(
            f"the weights lack {len(missing)} parameters {auto} needs (first: {missing[0]}): a randomly initialised "
            "head would answer; this model isn't fine-tuned for the task"
        )
    return model.eval()


def declared_heads(impl) -> frozenset[str] | None:
    """The model classes a pipeline class says it serves: the values of the mappings (MODEL_FOR_*_MAPPING_NAMES) its
    constructor checks the model against (check_model_type). None for a pipeline that checks against none (in 5.19:
    fill-mask, text-to-audio, zero-shot-classification and automatic-speech-recognition)."""
    code = getattr(getattr(impl, "__init__", None), "__code__", None)
    names = code.co_names if code is not None else ()
    if "check_model_type" not in names:
        return None
    module, heads = sys.modules.get(impl.__module__), set()
    for name in names:
        if MAPPINGS.fullmatch(name):
            for value in (getattr(module, name, None) or {}).values():
                heads.update(value if isinstance(value, (tuple, list)) else (value,))
    return frozenset(heads)


def checked_pipeline(task: str, weights: str, gpus: int):
    """The library's pipeline for `task` on the model loaded with the class that pipeline's own load would pick, and
    checked (checked_load), never that unchecked load, which attaches a missing head (a segmentation decoder, a
    vocoder, a text tower) at random with only a warning. Its load's order: the task's Auto classes (the first whose
    mapping holds the model's config class), then a class the config's architectures name (pipelines/base.py
    load_model): the universal and instance segmenters come only that way. That class must be a model class the
    task's pipeline says it serves (declared_heads), so another task's head or a bare model is refused at load; a
    pipeline that says nothing gets no such class (refused rather than plausible noise)."""
    lib = library()
    config = lib.AutoConfig.from_pretrained(weights, **TRUST)
    kind = type(config)
    spec = lib.pipelines.check_task(task)[1]
    # with trust_remote_code the repo's own config class is in no mapping: its auto_map names the Auto classes it has
    own = (getattr(config, "auto_map", None) or {}) if TRUST else {}
    auto = next((a.__name__ for a in spec["pt"] if a.__name__ in own), None)
    # the mapping is how the library's Auto classes match a config to a class: it has no public accessor
    auto = auto or next((a.__name__ for a in spec["pt"] if kind in a._model_mapping), None)  # noqa: SLF001
    served = declared_heads(spec["impl"]) or frozenset()
    named = [n for n in getattr(config, "architectures", None) or () if isinstance(n, str) and n in served]
    models = [n for n in named if isinstance(c := getattr(lib, n, None), type) and issubclass(c, lib.PreTrainedModel)]
    auto = auto or next(iter(models), None)
    if auto is None:  # permanent: the library has no head of this task for the model
        raise PermanentLoadError(
            f"the library's {task} pipeline has no head for model type "
            f"{getattr(kind, 'model_type', kind.__name__)!r}: none of its Auto classes maps it, "
            "and its config names no model class the pipeline serves; write load() and "
            "predict() for it in app/deployment.py"
        )
    return pipeline(task, checked_load(auto, weights, dtype=weights_dtype(gpus)), weights, gpus)


def max_time_of(own, ours: float) -> float:
    """The seconds generation may take: ours (max_time_s), or the checkpoint's own generation_config max_time (`own`)
    where it sets a shorter one; anything else there (unset, not a positive number) leaves ours."""
    usable = isinstance(own, (int, float)) and not isinstance(own, bool) and 0 < own < ours
    return own if usable else ours


def started_at(call: Call, seconds: float, now: Callable[[], float] = time.time) -> float:
    """When a call's deadline started (final review RT-3): its arrival at the replica (Call.arrived, which
    Runtime.handle stamps first), so a call that waited for the model thread gets only what is left of `seconds`,
    never a full max_time past the adapter's 58 s for a caller already gone. Under DEADLINE_FLOOR_S left: 504 timeout,
    before it runs. A generation app's calls wait in the replica (its max_queued_requests is 1: RT3-A), so only the
    one call Serve's own queue holds waits before the stamp. time.time(), the clock the library's
    MaxTimeCriteria reads; now for a call built outside the runtime."""
    t = now()
    started = getattr(call, "arrived", 0.0) or t
    waited = t - started
    if seconds - waited < DEADLINE_FLOOR_S:
        raise ContractError(
            504,
            "timeout",
            f"the call waited {waited:.0f} s for the model, with under "
            f"{DEADLINE_FLOOR_S:.0f} s of its {seconds:.0f} s deadline left: retry, or send fewer calls "
            "at once",
        )
    return started


def time_bound(started: float, seconds: float) -> dict:
    """generate()'s stopping criteria for one call: its one deadline, `seconds` from `started` (started_at)."""
    lib = library()
    return {"stopping_criteria": lib.StoppingCriteriaList([lib.MaxTimeCriteria(seconds, started)])}


def marked(result, call: Call, *, started: float, seconds: float, now: Callable[[], float] = time.time):
    """`result` as answered, marked when the deadline cut it (final review RT-4): generation that reached max_time
    answers what it made, a 200 with CUT_HEADER (InvokeEndpoint's CustomAttributes for a SageMaker caller) and one
    JSON line on stderr; an answer inside its deadline is untouched."""
    if now() < started + seconds:
        return result
    line = {"gpubox": "cut", "reason": "max_time", "max_time_s": seconds, "route": call.route.path}
    print(json.dumps(line), file=sys.stderr, flush=True)
    reply = result if isinstance(result, Reply) else Reply(result)
    reply.headers[CUT_HEADER] = CUT_VALUE
    return reply


def position_limit(model) -> int | None:
    """The positions the model's learned position table holds (final re-review RT2-A), found by its structure, never
    by a model name: the first embedding table whose module name ends in POSITIONS. A table with a padding index p
    numbers its positions from p + 1 (a table of 514 rows with p = 1 reads 512 tokens), so it holds
    num_embeddings - p - 1; without one, num_embeddings. None for a model with no such table (relative or rotary
    positions)."""
    named = getattr(model, "named_modules", None)
    if named is None:
        return None
    table = importlib.import_module("torch").nn.Embedding
    for name, module in named():
        if name.endswith(POSITIONS) and isinstance(module, table):
            pad = module.padding_idx
            return module.num_embeddings - pad - 1 if pad is not None else module.num_embeddings
    return None


def model_length(tok, model=None) -> int | None:
    """The most tokens the model reads (RT-2, one rule for every text task): its tokenizer's model_max_length where it
    records one (under UNBOUNDED), else what its position table holds (position_limit: RT2-A), else its config's
    max_position_embeddings, else None. `model`: the loaded model (its modules and its config)."""
    n = getattr(tok, "model_max_length", None)
    if isinstance(n, int) and not isinstance(n, bool) and 0 < n < UNBOUNDED:
        return n
    own = position_limit(model)
    if own is not None and own > 0:
        return own
    m = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    return m if isinstance(m, int) and not isinstance(m, bool) and m > 0 else None


def bound_tokenizer(tok, model) -> None:
    """A tokenizer that records no length gets the model's (model_length), so the library's own cut (token and
    zero-shot classification truncate at model_max_length) cuts where the model's positions end."""
    limit = model_length(tok, model)
    if tok is not None and limit is not None and model_length(tok) is None:
        tok.model_max_length = limit


def no_cut(p: dict) -> bool:
    """Whether the caller asked not to truncate (RT-2): `truncation` taken out of the parameters, one of TRUNCATION
    (else 400 unsupported-parameter), and True for do_not_truncate."""
    cut = p.pop("truncation", TRUNCATION[1])
    if cut not in TRUNCATION:
        raise ContractError(
            400,
            "unsupported-parameter",
            f"truncation takes {', '.join(TRUNCATION)}: there is one text, no second sequence",
            param="/parameters/truncation",
        )
    return cut == NO_CUT


def too_long(n: int, limit: int, how: str = "") -> ContractError:
    return ContractError(
        400, "input-too-long", f"the input is {n} tokens; the model reads at most {limit}{how}", param="/inputs"
    )


COMPONENTS = ("tokenizer", "image_processor", "feature_extractor", "processor")


def pipeline(task: str, model, weights: str, gpus: int):
    """The library's pipeline for `task` on the copy's device, on the model checked_load loaded from the staged files
    `weights`: each component the task's pipeline class loads (its `_load_<name>` flag isn't False) comes from those
    files, as the pipeline finds them for a model it loads itself, and so does the config the pipeline's other
    side-loads (a CTC decoder's) read."""
    lib = library()
    impl = lib.pipelines.check_task(task)[1]["impl"]
    found: dict = {c: weights for c in COMPONENTS if getattr(impl, f"_load_{c}", None) is not False}
    return lib.pipeline(
        task, model=model, device=device(gpus), dtype=weights_dtype(gpus), config=weights, **TRUST, **found
    )


def own_length(model) -> int | None:
    """The generation length the checkpoint itself sets (its generation_config's max_length, from
    generation_config.json or config.json), when it sets one: what the model was tuned to write."""
    n = getattr(getattr(model, "generation_config", None), "max_length", None)
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


def on_device(model, gpus: int):
    """The model on the copy's GPU when it has one."""
    return model.to("cuda") if gpus else model


def weights_dtype(gpus: int):
    """The dtype the weights load in: the checkpoint's own on a GPU ("auto"), float32 on a CPU copy, where half
    precision is slow or unsupported for many kernels (consensus)."""
    if gpus:
        return "auto"
    import torch

    return torch.float32


def tensors_for(model, batch) -> dict:
    """A processor's tensors on the model's device, floating ones in the model's dtype (a half-precision model on a
    GPU takes half-precision pixels)."""
    return {
        k: v.to(model.device, dtype=model.dtype) if v.is_floating_point() else v.to(model.device)
        for k, v in batch.items()
    }


def params(call: Call, allowed: tuple[str, ...]) -> dict:
    """The request's `parameters`, refused (400 unsupported-parameter) when it names one outside `allowed`: a
    parameter the stub doesn't honour is never silently ignored. top_k, where allowed, is 1 to MAX_TOP_K."""
    p = call.doc.get("parameters") if isinstance(call.doc, dict) else None
    if p is None:
        return {}
    extra = sorted(set(p) - set(allowed))
    if extra:
        raise ContractError(
            400,
            "unsupported-parameter",
            f"{call.route.path} takes parameters {', '.join(allowed) or 'none'}; not {', '.join(extra)}",
            param=f"/parameters/{extra[0]}",
        )
    if "top_k" in p:
        bounded(p, "top_k", 1, 1, MAX_TOP_K)
    return dict(p)


def bounded(p: dict, key: str, default: float, lo: float, hi: float, where: str = "/parameters") -> float:
    """`p[key]` (or `default` when absent) as a number from `lo` to `hi`, else 400 invalid-request naming the range;
    an int where both bounds are ints. The schema checks types; this holds the range a model call can take."""
    value = p.get(key, default)
    whole = isinstance(lo, int) and isinstance(hi, int)
    # the range first: NaN and inf (JSON's 1e400) fail it, where int() of them raises
    usable = isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi
    if not usable or (whole and value != int(value)):
        raise ContractError(
            400,
            "invalid-request",
            f"{key} is {'a whole number ' if whole else ''}from {lo} to {hi}",
            param=f"{where}/{key}",
        )
    return int(value) if whole else float(value)


def whole(p: dict, key: str, default: int, lo: int, hi: int, where: str = "/parameters") -> int:
    """bounded, for a whole number."""
    return int(bounded(p, key, default, lo, hi, where))


def png_base64(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def simple_ratio(rate: int, target: int) -> bool:
    """Whether the library's own resampler can take `rate` to `target` with a small kernel (RATIO_MAX)."""
    ratio = Fraction(target, rate)
    return max(ratio.numerator, ratio.denominator) <= RATIO_MAX


def audio_input(call: Call, target: int) -> dict:
    """The request's audio as the library's audio pipelines take it, {"raw", "sampling_rate"}: the runtime decodes it
    (media.audio_of, with the route's caps), and it keeps its own rate, so the pipeline resamples it with its own
    resampler, as its reference does (Task 14 review: never resampled twice). A rate whose ratio to the model's isn't
    simple (RATIO_MAX) is decoded again at the model's rate by the runtime's bounded resampler instead."""
    samples, rate = call.audio()
    if not simple_ratio(rate, target):
        samples, rate = call.audio(target_sr=target)
    return {"raw": samples, "sampling_rate": rate}


# TEI's request fields on the Ray embeddings and rerank apps (stub_embed, stub_rerank), read with TEI's meaning
SIDES = ("left", "right")
FORWARD_BATCH = 8  # inputs per forward pass: memory stays flat at the route's 32 inputs


def tei_inputs(call: Call, n: int) -> None:
    """At most the route's max_client_batch_size inputs, as TEI and gpubox's proxy hold it (413 too-many-inputs)."""
    limit = call.route.limits.get("max_client_batch_size")
    if not n:
        raise ContractError(400, "invalid-request", "send at least one input", param="/inputs")
    if limit and n > limit:
        raise ContractError(413, "too-many-inputs", f"{n} inputs; {call.route.path} takes at most {limit} per request")


def tei_flag(doc: dict, key: str, default: bool) -> bool:
    """A TEI boolean field (absent or null: `default`), else 400 invalid-request."""
    value = doc.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ContractError(400, "invalid-request", f"{key} is true or false", param=f"/{key}")
    return value


def tei_cut(doc: dict, tok) -> bool:
    """Whether to cut a long input (TEI's `truncate`; absent, gpubox's TEI cuts: its AUTO_TRUNCATE), from the side
    `truncation_direction` names (TEI's default, right), set on the tokenizer for this call."""
    side = doc.get("truncation_direction") or "right"
    if side not in SIDES:
        raise ContractError(
            400, "invalid-request", "truncation_direction is left or right", param="/truncation_direction"
        )
    tok.truncation_side = side
    return tei_flag(doc, "truncate", True)


def tei_encode(tok, texts, pairs, cut: bool, limit: int | None):
    """The tokenizer's tensors for `texts` (and `pairs`, a cross-encoder's second texts), cut at `limit` when `cut`,
    else a 400 input-too-long for one past it."""
    kw = {"truncation": "longest_first", "max_length": limit} if cut and limit else {}
    enc = tok(texts, pairs, padding=True, return_tensors="pt", **kw)
    longest = int(enc["attention_mask"].sum(1).max())
    if limit and longest > limit:
        raise too_long(longest, limit, ': send "truncate": true to cut it')
    return enc


def pad_ready(tok, model) -> None:
    """A tokenizer with no pad token (a decoder's) pads with its end token, and the model is told which it is (a
    decoder's sequence head finds each row's last token by it)."""
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "pad_token_id", None) is None:
        config.pad_token_id = tok.pad_token_id

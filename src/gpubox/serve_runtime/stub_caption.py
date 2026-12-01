"""Image captioning, image-to-text (study 6.3): the Auto class for image-to-text models, the model's own image
processor and tokenizer, and generate() with the model's generation_config.json: the caller's max_new_tokens, else
the checkpoint's own max_length, else DEFAULT_NEW_TOKENS, at most MAX_NEW_TOKENS, and stopped at max_time (55 s,
inside SageMaker's 60 s, or the checkpoint's own shorter max_time) from the call's arrival (stubs.started_at), the
answer then marked as cut (stubs.marked). The library's version 5 has no image-to-text
pipeline (its image-text-to-text pipeline needs a text prompt and a processor an encoder-decoder captioner lacks), so
this is what that pipeline did: pixels in, generated text out."""

from __future__ import annotations

from .stubs import (
    TRUST,
    checked_load,
    library,
    marked,
    max_time_of,
    on_device,
    own_length,
    params,
    started_at,
    tensors_for,
    time_bound,
    weights_dtype,
    whole,
)

DEFAULT_NEW_TOKENS = 64
MAX_NEW_TOKENS = 256


def length(model, p: dict) -> int:
    """How many new tokens a caption may take: the caller's (1 to MAX_NEW_TOKENS), else the checkpoint's own length
    (at most MAX_NEW_TOKENS), else DEFAULT_NEW_TOKENS."""
    default = min(own_length(model) or DEFAULT_NEW_TOKENS, MAX_NEW_TOKENS)
    return whole(p, "max_new_tokens", default, 1, MAX_NEW_TOKENS)


def load(weights: str, settings: dict, gpus: int = 0):
    lib = library()
    model = on_device(checked_load("AutoModelForImageTextToText", weights, dtype=weights_dtype(gpus)), gpus)
    return (
        model,
        lib.AutoImageProcessor.from_pretrained(weights, **TRUST),
        lib.AutoTokenizer.from_pretrained(weights, **TRUST),
    )


def predict(m, call, settings: dict):
    import torch

    model, images, tok = m
    p = params(call, ("max_new_tokens",))
    n = length(model, p)
    pixels = tensors_for(model, images(images=call.image(), return_tensors="pt"))
    seconds = max_time_of(getattr(model.generation_config, "max_time", None), settings["max_time_s"])
    started = started_at(call, seconds)  # RT-3: from the call's arrival
    with torch.inference_mode():
        out = model.generate(**pixels, max_new_tokens=n, **time_bound(started, seconds))
    answer = [{"generated_text": t.strip()} for t in tok.batch_decode(out, skip_special_tokens=True)]
    return marked(answer, call, started=started, seconds=seconds)  # RT-4: a cut answer says so

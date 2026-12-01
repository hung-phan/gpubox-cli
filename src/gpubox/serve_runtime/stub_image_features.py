"""Image embeddings (study 3): the model's backbone (the Auto class with no head) and its image processor, one vector
per image in HF feature-extraction's output shape, [[float]]. HF publishes no request spec for this task, so the body
is the raw image.

The vector is the model's own pooled output where its weights hold the pooler (a self-supervised backbone's is its
normalised classifier token: ml-review, vision, self-supervised backbones; a CNN's is its average pool), else the mean of its
last hidden states (heuristic): over the tokens, or over the map's height and width for a backbone whose last state
is a (batch, channels, height, width) map. A pooler the weights lack would be randomly initialised, and any other
missing weight fails the load (no random layer ever answers). The vectors aren't L2-normalised (nor are the library
pipeline's): normalise them before cosine similarity (ml-review, embeddings)."""

from __future__ import annotations

from .loading import PermanentLoadError
from .stubs import TRUST, library, missing_weights, on_device, tensors_for, weights_dtype

POOLER = "pooler"  # the backbone's pooling layer's parameter prefix, in the library's naming


def load(weights: str, settings: dict, gpus: int = 0):
    lib = library()
    model, info = lib.AutoModel.from_pretrained(weights, output_loading_info=True, dtype=weights_dtype(gpus), **TRUST)
    lacking = missing_weights(info)  # BatchNorm's step counters aside (eval never reads them)
    missing = [k for k in lacking if k.split(".", 1)[0] != POOLER]
    if missing:
        raise PermanentLoadError(
            f"the weights lack {len(missing)} of the backbone's parameters (first: {missing[0]}): "
            "randomly initialised layers would answer"
        )
    pooled = len(missing) == len(lacking)  # the weights hold the pooler (or the backbone has none to lack)
    return on_device(model.eval(), gpus), lib.AutoImageProcessor.from_pretrained(weights, **TRUST), pooled


def predict(m, call, settings: dict):
    import torch

    model, images, pooled = m
    pixels = tensors_for(model, images(images=call.image(), return_tensors="pt"))
    with torch.inference_mode():
        out = model(**pixels)
    vec = getattr(out, "pooler_output", None) if pooled else None
    if vec is None:
        h = out.last_hidden_state  # (batch, tokens, hidden), or a CNN-like (batch, channels, height, width) map
        vec = h.mean(dim=(-2, -1)) if h.ndim == 4 else h.mean(dim=1)
    return vec.reshape(vec.shape[0], -1).float().cpu().tolist()

"""A Ray Serve app for gpubox's Ray image, written by `gpubox init`, for your own code. Edit it to load and call
your model.

gpubox stages the model's files (when gpubox.toml names a model) and sets these on the container:
- GPUBOX_WEIGHTS: the directory that holds the staged files (read-only; unset with no model, and load(weights) gets "");
- GPUBOX_MODEL_ID and GPUBOX_REVISION: the Hub repo ID and the commit sha they came from (unset with no model);
- GPUBOX_GPUS: how many GPUs this copy has (unset on a CPU instance);
- GPUBOX_CPUS: the copy's reserved cores (Ray's num_cpus below, and torch's threads in the model thread);
- GPUBOX_TRUST_REMOTE_CODE: 1 only when gpubox.toml sets trust_remote_code = true (the human's call): pass
  trust_remote_code=TRUST_REMOTE_CODE to from_pretrained to run the repo's own code (auto_map).

Write `load` and `predict` below (each marked EDIT), and list in requirements.txt (beside gpubox.toml) only what they
import that the image lacks; gpubox vendors it. gpubox's
contract runtime (app/gpubox_serve/) does the rest, the same for every app: `route=<path>` in CustomAttributes picks
the route ([invoke] routes in gpubox.toml lists them; /predict by default), unknown routes get 404 with the list, the
load runs once when the copy starts (requests wait for it), on one model thread that then runs one predict at a time;
a load that raises is tried again when a retry can help (a device still starting, memory), then answers 500
load-failed with its cause; an unwritten function answers 501,
and a body over 6 MiB gets 413. Never start threads of your own above GPUBOX_CPUS (PS4: they only contend).
"""

import base64
import binascii
import io
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from gpubox_serve.errors import ContractError
from gpubox_serve.ingress import Reply, Runtime  # noqa: F401  Reply: a non-JSON answer returns one
from PIL import Image, UnidentifiedImageError
from ray import serve
from transformers import AutoModel, AutoProcessor

APP = Path(__file__).parent  # unresolved: Serve pickles App by value, and a ConfigMap mount resolves per pod
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "")
REVISION = os.environ.get("GPUBOX_REVISION", "")
GPUS = int(os.environ.get("GPUBOX_GPUS") or 0)
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)
TRUST_REMOTE_CODE = os.environ.get("GPUBOX_TRUST_REMOTE_CODE") == "1"

# The model's two retrieval prefixes, which it was trained with and which its chat template renders as the system
# message. A query is text only; a passage may carry an image, text, or both.
PREFIXES = {"query": "query:", "passage": "passage:"}
MAX_ITEMS = 32  # one forward pass per item, on one model thread: keep a call inside the invoke timeout
MAX_TOKENS = 32768  # the model's context, text and image tokens together
MAX_EDGE = 1540  # the processor's own ceiling for the longest edge of an image


def load(weights: str):
    """The embedding model and its processor, bf16 on the copy's first GPU.

    No device_map: 2B parameters in bf16 are about 4 GB, so the whole model sits on one card and `.to()` is enough.
    sdpa rather than flash_attention_2, because the pinned Ray image has no flash-attn wheel and the model card's
    FlashAttention 2 is an optimisation, not a requirement.
    """
    if GPUS < 1:
        raise RuntimeError("this model needs a GPU: give the deployment a GPU instance type in gpubox.toml")
    processor = AutoProcessor.from_pretrained(weights, trust_remote_code=TRUST_REMOTE_CODE)
    model = AutoModel.from_pretrained(
        weights, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=TRUST_REMOTE_CODE
    )
    return processor, model.to("cuda:0").eval()


def _image(data, n):
    """One request image, as RGB, with its longest edge inside the processor's ceiling."""
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, TypeError, ValueError) as e:
        raise ContractError(400, "bad-request", f"items[{n}].image is not valid base64", param="items") from e
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ContractError(400, "bad-request", f"items[{n}].image is not a readable image", param="items") from e
    img = img.convert("RGB")
    if max(img.size) > MAX_EDGE:
        img.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)
    return img


def _one(processor, model, kind: str, text: str | None, image) -> list[float]:
    """One 2048-dimensional embedding: the model's own chat template, mean-pooled over the attention mask and
    L2-normalised, which is what the model card does and what makes two embeddings comparable."""
    content = [] if image is None else [{"type": "image", "image": image}]
    if text is not None:
        content.append({"type": "text", "text": text})
    inputs = processor.apply_chat_template(
        [{"role": "system", "content": PREFIXES[kind]}, {"role": "user", "content": content}],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    if inputs["input_ids"].shape[-1] > MAX_TOKENS:
        raise ContractError(
            400, "bad-request", f"one item is over the model's {MAX_TOKENS} tokens: shorten it or shrink its image"
        )
    inputs = inputs.to(model.device)
    if image is not None:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.inference_mode():
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
    return F.normalize(pooled.float(), dim=-1)[0].tolist()


def predict(model, call):
    """Embed texts, page images, or both.

    Body: {"kind": "query" | "passage", "items": [{"text": str, "image": base64}, ...]}, or {"texts": [str, ...]} as
    a shorthand. A query is text only, which is how the model was trained; a passage may carry an image, text or both.
    """
    processor, net = model
    doc = call.doc if isinstance(call.doc, dict) else {}
    kind = doc.get("kind", "query")
    if kind not in PREFIXES:
        raise ContractError(400, "bad-request", f"kind is one of {', '.join(PREFIXES)}", param="kind")
    items = doc.get("items")
    if items is None and isinstance(doc.get("texts"), list):
        items = [{"text": t} for t in doc["texts"]]
    if not isinstance(items, list) or not items:
        raise ContractError(400, "bad-request", 'send {"items": [{"text": ...}]} or {"texts": [...]}', param="items")
    if len(items) > MAX_ITEMS:
        raise ContractError(400, "bad-request", f"at most {MAX_ITEMS} items a call", param="items")

    out = []
    for n, given in enumerate(items):
        item = {"text": given} if isinstance(given, str) else given
        if not isinstance(item, dict):
            raise ContractError(400, "bad-request", f"items[{n}] is a string or an object", param="items")
        text, raw = item.get("text"), item.get("image")
        if text is not None and not isinstance(text, str):
            raise ContractError(400, "bad-request", f"items[{n}].text is a string", param="items")
        if text is None and raw is None:
            raise ContractError(400, "bad-request", f"items[{n}] has neither text nor image", param="items")
        if raw is not None and kind == "query":
            raise ContractError(400, "bad-request", 'a query is text only: send images with kind = "passage"')
        out.append(_one(processor, net, kind, text, None if raw is None else _image(raw, n)))
    return {"embeddings": out, "dim": len(out[0]), "kind": kind}


HANDLERS = {}  # optional: route path -> function(model, call), for an [invoke] route with a function of its own


# PS4: 1.5 x the scaling target 2, as many queued, then 503 at once (never a queue past SageMaker's 60 s).
@serve.deployment(
    max_ongoing_requests=3,
    max_queued_requests=3,
    ray_actor_options={"num_cpus": CPUS, **({"num_gpus": GPUS} if GPUS else {})},
)
class App:
    def __init__(self):
        self.runtime = Runtime.from_app(APP, load=load, predict=predict, handlers=HANDLERS, weights=WEIGHTS)

    async def __call__(self, request):
        return await self.runtime.handle(request)

    def check_health(self):
        self.runtime.check_health()


app = App.bind()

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
from gpubox_serve.errors import ContractError
from gpubox_serve.ingress import Reply, Runtime  # noqa: F401  Reply: a non-JSON answer returns one
from PIL import Image, UnidentifiedImageError
from ray import serve
from transformers import AutoModel, AutoProcessor, GenerationConfig

APP = Path(__file__).parent  # unresolved: Serve pickles App by value, and a ConfigMap mount resolves per pod
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "")
REVISION = os.environ.get("GPUBOX_REVISION", "")
GPUS = int(os.environ.get("GPUBOX_GPUS") or 0)
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)
TRUST_REMOTE_CODE = os.environ.get("GPUBOX_TRUST_REMOTE_CODE") == "1"

# The model takes control tokens, not a sentence. This set asks for Markdown with bounding boxes, element classes and
# the text inside pictures; the model card lists the others. The tokens stay in the answer: the postprocessing in the
# model's own repo (postprocessing.py, staged beside the weights) reads them to get the boxes back.
TASK_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
MAX_NEW_TOKENS = 4096  # the card's own ceiling is 8744; one call has to finish inside the endpoint's invoke timeout
TOKEN_CEILING = 8744
REPETITION_PENALTY = 1.1  # the card's value for this model


def load(weights: str):
    """The parser and its processor, bf16 on the copy's first GPU.

    `trust_remote_code` is required, and in gpubox it is the human's opt-in in gpubox.toml: this repo's config.json
    points `auto_map` at its own config, modeling and processor classes, and transformers has no `nemotron_parse` of
    its own. That is also why this is a Ray app rather than vLLM: a vLLM deployment stages no .py at all, so vLLM
    can't even read this config.json. A Ray app stages the repo's .py beside the weights, and transformers copies it
    (with the relative imports inside it) into the writable module cache gpubox sets for the opt-in.
    """
    if GPUS < 1:
        raise RuntimeError("this model needs a GPU: give the deployment a GPU instance type in gpubox.toml")
    if not TRUST_REMOTE_CODE:
        raise RuntimeError(
            "this repo brings its own model code (auto_map): set trust_remote_code = true in gpubox.toml, which is "
            "the human's opt-in to running it"
        )
    processor = AutoProcessor.from_pretrained(weights, trust_remote_code=True)
    model = AutoModel.from_pretrained(weights, dtype=torch.bfloat16, trust_remote_code=True)
    generation = GenerationConfig.from_pretrained(weights, trust_remote_code=True)
    generation.do_sample = False
    generation.num_beams = 1
    generation.repetition_penalty = REPETITION_PENALTY
    return processor, model.to("cuda:0").eval(), generation


def predict(model, call):
    """Turn one page image into Markdown.

    Body: {"image": "<base64 PNG or JPEG>"}, and optionally {"prompt": "<control tokens>"} for another task or
    {"max_new_tokens": n}. The answer is {"markdown": "<the model's output>"}, control tokens kept. The processor does
    its own resizing onto the model's canvas, so send the page at its own size.
    """
    processor, net, generation = model
    doc = call.doc if isinstance(call.doc, dict) else {}
    raw = doc.get("image")
    if not isinstance(raw, str) or not raw:
        raise ContractError(400, "bad-request", 'send {"image": "<base64 page image>"}', param="image")
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, TypeError, ValueError) as e:
        raise ContractError(400, "bad-request", "image is not valid base64", param="image") from e
    try:
        page = Image.open(io.BytesIO(data))
        page.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ContractError(400, "bad-request", "image is not a readable image", param="image") from e

    prompt = doc.get("prompt", TASK_PROMPT)
    if not isinstance(prompt, str) or not prompt:
        raise ContractError(400, "bad-request", "prompt is a string of the model's control tokens", param="prompt")
    try:
        want = int(doc.get("max_new_tokens", MAX_NEW_TOKENS))
    except (TypeError, ValueError) as e:
        raise ContractError(400, "bad-request", "max_new_tokens is a number", param="max_new_tokens") from e

    inputs = processor(images=[page.convert("RGB")], text=prompt, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        # a generate kwarg overrides the same field of generation_config, so the loaded config stays untouched
        out = net.generate(
            **inputs.to(net.device), generation_config=generation, max_new_tokens=max(1, min(TOKEN_CEILING, want))
        )
    return {"markdown": processor.batch_decode(out, skip_special_tokens=False)[0]}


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

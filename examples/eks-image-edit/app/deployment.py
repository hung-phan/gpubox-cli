"""A Ray Serve app for gpubox's Ray image, written by `gpubox init`, for your own code. Edit it to load and call
your model.

gpubox stages the model's files (when gpubox.toml names a model) and sets these on the container:
- GPUBOX_WEIGHTS: the directory that holds the staged files (read-only; unset with no model, and load(weights) gets "");
- GPUBOX_MODEL_ID and GPUBOX_REVISION: the Hub repo ID and the commit sha they came from (unset with no model);
- GPUBOX_RUN: the training run's output folder (read-only; set only with from_run, `gpubox deploy --from-run`);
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
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from gpubox_serve.errors import ContractError
from gpubox_serve.ingress import Reply, Runtime  # Reply: a PNG is not JSON, so predict returns one
from PIL import Image, UnidentifiedImageError
from ray import serve

APP = Path(__file__).parent  # unresolved: Serve pickles App by value, and a ConfigMap mount resolves per pod
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "")
REVISION = os.environ.get("GPUBOX_REVISION", "")
GPUS = int(os.environ.get("GPUBOX_GPUS") or 0)
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)
TRUST_REMOTE_CODE = os.environ.get("GPUBOX_TRUST_REMOTE_CODE") == "1"


MAX_IMAGES = 3  # the pipeline conditions on a list of references; three is the model card's practical ceiling
MAX_EDGE = 1536  # cap the longest edge of anything we feed or emit: cost and latency scale with pixels
# Low on purpose. Every reference image is folded into the denoising sequence, so each one raises the cost of EVERY
# step, and a call has to finish inside the invoke timeout (about 70 s) because a custom Ray app has no jobs path.
# Measured at 832x480 on 4 x A100: 3 images at 16 steps took 71.2 s and was cancelled, the same 3 at 10 steps 47.7 s.
# Budget about 5 s + steps x 2.6 s for each reference image beyond the first. Raise it per call when you send fewer
# images: 2 images at 16 steps was 46.2 s.
DEFAULT_STEPS = 10


def load(weights: str):
    """The Qwen-Image-Edit-2511 pipeline, bf16, its 20B transformer sharded over this copy's GPUs.

    The transformer's own weights are 40.9 GB, which does not fit one 40 GB A100, so a whole-component placement
    (`device_map="balanced"` on the pipeline) OOMs. Accelerate's `device_map="auto"` splits one model across
    devices instead. Load the transformer first: "auto" reads each GPU's *free* memory, so the text encoder then
    lands past it rather than on top of it.
    """
    if GPUS < 2:
        raise RuntimeError(
            f"Qwen-Image-Edit-2511 needs about 58 GB of GPU memory (transformer 40.9 GB, text encoder 16.6 GB) "
            f"and this copy has {GPUS} GPU(s). Give it a multi-GPU instance type in gpubox.toml."
        )
    from transformers import Qwen2_5_VLForConditionalGeneration

    transformer = QwenImageTransformer2DModel.from_pretrained(
        weights, subfolder="transformer", torch_dtype=torch.bfloat16, device_map="auto"
    )
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        weights, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="auto"
    )
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        weights, transformer=transformer, text_encoder=text_encoder, torch_dtype=torch.bfloat16
    )
    pipe.vae.to("cuda:0")  # not .to() on the pipeline: a device-mapped component refuses to move
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _decode(data, n):
    """One request image, as RGB, with its longest edge capped."""
    if not isinstance(data, str):
        return None, f"images[{n}] must be a base64 string"
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return None, f"images[{n}] is not valid base64"
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError):
        return None, f"images[{n}] is not a readable image"
    img = img.convert("RGB")
    if max(img.size) > MAX_EDGE:
        img.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)
    return img, None


def predict(model, call):
    """Edit the request's images by its instruction, and answer with a PNG.

    Body: {"prompt": str, "images": [base64, ...] (or "image": base64), and optionally "negative_prompt",
    "seed", "num_inference_steps", "true_cfg_scale", "size": "WxH"}.
    """
    doc = call.doc if isinstance(call.doc, dict) else {}
    prompt = doc.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ContractError(400, "bad-request", "prompt is required", param="prompt")

    data = doc.get("images") or ([doc["image"]] if doc.get("image") else [])
    if not isinstance(data, list) or not data:
        raise ContractError(
            400,
            "bad-request",
            "images must be a non-empty list of base64 images (or image: one of them)",
            param="images",
        )
    if len(data) > MAX_IMAGES:
        raise ContractError(400, "bad-request", f"at most {MAX_IMAGES} images", param="images")
    images = []
    for n, item in enumerate(data):
        img, bad = _decode(item, n)
        if bad:
            raise ContractError(400, "bad-request", bad, param="images")
        images.append(img)

    try:
        steps = max(1, min(60, int(doc.get("num_inference_steps", DEFAULT_STEPS))))
        cfg = float(doc.get("true_cfg_scale", 4.0))
        seed = int(doc.get("seed", 0))
        size = doc.get("size")
        height = width = None
        if size is not None:
            width, height = (int(v) for v in str(size).lower().split("x"))
            if not (64 <= width <= MAX_EDGE and 64 <= height <= MAX_EDGE):
                raise ContractError(
                    400, "bad-request", f"size must be within 64x64..{MAX_EDGE}x{MAX_EDGE}", param="size"
                )
    except (TypeError, ValueError) as e:
        raise ContractError(
            400, "bad-request", 'num_inference_steps, true_cfg_scale, seed are numbers; size is "WxH"'
        ) from e

    with torch.inference_mode():
        out = model(
            image=images,
            prompt=prompt,
            negative_prompt=doc.get("negative_prompt", " "),
            true_cfg_scale=cfg,
            height=height,
            width=width,
            num_inference_steps=steps,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return Reply(buf.getvalue(), "image/png")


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

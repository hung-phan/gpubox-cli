# ruff: noqa: INP001  an app bundle deployed as files, not a package
"""Spike E's app (M1b): gpubox's blank skeleton on the contract runtime with load and predict written for SD 1.5. Its
diffusion library and accelerate are vendored (the deps channel, on PYTHONPATH); torch and transformers are the Ray
CUDA image's own. load() times the vendored imports and prints one JSON line, which the spike reads from the IC's
log; predict returns the PNG through Reply. tests/spike/apps/sd15/ stays M0 spike E's (pip at start, no runtime).
"""

import io
import json
import os
import sys
import time
from pathlib import Path

from gpubox_serve.ingress import Reply, Runtime
from ray import serve

APP = Path(__file__).resolve().parent
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
GPUS = int(os.environ.get("GPUBOX_GPUS") or 0)
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)


def load(weights: str):
    import torch  # the image's

    t0 = time.monotonic()
    import accelerate  # pyrefly: ignore[missing-import]  vendored: only in the deployed container
    import diffusers  # vendored
    from diffusers import StableDiffusionPipeline  # the lazy module's real import: the pipeline and its own deps

    import_s = round(time.monotonic() - t0, 2)
    line = {
        "spike": "deps-imported",
        "import_s": import_s,
        "diffusers": diffusers.__version__,
        "diffusers_file": diffusers.__file__,
        "accelerate": accelerate.__version__,
        "accelerate_file": accelerate.__file__,
        "torch": torch.__version__,
        "torch_file": torch.__file__,
        "cuda": torch.cuda.is_available(),
    }
    print(json.dumps(line), file=sys.stderr, flush=True)
    return StableDiffusionPipeline.from_pretrained(weights, torch_dtype=torch.float16, variant="fp16").to("cuda")


def predict(model, call):
    doc = call.doc if isinstance(call.doc, dict) else json.loads(call.body or b"{}")  # the raw route's JSON body
    image = model(doc["inputs"], num_inference_steps=int(doc.get("steps", 15))).images[0]
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Reply(buf.getvalue(), "image/png")


HANDLERS = {}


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


app = App.bind()  # pyrefly: ignore[missing-attribute]  ray's @serve.deployment adds .bind at runtime

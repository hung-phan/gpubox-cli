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

import os
from pathlib import Path

from gpubox_serve.errors import ContractError
from gpubox_serve.ingress import Reply, Runtime  # noqa: F401  Reply: return one for a non-JSON answer
from ray import serve

APP = Path(__file__).parent  # unresolved: Serve pickles App by value, and a ConfigMap mount resolves per pod
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "")
REVISION = os.environ.get("GPUBOX_REVISION", "")
GPUS = int(os.environ.get("GPUBOX_GPUS") or 0)
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)
TRUST_REMOTE_CODE = os.environ.get("GPUBOX_TRUST_REMOTE_CODE") == "1"


def load(weights: str):
    """The tuned classifier the run saved in its model/ folder (GPUBOX_RUN, set by `gpubox deploy --from-run`). The
    base model in `weights` is not used: the run's folder holds the whole tuned model and its tokenizer."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    run = os.environ.get("GPUBOX_RUN", "")
    if not run:
        raise RuntimeError("GPUBOX_RUN is not set: deploy this app with gpubox deploy --from-run <run id>")
    torch.set_num_threads(max(1, int(CPUS)))
    tuned = Path(run) / "model"
    return AutoTokenizer.from_pretrained(tuned), AutoModelForSequenceClassification.from_pretrained(tuned).eval()


def predict(model, call):
    """{"inputs": "<a customer message>"} -> the top intents with their scores, as train.py's score() ranks them."""
    import torch

    text = call.doc.get("inputs") if isinstance(call.doc, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ContractError(400, "bad-request", 'send {"inputs": "<text>"}')
    tokenizer, net = model
    with torch.no_grad():
        probs = net(**tokenizer(text, truncation=True, max_length=64, return_tensors="pt")).logits.softmax(-1)[0]
    top = probs.topk(3)
    return [
        {"label": net.config.id2label[i], "score": round(p, 4)}
        for p, i in zip(top.values.tolist(), top.indices.tolist(), strict=True)
    ]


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

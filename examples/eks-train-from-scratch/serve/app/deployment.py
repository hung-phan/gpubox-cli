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

import json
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
    """The network the run trained: model.pt and model.json in GPUBOX_RUN (set by `gpubox deploy --from-run`)."""
    import torch

    run = os.environ.get("GPUBOX_RUN", "")
    if not run:
        raise RuntimeError("GPUBOX_RUN is not set: deploy this app with gpubox deploy --from-run <run id>")
    meta = json.loads((Path(run) / "model.json").read_text(encoding="utf-8"))
    net = torch.nn.Sequential(
        torch.nn.Linear(4, meta["hidden"]), torch.nn.ReLU(), torch.nn.Linear(meta["hidden"], len(meta["species"]))
    )
    net.load_state_dict(torch.load(Path(run) / "model.pt", weights_only=True))
    return {**meta, "net": net.eval()}


def predict(model, call):
    """{"inputs": [sepal length, sepal width, petal length, petal width] in cm} -> each species with its probability."""
    import torch

    x = call.doc.get("inputs") if isinstance(call.doc, dict) else None
    if not (isinstance(x, list) and len(x) == 4 and all(isinstance(v, (int, float)) for v in x)):
        raise ContractError(400, "bad-request", 'send {"inputs": [4 numbers, in cm]}')
    scaled = (torch.tensor([x], dtype=torch.float32) - torch.tensor(model["mean"])) / torch.tensor(model["std"])
    with torch.no_grad():
        probs = model["net"](scaled).softmax(-1)[0].tolist()
    return sorted(
        ({"label": s, "score": round(p, 4)} for s, p in zip(model["species"], probs, strict=True)),
        key=lambda d: -d["score"],
    )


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

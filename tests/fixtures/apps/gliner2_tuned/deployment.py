"""GLiNER2 with a LoRA adapter from a training run: a test fixture, deployed as the user's own code. Both handles load
at startup (the base from GPUBOX_WEIGHTS; the tuned one is a fresh base plus the adapter in GPUBOX_RUN) and the request
field `adapter` ("none" | "tuned", default "tuned") picks one: no adapter is ever switched per request. The tuned
default threshold is the one the run picked on val. Its packages are vendored from requirements.txt beside gpubox.toml."""

import json
import os
from pathlib import Path

from gpubox_serve.errors import ContractError
from gpubox_serve.ingress import Runtime
from ray import serve

APP = Path(__file__).resolve().parent
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
RUN = Path(os.environ.get("GPUBOX_RUN", ""))
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)


def load(weights: str):
    from gliner2 import GLiNER2

    tuned = GLiNER2.from_pretrained(weights)
    tuned.load_adapter(str(RUN / "adapter"))
    default = json.loads((RUN / "threshold.json").read_text(encoding="utf-8"))["threshold"]
    return {"none": (GLiNER2.from_pretrained(weights), 0.5), "tuned": (tuned, default)}


def predict(model, call):
    body = call.doc
    which = body.get("adapter", "tuned")
    if which not in model:
        raise ContractError(400, "bad-adapter", f'adapter must be "none" or "tuned", not {which!r}')
    handle, default = model[which]
    out = handle.extract_entities(
        body["text"],
        body["labels"],
        threshold=float(body.get("threshold", default)),
        include_confidence=True,
        include_spans=True,
    )
    # today's reply shape (the old fixture's JSONResponse({"entities": ...})): playground.json and the hero T2s read it
    return {
        "entities": [
            {"label": label, "text": e["text"], "start": e["start"], "end": e["end"], "score": e.get("confidence")}
            for label, items in out["entities"].items()
            for e in items
        ]
    }


@serve.deployment(max_ongoing_requests=3, max_queued_requests=3, ray_actor_options={"num_cpus": CPUS})
class App:
    def __init__(self):
        self.runtime = Runtime.from_app(APP, load=load, predict=predict, handlers={}, weights=WEIGHTS)

    async def __call__(self, request):
        return await self.runtime.handle(request)

    def check_health(self):
        self.runtime.check_health()


app = App.bind()

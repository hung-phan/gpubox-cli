"""GLiNER2 on gpubox's contract runtime: a test fixture, deployed as the user's own code (product-decisions,
2026-10-13). It is the skeleton init writes with load and predict written, as an agent writes them, and PS4's
defaults (perf design 8.1, t2-b0-a0): torch threads = the copy's reserved cores (the runtime sets them from
GPUBOX_CPUS), no batching, no async offload. Its package is vendored from requirements.txt beside gpubox.toml, so it
runs network isolated (the v 3 default, unless gpubox.toml sets network = "open"); the weights come only from GPUBOX_WEIGHTS."""

import os
from pathlib import Path

from gpubox_serve.ingress import Runtime
from ray import serve

APP = Path(__file__).resolve().parent
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)


def load(weights: str):
    from gliner2 import GLiNER2

    return GLiNER2.from_pretrained(weights)


def predict(model, call):
    body = call.doc
    out = model.extract_entities(
        body["text"],
        body["labels"],
        threshold=float(body.get("threshold", 0.5)),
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

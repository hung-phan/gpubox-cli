# ruff: noqa: INP001  an app bundle deployed as a script, not a package
"""S3's serving app: GLiNER2 base plus the S3 LoRA adapter on the Ray Serve SageMaker CPU DLC (Python 3.13).

ML review finding 4: two model handles loaded at startup, `base` and `tuned` (a fresh base + load_adapter, the same
load path the training job scored), and the request field `adapter: "none" | "tuned"` picks one. Never load an
adapter per request. Finding 8: the adapter's gpubox-run.json must name the base repo@sha this IC serves, or the app
refuses to load. The threshold goes into extract_entities itself (the decode), not a post-filter on 0.5's output.

Channels (AdditionalModelDataSources): `weights` (the base, with gpubox-manifest.json) and `adapter` (the promoted
run output: adapter/, gpubox-run.json).
"""

import json
import os
import sys
import threading
from pathlib import Path

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

WEIGHTS = Path(os.environ.get("GPUBOX_WEIGHTS", "/opt/ml/additional-model-data-sources/weights"))
ADAPTER = Path(os.environ.get("GPUBOX_ADAPTER", "/opt/ml/additional-model-data-sources/adapter"))
LOCKED = [
    "gliner2",
    "peft",
    "transformers",
    "torch",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    "numpy",
    "accelerate",
]


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class Gliner2Lora:
    def __init__(self):
        self.models: dict = {}
        self.error: str | None = None
        self.info: dict = {}
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from importlib.metadata import version

            from gliner2 import GLiNER2

            base_manifest = json.loads((WEIGHTS / "gpubox-manifest.json").read_text(encoding="utf-8"))
            run = json.loads((ADAPTER / "gpubox-run.json").read_text(encoding="utf-8"))
            served, trained = base_manifest, run["base"]
            if (trained["repo"], trained["sha"]) != (served["repo"], served["sha"]):
                raise RuntimeError(
                    f"adapter trained on {trained['repo']}@{trained['sha']}, IC serves {served['repo']}@{served['sha']}"
                )
            base = GLiNER2.from_pretrained(str(WEIGHTS))
            base.eval()
            tuned = GLiNER2.from_pretrained(str(WEIGHTS))
            tuned.load_adapter(str(ADAPTER / "adapter"))
            tuned.eval()
            self.info = {
                "base": f"{served['repo']}@{served['sha']}",
                "python": sys.version.split()[0],
                "versions": {m: version(m) for m in LOCKED},
                "train_versions": run.get("versions"),
                "adapter_files": sorted(p.name for p in (ADAPTER / "adapter").iterdir()),
            }
            self.models = {"none": base, "tuned": tuned}
        except Exception as e:  # surfaced through the load-failed body
            self.error = repr(e)

    async def __call__(self, request: Request):
        body = await request.json()
        if body.get("probe") == "info":
            return JSONResponse({"info": self.info, "error": self.error, "loaded": sorted(self.models)})
        if not self.models:
            if self.error is not None:
                return JSONResponse({"error": "load-failed", "detail": self.error}, status_code=500)
            return JSONResponse({"error": "loading"}, status_code=503)
        which = body.get("adapter", "none")
        if which not in self.models:
            return JSONResponse({"error": "unknown-adapter", "adapter": which}, status_code=400)
        out = self.models[which].extract_entities(
            body["text"],
            body["labels"],
            threshold=float(body.get("threshold", 0.5)),
            include_confidence=True,
            include_spans=True,
        )
        entities = sorted(
            (
                {"label": lab, "text": e["text"], "start": e["start"], "end": e["end"], "score": float(e["confidence"])}
                for lab, items in out["entities"].items()
                for e in items
            ),
            key=lambda e: (e["start"], e["end"], e["label"]),
        )
        return JSONResponse({"entities": entities, "adapter": which})


app = Gliner2Lora.bind()  # pyrefly: ignore[missing-attribute]  ray adds .bind at runtime

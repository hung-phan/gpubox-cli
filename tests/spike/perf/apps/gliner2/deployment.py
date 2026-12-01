# ruff: noqa: INP001  deployed as a script in the Ray bundle, not a package
"""GLiNER2 on the Ray Serve SageMaker DLC: a copy of src/gpubox/templates/apps/gliner2 with the PS4 knobs set by env.

With no GPUBOX_* knob set it behaves exactly like the template: `num_cpus` 1 (so Ray sets OMP_NUM_THREADS=1),
torch's thread count left alone, the synchronous model call made inside `async def __call__`, no batching, and
Ray's default `max_ongoing_requests` of 5.

Knobs (PS4):
- GPUBOX_THREADS: torch.set_num_threads(n), applied in __init__ and again in each calling thread.
- GPUBOX_NUM_CPUS: the replica's Ray `num_cpus` (default 1).
- GPUBOX_BATCH: 0 = off; n = `@serve.batch(max_batch_size=n, batch_wait_timeout_s=0.01)` over GLiNER2's batch_extract.
- GPUBOX_OFFLOAD: 1 = run the model with `await asyncio.to_thread(...)`, so the event loop stays free.
- GPUBOX_MAX_ONGOING: the deployment's `max_ongoing_requests` (default 5, or 16 with batching).

Spike-only routes: {"probe": "ps3"} (or "ps3-burn") returns gpubox_probe.collect() plus Ray's view; {"probe": "host"}
returns the hostname at once (the fast request PS8's guard test uses). Predict responses add "host".
"""

import asyncio
import os
import socket
import threading

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "fastino/gliner2-base-v1")
REVISION = os.environ.get("GPUBOX_REVISION", "main")
ROUTES = ("/predict",)
THREADS = int(os.environ.get("GPUBOX_THREADS", "0"))
NUM_CPUS = float(os.environ.get("GPUBOX_NUM_CPUS", "1"))
BATCH = int(os.environ.get("GPUBOX_BATCH", "0"))
OFFLOAD = os.environ.get("GPUBOX_OFFLOAD", "0") == "1"
MAX_ONGOING = int(os.environ.get("GPUBOX_MAX_ONGOING", "16" if BATCH else "5"))
HOST = socket.gethostname()


def _route(custom_attributes: str) -> str:
    parts = dict(p.strip().split("=", 1) for p in custom_attributes.split(";") if "=" in p)
    return parts.get("route", "") or "/predict"


def _format(out: dict) -> list[dict]:
    return [
        {"label": label, "text": e["text"], "start": e["start"], "end": e["end"], "score": e.get("confidence")}
        for label, items in out["entities"].items()
        for e in items
    ]


def _threads() -> None:
    if THREADS:
        import torch

        if torch.get_num_threads() != THREADS:
            torch.set_num_threads(THREADS)


def entities(model, body: dict) -> list[dict]:
    """One request's entities, exactly as the template computes them."""
    _threads()
    out = model.extract_entities(
        body["text"],
        body["labels"],
        threshold=float(body.get("threshold", 0.5)),
        include_confidence=True,
        include_spans=True,
    )
    return _format(out)


def batch_entities(model, bodies: list[dict]) -> list[list[dict]]:
    """Several requests' entities in one encoder pass per threshold (GLiNER2 2.1.0 batch_extract, one schema per text)."""
    _threads()
    results: list[list[dict] | None] = [None] * len(bodies)
    groups: dict[float, list[int]] = {}
    for i, b in enumerate(bodies):
        groups.setdefault(float(b.get("threshold", 0.5)), []).append(i)
    for threshold, idx in groups.items():
        outs = model.batch_extract(
            [bodies[i]["text"] for i in idx],
            [model.create_schema().entities(bodies[i]["labels"]) for i in idx],
            batch_size=len(idx),
            threshold=threshold,
            include_confidence=True,
            include_spans=True,
        )
        for i, out in zip(idx, outs, strict=True):
            results[i] = _format(out)
    return [r or [] for r in results]


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": NUM_CPUS}, max_ongoing_requests=MAX_ONGOING)
class Gliner2:
    def __init__(self):
        self.model = None
        self.error: str | None = None
        if THREADS:
            import torch

            torch.set_num_threads(THREADS)
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from gliner2 import GLiNER2

            path = WEIGHTS
            if not path:
                from huggingface_hub import snapshot_download

                path = snapshot_download(MODEL_ID, revision=REVISION)
            self.model = GLiNER2.from_pretrained(path)
        except Exception as e:  # surfaced through the load-failed body
            self.error = repr(e)

    @serve.batch(max_batch_size=max(BATCH, 1), batch_wait_timeout_s=0.01)
    async def _batched(self, bodies: list[dict]) -> list[list[dict]]:
        if OFFLOAD:
            return await asyncio.to_thread(batch_entities, self.model, bodies)
        return batch_entities(self.model, bodies)

    async def _predict(self, body: dict) -> list[dict]:
        if BATCH:
            return await self._batched(body)
        if OFFLOAD:
            return await asyncio.to_thread(entities, self.model, body)
        return entities(self.model, body)

    async def _probe(self, kind: str) -> dict:
        import gpubox_probe  # pyrefly: ignore[missing-import]  shipped at the bundle root
        import ray

        facts = await asyncio.to_thread(gpubox_probe.collect, kind == "ps3-burn")
        facts["ray_cluster_resources"] = ray.cluster_resources()
        facts["ray_available_resources"] = ray.available_resources()
        facts["replica"] = {"num_cpus": NUM_CPUS, "threads_knob": THREADS, "batch": BATCH, "offload": OFFLOAD}
        facts["replica"]["max_ongoing_requests"] = MAX_ONGOING
        if self.model is not None:
            import torch

            facts["torch_threads_event_loop"] = torch.get_num_threads()
            facts["torch_threads_worker_thread"] = await asyncio.to_thread(
                lambda: (_threads(), torch.get_num_threads())[1]
            )
        return facts

    async def __call__(self, request: Request):
        route = _route(request.headers.get("x-amzn-sagemaker-custom-attributes", ""))
        if route not in ROUTES:
            return JSONResponse({"error": "unknown-route", "route": route}, status_code=404)
        body = await request.json()
        probe = body.get("probe")
        if probe == "host":
            return JSONResponse({"host": HOST})
        if probe in {"ps3", "ps3-burn"}:
            return JSONResponse(await self._probe(probe))
        if self.model is None:
            if self.error is not None:  # it will never load: say so, so nobody waits for it
                return JSONResponse({"error": "load-failed", "detail": self.error}, status_code=500)
            return JSONResponse({"error": "loading"}, status_code=503)
        return JSONResponse({"entities": await self._predict(body), "host": HOST})


app = Gliner2.bind()  # pyrefly: ignore[missing-attribute]  serve.deployment adds .bind at runtime

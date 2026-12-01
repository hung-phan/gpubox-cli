"""The task catalog (catalog.json): each task kind's engines, in preference order, with each engine's routes, and the
tasks gpubox refuses with their reasons. Adding a task means data here, examples, and a Ray stub (Task 15) or nothing
more for an engine that serves it natively. No entry names a model or a model library."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import resources

from gpubox.serve_runtime.contract import Contract, RouteSpec

PREDICT = "/predict"
DEPLOYMENT = "{deployment}"
# The fixed boundary of the .multipart examples (examples/transcription.multipart), and the Content-Type that sends
# one: a smoke invoke of a form route uses these, never its own copy of the string.
MULTIPART_BOUNDARY = "gpuboxexample"
MULTIPART_CONTENT_TYPE = f"multipart/form-data; boundary={MULTIPART_BOUNDARY}"
EXAMPLE_TYPES = {".png": "image/png", ".wav": "audio/wav", ".multipart": MULTIPART_CONTENT_TYPE}
MASK = "[MASK]"  # the mask token a fill-mask example gets when the tokenizer names none
MASK_SLOT, IMAGE_SLOT = "{mask}", "{image_base64}"  # the placeholders an example file may hold (filled)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    hub: tuple[str, ...]  # the Hub pipeline tags this task serves
    when: str  # "", chat-template, no-chat-template
    engines: dict[str, tuple[RouteSpec, ...]]  # in preference order; each engine's primary route first
    ray: dict = field(default_factory=dict)  # stub, pipeline_task, heads, generation


@dataclass(frozen=True)
class Catalog:
    tasks: dict[str, TaskSpec]
    refused: dict[str, str]
    required: dict[str, tuple[str, ...]] = field(default_factory=dict)  # shape -> the JSON keys a request must have

    def task(self, name: str) -> TaskSpec | None:
        return self.tasks.get(name)

    def contract(
        self,
        task: str,
        engine: str,
        *,
        deployment: str,
        models: tuple[str, ...] = (),
        extra_routes: tuple[str, ...] = (),
        limits: dict[str, dict] | None = None,
    ) -> Contract:
        """A deployment's contract; KeyError for a task or engine the catalog has no row for. Ray catalog tasks also
        answer /predict, an alias of the primary route; `custom` takes its declared [invoke] routes; `{deployment}` in
        a path becomes the deployment ID. `limits` (route path, as the catalog writes it or filled in, to limits)
        overrides the catalog's per deployment: plan sizes vLLM's embedding batch from the model's dimension, TEI's
        from its env, and caps audio seconds on CPU. A proxy-only route is translated to the primary route, so it takes
        the primary's overrides, then its own."""
        rows = [replace(r, path=r.path.replace(DEPLOYMENT, deployment)) for r in self.tasks[task].engines[engine]]
        over = {path.replace(DEPLOYMENT, deployment): v for path, v in (limits or {}).items()}
        primary = over.get(rows[0].path, {})
        routes = [
            replace(r, limits={**r.limits, **(primary if r.proxy_only else {}), **over.get(r.path, {})}) for r in rows
        ]
        if engine == "ray" and task != "custom" and routes[0].path != PREDICT:
            routes.append(replace(routes[0], path=PREDICT, alias_of=routes[0].path))
        if task == "custom":
            seen = {r.path for r in routes}
            for p in dict.fromkeys(extra_routes):  # declared order, each once
                if p not in seen:
                    routes.append(replace(routes[0], path=p, example=""))
        return Contract(task=task, engine=engine, routes=tuple(routes), models=tuple(models))

    def example(self, name: str) -> bytes:
        """An example request's bytes; a name that isn't a plain file name is refused (contracts name examples)."""
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise ValueError(f"not an example name: {name!r}")
        return resources.files("gpubox.contracts").joinpath("examples").joinpath(name).read_bytes()

    def filled(self, name: str, mask: str = MASK) -> bytes:
        """An example with its placeholders filled: {mask} (the tokenizer's mask token) and {image_base64} (the
        catalog's image.png), so every example init writes is a request the route takes as written. (`mask`, not
        `mask_token`: ruff's S107 reads a *_token default as a password.)"""
        raw = self.example(name)
        if not name.endswith(".json"):
            return raw
        image = base64.b64encode(self.example("image.png")).decode("ascii")
        text = json.dumps(mask)[1:-1]  # the repo's mask token, as a JSON string's content (a quote can't end it)
        return raw.decode("utf-8").replace(MASK_SLOT, text).replace(IMAGE_SLOT, image).encode("utf-8")

    def example_type(self, name: str) -> str:
        """The Content-Type that sends an example: by its suffix (a .multipart form with its fixed boundary)."""
        return next((t for suffix, t in EXAMPLE_TYPES.items() if name.endswith(suffix)), "application/json")


def _route(raw: dict, media: dict[str, list[str]]) -> RouteSpec:
    kinds = raw.get("media", "json")
    return RouteSpec(
        path=raw["path"],
        family=raw["family"],
        shape=raw["shape"],
        media=tuple(media[kinds] if isinstance(kinds, str) else kinds),
        accept=raw.get("accept", "application/json"),
        stream=bool(raw.get("stream")),
        schema=raw.get("schema", ""),
        example=raw.get("example", ""),
        limits=dict(raw.get("limits", {})),
        proxy_only=bool(raw.get("proxy_only")),
    )


@lru_cache(maxsize=1)
def load() -> Catalog:
    doc = json.loads(resources.files("gpubox.contracts").joinpath("catalog.json").read_text(encoding="utf-8"))
    tasks = {
        name: TaskSpec(
            name=name,
            hub=tuple(t.get("hub", ())),
            when=t.get("when", ""),
            engines={e: tuple(_route(r, doc["media"]) for r in routes) for e, routes in t["engines"].items()},
            ray=dict(t.get("ray", {})),
        )
        for name, t in doc["tasks"].items()
    }
    required = {shape: tuple(keys) for shape, keys in doc.get("required", {}).items()}
    return Catalog(tasks=tasks, refused=dict(doc["refused"]), required=required)

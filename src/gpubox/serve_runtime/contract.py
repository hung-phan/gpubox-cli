"""A deployment's contract (study 2.1): its task, engine and routes, each with its family, shape, media types, reply
type, streaming, request schema, example and limits. The plan carries it, the proxy enforces it, and Ray apps load it
from app/contract.json."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

JSON_TYPES = ("application/json",)
# A +json type a JSON route takes: under application/ only, the one rule gpubox.invoke.JSON_TYPE (the proxy's
# pre-AWS JSON checks) reads too (final review PU-3); the runtime copy imports nothing of gpubox, so it is written here
PLUS_JSON = re.compile(r"application/[\w.-]+\+json")


@dataclass(frozen=True)
class RouteSpec:
    path: str
    family: str  # openai | rerank | tei | hf | oip | raw
    shape: str  # openai.chat, tei.embed, hf.token-classification, oip.infer, raw, ...
    media: tuple[str, ...]  # request content types it takes; ("*",) is any
    accept: str = "application/json"  # its reply type
    stream: bool = False  # SSE with "stream": true, on an engine that streams
    schema: str = ""  # the request schema id (Ray routes), in SchemaStore
    example: str = ""  # an example request file in contracts/examples
    limits: dict = field(default_factory=dict)  # max_client_batch_size, max_input_length, max_audio_seconds
    alias_of: str = ""  # /predict on Ray: the primary route's alias
    # Served only by gpubox ui's /r/, which translates it to the primary route (D1): never sent to the engine as is,
    # so a direct InvokeEndpoint or `gpubox invoke` doesn't take it.
    proxy_only: bool = False


def _route_fields(raw: dict) -> dict[str, Any]:
    """A route's fields as RouteSpec takes them: one a later gpubox writes that this runtime doesn't know is left out
    (forward-compatible, final review RT-7), so a kept runtime copy never fails the replica on it."""
    known = {f.name for f in fields(RouteSpec)}
    return {**{k: v for k, v in raw.items() if k in known}, "media": tuple(raw["media"])}


def dumps(d: dict) -> bytes:
    """contract.json's bytes (a contract as to_dict writes it): canonical, so plan's and apply's bundles hash the
    same."""
    return json.dumps(d, sort_keys=True, indent=1).encode("utf-8") + b"\n"


def media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def accepts(spec: RouteSpec, content_type: str) -> bool:
    """Whether a request's Content-Type is one the route takes (parameters such as charset or boundary ignored). No
    Content-Type counts as JSON, the [invoke] default."""
    got = media_type(content_type) or "application/json"
    plus_json = bool(PLUS_JSON.fullmatch(got)) and "application/json" in spec.media
    return "*" in spec.media or got in spec.media or plus_json


@dataclass(frozen=True)
class Contract:
    task: str
    engine: str  # ray | tei | vllm | sglang
    routes: tuple[RouteSpec, ...]
    models: tuple[str, ...] = ()  # the names an OpenAI client may send as `model`
    v: int = 1

    @property
    def primary(self) -> RouteSpec:
        return self.routes[0]

    def route(self, path: str) -> RouteSpec | None:
        return next((r for r in self.routes if r.path == path), None)

    def paths(self) -> list[str]:
        return [r.path for r in self.routes]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["routes"] = [{**r, "media": list(r["media"])} for r in d["routes"]]
        d["models"] = list(self.models)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Contract:
        """A contract as to_dict wrote it (fields it doesn't name take their defaults)."""
        routes = tuple(RouteSpec(**_route_fields(r)) for r in d["routes"])
        return cls(
            task=d["task"], engine=d["engine"], routes=routes, models=tuple(d.get("models", ())), v=d.get("v", 1)
        )

    @classmethod
    def load(cls, path: Path) -> Contract:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

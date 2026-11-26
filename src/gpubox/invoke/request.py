"""A request's own checks, before any call: the body's cap and JSON, and the headers InvokeEndpoint takes; and the
request itself (InvokeRequest), as InvokeEndpoint's keyword arguments."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Protocol

from gpubox.errors import GpuboxError
from gpubox.invoke import MAX_BODY
from gpubox.serve_runtime.routes import RouteError, with_route


class EndpointNames(Protocol):
    """Where a request goes: an endpoint and its inference component (invoke.sagemaker.Endpoint)."""

    @property
    def endpoint(self) -> str: ...

    @property
    def ic(self) -> str: ...


HEADER_MAX = 1024  # ContentType and CustomAttributes: at most 1024 visible US-ASCII characters (InvokeEndpoint)


def _too_deep() -> GpuboxError:
    return GpuboxError(
        "invoke",
        "bad-body",
        "the request body isn't usable JSON (JSON nested too deeply)",
        "flatten the JSON and send again",
    )


def check_body(body: bytes) -> object:
    """A JSON body, before any AWS call: gpubox's own limits only, the cap and well-formed JSON. Never the app's
    input_schema (merge re-review N1, N2): the project (and so the agent) writes it, and no jsonschema evaluation of a
    project's schema is left in gpubox (a nested $schema, or a $ref to the metaschema, brought the stock validator's
    regexes back; each refusal carries the body). The app checks its own input; the page may build its form from it."""
    if len(body) > MAX_BODY:
        raise GpuboxError(
            "invoke",
            "body-too-large",
            f"the request body is {len(body)} bytes; the cap is {MAX_BODY}",
            "send a smaller body",
        )
    try:
        return json.loads(body)
    except ValueError as e:  # json's message is a position, never the content
        raise GpuboxError(
            "invoke", "bad-body", f"the request body isn't JSON ({e})", "pass JSON with --data or --file"
        ) from e
    except RecursionError as e:
        raise _too_deep() from e


def check_headers(content_type: str, custom_attributes: str | None, accept: str | None = None) -> None:
    """The ContentType, CustomAttributes and Accept InvokeEndpoint takes, before any AWS call: at most 1024 printable
    US-ASCII characters each."""
    for name, value in (
        ("ContentType", content_type),
        ("CustomAttributes", custom_attributes or ""),
        ("Accept", accept or ""),
    ):
        if len(value) > HEADER_MAX or not all(" " <= c <= "~" for c in value):
            raise GpuboxError(
                "invoke",
                "bad-request",
                f"{name} must be at most {HEADER_MAX} printable ASCII characters",
                f"fix {name} and send again",
            )


def route_attributes(route: str | None) -> str | None:
    """`route=<route>` in the grammar every engine reads (serve_runtime.routes), or None for no route."""
    if not route:
        return None
    try:
        return with_route(route)
    except RouteError as e:
        raise GpuboxError("invoke", "bad-request", e.detail, "pass a route like /v1/chat/completions") from e


@dataclass(frozen=True)
class InvokeRequest:
    """One call's body and headers, before it goes out (InvokeEndpoint's, or the stream's)."""

    body: bytes
    content_type: str = "application/json"
    # The app's `[invoke]` defaults or the editor's; None: `route=<route>` on the buffered path, none on the raw one
    custom_attributes: str | None = None
    accept: str | None = None
    inference_id: str | None = None  # the proxy's request ID: InvokeEndpoint's own field, on the raw path only
    route: str | None = None

    @classmethod
    def of_smoke(cls, req: dict) -> InvokeRequest:
        """The plan's smoke request (invoke/defaults.py): the app's default call, as the smoke and bench send it."""
        return cls(
            base64.b64decode(req.get("body_base64", "")),
            content_type=req.get("content_type", "application/json"),
            custom_attributes=req.get("custom_attributes", ""),
            accept=req.get("accept"),
        )

    def to_kwargs(self, ep: EndpointNames, raw: bool = False) -> dict:
        """InvokeEndpoint's request. CustomAttributes is `route=<route>` unless the caller gives its own (an empty
        string sends none); Accept is sent when given. `raw`: the proxy's and the stream's request, the body,
        Content-Type and Accept as the caller sent them, its CustomAttributes as given (none for TEI), never route=,
        and the request ID as InferenceId (it reaches the container: spike R)."""
        kw = {
            "EndpointName": ep.endpoint,
            "InferenceComponentName": ep.ic,
            "Body": self.body,
            "ContentType": self.content_type,
        }
        if raw:
            attrs = self.custom_attributes
        else:
            attrs = route_attributes(self.route) if self.custom_attributes is None else self.custom_attributes
        if attrs:
            kw["CustomAttributes"] = attrs
        if self.accept:
            kw["Accept"] = self.accept
        if raw and self.inference_id:
            kw["InferenceId"] = self.inference_id
        return kw

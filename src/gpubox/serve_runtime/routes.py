"""The `route=` grammar (task-endpoints study 2.3), shared by gpubox's local proxy, `gpubox invoke`, the snippets and
the Ray contract runtime.

Writers put `route=<path>` first and join any other attributes with `,`, the separator AWS's vLLM and vLLM-Omni
SageMaker images read (`route=(/[^\\s,]+)` in scripts/docker/vllm/sagemaker_serve.py). The reader anchors on a separator,
so `xroute=/a` doesn't match, and also stops at `;`, gpubox's separator until 2026-10-13, so older files still work.

normalize is the one check of what a route may hold, for every place one comes from: playground.json's `route`,
gpubox.toml's `[invoke]` custom_attributes, `--route` and every writer (with_route). Besides what could name another
path, it holds the rule for a route that reaches the consent card (main-sec review M2, merge review C1): printable
ASCII with no space, so no control character (ESC, CR, DEL), C1 control or bidi override, and no run of spaces that
lays out lines reading as the card's own.
"""

from __future__ import annotations

import re
from urllib.parse import unquote

ROUTE_RE = re.compile(r"(?:^|[,;\s])route=(/[^\s,;]+)")
AWS_ROUTE_RE = re.compile(r"route=(/[^\s,]+)")  # AWS's vLLM image's reader: route= anywhere, up to a space or ','
SEPARATOR = ","
ATTRS_MAX = 1024  # InvokeEndpoint's CustomAttributes: at most 1024 printable ASCII characters
PATH_MAX = 256
SHOWN_MAX = 64  # the most of a refused path its refusal repeats, as the card cuts a smoke header (HEADER_SHOWN)
_FORBIDDEN = "?#,;\\"


class RouteError(ValueError):
    """A route gpubox can't send or serve. `code` is bad-route (the path) or bad-attributes (the whole string)."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code, self.detail = code, detail


def route_of(custom_attributes: str | None) -> str | None:
    """The route a CustomAttributes string names, as written (normalize before comparing), or None."""
    m = ROUTE_RE.search(custom_attributes or "")
    return m.group(1) if m else None


def ambiguous(custom_attributes: str | None) -> str | None:
    """Why AWS's vLLM image (AWS_ROUTE_RE: route= anywhere, up to a space or ',') and gpubox (ROUTE_RE: route= at a
    token, up to ',' or ';') would read different routes from a CustomAttributes string, or None when they agree.
    route= may appear once at most: `xroute=/metrics` would otherwise send vLLM to a path gpubox never checked."""
    text = custom_attributes or ""
    times = text.count("route=")
    if times > 1:
        return f"route= appears {times} times (more than one)"
    found = AWS_ROUTE_RE.search(text)
    theirs, ours = (found.group(1) if found else None), route_of(text)
    if theirs == ours:
        return None
    if ours is None:
        return f"AWS's vLLM image reads the route {_quoted(str(theirs))}, and gpubox reads no route (route= isn't at the start or after a ',')"
    return f"AWS's vLLM image reads the route {_quoted(str(theirs))}, and gpubox reads {_quoted(ours)}"


def _quoted(path: str) -> str:
    """A refused path as its refusal names it: ascii() (printable ASCII only, every other character escaped), and past
    SHOWN_MAX characters its start and its length."""
    return ascii(path) if len(path) <= SHOWN_MAX else f"{path[:SHOWN_MAX]!a}... ({len(path)} characters)"


def normalize(path: str) -> str:
    """The exact path an allowlist compares: percent-decoded once. Refused when it could name another path or holds
    what a separator, a query or a shell would read differently, and unless it is a path of printable ASCII with no
    space both as written and decoded (playground.json's `^/[!-~]*\\Z` until the grammar took it over)."""
    decoded = unquote(path)
    segments = decoded.split("/")[1:]
    if (
        not path.startswith("/")  # as written: `%2Fa` decodes to a path but isn't one
        or len(decoded) > PATH_MAX
        or "//" in decoded
        or any(c in decoded for c in _FORBIDDEN)
        or any(s in {".", ".."} for s in segments)
        or not all("!" <= c <= "~" for c in path)
        or not all("!" <= c <= "~" for c in decoded)
    ):
        raise RouteError(
            "bad-route",
            f"{_quoted(path)} isn't a route gpubox can send: one /-separated path of at most {PATH_MAX} printable "
            "ASCII characters, with no '.' or '..' segment, '//', '?', '#', ',', ';', '\\', space or control character",
        )
    return decoded


def with_route(route: str, other: str | None = None) -> str:
    """CustomAttributes with `route=<path>` first, then `other`'s attributes (any route= in it dropped), joined by
    `,`."""
    path = normalize(route)
    kept = [p.strip() for p in re.split(r"[,;]", other or "") if p.strip() and p.split("=", 1)[0].strip() != "route"]
    attrs = SEPARATOR.join([f"route={path}", *kept])
    if len(attrs) > ATTRS_MAX or not all(" " <= c <= "~" for c in attrs):
        raise RouteError("bad-attributes", f"CustomAttributes must be at most {ATTRS_MAX} printable ASCII characters")
    return attrs


def uses_semicolons(custom_attributes: str | None) -> bool:
    """True for a string that joins attributes with ';', which AWS's vLLM image would read as part of the path."""
    return ";" in (custom_attributes or "")

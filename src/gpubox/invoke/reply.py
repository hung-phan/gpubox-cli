"""What a call answers, for every target: the reply, how long it took and the cap on how much of it is read."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    content_type: str
    # The InvokeEndpoint call and its body read, in whole milliseconds, where gpubox timed it (call(): `gpubox invoke`
    # and the smoke); None for a reply it didn't (a container's error restored, the proxy's). Task 18 concern 5.
    ms: int | None = None
    # The reply's CustomAttributes, the container's own text (a Ray app's gpubox-cut=max_time when the deadline cut the
    # answer: final re-review RT4-A); escaped wherever gpubox shows it. None when the reply has none.
    custom_attributes: str | None = None


def elapsed_ms(t0: float, now: Callable[[], float] = time.monotonic) -> int:
    """Whole milliseconds since `t0` (a time.monotonic() reading), never negative."""
    return max(0, round((now() - t0) * 1000))


def reply_too_large(cap: int) -> GpuboxError:
    return GpuboxError(
        "invoke",
        "reply-too-large",
        f"the reply is over the {cap}-byte cap gpubox reads of it, so it was refused unread",
        "check gpubox logs; the engine answered more than gpubox reads",
    )


def read_capped(body, cap: int) -> bytes:
    """At most `cap` bytes of a reply body (botocore's StreamingBody, or any reader). It asks for cap + 1 bytes and
    no more, so a reply over the cap is refused (reply-too-large, naming the cap) from what was read, never read to
    its end or parsed. The body is closed on every path, so a connection is never reused half read."""
    chunks, left = [], cap + 1
    try:
        while left > 0:
            chunk = body.read(left)
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
    finally:
        body.close()
    data = b"".join(chunks)
    if len(data) > cap:
        raise reply_too_large(cap)
    return data


KEYS_SHOWN = 10  # a summary names this many keys of a JSON object, no more


def summary(doc, size: int) -> dict:
    """What a JSON reply is, in a few keys (the --json document's `summary`, so an agent needs not dump the body): a list
    of equal-length number lists is `vectors` with its count and length; else the top-level type with its keys (an
    object's first KEYS_SHOWN) or count (a list's), and `bytes`, the body's size."""
    if (
        isinstance(doc, list)
        and doc
        and all(isinstance(v, list) and len(v) == len(doc[0]) > 0 for v in doc)
        and all(type(x) in {int, float} for v in doc for x in v)
    ):
        return {"type": "vectors", "count": len(doc), "length": len(doc[0]), "bytes": size}
    kind = {dict: "object", list: "array", str: "string", bool: "boolean", type(None): "null"}.get(type(doc), "number")
    extra = (
        {"keys": list(doc)[:KEYS_SHOWN]} if isinstance(doc, dict) else {"count": len(doc)} if kind == "array" else {}
    )
    return {"type": kind, **extra, "bytes": size}

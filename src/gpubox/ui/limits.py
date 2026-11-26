"""The per-deployment and across-every-deployment caps on gpubox ui's calls, streams and jobs (R28, R32)."""

from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING

from gpubox.invoke import PROXY_CALLS_TOTAL, PROXY_JOBS, PROXY_JOBS_TOTAL, PROXY_STREAMS_TOTAL
from gpubox.ui.answers import ProxyError

if TYPE_CHECKING:
    from collections.abc import Generator


class Limits:
    """Per-deployment caps on the proxy's calls and streams, and one on each across every deployment (`streams_total`,
    `calls_total`: final review PU-2). A call holds a worker thread for its whole life, and a stream one while it
    waits for its next part, so without caps a burst would take every thread and stall the other deployments and the
    UI (UiServer raises AnyIO's pool to 128 for them all; streams get half, calls 48, the page the rest). Full: 429
    proxy-busy with Retry-After, never a queue (the SDKs retry 429 themselves). A job (the page's video or image job)
    holds a thread of its own for as long as it runs, so its caps stand apart from the calls'."""

    def __init__(
        self,
        calls: int,
        streams: int,
        streams_total: int = PROXY_STREAMS_TOTAL,
        calls_total: int = PROXY_CALLS_TOTAL,
        jobs: int = PROXY_JOBS,
        jobs_total: int = PROXY_JOBS_TOTAL,
    ):
        self.caps = {
            "call": calls,
            "stream": streams,
            "job": jobs,
            "streams_total": streams_total,
            "calls_total": calls_total,
            "jobs_total": jobs_total,
        }
        self.held, self.totals, self.lock = {}, {"call": 0, "stream": 0, "job": 0}, threading.Lock()

    def _busy(self, message: str) -> ProxyError:
        return ProxyError(429, "proxy-busy", f"{message}; retry in a second", {"retry-after": "1"})

    @contextlib.contextmanager
    def enter(self, dep: str, kind: str) -> Generator[None, None, None]:
        with self.lock:
            n = self.held.get((dep, kind), 0)
            if n >= self.caps[kind]:
                raise self._busy(f"{dep} already has {n} {kind}s in flight through gpubox ui")
            if self.totals[kind] >= self.caps[f"{kind}s_total"]:
                raise self._busy(f"gpubox ui already has {self.totals[kind]} {kind}s in flight across every deployment")
            self.held[dep, kind] = n + 1
            self.totals[kind] += 1
        try:
            yield
        finally:
            with self.lock:
                self.held[dep, kind] -= 1
                self.totals[kind] -= 1

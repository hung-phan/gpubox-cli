"""The smoke's wait: a request sent until the model has loaded, for every target."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.invoke.errors import BODY_REFUSED, StillStartingError

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.events import PhaseDetail
    from gpubox.invoke.reply import Reply

SMOKE_WAITS_S = (5, 10, 20, 30)
WAITING = frozenset({"model-loading", "timeout", "waking"})  # load-failed never loads: it ends the smoke at once
# A body the app itself refuses is the plan's, not a call the person made: `gpubox invoke`'s "send it again" would be
# wrong advice. Measured 2026-11-22: a custom app that validates its input refused init's placeholder example after a
# 15-minute GPU deploy, and the fix didn't say which file to edit.
SMOKE_BODY_FIX = (
    "the smoke sends the body [invoke] example names in gpubox.toml, and init writes a placeholder there: edit that "
    "file to a body your app accepts, then plan and deploy again"
)


def wait_served(
    send: Callable[[], Reply],
    *,
    deadline_s: float,
    waits: tuple[float, ...] = SMOKE_WAITS_S,
    progress: Callable[[str], None] | None = None,
    limit: str = "",
) -> PhaseDetail:
    """`send` until it succeeds. While the app is still loading (503 loading), its copy is waking or a call times
    out, wait (`waits`, then its last value each time) and try again, up to `deadline_s`; `progress` gets a line
    before each wait. The still-starting answer is waited on only from a Ray copy or an own image (StillStartingError). Any other
    failure, load-failed included, ends it at once. Past the deadline, the last failure says how long it waited, and
    `limit` says why the deadline is shorter than the default when it is."""
    t0, attempt = time.monotonic(), 0
    while True:
        attempt += 1
        try:
            reply = send()
        except GpuboxError as e:
            if e.code not in WAITING or (isinstance(e, StillStartingError) and e.engine not in {"ray", "image"}):
                if e.cause.startswith(BODY_REFUSED):
                    e.fix = SMOKE_BODY_FIX
                raise
            waited, pause = time.monotonic() - t0, waits[min(attempt, len(waits)) - 1]
            if waited + pause > deadline_s:
                e.cause = (
                    f"{e.cause} after {waited:.0f} s and {attempt} tries (the smoke waits up to {deadline_s:.0f} s"
                    f"{limit})"
                )
                raise
            if progress is not None:
                progress(f"{e.cause}; trying again in {pause:g} s ({waited:.0f} s so far)")
            time.sleep(pause)
            continue
        return {"seconds": round(time.monotonic() - t0, 1), "http_status": reply.status, "attempt": attempt}

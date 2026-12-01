"""/r/'s access log: one JSON line per call in ~/.gpubox/proxy-access.log (no bodies, no headers), each under the
request ID the call carries, which `gpubox logs --request-id` finds (AccessLog.find) to read the call's window."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import secrets
import stat
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING

from starlette.responses import StreamingResponse

from gpubox import capped
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from pathlib import Path

    from starlette.responses import Response

REQUEST_ID_RE = re.compile(r"gbx-[0-9a-f]{16}")
ACCESS_LOG = logging.getLogger("gpubox.proxy.access")  # one JSON line per /r/ call, to ACCESS_LOG_FILE
ACCESS_LOG.setLevel(logging.INFO)
ACCESS_LOG.propagate = False  # never uvicorn's or the root logger's output
ACCESS_LOG_FILE = "proxy-access.log"  # in ~/.gpubox, mode 0600; no bodies, no headers
ACCESS_LOG_BYTES = 10 * 1024 * 1024  # rotated at 10 MB,
ACCESS_LOG_KEPT = 3  # 3 kept
LINE_CAP = 4096  # an access-log line is about 250 bytes: a longer one isn't gpubox's, and is skipped unread
ROUTE_LOGGED = 300  # the most of a route the access log keeps (routes.PATH_MAX is 256)
WINDOW_S = 5.0  # `gpubox logs --request-id` reads CloudWatch from this long before a call to this long after it


def new_request_id() -> str:
    return "gbx-" + secrets.token_hex(8)


@dataclass(frozen=True)
class CallRecord:
    """One access-log line, as find reads it back. `t` is when the call ended."""

    deployment: str
    route: str
    t: float
    ms: int
    status: int
    request_id: str | None = None
    bytes_in: int | None = None
    bytes_out: int | None = None
    error: str | None = None

    @classmethod
    def from_line(cls, line: bytes) -> CallRecord | None:
        """The line's call, or None for a line gpubox didn't write."""
        with contextlib.suppress(ValueError, RecursionError):
            rec = json.loads(line)
            t = rec.get("t") if isinstance(rec, dict) else None
            if (
                isinstance(rec, dict)
                and isinstance(rec.get("deployment"), str)
                and isinstance(rec.get("route"), str)
                and isinstance(t, (int, float))
                and not isinstance(t, bool)
                and isinstance(rec.get("ms"), int)
                and rec["ms"] >= 0
                and isinstance(rec.get("status"), int)
            ):
                return cls(
                    rec["deployment"],
                    rec["route"],
                    t,
                    rec["ms"],
                    rec["status"],
                    rec.get("request_id"),
                    rec.get("bytes_in"),
                    rec.get("bytes_out"),
                    rec.get("error"),
                )
        return None

    def window(self, margin_s: float = WINDOW_S) -> tuple[datetime, datetime]:
        """From `margin_s` before the call started to `margin_s` after it ended (the line's time is its end)."""
        end = float(self.t)
        start = end - self.ms / 1000
        return (
            datetime.fromtimestamp(start - margin_s, tz=timezone.utc),
            datetime.fromtimestamp(end + margin_s, tz=timezone.utc),
        )


class _PrivateLog(RotatingFileHandler):
    """The access log: created 0600 and opened through no link (each rotated file is a rename of it)."""

    def _open(self):
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
        return os.fdopen(os.open(self.baseFilename, flags, 0o600), "a", encoding="utf-8")


def _scan(path: Path, needle: bytes, line_cap: int, file_cap: int) -> CallRecord | None:
    """The call whose line holds `needle` in one access-log file, read line by line: at most `file_cap` bytes of it,
    and a line longer than `line_cap` (not one gpubox writes) skipped unparsed."""
    try:
        fd = os.open(path, capped.FILE_FLAGS)
    except OSError:  # none (it hasn't rotated that far), or not one gpubox wrote
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None
    found, read = None, 0
    with os.fdopen(fd, "rb") as fh:
        while found is None and read < file_cap:
            line = fh.readline(min(line_cap + 1, file_cap - read))
            if not line:
                break
            read += len(line)
            if len(line) > line_cap:  # skip the rest of it, unread past the cap
                while line and not line.endswith(b"\n") and read < file_cap:
                    line = fh.readline(min(line_cap, file_cap - read))
                    read += len(line)
                continue
            if needle in line:
                found = CallRecord.from_line(line)
    return found


@dataclass(frozen=True)
class AccessLog:
    """The access log's files in `root` (gpubox's home): the one written now and the ACCESS_LOG_KEPT rotated ones."""

    root: Path

    def handler(self) -> logging.Handler:
        """The access log's handler (UiServer attaches it while it serves). Two gpubox ui processes share the file,
        each rotating it with its own handler: a line one of them writes across the other's rotation lands in a
        renamed file, which find still reads while it is among the 3 kept (M4)."""
        path = self.root / ACCESS_LOG_FILE
        try:
            handler = _PrivateLog(path, maxBytes=ACCESS_LOG_BYTES, backupCount=ACCESS_LOG_KEPT, encoding="utf-8")
        except OSError as e:
            raise GpuboxError(
                "preflight",
                "proxy-log",
                f"{shown(str(path))} can't be opened ({e.strerror})",
                f"remove {shown(str(path))} if it is a link or not a file, then start gpubox ui again",
            ) from None
        handler.setFormatter(logging.Formatter("%(message)s"))
        return handler

    def find(
        self, request_id: str, *, line_cap: int = LINE_CAP, file_cap: int = ACCESS_LOG_BYTES + LINE_CAP
    ) -> CallRecord | None:
        """The access-log line of one /r/ call, newest file first, or None. `request_id` must be one new_request_id
        makes (REQUEST_ID_RE): the search is for its exact JSON field."""
        needle = json.dumps({"request_id": request_id})[1:-1].encode()
        files = [ACCESS_LOG_FILE, *(f"{ACCESS_LOG_FILE}.{i}" for i in range(1, ACCESS_LOG_KEPT + 1))]
        for name in files:
            found = _scan(self.root / name, needle, line_cap, file_cap)
            if found is not None:
                return found
        return None


def log_call(
    dep: str, route: str, rid: str, t0: float, size: int, status: int, sent: int, error: str | None = None
) -> None:
    """One access-log line per call: what `gpubox logs --request-id` reads to find the call's time and deployment. A
    stream's is written when it ends, so its window covers the whole stream; one that ended with an error event (its
    status was 200 when it started) names that error's code (fix round 1, M8)."""
    ACCESS_LOG.info(
        json.dumps(
            {
                "t": round(time.time(), 3),
                "deployment": dep,
                "route": route[:ROUTE_LOGGED],
                "request_id": rid,
                "status": status,
                "ms": round((time.monotonic() - t0) * 1000),
                "bytes_in": size,
                "bytes_out": sent,
                **({"error": error} if error else {}),
            }
        )
    )


def logged(dep: str, route: str, rid: str, t0: float, size: int, response: Response) -> Response:
    """The call's access-log line, for an answer that is whole now; a stream logs its own when it ends (streamed)."""
    if not isinstance(response, StreamingResponse):
        log_call(dep, route, rid, t0, size, response.status_code, int(response.headers.get("content-length") or 0))
    return response

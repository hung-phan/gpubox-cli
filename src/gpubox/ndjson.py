"""Append-only NDJSON files shared by events and the ledger: one flock, whole lines, a healed torn tail."""

from __future__ import annotations

import fcntl
import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class NdjsonCorrupt(Exception):  # noqa: N818  public name used by callers and tests
    """A complete line in the middle of the file isn't valid JSON."""


def _read_fd(fd: int) -> bytes:
    size, chunks, off = os.fstat(fd).st_size, [], 0
    while off < size:
        chunk = os.pread(fd, min(1 << 20, size - off), off)
        if not chunk:
            break
        chunks.append(chunk)
        off += len(chunk)
    return b"".join(chunks)


def _heal_tail(fd: int) -> None:
    """Drop a torn final line left by a writer that died mid-write."""
    size = os.fstat(fd).st_size
    if size == 0 or os.pread(fd, 1, size - 1) == b"\n":
        return
    os.ftruncate(fd, _read_fd(fd).rfind(b"\n") + 1)


def parse(data: bytes, path: Path) -> list[dict]:
    lines = data.split(b"\n")
    lines.pop()  # b"" after the final newline, or a torn tail, which is ignored
    out = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise NdjsonCorrupt(f"{path}:{n}: {e}") from e
    return out


def read(path: Path) -> list[dict]:
    try:
        return parse(path.read_bytes(), path)
    except FileNotFoundError:
        return []


def append(path: Path, record: dict | Callable[[list[dict]], dict], *, fsync: bool = False) -> dict:
    """Append one whole line under an exclusive flock. With a callable, build the record from the current lines."""
    created = not path.exists()
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _heal_tail(fd)
        rec = record(parse(_read_fd(fd), path)) if callable(record) else record
        view = memoryview((json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n").encode())
        while view:
            view = view[os.write(fd, view) :]
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)
    if fsync and created:
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    return rec

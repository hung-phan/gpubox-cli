"""The code bundle's one digest (M4b ruling 30): render computes it from the bundle's (path, hex sha256) pairs and sets
it as GPUBOX_BUNDLE, and the replica computes it over its code mount, so a replica whose mount the kubelet hasn't
synced yet never loads the old files, and its answers say which bundle they come from (HEADER). Stdlib only: init
copies this package into app/gpubox_serve/."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

STAMP_RESTART_S = 20  # a replica on another bundle fails its health check after this, so Serve makes a new one
HEADER = "x-gpubox-bundle"
ENV = "GPUBOX_BUNDLE"
DATA = "..data"  # the kubelet's ConfigMap volume: the link to its current data directory (atomic_writer.go)
TRIES = 3


def tree_digest(pairs: Iterable[tuple[str, str]]) -> str:
    """The sha256 over the sorted (path, hex sha256) pairs, each as `path\\0hex\\n`."""
    h = hashlib.sha256()
    for path, hexed in sorted(pairs):
        h.update(f"{path}\0{hexed}\n".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


def _raise(e: OSError) -> None:
    raise e


def _pairs(top: Path) -> list[tuple[str, str]]:
    """(path below `top`, hex sha256) of every regular file under it; no link is followed or hashed."""
    out = []
    for at, _dirs, names in os.walk(top, onerror=_raise):
        for name in names:
            path = Path(at, name)
            if stat.S_ISREG(path.lstat().st_mode):
                out.append((path.relative_to(top).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()))
    return out


def mounted_digest(root: Path) -> str | None:
    """tree_digest of the code mount at `root` (as imported, not resolved). In a kubelet ConfigMap volume every visible
    name links into `..data`, itself a link to the data directory the kubelet swaps whole: that directory is walked,
    and walked again when `..data` moved meanwhile, at most TRIES times. None: still syncing (or unreadable)."""
    link = root / DATA
    if not os.path.lexists(link):
        try:
            return tree_digest(_pairs(root))
        except OSError:
            return None
    for _ in range(TRIES):
        real = os.path.realpath(link)
        try:
            got = tree_digest(_pairs(Path(real)))
        except OSError:  # the kubelet removed the old directory mid-walk
            got = None
        if got is not None and os.path.realpath(link) == real:
            return got
    return None

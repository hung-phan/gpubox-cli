"""Capped reads of the small files gpubox parses with no app dir to walk from: ~/.gpubox/config.toml, and the files
invoke/output.py reads in a project. A project's own files in its app dir (gpubox.toml, playground.json) go through
gpubox.safe_read, with the same open, the same 1 MiB cap and the same code over it (file-too-large)."""

from __future__ import annotations

import errno
import os
import stat
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.escape import shown

# safe_read's open (main-sec review I1): a link (to /dev/tty, say) is refused, never followed, and a FIFO opens at
# once, never waiting for a writer, so fstat can refuse it as what it is; and its 1 MiB cap
from gpubox.safe_read import FILE_FLAGS, SMALL_CAP

if TYPE_CHECKING:
    from pathlib import Path


def read_upto(fd: int, n: int) -> bytes:
    """At most n bytes from fd, to its end (a regular file's reads return what is there)."""
    chunks = []
    while n > 0:
        chunk = os.read(fd, min(n, 1 << 20))
        if not chunk:
            break
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _bad(where: str, cause: str) -> GpuboxError:
    return GpuboxError("preflight", "bad-config", f"{where} {cause}", f"make {where} a regular file of its own")


def read_small(path: Path, cap: int = SMALL_CAP, *, follow: bool = False) -> bytes:
    """At most `cap` bytes of `path`, a regular file. A link at `path` is refused unless `follow` (only the person's
    own ~/.gpubox/config.toml, which a project can't plant: a dotfiles repo's link there is followed). A FIFO, a
    device, a folder (or a link to one) or a file gpubox can't open is bad-config, naming it (nothing waits on it:
    O_NONBLOCK, and the type comes from the open fd). A file over the cap is refused from its size before any read,
    so it is never read or parsed; one that grew past the cap while read is refused too."""
    where = shown(str(path))
    try:
        fd = os.open(path, FILE_FLAGS & ~os.O_NOFOLLOW if follow else FILE_FLAGS)
    except OSError as e:
        if e.errno == errno.ELOOP and not follow:
            raise _bad(where, "is a symlink, and gpubox follows no link to a project's file") from None
        raise _bad(where, f"can't be read ({e.strerror})") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _bad(where, "isn't a regular file (a FIFO, a device or a folder), and gpubox reads only those")
        data = b"" if st.st_size > cap else read_upto(fd, cap + 1)
    finally:
        os.close(fd)
    if st.st_size > cap or len(data) > cap:
        raise GpuboxError("preflight", "file-too-large", f"{where} is over the {cap}-byte cap", "make it smaller")
    return data

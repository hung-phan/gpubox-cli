"""/r/'s bearer key, in ~/.gpubox/proxy-key (mode 0600): SDKs send no cookies, so a key it is."""

from __future__ import annotations

import errno
import os
import re
import secrets
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox import capped, state
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from pathlib import Path

KEY_FILE = "proxy-key"
KEY_RE = re.compile(r"[A-Za-z0-9_-]{43}")  # secrets.token_urlsafe(32)
KEY_CAP = 256  # the most of the key file read: a key and its newline are 44 bytes


@dataclass(frozen=True)
class ProxyKey:
    """The key file at `path` (home(): ~/.gpubox/proxy-key)."""

    path: Path

    @classmethod
    def home(cls) -> ProxyKey:
        return cls(state.ensure_root() / KEY_FILE)

    def _error(self, cause: str) -> GpuboxError:
        where = shown(str(self.path))
        return GpuboxError(
            "preflight",
            "proxy-key-file",
            f"{where} {cause}",
            f"remove {where}, or run gpubox ui --rotate-key to replace it",
        )

    def read(self) -> str | None:
        """The key in the file, or None when there is none to use (no file, or what it holds isn't a key). Read as a
        human-side file is (capped.read_small's open): through no link, never waiting on a FIFO, a regular file only,
        at most KEY_CAP bytes. A file another user owns, or that other users can read, is refused."""
        where = shown(str(self.path))
        try:
            fd = os.open(self.path, capped.FILE_FLAGS)
        except FileNotFoundError:
            return None
        except OSError as e:
            raise self._error("is a symlink" if e.errno == errno.ELOOP else f"can't be read ({e.strerror})") from None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise self._error("isn't a regular file")
            if st.st_uid != os.getuid():  # pragma: no cover  another user's file: no test can make one without root
                raise self._error("belongs to another user")
            if st.st_mode & 0o077:
                raise GpuboxError(
                    "preflight",
                    "proxy-key-mode",
                    f"{where} can be read by other users",
                    f"run chmod 600 {where}, or gpubox ui --rotate-key",
                )
            data = capped.read_upto(fd, KEY_CAP + 1)
        finally:
            os.close(fd)
        key = data.decode("ascii", "replace").strip()
        return key if len(data) <= KEY_CAP and KEY_RE.fullmatch(key) else None

    def _write(self, *, replace: bool) -> str:
        """A new key, written whole or not at all: a temp file of its own (created 0600, never through a link), then
        either replaced over the key file (`replace`: over a link there, never through it), or linked into place
        where there is none, so of gpubox ui processes starting together exactly one creator wins (os.link refuses
        the others) and each other one reads the winner's key back (M4). No temp file is left either way."""
        key = secrets.token_urlsafe(32)
        tmp = self.path.with_name(f".{KEY_FILE}.{secrets.token_hex(8)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="ascii") as fh:
                fh.write(key + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            if not replace:
                try:
                    os.link(tmp, self.path)
                    return key
                except FileExistsError:
                    winner = self.read()
                    if winner is not None:
                        return winner
                    # else a racing writer left a file there that holds no key: this one replaces it
            tmp.replace(self.path)
            return key
        except OSError as e:  # a folder there, say: nothing replaced
            raise self._error(f"can't be written ({e.strerror})") from None
        finally:
            tmp.unlink(missing_ok=True)

    def get(self, rotate: bool = False) -> str:
        """The stable bearer key (study question 5): made once, mode 0600, replaced only by `gpubox ui --rotate-key`
        (or when the file holds no key). A gpubox ui already running keeps the key it started with."""
        if rotate:
            return self._write(replace=True)
        key = self.read()
        if key is not None:
            return key
        # Linked, never replaced, even if a file is there now: it may be a racing starter's new key (read back). One
        # that holds no key is replaced (_write).
        return self._write(replace=False)

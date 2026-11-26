"""The vendored deps artifact (deployment spec 4.2 step 5, ruling R2): a deterministic tar.gz of the deps tree,
written to a file as it is read (a tree can be gigabytes; nothing is held in memory), named by its sha256 and kept in
~/.gpubox/cache/deps/ so the apply uploads exactly the bytes plan hashed."""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import stat
import tarfile
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ship.weights import ship_error

if TYPE_CHECKING:
    from pathlib import Path

WARN_BYTES = 500 * 10**6  # spec 4.4: warn above 500 MB compressed
MAX_BYTES = 4 * 2**30  # and stop above 4 GiB
CHUNK = 1 << 20
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Packed:
    sha256: str
    size: int
    files: int
    path: Path


def _walk(tree: Path, rel: str = ""):
    """Every regular file under `tree` as (path, mode, size), never through a link (lstat). The order is the walk's;
    files() sorts."""
    here = tree / rel if rel else tree
    for entry in os.scandir(here):
        path = f"{rel}/{entry.name}" if rel else entry.name
        st = entry.stat(follow_symlinks=False)
        if stat.S_ISLNK(st.st_mode):
            raise GpuboxError(
                "preflight",
                "deps-symlink",
                f"the deps tree holds a link, {shown(path)}",
                "report it: wheels hold no links, so this is a gpubox bug",
            )
        if stat.S_ISDIR(st.st_mode):
            yield from _walk(tree, path)
        elif stat.S_ISREG(st.st_mode):
            yield path, st.st_mode, st.st_size
        else:
            raise GpuboxError(
                "preflight",
                "deps-symlink",
                f"the deps tree holds {shown(path)}, not a regular file",
                "report it: wheels hold regular files only",
            )


def files(tree: Path) -> list[tuple[str, int, int]]:
    """Every regular file under `tree`, sorted by its whole relative path (so `pkg-1.0.dist-info/` comes before
    `pkg/`, as sorted() orders the names a reader lists), checked before a byte is written: a link or a special file
    anywhere stops the pack first."""
    return sorted(f for f in _walk(tree) if f[0] != ".lock")  # uv's empty lock file is no part of a package


_files = files  # pack's `files` parameter (a caller's own listing) shadows the function inside it


def _too_large(size: int, done: int, total: int) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "deps-too-large",
        f"the vendored deps passed {size} bytes compressed with {done} of {total} files packed",
        "list fewer packages, or bring an image: gpubox ships at most 4 GiB of deps",
    )


def pack(
    tree: Path, out: Path, *, max_bytes: int = MAX_BYTES, files: list[tuple[str, int, int]] | None = None
) -> Packed:
    """The tree as `out`: entries sorted by path (files), zeroed times and owners, exec bits kept (spike B: they
    survive SageMaker's untar), gzip with no name or time. It stops as soon as the compressed bytes written pass
    `max_bytes` (checked after each file, so a 20 GB tree is refused after about max_bytes, not after all of it),
    with deps-too-large; `out` is removed on every failure. A local read or write failure (a full disk) is
    ship_error's local-disk or local-file, never an internal error. `files`: the tree's files() when the caller
    listed them already (vendor.check_tree), so the tree is walked once."""
    count = 0
    try:
        todo = _files(tree) if files is None else files
        with (
            out.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz,
            tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
        ):
            for rel, mode, size in todo:
                info = tarfile.TarInfo(rel)
                info.size = size
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                info.mode = 0o755 if mode & stat.S_IXUSR else 0o644
                with (tree / rel).open("rb") as f:
                    tar.addfile(info, f)
                count += 1
                if raw.tell() > max_bytes:  # what gzip has flushed so far: behind by its buffers only
                    raise _too_large(raw.tell(), count, len(todo))
        size = out.stat().st_size
        if size > max_bytes:  # the last file's bytes and gzip's trailer, flushed at close
            raise _too_large(size, count, len(todo))
        return Packed(sha256_of(out), size, count, out)
    except BaseException as e:
        out.unlink(missing_ok=True)
        if isinstance(e, OSError):
            raise ship_error(e, "pack the vendored deps") from e
        raise


def sha256_of(path: Path) -> str:
    """The file's sha256, read in chunks (a deps artifact can be gigabytes)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_dir() -> Path:
    from gpubox import state

    return state.deps_cache_dir()


def cache_path(lock_sha256: str) -> Path:
    """The artifact this machine built from the vendor.Lock with this sha256. The key is the lock plan resolved or
    validated itself (vendor.reuse), never a digest read from the project's gpubox.lock, so a cloned lock can't point
    plan at another app's cached artifact."""
    return _cache_dir() / f"{lock_sha256}.tar.gz"


def _record(lock_sha256: str) -> Path:
    return _cache_dir() / f"{lock_sha256}.sha256"  # the artifact's own sha256, written by keep after pack hashed it


def keep(packed: Packed, lock_sha256: str) -> Packed:
    dest = cache_path(lock_sha256)
    _record(lock_sha256).unlink(missing_ok=True)  # an older record never pairs with new bytes, whatever a crash does
    packed.path.replace(dest)
    dest.chmod(0o600)
    rec = _record(lock_sha256)
    rec.write_text(packed.sha256 + "\n", encoding="ascii")  # after the artifact: a crash between is a miss, not a lie
    rec.chmod(0o600)
    return Packed(packed.sha256, packed.size, packed.files, dest)


def cached(lock_sha256: str) -> Packed | None:
    """The artifact keep() stored for this lock, with its recorded sha256 (files -1: not stored), or None. A missing,
    linked or malformed record is a miss: plan rebuilds, never trusts it."""
    p, rec = cache_path(lock_sha256), _record(lock_sha256)
    if not (p.is_file() and not p.is_symlink() and rec.is_file() and not rec.is_symlink()):
        return None
    sha = rec.read_text(encoding="ascii", errors="replace").strip()
    return Packed(sha, p.stat().st_size, -1, p) if SHA256.fullmatch(sha) else None


def drop(lock_sha256: str) -> None:
    """Remove this lock's cache entry (artifact and record), so the next plan builds it again."""
    cache_path(lock_sha256).unlink(missing_ok=True)
    _record(lock_sha256).unlink(missing_ok=True)


def verified(lock_sha256: str, sha256: str) -> Packed:
    """The cached artifact for this lock, whose bytes hash to `sha256` (what plan hashed): plan-changed otherwise,
    with the bad entry dropped so that "plan again" rebuilds it instead of failing the same way again."""
    hit = cached(lock_sha256)
    if hit is not None and sha256_of(hit.path) == sha256:
        return hit
    drop(lock_sha256)
    raise GpuboxError(
        "preflight",
        "plan-changed",
        "the vendored deps plan built aren't on this machine any more, or changed",
        "plan again and approve the new plan",
    )

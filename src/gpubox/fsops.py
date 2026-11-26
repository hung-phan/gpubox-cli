"""`gpubox init`'s writes into a project (P6 salvage R2). A project can be someone else's (a cloned repo), which can
hold a link planted where init writes: a dangling one at gpubox.toml or in app/ that aims at ~/.bashrc, say. So init
only ever creates new files, with O_CREAT|O_EXCL|O_NOFOLLOW under no-follow dir_fds from the app dir's trusted root
(safe_read.split), and refuses a symlink (or anything but a folder or a file) wherever it meets one. Nothing is ever
replaced, removed or chmodded (except by `gpubox init --upgrade`: replace_file, move_file, remove_file, under the same
no-follow dir fds, never through a link), and every state a path can be in ends in a classified GpuboxError naming it, never a
raw OSError.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import stat
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from gpubox import safe_read
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping
    from pathlib import Path

NEW_FILE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
INIT_FIX = "remove it (gpubox init only makes new files, and follows no link), then init again"
INIT_WRITE_FIX = "check the folder (a project can hold links), then init again"


@contextlib.contextmanager
def _classified(what: str, fix: str) -> Generator[None]:
    """An OSError from what is at a path, classified and naming it: permission-denied and too-many-open-files as
    safe_read names them; anything else (a swap since the lstat, a folder removed under its fd, a full disk) is
    write-failed."""
    try:
        yield
    except OSError as e:
        safe_read.classify(e, what)
        raise GpuboxError(
            "preflight", "write-failed", f"'{shown(what)}' couldn't be written ({e.strerror or type(e).__name__})", fix
        ) from None


def _lstat_at(dir_fd: int, name: str) -> os.stat_result:
    return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)


def make_dir_at(parent_fd: int, name: str, *, what: str | None = None) -> int:
    """A project's folder (an app dir, init's template folders): a missing folder is made (mkdirat 0755), the user's
    own folder is opened as it is (no-follow), and a link or anything else there is refused as `bundle-symlink`.
    Nothing is ever chmodded, replaced or removed."""
    what = what or name
    safe_read.one_name(name, what)
    with _classified(what, INIT_WRITE_FIX), contextlib.suppress(FileExistsError):
        os.mkdir(name, 0o755, dir_fd=parent_fd)
    try:
        return safe_read.child_dir(parent_fd, name, what)
    except GpuboxError as e:
        if e.code == "bundle-symlink":  # init's fix, not the file reads' one
            raise GpuboxError(e.cls, e.code, e.cause, INIT_FIX) from None
        raise


def make_app_dir(app_dir: Path) -> None:
    """`gpubox init`'s app dir, and each folder missing on the way to it, made with make_dir_at from its parent's
    no-follow fd (Task 4 I2): a link planted at the app dir is refused, never followed, and nothing already there is
    changed. The walk starts at the trusted root (safe_read.split), or, while that realpath is still missing, at the
    deepest folder above it that exists."""
    root, rel = safe_read.split(app_dir)
    top, missing = root, []
    while not os.path.lexists(top):
        missing.append(top.name)
        top = top.parent
    fd, here = safe_read.open_root(top), top
    try:
        for part in (*reversed(missing), *rel.parts):
            here /= part
            nxt = make_dir_at(fd, part, what=str(here))
            os.close(fd)
            fd = nxt
    finally:
        os.close(fd)


def _app_dir_fd(directory: Path) -> int:
    """The app dir, walked no-follow from its trusted root (safe_read.split)."""
    fd = safe_read.open_app_dir(directory)
    if fd is None:
        raise GpuboxError(
            "preflight", "missing", f"'{shown(str(directory))}' doesn't exist", "make it, then init again"
        )
    return fd


def _not_a_file(name: str) -> GpuboxError:
    return GpuboxError("preflight", "bundle-symlink", f"'{shown(name)}' is a symlink or not a file", INIT_FIX)


def create_new_file(directory: Path, name: str, data: bytes) -> None:
    """A new file `name` in `directory`, made with O_CREAT|O_EXCL|O_NOFOLLOW under a no-follow dir_fd, so it never
    writes through a planted link: an existing file is `file-exists`, a link (dangling or not) or a FIFO in its place
    `bundle-symlink`."""
    safe_read.one_name(name, name)  # O_NOFOLLOW guards the last component only
    dfd = _app_dir_fd(directory)
    try:
        with _classified(name, INIT_WRITE_FIX):
            try:
                fd = os.open(name, NEW_FILE, 0o644, dir_fd=dfd)
            except FileExistsError:
                if not stat.S_ISREG(_lstat_at(dfd, name).st_mode):
                    raise _not_a_file(name) from None
                raise GpuboxError(
                    "preflight",
                    "file-exists",
                    f"'{shown(str(directory))}/{shown(name)}' already exists",
                    "init into a new directory",
                ) from None
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
    finally:
        os.close(dfd)


def create_tree(directory: Path, files: Mapping[str, bytes]) -> list[str]:
    """The template's `app/` files, written into a project. Each folder on the way is make_dir_at's (made if missing,
    never followed, never changed), and each file is made with O_CREAT|O_EXCL|O_NOFOLLOW; a regular file that's
    already there is kept (it may hold the user's edits). A symlink (or a FIFO) anywhere refuses the init. A name
    ending in / is a directory only (a blank init's `app/`). Returns what it made."""
    base = _app_dir_fd(directory)
    made = []
    try:
        for name, data in sorted(files.items()):
            parts = PurePosixPath(name).parts
            dirs, leaf = (parts, None) if name.endswith("/") else (parts[:-1], parts[-1] if parts else name)
            fd = os.dup(base)
            try:
                for i, part in enumerate(dirs):
                    nxt = make_dir_at(fd, part, what="/".join(dirs[: i + 1]))  # refuses a planted symlink
                    os.close(fd)
                    fd = nxt
                if leaf is None:
                    continue
                safe_read.one_name(leaf, name)
                with _classified(name, INIT_WRITE_FIX):
                    try:
                        out = os.open(leaf, NEW_FILE, 0o644, dir_fd=fd)
                    except FileExistsError:
                        if not stat.S_ISREG(_lstat_at(fd, leaf).st_mode):
                            raise _not_a_file(name) from None
                        continue  # the user's own file: kept
                    with os.fdopen(out, "wb") as fh:
                        fh.write(data)
                made.append(name)
            finally:
                os.close(fd)
    finally:
        os.close(base)
    return made


def replace_file(directory: Path, name: str, data: bytes) -> None:
    """Replace `name` in `directory` (an app dir) atomically: a new temp file beside it, created O_EXCL|O_NOFOLLOW
    (create_new_file), then renamed over the name inside the held directory. A link at `name` is refused, never
    followed, and the temp file is removed whatever happens."""
    fd = _app_dir_fd(directory)
    try:
        with _classified(name, "use the folder's real path"):
            st = _lstat_at(fd, name)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise _not_a_file(name)
        tmp = f".{name}.{secrets.token_hex(4)}.new"
        try:
            create_new_file(directory, tmp, data)  # a write that fails part way leaves its temp file: removed below
            with _classified(name, "check the folder, then run gpubox init --upgrade again"):
                os.rename(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=fd)
            raise
    finally:
        os.close(fd)


def move_file(directory: Path, src: str, dst: str, *, between: Callable[[], None] | None = None) -> None:
    """Move the regular file `src` (a path under `directory`, read no-follow) to the new name `dst` beside
    gpubox.toml, in an order that never leaves half a move: `dst` is created O_EXCL|O_NOFOLLOW with src's bytes
    (file-exists when another file is there, bundle-symlink for a link, dangling or not: nothing changed), then
    `between()` runs (init --upgrade replaces gpubox.toml there; if it raises, the new `dst` is removed, so nothing
    changed), then `src` is unlinked. A `dst` that already holds src's exact bytes is an earlier move that stopped
    before its unlink: finished, not refused. (A hard link would be atomic, but safe_read refuses a file with two.)"""
    root, rel = safe_read.split(directory)
    data = safe_read.read_file(root, rel / src, shown=src)
    if data is None:
        raise GpuboxError("preflight", "missing", f"'{shown(src)}' isn't there", "nothing to move")
    made = safe_read.read_file(root, rel / dst, shown=dst) != data  # a link at dst is refused here, unread
    if made:
        create_new_file(directory, dst, data)
    try:
        if between is not None:
            between()
    except BaseException:
        if made:
            remove_file(directory, dst)
        raise
    remove_file(directory, src)


def remove_file(directory: Path, rel: str) -> None:
    """Unlink the regular file `rel` (a path under `directory`) from its folder's no-follow fd: a link, or anything
    but a file, there is refused (bundle-symlink), never followed or removed."""
    root, base = safe_read.split(directory)
    where = PurePosixPath(rel)
    fd = safe_read.open_dir(root, base / where.parent, shown=str(where.parent))
    try:
        with _classified(rel, "check the folder, then run gpubox init --upgrade again"):
            if not stat.S_ISREG(_lstat_at(fd, where.name).st_mode):
                raise _not_a_file(rel)
            os.unlink(where.name, dir_fd=fd)
    finally:
        os.close(fd)

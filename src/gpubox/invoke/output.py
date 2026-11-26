"""`gpubox invoke --output <path>` (merge re-review R1): the reply is the deployed app's bytes (the project's code), and
the path is often in the project, which can be someone else's (a cloned repo) and so can hold a link planted to send a
write elsewhere. open_output checks the path before the AWS call and holds its folder open; Output.write puts the
reply there when it comes, through that folder's fd, never through a name.

The folder walk: inside a project (an app dir gpubox's index records), the walk starts at the project's
real path and follows no link; a project reached through a link elsewhere is refused (resolving further could follow
one the project holds); anywhere else, links above the output's own folder resolve (the person's own, like /home ->
/local/home), and the folder itself is opened without following one. gpubox's own folder (~/.gpubox) takes no reply.
"""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol

from gpubox import state
from gpubox.capped import FILE_FLAGS, read_upto
from gpubox.errors import GpuboxError, UsageError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Generator

DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
NEW_FILE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
OUTPUT_FIX = "check the folder (a project can hold links), then invoke again"
SYMLINK_FIX = "use the folder's real path (gpubox writes a reply through no link)"
OUTPUT_KINDS = (
    (stat.S_ISLNK, "a symlink"),
    (stat.S_ISDIR, "a directory"),
    (stat.S_ISFIFO, "a FIFO"),
    (stat.S_ISSOCK, "a socket"),
    (stat.S_ISCHR, "a character device"),
    (stat.S_ISBLK, "a block device"),
)


def _write_error(path: Path, e: OSError) -> GpuboxError:
    """An OSError from a write the person asked for: no permission is the folder's; anything else (a folder removed
    under its fd, a full disk) is write-failed. Both name the file."""
    if isinstance(e, PermissionError):
        return GpuboxError(
            "preflight",
            "permission-denied",
            f"'{shown(str(path))}' can't be written (permission denied)",
            "pick a folder you can write to",
        )
    return GpuboxError(
        "preflight", "write-failed", f"'{shown(str(path))}' couldn't be written ({e.strerror})", OUTPUT_FIX
    )


@contextlib.contextmanager
def _writing(path: Path) -> Generator[None]:
    try:
        yield
    except OSError as e:
        raise _write_error(path, e) from None


class Sink(Protocol):
    """Where run_job puts a job's bytes: --output's file (Output), or gpubox ui's memory for the page. `path` is what its
    result says it wrote to."""

    path: Path

    def write(self, data: bytes) -> None: ...


class Output:
    """--output's file: checked before the call, its folder held open (dfd), the reply written through that fd."""

    def __init__(self, path: Path, name: str, dfd: int, *, force: bool):
        self.path, self.name, self.dfd, self.force = path, name, dfd, force

    def check(self) -> None:
        """Nothing at the name, or (with --force) a regular file; anything else is refused, --force or not."""
        with _writing(self.path):
            try:
                mode = os.stat(self.name, dir_fd=self.dfd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                return
        if not stat.S_ISREG(mode):
            kind = next((k for is_, k in OUTPUT_KINDS if is_(mode)), "not a file")
            raise GpuboxError(
                "preflight",
                "not-regular-file",
                f"'{shown(str(self.path))}' is {kind}, and gpubox writes a reply to a regular file only, through no "
                "link (it never opens a FIFO)",
                "pick another path, or remove what is there",
            )
        if not self.force:
            raise GpuboxError(
                "preflight",
                "file-exists",
                f"'{shown(str(self.path))}' already exists",
                "pick a new name, or pass --force to replace it",
            )

    def write(self, data: bytes) -> None:
        """A new file with O_CREAT|O_EXCL|O_NOFOLLOW|O_NONBLOCK, 0600 (the app's bytes, the person's alone): it never
        opens what is already there, a link or a FIFO planted since the check included. --force: a temp file beside
        it, made the same way, then renamed over the name, which replaces the name itself (a link planted there is
        replaced, never followed; a hard link keeps the old bytes)."""
        flags = NEW_FILE | os.O_NONBLOCK
        if not self.force:
            with _writing(self.path):
                try:
                    fd = os.open(self.name, flags, 0o600, dir_fd=self.dfd)
                except FileExistsError:
                    self.check()  # says what is there now: a link, a FIFO, a file
                    raise  # pragma: no cover  gone again since: write-failed
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
            return
        tmp = f".gpubox-output-{secrets.token_hex(8)}.tmp"
        with _writing(self.path):
            fd = os.open(tmp, flags, 0o600, dir_fd=self.dfd)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                self.check()  # the last look: the rename would replace a link or a FIFO, which isn't a file to replace
                os.rename(tmp, self.name, src_dir_fd=self.dfd, dst_dir_fd=self.dfd)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp, dir_fd=self.dfd)
                raise

    def close(self) -> None:
        if self.dfd >= 0:
            os.close(self.dfd)
            self.dfd = -1


def _below(p: PurePosixPath, r: PurePosixPath) -> PurePosixPath | None:
    """p's path below r, lexically (empty when p is r), or None when r doesn't hold it."""
    return p.relative_to(r) if p == r or r in p.parents else None


def _work_tree(app_dir: str) -> str | None:
    """The git work tree around an app dir: the folder at or above its real path that holds .git."""
    p = PurePosixPath(os.path.realpath(app_dir))
    return next((str(q) for q in (p, *p.parents) if os.path.lexists(q / ".git")), None)


def _projects(app_dir: Path | None = None) -> list[str]:
    """The folders whose contents gpubox doesn't trust: every app dir gpubox's index records; the one this command
    resolved, which can be a copy the index doesn't record (a re-clone, a moved copy, a worktree: main-sec review M1,
    case C); and the git work tree around each, since the rest of a cloned repo is the project's too (M1, case B)."""
    deployments = state.load_index().get("deployments", {}).values()
    dirs = [d["app_dir"] for d in deployments if d.get("app_dir")] + ([str(app_dir)] if app_dir else [])
    return list(dict.fromkeys([*dirs, *(t for t in map(_work_tree, dirs) if t)]))


def _in_project(folder: PurePosixPath, path: Path, app_dir: Path | None) -> tuple[str, PurePosixPath] | None:
    """When `folder` is in a project: the project's real path and the walk below it that follows no link (P6's
    registry.split, with the projects as its roots). None outside every project. A project reached through a link
    is refused: resolving further could follow one the project holds."""
    projects = _projects(app_dir)
    for recorded in projects:
        real = os.path.realpath(recorded)
        for form in dict.fromkeys((PurePosixPath(os.path.abspath(recorded)), PurePosixPath(real))):  # noqa: PTH100
            rel = _below(folder, form)
            if rel is not None:
                return real, rel
    reals = [PurePosixPath(os.path.realpath(p)) for p in projects]
    for above in folder.parents:
        real = PurePosixPath(os.path.realpath(above))
        if any(_below(real, r) is not None for r in reals):
            raise GpuboxError(
                "preflight",
                "bundle-symlink",
                f"'{shown(str(path))}' reaches a project's folder ({shown(str(above))}) through a link, and gpubox "
                "follows no link into a project",
                SYMLINK_FIX,
            )
    return None


def _split(folder: PurePosixPath, path: Path, app_dir: Path | None) -> tuple[str, PurePosixPath]:
    """_in_project's walk; outside every project, the real path above the folder, and the folder itself no-follow."""
    return _in_project(folder, path, app_dir) or (os.path.realpath(folder.parent), PurePosixPath(folder.name))


def _open_dir(root: str, rel: PurePosixPath, path: Path, flag: str = "--output") -> int:
    """root (a real path), then each part of rel, one no-follow level at a time."""
    what = root
    try:
        fd = os.open(root, DIR_FLAGS)
        for i, part in enumerate(rel.parts):
            what = f"{root}/{'/'.join(rel.parts[: i + 1])}"
            try:
                nxt = os.open(part, DIR_FLAGS, dir_fd=fd)
            finally:
                os.close(fd)
            fd = nxt
    except OSError as e:
        if e.errno == errno.ENOENT:
            raise GpuboxError(
                "preflight",
                "missing",
                f"'{shown(str(path.parent))}', the folder for {flag}, doesn't exist",
                "make the folder, or pick a path in one that exists",
            ) from None
        if e.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise GpuboxError(
                "preflight",
                "bundle-symlink",
                f"the folder {shown(what)}/ on the way to {shown(str(path))} is a symlink or not a directory",
                SYMLINK_FIX,
            ) from None
        if flag != "--output":  # a file read (--file, --image)
            raise UsageError(f"can't read {flag} {shown(str(path))}: {e.strerror}") from None
        raise _write_error(path, e) from None
    return fd


def open_output(path: Path, *, force: bool, app_dir: Path | None = None) -> Output:
    """--output's path, checked before the call: its folder opened as _split says (`app_dir`: the one the command
    resolved, a project too), no reply in gpubox's own folder (reached through a link or not), and nothing but a
    regular file (with --force) at the name."""
    full = PurePosixPath(os.path.abspath(path))  # noqa: PTH100  lexical: resolve() follows links
    top = state.root()
    tops = {PurePosixPath(os.path.abspath(top)), PurePosixPath(os.path.realpath(top))}  # noqa: PTH100
    if any(_below(PurePosixPath(os.path.realpath(p)), t) is not None for p in full.parents for t in tops):
        raise GpuboxError(
            "preflight",
            "gpubox-folder",
            f"'{shown(str(path))}' is in gpubox's own folder ({shown(str(top))}), which holds its records",
            "write the reply outside it",
        )
    dfd = _open_dir(*_split(full.parent, path, app_dir), path)
    out = Output(Path(full), full.name, dfd, force=force)
    try:
        out.check()
    except BaseException:
        out.close()
        raise
    return out


def read_in_project(path: Path, app_dir: Path | None, *, cap: int, flag: str = "--file") -> bytes | None:
    """--file's (or `flag`'s) bytes when it is in a project (as _projects counts them), read as the [invoke] example is: walked
    from the project's real path through no link, a regular file with one link (a hard link is a file outside the
    project too), opened non-blocking (a FIFO is refused at once), at most cap + 1 bytes. None outside every project:
    the person's own path, which the caller reads as before (main-sec review M3)."""
    full = PurePosixPath(os.path.abspath(path))  # noqa: PTH100  lexical: resolve() follows links
    split = _in_project(full.parent, path, app_dir)
    if split is None:
        return None
    dfd = _open_dir(*split, path, flag=flag)
    try:
        try:
            fd = os.open(full.name, FILE_FLAGS, dir_fd=dfd)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise GpuboxError(
                    "preflight",
                    "bundle-symlink",
                    f"{flag} '{shown(str(path))}' is a symlink in the project, and gpubox follows no link there",
                    "copy the file you mean into the project, or name it by a path outside it",
                ) from None
            raise UsageError(f"can't read {flag} {shown(str(path))}: {e.strerror}") from None
    finally:
        os.close(dfd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            kind = next((k for is_, k in OUTPUT_KINDS if is_(st.st_mode)), "not a file")
            raise GpuboxError(
                "preflight",
                "not-regular-file",
                f"{flag} '{shown(str(path))}' is {kind}, and gpubox reads a project's regular files only",
                "name a regular file",
            )
        if st.st_nlink > 1:
            raise GpuboxError(
                "preflight",
                "hardlinked-file",
                f"{flag} '{shown(str(path))}' has another hard link, so it is also a file outside the project",
                "copy it to a file of its own (cp, then rm the link)",
            )
        return read_upto(fd, cap + 1)
    finally:
        os.close(fd)

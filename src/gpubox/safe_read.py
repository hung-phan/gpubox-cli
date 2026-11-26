"""Reads of the files a project holds: gpubox.toml, playground.json, the [invoke] example, app/deployment.py and the
app/ tree the bundle packs. A project can be someone else's (a cloned repo), so a link in it is refused, never
followed (P6 salvage R6). The trusted root is the realpath of the app dir's parent (the CLI resolves --dir first);
from there every directory is opened with O_NOFOLLOW|O_DIRECTORY through the dir_fd of its parent, and every file
with O_NOFOLLOW|O_NONBLOCK, then checked on its fd: a regular file with one link. So a symlink swapped in at any
moment is refused, never followed. Bytes are read once into memory, under caps; causes name relative paths only,
never contents."""

from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.escape import bad_filename, shown as esc

if TYPE_CHECKING:
    from collections.abc import Callable

SMALL_CAP = 1 << 20  # gpubox.toml, playground.json, app/deployment.py
TREE_CAP = 200 * 2**20  # raw bytes held in memory for one app/ walk; the packed bundle keeps its own 50 MiB cap
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
SYMLINK_FIX = "replace it with the file itself; gpubox reads regular files only"
APP_DIR_FIX = "pass the app directory's real path, or a new directory (gpubox follows no link to an app directory)"
MAX_DEPTH = 64  # directory levels below a walked tree: the walk holds one fd per level


@dataclass(frozen=True)
class File:
    rel: str
    data: bytes
    executable: bool


def _err(code: str, what: str, cause: str, fix: str) -> GpuboxError:
    return GpuboxError("preflight", code, f"{esc(what)} {cause}", fix)


def _changed(what: str) -> GpuboxError:
    return _err("changed-during-read", what, "changed while gpubox read it", "stop editing it, then plan again")


_KINDS = (
    (stat.S_ISDIR, "a directory"),
    (stat.S_ISFIFO, "a FIFO"),
    (stat.S_ISSOCK, "a socket"),
    (stat.S_ISCHR, "a character device"),
    (stat.S_ISBLK, "a block device"),
)


def _not_regular(what: str, mode: int | None = None) -> GpuboxError:
    """`mode` is None when open(2) itself refused it (ENXIO/EOPNOTSUPP), which only a socket or a device does."""
    kind = "a socket or a device" if mode is None else next((k for is_, k in _KINDS if is_(mode)), "not a file")
    return _err(
        "not-regular-file", what, f"isn't a regular file (it is {kind})", "replace it with a file, or remove it"
    )


def _plain_rel(rel: PurePosixPath) -> None:
    """A walk below a trusted root: relative, with no empty, `.` or `..` part. O_NOFOLLOW stops a symlink, not `..`,
    and an absolute path ignores dir_fd, so either would leave the root."""
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise _err(
            "outside-app",
            str(rel),
            "isn't a path below the folder gpubox reads from (it is absolute, or has an empty, . or .. part)",
            "use a path inside the app directory",
        )


def one_name(name: str, what: str) -> None:
    """One entry of an open directory: O_NOFOLLOW guards only the last component, so a name is exactly one."""
    if name in {"", ".", ".."} or "/" in name:
        raise _err(
            "outside-app",
            what,
            f"names '{esc(name)}', which isn't one entry of its folder (empty, ., .. and / are refused)",
            "use a name inside the folder",
        )
    if "\0" in name:  # a project's TOML or JSON string can hold \u0000; os.open would raise a bare ValueError
        raise _err("bad-file-name", what, f"names '{esc(name)}', which holds a NUL character", "rename it")


def classify(e: OSError, what: str) -> None:
    """Raise the classified error for what any read can hit: no permission, no file descriptors left, a name part
    longer than the file system takes (a project chooses its names), or a file another process holds a lease on (a
    no-wait open of it fails EAGAIN)."""
    if e.errno in {errno.EACCES, errno.EPERM}:
        raise _err(
            "permission-denied", what, "can't be read (permission denied)", "make it readable by you (chmod u+rwX)"
        ) from None
    if e.errno in {errno.EMFILE, errno.ENFILE}:
        raise _err(
            "too-many-open-files",
            what,
            "couldn't be opened: no file descriptors left",
            "raise the open-file limit (ulimit -n), then plan again",
        ) from None
    if e.errno == errno.ENAMETOOLONG:
        raise _err("bad-file-name", what, "has a name longer than the file system takes", "rename it") from None
    if e.errno in {errno.EAGAIN, errno.EWOULDBLOCK}:
        raise _err(
            "file-busy",
            what,
            "is held by another program (a file lease), and gpubox doesn't wait for it",
            "close it in that program, then plan again",
        ) from None


def open_root(root: Path) -> int:
    """A trusted root must be its own realpath: split() made it so, and nothing below it is trusted."""
    if os.path.realpath(root) != str(root):
        raise _changed(str(root))  # a link swapped in since split() resolved it
    try:
        return os.open(root, DIR_FLAGS)
    except OSError as e:
        if e.errno == errno.ENOENT:
            raise _err("missing", str(root), "doesn't exist", "") from None
        if e.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise _err("bundle-symlink", str(root), "is a symlink or not a directory", SYMLINK_FIX) from None
        classify(e, str(root))
        raise


def child_dir(parent_fd: int, name: str, what: str) -> int:
    """One directory below an open one, without following a link (fsops uses it too)."""
    one_name(name, what)
    try:
        fd = os.open(name, DIR_FLAGS, dir_fd=parent_fd)
    except OSError as e:
        if e.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise _err("bundle-symlink", what, "is a symlink or not a directory", SYMLINK_FIX) from None
        if e.errno == errno.ENOENT:
            raise _err("missing", what, "doesn't exist", "") from None  # callers turn it into their own error
        classify(e, what)
        raise
    if not stat.S_ISDIR(os.fstat(fd).st_mode):  # pragma: no cover  O_DIRECTORY already guarantees it
        os.close(fd)
        raise _err("bundle-symlink", what, "isn't a directory", SYMLINK_FIX)
    return fd


def open_dir(root: Path, rel: PurePosixPath, *, shown: str) -> int:
    """The directory root/rel, walked one no-follow level at a time; an error names the folder that stopped it."""
    _plain_rel(rel)
    fd = open_root(root)
    try:
        for i, part in enumerate(rel.parts):
            what = f"the folder {'/'.join(rel.parts[: i + 1])}/ on the way to {shown}"
            if bad_filename(part):
                raise _err("bad-file-name", what, "has control or bidi characters in its name", "rename it")
            nxt = child_dir(fd, part, what)
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_at(dir_fd: int, name: str, *, shown: str, cap: int) -> bytes:
    return read_at_with_mode(dir_fd, name, shown=shown, cap=cap)[0]


def read_at_with_mode(dir_fd: int, name: str, *, shown: str, cap: int) -> tuple[bytes, int]:
    """The bytes and the st_mode of one regular file, both from the same open fd (so a swap can't mix them)."""
    one_name(name, shown)
    try:
        fd = os.open(name, FILE_FLAGS, dir_fd=dir_fd)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise _err("bundle-symlink", shown, "is a symlink", SYMLINK_FIX) from None
        if e.errno in {errno.ENXIO, errno.EOPNOTSUPP}:  # open(2) of a socket: ENXIO on Linux, EOPNOTSUPP on macOS
            raise _not_regular(shown) from None
        classify(e, shown)
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _not_regular(shown, st.st_mode)
        if st.st_nlink > 1:
            raise _err(
                "hardlinked-file",
                shown,
                "has another hard link, so it is also a file outside the app",
                "replace it with a copy of its own (cp, then rm the link)",
            )
        if st.st_size > cap:
            raise _err("file-too-large", shown, f"is over the {cap}-byte cap", "make it smaller")
        chunks, size = [], 0
        while chunk := os.read(fd, 1 << 20):
            size += len(chunk)
            if size > cap:
                raise _err("file-too-large", shown, f"is over the {cap}-byte cap", "make it smaller")
            chunks.append(chunk)
        return b"".join(chunks), st.st_mode
    finally:
        os.close(fd)


def read_file(root: Path, rel: PurePosixPath, *, shown: str, cap: int = SMALL_CAP) -> bytes | None:
    _plain_rel(rel)
    try:
        dfd = open_dir(root, rel.parent, shown=shown)
    except GpuboxError as e:
        if e.code == "missing":
            return None  # a missing parent: the file isn't there
        raise
    try:
        return read_at(dfd, rel.name, shown=shown, cap=cap)
    except FileNotFoundError:
        return None
    finally:
        os.close(dfd)


def _tree_too_large(shown: str, cap: int) -> GpuboxError:
    return _err(
        "bundle-too-large", shown, f"holds more than gpubox reads at once (the cap is {cap} bytes)", "keep data out"
    )


def _too_many_files(shown: str, cap: int) -> GpuboxError:
    return _err(
        "bundle-too-large",
        shown,
        f"holds more than {cap} files",
        "keep data and generated files out of app/; gpubox stages weights itself",
    )


def _too_many_dirs(shown: str, cap: int) -> GpuboxError:
    return _err(
        "bundle-too-large",
        shown,
        f"holds more than {cap} folders",
        "keep data and generated files out of app/, and fewer empty folders",
    )


@dataclass
class _Budget:
    """What a walk may still take: `left` raw bytes of its `cap`, `files` files, and (Task 17 re-review N2-1) paths of
    at most `path_bytes` bytes each, `names_left` bytes of `names_cap` in all, skipped entries counted, and (N3-4)
    `dirs_left` more folders entered, of `dirs`. -1: no cap."""

    left: int
    cap: int
    files: int = -1
    path_bytes: int = -1
    names_left: int = -1
    names_cap: int = -1
    dirs: int = -1
    dirs_left: int = -1

    def enter(self, shown: str) -> None:
        """Count one folder the walk is about to open, refusing the cap + 1st before it is opened."""
        if self.dirs_left >= 0:
            self.dirs_left -= 1
            if self.dirs_left < 0:
                raise _too_many_dirs(shown, self.dirs)

    def name(self, rel: PurePosixPath, shown: str) -> None:
        """Count one entry's path (a file's, or a skipped one's), refusing it past either cap before anything else."""
        path = rel.as_posix()
        n = len(os.fsencode(path))  # the name's own bytes, as the file system holds them
        if 0 <= self.path_bytes < n:
            short = path if len(path) <= 64 else f"{path[:32]}...{path[-32:]}"  # _err escapes it
            raise _err(
                "bundle-too-large",
                f"{shown}{short}",
                f"has a path of {n} bytes (the cap is {self.path_bytes})",
                "use shorter names and fewer folder levels in app/",
            )
        if self.names_left >= 0:
            self.names_left -= n
            if self.names_left < 0:
                raise _err(
                    "bundle-too-large",
                    shown,
                    f"holds more than {self.names_cap} bytes of file names (the ones the excludes skip count too)",
                    "keep data and generated files out of app/, and use shorter names",
                )


def _entries(dfd: int, where: str):
    """The names in an open directory, one at a time (os.scandir: never the whole listing at once, so a cap refuses
    before a huge directory is held), each read error classified."""
    try:
        it = os.scandir(dfd)  # dups the fd, so it can run out of them too
    except OSError as e:
        classify(e, where)
        raise
    with it:
        while True:
            try:
                entry = next(it)
            except StopIteration:
                return
            except OSError as e:
                classify(e, where)
                raise
            yield entry.name


def _walk(dfd: int, prefix: PurePosixPath, include, shown: str, out: list[File], budget: _Budget, skipped) -> None:
    for name in _entries(dfd, f"{shown}{prefix.as_posix()}" if prefix.parts else shown):
        rel = prefix / name
        what = f"{shown}{rel.as_posix()}"
        try:
            st = os.stat(name, dir_fd=dfd, follow_symlinks=False)  # lstat only: never opens what it skips
        except FileNotFoundError:
            raise _changed(what) from None
        except OSError as e:
            classify(e, what)
            raise
        if not include(rel, stat.S_ISDIR(st.st_mode)):
            budget.name(rel, shown)  # a skipped name goes into the plan's excluded list: it counts
            if skipped is not None:
                skipped.append((rel, stat.S_ISDIR(st.st_mode)))
            continue
        if bad_filename(name):
            raise _err("bad-file-name", what, "has control or bidi characters in its name", "rename it")
        if stat.S_ISLNK(st.st_mode):
            raise _err("bundle-symlink", what, "is a symlink", SYMLINK_FIX)
        if stat.S_ISDIR(st.st_mode):
            if len(rel.parts) > MAX_DEPTH:
                raise _err(
                    "too-deep",
                    what,
                    f"is more than {MAX_DEPTH} directories deep",
                    "flatten it, or keep it out of the app",
                )
            budget.enter(shown)  # a folder costs an open and a listing on every walk (Task 17 re-review N3-4)
            try:
                child = child_dir(dfd, name, what)
            except GpuboxError as e:
                if e.code == "missing":  # it was listed a moment ago: a swap
                    raise _changed(what) from None
                raise
            try:
                _walk(child, rel, include, shown, out, budget, skipped)
            finally:
                os.close(child)
            continue
        if st.st_size > budget.left:  # from the lstat, before any open (main-sec review I2): a sparse giant isn't read
            raise _tree_too_large(shown, budget.cap)
        if 0 <= budget.files <= len(out):  # the cap + 1st file is never opened (Task 17 review M-7)
            raise _too_many_files(shown, budget.files)
        budget.name(rel, shown)
        try:
            data, mode = read_at_with_mode(dfd, name, shown=what, cap=budget.left)
        except FileNotFoundError:
            raise _changed(what) from None
        except GpuboxError as e:
            if e.code == "file-too-large":
                raise _tree_too_large(shown, budget.cap) from e
            raise
        budget.left -= len(data)
        out.append(File(rel.as_posix(), data, bool(mode & 0o111)))


def read_tree(
    root: Path,
    rel: PurePosixPath,
    *,
    include: Callable[[PurePosixPath, bool], bool],
    shown: str,
    cap_total: int = TREE_CAP,
    skipped: list[tuple[PurePosixPath, bool]] | None = None,
    max_files: int | None = None,
    max_path_bytes: int | None = None,
    max_names_bytes: int | None = None,
    max_dirs: int | None = None,
) -> list[File]:
    """Every included regular file under root/rel, read once. The order is M1a's: sorted(Path.rglob("*")) sorts by
    path parts, and the bundle's bytes (and so every bundle sha) depend on it. `include(rel, is_dir)` gets each
    entry's lstat type; what it rejects goes to `skipped` as (rel, is_dir), unopened (a directory is skipped whole),
    in the files' order too (bundle.excluded comes from it). Past `max_files` files, a path past `max_path_bytes`
    bytes, or past `max_names_bytes` bytes of paths in all, skipped ones counted (None: no cap; Task 17 re-review
    N2-1), or past `max_dirs` folders entered below rel (N3-4), it is bundle-too-large."""
    dfd = open_dir(root, rel, shown=shown)
    out: list[File] = []
    start = 0 if skipped is None else len(skipped)
    budget = _Budget(
        cap_total,
        cap_total,
        -1 if max_files is None else max_files,
        -1 if max_path_bytes is None else max_path_bytes,
        -1 if max_names_bytes is None else max_names_bytes,
        -1 if max_names_bytes is None else max_names_bytes,
        -1 if max_dirs is None else max_dirs,
        -1 if max_dirs is None else max_dirs,
    )
    try:
        _walk(dfd, PurePosixPath(), include, shown, out, budget, skipped)
    finally:
        os.close(dfd)
    if skipped is not None:
        skipped[start:] = sorted(skipped[start:], key=lambda entry: entry[0].parts)
    return sorted(out, key=lambda f: PurePosixPath(f.rel).parts)


def split(path: Path) -> tuple[Path, PurePosixPath]:
    """The trusted root and the no-follow walk to `path` (R6): the realpath of its parent (os.path.abspath'd first,
    so lexically), and its own name, which is opened without following a link."""
    cand = PurePosixPath(os.path.abspath(path))  # noqa: PTH100  lexical: resolve() would follow a link at the name
    return Path(os.path.realpath(cand.parent)), PurePosixPath(cand.name)


def open_app_dir(app_dir: Path) -> int | None:
    """The app dir's fd, walked no-follow from its trusted root, or None when it isn't there."""
    return open_split(*split(app_dir))


def open_split(root: Path, rel: PurePosixPath) -> int | None:
    """open_app_dir for a split already made (the bundle walks app/ from the same one). A link (or a file) at the
    app dir is refused with a directory's fix, not a file's."""
    try:
        return open_dir(root, rel, shown="the app directory")
    except GpuboxError as e:
        if e.code == "missing":
            return None
        if e.code == "bundle-symlink":
            raise GpuboxError(e.cls, e.code, e.cause, APP_DIR_FIX) from None
        raise


def app_file(app_dir: Path, name: str) -> bytes | None:
    """One file a project holds in its app dir (gpubox.toml, playground.json), read no-follow under the small cap, or
    None when it or the app dir isn't there."""
    dfd = open_app_dir(app_dir)
    if dfd is None:
        return None
    try:
        return read_at(dfd, name, shown=name, cap=SMALL_CAP)
    except FileNotFoundError:
        return None
    finally:
        os.close(dfd)

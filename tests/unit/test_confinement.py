"""P6 design 5.3 rules 1 to 4 as gpubox.safe_read keeps them (P6 salvage R6), test 10.1-4: no-follow dir_fd walks
from the realpath of the app dir's parent, regular files with one link only, names without control or bidi
characters, and a race a real subprocess runs against the walk. The canary never reaches the caller."""

import contextlib
import os
import resource
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path, PurePosixPath

import pytest

from gpubox import safe_read
from gpubox.errors import GpuboxError

CANARY = b"CANARY-9f3c-not-app-code"
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "proj"
    (root / "app" / "sub").mkdir(parents=True)
    (root / "app" / "main.py").write_text("print('hi')\n")
    (root / "app" / "sub" / "x.py").write_text("x = 1\n")
    (root / "app" / "run.sh").write_text("#!/bin/sh\n")
    (root / "app" / "run.sh").chmod(0o755)
    canary = tmp_path / "canary"
    canary.mkdir()
    (canary / "x.py").write_bytes(CANARY)
    (canary / "secret").write_bytes(CANARY)
    return root, canary


def everything(_rel, _is_dir):
    return True


def code(fn) -> str:
    with pytest.raises(GpuboxError) as e:
        fn()
    return e.value.code


def test_reads_a_tree_in_m1a_order(tree):
    root, _ = tree
    files = safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
    assert [f.rel for f in files] == ["main.py", "run.sh", "sub/x.py"]
    assert [f.executable for f in files] == [False, True, False]
    assert files[0].data == b"print('hi')\n"


def test_what_the_os_refuses_mid_read_is_classified(tree):
    """A refusal from the OS is a classified error, never a bare OSError: a name longer than the file system takes
    is bad-file-name, and a file in the tree the person can't read is permission-denied, from the walk too."""
    root, _ = tree
    assert code(lambda: safe_read.read_file(root, PurePosixPath("a" * 300), shown="f")) == "bad-file-name"
    locked = root / "app" / "locked.py"
    locked.write_text("x = 1\n")
    locked.chmod(0)
    try:
        assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
            "permission-denied"
        )
    finally:
        locked.chmod(0o600)


@pytest.mark.skipif(not Path(f"/proc/{os.getpid()}/cmdline").is_file(), reason="needs Linux's /proc")
def test_the_cap_holds_on_the_bytes_read_not_only_on_the_size_fstat_gives():
    """A file can hold more than fstat said when it was opened (it grew; a /proc file says 0 bytes and holds more):
    the cap is checked on what the reads return too, at its edge (review S4): this process's command line, which
    doesn't change, is read at exactly its length and refused one byte under it, alone and as a tree's total."""
    root = Path(f"/proc/{os.getpid()}")
    assert (root / "cmdline").stat().st_size == 0
    n = len(safe_read.read_file(root, PurePosixPath("cmdline"), shown="cmdline", cap=1 << 20) or b"")
    assert n > 0 and len(safe_read.read_file(root, PurePosixPath("cmdline"), shown="cmdline", cap=n) or b"") == n
    assert code(lambda: safe_read.read_file(root, PurePosixPath("cmdline"), shown="c", cap=n - 1)) == "file-too-large"

    def tree(cap_total: int) -> list:
        only = lambda rel, _is_dir: rel.as_posix() == "cmdline"  # noqa: E731  every other entry skipped, unopened
        return safe_read.read_tree(root, PurePosixPath(), include=only, shown="proc/", cap_total=cap_total)

    assert [len(f.data) for f in tree(n)] == [n]
    assert code(lambda: tree(n - 1)) == "bundle-too-large"


def test_a_symlinked_root_dir_is_refused(tree):
    root, canary = tree
    (root / "app2").symlink_to(canary)
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app2"), include=everything, shown="app/")) == (
        "bundle-symlink"
    )


def test_a_symlinked_parent_is_refused(tree, tmp_path):
    root, canary = tree
    (canary / "app").mkdir()
    (canary / "app" / "x.py").write_bytes(CANARY)
    (root / "nested").symlink_to(canary)
    rel = PurePosixPath("nested/app")
    assert code(lambda: safe_read.read_tree(root, rel, include=everything, shown="app/")) == "bundle-symlink"


def test_a_symlink_inside_is_refused_and_an_excluded_one_is_skipped(tree):
    root, canary = tree
    (root / "app" / "link.py").symlink_to(canary / "x.py")
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
        "bundle-symlink"
    )
    skip = safe_read.read_tree(root, PurePosixPath("app"), include=lambda rel, _d: rel.name != "link.py", shown="app/")
    assert CANARY not in b"".join(f.data for f in skip)


def test_skipped_entries_are_reported_by_type_and_never_opened(tree):
    root, _ = tree
    os.mkfifo(root / "app" / "skip.fifo")  # opening it would block: a skipped entry is only lstat'ed
    (root / "app" / "sub" / ".git").mkdir()
    skipped: list = []
    files = safe_read.read_tree(
        root,
        PurePosixPath("app"),
        include=lambda rel, is_dir: not (rel.name == "skip.fifo" or (is_dir and rel.name == ".git")),
        shown="app/",
        skipped=skipped,
    )
    assert sorted(skipped) == [(PurePosixPath("skip.fifo"), False), (PurePosixPath("sub/.git"), True)]
    assert [f.rel for f in files] == ["main.py", "run.sh", "sub/x.py"]


def test_skipped_is_sorted_like_the_files(tree):
    """`skipped` feeds bundle.excluded: its order must be the files' order (path parts), not the filesystem's."""
    root, _ = tree
    app = root / "app"
    for name in ("m", "c", "x", "a", "q", "f"):  # neither sorted nor reverse-sorted: listdir order shows through
        (app / f"{name}.skip").write_text("")
    for d in ("a-b", "a"):  # parts order puts a/ before a-b/; string order wouldn't
        (app / d).mkdir()
        (app / d / "x.skip").write_text("")
    skipped: list = []
    safe_read.read_tree(
        root, PurePosixPath("app"), include=lambda rel, _d: rel.suffix != ".skip", shown="app/", skipped=skipped
    )
    want = ["a/x.skip", "a-b/x.skip", "a.skip", "c.skip", "f.skip", "m.skip", "q.skip", "x.skip"]
    assert [rel.as_posix() for rel, _ in skipped] == want


def test_a_hard_link_is_refused(tree):
    root, canary = tree
    os.link(canary / "secret", root / "app" / "secret.txt")
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
        "hardlinked-file"
    )


def test_a_fifo_is_refused_without_blocking(tree):
    root, _ = tree
    fifo = root / "app" / "pipe"
    os.mkfifo(fifo)
    got: list[str] = []
    walk = threading.Thread(
        target=lambda: got.append(
            code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/"))
        ),
        daemon=True,
    )
    walk.start()
    walk.join(5)
    if walk.is_alive():  # blocked in open(2): free it with a writer, so the test fails instead of hanging
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        walk.join(5)
        pytest.fail("opening the FIFO blocked: the read must use O_NONBLOCK")
    assert got == ["not-regular-file"]


def test_a_socket_is_refused(tree):
    root, _ = tree
    path = root / "app" / "sock"
    if len(os.fsencode(path)) > 100:
        pytest.skip("the temp path is too long for an AF_UNIX socket on this machine")
    with socket.socket(socket.AF_UNIX) as s:
        s.bind(str(path))
        assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
            "not-regular-file"
        )
        assert code(lambda: safe_read.read_file(root, PurePosixPath("app/sock"), shown="app/sock")) == (
            "not-regular-file"
        )


def test_escape_and_bidi_names_are_refused(tree):
    root, _ = tree
    (root / "app" / ("evil" + chr(0x202E) + "txt.py")).write_text("x")
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
        "bad-file-name"
    )
    (root / ("app" + chr(0x1B))).mkdir()  # a bad name on the walk to the tree, too
    rel = PurePosixPath("app" + chr(0x1B))
    assert code(lambda: safe_read.read_tree(root, rel, include=everything, shown="app/")) == "bad-file-name"


def test_the_order_is_m1a_rglob_order_not_string_order(tree):
    """The bundle's bytes, so every bundle sha, depend on the order: by path parts, as M1a's sorted(rglob("*"))."""
    root, _ = tree
    app = root / "app"
    (app / "sub-b").mkdir()
    (app / "sub-b" / "y.py").write_text("y = 1\n")
    (app / "sub.py").write_text("s = 1\n")
    m1a = [p.relative_to(app).as_posix() for p in sorted(app.rglob("*")) if p.is_file()]
    assert m1a != sorted(m1a)  # plain string order differs for this tree
    files = safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
    assert [f.rel for f in files] == m1a


def test_caps(tree):
    """Each cap at its edge (review S4): exactly the cap is read, one byte over is refused, for one file's cap and
    for a tree's total, where every file fits on its own but not all of them together."""
    root, _ = tree
    (root / "app" / "big.bin").write_bytes(b"0" * 1024)

    def read(cap_total: int) -> list:
        return safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/", cap_total=cap_total)

    whole = sum(len(f.data) for f in read(1 << 20))
    assert sum(len(f.data) for f in read(whole)) == whole  # exactly the cap
    assert code(lambda: read(whole - 1)) == "bundle-too-large"  # one byte over, though each file fits alone
    assert code(lambda: read(1023)) == "bundle-too-large"  # big.bin alone is over
    assert safe_read.read_file(root, PurePosixPath("app/big.bin"), shown="x", cap=1024) == b"0" * 1024
    (root / "app" / "big.bin").write_bytes(b"0" * 1025)  # the cap + 1
    assert code(lambda: safe_read.read_file(root, PurePosixPath("app/big.bin"), shown="x", cap=1024)) == (
        "file-too-large"
    )
    # Task 17 review M-7: a file count past `max_files` stops the walk at the cap + 1st file, before reading it
    four = safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/", max_files=4)
    assert len(four) == 4  # big.bin, main.py, run.sh, sub/x.py: at the cap
    with pytest.raises(GpuboxError) as e:
        safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/", max_files=3)
    assert e.value.code == "bundle-too-large" and "more than 3 files" in e.value.cause, e.value.cause

    # Task 17 re-review N2-1: a path's UTF-8 bytes, and all the paths' together (big.bin 7, main.py 7, run.sh 6,
    # sub/x.py 8: 28), skipped entries counted too
    def read(**caps):
        return safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/", **caps)

    assert len(read(max_path_bytes=8, max_names_bytes=28)) == 4
    for caps, says in (({"max_path_bytes": 7}, "a path of 8 bytes"), ({"max_names_bytes": 27}, "more than 27 bytes")):
        with pytest.raises(GpuboxError) as e:
            read(**caps)
        assert e.value.code == "bundle-too-large" and says in e.value.cause, (caps, e.value.cause)
    skipped: list = []
    not_run = lambda rel, _d: rel.name != "run.sh"  # noqa: E731
    kept = safe_read.read_tree(
        root, PurePosixPath("app"), include=not_run, shown="app/", skipped=skipped, max_names_bytes=28
    )
    assert len(kept) == 3 and skipped == [(PurePosixPath("run.sh"), False)]
    with pytest.raises(GpuboxError) as e:
        safe_read.read_tree(root, PurePosixPath("app"), include=not_run, shown="app/", skipped=[], max_names_bytes=27)
    assert "more than 27 bytes" in e.value.cause  # the skipped run.sh counts

    # Task 17 re-review N3-4: the folders the walk enters count against `max_dirs` (sub/ is the one here), and the
    # cap + 1st is never opened: the link in it would stop the walk as bundle-symlink if it were
    assert len(read(max_dirs=1)) == 4
    (root / "app" / "sub" / "link").symlink_to("x.py")
    with pytest.raises(GpuboxError) as e:
        read(max_dirs=0)
    assert e.value.code == "bundle-too-large" and "more than 0 folders" in e.value.cause, e.value.cause
    assert code(lambda: read(max_dirs=1)) == "bundle-symlink"


def test_a_missing_file_is_none_and_a_symlinked_file_is_refused(tree):
    root, canary = tree
    assert safe_read.read_file(root, PurePosixPath("gpubox.toml"), shown="gpubox.toml") is None
    assert safe_read.read_file(root, PurePosixPath("nope/gpubox.toml"), shown="gpubox.toml") is None  # nor its dir
    (root / "gpubox.toml").symlink_to(canary / "secret")
    assert code(lambda: safe_read.read_file(root, PurePosixPath("gpubox.toml"), shown="gpubox.toml")) == (
        "bundle-symlink"
    )
    (root / "linked").symlink_to(canary)  # a symlinked parent is refused, not taken for a missing file
    assert code(lambda: safe_read.read_file(root, PurePosixPath("linked/secret"), shown="secret")) == "bundle-symlink"


def test_open_root_refuses_a_root_that_is_not_its_realpath(tmp_path):
    """A trusted root is split()'s realpath: one that no longer is (a link swapped in since) is changed-during-read,
    never opened through the link."""
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    assert code(lambda: safe_read.open_root(tmp_path / "alias")) == "changed-during-read"
    (tmp_path / "real" / "sub").mkdir()  # O_NOFOLLOW covers only the last component: the realpath check the rest
    assert code(lambda: safe_read.open_root(tmp_path / "alias" / "sub")) == "changed-during-read"
    os.close(safe_read.open_root((tmp_path / "real").resolve()))


def test_split_resolves_the_parent_and_never_the_app_dir(tmp_path):
    """R6: the trusted root is the realpath of the app dir's parent (os.path.abspath'd first, so lexically: a `..`
    after a link is never taken through it), and the app dir is its own name, opened with no link followed."""
    proj = (tmp_path / "real" / "proj").resolve()
    (proj / "a" / "app-dir").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    assert safe_read.split(tmp_path / "alias" / "proj" / "a" / "app-dir") == (proj / "a", PurePosixPath("app-dir"))
    assert safe_read.split(proj / "a" / "x" / ".." / "app-dir") == (proj / "a", PurePosixPath("app-dir"))
    (proj / "a" / "linked").symlink_to(proj / "a" / "app-dir")
    assert safe_read.split(proj / "a" / "linked") == (proj / "a", PurePosixPath("linked"))


def test_a_link_at_the_app_dir_is_refused_not_resolved(tree):
    """A project that points its app dir at another folder: the split keeps the link's own name, and the walk then
    refuses it. The canary is never read."""
    root, canary = tree
    (canary / "gpubox.toml").write_bytes(CANARY)
    (canary / "app").mkdir()
    (canary / "app" / "x.py").write_bytes(CANARY)
    (root / "planted").symlink_to(canary)
    trusted, rel = safe_read.split(root / "planted")
    assert (trusted, rel) == (root, PurePosixPath("planted"))
    assert code(lambda: safe_read.read_file(trusted, rel / "gpubox.toml", shown="gpubox.toml")) == "bundle-symlink"
    assert code(lambda: safe_read.read_tree(trusted, rel / "app", include=everything, shown="app/")) == (
        "bundle-symlink"
    )
    assert code(lambda: safe_read.open_app_dir(root / "planted")) == "bundle-symlink"
    assert safe_read.open_app_dir(root / "gone") is None
    assert safe_read.app_file(root / "gone", "gpubox.toml") is None


def _nested(app: Path, levels: int) -> None:
    deepest = app.joinpath(*["d"] * levels)
    deepest.mkdir(parents=True)
    (deepest / "x.py").write_text("x = 1\n")


def test_a_tree_deeper_than_the_cap_is_too_deep(tmp_path):
    root = tmp_path.resolve()
    _nested(root / "ok", safe_read.MAX_DEPTH)
    files = safe_read.read_tree(root, PurePosixPath("ok"), include=everything, shown="app/")
    assert [f.rel for f in files] == ["/".join(["d"] * safe_read.MAX_DEPTH + ["x.py"])]
    _nested(root / "deep", safe_read.MAX_DEPTH + 1)  # 65 directory levels
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("deep"), include=everything, shown="app/")) == (
        "too-deep"
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file or directory anyway")
@pytest.mark.parametrize(("name", "mode"), [("sub", 0o000), ("sub", 0o400), ("main.py", 0o000)])
def test_an_unreadable_entry_is_permission_denied_naming_it(tree, name, mode):
    """A directory gpubox can't open (000), list but not search (400: the lstat fails) or a file it can't open."""
    root, _ = tree
    target = root / "app" / name
    target.chmod(mode)
    try:
        with pytest.raises(GpuboxError) as e:
            safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
    finally:
        target.chmod(0o755)
    assert e.value.code == "permission-denied" and e.value.cause.startswith(f"app/{name}")


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a mode-000 directory anyway")
def test_an_unreadable_root_is_permission_denied(tmp_path):
    root = tmp_path.resolve() / "proj"
    root.mkdir()
    root.chmod(0o000)
    try:
        assert code(lambda: safe_read.open_root(root)) == "permission-denied"
    finally:
        root.chmod(0o755)


def test_running_out_of_file_descriptors_is_classified(tmp_path):
    """A real RLIMIT_NOFILE a few fds above what is open now, and a tree that needs one fd per level."""
    root = tmp_path.resolve()
    _nested(root / "app", 40)
    probe = os.open(os.devnull, os.O_RDONLY)  # the lowest free fd: new fds are numbered from there
    os.close(probe)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (probe + 8, hard))
    try:
        with pytest.raises(GpuboxError) as e:
            safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert e.value.code == "too-many-open-files" and e.value.cause.startswith("app/d")


def test_a_missing_or_non_directory_root_is_classified(tmp_path):
    root = tmp_path.resolve()
    assert safe_read.read_file(root / "gone", PurePosixPath("gpubox.toml"), shown="gpubox.toml") is None
    assert code(lambda: safe_read.read_tree(root / "gone", PurePosixPath("app"), include=everything, shown="app/")) == (
        "missing"
    )
    (root / "file").write_text("x")
    assert code(lambda: safe_read.open_root(root / "file")) == "bundle-symlink"  # not a directory


@pytest.mark.parametrize(("name", "points_at"), [("sub", ""), ("main.py", "x.py")])
def test_a_swap_between_the_lstat_and_the_open_is_refused(tree, name, points_at):
    """The window the racing swap rarely hits, made certain: `include` runs between the walk's lstat of an entry and
    its open, so a swap inside it lands exactly there, after the lstat saw a plain directory or file."""
    root, canary = tree
    target = root / "app" / name

    def swap_then_include(rel, _is_dir):
        if rel == PurePosixPath(name):
            target.rename(target.with_name(name + ".aside"))
            target.symlink_to(canary / points_at)
        return True

    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=swap_then_include, shown="app/")) == (
        "bundle-symlink"
    )


def test_a_racing_swap_never_escapes(tree):
    """A real subprocess swaps app/sub for a symlink to the canary and back, in a loop, while the walk runs (R-X7).
    The walk must never return the canary, and must count refusals, or the race never happened."""
    root, canary = tree
    child = subprocess.Popen(
        [sys.executable, "-m", "tests.unit.swap_child", str(root / "app" / "sub"), str(canary)], cwd=REPO
    )
    refused, read = 0, 0
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and (refused < 25 or read < 25):
            try:
                files = safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
            except GpuboxError as e:
                assert e.code in {"bundle-symlink", "changed-during-read"}, e.code
                refused += 1
                continue
            read += 1
            assert all(CANARY not in f.data for f in files)
    finally:
        child.terminate()
        child.wait(10)
    if refused == 0:
        pytest.skip("the swap never hit the walk on this machine, so the race wasn't exercised")
    assert read > 0


@pytest.mark.parametrize(
    ("entry", "rel"),
    [
        ("read_file", "../canary/secret"),
        ("read_file", "app/../../canary/secret"),
        ("read_file", "CANARY_ABS/secret"),
        ("read_tree", ".."),
        ("read_tree", "app/../.."),
        ("read_tree", "CANARY_ABS"),
        ("open_dir", ".."),
        ("open_dir", "CANARY_ABS"),
    ],
)
def test_dot_dot_and_absolute_paths_never_leave_the_root(tree, entry, rel):
    """O_NOFOLLOW stops symlinks, not `..`, and an absolute part ignores dir_fd: both are refused before any open,
    naming the whole path (child_dir's one-name check stands behind it), so nothing under the canary comes back."""
    root, canary = tree
    p = PurePosixPath(rel.replace("CANARY_ABS", str(canary)))
    calls = {
        "read_file": lambda: safe_read.read_file(root, p, shown="secret"),
        "read_tree": lambda: safe_read.read_tree(root, p, include=everything, shown="app/"),
        "open_dir": lambda: os.close(safe_read.open_dir(root, p, shown="app/")),
    }
    with pytest.raises(GpuboxError) as e:
        calls[entry]()
    assert e.value.code == "outside-app" and e.value.cause.startswith(f"{p} isn't a path below"), e.value.cause


def test_child_dir_and_read_at_take_one_name_only(tree):
    root, canary = tree
    fd = safe_read.open_root(root)
    try:
        for name in ("", ".", "..", "../canary", "app/sub", str(canary)):
            assert code(lambda name=name: os.close(safe_read.child_dir(fd, name, "x"))) == "outside-app", name
        for name in ("", ".", "..", "../canary/secret", "app/main.py", str(canary / "secret")):
            assert code(lambda name=name: safe_read.read_at(fd, name, shown="x", cap=1 << 20)) == "outside-app", name
    finally:
        os.close(fd)


def test_a_nul_in_a_name_is_a_classified_refusal(tree):
    """No file name holds a NUL, but a project-written TOML or JSON string can (\\u0000), and os.open would raise a bare
    ValueError for it: each entry point refuses it as a bad file name instead, naming it escaped."""
    root, _ = tree
    fd = safe_read.open_root(root)
    try:
        with pytest.raises(GpuboxError) as e:
            os.close(safe_read.child_dir(fd, "app\0", "the folder app"))
        assert e.value.code == "bad-file-name" and "\\u{0000}" in e.value.cause and "\0" not in e.value.cause
        assert code(lambda: safe_read.read_at(fd, "app\0main.py", shown="x", cap=1 << 20)) == "bad-file-name"
    finally:
        os.close(fd)
    assert code(lambda: safe_read.read_file(root, PurePosixPath("app/main.py\0"), shown="x")) == "bad-file-name"
    assert code(lambda: safe_read.read_file(root, PurePosixPath("app\0/main.py"), shown="x")) == "bad-file-name"


def test_a_walk_error_names_the_failing_folder(tree):
    """The folder that broke the walk, not the caller's label for the file at its end (a fix for the right path)."""
    root, canary = tree
    (root / "a").mkdir()
    (root / "a" / "b").symlink_to(canary)
    with pytest.raises(GpuboxError) as e:
        safe_read.read_file(root, PurePosixPath("a/b/gpubox.toml"), shown="gpubox.toml")
    assert e.value.code == "bundle-symlink" and e.value.cause.startswith("the folder a/b/ on the way to gpubox.toml ")
    with pytest.raises(GpuboxError) as e:
        safe_read.read_tree(root, PurePosixPath("a/b/app"), include=everything, shown="app/")
    assert e.value.cause.startswith("the folder a/b/ on the way to app/ ")


def test_not_regular_file_names_what_it_is(tree):
    root, _ = tree
    os.mkfifo(root / "app" / "pipe")
    for rel, kind in (("app/sub", "a directory"), ("app/pipe", "a FIFO")):
        with pytest.raises(GpuboxError) as e:
            safe_read.read_file(root, PurePosixPath(rel), shown=rel)
        assert e.value.code == "not-regular-file" and kind in e.value.cause, e.value.cause


def test_a_file_swapped_for_a_directory_after_the_lstat_is_not_regular(tree):
    root, _ = tree
    target = root / "app" / "main.py"

    def swap_then_include(rel, _is_dir):
        if rel == PurePosixPath("main.py"):
            target.unlink()
            target.mkdir()
        return True

    with pytest.raises(GpuboxError) as e:
        safe_read.read_tree(root, PurePosixPath("app"), include=swap_then_include, shown="app/")
    assert e.value.code == "not-regular-file" and "a directory" in e.value.cause


@pytest.mark.skipif(
    not (
        Path("/dev/null").exists()
        and os.path.realpath("/dev") == "/dev"
        and stat.S_ISCHR(Path("/dev/null").stat().st_mode)
    ),
    reason="no /dev/null character device at a real /dev on this machine",
)
def test_a_device_node_is_not_regular():
    """A test can't make a device node without root, so it reads the one every Unix has, from /dev as the root."""
    with pytest.raises(GpuboxError) as e:
        safe_read.read_file(Path("/dev"), PurePosixPath("null"), shown="null")
    assert e.value.code == "not-regular-file" and "a character device" in e.value.cause


def test_a_printable_non_ascii_name_is_read_not_refused(tree):
    root, _ = tree
    (root / "app" / ("caf" + chr(0xE9) + ".py")).write_text("x = 1\n")
    files = safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
    assert ("caf" + chr(0xE9) + ".py", b"x = 1\n") in [(f.rel, f.data) for f in files]


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="counting open fds needs Linux's /proc/self/fd")
def test_no_error_path_leaks_a_file_descriptor(tree, tmp_path):
    """Every refusal, at the root, on the way to the tree, deep inside it and after a file is open, closes what it
    opened: the open fds are the same before and after, and none points into the test's tree."""
    root, canary = tree
    app = root / "app"
    deep = app.joinpath(*["d"] * 6)
    deep.mkdir(parents=True)
    (deep / "link.py").symlink_to(canary / "x.py")
    (root / "linked").symlink_to(canary)
    os.link(canary / "secret", root / "hard.txt")
    os.mkfifo(root / "pipe")
    (root / "big.bin").write_bytes(b"0" * 2048)
    (root / ("bad" + chr(0x1B))).mkdir()
    (root / "bad-inside").mkdir()
    (root / "bad-inside" / ("x" + chr(0x202E))).write_text("x")
    _nested(root / "too-deep", safe_read.MAX_DEPTH + 1)

    def tree_of(rel):
        return lambda: safe_read.read_tree(root, PurePosixPath(rel), include=everything, shown="app/")

    def file_of(rel, cap=1 << 20):
        return lambda: safe_read.read_file(root, PurePosixPath(rel), shown="f", cap=cap)

    def ours():
        fds = {}
        for entry in Path("/proc/self/fd").iterdir():
            with contextlib.suppress(OSError):
                fds[entry.name] = str(entry.readlink())
        return {n for n, t in fds.items() if t.startswith(str(tmp_path))}, len(fds)

    before = ours()
    refusals = [
        tree_of("app"),  # a symlink six levels down
        tree_of("too-deep"),
        tree_of("bad-inside"),
        tree_of("linked/app"),
        tree_of("bad" + chr(0x1B)),
        tree_of(".."),
        file_of("linked/secret"),
        file_of("hard.txt"),
        file_of("pipe"),
        file_of("big.bin", cap=1024),
        file_of("app/sub"),
        file_of("../canary/secret"),
        lambda: safe_read.open_root(tmp_path / "proj" / "app" / ".." / "app"),
    ]
    for fn in refusals:
        with pytest.raises(GpuboxError):
            fn()
    assert safe_read.read_file(root, PurePosixPath("nope/gpubox.toml"), shown="f") is None
    assert ours() == before

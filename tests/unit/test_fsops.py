"""gpubox.fsops, `gpubox init`'s writes into a project (P6 salvage R2): a project can be someone else's (a cloned
repo), so init only ever creates new files through no-follow dir_fds, and a link planted where it writes (dangling or
not) is refused, never written through. Nothing is replaced, removed or chmodded, and every state a path can be in
ends in a classified GpuboxError naming it. Every test runs with its own HOME (gpubox_home)."""

import os
import stat
import time
from pathlib import Path

import pytest

from gpubox import fsops
from gpubox.errors import GpuboxError

pytestmark = pytest.mark.usefixtures("gpubox_home")

PROC_FDS = Path("/proc/self/fd")
AS_ROOT = os.geteuid() == 0  # root opens and writes a mode-000 or read-only entry anyway (test_confinement.py)


@pytest.fixture
def victim(tmp_path):
    v = tmp_path / "victim"
    v.mkdir()
    (v / "bashrc").write_text("original\n")
    return v


def names(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir())


def untouched(victim: Path) -> bool:
    return (
        names(victim) == ["bashrc"]
        and (victim / "bashrc").read_text() == "original\n"
        and (victim / "bashrc").stat().st_nlink == 1
    )


def mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def test_init_template_files_never_follow_a_planted_app_link(tmp_path, victim):
    """A cloned project can hold `app` (or one file in it) as a symlink before `gpubox init` runs. The template's
    files go through no-follow dir_fds, so nothing lands outside the app dir."""
    app_dir = tmp_path / "hero"
    app_dir.mkdir()
    (app_dir / "app").symlink_to(victim, target_is_directory=True)
    with pytest.raises(GpuboxError) as e:
        fsops.create_tree(app_dir, {"app/deployment.py": b"x = 1\n"})
    assert e.value.code == "bundle-symlink" and names(victim) == ["bashrc"]
    (app_dir / "app").unlink()
    (app_dir / "app").mkdir()
    (app_dir / "app" / "deployment.py").symlink_to(victim / "bashrc")
    with pytest.raises(GpuboxError) as e:
        fsops.create_tree(app_dir, {"app/deployment.py": b"x = 1\n"})
    assert e.value.code == "bundle-symlink" and (victim / "bashrc").read_text() == "original\n"
    (app_dir / "app" / "deployment.py").unlink()
    (app_dir / "app" / "kept.py").write_text("mine\n")
    made = fsops.create_tree(
        app_dir, {"app/deployment.py": b"x = 1\n", "app/kept.py": b"theirs\n", "app/pkg/a.py": b"a = 1\n"}
    )
    assert sorted(made) == ["app/deployment.py", "app/pkg/a.py"]
    assert (app_dir / "app" / "kept.py").read_text() == "mine\n"
    assert (app_dir / "app" / "pkg" / "a.py").read_bytes() == b"a = 1\n" and untouched(victim)


def test_init_refuses_links_planted_before_it_runs(tmp_path, victim):
    """T5 (Task 3 review M1): links planted in an app dir before `gpubox init` runs. In an existing dir with no
    gpubox.toml, `playground.json -> victim` (dangling or not) and `app -> elsewhere` are refused, and nothing is
    written through either."""
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    app_dir = proj / "hero"
    app_dir.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (app_dir / "app").symlink_to(elsewhere, target_is_directory=True)
    (app_dir / "playground.json").symlink_to(victim / "bashrc")
    (app_dir / "pg2.json").symlink_to(victim / "planted.json")  # dangling: O_CREAT alone would create its target
    with pytest.raises(GpuboxError) as e:
        fsops.create_tree(app_dir, {"app/deployment.py": b"x = 1\n", "app/pkg/a.py": b"a = 1\n"})
    assert e.value.code == "bundle-symlink"
    with pytest.raises(GpuboxError) as e:
        fsops.create_tree(app_dir, {"app/": b""})
    assert e.value.code == "bundle-symlink"
    for name in ("playground.json", "pg2.json"):
        with pytest.raises(GpuboxError) as e:
            fsops.create_new_file(app_dir, name, b"{}")
        assert e.value.code == "bundle-symlink"
    fsops.create_new_file(app_dir, "gpubox.toml", b"v = 1\n")  # the one name nothing was planted at
    assert untouched(victim) and names(elsewhere) == []
    assert (app_dir / "app").is_symlink() and (app_dir / "playground.json").is_symlink()  # refused, not replaced
    assert (app_dir / "gpubox.toml").read_bytes() == b"v = 1\n"


def test_a_link_at_the_app_dir_is_refused_with_the_directory_fix(tmp_path, victim):
    """The app dir itself is opened no-follow from its parent's realpath (R6): a link there (the CLI resolves the
    --dir the person types; this is one that appears afterwards) is refused with the directory's fix."""
    (tmp_path / "hero").symlink_to(victim, target_is_directory=True)
    for write in (
        lambda: fsops.create_tree(tmp_path / "hero", {"app/deployment.py": b"x = 1\n"}),
        lambda: fsops.create_new_file(tmp_path / "hero", "gpubox.toml", b"v = 1\n"),
    ):
        with pytest.raises(GpuboxError) as e:
            write()
        assert e.value.code == "bundle-symlink" and "real path" in e.value.fix
    assert untouched(victim)


def test_make_app_dir_makes_each_missing_folder_and_refuses_a_link(tmp_path, victim):
    """make_app_dir walks from the deepest folder that exists, so a fresh `--dir a/b/hero` is made folder by folder
    (0755 each, never chmodded), the user's own folder is kept as it is, and a link at the app dir is refused with
    init's fix, before anything is written."""
    deep = tmp_path / "a" / "b" / "hero"
    fsops.make_app_dir(deep)
    assert deep.is_dir() and not deep.is_symlink() and mode(deep) & 0o700 == 0o700
    (deep / "mine").write_text("mine")
    deep.chmod(0o750)
    fsops.make_app_dir(deep)  # again: the folder, its mode and its contents stay
    assert mode(deep) == 0o750 and (deep / "mine").read_text() == "mine"
    (tmp_path / "linked").symlink_to(victim, target_is_directory=True)
    with pytest.raises(GpuboxError) as e:
        fsops.make_app_dir(tmp_path / "linked")
    assert (e.value.code, e.value.fix) == ("bundle-symlink", fsops.INIT_FIX)
    assert untouched(victim)


def test_a_fifo_or_a_file_in_the_way_is_refused_without_blocking(tmp_path):
    app_dir = tmp_path / "hero"
    app_dir.mkdir()
    os.mkfifo(app_dir / "app")
    os.mkfifo(app_dir / "playground.json")
    t0 = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        fsops.create_tree(app_dir, {"app/deployment.py": b"x = 1\n"})
    assert e.value.code == "bundle-symlink"
    with pytest.raises(GpuboxError) as e:
        fsops.create_new_file(app_dir, "playground.json", b"{}")
    assert e.value.code == "bundle-symlink"
    (app_dir / "app").unlink()
    (app_dir / "app").mkdir()
    os.mkfifo(app_dir / "app" / "deployment.py")
    with pytest.raises(GpuboxError) as e:
        fsops.create_tree(app_dir, {"app/deployment.py": b"x = 1\n"})
    assert e.value.code == "bundle-symlink" and time.monotonic() - t0 < 5


def test_a_blank_init_makes_an_empty_app_folder(tmp_path):
    app_dir = tmp_path / "hero"
    app_dir.mkdir()
    assert fsops.create_tree(app_dir, {"app/": b""}) == []
    assert (app_dir / "app").is_dir() and names(app_dir / "app") == []
    assert fsops.create_tree(app_dir, {"app/": b""}) == []  # again: the folder is kept


def test_init_into_a_missing_directory_is_refused(tmp_path):
    for write in (
        lambda: fsops.create_tree(tmp_path / "none", {"app/deployment.py": b"x = 1\n"}),
        lambda: fsops.create_new_file(tmp_path / "none", "gpubox.toml", b"v = 1\n"),
    ):
        with pytest.raises(GpuboxError) as e:
            write()
        assert e.value.code == "missing"
    assert not (tmp_path / "none").exists()


def test_create_new_file_never_overwrites(tmp_path, victim):
    fsops.create_new_file(tmp_path, "gpubox.toml", b"v = 1\n")
    with pytest.raises(GpuboxError) as e:
        fsops.create_new_file(tmp_path, "gpubox.toml", b"x")
    assert e.value.code == "file-exists" and (tmp_path / "gpubox.toml").read_bytes() == b"v = 1\n"
    (tmp_path / "playground.json").symlink_to(victim / "bashrc")
    with pytest.raises(GpuboxError) as e:
        fsops.create_new_file(tmp_path, "playground.json", b"{}")
    assert e.value.code == "bundle-symlink"
    assert (victim / "bashrc").read_text() == "original\n"


def test_create_new_file_takes_one_name_only(tmp_path, victim):
    """O_NOFOLLOW guards only the last component, so a name with a / could follow a planted `app` link."""
    app_dir = tmp_path / "hero"
    app_dir.mkdir()
    (app_dir / "app").symlink_to(victim, target_is_directory=True)
    for name in ("app/x.py", "", ".", ".."):
        with pytest.raises(GpuboxError) as e:
            fsops.create_new_file(app_dir, name, b"x")
        assert e.value.code == "outside-app"
    with pytest.raises(GpuboxError) as e:
        fsops.create_new_file(app_dir, "a\0b", b"x")
    assert e.value.code == "bad-file-name"
    for files in ({"..": b""}, {".": b""}, {"/etc/x": b""}):  # each entry's name is checked, the file's too
        with pytest.raises(GpuboxError) as e:
            fsops.create_tree(app_dir, files)
        assert e.value.code == "outside-app"
    assert untouched(victim)


def test_a_linked_template_folder_names_init_s_fix(tmp_path, victim):
    app_dir = tmp_path / "hero"
    (app_dir / "app").mkdir(parents=True)
    (app_dir / "app" / "pkg").symlink_to(victim, target_is_directory=True)
    with pytest.raises(GpuboxError) as e:
        fsops.create_tree(app_dir, {"app/pkg/a.py": b"a = 1\n"})
    assert (e.value.code, e.value.fix) == ("bundle-symlink", fsops.INIT_FIX) and "app/pkg" in e.value.cause
    assert untouched(victim)


@pytest.mark.skipif(AS_ROOT, reason="root opens a mode-000 directory anyway")
def test_an_unreadable_template_folder_is_permission_denied(tmp_path, victim):
    app_dir = tmp_path / "hero"
    (app_dir / "app").mkdir(parents=True)
    (app_dir / "app").chmod(0)
    fds = len(names(PROC_FDS)) if PROC_FDS.is_dir() else None
    try:
        with pytest.raises(GpuboxError) as e:
            fsops.create_tree(app_dir, {"app/pkg/a.py": b"a = 1\n"})
        assert e.value.code == "permission-denied"
        if fds is not None:
            assert len(names(PROC_FDS)) == fds  # every dir_fd on the way was closed
    finally:
        (app_dir / "app").chmod(0o755)
    assert untouched(victim)


def dir_fd(p: Path) -> int:
    return os.open(p, os.O_RDONLY | os.O_DIRECTORY)


def test_make_dir_at_takes_one_name_only(tmp_path, victim):
    """I2: O_NOFOLLOW guards only the last component, so `link/x` would go through a planted link. make_dir_at takes
    one entry's name, checked by safe_read's own rule (the same codes)."""
    (tmp_path / "link").symlink_to(victim, target_is_directory=True)
    fd = dir_fd(tmp_path)
    try:
        for name, code in (
            ("link/x", "outside-app"),
            ("", "outside-app"),
            (".", "outside-app"),
            ("..", "outside-app"),
            ("a\0b", "bad-file-name"),
        ):
            with pytest.raises(GpuboxError) as e:
                os.close(fsops.make_dir_at(fd, name))
            assert e.value.code == code, name
    finally:
        os.close(fd)
    assert untouched(victim) and (tmp_path / "link").is_symlink()


@pytest.mark.parametrize("state", ["folder", "file", "link", "missing"])
def test_make_dir_at_leaves_the_user_s_entry_as_it_is(tmp_path, victim, state):
    """I2: make_dir_at is for the person's project (the app dir, init's folders). It makes a missing folder, opens
    the user's own one as it is (mode and contents kept), and refuses a file or a link without touching it."""
    proj = tmp_path / "proj"
    proj.mkdir()
    if state == "folder":
        (proj / "hero").mkdir()
        (proj / "hero" / "mine").write_text("mine")
        (proj / "hero").chmod(0o750)
    elif state == "file":
        (proj / "hero").write_text("notes\n")
    elif state == "link":
        (proj / "hero").symlink_to(victim, target_is_directory=True)
    pfd = dir_fd(proj)
    try:
        if state in {"file", "link"}:
            with pytest.raises(GpuboxError) as e:
                fsops.make_dir_at(pfd, "hero")
            assert (e.value.code, e.value.fix) == ("bundle-symlink", fsops.INIT_FIX)
        else:
            os.close(fsops.make_dir_at(pfd, "hero"))
    finally:
        os.close(pfd)
    hero = proj / "hero"
    if state == "folder":
        assert mode(hero) == 0o750 and (hero / "mine").read_text() == "mine"
    elif state == "file":
        assert hero.read_text() == "notes\n"
    elif state == "link":
        assert hero.is_symlink()
    else:
        assert hero.is_dir() and not hero.is_symlink()
    assert untouched(victim)


def test_a_folder_removed_under_its_fd_is_a_classified_error(tmp_path):
    """M3: whatever happens to a path, make_dir_at raises a classified GpuboxError naming it, never a raw OSError.
    Here the folder gpubox holds open is removed, so mkdirat and openat fail with ENOENT."""
    gone = tmp_path / "gone"
    gone.mkdir()
    fd = dir_fd(gone)
    gone.rmdir()
    try:
        with pytest.raises(GpuboxError) as e:
            os.close(fsops.make_dir_at(fd, "x"))
        assert e.value.code == "write-failed" and e.value.cause.startswith("'x' couldn't be written (")
    finally:
        os.close(fd)


@pytest.mark.skipif(AS_ROOT, reason="root writes into a read-only folder anyway")
def test_a_read_only_parent_is_permission_denied(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    fd = dir_fd(ro)
    try:
        with pytest.raises(GpuboxError) as e:
            os.close(fsops.make_dir_at(fd, "x"))
        assert e.value.code == "permission-denied"
    finally:
        os.close(fd)
        ro.chmod(0o700)


@pytest.mark.skipif(AS_ROOT, reason="root writes into a read-only folder anyway")
def test_init_into_read_only_folders_is_permission_denied(tmp_path):
    app_dir = tmp_path / "hero"
    (app_dir / "app").mkdir(parents=True)
    (app_dir / "app").chmod(0o555)
    app_dir.chmod(0o555)
    try:
        for write in (
            lambda: fsops.create_tree(app_dir, {"app/deployment.py": b"x = 1\n"}),
            lambda: fsops.create_new_file(app_dir, "gpubox.toml", b"v = 1\n"),
        ):
            with pytest.raises(GpuboxError) as e:
                write()
            assert e.value.code == "permission-denied"
    finally:
        app_dir.chmod(0o755)
        (app_dir / "app").chmod(0o755)


def test_replace_file_swaps_atomically_and_never_writes_through_a_link(tmp_path):
    from gpubox import fsops
    from gpubox.errors import GpuboxError

    (tmp_path / "gpubox.toml").write_bytes(b"old")
    fsops.replace_file(tmp_path, "gpubox.toml", b"new")
    assert (tmp_path / "gpubox.toml").read_bytes() == b"new"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "home") == [
        "gpubox.toml"
    ]  # no temp file left (home: the gpubox_home fixture)
    (tmp_path / "target").write_bytes(b"t")
    (tmp_path / "link.toml").symlink_to(tmp_path / "target")
    with pytest.raises(GpuboxError):
        fsops.replace_file(tmp_path, "link.toml", b"x")
    assert (tmp_path / "target").read_bytes() == b"t"


def test_a_replace_whose_write_fails_leaves_no_temp_file(tmp_path):
    """Final review supply.2: a write that fails part way (a full disk; here the file-size limit, which the kernel
    answers with EFBIG once SIGXFSZ is ignored) is write-failed, the old file stays and its partial temp file goes."""
    import resource
    import signal

    (tmp_path / "gpubox.lock").write_bytes(b"old")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    before = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4, hard))
    try:
        with pytest.raises(GpuboxError) as e:
            fsops.replace_file(tmp_path, "gpubox.lock", b"x" * 100)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, before)
    assert e.value.code == "write-failed", e.value
    assert (tmp_path / "gpubox.lock").read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "home") == ["gpubox.lock"]


def test_move_file_refuses_an_existing_destination_and_changes_nothing(tmp_path):
    from gpubox import fsops
    from gpubox.errors import GpuboxError

    src = tmp_path / "app" / "code" / "requirements.txt"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x==1\n")
    fsops.move_file(tmp_path, "app/code/requirements.txt", "requirements.txt")
    assert (tmp_path / "requirements.txt").read_bytes() == b"x==1\n"
    assert not src.exists()
    src.write_bytes(b"y==2\n")
    with pytest.raises(GpuboxError) as e:
        fsops.move_file(tmp_path, "app/code/requirements.txt", "requirements.txt")
    assert e.value.code == "file-exists"
    assert (tmp_path / "requirements.txt").read_bytes() == b"x==1\n" and src.read_bytes() == b"y==2\n"


def test_a_move_whose_between_step_fails_leaves_both_names_as_they_were(tmp_path):
    from gpubox import fsops

    src = tmp_path / "app" / "code" / "requirements.txt"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x==1\n")

    def swap_fails():  # init --upgrade's gpubox.toml swap, failing (a full disk, say)
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError):
        fsops.move_file(tmp_path, "app/code/requirements.txt", "requirements.txt", between=swap_fails)
    assert src.read_bytes() == b"x==1\n" and not (tmp_path / "requirements.txt").exists()


def test_a_move_an_earlier_run_left_before_its_unlink_is_finished(tmp_path):
    from gpubox import fsops

    src = tmp_path / "app" / "code" / "requirements.txt"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x==1\n")
    (tmp_path / "requirements.txt").write_bytes(b"x==1\n")  # the copy an interrupted upgrade made
    fsops.move_file(tmp_path, "app/code/requirements.txt", "requirements.txt")
    assert not src.exists() and (tmp_path / "requirements.txt").read_bytes() == b"x==1\n"


def test_remove_file_never_follows_a_link(tmp_path):
    from gpubox import fsops
    from gpubox.errors import GpuboxError

    (tmp_path / "target").write_bytes(b"t")
    (tmp_path / "link.txt").symlink_to(tmp_path / "target")
    with pytest.raises(GpuboxError) as e:
        fsops.remove_file(tmp_path, "link.txt")
    assert e.value.code == "bundle-symlink" and (tmp_path / "link.txt").is_symlink()

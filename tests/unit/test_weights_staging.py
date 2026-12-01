"""Weights staging outside a RAM tmpfs (2026-10-16): staging goes file by file under ~/.gpubox/staging (0700), one
per-run directory that is always removed, so the peak on disk is the largest file, never the whole model; a file that
can't fit is refused before its download, from its Hub size the plan carries (the weights request's `Sizes`). The
offline half: the directories, the room check and the request. tests/integration/hub/test_weights_staging_hub.py runs
the downloads against the real Hub. Every test has its own HOME (gpubox_home): the real ~/.gpubox is never touched."""

import errno
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox import state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.plan import build_plan
from gpubox.ship import weights
from gpubox.targets.sagemaker import render
from tests.harness.helpers import DEP, SHA
from tests.harness.stand_in import shared_inputs, target_plan


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def test_the_staging_directory_is_gpuboxs_own_and_private(gpubox_home):
    where = state.staging_dir()
    assert where == gpubox_home / ".gpubox" / "staging" and where.is_dir()
    assert _mode(where) == 0o700 and _mode(gpubox_home / ".gpubox") == 0o700
    where.chmod(0o755)  # loosened by hand: gpubox makes it private again
    assert _mode(state.staging_dir()) == 0o700


def test_each_run_has_its_own_private_directory_that_is_always_removed(gpubox_home):
    """Round 3, R2-1: staging_run yields the run's `files/`, where downloads land; the run's lock is the regular file
    `run-*/.lock` beside it (no repo file name can reach it), held for the run's life."""
    with weights.staging_run() as run:
        assert run.name == weights.RUN_FILES and run.parent.parent == state.staging_dir()
        assert _mode(run) == 0o700 and _mode(run.parent) == 0o700 and list(run.iterdir()) == []
        lock = run.parent / weights.RUN_LOCK
        assert lock.is_file() and not lock.is_symlink() and _mode(lock) == 0o600
        # NFS emulates flock with a byte-range write lock, which needs a write fd; a local disk passes O_RDONLY too
        assert weights.LOCK_FLAGS & os.O_ACCMODE == os.O_RDWR
        (run / "sub").mkdir()
        (run / "sub" / "model.safetensors").write_bytes(b"x" * 10)
        with weights.staging_run() as other:  # a second stager at once (another deployment): its own directory
            assert other != run
    assert not run.parent.exists() and not other.parent.exists()
    with pytest.raises(RuntimeError), weights.staging_run() as run:
        (run / "config.json").write_bytes(b"{}")
        raise RuntimeError("a failure part way")
    assert not run.parent.exists() and list(state.staging_dir().iterdir()) == []


NO_FD_LEFT = """
import json, os, resource
from gpubox.errors import GpuboxError
from gpubox.ship import weights
from gpubox import state

state.staging_dir()
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
in_use = len(os.listdir("/proc/self/fd")) - 1  # its own listing's fd is closed again
resource.setrlimit(resource.RLIMIT_NOFILE, (in_use, hard))  # no fd left: the run's lock can't be opened
try:
    with weights.staging_run() as run:
        out = {"code": "staged"}
except GpuboxError as e:
    out = e.to_dict()
except OSError as e:
    out = {"bare": repr(e)}
resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
out["left"] = sorted(os.listdir(state.staging_dir()))
print(json.dumps(out))
"""


def test_a_run_whose_lock_cant_be_taken_is_a_classified_error_and_leaves_no_directory(gpubox_home):
    """Round 3, R2-1 and R2-3, in a real process with no file descriptor left: the sweep is best-effort and lets the
    stage go on, mkdtemp makes the run, and opening its lock fails (EMFILE, as NFS fails ENOLCK or EBADF). That is a
    classified ship/local-file error naming the staging directory, never a bare OSError, and the run directory it
    had just made goes with it."""
    env = {**os.environ, "HOME": str(gpubox_home)}
    got = subprocess.run(
        [sys.executable, "-c", NO_FD_LEFT], env=env, capture_output=True, text=True, timeout=60, check=True
    )
    out = json.loads(got.stdout.strip().splitlines()[-1])
    assert (out.get("class"), out.get("code")) == ("ship", "local-file"), out
    assert "lock" in out["cause"] and str(gpubox_home / ".gpubox" / "staging") in out["fix"], out
    assert out["left"] == [], out


def test_a_lock_the_file_system_refuses_is_classified_with_its_causes():
    for code in (errno.ENOLCK, errno.EBADF):
        err = weights.lock_error(OSError(code, os.strerror(code)))
        assert (err.cls, err.code, err.exit_code) == ("ship", "local-file", 17), err.to_dict()
        assert "lock" in err.cause and os.strerror(code) in err.cause
        assert "NFS" in err.fix and "staging" in err.fix


def test_the_room_a_file_needs_is_its_size_and_a_margin():
    assert weights.room_needed(0) == weights.STAGING_MARGIN_MIN
    assert weights.room_needed(10**6) == 10**6 + weights.STAGING_MARGIN_MIN
    big = 40 * 10**9
    assert weights.room_needed(big) == big + big // 20  # 5% past the fixed margin's break-even
    assert weights.room_needed(big) > big + weights.STAGING_MARGIN_MIN


def test_a_file_that_doesnt_fit_is_refused_naming_the_staging_directory_and_the_bytes(gpubox_home):
    """Round 1, staging-4: the fix names the staging directory, never the run's own directory, which is removed
    before the person reads it."""
    staging = str(gpubox_home / ".gpubox" / "staging")
    with weights.staging_run() as run:
        need = weights.room_needed(5 * 10**9)
        assert weights.room_error(run, "model-00001-of-00002.safetensors", 5 * 10**9, need) is None
        e = weights.room_error(run, "model-00001-of-00002.safetensors", 5 * 10**9, need - 1)
    assert e is not None and (e.cls, e.code, e.exit_code) == ("ship", "local-disk", 17)
    assert "model-00001-of-00002.safetensors" in e.cause and str(need) in e.cause and str(need - 1) in e.cause
    assert "before its download" in e.cause
    assert staging in e.fix and str(need) in e.fix and "TMPDIR" not in e.fix
    assert str(run) not in e.fix and str(run) not in e.cause  # gone already: never what the person is sent to


XET = "Task error: File reconstruction error: IO Error: {} (os error {})"
WRITER = "Task error: Internal Writer Error: Failed to send data: receiver dropped"  # xet's other report (measured)


def test_out_of_room_is_only_out_of_space_or_out_of_quota():
    """Round 2, M2: hf_xet reports a local write failure as a RuntimeError carrying `(os error N)`. Only ENOSPC (28)
    and EDQUOT (122) say the disk is out of room, as an OSError or in that text; every other local write failure
    (EFBIG, EIO, EROFS, a permission, xet's writer error) is a local write that failed, not a full disk."""
    for e in (
        OSError(errno.ENOSPC, "No space left on device"),
        OSError(errno.EDQUOT, "Disk quota exceeded"),
        RuntimeError(XET.format("No space left on device", 28)),
        RuntimeError(XET.format("Disk quota exceeded", 122)),
    ):
        assert weights.out_of_room(e) and weights.write_failed(e), e
    for e in (
        OSError(errno.EFBIG, "File too large"),
        OSError(errno.EIO, "Input/output error"),
        OSError(errno.EROFS, "Read-only file system"),
        PermissionError(errno.EACCES, "Permission denied"),
        RuntimeError(XET.format("File too large", 27)),
        RuntimeError(XET.format("Permission denied", 13)),
        RuntimeError(XET.format("Read-only file system", 30)),
        RuntimeError(WRITER),
    ):
        assert not weights.out_of_room(e) and weights.write_failed(e), e
    for e in (
        RuntimeError("Task error: Reqwest error: 429 Too Many Requests"),
        RuntimeError("os error 2800"),
        OSError(errno.ENOENT, "No such file"),
    ):
        assert not weights.out_of_room(e) and not weights.write_failed(e), e
    err = weights.ship_error(RuntimeError(XET.format("No space left on device", 28)), "download")
    assert (err.cls, err.code) == ("ship", "local-disk") and "staging" in err.fix
    err = weights.ship_error(OSError(errno.EROFS, "Read-only file system"), "download")
    assert (err.cls, err.code) == ("ship", "local-file") and "free disk space" not in err.fix and "ulimit" in err.fix


def _download_error(e, size):
    with weights.staging_run() as run:
        return weights.download_error(e, run, "model.safetensors", size, repo="org/name", sha="f" * 40), run


def test_a_failed_download_is_classified_by_the_exception_first_then_by_the_room(gpubox_home):
    """Round 2, M2 and N2, each class: a Hub HTTP error stays the Hub's even with the disk short of room; out of space
    or quota, or any local write failure when the disk now lacks the file's room, is "out of room" with the room
    refusal's fix; any other local write failure with the room there is a neutral "a local write failed", whose fix
    covers the free space, the quota, the permission and the file-size limit; anything else is ship_error's."""
    from huggingface_hub.errors import HfHubHTTPError

    staging = str(gpubox_home / ".gpubox" / "staging")
    huge = shutil.disk_usage(state.staging_dir()).free + 10**12  # no disk has this room now
    small = 1000
    full = (OSError(errno.ENOSPC, "No space left on device"), RuntimeError(XET.format("Disk quota exceeded", 122)))
    local = (
        OSError(errno.EFBIG, "File too large"),
        RuntimeError(XET.format("File too large", 27)),
        RuntimeError(WRITER),
        OSError(errno.EIO, "Input/output error"),
        OSError(errno.EROFS, "Read-only file system"),
        PermissionError(errno.EACCES, "Permission denied"),
    )
    for e in full:
        err, run = _download_error(e, small)
        assert (err.code, "ran out of room" in err.cause) == ("local-disk", True), (e, err.to_dict())
        assert staging in err.fix and str(weights.room_needed(small)) in err.fix and str(run) not in err.fix
    for e in local:
        err, run = _download_error(e, small)
        assert (err.cls, err.code) == ("ship", "local-file"), (e, err.to_dict())
        assert "a local write failed" in err.cause and "ran out of room" not in err.cause
        assert "free disk space" not in err.fix and staging in err.fix and str(run) not in err.fix
        for word in ("free space", "quota", "permission", "ulimit -f"):
            assert word in err.fix, (word, err.fix)
        short, _ = _download_error(e, huge)  # the same failure with the disk now short of the file's room
        assert (short.code, "ran out of room" in short.cause) == ("local-disk", True), (e, short.to_dict())
    import httpx2

    resp = httpx2.Response(401, request=httpx2.Request("GET", "https://huggingface.co/x"))
    http = HfHubHTTPError("401 Unauthorized", response=resp)
    err, _ = _download_error(http, huge)  # N2: the Hub's, whatever the disk did meanwhile
    assert err.code == "hub-download" and "ran out of room" not in err.cause, err.to_dict()
    err, _ = _download_error(RuntimeError("Task error: Reqwest error: 503"), small)
    assert err.code == "hub-download", err.to_dict()


def test_a_fix_claims_no_bytes_for_a_file_of_unknown_size_and_names_gpuboxs_own_limit(gpubox_home):
    """Round 3, R2-2: with the size unknown (a library caller's None, or 0: the listing gave no number), neither the
    local write fix nor the out-of-room fix says the file needs some number of bytes (it would be the margin alone);
    with the size known, both say what it needs. The file-size limit named is the gpubox process's, which applies
    under gpubox ui and gpubox approve too, not a shell's."""
    margin = str(weights.room_needed(0))
    with weights.staging_run() as run:
        for size in (None, 0):
            for err in (
                weights.write_error("config.json", size, OSError(errno.EIO, "Input/output error")),
                weights.disk_error(run, "config.json", size, OSError(errno.ENOSPC, "No space left")),
            ):
                assert margin not in err.fix and not re.search(r"\d+ bytes", err.fix), (size, err.fix)
        known = weights.room_needed(5000)
        for err in (
            weights.write_error("config.json", 5000, OSError(errno.EIO, "Input/output error")),
            weights.disk_error(run, "config.json", 5000, OSError(errno.ENOSPC, "No space left")),
        ):
            assert f"{known} bytes" in err.fix, err.fix
    fix = weights.write_fix()
    assert "the gpubox process's file-size limit" in fix and "ulimit -f" in fix and "shell" not in fix, fix


def test_a_failure_with_the_disk_now_too_full_for_the_file_is_the_disks(gpubox_home):
    """A failed download whose text names nothing the disk's is still the disk's when the disk now lacks the room the
    file needs (another stager took it meanwhile); with the room there, it isn't."""
    with weights.staging_run() as run:
        free = shutil.disk_usage(run).free
        assert weights.no_room_now(run, free + 10**12)
        assert not weights.no_room_now(run, 1) and not weights.no_room_now(run, None)
    assert not weights.no_room_now(run, 1)  # a directory that's gone: unknown, so not the disk's


def test_a_download_that_runs_out_of_room_has_the_room_refusals_fix(gpubox_home):
    with weights.staging_run() as run:
        e = weights.disk_error(run, "model.safetensors", 4 * 10**9, RuntimeError("IO Error: (os error 28)"))
    need = weights.room_needed(4 * 10**9)
    assert (e.cls, e.code) == ("ship", "local-disk") and "model.safetensors" in e.cause and "os error 28" in e.cause
    assert str(gpubox_home / ".gpubox" / "staging") in e.fix and str(need) in e.fix and str(run) not in e.fix


STAGER = """
import sys, time
from gpubox.ship import weights
with weights.staging_run() as files:
    (files / "model.safetensors").write_bytes(b"x" * 1000)
    print(files.parent, flush=True)  # the run directory
    time.sleep(120)
"""


def _old(p: Path) -> None:
    t = time.time() - 3600
    os.utime(p, (t, t))


HUB_LOCK_FILE = """
import os, sys, time
from gpubox.ship import weights
with weights.staging_run() as files:
    # What fetch_each does with a repo file named `.lock` (select keeps it): hf_hub_download writes it under the
    # download directory's .cache and renames it onto files/.lock; once it is uploaded, fetch_each deletes it
    part = files / ".cache" / "huggingface" / "download" / ".lock.incomplete"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"a repo's own .lock file")
    os.replace(part, files / ".lock")
    (files / ".lock").unlink()
    (files / "model.safetensors").write_bytes(b"x" * 1000)  # the next file, staging on
    print(files.parent, flush=True)  # the run directory
    time.sleep(120)
"""


def test_a_repo_file_named_like_a_lock_never_lets_a_sweep_take_a_live_run(gpubox_home):
    """Round 2, M1, and round 3's layout, with real processes: a Hub repo may hold a file named `.lock` (select keeps
    it), and staging writes it into the live run's files/ and deletes it once uploaded. The run's lock, run-*/.lock,
    is beside files/, where no repo file name lands, so a concurrent sweep (another stager's) never takes it: the
    live run, older than SWEEP_AGE_S, survives with its lock in place."""
    assert (".lock", 9) in weights.select([(".lock", 9), ("config.json", 2), ("model.safetensors", 7)])
    env = {**os.environ, "HOME": str(gpubox_home)}
    live = subprocess.Popen([sys.executable, "-c", HUB_LOCK_FILE], env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert live.stdout is not None
        run = Path(live.stdout.readline().strip())
        staged = run / weights.RUN_FILES / "model.safetensors"
        assert run.parent == state.staging_dir() and staged.is_file() and (run / weights.RUN_LOCK).is_file()
        _old(run)  # its own mtime aged past SWEEP_AGE_S, as a long shard's download leaves it
        assert weights.sweep_staging() == [] and staged.is_file()
        sweeper = subprocess.run(  # another stager's sweep, in its own process
            [sys.executable, "-c", "from gpubox.ship import weights; print(len(weights.sweep_staging()))"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        assert sweeper.stdout.strip() == "0" and run.is_dir() and staged.is_file()
        assert (run / weights.RUN_LOCK).is_file()  # the repo's `.lock` came and went under files/, never here
    finally:
        live.kill()
        live.wait(30)
    _old(run)
    assert weights.sweep_staging() == [run]  # its stager gone: swept


def test_a_run_a_killed_stager_left_is_swept_and_a_live_ones_never_is(gpubox_home):
    """Round 1, staging-1, with real processes: a stager holds an flock on its own run directory for as long as it
    runs. A SIGKILL skips staging_run's `finally`, so its directory stays; the next stage's sweep removes a run whose
    lock is free and that is older than SWEEP_AGE_S, and never a locked one, however old, nor a young one."""
    env = {**os.environ, "HOME": str(gpubox_home)}
    live = subprocess.Popen([sys.executable, "-c", STAGER], env=env, stdout=subprocess.PIPE, text=True)
    killed = subprocess.Popen([sys.executable, "-c", STAGER], env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert live.stdout is not None and killed.stdout is not None
        held, left = Path(live.stdout.readline().strip()), Path(killed.stdout.readline().strip())
        assert held.parent == left.parent == state.staging_dir() and held.is_dir() and left.is_dir()
        killed.kill()  # SIGKILL, by its pid: no finally runs
        killed.wait(30)
        assert left.is_dir()  # the leak the sweep is for
        young = state.staging_dir() / "run-young"
        young.mkdir()
        for p in (held, left):
            _old(p)
        assert weights.sweep_staging() == [left]  # free and old: swept; locked or young: kept
        assert held.is_dir() and young.is_dir() and not left.exists()
        _old(young)
        with weights.staging_run() as mine:  # a stage sweeps first, and never its own directory
            assert mine.is_dir() and not young.exists() and held.is_dir()
    finally:
        for p in (live, killed):
            p.kill()
            p.wait(30)
    _old(held)
    assert weights.sweep_staging() == [held]  # its stager is gone now: its lock is free
    assert list(state.staging_dir().iterdir()) == []


def test_the_room_check_reads_the_staging_disk_itself(gpubox_home):
    where = state.staging_dir()
    free = shutil.disk_usage(where).free
    weights.check_room(where, "config.json", 1)  # a small file fits
    with pytest.raises(GpuboxError) as e:
        weights.check_room(where, "model.safetensors", free + 10**12)
    assert e.value.code == "local-disk" and str(where) in e.value.fix


def test_a_disk_error_while_staging_points_at_the_staging_directory(gpubox_home):
    err = weights.ship_error(OSError(28, "No space left on device"), "download")
    assert (err.cls, err.code) == ("ship", "local-disk")
    assert str(gpubox_home / ".gpubox" / "staging") in err.fix and "TMPDIR" not in err.fix


def test_the_weights_request_carries_each_files_hub_size_and_the_hash_covers_it():
    sizes = (("config.json", 900), ("model.safetensors", 4 * 10**9))
    reqs = render.deploy_requests(shared_inputs(DEP, weights_sizes=sizes))
    q = next(r for r in reqs if r["kind"] == "weights")["request"]
    assert q["Sizes"] == dict(sizes) and list(q["Sizes"]) == q["Files"]
    render.validate(reqs)
    render.lint(reqs)

    def hashed(s):
        r = render.deploy_requests(shared_inputs(DEP, weights_sizes=s))
        from gpubox.config import AppConfig

        app = AppConfig(DEP, "hero", "fastino/gliner2-base-v1", "main", "", TargetName.SAGEMAKER, "us-east-1")
        return build_plan(command="deploy", app=app, revision_sha=SHA, tp=target_plan(requests=r))["plan_hash"]

    assert hashed(sizes) != hashed((("config.json", 900), ("model.safetensors", 5 * 10**9)))


def test_a_size_the_hub_didnt_give_is_checked_as_zero(tmp_path):
    """A listing without a size (s.size None: HubMeta keeps 0) still needs the margin; a library caller with no sizes
    at all (sizes None) checks nothing before the download, whose own disk errors are local-disk."""
    assert weights.size_of(None, "config.json") is None
    assert weights.size_of({}, "config.json") == 0
    assert weights.size_of({"config.json": 900}, "config.json") == 900
    assert weights.size_of({"config.json": "900"}, "config.json") == 0  # not a number gpubox wrote: no size

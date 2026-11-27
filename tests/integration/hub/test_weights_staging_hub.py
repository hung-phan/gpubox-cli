"""T1 (the real Hub): weights staging file by file (2026-10-16). Each selected file is downloaded alone at the pinned sha
into the run's directory under ~/.gpubox/staging (the test's own HOME), checked against its pinned oid, handed over,
and deleted before the next one, so the disk holds one file at a time; a file that can't fit is refused before its
download; the run's directory goes whatever happens. Only a fixture repo's small files are fetched (under 1 MB each,
never its weights). No AWS call: stage() hands each file to S3, which the T2s run."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gpubox import state
from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from gpubox.ship import weights

pytestmark = pytest.mark.network
FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
REPO = "BAAI/bge-small-en-v1.5"  # a fixture repo (tests/fixtures/models.json), read at its pinned sha
SMALL = 1 << 20


def _small_files():
    sha = FIXTURES[REPO]["sha"]
    meta = fetch(REPO, sha)
    sizes, oids = dict(meta.files), dict(meta.oids)
    names = sorted(n for n, _ in weights.select(meta.files) if 0 < sizes[n] <= SMALL)[:4]
    assert len(names) >= 3, names
    return meta.sha, names, {n: oids[n] for n in names}, {n: sizes[n] for n in names}


def _held(run) -> set[str]:
    """The files in the run's directory, the Hub client's own .cache metadata aside (the run's lock is on the
    directory itself: round 2, M1)."""
    return {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file() and ".cache" not in p.parts}


OVER_THE_LIMIT = """
import json, resource, signal, sys
from gpubox.errors import GpuboxError
from gpubox.ship import weights

repo, sha, name, size = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)  # a write past the limit fails (EFBIG) instead of killing the process
resource.setrlimit(resource.RLIMIT_FSIZE, (4 << 20, 4 << 20))
try:
    with weights.staging_run() as run:
        for _ in weights.fetch_each(repo, sha, [name], None, {name: size}, run):
            pass
    print(json.dumps({"code": "staged"}))
except GpuboxError as e:
    print(json.dumps(e.to_dict()))
"""


def test_a_xet_download_over_the_file_size_limit_is_a_local_write_failure_not_the_hub(gpubox_home):
    """Round 1, staging-2, and round 2, M2: hf_xet reports a local write failure as a RuntimeError ("IO Error: ...
    (os error N)", or its writer's error), not an OSError. A real xet-backed file (the fixture's 133 MB weights)
    downloaded in a child process whose files may not pass 4 MB (RLIMIT_FSIZE: the write fails with EFBIG): the room
    check passes, the download fails part way, and with the disk's room still there the error is the neutral local
    write failure (ship/local-file), whose fix names the staging directory, the bytes the file needs and the file-size
    limit; never "ran out of room", and never hub-download's "the Hub may be rate limiting"."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    sha, name = FIXTURES[REPO]["sha"], "model.safetensors"
    meta = get_hf_file_metadata(hf_hub_url(REPO, name, revision=sha))
    assert meta.xet_file_data is not None and meta.size, meta  # the xet path, not plain HTTP
    out = subprocess.run(
        [sys.executable, "-c", OVER_THE_LIMIT, REPO, sha, name, str(meta.size)],
        env={**os.environ, "HOME": str(gpubox_home)},
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert (got["class"], got["code"]) == ("ship", "local-file"), got
    # hf_xet reports it either way (measured): the writer's `(os error 27)` or the reconstruction's XET_WRITER
    assert ("os error 27" in got["cause"] or weights.XET_WRITER in got["cause"]) and name in got["cause"], got
    assert "a local write failed" in got["cause"] and "ran out of room" not in got["cause"], got
    assert str(state.staging_path()) in got["fix"] and str(weights.room_needed(meta.size)) in got["fix"], got
    assert "ulimit -f" in got["fix"], got
    assert "rate limiting" not in got["fix"] and list(state.staging_dir().iterdir()) == []


def test_files_are_staged_one_at_a_time_and_the_run_directory_goes(gpubox_home):
    sha, names, oids, sizes = _small_files()
    seen = []
    with weights.staging_run() as run:
        for name, path in weights.fetch_each(REPO, sha, names, oids, sizes, run):
            assert path == run / name and path.stat().st_size == sizes[name]
            assert weights.verify_file(path, oids[name])
            assert _held(run) == {name}, _held(run)  # the one file, the ones before it deleted already
            seen.append(name)
        assert _held(run) == set()
    assert seen == names and not run.exists() and list(state.staging_dir().iterdir()) == []


def test_a_file_that_cant_fit_is_refused_before_its_download(gpubox_home):
    sha, names, oids, sizes = _small_files()
    huge = {**sizes, names[1]: 10**15}  # a petabyte: no disk has the room
    got = []
    with pytest.raises(GpuboxError) as e, weights.staging_run() as run:
        for name, _path in weights.fetch_each(REPO, sha, names, oids, huge, run):
            got.append(name)
    assert (e.value.cls, e.value.code) == ("ship", "local-disk"), e.value.to_dict()
    assert names[1] in e.value.cause and str(state.staging_dir()) in e.value.fix
    assert str(weights.room_needed(10**15)) in e.value.fix
    assert got == names[:1] and not run.exists()  # the first was staged; the second never downloaded


def test_a_file_whose_bytes_arent_its_pinned_oid_is_refused_and_deleted(gpubox_home):
    sha, names, oids, sizes = _small_files()
    wrong = {**oids, names[0]: "sha256:" + "0" * 64}
    with pytest.raises(GpuboxError) as e, weights.staging_run() as run:
        for _ in weights.fetch_each(REPO, sha, names, wrong, sizes, run):
            pytest.fail("a file that doesn't match its oid is never handed over")
    assert (e.value.cls, e.value.code) == ("ship", "hub-mismatch") and names[0] in e.value.cause
    assert e.value.fix == weights.OID_FIX and "no new manifest" in e.value.fix and not run.exists()


def test_a_file_the_repo_doesnt_have_at_the_sha_is_hub_download(gpubox_home):
    sha = _small_files()[0]
    missing = "no-such-file.json"
    with pytest.raises(GpuboxError) as e, weights.staging_run() as run:
        for _ in weights.fetch_each(REPO, sha, [missing], {missing: "git-blob:" + "0" * 40}, {missing: 1}, run):
            pytest.fail("there is nothing to hand over")
    assert (e.value.cls, e.value.code) == ("ship", "hub-download") and missing in e.value.cause
    assert e.value.fix == "plan again" and not run.exists()


def test_a_sha_the_repo_doesnt_have_is_hub_download_plan_again(gpubox_home):
    """The Hub answers a file's download at a 40-hex sha the repo doesn't have as "entry not found"
    (RemoteEntryNotFoundError, not RevisionNotFoundError, which a branch name it lacks gets), so an unknown pinned sha
    is the same hub-download refusal as a missing file, with "plan again", before anything is handed over (the T2
    run of 2026-10-17: test_t2_ship_paths expected the revision error)."""
    with pytest.raises(GpuboxError) as e, weights.staging_run() as run:
        for _ in weights.fetch_each(REPO, "0" * 40, ["config.json"], None, None, run):
            pytest.fail("there is nothing to hand over")
    assert (e.value.cls, e.value.code, e.value.fix) == ("ship", "hub-download", "plan again"), e.value
    assert e.value.cause == f"{REPO}@000000000000 has no 'config.json'" and not run.exists()

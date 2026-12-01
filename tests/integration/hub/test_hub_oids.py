"""T1 (the real Hub): the hero's model_info carries an LFS sha256 for its weights and a git blob id for its config, and
real downloads at the pinned sha match their oids, both kinds (P6 design 5.4 step 11, G10, R199)."""

from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download

from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from gpubox.ship.weights import check_oids, select, verify_file
from tests.harness.helpers import HERO, SHA

pytestmark = pytest.mark.network
SMALL = 5 * 2**20  # the largest LFS file this test downloads


def test_the_hero_has_oids_and_downloads_match_them(tmp_path):
    meta = fetch(HERO, SHA)
    oids = dict(meta.oids)
    assert {n for n, _ in meta.files} == set(oids)  # every file the Hub lists at the sha has an oid
    assert oids["model.safetensors"].startswith("sha256:")
    small_blob = next(n for n, o in sorted(oids.items()) if o.startswith("git-blob:") and n.endswith(".json"))
    sizes = dict(meta.files)
    small_lfs = min((n for n, o in oids.items() if o.startswith("sha256:")), key=lambda n: sizes[n])
    assert sizes[small_lfs] <= SMALL, small_lfs
    for name in (small_blob, small_lfs):
        path = Path(hf_hub_download(HERO, name, revision=meta.sha, local_dir=tmp_path))
        assert verify_file(path, oids[name]), name
    check_oids(tmp_path, [small_blob, small_lfs], oids, repo=HERO, sha=meta.sha)
    picked = {n for n, _ in select(meta.files)}
    assert picked <= set(oids)  # what a deploy stages is pinned file by file
    (tmp_path / small_blob).write_bytes((tmp_path / small_blob).read_bytes() + b" ")
    with pytest.raises(GpuboxError) as e:
        check_oids(tmp_path, [small_blob], oids, repo=HERO, sha=meta.sha)
    assert e.value.code == "hub-mismatch"

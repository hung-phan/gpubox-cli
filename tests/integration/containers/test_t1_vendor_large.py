"""T1: a realistic GPU own-code deps tree ($0; real PyPI, no Docker needed). GPU_DEPS (a diffusion library and its
non-torch deps) vendored against the Ray CUDA image's freeze by the real uv, in a child process under `ulimit -v` (so
a resolve or install that held the tree in memory would fail here, not on a person's machine), with the test's own
HOME: the child's ~/.gpubox cache and staging are the test's, never the developer's. It measures the tree (bytes,
files, seconds) and records it into docs/spikes/m1b/vendor-sizes.json with GPUBOX_RECORD_RATES=1 (the record switch:
tests/harness/engines_local.recording). It doesn't calibrate deps.WARN_BYTES (500 MB) or vendor.MAX_TREE_FILES (200,000):
two pure-Python wheels come nowhere near either, and the limits stay spec 4.4's opinions, held by the synthetic cases
(the lowered max_bytes pack below, and the check_tree unit test)."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox.errors import GpuboxError
from gpubox.ship import deps
from tests.harness import engines_local
from tests.integration.containers.vendor_child import GPU_DEPS

pytestmark = pytest.mark.network
REPO = Path(__file__).resolve().parents[3]
SIZES = REPO / "docs/spikes/m1b/vendor-sizes.json"
LIMIT_KB = 8_000_000  # the child's ulimit -v
MAX_S = 300
BASH = shutil.which("bash") or "/bin/bash"


def test_a_gpu_apps_deps_vendor_against_the_cuda_freeze_in_bounded_memory(gpubox_home, tmp_path):
    app = tmp_path / "gpu-app"
    app.mkdir()
    cmd = f"ulimit -v {LIMIT_KB}; exec {sys.executable} -m tests.integration.containers.vendor_child {app}"
    t0 = time.monotonic()
    p = subprocess.run(
        [BASH, "-c", cmd],
        env={**os.environ, "HOME": str(gpubox_home)},
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    wall = round(time.monotonic() - t0, 1)
    assert p.returncode == 0, p.stderr[-3000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert "torch==2.10.0" in got["provided"]  # the image's torch: never shipped
    assert not any(s.startswith("torch==") for s in got["shipped"])
    assert set(GPU_DEPS) <= set(got["shipped"])
    assert got["bytes"] > 0 and got["files"] > 0
    assert wall < MAX_S, wall
    assert (app / "gpubox.lock").is_file()
    assert list((gpubox_home / ".gpubox").rglob("*.tar.gz"))  # the artifact is in the test's cache, not the real one
    print(
        f"vendored {len(got['shipped'])} pins: {got['bytes']} bytes, {got['files']} files, {got['seconds']} s"
        f"{'' if engines_local.recording() else ' (not recorded: GPUBOX_RECORD_RATES=1 writes it)'}"
    )
    if engines_local.recording():
        SIZES.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(SIZES.read_text(encoding="utf-8")) if SIZES.exists() else {}
        data["ray-cuda"] = {
            "requirements": list(GPU_DEPS),
            "shipped": got["shipped"],
            "provided": len(got["provided"]),
            "bytes": got["bytes"],
            "files": got["files"],
            "seconds": got["seconds"],
            "ulimit_v_kb": LIMIT_KB,
            "measured": time.strftime("%Y-%m-%d"),
        }
        SIZES.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_a_tree_past_a_lowered_byte_cap_is_refused_deps_too_large(tmp_path):
    tree = tmp_path / "tree"
    (tree / "pkg").mkdir(parents=True)
    for i in range(4):
        (tree / "pkg" / f"blob{i}.bin").write_bytes(os.urandom(256 * 1024))  # random: gzip can't shrink it
    out = tmp_path / "deps.tar.gz"
    with pytest.raises(GpuboxError) as e:
        deps.pack(tree, out, max_bytes=512 * 1024)
    assert e.value.code == "deps-too-large" and "of 4 files packed" in e.value.cause
    assert not out.exists()

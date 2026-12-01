"""The deps tree and its artifact (deployment spec 4.2 steps 4-6, 4.4): installed by the real uv from real local
wheels, packed deterministically to a file (never in memory), cached under the gpubox home."""

import os
import re
import stat
import sys
import tarfile
from pathlib import Path

import pytest

from gpubox.errors import GpuboxError
from gpubox.ship import deps, vendor
from tests.harness.helpers import FREEZE, inp
from tests.harness.wheels import make_wheel, offline_index


def build(tmp_path: Path, text: str, wheels: Path) -> Path:
    lock = vendor.resolve(inp(text), FREEZE, work=tmp_path / "w", index=offline_index(wheels))
    tree = tmp_path / "tree"
    vendor.install(lock, tree, work=tmp_path / "w", index=offline_index(wheels))
    return tree


def test_install_ships_wheels_without_bin_and_packs_the_same_bytes_twice(tmp_path):
    wheels = tmp_path / "wheels"
    make_wheel(
        wheels, "gbx-alpha", "1.0", files={"gbx_alpha/__init__.py": b"V = 1\n", "gbx_alpha/run.sh": b"#!/bin/sh\n"}
    )
    tree = build(tmp_path, "gbx-alpha==1.0\n", wheels)
    assert (tree / "gbx_alpha" / "__init__.py").exists() and not (tree / "bin").exists()
    a = deps.pack(tree, tmp_path / "a.tar.gz")
    b = deps.pack(tree, tmp_path / "b.tar.gz")
    assert a.sha256 == b.sha256 and (tmp_path / "a.tar.gz").read_bytes() == (tmp_path / "b.tar.gz").read_bytes()
    with tarfile.open(tmp_path / "a.tar.gz") as t:
        names = t.getnames()  # a real uv tree: gbx_alpha-1.0.dist-info/ sorts before gbx_alpha/ ("-" < "/")
        assert names == sorted(names) and all(m.mtime == 0 and m.uid == 0 for m in t.getmembers())
        assert any(n.startswith("gbx_alpha-1.0.dist-info/") for n in names) and "gbx_alpha/__init__.py" in names


def test_a_pth_file_in_the_tree_is_refused_by_package(tmp_path):
    wheels = tmp_path / "wheels"
    make_wheel(wheels, "gbx-pth", "1.0", files={"gbx_pth.pth": b"import os\n", "gbx_pth/__init__.py": b""})
    with pytest.raises(GpuboxError) as e:
        build(tmp_path, "gbx-pth\n", wheels)
    assert e.value.code == "deps-pth" and "gbx-pth" in e.value.cause  # spike B: .pth isn't processed on PYTHONPATH


def test_a_symlink_or_special_file_in_the_tree_is_refused(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.py").write_text("x = 1\n")
    (tree / "link.py").symlink_to(tree / "a.py")
    with pytest.raises(GpuboxError) as e:
        deps.pack(tree, tmp_path / "out.tar.gz")
    assert e.value.code == "deps-symlink"


def test_the_size_caps(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "big.bin").write_bytes(os.urandom(64 * 1024))
    with pytest.raises(GpuboxError) as e:
        deps.pack(tree, tmp_path / "out.tar.gz", max_bytes=1024)
    assert e.value.code == "deps-too-large" and "4 GiB" in e.value.fix
    assert not (tmp_path / "out.tar.gz").exists()


def test_the_pack_stops_soon_after_it_passes_the_cap(tmp_path):
    # A tree far bigger than the cap is refused after about the cap's bytes, not after compressing all of it.
    tree = tmp_path / "tree"
    tree.mkdir()
    for n in range(8):
        (tree / f"part{n}.bin").write_bytes(os.urandom(1 << 20))  # random: gzip can't shrink it
    with pytest.raises(GpuboxError) as e:
        deps.pack(tree, tmp_path / "out.tar.gz", max_bytes=1 << 20)
    assert e.value.code == "deps-too-large" and not (tmp_path / "out.tar.gz").exists()
    found = re.search(r"with (\d+) of 8 files packed", e.value.cause)
    assert found
    done = int(found[1])
    assert done <= 3  # gzip's buffers lag by well under 1 MiB, so it stops by the second or third file


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only folder")
def test_a_local_write_failure_while_packing_is_classified(tmp_path):
    tree, ro = tmp_path / "tree", tmp_path / "ro"
    tree.mkdir()
    (tree / "m.py").write_text("x = 1\n")
    ro.mkdir()
    ro.chmod(0o500)
    try:
        with pytest.raises(GpuboxError) as e:
            deps.pack(tree, ro / "out.tar.gz")
    finally:
        ro.chmod(0o700)
    assert (e.value.cls, e.value.code) == ("ship", "local-file")  # weights.ship_error's class for a local write


def test_the_cache_is_private_and_keyed_by_the_lock_this_machine_resolved(tmp_path, gpubox_home):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "m.py").write_text("x = 1\n")
    lock_sha = "ef" * 32
    packed = deps.keep(deps.pack(tree, tmp_path / "out.tar.gz"), lock_sha)
    assert packed.path == deps.cache_path(lock_sha)
    hit = deps.cached(lock_sha)
    assert hit is not None
    assert (hit.sha256, hit.size, hit.path) == (packed.sha256, packed.size, packed.path)
    assert deps.sha256_of(hit.path) == packed.sha256
    assert deps.cached("aa" * 32) is None  # a lock this machine never built from: no hit, whatever gpubox.lock claims
    assert stat.S_IMODE(packed.path.parent.stat().st_mode) == 0o700
    (packed.path.parent / f"{lock_sha}.sha256").write_text("not a digest\n")
    assert deps.cached(lock_sha) is None  # a broken record is a miss (rebuilt), never trusted


def test_a_pth_file_inside_a_package_is_data_and_vendors(tmp_path):
    wheels = tmp_path / "wheels"
    make_wheel(wheels, "gbx-ckpt", "1.0", files={"gbx_ckpt/__init__.py": b"", "gbx_ckpt/weights/m.pth": b"\0\1"})
    tree = build(tmp_path, "gbx-ckpt\n", wheels)
    assert (tree / "gbx_ckpt" / "weights" / "m.pth").exists()


def test_uvs_lock_file_stays_out_and_two_builds_of_one_lock_pack_the_same_bytes(tmp_path):
    wheels = tmp_path / "wheels"
    make_wheel(wheels, "gbx-same", "1.0")
    lock = vendor.resolve(inp("gbx-same==1.0\n"), FREEZE, work=tmp_path / "w", index=offline_index(wheels))
    shas = []
    for n in range(2):
        tree = tmp_path / f"tree{n}"
        vendor.install(lock, tree, work=tmp_path / "w", index=offline_index(wheels))
        shas.append(deps.pack(tree, tmp_path / f"o{n}.tar.gz").sha256)
    assert shas[0] == shas[1]
    with tarfile.open(tmp_path / "o0.tar.gz") as t:
        assert ".lock" not in t.getnames()


def test_a_named_pipe_in_the_tree_is_refused(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    os.mkfifo(tree / "pipe")
    with pytest.raises(GpuboxError) as e:
        deps.pack(tree, tmp_path / "out.tar.gz")
    assert e.value.code == "deps-symlink" and "not a regular file" in e.value.cause


def test_a_cache_entry_that_doesnt_match_the_plan_is_dropped_so_plan_again_rebuilds(tmp_path, gpubox_home):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "m.py").write_text("x = 1\n")
    lock_sha = "ab" * 32
    packed = deps.keep(deps.pack(tree, tmp_path / "out.tar.gz"), lock_sha)
    assert deps.verified(lock_sha, packed.sha256).sha256 == packed.sha256
    with pytest.raises(GpuboxError) as e:
        deps.verified(lock_sha, "00" * 32)
    assert e.value.code == "plan-changed"
    assert deps.cached(lock_sha) is None and not packed.path.exists()  # the next plan rebuilds it
    with pytest.raises(GpuboxError):
        deps.verified(lock_sha, packed.sha256)  # gone altogether: the same refusal, nothing to trust


def test_keep_replaces_an_older_record_before_the_artifact(tmp_path, gpubox_home):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "m.py").write_text("x = 1\n")
    lock_sha = "cd" * 32
    deps.keep(deps.pack(tree, tmp_path / "a.tar.gz"), lock_sha)
    (tree / "m.py").write_text("x = 2\n")
    second = deps.keep(deps.pack(tree, tmp_path / "b.tar.gz"), lock_sha)
    hit = deps.cached(lock_sha)
    assert hit is not None and hit.sha256 == second.sha256 == deps.sha256_of(second.path)


def test_requirements_the_image_already_provides_vendor_nothing(tmp_path, gpubox_home):
    from gpubox.config import CodeConfig
    from gpubox.engines import images

    wheels = tmp_path / "wheels"
    engine = images.engine("ray-cpu")
    pin = next(ln for ln in vendor.engine_freeze(engine).text.splitlines() if ln.startswith("numpy=="))
    name, version = pin.split("==")
    make_wheel(wheels, name, version)
    app = tmp_path / "app"
    app.mkdir()
    (app / "requirements.txt").write_text(pin + "\n")
    assert (
        vendor.vendor(app, CodeConfig(), engine, index=offline_index(wheels)) is None
    )  # no artifact, channel or request
    assert (app / vendor.LOCK_FILE).exists()  # the lock still records the resolution


def test_pack_given_check_trees_listing_packs_the_bytes_its_own_walk_does(tmp_path):
    """vendor walks the tree once (check_tree), and pack takes that listing (`files`): the same artifact either way."""
    wheels = tmp_path / "wheels"
    make_wheel(wheels, "gbx-once", "1.0", files={"gbx_once/__init__.py": b"V = 1\n"})
    tree = build(tmp_path, "gbx-once==1.0\n", wheels)
    listed = vendor.check_tree(tree)
    given = deps.pack(tree, tmp_path / "given.tar.gz", files=listed)
    walked = deps.pack(tree, tmp_path / "walked.tar.gz")
    assert given.sha256 == walked.sha256 and given.files == walked.files == len(listed)


def test_one_lock_packs_the_same_bytes_whichever_python_path_ran_uv(tmp_path, monkeypatch):
    """install drops bin/ (its shebangs name sys.executable: spike A), and with it the RECORD lines that name it, so
    the artifact's sha256 doesn't depend on the path of the interpreter that ran uv (Task 9 fix round 1). The second
    install runs the real uv with the same interpreter reached through a symlink elsewhere."""
    wheels = tmp_path / "wheels"
    make_wheel(
        wheels,
        "gbx-tool",
        "1.0",
        files={
            "gbx_tool/__init__.py": b"def main():\n    return 0\n",
            "gbx_tool-1.0.dist-info/entry_points.txt": b"[console_scripts]\ngbx-tool = gbx_tool:main\n",
        },
    )
    lock = vendor.resolve(inp("gbx-tool==1.0\n"), FREEZE, work=tmp_path / "w", index=offline_index(wheels))
    alt = tmp_path / "another" / "bin" / "python3"
    alt.parent.mkdir(parents=True)
    alt.symlink_to(sys.executable)
    shas = []
    for n, python in enumerate((sys.executable, str(alt))):
        monkeypatch.setattr(sys, "executable", python)
        tree = tmp_path / f"tree{n}"
        vendor.install(lock, tree, work=tmp_path / "w", index=offline_index(wheels))
        assert not (tree / "bin").exists()
        shas.append(deps.pack(tree, tmp_path / f"o{n}.tar.gz").sha256)
    assert shas[0] == shas[1]
    record = (tmp_path / "tree1" / "gbx_tool-1.0.dist-info" / "RECORD").read_text(encoding="utf-8")
    assert "bin/" not in record and "gbx_tool/__init__.py," in record and "gbx_tool-1.0.dist-info/RECORD,," in record


def test_a_record_line_naming_a_file_the_tree_lacks_is_dropped_and_unhashed_lines_stay():
    record = (
        "gbx/__init__.py,sha256=abc,3\nbin/gbx,sha256=def,90\n../../bin/gbx2,sha256=ghi,9\n"
        '"gbx/a,b.txt",sha256=jkl,1\ngbx/__pycache__/x.pyc,,\ngbx-1.0.dist-info/RECORD,,\n'
    )
    present = {"gbx/__init__.py", "gbx/a,b.txt"}.__contains__
    assert vendor.kept_record(record, present) == (
        'gbx/__init__.py,sha256=abc,3\n"gbx/a,b.txt",sha256=jkl,1\n'
        "gbx/__pycache__/x.pyc,,\ngbx-1.0.dist-info/RECORD,,\n"
    )
    assert vendor.kept_record(record, lambda _: True) == record  # nothing missing: the bytes as uv wrote them


def test_a_record_path_counts_as_in_the_tree_only_as_a_regular_file_inside_it(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "link.py").symlink_to(tmp_path / "pkg" / "m.py")
    assert vendor._in_tree(tmp_path, "pkg/m.py")
    for rel in ("pkg/gone.py", "pkg/link.py", "pkg", "../pkg/m.py", "pkg/../../x", str(tmp_path / "pkg" / "m.py")):
        assert not vendor._in_tree(tmp_path, rel), rel

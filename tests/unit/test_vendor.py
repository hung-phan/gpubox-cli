"""Vendoring against the pinned image's freeze (deployment spec 4.2, 4.5), with the real uv on real local wheels,
offline. Review Focus 1 and 4."""

import json
import os
from pathlib import Path

import pytest

from gpubox.config import CodeConfig
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.ship import uvbin, vendor
from tests.harness.helpers import FREEZE, inp
from tests.harness.wheels import make_sdist, make_wheel, offline_index


def pyproject(*deps: str) -> vendor.Input:
    """A pyproject.toml listing `deps` (json.dumps writes a valid TOML basic string: \\n, \\" and \\uXXXX escapes)."""
    doc = '[project]\nname = "x"\ndependencies = [' + ", ".join(json.dumps(d) for d in deps) + "]\n"
    return vendor.Input("pyproject.toml", doc.encode(), "pyproject.toml")


def found(where: Path, code: CodeConfig) -> vendor.Input:
    got = vendor.find_requirements(where, code)
    assert got is not None
    return got


def doc_at(where: Path) -> dict:
    doc = vendor.lock_doc(where)
    assert doc is not None
    return doc


@pytest.fixture(autouse=True)
def no_index_env(monkeypatch):
    """The person's own index settings stay out of these tests; the index tests set theirs."""
    monkeypatch.delenv("UV_DEFAULT_INDEX", raising=False)
    monkeypatch.delenv("UV_INDEX_URL", raising=False)


@pytest.fixture
def index(tmp_path: Path) -> tuple[str, ...]:
    wheels = tmp_path / "wheels"
    make_wheel(wheels, "gbx-alpha", "1.0", requires=("gbx-beta>=1",))
    make_wheel(wheels, "gbx-beta", "1.2")
    make_wheel(wheels, "gbx-pinned", "1.0")
    make_wheel(wheels, "gbx-pinned", "2.0")
    make_wheel(wheels, "gbx-third", "6.0")
    make_wheel(wheels, "gbx-third", "7.0")
    make_wheel(wheels, "gbx-mac", "1.0", tag="cp313-cp313-macosx_14_0_arm64")
    make_sdist(wheels, "gbx-sdist", "1.0")
    return offline_index(wheels)


def test_the_pinned_uv_is_installed():
    assert uvbin.binary() is not None and os.access(str(uvbin.binary()), os.X_OK)


def test_resolve_ships_only_what_the_image_lacks(tmp_path, index):
    lock = vendor.resolve(inp("gbx-alpha==1.0\ngbx-pinned\ngbx-third\n"), FREEZE, work=tmp_path / "w", index=index)
    assert [(p.name, p.version) for p in lock.vendored] == [("gbx-alpha", "1.0"), ("gbx-beta", "1.2")]
    assert "gbx-pinned==2.0" in lock.provided  # the freeze's version, never shipped
    assert "gbx-third==7.0" in lock.provided  # Ray's thirdparty_files would shadow it (spike B)
    assert all("--hash=sha256:" in p.block for p in lock.vendored)


def test_a_pin_against_the_freeze_is_a_conflict(tmp_path, index):
    with pytest.raises(GpuboxError) as e:
        vendor.resolve(inp("gbx-pinned==1.0\n"), FREEZE, work=tmp_path / "w", index=index)
    assert e.value.code == "deps-conflict" and "gbx-pinned" in e.value.cause
    assert e.value.fix == "use the image's version (drop the pin, or pin gbx-pinned==2.0), or bring an image"


def test_a_pin_against_rays_thirdparty_copy_is_a_conflict_not_a_shadowed_wheel(tmp_path, index):
    # Ray's thirdparty_files come first on sys.path (spike B): a shipped gbx-third 6.0 would never run, so the
    # resolution is constrained to Ray's 7.0, and the card's "from the image" line says the version that runs.
    with pytest.raises(GpuboxError) as e:
        vendor.resolve(inp("gbx-third==6.0\n"), FREEZE, work=tmp_path / "w", index=index)
    assert e.value.code == "deps-conflict" and "gbx-third==7.0" in e.value.cause
    assert "gbx-third==7.0" in FREEZE.constraints and FREEZE.pins["gbx-third"] == "7.0"


@pytest.mark.parametrize("pkg", ["gbx-sdist", "gbx-mac"])
def test_a_package_with_no_wheel_for_the_platform_stops_without_building(tmp_path, index, pkg):
    with pytest.raises(GpuboxError) as e:  # Review Focus 1: never a build backend on this machine
        vendor.resolve(inp(f"{pkg}\n"), FREEZE, work=tmp_path / "w", index=index)
    assert e.value.code == "deps-no-wheel" and pkg in e.value.cause
    assert not list((tmp_path / "w").rglob("setup.py"))  # the sdist was never unpacked to build


@pytest.mark.parametrize(
    "line",
    [
        "gbx-alpha @ https://example.com/gbx_alpha-1.0-py3-none-any.whl",
        "git+https://example.com/repo.git",
        "-e .",
        "-r other.txt",
        "-c constraints.txt",
        "--index-url https://example.com/simple",
        "--extra-index-url https://example.com/simple",
        "-f ./wheels",
        "./local-package",
        "/abs/path/pkg.whl",
        "gbx-alpha --hash=sha256:" + "0" * 64,
        "gbx-alpha>=1 --index-url=file:/srv/evil",  # an option after a requirement, on the same line
        "gbx-alpha==1.0 --hash=sha256:" + "0" * 64,
        "gbx-alpha==1.0 -c /etc/hosts",
        "gbx-alpha @ file:///srv/gbx_alpha-1.0-py3-none-any.whl",
        "gbx==${HOME}",  # uv expands ${VAR} in a requirements file
        "gbx-alpha==1.0 \\",  # a continuation joins the next line onto this one
    ],
)
def test_lines_gpubox_cant_vendor_safely_are_refused_by_number(line):
    with pytest.raises(GpuboxError) as e:  # Review Focus 1
        vendor.requirement_lines(inp("gbx-beta\n" + line + "\n"))
    assert e.value.code == "deps-unsupported-line" and "requirements.txt line 2" in e.value.cause


@pytest.mark.parametrize(
    "entry",
    [
        "gbx-alpha==1.0\n-r /etc/passwd",  # a TOML "\n" escape: one string, two uv lines if written raw
        "gbx-alpha; python_version > '3'\n--find-links /x",
        "gbx-alpha==1.0\n--index-url=file:/srv/evil",
        "gbx-alpha[x\n-e .]",
        "gbx-alpha>=1 --index-url=file:/srv/evil",
        "gbx-alpha==1.0\r--extra-index-url https://example.com/simple",
        "gbx-alpha @ https://example.com/gbx_alpha-1.0-py3-none-any.whl",
    ],
)
def test_a_pyproject_entry_hiding_a_second_line_or_an_option_is_refused(entry):
    with pytest.raises(GpuboxError) as e:  # Review Focus 1 and 4: a cloned project's pyproject.toml
        vendor.requirement_lines(pyproject("gbx-beta", entry))
    assert e.value.code == "deps-unsupported-line"
    assert "pyproject.toml [project] dependencies entry 2" in e.value.cause and "\n" not in e.value.cause


def test_what_reaches_uv_is_the_parsed_requirement_never_the_raw_text():
    text = "# a comment\n\ngbx-alpha[fast]>=1.0 ; python_version >= '3.13'  # trailing\ngbx-beta (>=1.0)\t# tabbed\n"
    assert vendor.requirement_lines(inp(text)) == ['gbx-alpha[fast]>=1.0; python_version >= "3.13"', "gbx-beta>=1.0"]


def test_pyproject_dependencies_are_read():
    doc = '[project]\nname = "x"\ndependencies = ["gbx-alpha==1.0", "gbx-beta"]\n'
    assert vendor.requirement_lines(vendor.Input("pyproject.toml", doc.encode(), "pyproject.toml")) == [
        "gbx-alpha==1.0",
        "gbx-beta",
    ]


def test_find_requirements_search_order(tmp_path):
    (tmp_path / "app").mkdir()
    assert vendor.find_requirements(tmp_path, CodeConfig()) is None
    (tmp_path / "app" / "requirements.txt").write_text("gbx-beta\n")
    assert found(tmp_path, CodeConfig()).rel == "app/requirements.txt"
    (tmp_path / "requirements.txt").write_text("gbx-alpha\n")
    assert found(tmp_path, CodeConfig()).rel == "requirements.txt"  # beside gpubox.toml wins
    (tmp_path / "deps.txt").write_text("x\n")
    named = found(tmp_path, CodeConfig(requirements="requirements.txt"))
    assert named.rel == "requirements.txt"


def test_a_hostile_requirements_file_is_a_classified_refusal(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "elsewhere.txt").write_text("gbx-alpha\n")
    (tmp_path / "requirements.txt").symlink_to(tmp_path / "elsewhere.txt")
    with pytest.raises(GpuboxError) as e:  # Review Focus 4: no link followed
        vendor.find_requirements(tmp_path, CodeConfig())
    assert e.value.code == "bundle-symlink"
    (tmp_path / "requirements.txt").unlink()
    (tmp_path / "requirements.txt").write_bytes(b"x" * (2 << 20))
    with pytest.raises(GpuboxError) as e:
        vendor.find_requirements(tmp_path, CodeConfig())
    assert e.value.code == "file-too-large"
    (tmp_path / "requirements.txt").write_bytes(b"gbx-alpha\x00\n")
    with pytest.raises(GpuboxError) as e:
        vendor.requirement_lines(found(tmp_path, CodeConfig()))
    assert e.value.code == "deps-bad-input"
    (tmp_path / "requirements.txt").write_text("".join(f"gbx-p{i}\n" for i in range(10_000)))
    with pytest.raises(GpuboxError) as e:
        vendor.requirement_lines(found(tmp_path, CodeConfig()))
    assert e.value.code == "deps-too-many"


def test_the_lock_is_reused_only_when_its_inputs_match(tmp_path, index):
    i = inp("gbx-alpha==1.0\n")
    lock = vendor.resolve(i, FREEZE, work=tmp_path / "w", index=index)
    vendor.write_lock(tmp_path, lock, "ab" * 32)
    doc = doc_at(tmp_path)
    assert doc["v"] == 1 and doc["input_sha256"] == i.sha256
    entry = doc["engines"][FREEZE.key]
    assert (entry["freeze_digest"], entry["deps_sha256"]) == (FREEZE.digest, "ab" * 32)
    assert vendor.reuse(tmp_path, i, FREEZE) == lock  # what uv really wrote fullmatches vendor.LOCK_BLOCK
    assert vendor.reuse(tmp_path, inp("gbx-alpha==1.0\ngbx-beta\n"), FREEZE) is None


HASH = " \\\n    --hash=sha256:" + "0" * 64


def _tampered(tmp_path, index, change) -> tuple[vendor.Input, Path]:
    """A real lock for gbx-alpha==1.0, then edited by hand as a cloned project's committed gpubox.lock could be: its
    input_sha256 and freeze_sha256 still match (both are easy to recompute), only its entries are hostile."""
    i = inp("gbx-alpha==1.0\n")
    vendor.write_lock(tmp_path, vendor.resolve(i, FREEZE, work=tmp_path / "w", index=index), "ab" * 32)
    doc = doc_at(tmp_path)
    change(doc["engines"][FREEZE.key]["vendored"])
    (tmp_path / vendor.LOCK_FILE).write_text(json.dumps(doc))
    return i, tmp_path


@pytest.mark.parametrize(
    "block",
    [
        "gbx-alpha==1.0" + HASH + "\n--index-url https://example.com/simple",
        "gbx-alpha==1.0" + HASH + "\n--extra-index-url https://example.com/simple",
        "gbx-alpha==1.0" + HASH + "\n-f ./wheels",
        "-r /etc/hosts",
        "gbx-alpha @ https://example.com/gbx_alpha-1.0-py3-none-any.whl" + HASH,
        "gbx-alpha==1.0",  # no hash: uv would install it unchecked
        "gbx-alpha==2.0" + HASH,  # not the entry's own version
    ],
)
def test_a_hostile_lock_is_resolved_again(tmp_path, index, block):
    # Review Focus 1: install() hands each block to uv -r, so a reused lock may hold nothing requirement_lines refuses
    i, where = _tampered(tmp_path, index, lambda v: v[0].update(block=block))
    assert vendor.reuse(where, i, FREEZE) is None


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "gbx-pinned", "version": "1.0", "block": "gbx-pinned==1.0" + HASH},  # overrides the image's own pin
        {"name": "gbx-third", "version": "7.0", "block": "gbx-third==7.0" + HASH},  # shadows Ray's thirdparty_files
        {"name": 1, "version": "1.0", "block": "x==1.0" + HASH},  # wrong types
        "gbx-beta==1.2",
    ],
)
def test_a_lock_entry_that_shadows_the_image_or_has_the_wrong_shape_is_resolved_again(tmp_path, index, entry):
    i, where = _tampered(tmp_path, index, lambda v: v.append(entry))
    assert vendor.reuse(where, i, FREEZE) is None


@pytest.mark.parametrize(
    "field,value", [("python", "3.12"), ("platform", "aarch64-manylinux_2_34"), ("index", "https://mirror.example.com")]
)
def test_a_lock_resolved_for_another_python_platform_or_index_is_resolved_again(tmp_path, index, field, value):
    # The freeze's text (and so freeze_sha256) can stay the same while engines.lock.json's python or platform moves,
    # and the index comes from the environment: each is part of what the wheels were resolved for.
    i = inp("gbx-alpha==1.0\n")
    vendor.write_lock(tmp_path, vendor.resolve(i, FREEZE, work=tmp_path / "w", index=index), "ab" * 32)
    doc = doc_at(tmp_path)
    doc["engines"][FREEZE.key][field] = value
    (tmp_path / vendor.LOCK_FILE).write_text(json.dumps(doc))
    assert vendor.reuse(tmp_path, i, FREEZE) is None


def test_the_lock_records_the_index_uv_was_given_without_its_credentials(tmp_path, index, monkeypatch):
    # Review Focus 1: an index the environment names (a hostile README's UV_INDEX_URL=... gpubox plan) is on the record
    # (and the card's deps line, Task 6), and a lock from one index is never reused under another.
    i = inp("gbx-alpha==1.0\n")
    lock = vendor.resolve(i, FREEZE, work=tmp_path / "w", index=index)
    assert lock.source == vendor.PYPI and vendor.index_url(os.environ) is None
    vendor.write_lock(tmp_path, lock, "ab" * 32)
    assert doc_at(tmp_path)["engines"][FREEZE.key]["index"] == vendor.PYPI
    monkeypatch.setenv("UV_INDEX_URL", "https://user:s3cret@mirror.example.com:8443/simple/")
    assert vendor.index_url(os.environ) == "https://user:s3cret@mirror.example.com:8443/simple/"  # uv gets it whole
    assert vendor.index_source(os.environ) == "https://mirror.example.com:8443"  # the record: no user, key or path
    assert vendor.reuse(tmp_path, i, FREEZE) is None
    monkeypatch.setenv("UV_DEFAULT_INDEX", "https://pypi.org/simple")  # UV_DEFAULT_INDEX wins, and is PyPI
    assert vendor.index_source(os.environ) == vendor.PYPI and vendor.reuse(tmp_path, i, FREEZE) == lock
    assert vendor._env()["UV_DEFAULT_INDEX"] == "https://pypi.org/simple" and "UV_INDEX_URL" not in vendor._env()


@pytest.mark.parametrize(
    "text", ["<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> theirs\n", '{"v": 99, "engines": {}}\n', "[]\n", ""]
)
def test_a_broken_lock_already_there_is_rebuilt(tmp_path, index, text):
    # A committed gpubox.lock left with merge-conflict markers, or written by another gpubox: rebuilt, not file-exists.
    (tmp_path / vendor.LOCK_FILE).write_text(text)
    assert vendor.lock_doc(tmp_path) is None
    i = inp("gbx-alpha==1.0\n")
    lock = vendor.resolve(i, FREEZE, work=tmp_path / "w", index=index)
    vendor.write_lock(tmp_path, lock, "ab" * 32)
    assert doc_at(tmp_path)["v"] == vendor.LOCK_V and vendor.reuse(tmp_path, i, FREEZE) == lock


@pytest.mark.parametrize("engines", [None, [], "x"])
def test_a_lock_whose_engines_is_not_a_table_is_rebuilt(tmp_path, index, engines):
    """Final review supply.1: a hand-edited lock of this version and input whose `engines` isn't a table is rebuilt
    by write_lock, never a TypeError."""
    i = inp("gbx-alpha==1.0\n")
    doc = {"v": vendor.LOCK_V, "input_sha256": i.sha256, "engines": engines}
    (tmp_path / vendor.LOCK_FILE).write_text(json.dumps(doc))
    assert vendor.reuse(tmp_path, i, FREEZE) is None
    lock = vendor.resolve(i, FREEZE, work=tmp_path / "w", index=index)
    vendor.write_lock(tmp_path, lock, "ab" * 32)
    assert vendor.reuse(tmp_path, i, FREEZE) == lock


def test_a_linked_lock_is_refused_never_followed_or_replaced(tmp_path, index):
    (tmp_path / "elsewhere.json").write_text("{}\n")
    (tmp_path / vendor.LOCK_FILE).symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(GpuboxError) as e:  # Review Focus 4
        doc_at(tmp_path)
    assert e.value.code == "bundle-symlink"
    lock = vendor.resolve(inp("gbx-alpha==1.0\n"), FREEZE, work=tmp_path / "w", index=index)
    with pytest.raises(GpuboxError) as e:
        vendor.write_lock(tmp_path, lock, "ab" * 32)
    assert e.value.code == "bundle-symlink" and (tmp_path / "elsewhere.json").read_text() == "{}\n"


def test_a_lock_of_500_pins_with_many_wheels_each_is_read_back(tmp_path):
    # gpubox's own lock may pass safe_read's 1 MiB SMALL_CAP: LOCK_CAP reads it back, so it is reused, not rebuilt.
    i = inp("".join(f"gbx-p{n}==1.0\n" for n in range(500)))
    pins = tuple(vendor.Pin(f"gbx-p{n:03}", "1.0", f"gbx-p{n:03}==1.0" + HASH * 40) for n in range(500))  # name order
    lock = vendor.Lock(
        i.rel, i.sha256, FREEZE.key, FREEZE.digest, FREEZE.sha256, FREEZE.python, FREEZE.platform, pins, (), vendor.PYPI
    )
    vendor.write_lock(tmp_path, lock, "ab" * 32)
    assert (1 << 20) < (tmp_path / vendor.LOCK_FILE).stat().st_size < vendor.LOCK_CAP
    assert vendor.reuse(tmp_path, i, FREEZE) == lock
    (tmp_path / vendor.LOCK_FILE).write_bytes(b" " * (vendor.LOCK_CAP + 1))
    assert vendor.lock_doc(tmp_path) is None  # over the cap: rebuilt (write_lock replaces it), never read


def test_uv_past_its_time_limit_or_not_runnable_is_a_classified_refusal(tmp_path):
    with pytest.raises(GpuboxError) as e:  # the real uv, given a limit no run can meet
        vendor.run_uv(["--version"], cwd=tmp_path, timeout=1e-6)
    assert e.value.code == "deps-resolve" and "time limit" in e.value.cause
    (tmp_path / "not-uv").write_text("not a program\n")  # no exec bit: execve refuses it, even for root
    with pytest.raises(GpuboxError) as e:
        vendor.run_uv(["--version"], cwd=tmp_path, uv=tmp_path / "not-uv")
    assert e.value.code == "deps-uv-missing"
    # final review supply.0: gpubox isn't on PyPI, so the fix is doctor's reinstall from the clone, never pip's
    from gpubox import doctor

    assert uvbin.UV_FIX in e.value.fix and doctor.UV_FIX == uvbin.UV_FIX and "pip install" not in e.value.fix


def test_a_full_disk_while_uv_runs_is_the_disks_refusal_not_the_requirements():
    said = "error: Failed to write to the cache\n  Caused by: No space left on device (os error 28)\n"  # uv's form
    e = vendor.classify(said, FREEZE)
    assert (e.cls, e.code) == ("ship", "local-disk")


def test_the_real_freeze_of_each_ray_image_parses():
    for key in ("ray-cpu", "ray-cuda"):
        f = vendor.engine_freeze(images.engine(key))
        assert f.python == "3.13" and f.platform == "x86_64-manylinux_2_34"
        assert f.pins["numpy"] == "2.5.3" and f.pins["torch"] == "2.10.0"
        assert f.pins["psutil"] == "7.2.2" and f.pins["colorama"] == "0.4.6"  # Ray's thirdparty_files (spike B)
        assert "psutil==7.2.2" in f.constraints.splitlines()


def test_the_same_input_resolved_twice_writes_the_same_lock_bytes(tmp_path, index):
    i = inp("gbx-alpha==1.0\ngbx-pinned\n")
    a = vendor.resolve(i, FREEZE, work=tmp_path / "w1", index=index)
    b = vendor.resolve(i, FREEZE, work=tmp_path / "w2", index=index)
    assert a == b and a.sha256 == b.sha256
    for name, lock in (("a", a), ("b", b)):
        (tmp_path / name).mkdir()
        vendor.write_lock(tmp_path / name, lock, "ab" * 32)
    assert (tmp_path / "a" / vendor.LOCK_FILE).read_bytes() == (tmp_path / "b" / vendor.LOCK_FILE).read_bytes()
    other = vendor.resolve(inp("gbx-beta\n"), FREEZE, work=tmp_path / "w3", index=index)
    assert other.sha256 != a.sha256


def test_the_order_pins_and_provided_come_in_does_not_change_the_lock_bytes(tmp_path):
    i = inp("gbx-a\ngbx-b\n")
    pins = (vendor.Pin("gbx-a", "1.0", "gbx-a==1.0" + HASH), vendor.Pin("gbx-b", "2.0", "gbx-b==2.0" + HASH))
    provided = ("gbx-x==1.0", "gbx-y==2.0")
    bytes_of = []
    for n, (p, q) in enumerate(((pins, provided), (pins[::-1], provided[::-1]))):
        lock = vendor.Lock(
            i.rel, i.sha256, FREEZE.key, FREEZE.digest, FREEZE.sha256, FREEZE.python, FREEZE.platform, p, q, vendor.PYPI
        )
        (tmp_path / str(n)).mkdir()
        vendor.write_lock(tmp_path / str(n), lock, "ab" * 32)
        bytes_of.append((tmp_path / str(n) / vendor.LOCK_FILE).read_bytes())
    assert bytes_of[0] == bytes_of[1]


def test_a_lock_over_the_read_cap_is_refused_and_nothing_is_written(tmp_path):
    i = inp("gbx-big\n")
    pins = tuple(vendor.Pin(f"gbx-p{n}", "1.0", f"gbx-p{n}==1.0" + HASH * 400) for n in range(400))
    lock = vendor.Lock(
        i.rel, i.sha256, FREEZE.key, FREEZE.digest, FREEZE.sha256, FREEZE.python, FREEZE.platform, pins, (), vendor.PYPI
    )
    with pytest.raises(GpuboxError) as e:
        vendor.write_lock(tmp_path, lock, "ab" * 32)
    assert e.value.code == "deps-too-many" and "over gpubox's" in e.value.cause
    assert not (tmp_path / vendor.LOCK_FILE).exists()


def test_a_lock_that_cant_be_created_in_a_read_only_directory_is_the_filesystems_refusal(tmp_path):
    i = inp("gbx-alpha==1.0\n")
    lock = vendor.Lock(
        i.rel, i.sha256, FREEZE.key, FREEZE.digest, FREEZE.sha256, FREEZE.python, FREEZE.platform, (), (), vendor.PYPI
    )
    where = tmp_path / "app"
    where.mkdir()
    where.chmod(0o500)
    try:
        with pytest.raises(GpuboxError) as e:
            vendor.write_lock(where, lock, "ab" * 32)
    finally:
        where.chmod(0o700)
    assert e.value.code != "file-exists" and e.value.cause and e.value.fix
    assert not (where / vendor.LOCK_FILE).exists()


def test_a_named_requirements_file_that_is_missing_is_a_refusal(tmp_path):
    with pytest.raises(GpuboxError) as e:
        vendor.find_requirements(tmp_path, CodeConfig(requirements="nope.txt"))
    assert e.value.code == "missing" and "nope.txt" in e.value.cause


def test_requirement_input_that_is_not_text_or_not_a_requirement_list_is_refused():
    for data, kind in (
        (b"\xff\xfe", "requirements.txt"),
        (b"[project\n", "pyproject.toml"),
        (b'[project]\ndependencies = "x"\n', "pyproject.toml"),
        (b"[project]\ndependencies = [1]\n", "pyproject.toml"),
    ):
        with pytest.raises(GpuboxError) as e:
            vendor.requirement_lines(vendor.Input("x", data, kind))
        assert e.value.code == "deps-bad-input", data


def test_an_engine_with_no_freeze_has_nothing_to_vendor_against():
    with pytest.raises(GpuboxError) as e:
        vendor.engine_freeze(images.engine("tei-cpu"))
    assert e.value.code == "deps-no-freeze"


def test_an_index_with_a_bad_port_is_recorded_without_it():
    assert (
        vendor.index_source({"UV_INDEX_URL": "https://mirror.example.com:notaport/simple"})
        == "https://mirror.example.com"
    )


def test_uv_failures_are_classified():
    assert (
        vendor.classify("error: error sending request for url (https://pypi.org/simple/x/)", FREEZE).code
        == "deps-index"
    )
    assert vendor.classify("error: something unforeseen", FREEZE).code == "deps-resolve"


def test_a_lock_line_gpubox_cant_check_is_refused():
    with pytest.raises(GpuboxError) as e:
        vendor.split_lock(
            "gbx-alpha==1.0 \\\n    --hash=sha256:" + "0" * 64 + "\n--index-url https://example.com\n", FREEZE
        )
    assert e.value.code == "deps-resolve"


def test_requirements_whose_markers_all_fail_on_the_image_vendor_nothing(tmp_path, index):
    """uv writes an empty lock when every line's marker fails on the image's platform: nothing to ship, never a lock
    line gpubox can't check."""
    lock = vendor.resolve(inp('gbx-alpha==1.0; sys_platform == "win32"\n'), FREEZE, work=tmp_path / "w", index=index)
    assert (lock.vendored, lock.provided) == ((), ())


def test_a_lock_entry_with_a_version_that_is_not_pep440_is_resolved_again(tmp_path, index):
    block = "gbx-alpha==not-a-version" + HASH
    i, where = _tampered(tmp_path, index, lambda v: v[0].update(version="not-a-version", block=block))
    assert vendor.reuse(where, i, FREEZE) is None


@pytest.mark.parametrize("field,value", [("freeze_sha256", "0" * 64), ("vendored", "x"), ("provided", ["Not A Pin"])])
def test_a_lock_with_a_changed_freeze_or_malformed_lists_is_resolved_again(tmp_path, index, field, value):
    i = inp("gbx-alpha==1.0\n")
    vendor.write_lock(tmp_path, vendor.resolve(i, FREEZE, work=tmp_path / "w", index=index), "ab" * 32)
    doc = doc_at(tmp_path)
    doc["engines"][FREEZE.key][field] = value
    (tmp_path / vendor.LOCK_FILE).write_text(json.dumps(doc))
    assert vendor.reuse(tmp_path, i, FREEZE) is None


def test_a_tree_past_the_file_cap_is_refused_before_packing(tmp_path):
    from gpubox.ship.vendor import check_tree

    tree = tmp_path / "tree"
    (tree / "pkg").mkdir(parents=True)
    for i in range(5):
        (tree / "pkg" / f"m{i}.py").write_text("x = 1\n", encoding="utf-8")
    assert len(check_tree(tree, max_files=5)) == 5  # at the cap: kept, sorted (deps.files)
    with pytest.raises(GpuboxError) as e:
        check_tree(tree, max_files=4)
    assert e.value.code == "deps-too-large" and "5 files" in e.value.cause and "4" in e.value.cause


def test_a_tree_that_cant_be_read_is_the_local_files_refusal_never_an_internal_error(tmp_path):
    """check_tree's walk, as pack's own was before it: an OSError is ship_error's classified refusal."""
    from gpubox.ship.vendor import check_tree

    with pytest.raises(GpuboxError) as e:
        check_tree(tmp_path / "gone")
    assert (e.value.cls, e.value.code) == ("ship", "local-file") and "pack the vendored deps" in e.value.cause


def test_a_local_version_label_is_resolved_as_its_public_version_and_stays_provided():
    """Skill check 2026-11-08: torch==2.11.0+cu130 is on no index, so accelerate (which needs torch) didn't resolve."""
    import dataclasses

    fz = dataclasses.replace(
        FREEZE, text="torch==2.11.0+cu130\ngbx-pinned==2.0\n# torch==1+x\n", thirdparty=("gbx-third==5.0+abc",)
    )
    assert fz.constraints == "torch==2.11.0\ngbx-pinned==2.0\n# torch==1\ngbx-third==5.0\n"
    assert fz.pins == {"torch": "2.11.0", "gbx-pinned": "2.0", "gbx-third": "5.0"}
    shipped, provided = vendor.split_lock("torch==2.11.0 \\\n    --hash=sha256:" + "0" * 64 + "\n", fz)
    assert (shipped, provided) == ((), ("torch==2.11.0",))

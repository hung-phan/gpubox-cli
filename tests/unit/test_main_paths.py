"""Error paths of the bundle, the playground file and gpubox.toml that no other suite reaches (the 95% floor): each
refusal is a classified GpuboxError with the code the CLI maps to an exit class."""

import errno
import hashlib
import inspect
import os
import threading
import time
from pathlib import Path

import boto3
import pytest
import tomllib

from gpubox import capped, config, safe_read
from gpubox.errors import GpuboxError
from gpubox.ship import bundle
from gpubox.templates import playground
from tests.harness.helpers import DEEP_JSON_RAISES

GOOD = {"v": 1, "deployment": "hero-0a1b2c", "target": "sagemaker", "model": "", "template": "blank"}


def _toml(path: Path, doc: dict) -> Path:
    lines = []
    tables = {k: v for k, v in doc.items() if isinstance(v, dict)}
    for k, v in doc.items():
        if k in tables:
            continue
        lines.append(f"{k} = {_value(v)}")
    for name, table in tables.items():
        lines.append(f"[{name}]")
        lines.extend(f"{k} = {_value(v)}" for k, v in table.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tomllib.loads(path.read_text(encoding="utf-8"))  # the test's own input is valid TOML
    return path


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k} = {_value(x)}" for k, x in v.items()) + "}"
    return str(v)


def _refused(path: Path) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        config.load_app(path)
    assert e.value.code == "bad-config"
    return e.value


# --- bundle ---------------------------------------------------------------------------------------------------------


def test_an_app_dir_with_no_files_is_no_app(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    (app / "__pycache__").mkdir()  # only build junk: collect() leaves nothing
    (app / "__pycache__" / "x.pyc").write_bytes(b"\0")
    with pytest.raises(GpuboxError) as e:
        bundle.build(app)
    assert e.value.code == "no-app" and "holds no files" in e.value.cause


def incompressible(n: int) -> bytes:
    """n bytes gzip can't shrink, the same every run (sha256 blocks: no secret pattern can match them)."""
    return b"".join(hashlib.sha256(i.to_bytes(4, "big")).digest() for i in range(-(-n // 32)))[:n]


def test_a_bundle_over_the_packed_cap_is_refused_before_any_upload(tmp_path):
    """The packed cap (MAX_BYTES, 50 MiB) can only be checked once app/ is packed, so it is tested with the cap
    lowered through build's max_bytes, whose default is MAX_BYTES: 4 KiB that pack to more than 1 KiB. No test reads,
    scans or packs megabytes for it (the human's rule; the merge-2 review's nit d). The raw cap, checked from each
    file's size before any read, is the sparse test below."""
    app = tmp_path / "app"
    app.mkdir()
    (app / "data.dat").write_bytes(incompressible(4096))
    with pytest.raises(GpuboxError) as e:
        bundle.build(app, max_bytes=1024)
    assert (e.value.code, "(the cap is 1024)" in e.value.cause) == ("bundle-too-large", True), e.value.cause
    assert inspect.signature(bundle.build).parameters["max_bytes"].default == bundle.MAX_BYTES == 50 * 2**20
    assert bundle.build(app).files == ("data.dat",)  # the same app, under the real cap


def test_an_app_with_more_files_than_the_cap_is_refused(tmp_path):
    """Task 17 review M-7: the bundle's file count is capped (MAX_FILES): every file is listed on the consent card,
    hashed in the bundle request and printed by gpubox approve, so a project can't fill them with empty files. Tested at
    the real cap + 1 (empty files: nothing to read or pack), and at the cap itself."""
    app = tmp_path / "app"
    app.mkdir()
    for i in range(bundle.MAX_FILES):
        (app / f"f{i:05d}.py").touch()
    assert len(bundle.build(app).files) == bundle.MAX_FILES == 2000
    (app / "one-more.py").touch()
    with pytest.raises(GpuboxError) as e:
        bundle.build(app)
    assert e.value.code == "bundle-too-large" and "more than 2000 files" in e.value.cause, e.value.cause
    assert "keep data" in e.value.fix


def test_an_app_with_more_folders_than_the_cap_is_refused(tmp_path):
    """Task 17 re-review N3-4: the walk opens and lists every folder it includes, on every render of the app, so a
    project could fill app/ with empty folders that add no file and no name to the plan. The folders the walk enters are
    capped at MAX_FILES as well (a cap of their own: the file cap's words stay true). 2000 empty folders build; at
    the 2001st the walk stops before opening it."""
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.py").touch()
    for i in range(bundle.MAX_FILES):
        (app / f"d{i:05d}").mkdir()
    assert bundle.build(app).files == ("main.py",)
    (app / "one-more").mkdir()
    with pytest.raises(GpuboxError) as e:
        bundle.build(app)
    assert e.value.code == "bundle-too-large" and "more than 2000 folders" in e.value.cause, e.value.cause
    assert "keep data" in e.value.fix


def test_a_path_over_1024_bytes_is_refused_and_one_of_1024_builds(tmp_path):
    """Task 17 re-review N2-1: every name goes into the pending record (twice: Files and FileSha256) that each poll
    of the consent page parses, so a path past MAX_PATH_BYTES (1024 bytes of UTF-8) stops the bundle. Five folders of
    204 characters and their four slashes are 1024 bytes; one more character is 1025."""
    assert bundle.MAX_PATH_BYTES == 1024
    for n, builds in ((204, True), (205, False)):
        app = tmp_path / str(n) / "app"
        deep = app.joinpath(*["a" * 204] * 4)
        deep.mkdir(parents=True)
        (deep / ("b" * n)).touch()
        if builds:
            assert len(bundle.build(app).files[0].encode()) == 1024
            continue
        with pytest.raises(GpuboxError) as e:
            bundle.build(app)
        assert e.value.code == "bundle-too-large" and "a path of 1025 bytes (the cap is 1024)" in e.value.cause


def test_names_over_256_kib_in_all_are_refused_excluded_ones_counted(tmp_path):
    """Task 17 re-review N2-1: all the bundle's paths together, the ones the excludes skip included (they go into
    the plan's excluded list), stop at MAX_NAMES_BYTES (256 KiB). 1024 empty files of 256-byte paths are exactly that
    and build; one more byte of name, a file's or a skipped one's, is refused. Small on disk: empty files only."""
    assert bundle.MAX_NAMES_BYTES == 256 * 1024
    app = tmp_path / "app"
    (app / "d").mkdir(parents=True)
    for i in range(1024):
        (app / "d" / f"{i:04d}".ljust(254, "x")).touch()  # "d/" + 254: 256 bytes each
    assert len(bundle.build(app).files) == 1024
    for extra in ("e", "f.pyc"):  # a file of one byte of name; a skipped one of five
        (app / extra).touch()
        with pytest.raises(GpuboxError) as e:
            bundle.build(app)
        assert e.value.code == "bundle-too-large" and "more than 262144 bytes of file names" in e.value.cause
        (app / extra).unlink()


def test_the_excluded_list_is_capped_and_says_how_many_more():
    """Task 17 re-review N-2: what the default excludes left out (`id_rsa*`, `.env*`, `*.pem`, ...) goes by path into the
    plan and the pending record, and a project can name as many as it likes. Each path is cut past NAME_SHOWN characters
    (start + end + length), and the list stops at EXCLUDED_MAX characters (paths and patterns), then one entry says
    how many more aren't shown. Tested with the cap lowered (its default is EXCLUDED_MAX, 1 MiB) and one over it."""
    from pathlib import PurePosixPath

    from gpubox.escape import NAME_SHOWN

    skipped = [(PurePosixPath(f"id_rsa{i}"), False) for i in range(3)]  # "app/id_rsa0" (11) + "id_rsa*" (7): 18 each
    assert bundle.excluded_from(skipped, max_chars=54) == [
        {"path": f"app/id_rsa{i}", "pattern": "id_rsa*"} for i in range(3)
    ]
    assert bundle.excluded_from(skipped, max_chars=53) == [
        {"path": "app/id_rsa0", "pattern": "id_rsa*"},
        {"path": "app/id_rsa1", "pattern": "id_rsa*"},
        {"path": "(1 more not shown)", "pattern": ""},
    ]
    assert inspect.signature(bundle.excluded_from).parameters["max_chars"].default == bundle.EXCLUDED_MAX == 2**20
    long = PurePosixPath("id_rsa" + "x" * (NAME_SHOWN - 3))  # "app/" + 258 characters: cut
    (entry,) = bundle.excluded_from([(long, False)])
    assert entry["path"] == f"app/id_rsa{'x' * 117}...{'x' * 127} ({NAME_SHOWN + 7} characters)", entry


def test_an_app_tree_over_the_raw_cap_is_refused_before_any_read(tmp_path):
    """Main-sec review I2: the bundle refuses app/ past safe_read.TREE_CAP from a file's lstat size, before it opens
    the file (safe_read.read_tree's walk; main's bundle.collect sums the sizes first). The big file here is sparse (no
    data blocks) and unreadable (mode 000), so any open of it would fail with permission denied: the cap's refusal
    shows none was tried. A small tree builds."""
    app = tmp_path / "app"
    app.mkdir()
    (app / "deployment.py").write_text("x = 1\n", encoding="utf-8")
    big = app / "weights.bin"
    with big.open("wb") as fh:
        fh.truncate(safe_read.TREE_CAP + 1)
    assert big.stat().st_blocks == 0 and big.stat().st_size == safe_read.TREE_CAP + 1
    big.chmod(0o000)
    try:
        with pytest.raises(GpuboxError) as e:
            bundle.build(app)
    finally:
        big.chmod(0o600)
    assert (e.value.code, str(safe_read.TREE_CAP) in e.value.cause) == ("bundle-too-large", True), e.value.cause
    big.unlink()
    assert bundle.build(app).files == ("deployment.py",)


def test_an_upload_that_cannot_reach_s3_is_a_ship_error(tmp_path):
    """A real boto3 client with no credentials (offline_tier clears them): botocore raises before any request, a
    BotoCoreError, which upload turns into class `ship`."""
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.py").write_text("print('hi')\n", encoding="utf-8")
    b = bundle.build(app)
    s3 = boto3.Session(region_name="us-east-1").client("s3")
    with pytest.raises(GpuboxError) as e:
        bundle.upload(s3, "gpubox-123456789012-us-east-1", b)
    assert e.value.cls == "ship"
    assert e.value.code in {"no-credentials", "s3-unreachable"}


# --- playground.json ------------------------------------------------------------------------------------------------


def test_a_playground_file_that_is_not_json_is_bad_config(tmp_path):
    (tmp_path / "playground.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(GpuboxError) as e:
        playground.read_playground(tmp_path)
    assert e.value.code == "bad-config" and "not valid JSON" in e.value.cause


def test_a_playground_file_that_is_not_an_object_is_bad_config(tmp_path):
    (tmp_path / "playground.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(GpuboxError) as e:
        playground.read_playground(tmp_path)
    assert e.value.code == "bad-config" and "not a JSON object" in e.value.cause


def test_a_playground_doc_that_breaks_the_schema_is_refused():
    from tests.harness.helpers import gliner2_view

    doc = gliner2_view()
    doc["route"] = "predict"  # not a path
    with pytest.raises(ValueError, match=r"^playground\.json: "):
        playground.validate_playground(doc)
    assert playground.read_playground(None) is None


def _over_the_cap(path: Path) -> Path:
    """A file one byte over the small cap whose first byte isn't UTF-8: read and parsed, it could only fail as not
    UTF-8, so a size refusal shows it was never read or parsed."""
    path.write_bytes(b"\xff" + b" " * safe_read.SMALL_CAP)
    assert path.stat().st_size == safe_read.SMALL_CAP + 1
    return path


def test_a_playground_file_over_the_small_cap_is_refused_unread(tmp_path):
    """Main's own (P6 reads it through safe_read's small cap): the project brings playground.json, so one byte over
    the 1 MiB cap is file-too-large, from its size alone."""
    _over_the_cap(tmp_path / "playground.json")
    with pytest.raises(GpuboxError) as e:
        playground.read_playground(tmp_path)
    assert (e.value.cls, e.value.code) == ("preflight", "file-too-large") and str(safe_read.SMALL_CAP) in e.value.cause


@pytest.mark.skipif(not DEEP_JSON_RAISES, reason="this build parses 100k levels: no RecursionError to report")
def test_a_playground_file_nested_past_what_json_reads_is_bad_config(tmp_path):
    """Main's own: nesting alone (100,000 levels, 200 KB, well under the cap) is a bad-config naming the file, never
    an internal error, through the view's reader and the defaults every plan reads."""
    from gpubox.invoke.defaults import for_app

    (tmp_path / "playground.json").write_bytes(b'{"v": 1, "examples": ' + b"[" * 100_000 + b"]" * 100_000 + b"}")
    for read in (playground.read_playground, for_app):
        with pytest.raises(GpuboxError) as e:
            read(tmp_path)
        assert (e.value.code, "nests deeper" in e.value.cause) == ("bad-config", True), e.value.cause


def _release(fifo: Path) -> None:
    """End a read blocked on `fifo`: open it for writing (a reader waits, so this opens at once) and close it."""
    for _ in range(50):
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            return
        except OSError as e:
            if e.errno != errno.ENXIO:  # pragma: no cover  only ENXIO (no reader yet) is expected
                raise
            time.sleep(0.1)


def _within_a_second(call, fifo: Path) -> dict:
    """call() in a thread, which must end within 1 s. One that blocks on the FIFO is released (_release), so the test
    fails instead of hanging."""
    box: dict = {}

    def run() -> None:
        try:
            box["value"] = call()
        except Exception as e:  # the test reads it
            box["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(1)
    blocked = t.is_alive()
    if blocked:
        _release(fifo)
        t.join(10)
    assert not blocked, f"{call} blocked on {fifo}"
    return box


@pytest.mark.parametrize("name", ["playground.json", "gpubox.toml"])
@pytest.mark.parametrize("kind", ["fifo", "link-to-fifo"])
def test_a_project_file_that_is_a_fifo_or_a_link_is_refused_at_once(tmp_path, name, kind):
    """Main-sec review I1: the project brings gpubox.toml and playground.json, and a FIFO, or a link to one (or to
    /dev/tty), would block a read: safe_read opens no-follow and non-blocking, and refuses anything but a regular
    file, naming the file (P6's codes: not-regular-file and bundle-symlink, where main's capped read says
    bad-config). The view's reader, gpubox.toml's loader and both kinds of defaults read each within 1 s; a lenient
    read (gpubox invoke, the page) goes on without gpubox.toml and says why."""
    from gpubox.invoke.defaults import for_app

    refused = {"fifo": "not-regular-file", "link-to-fifo": "bundle-symlink"}[kind]

    d, fifo = tmp_path / "app", tmp_path / "fifo"
    d.mkdir()
    os.mkfifo(fifo)
    if kind == "fifo":
        fifo = d / name
        os.mkfifo(fifo)
    else:
        (d / name).symlink_to(fifo)
    reader = (lambda: playground.read_playground(d)) if name == "playground.json" else lambda: config.load_app(d / name)
    for call in (reader, lambda: for_app(d)):
        err = _within_a_second(call, fifo).get("error")
        assert isinstance(err, GpuboxError) and err.code == refused and name in err.cause, err
    lenient = _within_a_second(lambda: for_app(d, lenient=True), fifo)
    if name == "playground.json":  # the view is read strictly either way
        assert lenient["error"].code == refused, lenient
    else:
        assert name in (lenient["value"].warning or ""), lenient


def test_a_project_file_that_is_a_folder_or_unreadable_is_bad_config(tmp_path):
    """Main-sec review nit (a): the read classifies what an open can hit, so a folder named gpubox.toml, or one the
    person can't read, is a classified refusal naming it, never an internal error (P6's safe_read codes,
    not-regular-file and permission-denied, where main's capped read says bad-config)."""
    folder = tmp_path / "folder"
    (folder / "gpubox.toml").mkdir(parents=True)
    shut = tmp_path / "shut" / "gpubox.toml"
    shut.parent.mkdir()
    shut.write_text("v = 1\n", encoding="utf-8")
    shut.chmod(0o000)
    try:
        for path, code in ((folder / "gpubox.toml", "not-regular-file"), (shut, "permission-denied")):
            with pytest.raises(GpuboxError) as e:
                config.load_app(path)
            assert e.value.code == code and "gpubox.toml" in e.value.cause, e.value
    finally:
        shut.chmod(0o600)


@pytest.mark.parametrize("kind", ["fifo", "folder", "unreadable", "not-utf8", "over-the-cap"])
def test_config_toml_is_read_capped_and_never_waited_on(tmp_path, kind):
    """Main's capped config read (capped.read_small), kept in the merge for config.toml, which has no trusted root
    for safe_read: a FIFO (refused at once, within 1 s), a folder or a file gpubox can't open is bad-config naming
    it; one that isn't UTF-8 is bad-config too, never an internal error; one over the small cap is file-too-large
    from its size alone (sparse, and not UTF-8 from its first byte, so nothing could parse it)."""
    path, fifo = tmp_path / "config.toml", tmp_path / "fifo"
    if kind == "fifo":
        os.mkfifo(fifo)
        path = fifo
    elif kind == "folder":
        path.mkdir()
    elif kind == "unreadable":
        path.write_text("[aws]\n", encoding="utf-8")
        path.chmod(0o000)
    elif kind == "not-utf8":
        path.write_bytes(b'[aws]\nregion = "\xff"\n')
    else:  # sparse past a first byte that isn't UTF-8: a read could only fail as not UTF-8, never parse
        with path.open("wb") as fh:
            fh.write(b"\xff")
            fh.truncate(capped.SMALL_CAP + 1)
    try:
        err = _within_a_second(lambda: config.UserConfig.load(path), fifo).get("error")
    finally:
        if kind == "unreadable":
            path.chmod(0o600)
    want = "file-too-large" if kind == "over-the-cap" else "bad-config"
    assert isinstance(err, GpuboxError) and err.code == want and path.name in err.cause, err
    if kind == "not-utf8":
        assert "is not UTF-8 text" in err.cause


@pytest.mark.parametrize("target", ["file", "fifo", "folder", "over-the-cap"])
def test_a_linked_config_toml_is_followed_to_a_regular_file_only(gpubox_home, target):
    """The merge-2 carry: ~/.gpubox/config.toml is the person's own file, which no project can plant, so a
    link there (a dotfiles repo's) is followed. What it points at must still be a regular file under the small cap,
    opened without waiting: a link to a FIFO is refused within 1 s, and to a folder at once, as not a regular file
    (bad-config naming config.toml); one to a file over the cap is file-too-large from its size alone (sparse, and not
    UTF-8 from its first byte, so nothing could parse it)."""
    dotfiles = gpubox_home / "dotfiles"
    dotfiles.mkdir()
    real, fifo = dotfiles / "gpubox.toml", dotfiles / "fifo"
    if target == "file":
        real.write_text('[aws]\nregion = "eu-west-1"\n', encoding="utf-8")
    elif target == "fifo":
        os.mkfifo(fifo)
        real = fifo
    elif target == "folder":
        real.mkdir()
    else:
        with real.open("wb") as fh:
            fh.write(b"\xff")
            fh.truncate(capped.SMALL_CAP + 1)
    link = gpubox_home / ".gpubox" / "config.toml"
    link.parent.mkdir()
    link.symlink_to(real)
    got = _within_a_second(config.UserConfig.load, fifo)
    if target == "file":
        assert got.get("value") == config.UserConfig(aws=config.AwsConfig(region="eu-west-1")), got
        return
    err = got.get("error")
    want = ("file-too-large", "over the") if target == "over-the-cap" else ("bad-config", "isn't a regular file")
    assert isinstance(err, GpuboxError) and (err.code, want[1] in err.cause) == (want[0], True), err
    assert "config.toml" in err.cause


def test_a_gpubox_toml_that_is_not_utf8_is_bad_config(tmp_path):
    """A project's gpubox.toml that isn't UTF-8 text is bad-config (P6's cause), never an internal error."""
    (tmp_path / "gpubox.toml").write_bytes(b"v = \xff\n")
    assert "is not UTF-8 text" in _refused(tmp_path / "gpubox.toml").cause


def test_a_bad_config_cause_shows_its_path_escaped(tmp_path):
    """Main-sec review nit (b): a cause names the file's path through escape.shown, as P6's do, so a folder the
    project named with a control character reaches no sink raw."""
    d = tmp_path / "x\x1b[2Jy"
    d.mkdir()
    for path, read in ((d / "gpubox.toml", config.load_app), (d / "playground.json", None)):
        path.write_text("{not valid", encoding="utf-8")
        with pytest.raises(GpuboxError) as e:
            read(path) if read else playground.read_playground(d)
        assert "\x1b" not in e.value.cause and "\\u{001B}" in e.value.cause, e.value.cause


# --- gpubox.toml ----------------------------------------------------------------------------------------------------


def test_a_missing_required_key_is_named(tmp_path):
    doc = dict(GOOD)
    doc.pop("target")
    assert "missing `target`" in _refused(_toml(tmp_path / "gpubox.toml", doc)).cause


def test_a_key_of_the_wrong_type_is_named(tmp_path):
    assert "`target` must be" in _refused(_toml(tmp_path / "gpubox.toml", {**GOOD, "target": 7})).cause


def test_an_unknown_target_is_refused(tmp_path):
    assert "`target` must be one of" in _refused(_toml(tmp_path / "gpubox.toml", {**GOOD, "target": "ec2"})).cause


def test_instance_type_only_applies_to_sagemaker(tmp_path):
    doc = {**GOOD, "target": "eks", "instance_type": "ml.c6i.xlarge", "eks": {"context": "c", "namespace": "n"}}
    assert "applies only to target sagemaker" in _refused(_toml(tmp_path / "gpubox.toml", doc)).cause


def test_eks_node_selector_must_map_strings(tmp_path):
    doc = {**GOOD, "target": "eks", "eks": {"context": "c", "namespace": "n", "node_selector": {"a": 1}}}
    assert "node_selector" in _refused(_toml(tmp_path / "gpubox.toml", doc)).cause


def test_eks_tolerations_must_be_tables(tmp_path):
    doc = {**GOOD, "target": "eks", "eks": {"context": "c", "namespace": "n", "tolerations": ["x"]}}
    assert "tolerations" in _refused(_toml(tmp_path / "gpubox.toml", doc)).cause


def test_user_config_sections_must_be_tables(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('aws = "eu-west-1"\n', encoding="utf-8")
    with pytest.raises(GpuboxError) as e:
        config.UserConfig.load(path)
    assert e.value.code == "bad-config" and "must be tables" in e.value.cause


def test_a_gpubox_toml_over_the_small_cap_is_refused_unread(tmp_path):
    """Main's own (P6 reads it through safe_read's small cap): the project brings gpubox.toml, so one byte over the
    1 MiB cap is file-too-large, from its size alone, before any TOML parse."""
    with pytest.raises(GpuboxError) as e:
        config.load_app(_over_the_cap(tmp_path / "gpubox.toml"))
    assert (e.value.cls, e.value.code) == ("preflight", "file-too-large") and str(safe_read.SMALL_CAP) in e.value.cause


def test_read_small_refuses_a_link_unless_the_caller_follows_it(tmp_path):
    """read_small never follows a link by default: a project's file read through it (invoke/output.py's) can't be
    pointed at the person's file. Only config.toml's read asks to follow (follow=True), and reads the link's regular
    target."""
    real, link = tmp_path / "real.json", tmp_path / "link.json"
    real.write_text('{"a": 1}', encoding="utf-8")
    link.symlink_to(real)
    assert capped.read_small(real) == b'{"a": 1}'
    with pytest.raises(GpuboxError) as e:
        capped.read_small(link)
    assert e.value.code == "bad-config" and "link.json" in e.value.cause, e.value
    assert capped.read_small(link, follow=True) == b'{"a": 1}'

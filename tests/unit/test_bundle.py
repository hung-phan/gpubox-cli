import io
import os
import tarfile
from pathlib import Path, PurePosixPath

import pytest

from gpubox.errors import GpuboxError
from gpubox.ship.bundle import SECRET_PATTERNS, SECRET_SHAPES, build, included
from gpubox.templates.render import render_app
from tests.harness.helpers import GLINER2_FIXTURE

pytestmark = pytest.mark.usefixtures("gpubox_home")  # a test HOME, so no build here can reach the real ~/.gpubox

REPO = Path(__file__).resolve().parents[2]
PROVEN = REPO / "tests/spike/apps/gliner2"


def _app(tmp_path) -> Path:
    render_app(tmp_path)  # the generic skeleton, as `gpubox init` writes it for every model
    return tmp_path / "app"


def test_the_gliner2_fixture_keeps_the_proven_config_and_its_pin_on_the_runtime():
    """The app the hero tests deploy as own code keeps M0 (a)'s config byte for byte and its one package pin, now in
    requirements.txt beside gpubox.toml (vendored at plan), and serves through the contract runtime."""
    assert (GLINER2_FIXTURE / "config.yaml").read_text() == (PROVEN / "config.yaml").read_text()
    assert (GLINER2_FIXTURE / "requirements.txt").read_text().strip() == "gliner2[local]==2.1.0"
    assert "Runtime.from_app(" in (GLINER2_FIXTURE / "deployment.py").read_text()


def test_bundle_is_deterministic_and_has_config_at_the_root(tmp_path):
    app = _app(tmp_path)
    a = build(app)
    os.utime(app / "deployment.py", (1, 1))
    b = build(app)
    assert a.sha256 == b.sha256 and a.data == b.data and len(a.sha256) == 64
    assert a.key == f"bundles/{a.sha256}.tar.gz"
    with tarfile.open(fileobj=io.BytesIO(a.data), mode="r:gz") as tar:
        names = tar.getnames()
        own = [n for n in names if not n.startswith("gpubox_serve/")]
        assert own == ["config.yaml", "deployment.py"]
        assert "gpubox_serve/ingress.py" in names  # the contract runtime the skeleton runs on (Task 15)
        assert {m.mtime for m in tar.getmembers()} == {0}


def test_extra_files_join_the_bundle_and_override_the_disk(tmp_path):
    """plan's contract.json (Task 15): built into the bundle from the contract plan showed, never from a file on
    disk, at the same place in the same bytes each time, and scanned like the others."""
    (tmp_path / "deployment.py").write_text("x = 1\n")
    (tmp_path / "contract.json").write_text("stale\n")
    a = build(tmp_path, extra={"contract.json": b'{"v": 1}\n'})
    b = build(tmp_path, extra={"contract.json": b'{"v": 1}\n'})
    assert a.sha256 == b.sha256 and a.files == ("deployment.py", "contract.json")
    assert build(tmp_path, extra={"contract.json": b'{"v": 2}\n'}).sha256 != a.sha256
    with tarfile.open(fileobj=io.BytesIO(a.data), mode="r:gz") as tar:
        member = tar.getmember("contract.json")
        assert (member.mode, member.mtime) == (0o644, 0)
        held = tar.extractfile(member)
        assert held is not None and held.read() == b'{"v": 1}\n'  # the plan's bytes, not the stale file's
    with pytest.raises(GpuboxError) as e:
        build(tmp_path, extra={"contract.json": b'{"k": "hf_' + b"a" * 34 + b'"}'})
    assert e.value.code == "secret-scan" and "contract.json" in e.value.cause


def test_default_excludes_leave_the_hash_alone(tmp_path):
    app = _app(tmp_path)
    before = build(app).sha256
    (app / ".env").write_text("SECRET=x\n")
    (app / "id_rsa").write_text("x\n")
    (app / ".aws").mkdir()
    (app / ".aws" / "config").write_text("[default]\n")
    (app / "__pycache__").mkdir()
    (app / "__pycache__" / "deployment.cpython-313.pyc").write_bytes(b"\0")
    after = build(app)
    assert after.sha256 == before and ".env" not in after.files


def test_a_changed_file_changes_the_hash(tmp_path):
    app = _app(tmp_path)
    before = build(app).sha256
    (app / "deployment.py").write_text((app / "deployment.py").read_text() + "\n# edit\n")
    assert build(app).sha256 != before


def test_each_file_carries_its_own_sha256_for_the_consent_diff(tmp_path):
    """Task 17 (design 5.5, the code against what's deployed): the bundle names each file's sha256, in its own
    order; an edit changes that file's only. The bytes are what they were (the tarball holds no hash)."""
    import hashlib

    app = _app(tmp_path)
    a = build(app)
    assert [p for p, _ in a.file_sha256] == list(a.files)
    assert dict(a.file_sha256)["deployment.py"] == hashlib.sha256((app / "deployment.py").read_bytes()).hexdigest()
    (app / "deployment.py").write_text((app / "deployment.py").read_text() + "\n# edit\n")
    b = build(app)
    changed = {p for p, h in b.file_sha256 if dict(a.file_sha256)[p] != h}
    assert changed == {"deployment.py"}


def test_secret_in_code_stops_the_plan(tmp_path):
    app = _app(tmp_path)
    (app / "settings.py").write_text('HF = "hf_' + "a" * 34 + '"\n')
    with pytest.raises(GpuboxError) as e:
        build(app)
    assert (e.value.code, e.value.exit_code) == ("secret-scan", 10) and "settings.py" in e.value.cause


def test_symlinks_and_missing_apps_stop_the_plan(tmp_path):
    app = _app(tmp_path)
    (app / "link.py").symlink_to(app / "deployment.py")
    with pytest.raises(GpuboxError) as e:
        build(app)
    assert e.value.code == "bundle-symlink"
    with pytest.raises(GpuboxError) as e:
        build(tmp_path / "nothing")
    assert e.value.code == "no-app"


def test_every_excluded_path_is_listed_with_its_pattern(tmp_path):
    """Minor 10, progress.md:485: code named like a key or credential file (id_utils.py, credentials_helper.py) is
    bundled now; real key and credential files are still left out, and the plan names each with its pattern."""
    app = _app(tmp_path)
    (app / "id_utils.py").write_text("def new_id(): ...\n")
    (app / "code").mkdir()
    (app / "code" / "credentials_helper.py").write_text("x = 1\n")
    (app / "id_rsa").write_text("not a key, but named like one\n")
    (app / "code" / ".git-credentials").write_text("https://user:pw@example.invalid\n")
    (app / ".env.local").write_text("A=1\n")
    (app / "__pycache__").mkdir()
    (app / "__pycache__" / "a.pyc").write_bytes(b"\0")
    (app / "__pycache__" / "b.pyc").write_bytes(b"\0")
    (app / ".aws").mkdir()
    (app / ".aws" / "config").write_text("[default]\n")
    got = build(app)
    assert {(x["path"], x["pattern"]) for x in got.excluded} == {
        ("app/id_rsa", "id_rsa*"),
        ("app/code/.git-credentials", "*credentials"),
        ("app/.env.local", ".env*"),
        ("app/.aws/", ".aws"),  # an excluded directory is listed once, not file by file
    }  # build junk (__pycache__, *.pyc, .git, .venv, node_modules) is expected and never listed: no noise in every plan
    assert "id_utils.py" in got.files and "code/credentials_helper.py" in got.files
    assert build(_app(tmp_path / "clean")).excluded == ()


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("id_utils.py", True),  # progress.md:485: `id_*` dropped ordinary modules
        ("idents.py", True),
        ("credentials_helper.py", True),  # code that handles credentials is code
        ("credentials.py", True),  # a credential-file name that is Python code stays code
        ("my_credentials.py", True),
        ("id_rsa", False),
        ("id_rsa.pub", False),
        ("id_ed25519", False),
        ("id_ecdsa", False),
        ("id_dsa", False),
        ("credentials", False),  # ~/.aws/credentials copied into app/
        ("aws_credentials", False),  # main's `*credentials*` left these out; the narrower set must too
        (".git-credentials", False),  # https://user:token@host lines the secret scan can't all see
        ("my-credentials", False),
        ("credentials.txt", False),
        ("credentials.toml", False),
        ("credentials.env", False),
        ("gcp-credentials.json", False),
        ("credentials.ini", False),
        (".netrc", False),  # pip, twine and npm tokens in plain text
        (".pypirc", False),
        (".npmrc", False),
        ("service-account-prod.json", False),  # Google's key files
        ("client_secret_1234.apps.json", False),
        (".env", False),
        (".env.local", False),
        ("server.pem", False),
        ("tls.key", False),
    ],
)
def test_the_excludes_match_key_and_credential_files_not_code(name, kept):
    assert included(PurePosixPath(name), is_dir=False) is kept


@pytest.mark.parametrize(
    "secret",
    [
        b"sk-" + b"a" * 40,
        b"ghp_" + b"A" * 36,
        b"github_pat_" + b"A" * 30,
        b"xoxb-" + b"1" * 20,
        b"xoxp-" + b"1" * 20,
        b"-----BEGIN OPENSSH PRIVATE KEY-----",
        b"-----BEGIN RSA PRIVATE KEY-----",
        b"hf_" + b"a" * 34,
        b"hf_oauth_" + b"a" * 34,  # R6: a browser `hf auth login` token's shape
        b"AKIA" + b"A" * 16,
    ],
)
def test_the_secret_scan_knows_the_common_token_shapes(secret):
    assert any(p.search(b"x = '" + secret + b"'") for p in SECRET_PATTERNS)


def test_the_secret_scan_leaves_ordinary_words_alone():
    for text in (b"task = 'sk-learn'", b"skeleton", b"BEGIN = 1", b"xox"):
        assert not any(p.search(text) for p in SECRET_PATTERNS), text


def test_the_bundle_scan_and_the_env_lint_read_one_list_of_token_shapes():
    from gpubox.targets.sagemaker.render import SECRET_VALUE

    assert [p.pattern for p in SECRET_PATTERNS] == [s.encode() for s in SECRET_SHAPES]
    assert SECRET_VALUE.pattern == "|".join(SECRET_SHAPES)

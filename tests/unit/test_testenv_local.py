"""Where tests/harness/testenv.py finds the integration tests' local things, with real git in temp repos and real temp files.

- The lock files live in one git-ignored folder, `.integration/`, at the root of the main checkout (human, 2026-10-13:
  "it is better to have local config in the repo, we can ignore it by default and don't commit it"). Every git
  worktree of the repo resolves to that same folder, so its locks serialise the real-AWS tests across worktrees.
- Your AWS profiles are found the way the AWS SDK finds them (human, 2026-10-13: "it is better to let user control AWS
  profile and account, region"): GPUBOX_AWS_CONFIG_FILE, else AWS_CONFIG_FILE, else ~/.aws of the real home; a
  relative path is from the main checkout. A profile `.env` names that isn't there skips the AWS suite, saying how to
  fix it."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tests.harness import testenv

REPO = Path(__file__).resolve().parents[2]


def _git(cwd: Path, *args: str) -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}  # no signing or hooks from this machine
    ident = ("-c", "user.name=gpubox test", "-c", "user.email=test@example.invalid", "-c", "init.defaultBranch=main")
    subprocess.run([git, *ident, "-C", str(cwd), *args], check=True, capture_output=True, env=env, timeout=60)


AWS_FILES = (
    "GPUBOX_AWS_CONFIG_FILE",
    "AWS_CONFIG_FILE",
    "GPUBOX_AWS_SHARED_CREDENTIALS_FILE",
    "AWS_SHARED_CREDENTIALS_FILE",
)


@pytest.fixture
def no_override(monkeypatch):
    monkeypatch.delenv("GPUBOX_TEST_LOCAL", raising=False)  # tests/conftest.py may load it from .env


@pytest.fixture
def no_aws_files(monkeypatch):
    """None of the AWS file settings (.env's, the shell's, or the offline guard's empty ones): each test sets its own."""
    for var in AWS_FILES:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def checkout(tmp_path, monkeypatch, no_override) -> tuple[Path, Path]:
    """A real main checkout with one commit, and a linked worktree under its .worktrees/."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))  # never find a repo above the temp dir
    main = tmp_path / "repo"
    main.mkdir()
    _git(main, "init", "-q")
    _git(main, "commit", "-q", "--allow-empty", "-m", "init")
    _git(main, "worktree", "add", "-q", "-b", "side", str(main / ".worktrees" / "side"))
    return main, main / ".worktrees" / "side"


def test_the_main_checkout_resolves_to_its_own_integration_folder(checkout):
    main, _ = checkout
    assert testenv.local_dir(main) == main / ".integration"


def test_every_worktree_resolves_to_the_main_checkouts_folder(checkout, tmp_path):
    main, side = checkout
    elsewhere = tmp_path / "elsewhere"
    _git(main, "worktree", "add", "-q", "-b", "other", str(elsewhere))
    assert testenv.local_dir(side) == main / ".integration"
    assert testenv.local_dir(elsewhere) == main / ".integration"  # a worktree outside the main checkout too


def test_outside_git_it_is_the_checkout_root(tmp_path, monkeypatch, no_override):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    plain = tmp_path / "plain"
    plain.mkdir()
    assert testenv.local_dir(plain) == plain / ".integration"


def test_gpubox_test_local_wins(checkout, tmp_path, monkeypatch):
    main, side = checkout
    monkeypatch.setenv("GPUBOX_TEST_LOCAL", str(tmp_path / "mine"))
    assert testenv.local_dir(main) == testenv.local_dir(side) == tmp_path / "mine"
    monkeypatch.setenv("GPUBOX_TEST_LOCAL", "<placeholder>")  # .env.example's placeholder counts as unset
    assert testenv.local_dir(side) == main / ".integration"


def test_a_git_hooks_environment_does_not_redirect_it(checkout, monkeypatch):
    """A pre-commit hook runs with GIT_DIR set to the committing checkout's git dir; the folder is still the one above
    the repo's common dir."""
    main, side = checkout
    monkeypatch.setenv("GIT_DIR", str(REPO / ".git"))
    assert testenv.local_dir(side) == main / ".integration"


def test_this_checkout_resolves_to_the_main_checkout(no_override):
    """From the main checkout or any worktree of it, the folder sits beside the main checkout's `.git` directory (a
    worktree has a `.git` file instead)."""
    if not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    local = testenv.local_dir()
    assert local.name == ".integration" and (local.parent / ".git").is_dir()


def test_an_offline_test_sees_no_aws_files():
    """tests/conftest.py offline_tier: botocore's and .env's AWS file settings, and the copies any harness module
    resolved at import, all point at a path that doesn't exist, so no unit test finds a real profile."""
    nothing = Path(os.environ["AWS_CONFIG_FILE"])
    assert not nothing.exists() and testenv.aws_config() == testenv.aws_credentials_file() == nothing
    loaded = [
        sys.modules[m] for m in ("tests.spike.sm", "tests.integration.aws.t2", "tests.reaper.reap") if m in sys.modules
    ]
    assert all(m.AWS_CONFIG == m.AWS_CREDENTIALS == nothing for m in loaded)


def test_gpubox_aws_file_settings_win_then_the_standard_aws_ones(tmp_path, monkeypatch, no_aws_files):
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "standard-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "standard-credentials"))
    assert testenv.aws_config() == tmp_path / "standard-config"
    assert testenv.aws_credentials_file() == tmp_path / "standard-credentials"
    monkeypatch.setenv("GPUBOX_AWS_CONFIG_FILE", str(tmp_path / "our-config"))
    monkeypatch.setenv("GPUBOX_AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "our-credentials"))
    assert testenv.aws_config() == tmp_path / "our-config"
    assert testenv.aws_credentials_file() == tmp_path / "our-credentials"
    monkeypatch.setenv("GPUBOX_AWS_CONFIG_FILE", "<your AWS config>")  # a placeholder counts as unset
    assert testenv.aws_config() == tmp_path / "standard-config"


def test_a_relative_aws_file_is_taken_from_the_main_checkout(checkout, tmp_path, monkeypatch, no_aws_files):
    """From the main checkout or any worktree: `.integration/aws-config` is the main checkout's (.env.example's
    example), the standard variables too. Outside git, it's the checkout itself."""
    main, side = checkout
    monkeypatch.setenv("GPUBOX_AWS_CONFIG_FILE", ".integration/aws-config")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "aws/credentials")
    for repo in (main, side):
        assert testenv.aws_config(repo) == main / ".integration" / "aws-config"
        assert testenv.aws_credentials_file(repo) == main / "aws" / "credentials"
    plain = tmp_path / "plain"
    plain.mkdir()
    assert testenv.aws_config(plain) == plain / ".integration" / "aws-config"


def test_the_default_is_the_real_homes_aws_files_read_at_import(tmp_path, gpubox_home, no_aws_files):
    """With no setting, the files are ~/.aws/config and ~/.aws/credentials of the home the process had when it imported
    tests/harness/testenv.py: a fixture that moves HOME later doesn't move them. A child with its own HOME gets that one's."""
    assert Path.home() == gpubox_home != testenv.REAL_HOME
    assert testenv.aws_config() == testenv.REAL_HOME / ".aws" / "config"
    assert testenv.aws_credentials_file() == testenv.REAL_HOME / ".aws" / "credentials"
    someone = tmp_path / "someone"
    someone.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in AWS_FILES} | {"HOME": str(someone)}
    code = "from tests.harness import testenv; print(testenv.aws_config()); print(testenv.aws_credentials_file())"
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True, timeout=60
    )
    assert r.stdout.splitlines() == [str(someone / ".aws" / "config"), str(someone / ".aws" / "credentials")]


@pytest.fixture
def aws_files(tmp_path, monkeypatch, no_aws_files) -> tuple[Path, Path]:
    """Real AWS files in a temp dir, named by .env's settings: `admin` and `default` in the config, `keys-only` in the
    credentials only (where a profile made with access keys can live). The account and role are set too."""
    config, credentials = tmp_path / "aws-config", tmp_path / "aws-credentials"
    config.write_text("[default]\nregion = us-east-1\n\n[profile admin]\nregion = us-east-1\n", encoding="utf-8")
    credentials.write_text("[keys-only]\nregion = us-east-1\n", encoding="utf-8")
    monkeypatch.setenv("GPUBOX_AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("GPUBOX_AWS_SHARED_CREDENTIALS_FILE", str(credentials))
    monkeypatch.setenv("GPUBOX_AWS_ACCOUNT", "the-test-account")
    monkeypatch.setenv("GPUBOX_AWS_ADMIN_ROLE", "the-admin-role")
    for var in ("GPUBOX_AWS_PROFILE", "GPUBOX_AWS_RO_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    return config, credentials


def _no_profile(name: str, config: Path) -> str:
    return (
        f"profile '{name}' isn't in {config}; create it (any method, e.g. `aws configure sso`) or set "
        "GPUBOX_AWS_CONFIG_FILE in .env"
    )


def test_a_profile_that_isnt_in_your_aws_files_skips_the_aws_suite_saying_how_to_fix_it(aws_files, monkeypatch):
    config, credentials = aws_files
    assert testenv.missing(testenv.T2_NEEDS) == "set GPUBOX_AWS_PROFILE in .env (see .env.example)"
    for name in ("admin", "default", "keys-only"):  # the config's, and the credentials file's
        monkeypatch.setenv("GPUBOX_AWS_PROFILE", name)
        assert testenv.missing(testenv.T2_NEEDS) is None, name
    monkeypatch.setenv("GPUBOX_AWS_PROFILE", "nope")
    assert testenv.missing(testenv.T2_NEEDS) == _no_profile("nope", config)
    other = config.with_name("other-config")
    other.write_text("[profile nope]\n", encoding="utf-8")
    assert testenv.missing(testenv.T2_NEEDS, other, credentials) is None  # the files a caller passes win
    absent = config.with_name("absent")
    monkeypatch.setenv("GPUBOX_AWS_CONFIG_FILE", str(absent))  # no such file: no profiles in it
    monkeypatch.setenv("GPUBOX_AWS_PROFILE", "admin")
    assert testenv.missing(testenv.T2_NEEDS) == _no_profile("admin", absent)


def test_the_read_only_profile_is_optional_and_checked_when_set(aws_files, monkeypatch):
    """T2 runs without it (its one read-only test skips with the reason); the spikes need it."""
    config, _ = aws_files
    monkeypatch.setenv("GPUBOX_AWS_PROFILE", "admin")
    ro = ("GPUBOX_AWS_RO_PROFILE",)
    assert testenv.missing(testenv.T2_NEEDS) is None
    assert (
        testenv.missing(ro)
        == testenv.missing(testenv.SPIKE_NEEDS)
        == ("set GPUBOX_AWS_RO_PROFILE in .env (see .env.example)")
    )
    monkeypatch.setenv("GPUBOX_AWS_RO_PROFILE", "read-only")
    assert testenv.missing(ro) == testenv.missing(testenv.SPIKE_NEEDS) == _no_profile("read-only", config)
    config.write_text(config.read_text(encoding="utf-8") + "\n[profile read-only]\n", encoding="utf-8")
    assert testenv.missing(ro) is None and testenv.missing(testenv.SPIKE_NEEDS) is None


def test_an_aws_config_that_does_not_parse_is_a_skip_reason_naming_it(aws_files, monkeypatch):
    config, _ = aws_files
    config.write_text("[profile admin\nregion = us-east-1\n", encoding="utf-8")  # an unclosed section header
    monkeypatch.setenv("GPUBOX_AWS_PROFILE", "admin")
    reason = testenv.missing(testenv.T2_NEEDS)
    assert reason is not None and str(config) in reason and reason.endswith("or set GPUBOX_AWS_CONFIG_FILE in .env")


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def test_the_locks_folder_is_made_on_demand_private(tmp_path, monkeypatch, no_override):
    local = tmp_path / "local"
    monkeypatch.setenv("GPUBOX_TEST_LOCAL", str(local))
    assert not local.exists()
    locks = testenv.locks_dir()
    assert locks == local / "locks" and locks.is_dir()
    assert (_mode(local), _mode(locks)) == (0o700, 0o700)
    locks.chmod(0o755)
    assert testenv.locks_dir() == locks and _mode(locks) == 0o700  # an existing one is made private again


def test_the_folder_is_git_ignored():
    git = shutil.which("git")
    if git is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    for rel in (".integration/aws-config", ".integration/locks/t2.lock"):
        r = subprocess.run([git, "-C", str(REPO), "check-ignore", "-q", "--no-index", rel], check=False, timeout=30)
        assert r.returncode == 0, f"{rel} is not git-ignored"

"""The repo carries no account info (working-rules, human 2026-10-12: "don't commit any credentials and info related to
account"). It checks every tracked text file, and every untracked one git doesn't ignore (what a commit could add):

(a) every 12-digit number is in tests/data/allowed_account_ids.txt (AWS-owned accounts and placeholders, each with its
    reason);
(b) when `.env` is present, no file holds one of its GPUBOX_AWS_* or GPUBOX_TEST_* values (account IDs, profile,
    role, cluster and namespace names), or a prefix of 6 or more characters of one (a value cut short by a clip), or
    this machine's home path;
(c) `.env` itself is never tracked.

`make lint` runs it too, so the pre-commit hook refuses a commit with account info. Failures name the file, the line
and the variable, never the value."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from dotenv import dotenv_values, find_dotenv

REPO = Path(__file__).resolve().parents[2]
ALLOWLIST = REPO / "tests" / "data" / "allowed_account_ids.txt"
EXAMPLE = REPO / ".env.example"
TWELVE = re.compile(r"(?<![.\d])\b\d{12}\b")  # not a decimal fraction (measured floats in spike evidence)
PREFIXES = ("GPUBOX_AWS_", "GPUBOX_TEST_")
# Where your AWS profiles live: a path such as .env.example's `.integration/aws-config` example, not account info (a home
# path in one is still caught, as this machine's home path).
PATHS = {"GPUBOX_AWS_CONFIG_FILE", "GPUBOX_AWS_SHARED_CREDENTIALS_FILE"}
# Public names that are never account info, whatever .env lists (Kubernetes' own namespaces).
PUBLIC = {"default", "kube-system", "kube-public", "kube-node-lease"}
MIN_LEN = 5  # a shorter value is too generic to identify anything, and would match everywhere
PREFIX_LEN = 6  # a value cut short still identifies it (spike R's r.json kept 8 of an account ID's 12 digits)
STEM = "gpubox-"  # the product's name, which profile and resource names start with: it identifies nothing alone


def _run(*args: str) -> subprocess.CompletedProcess[bytes]:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    return subprocess.run([git, "-C", str(REPO), *args], capture_output=True, check=False)


def _git(*args: str) -> list[str]:
    r = _run(*args)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    return [p for p in r.stdout.decode().split("\0") if p]


@pytest.fixture(scope="module")
def texts() -> dict[str, str]:
    """Repo-relative path to text, for every tracked text file and every untracked one git doesn't ignore."""
    found = {}
    for rel in _git("ls-files", "-z", "--cached", "--others", "--exclude-standard"):
        try:
            raw = (REPO / rel).read_bytes()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):  # deleted in the work tree; a nested repo
            continue
        if b"\0" not in raw[:8192]:  # text only
            found[rel] = raw.decode("utf-8", errors="replace")
    return found


def _where(text: str, start: int) -> int:
    return text.count("\n", 0, start) + 1


def _allowed() -> dict[str, str]:
    allowed = {}
    for line in ALLOWLIST.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            number, _, reason = line.partition(" ")
            allowed[number] = reason.strip()
    return allowed


def _values(path: str) -> dict[str, str]:
    """Every GPUBOX_AWS_* and GPUBOX_TEST_* value in `.env` and the environment (but the PATHS), split at commas, as
    value -> variable; without the public defaults .env.example itself gives, its <placeholders>, and values too short
    or generic to identify."""
    from gpubox import instances

    # .env.example's own defaults, and the allowlisted instance types (GPUBOX_AWS_LLM_INSTANCE: instances.json's)
    public = {v for v in dotenv_values(EXAMPLE).values() if v} | PUBLIC | set(instances.load())
    pairs = [*dotenv_values(path).items(), *os.environ.items()]
    found = {}
    for name, raw in pairs:
        if not name.startswith(PREFIXES) or name in PATHS or not raw:
            continue
        for value in (v.strip() for v in raw.split(",")):
            placeholder = value.startswith("<") and value.endswith(">")
            if len(value) >= MIN_LEN and value not in public and not placeholder:
                found[value] = name
    return found


def needle(value: str) -> re.Pattern[str]:
    """What identifies `value`, whole or cut short: its first PREFIX_LEN characters, counted after STEM when it starts
    with it. Every longer prefix, and the value itself, starts with these. An account ID's digits must start a digit
    run that isn't a decimal fraction, as TWELVE's do."""
    start = len(STEM) if value.startswith(STEM) else 0
    head = re.escape(value[: start + PREFIX_LEN])
    return re.compile(r"(?<![.\d])" + head if value.isdigit() else head)


def leaks(texts: dict[str, str], values: dict[str, str]) -> list[str]:
    """Each place a file holds one of `values` (value -> variable) or a prefix of PREFIX_LEN or more characters of
    one: the file, the line and the variable, never the value."""
    return [
        f"{rel}:{_where(text, m.start())} holds {name}, or the start of it"
        for rel, text in sorted(texts.items())
        for value, name in values.items()
        for m in needle(value).finditer(text)
    ]


def _homes() -> list[str]:
    """This machine's home path and its real path (one can be a symlink to the other), unless too short to be one
    user's (`/root`).

    It reads conftest.REAL_HOME, the home captured at import. `Path.home()` here would read the session temp HOME
    that conftest moves every test into, so this check ran against a temp path and found nothing. Two docs held a
    real path for weeks because of it (2026-11-23)."""
    from tests.conftest import REAL_HOME

    home = REAL_HOME
    return [h for h in dict.fromkeys((str(home), os.path.realpath(home))) if len(Path(h).parts) >= 3]


def _user_paths() -> list[re.Pattern[str]]:
    """This machine's user name, wherever it appears. A home path is not the only place one does: a workspace such as
    /workplace/<user>/ is outside home and no home prefix catches it (2026-11-23).

    The name is matched on its own, not only after a slash. Looking for `/<name>` missed `pytest-of-<name>`, a
    pytest temp directory, in two lines of docs/verification.md, which is how this check found its own gap
    (2026-11-23)."""
    from tests.conftest import REAL_HOME

    name = REAL_HOME.name
    return [re.compile(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])")] if len(name) >= 3 else []


def test_the_allowlist_gives_a_reason_for_each_number():
    allowed = _allowed()
    assert allowed, ALLOWLIST
    assert [n for n, why in allowed.items() if not TWELVE.fullmatch(n) or not why] == []


def test_no_12_digit_number_outside_the_allowlist(texts):
    allowed = _allowed()
    bad = [
        f"{rel}:{_where(text, m.start())} (...{m.group()[-4:]})"
        for rel, text in sorted(texts.items())
        for m in TWELVE.finditer(text)
        if m.group() not in allowed
    ]
    assert bad == [], (
        "12-digit numbers (account IDs?) in the repo: write <test-account> or <account-id> instead, or, for an "
        f"AWS-owned account or a placeholder, add it with its reason to {ALLOWLIST.relative_to(REPO)}"
    )


def test_no_env_value_or_home_path_in_the_repo(texts):
    path = find_dotenv(usecwd=True)
    if not path:
        pytest.skip("no .env: nothing machine-specific to look for")
    homes = [re.compile(re.escape(h) + r"(?![\w.-])") for h in _homes()] + _user_paths()
    bad = leaks(texts, _values(path)) + [
        f"{rel}:{_where(text, m.start())} holds this machine's home path or user name"
        for rel, text in sorted(texts.items())
        for home in homes
        for m in home.finditer(text)
    ]
    assert bad == [], "account info in the repo: use the placeholders in docs/verification.md (Test configuration)"


def _ignored(rel: str) -> bool:
    return _run("check-ignore", "-q", "--no-index", rel).returncode == 0


def test_dot_env_is_never_tracked_and_always_ignored():
    names = [Path(p).name for p in _git("ls-files", "-z")]
    assert [n for n in names if n == ".env" or (n.startswith(".env.") and n != ".env.example")] == []
    assert [rel for rel in (".env", ".env.local", "tests/.env") if not _ignored(rel)] == []
    assert not _ignored(".env.example")


def test_a_decimal_fraction_is_not_an_account_id():
    """Measured floats in spike evidence (13629.396984123456) carry 12-digit fractions; they aren't account IDs. A
    12-digit run that stands alone, or starts an ECR host name, still is."""
    assert not TWELVE.findall("13629.396984123456 and 0.123456789012")
    assert TWELVE.findall("account 123456789012 and 123456789012.dkr.ecr") == ["123456789012", "123456789012"]


@pytest.fixture
def clipped() -> dict[str, str]:
    """A tiny repo: an error message clipped inside an account ID (8 of its 12 digits), and text that only looks close."""
    return {
        "r.json": '"message": "... gpubox-m0ter-1 in account 12345678"',
        "ok.md": "a fraction 0.123456, a longer run 9123456, the stem gpubox-ab",
    }


def test_an_allowlisted_instance_type_in_env_is_public(tmp_path):
    """GPUBOX_AWS_LLM_INSTANCE names an allowlisted type (instances.json holds every one), never account info; a
    profile beside it still counts."""
    env = tmp_path / ".env"
    env.write_text("GPUBOX_AWS_LLM_INSTANCE=ml.p4d.24xlarge\nGPUBOX_AWS_PROFILE=zz-own-profile-zz\n", encoding="utf-8")
    found = _values(str(env))
    assert "ml.p4d.24xlarge" not in found and found["zz-own-profile-zz"] == "GPUBOX_AWS_PROFILE"


def test_a_value_cut_short_is_still_caught(clipped):
    values = {"123456789012": "GPUBOX_AWS_ACCOUNT", "gpubox-abc-defg": "GPUBOX_AWS_PROFILE"}
    assert leaks(clipped, values) == ["r.json:1 holds GPUBOX_AWS_ACCOUNT, or the start of it"]
    assert leaks({"x.md": "profile gpubox-abc-de"}, values) == ["x.md:1 holds GPUBOX_AWS_PROFILE, or the start of it"]

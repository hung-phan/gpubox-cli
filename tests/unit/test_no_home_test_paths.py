"""No test, spike, harness or reaper builds a path into the real home under a `.gpubox`-prefixed name (human,
2026-10-13: creating `~/.gpubox*` folders isn't correct). Their lock files live in the git-ignored `.integration/`
folder of the main checkout (tests/harness/testenv.py `local_dir`). Reading your own `~/.aws` (where the AWS SDK finds your
profiles by default) is allowed; nothing writes it.

It reads every Python and shell file under tests/ for the real home (`Path.home()`, the harness's `REAL_HOME`, `~/`)
joined with a name that starts with `.gpubox` and isn't `.gpubox` itself: gpubox's own `~/.gpubox` (src/,
`state.root()`) is out of scope. A path under a test's private HOME (`gpubox_home / ...`) isn't the real home. The P6
spike's probe list (tests/spike/p6/s1.py) names its sensitive paths through its own `h` variable and only reads them."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests"
_QUOTE = "[\"']"
_PREFIXED = r"\.gpubox(?![/\"'])"  # a name that starts with .gpubox: not gpubox's own .gpubox, or a path under it
_REAL_HOME = r"(?:Path\.home\(\)|REAL_HOME)(?:\s*/\s*|\.joinpath\(\s*)"
PATTERNS = (re.compile(_REAL_HOME + _QUOTE + _PREFIXED), re.compile(_QUOTE + "~/" + _PREFIXED))
G = ".gpu" + "box"  # spelled in two parts, so this file never matches its own scan


def offending(text: str) -> list[int]:
    """The 1-based line numbers where `text` builds a `.gpubox`-prefixed path into the real home."""
    return sorted({text.count("\n", 0, m.start()) + 1 for p in PATTERNS for m in p.finditer(text)})


@pytest.mark.parametrize(
    "line",
    [
        f'LOCK_DIR = Path.home() / "{G}-spike-locks"',
        f'LOCKS = REAL_HOME / "{G}-spike-locks"',
        f"LOCK = Path.home() / '{G}-spike.lock'",
        f'cfg = Path.home().joinpath("{G}-test", "aws-config")',
        f'DEFAULT_AWS_CONFIG = "~/{G}-test/aws-config"',
        f'os.path.expanduser("~/{G}-spike.lock")',
    ],
)
def test_the_scan_catches_a_prefixed_name_in_the_real_home(line):
    assert offending(f"import os\n{line}\n") == [2]


@pytest.mark.parametrize(
    "line",
    [
        f'root = Path.home() / "{G}"',  # gpubox's own state root
        f'cfg = Path.home() / "{G}/config.toml"',
        f'assert "~/{G}/config.toml" in fix',
        f'(gpubox_home / "{G}-test").mkdir()',  # a test's private HOME, not the real one
        f'P("read ~/{G}-test/aws-config", "read", [str(h / "{G}-test" / "aws-config")])',  # the P6 probe list
    ],
)
def test_the_scan_leaves_gpubox_own_folder_and_private_homes_alone(line):
    assert offending(line) == []


def test_no_file_under_tests_builds_a_gpubox_prefixed_path_in_the_real_home():
    files = sorted(p for ext in ("*.py", "*.sh") for p in TESTS.rglob(ext) if "__pycache__" not in p.parts)
    assert files
    bad = [
        f"{p.relative_to(REPO)}:{n}" for p in files for n in offending(p.read_text(encoding="utf-8", errors="replace"))
    ]
    assert bad == [], (
        "put the tests' local files under tests/harness/testenv.py local_dir() (.integration/), not ~/.gpubox*"
    )

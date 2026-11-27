"""The vendored request schemas still rebuild byte for byte from their pinned sources (scripts/bump_schemas.py check):
the small spec files at the commits SOURCES.json records, bundled and overlaid again. Free: anonymous reads only."""

import subprocess
import sys

import pytest

from tests.integration.aws.t2 import REPO


@pytest.mark.network
def test_vendored_schemas_match_their_sources():
    r = subprocess.run(
        [sys.executable, "scripts/bump_schemas.py", "check"], cwd=REPO, capture_output=True, text=True, timeout=300
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no drift" in r.stdout

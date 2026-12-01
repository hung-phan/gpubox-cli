"""The vendored engine data still matches its pinned sources (scripts/probe_engines.py check): TEI's model types at
its tag, and the vLLM version on the pinned image's label. Free: anonymous reads only."""

import subprocess
import sys

import pytest

from tests.integration.aws.t2 import REPO


@pytest.mark.network
def test_vendored_engine_data_matches_its_sources():
    r = subprocess.run(
        [sys.executable, "scripts/probe_engines.py", "check"], cwd=REPO, capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no drift" in r.stdout

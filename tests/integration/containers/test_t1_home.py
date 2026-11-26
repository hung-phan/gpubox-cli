"""The containers tier runs under the session's temp HOME (tests/conftest.py session_home; trial fixes, 2026-10-23: a
training record a test wrote landed in the real ~/.gpubox from a session this tier left unguarded): a gpubox write
from a test without a HOME of its own lands there, and the session's end checks the real ~/.gpubox is unchanged."""

import secrets

import pytest

from gpubox import state
from tests import conftest
from tests.harness.helpers import seed_training

pytestmark = pytest.mark.network  # as every module of this tier (test_offline_tier.py)


def test_a_gpubox_write_here_lands_in_the_sessions_temp_home(session_home):
    if session_home is None:
        pytest.skip("an aws or eks test shares this session, so HOME is the real one: nothing is written")
    dep = f"tune-{secrets.token_hex(3)}"
    seed_training(dep, jobs=[])  # the stray record's writer: the index entry and a training ledger
    assert state.ledger_path(dep).is_file()
    assert state.ledger_path(dep).is_relative_to(session_home / ".gpubox")
    assert not (conftest.REAL_GPUBOX / "deployments" / dep).exists()

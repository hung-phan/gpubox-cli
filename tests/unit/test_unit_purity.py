"""tests/unit stays pure (human, 2026-10-13: "separate unit test and integration test"). Every test in it is marked
`unit` by tests/conftest.py and none is marked `aws` or `network`: those live in tests/integration/aws and
tests/integration/hub. None can reach the network either: tests/conftest.py's `unit_stays_offline` guard refuses every
connect and name lookup off loopback."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

UNIT = Path(__file__).resolve().parent
REPO = UNIT.parents[1]
TIERS = {"aws", "network"}
BLOCKED = "move it to tests/integration/hub"


def test_pytest_selects_every_unit_test_as_unit_and_none_as_aws_network_or_integration():
    """What pytest itself resolves, markers from any source (conftest hooks included): nothing under tests/unit matches.
    The check runs outside this run's coverage: it measures nothing of gpubox."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")}
    expr = "aws or network or integration or not unit"
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", expr, str(UNIT)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 5, r.stdout[-3000:] + r.stderr[-3000:]  # 5: no test selected


def test_a_unit_test_cannot_reach_the_network_but_loopback_stays_open():
    """192.0.2.1 is TEST-NET-1 (RFC 5737) and `.invalid` never resolves (RFC 6761), so even a broken guard reaches
    nothing."""
    with pytest.raises(RuntimeError, match=BLOCKED):
        socket.getaddrinfo("gpubox-unit-guard.invalid", 443)
    with pytest.raises(RuntimeError, match=BLOCKED):
        socket.create_connection(("192.0.2.1", 443), timeout=0.1)
    with socket.socket() as s, pytest.raises(RuntimeError, match=BLOCKED):
        s.connect(("192.0.2.1", 443))
    with socket.socket() as s, pytest.raises(RuntimeError, match=BLOCKED):
        s.connect_ex(("192.0.2.1", 443))
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with socket.create_connection(server.getsockname(), timeout=5):
            pass

"""`gpubox init` on a machine whose Hugging Face client is set offline (HF_HUB_OFFLINE=1, a setting users keep in their
shell), or whose Hub endpoint can't be reached: the Hub client fails every request, gpubox retries it like a transport
error, then stops with a preflight error, not a traceback. gpubox runs as a real subprocess; nothing reaches the
network past loopback."""

import json
import os
import socket
import subprocess
import sys
import time

from gpubox.detect.hub import NETWORK_FIX

MODEL = "BAAI/bge-small-en-v1.5"


def test_init_with_the_hub_client_offline_retries_then_reports_hub_unavailable(gpubox_home, tmp_path):
    app_dir = tmp_path / "app"
    started = time.monotonic()
    r = subprocess.run(
        [sys.executable, "-m", "gpubox", "init", MODEL, "--dir", str(app_dir), "--json"],
        env={**os.environ, "HOME": str(gpubox_home), "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed = time.monotonic() - started
    assert r.returncode == 10, r.stderr
    doc = json.loads(r.stdout)
    assert doc["command"] == "init"
    err = doc["error"]
    assert (err["class"], err["code"], err["fix"]) == ("preflight", "hub-unavailable", NETWORK_FIX)
    assert err["cause"].startswith(f"the Hugging Face Hub failed for {MODEL} (")
    assert "offline mode is enabled" in err["cause"]
    assert "Traceback" not in r.stderr
    assert elapsed >= 3.0  # three tries with a 1 s, then a 2 s back-off between them
    assert not app_dir.exists()


def test_init_with_the_hub_unreachable_retries_then_reports_hub_unavailable(gpubox_home, tmp_path):
    """HF_ENDPOINT at a loopback port that nothing listens on (bound, never listening, so no other process can take
    it): the Hub client's connect is refused. Its httpx2 ConnectError is neither an OSError nor an httpx error, and
    gpubox still retries it like any transport error, then stops with hub-unavailable, not a traceback."""
    closed = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    closed.bind(("127.0.0.1", 0))
    app_dir = tmp_path / "app"
    env = {k: v for k, v in os.environ.items() if k not in {"HF_HUB_OFFLINE", "HF_TOKEN"}}
    started = time.monotonic()
    try:
        r = subprocess.run(
            [sys.executable, "-m", "gpubox", "init", MODEL, "--dir", str(app_dir), "--json"],
            env={**env, "HOME": str(gpubox_home), "HF_ENDPOINT": f"http://127.0.0.1:{closed.getsockname()[1]}"},
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        closed.close()
    elapsed = time.monotonic() - started
    assert r.returncode == 10, r.stdout + r.stderr
    err = json.loads(r.stdout)["error"]
    assert (err["class"], err["code"], err["fix"]) == ("preflight", "hub-unavailable", NETWORK_FIX)
    assert err["cause"] == f"the Hugging Face Hub failed for {MODEL} ([Errno 111] Connection refused)"
    assert "Traceback" not in r.stderr
    assert elapsed >= 3.0  # three tries with a 1 s, then a 2 s back-off between them
    assert not app_dir.exists()

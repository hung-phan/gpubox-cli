"""The built wheel, installed into a fresh venv as a user installs it, runs: a wheel that drops package data (the
instance table, the engine lock, the templates) breaks every first run while the repo's own tests still pass."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from gpubox.ship import uvbin

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.network
def test_the_installed_wheel_inits_a_hub_model_and_a_blank_app(tmp_path):
    uv = str(uvbin.binary())
    built = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(tmp_path / "dist")],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO,
    )
    assert built.returncode == 0, built.stderr[-500:]
    (wheel,) = (tmp_path / "dist").glob("gpubox-*.whl")
    venv = tmp_path / "venv"
    for cmd in (
        [uv, "venv", "-q", str(venv)],
        [uv, "pip", "install", "-q", "--python", str(venv / "bin" / "python"), str(wheel)],
    ):
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=tmp_path)
        assert out.returncode == 0, out.stderr[-500:]
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": os.environ["PATH"]}  # no AWS settings: init and help make no AWS call

    def gpubox(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(venv / "bin" / "gpubox"), *args], capture_output=True, text=True, timeout=300, cwd=tmp_path, env=env
        )

    assert gpubox("--version").returncode == 0
    assert gpubox("help").returncode == 0
    hub = gpubox("init", "fastino/gliner2-base-v1", "--dir", str(tmp_path / "hub-app"), "--json")
    assert hub.returncode == 0, hub.stderr[-800:]
    assert json.loads(hub.stdout)["engine"] == "ray"
    blank = gpubox("init", "--blank", "--dir", str(tmp_path / "own-app"), "--json")
    assert blank.returncode == 0, blank.stderr[-800:]
    assert (tmp_path / "own-app" / "gpubox.toml").is_file()

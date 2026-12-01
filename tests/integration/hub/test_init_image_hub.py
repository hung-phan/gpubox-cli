"""init --image --model reads the real Hub to pin the model's revision."""

import json
import re

import pytest

from gpubox.config import load_app
from tests.integration.local.test_cli_core import run

URI = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server:v3"


@pytest.mark.network
def test_init_image_with_a_model_pins_its_revision(gpubox_home, tmp_path):
    d = tmp_path / "srv"
    r = run(
        gpubox_home,
        "init",
        "--image",
        URI,
        "--model",
        "hf-internal-testing/tiny-random-bert",
        "--dir",
        str(d),
        "--json",
    )
    assert r.exit_code == 0, r.stderr
    cfg = load_app(d / "gpubox.toml")
    assert cfg.model == "hf-internal-testing/tiny-random-bert" and re.fullmatch(r"[0-9a-f]{40}", cfg.revision)
    assert json.loads(r.stdout)["files"] and not (d / "app").exists()

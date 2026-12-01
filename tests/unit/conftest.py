"""Fixtures several unit modules share."""

import pytest

from tests.harness.helpers import NO_AWS


@pytest.fixture
def offline(gpubox_home, tmp_path, monkeypatch):
    """A deployed hero in a private HOME with no AWS credentials or config: any AWS call would fail."""
    from gpubox import state
    from gpubox.config import APP_FILE, write_app
    from tests.unit.test_sagemaker_lifecycle import CFG, DEP, PRICE, SMOKE, _deployed

    for k in NO_AWS:  # container and web-identity credentials too (tests/conftest.py's offline_tier also clears them)
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, CFG)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app)})
    _deployed()
    deploy = {
        "command": "deploy",
        "model": CFG.model,
        "revision": "f" * 40,
        "template": CFG.template,
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": PRICE,
        "requests": [{"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "create"}],
        "smoke": SMOKE,
    }
    state.atomic_write_json(state.plan_path(DEP), deploy)
    return app

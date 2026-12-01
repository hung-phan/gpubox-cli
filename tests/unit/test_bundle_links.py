"""Final review item 12: a bundle never packs what a link points at. `app/` itself being a symlink (to ~/.aws, say),
the app dir or gpubox.toml reached through one, or a file with another hard link, stops `plan` before any AWS call,
and the apply's own build the same way, so nothing is built or uploaded. Local files only."""

import os

import pytest

from gpubox import state
from gpubox.config import APP_FILE, AppConfig, TargetName, UserConfig, write_app
from gpubox.errors import GpuboxError
from gpubox.ship.bundle import build
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.templates.render import render_app
from tests.unit.test_sagemaker_preflight import hero_detection

DEP = "gliner2-base-v1-3fa9c2"


def _fake_dot_aws(tmp_path):
    """Stands in for ~/.aws: a config and an SSO cache entry, which no bundle exclude pattern matches."""
    d = tmp_path / "dot-aws"
    (d / "sso" / "cache").mkdir(parents=True)
    (d / "config").write_text("[profile work]\nsso_start_url = https://example.awsapps.com/start\n")
    (d / "sso" / "cache" / "x.json").write_text('{"accessToken": "eyJhbGciOiJIUzI1NiJ9.not-real"}')
    return d


def _hero_dir(tmp_path, name="hero"):
    app_dir = tmp_path / name
    app_dir.mkdir()
    cfg = AppConfig(
        deployment=DEP,
        app="hero",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="gliner2",
        target=TargetName.SAGEMAKER,
    )
    write_app(app_dir / APP_FILE, cfg)
    return app_dir, cfg


def _plan(cfg, app_dir):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    ctx = PlanContext(
        command="deploy",
        app=cfg,
        user=UserConfig(),
        region="us-east-1",
        detection=hero_detection(),
        app_dir=app_dir,
    )
    return SageMakerTarget().plan(ctx)  # stops at the bundle, before any AWS call (none is reachable here)


def test_a_symlinked_app_root_stops_plan_and_bundle(gpubox_home, tmp_path):
    app_dir, cfg = _hero_dir(tmp_path)
    (app_dir / "app").symlink_to(_fake_dot_aws(tmp_path), target_is_directory=True)
    for refused in (lambda: build(app_dir / "app"), lambda: _plan(cfg, app_dir)):
        with pytest.raises(GpuboxError) as raised:
            refused()
        assert (raised.value.cls, raised.value.code, raised.value.exit_code) == ("preflight", "bundle-symlink", 10)
        assert "app/" in raised.value.cause and "dot-aws" not in raised.value.cause


def test_an_app_dir_or_gpubox_toml_reached_through_a_symlink_stops_the_bundle(gpubox_home, tmp_path):
    real, _ = _hero_dir(tmp_path, "real")
    render_app(real)
    link = tmp_path / "linked"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(GpuboxError) as raised:
        build(link / "app")
    assert raised.value.code == "bundle-symlink"
    build(real / "app")  # the same files through the real path are fine
    toml = real / APP_FILE
    elsewhere = tmp_path / "elsewhere.toml"
    toml.rename(elsewhere)
    toml.symlink_to(elsewhere)
    with pytest.raises(GpuboxError) as raised:
        build(real / "app")
    assert raised.value.code == "bundle-symlink" and APP_FILE in raised.value.cause


def test_a_hard_linked_file_stops_the_bundle(gpubox_home, tmp_path):
    app_dir, _ = _hero_dir(tmp_path)
    render_app(app_dir)
    os.link(_fake_dot_aws(tmp_path) / "config", app_dir / "app" / "settings.ini")  # the same inode as ~/.aws/config
    with pytest.raises(GpuboxError) as raised:
        build(app_dir / "app")
    assert (raised.value.cls, raised.value.code) == ("preflight", "hardlinked-file")
    assert "app/settings.ini" in raised.value.cause

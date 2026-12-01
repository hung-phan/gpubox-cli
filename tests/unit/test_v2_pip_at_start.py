"""A v1/v2 gpubox.toml with app/code/requirements.txt plans as today: nothing vendored, the file ships in the bundle
for the Ray image's pip at start, no refusal. Only a v 3 file is refused bundle-pip-at-start. Review Focus 3 (the
network half: Task 11's test_v2_catalog_app_with_code_requirements_keeps_the_network)."""

import dataclasses

import pytest

from gpubox.config import AppConfig, TargetName
from gpubox.detect.configs import RepoFiles
from gpubox.errors import GpuboxError
from gpubox.targets.prepare import blank_selection, ray_bundle, vendored_for
from gpubox.templates.render import render_app

SMOKE = {"content_type": "application/json", "custom_attributes": "route=/predict", "body_base64": ""}
V2 = AppConfig(
    deployment="my-app-0a1b2c", app="my-app", model="", revision="", template="", target=TargetName.SAGEMAKER, v=2
)


@pytest.fixture
def online_pip(tmp_path):
    render_app(tmp_path)
    (tmp_path / "app" / "code").mkdir(parents=True, exist_ok=True)
    (tmp_path / "app" / "code" / "requirements.txt").write_text("tabulate==0.9.0\n")
    (tmp_path / "requirements.txt").write_text("tabulate==0.9.0\n")  # v2 never reads this one
    return tmp_path


@pytest.mark.parametrize("v", [1, 2])
def test_a_v1_or_v2_app_with_code_requirements_plans_as_today(online_pip, v):
    cfg = dataclasses.replace(V2, v=v)
    sel = blank_selection(cfg)
    assert vendored_for(cfg, sel, online_pip) is None  # no deps request: uv never runs for a v1/v2 file
    _, bundle, _ = ray_bundle(sel, cfg, RepoFiles.EMPTY, online_pip, SMOKE)  # no bundle-pip-at-start
    assert "code/requirements.txt" in bundle.files  # the Ray image still pip-installs it at start


def test_the_same_app_at_v3_is_refused_pip_at_start(online_pip):
    cfg = dataclasses.replace(V2, v=3)
    with pytest.raises(GpuboxError) as e:
        ray_bundle(blank_selection(cfg), cfg, RepoFiles.EMPTY, online_pip, SMOKE)
    assert e.value.code == "bundle-pip-at-start" and "gpubox init --upgrade" in e.value.fix

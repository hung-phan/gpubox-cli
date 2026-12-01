"""The real Hugging Face Hub behind the SageMaker preflight: the hero's listing at its pinned sha, and make_plan's
moved-app-directory check after a real Hub read. The offline preflight tests and the hero's file lists are in
tests/unit/test_sagemaker_preflight.py."""

import pytest

from gpubox import state
from gpubox.config import AppConfig, TargetName, UserConfig
from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from gpubox.ship.weights import select
from tests.unit.test_sagemaker_preflight import GLINER2_FILES, HERO_FILES


@pytest.mark.network
def test_the_hub_lists_the_hero_files_at_the_pinned_sha():
    meta = fetch("fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")
    assert sorted(meta.files) == sorted(GLINER2_FILES)
    assert [n for n, _ in select(meta.files)] == HERO_FILES


@pytest.mark.network
def test_make_plan_refuses_a_moved_app_directory(gpubox_home, tmp_path):
    """Fix 4: make_plan carries the planned directory, so the CLI's plan through it (Task 11) keeps app-dir-moved. It
    stops after the real Hub read and before any AWS call."""
    from gpubox import targets

    state.put_deployment(
        "my-app-0a1b2c", {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path / "old")}
    )
    cfg = AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="fastino/gliner2-base-v1",
        revision="f9634218e53580c56edf0de97ca1a7d3f1c2354e",
        template="gliner2",
        target=TargetName.SAGEMAKER,
    )
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("deploy", cfg, UserConfig(), region="us-east-1", app_dir=tmp_path / "new")
    assert e.value.code == "app-dir-moved" and str(tmp_path / "new") in e.value.cause

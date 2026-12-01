"""T1: a blank app (init --blank, no model) in the pinned Ray CPU image, as plan renders it ($0)."""

import io
import tarfile

import httpx
import pytest

from gpubox.config import AppConfig, TargetName
from gpubox.detect.configs import RepoFiles
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.targets.prepare import blank_selection, ray_bundle
from gpubox.targets.sagemaker import render
from gpubox.templates.render import render_app
from tests.harness import engines_local
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function

pytestmark = pytest.mark.network
IMAGE = images.engine("ray-cpu").uri


def test_a_blank_app_serves_with_no_weights(tmp_path, docker_config):
    app_dir = tmp_path / "blank"
    render_app(app_dir)
    code = (app_dir / "app" / "deployment.py").read_text()
    code = write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)  # the T2's code
    (app_dir / "app" / "deployment.py").write_text(code)
    cfg = AppConfig(
        deployment="blank-0a1b2c", app="blank", model="", revision="", template="", target=TargetName.SAGEMAKER
    )
    sel = blank_selection(cfg)
    smoke = {"content_type": "application/json", "custom_attributes": "route=/predict", "body_base64": ""}
    _, bundle, _ = ray_bundle(sel, cfg, RepoFiles.EMPTY, app_dir, smoke)
    eng = engine_render(sel, cfg, RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0, where=app_dir)
    inp = render.Inputs(
        deployment=cfg.deployment,
        app=cfg.app,
        model="",
        revision="",
        instance_type="ml.c6i.xlarge",
        engine=eng.engine,
        bucket="t1",
        runtime_role_arn="t1",
        weights_files=(),
        bundle_sha256=bundle.sha256,
        env=eng.env,
        isolated=True,
        ic=eng.ic,
    )
    env = next(r for r in render.deploy_requests(inp) if r["kind"] == "model")["request"]["PrimaryContainer"]
    with tarfile.open(fileobj=io.BytesIO(bundle.data), mode="r:gz") as tar:
        tar.extractall(tmp_path / "code", filter="data")
    with engines_local.serve(
        IMAGE,
        env["Environment"],
        tmp_path / "code",
        port=8080,
        docker_config=docker_config,
        cpus=2,
        log=tmp_path / "engine.log",
    ) as base:
        r = httpx.post(
            base + "/invocations",
            json={"x": 1},
            timeout=120,
            trust_env=False,
            headers={"X-Amzn-SageMaker-Custom-Attributes": "route=/predict"},
        )
        assert r.status_code == 200 and r.json() == {"payload": {"x": 1}}, r.text  # what the T2 asserts

"""T1: vendored deps ($0; real PyPI for the resolution, Docker for the run). A blank app that imports a package the Ray
image lacks, shipped as the deps artifact: resolved and installed by the real uv from real PyPI, packed, laid out under
the model's one prefix (gpubox-deps/ beside the app's files, Task 15), and served on the --internal network (no egress)
with PYTHONPATH set as plan renders it. It answers, and the container log has no `pip install` line: nothing installs
at start."""

import io
import tarfile

import httpx
import pytest

from gpubox import state
from gpubox.config import AppConfig, CodeConfig, TargetName
from gpubox.detect.configs import RepoFiles
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.ship import deps, model_dir, vendor
from gpubox.targets.prepare import blank_selection, ray_bundle
from gpubox.targets.sagemaker import render
from gpubox.templates.render import render_app
from tests.harness import engines_local
from tests.harness.helpers import BLANK_LOAD, write_function

pytestmark = pytest.mark.network
IMAGE = images.engine("ray-cpu").uri
PREDICT = '    import tabulate\n\n    return {"v": tabulate.__version__}'


def test_a_vendored_package_serves_with_no_network_and_no_pip_at_start(tmp_path, docker_config, gpubox_home):
    assert state.root() == gpubox_home / ".gpubox"  # the network mark turns the HOME guard off: vendor writes under it
    app_dir = tmp_path / "vendored"
    render_app(app_dir)
    code = (app_dir / "app" / "deployment.py").read_text()
    code = write_function(write_function(code, "load", BLANK_LOAD), "predict", PREDICT)
    (app_dir / "app" / "deployment.py").write_text(code)
    (app_dir / "requirements.txt").write_text("tabulate==0.9.0\n")
    v = vendor.vendor(app_dir, CodeConfig(), images.engine("ray-cpu"))  # real PyPI
    assert v is not None
    # if the image's freeze ever gains tabulate, pick another small pure package and say so here
    assert "tabulate" in {p.name for p in v.lock.vendored}
    assert not any(x.startswith("tabulate==") for x in v.lock.provided)
    assert deps.cache_path(v.lock.sha256).is_relative_to(gpubox_home / ".gpubox")

    cfg = AppConfig(
        deployment="vend-0a1b2c", app="vend", model="", revision="", template="", target=TargetName.SAGEMAKER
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
        deps=(v.packed.sha256, v.packed.size, v.lock.sha256),
        one_prefix=model_dir.ModelDirSpec(bundle.sha256, v.packed.sha256, None, {}).digest(),
    )
    container = next(r for r in render.deploy_requests(inp) if r["kind"] == "model")["request"]["PrimaryContainer"]
    with tarfile.open(fileobj=io.BytesIO(bundle.data), mode="r:gz") as tar:
        tar.extractall(tmp_path / "code", filter="data")
    with tarfile.open(v.packed.path, mode="r:gz") as tar:
        tar.extractall(tmp_path / "code" / model_dir.DEPS, filter="data")  # model_dir.build's deps_key layout
    log = tmp_path / "engine.log"
    with engines_local.serve(
        IMAGE, container["Environment"], tmp_path / "code", port=8080, docker_config=docker_config, cpus=2, log=log
    ) as base:
        r = httpx.post(
            base + "/invocations",
            json={"x": 1},
            timeout=120,
            trust_env=False,
            headers={"X-Amzn-SageMaker-Custom-Attributes": "route=/predict"},
        )
        assert r.status_code == 200 and r.json() == {"v": "0.9.0"}, r.text
    assert "pip install" not in log.read_text(encoding="utf-8").lower()

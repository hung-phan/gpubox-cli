"""A model-less Ray app (init --blank): no weights to stage, no weights channel, no data cache (spike K2)."""

from gpubox.engines import images
from gpubox.targets.sagemaker import render
from tests.harness.helpers import BLANK


def by_kind(reqs, kind):
    return [r for r in reqs if r["kind"] == kind]


def test_a_blank_app_renders_no_weights_and_no_data_cache():
    reqs = render.deploy_requests(BLANK)
    assert by_kind(reqs, "weights") == []
    container = by_kind(reqs, "model")[0]["request"]["PrimaryContainer"]
    assert "AdditionalModelDataSources" not in container
    assert not {"GPUBOX_MODEL_ID", "GPUBOX_REVISION", "GPUBOX_WEIGHTS"} & set(container["Environment"])
    ic = by_kind(reqs, "inference-component")[0]["request"]["Specification"]
    assert ic["DataCacheConfig"] == {"EnableCaching": False}
    render.lint(reqs, engine=BLANK.engine)
    render.validate(reqs)


def test_a_blank_app_on_a_gpu_picks_ray_cuda_and_its_ami():
    import dataclasses

    gpu = dataclasses.replace(BLANK, instance_type="ml.g6.xlarge", engine=images.for_instance("ml.g6.xlarge", "ray"))
    reqs = render.deploy_requests(gpu)
    variant = by_kind(reqs, "endpoint-config")[0]["request"]["ProductionVariants"][0]
    assert variant["InferenceAmiVersion"] == "al2-ami-sagemaker-inference-gpu-3-1"
    assert by_kind(reqs, "model")[0]["request"]["PrimaryContainer"]["Environment"]["GPUBOX_GPUS"] == "1"


def test_the_blank_apps_written_functions_replace_the_skeletons(tmp_path):
    """tests.harness.helpers.write_function, offline: the T1 serves and the T2 deploys this exact code, so the end run never
    meets a predict this run didn't (the T2's first run is Task 20, on real AWS)."""
    from gpubox.templates.render import render_app, skeleton_sha256, unwritten
    from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function

    render_app(tmp_path)
    assert unwritten(tmp_path, skeleton_sha256(), "/predict") != []  # the gate below can fail
    code = (tmp_path / "app" / "deployment.py").read_text()
    code = write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
    (tmp_path / "app" / "deployment.py").write_text(code)
    assert "NotImplementedError" not in code and BLANK_LOAD in code and BLANK_PREDICT in code
    assert "\nHANDLERS = {}" in code  # the rest of the skeleton is kept
    assert unwritten(tmp_path, skeleton_sha256(), "/predict") == []  # gpubox's own gate sees both written


def test_init_blank_reports_the_task_and_routes_plan_will_use(gpubox_home, tmp_path):
    """First-user trial 20: `init --blank --json` said task null and no routes while plan used custom and /predict;
    gpubox.toml still leaves the task out."""
    import json

    from typer.testing import CliRunner

    from gpubox import cli

    app_dir = tmp_path / "own"
    r = CliRunner().invoke(
        cli.app, ["init", "--blank", "--dir", str(app_dir), "--json"], env={"HOME": str(gpubox_home)}
    )
    doc = json.loads(r.stdout)
    assert doc["task"] == "custom" and doc["routes"] == ["/predict"]
    assert "task" not in (app_dir / "gpubox.toml").read_text()

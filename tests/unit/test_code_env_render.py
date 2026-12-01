"""[code], [env] and startup_timeout as render writes them (deployment spec 2.2, 2.3, 7.1; ruling R6)."""

import dataclasses
from pathlib import Path

import pytest

from gpubox.card.lines import EngineCard
from gpubox.config import AppConfig, CodeConfig, TargetName
from gpubox.errors import GpuboxError
from gpubox.targets.prepare import code_root, entrypoint_for, pipeline_fit
from gpubox.targets.sagemaker import render
from tests.harness.helpers import BLANK


def model_of(inp):
    return next(r for r in render.deploy_requests(inp) if r["kind"] == "model")["request"]


def test_user_env_reaches_the_container_after_gpuboxs_own():
    inp = dataclasses.replace(BLANK, user_env={"LOG_LEVEL": "info", "MAX_BATCH": "16"})
    env = model_of(inp)["PrimaryContainer"]["Environment"]
    assert (env["LOG_LEVEL"], env["MAX_BATCH"]) == ("info", "16")
    assert env["GPUBOX_CPUS"] == "2"  # gpubox's own, untouched


def test_user_env_never_overrides_gpuboxs_env():
    with pytest.raises(ValueError, match="GPUBOX_CPUS"):
        model_of(dataclasses.replace(BLANK, user_env={"GPUBOX_CPUS": "64"}))


def test_every_name_gpubox_sets_on_a_ray_container_is_reserved():
    """config._env refuses each of them first, so _container's clash check (a ValueError) only ever meets a library
    caller that skipped config, never a user's [env]. A name render starts setting fails here until it is reserved."""
    from gpubox import config

    inp = dataclasses.replace(BLANK, isolated=True, entrypoint="serve:app", code_dir="src")
    env = model_of(inp)["PrimaryContainer"]["Environment"]
    own = {k for k in env if not k.startswith(config.RESERVED_ENV_PREFIXES)}
    assert own <= config.RESERVED_ENV_NAMES, sorted(own - config.RESERVED_ENV_NAMES)
    assert {"HF_HUB_OFFLINE", "SM_RAYSERVE_APP", *render.RAY_ENV} <= own  # the case covers each kind


def test_trust_remote_code_sets_its_two_reserved_names_only_with_the_key():
    """Part B: GPUBOX_TRUST_REMOTE_CODE and a writable HF_MODULES_CACHE reach the Ray container through plan's env;
    without the key the env is as before."""
    from gpubox import config
    from gpubox.detect.configs import RepoFiles
    from gpubox.engines.planners import engine_render
    from gpubox.targets.prepare import blank_selection

    def env(c):
        eng = engine_render(blank_selection(c), c, RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0)
        return model_of(dataclasses.replace(BLANK, env=eng.env))["PrimaryContainer"]["Environment"]

    plain, trusted = env(cfg()), env(cfg(trust_remote_code=True))
    assert {k: v for k, v in trusted.items() if k not in plain} == {
        "GPUBOX_TRUST_REMOTE_CODE": "1",
        "HF_MODULES_CACHE": "/tmp/gpubox-modules",  # noqa: S108
    }
    assert "HF_MODULES_CACHE" in config.RESERVED_ENV_NAMES


def test_a_secret_shaped_user_env_is_refused_at_load_and_lint_is_the_backstop():
    from gpubox.config import load_app_bytes

    text = (
        'v = 3\ndeployment = "my-app-0a1b2c"\napp = "my-app"\nmodel = ""\nrevision = ""\ntarget = "sagemaker"\n'
        '[env]\nMY_API_KEY = "x"\n'
    )
    with pytest.raises(GpuboxError) as e:  # the user's mistake, with the user's fix (Task 2's config._env)
        load_app_bytes(text.encode(), Path("/apps/x/gpubox.toml"))
    assert e.value.code == "bad-config" and "looks like a secret" in e.value.cause
    reqs = render.deploy_requests(dataclasses.replace(BLANK, user_env={"MY_API_KEY": "x"}))
    with pytest.raises(GpuboxError, match="looks like a secret"):  # a library caller that skipped config
        render.lint(reqs, engine=BLANK.engine)


def test_the_entrypoint_is_sm_rayserve_app():
    env = model_of(dataclasses.replace(BLANK, entrypoint="serve:app"))["PrimaryContainer"]["Environment"]
    assert env["SM_RAYSERVE_APP"] == "serve:app"
    assert "SM_RAYSERVE_APP" not in model_of(BLANK)["PrimaryContainer"]["Environment"]


def test_startup_timeout_sets_both_ic_timeouts_and_the_deadline_sums_them():
    ic = next(
        r
        for r in render.deploy_requests(dataclasses.replace(BLANK, startup_s=600))
        if r["kind"] == "inference-component"
    )
    params = ic["request"]["Specification"]["StartupParameters"]
    assert params == {"ModelDataDownloadTimeoutInSeconds": 600, "ContainerStartupHealthCheckTimeoutInSeconds": 600}
    assert render.ic_deadline(ic) == 600 + 600 + render.IC_MARGIN_S


def test_the_bundle_request_carries_its_directory_only_when_it_isnt_app():
    reqs = render.deploy_requests(dataclasses.replace(BLANK, code_dir="src"))
    assert next(r for r in reqs if r["kind"] == "bundle")["request"]["Dir"] == "src"
    # app (every v1/v2 file, and a v 3 file without [code] dir): the request main renders, so a pending plan from the
    # old CLI is not plan-changed and a redeploy changes nothing
    assert "Dir" not in next(r for r in render.deploy_requests(BLANK) if r["kind"] == "bundle")["request"]


def test_startup_timeout_reaches_every_family():
    """Spec 2.2's row: startup_timeout sets both IC timeouts, whatever the engine (vLLM and TEI too)."""
    from gpubox.detect.configs import RepoFiles
    from gpubox.engines.planners import engine_render
    from gpubox.targets.prepare import blank_selection
    from tests.unit.test_multi_gpu import CHAT, SMALL, cfg as vllm_cfg, files

    ray = engine_render(
        blank_selection(cfg()), cfg(startup_timeout_s=1200), RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0
    )
    vllm = engine_render(
        CHAT, vllm_cfg(startup_timeout_s=1200), files(SMALL), instance="ml.g6.xlarge", weights_bytes=1_500_000_000
    )
    assert (ray.startup_s, vllm.startup_s) == (1200, 1200)
    assert (
        engine_render(CHAT, vllm_cfg(), files(SMALL), instance="ml.g6.xlarge", weights_bytes=1_500_000_000).startup_s
        == render.STARTUP_BY_ENGINE["vllm"]
    )


def cfg(**kw):
    return AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="",
        revision="",
        template="",
        target=TargetName.SAGEMAKER,
        v=3,
        **kw,
    )


def test_code_root_and_entrypoint_follow_the_table(tmp_path: Path):
    (tmp_path / "src").mkdir()
    c = cfg(code=CodeConfig(dir="src", entrypoint="serve:app"))
    assert code_root(c, tmp_path) == tmp_path / "src"
    assert entrypoint_for(c, tmp_path / "src") == "serve:app"
    assert entrypoint_for(cfg(), tmp_path / "src") == "deployment:app"  # no config.yaml: the spec default
    (tmp_path / "src" / "config.yaml").write_text("applications: []\n")
    assert entrypoint_for(cfg(), tmp_path / "src") is None  # the Ray image reads config.yaml itself
    with pytest.raises(GpuboxError) as e:
        entrypoint_for(c, tmp_path / "src")
    assert e.value.code == "entrypoint-and-config"


@pytest.mark.parametrize(
    "runtime_env",
    [
        "    runtime_env:\n      pip: [x]\n",  # block style
        "    runtime_env: {pip: [x]}\n",  # flow style, which a line regex misses
        '    runtime_env:\n      "uv": [x]\n',  # a quoted key
        "    runtime_env: {conda: env}\n",
        "    runtime_env:\n      working_dir: s3://bucket/code.zip\n",
        "    runtime_env:\n      py_modules: [s3://bucket/m.zip]\n",
        "    runtime_env:\n      image_uri: registry.example/img:1\n",  # swaps the image the copy runs
        "    runtime_env: &e {pip: [x]}\n    other: *e\n",  # through an anchor
    ],
)
def test_a_config_yaml_that_installs_at_start_is_refused(tmp_path: Path, runtime_env):
    (tmp_path / "config.yaml").write_text("applications:\n  - name: app\n" + runtime_env)
    with pytest.raises(GpuboxError) as e:
        entrypoint_for(cfg(), tmp_path)
    assert e.value.code == "config-installs-at-start"


def test_a_config_yaml_with_env_vars_and_a_user_config_uv_key_is_kept(tmp_path: Path):
    (tmp_path / "config.yaml").write_text(
        "applications:\n  - name: app\n    import_path: deployment:app\n"
        "    runtime_env:\n      env_vars: {LOG_LEVEL: info}\n"
        "    deployments:\n      - name: D\n        user_config: {uv: 1, pip: 2}\n"  # not a runtime_env: kept
    )
    assert entrypoint_for(cfg(), tmp_path) is None


def test_a_config_yaml_gpubox_cant_read_is_refused(tmp_path: Path):
    (tmp_path / "config.yaml").write_text("applications: [\n")
    with pytest.raises(GpuboxError) as e:
        entrypoint_for(cfg(), tmp_path)
    assert e.value.code == "config-yaml-invalid"


def test_a_v2_file_renders_as_today_with_no_entrypoint_and_no_config_check(tmp_path: Path):
    """Review Focus 3: a v1/v2 file keeps today's render (no SM_RAYSERVE_APP: the image runs config.yaml, else
    deployment:app) and today's behaviour (its runtime_env may still pip-install, the network open)."""
    (tmp_path / "config.yaml").write_text("applications:\n  - name: app\n    runtime_env:\n      pip: [x]\n")
    assert entrypoint_for(dataclasses.replace(cfg(), v=2), tmp_path) is None
    assert entrypoint_for(dataclasses.replace(cfg(), v=2), tmp_path / "nothing") is None


def test_a_missing_code_dir_is_refused(tmp_path: Path):
    with pytest.raises(GpuboxError) as e:
        code_root(cfg(code=CodeConfig(dir="nope")), tmp_path)
    assert e.value.code == "no-app"


SMOKE = {"content_type": "application/json", "custom_attributes": "route=/predict", "body_base64": ""}


def test_a_code_dir_whose_code_uses_the_runtime_without_its_copy_is_refused_before_aws(tmp_path: Path):
    """The runtime checks read the code dir (and the entrypoint's module), not app/: a copy that can't import
    gpubox_serve never deploys to bill until the start bound runs out."""
    from gpubox.detect.configs import RepoFiles
    from gpubox.targets.prepare import blank_selection, ray_bundle

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "deployment.py").write_text("from gpubox_serve.ingress import Runtime\n")
    c = cfg(code=CodeConfig(dir="src"))
    with pytest.raises(GpuboxError) as e:
        ray_bundle(blank_selection(c), c, RepoFiles.EMPTY, tmp_path, SMOKE)
    assert e.value.code == "runtime-missing" and "src/gpubox_serve/" in e.value.cause
    (tmp_path / "src" / "deployment.py").write_text("app = None\n")
    (tmp_path / "src" / "serve.py").write_text("from gpubox_serve.ingress import Runtime\n")
    c = cfg(code=CodeConfig(dir="src", entrypoint="serve:app"))
    with pytest.raises(GpuboxError) as e:  # the module the entrypoint names is the one read
        ray_bundle(blank_selection(c), c, RepoFiles.EMPTY, tmp_path, SMOKE)
    assert e.value.code == "runtime-missing" and "src/serve.py" in e.value.cause


def test_the_startup_line_names_the_start_bound_and_an_older_plan_has_none():
    from tests.unit.test_plan_engine_lines import DOC

    eng = {**DOC["engine"], "startup_s": 1200, "start_bound_min": 45}
    lines = EngineCard.of({**DOC, "engine": eng}).lines()
    assert (
        "timeout:  a copy not started in 20 min has failed; at worst it bills 45 min before gpubox reports it" in lines
    )
    assert not [x for x in EngineCard.of(DOC).lines() if x.startswith("timeout:")]


def test_engine_doc_carries_the_start_bound():
    from gpubox.detect.configs import RepoFiles
    from gpubox.engines.planners import engine_render
    from gpubox.targets.prepare import blank_selection
    from gpubox.targets.sagemaker.target import engine_doc

    eng = engine_render(
        blank_selection(cfg()), cfg(startup_timeout_s=600), RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0
    )
    doc = engine_doc(eng, blank_selection(cfg()))
    assert (doc["startup_s"], doc["start_bound_min"]) == (600, 25)  # 2 * 600 + 300 s


def test_env_and_code_tables_are_refused_for_an_engine_family():
    from dataclasses import replace

    from gpubox.targets.prepare import prepare
    from tests.unit.test_sagemaker_target_paths import ctx, hero_cfg

    found = _tei_detection()
    base = replace(hero_cfg(), invoke=None)
    for c, code in (
        (replace(base, env={"LOG_LEVEL": "info"}), "env-not-for-engine"),
        (replace(base, code=CodeConfig()), "code-not-for-engine"),
    ):
        with pytest.raises(GpuboxError) as e:
            prepare(ctx("deploy", c, found))
        assert e.value.code == code


def test_network_open_is_refused_for_an_engine_family():
    from dataclasses import replace

    from gpubox.targets.prepare import prepare
    from tests.unit.test_sagemaker_target_paths import ctx, hero_cfg

    c = replace(hero_cfg(), invoke=None, network="open")
    with pytest.raises(GpuboxError) as e:
        prepare(ctx("deploy", c, _tei_detection()))
    assert e.value.code == "network-open-engine"


def _tei_detection():
    import json

    from gpubox.detect.configs import parse
    from tests.unit.test_sagemaker_target_paths import Detection, _detection, replace_meta

    config = {"architectures": ["BertModel"], "model_type": "bert", "torch_dtype": "float32"}
    f = parse(
        {"config.json", "1_Pooling/config.json", "tokenizer.json", "model.safetensors"},
        {
            "config.json": json.dumps(config).encode(),
            "1_Pooling/config.json": json.dumps({"pooling_mode_cls_token": True}).encode(),
        },
    )
    listing = (
        ("config.json", 1),
        ("model.safetensors", 133_000_000),
        ("1_Pooling/config.json", 1),
        ("tokenizer.json", 1),
    )
    return Detection(
        meta=replace_meta(_detection("feature-extraction", 133_000_000).meta, files=listing),
        task="feature-extraction",
        accelerator="cpu",
        files=f,
    )


def test_a_symlinked_code_dir_is_refused_bundle_symlink_naming_it(tmp_path: Path):
    from gpubox.detect.configs import RepoFiles
    from gpubox.targets.prepare import blank_selection, ray_bundle

    real = tmp_path / "elsewhere"
    real.mkdir()
    (real / "deployment.py").write_text("app = None\n")
    c = cfg(code=CodeConfig(dir="src"))
    for target in (real, tmp_path / "dangling"):  # a link to a folder, and a dangling one
        link = tmp_path / "src"
        link.symlink_to(target, target_is_directory=True)
        with pytest.raises(GpuboxError) as e:
            ray_bundle(blank_selection(c), c, RepoFiles.EMPTY, tmp_path, SMOKE)
        assert e.value.code == "bundle-symlink" and e.value.cause == "src/ is a symlink"
        link.unlink()


def test_a_library_callers_sm_rayserve_app_in_user_env_is_refused():
    inp = dataclasses.replace(BLANK, entrypoint="serve:app", user_env={"SM_RAYSERVE_APP": "evil:app"})
    with pytest.raises(ValueError, match="SM_RAYSERVE_APP"):
        model_of(inp)


def test_the_card_and_the_busy_text_round_the_start_bound_the_same_way():
    from gpubox.detect.configs import RepoFiles
    from gpubox.engines.planners import engine_render
    from gpubox.errors import GpuboxError as Err
    from gpubox.targets.prepare import blank_selection
    from gpubox.targets.sagemaker.target import engine_doc
    from tests.unit.test_sagemaker_render import Live, reconcile

    c = cfg(startup_timeout_s=601)
    eng = engine_render(blank_selection(c), c, RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0)
    card = engine_doc(eng, blank_selection(c))["start_bound_min"]
    reqs = render.deploy_requests(dataclasses.replace(BLANK, startup_s=601))
    ic = next(r for r in reqs if r["kind"] == "inference-component")
    assert card == render.start_bound_min(render.ic_deadline(ic)) == 26  # 1502 s, up
    live = Live(endpoint_config=reqs[3]["name"], endpoint_status="InService", ic_model="x", ic_status="Creating")
    with pytest.raises(Err) as e:
        reconcile(reqs, live)
    assert f"more than {card} min" in e.value.fix


def pipeline(tmp_path: Path, deps: str) -> Path:
    (tmp_path / "app").mkdir(parents=True)
    (tmp_path / "app" / "config.yaml").write_text(
        f"applications:\n  - name: a\n    import_path: deployment:app\n    deployments:\n{deps}"
    )
    return tmp_path / "app"


def test_a_pipeline_apps_own_scaling_is_named_and_must_fit_the_copy(tmp_path: Path):
    """F1: Serve scales each listed deployment inside the copy; the plan names each one's bounds (Serve's defaults where
    unset) and refuses replicas whose literal num_gpus or num_cpus can't all fit the copy's IC."""
    ic = render.gpu_ic("ml.g6.xlarge")  # one GPU, 2 cores
    fits = pipeline(
        tmp_path / "fits",
        "      - {name: Embed, autoscaling_config: {min_replicas: 0, max_replicas: 2},"
        " ray_actor_options: {num_gpus: 0.25}}\n      - {name: Rerank, ray_actor_options: {num_gpus: 0.5}}\n"
        "      - {name: Ingress, num_replicas: auto, ray_actor_options: {num_cpus: 0}}\n",
    )
    lines = pipeline_fit(cfg(), fits, ic)
    assert [w["code"] for w in lines] == ["pipeline-replicas"] * 3
    assert [w["message"].split(" replicas")[0] for w in lines] == [
        "Serve deployment Embed: 0 to 2",
        "Serve deployment Rerank: 1 to 1",
        "Serve deployment Ingress: 1 to 100",
    ]
    over = pipeline(
        tmp_path / "over",
        "      - {name: Embed, autoscaling_config: {max_replicas: 3},"
        " ray_actor_options: {num_gpus: 0.5, num_cpus: 1}}\n",
    )
    with pytest.raises(GpuboxError) as e:
        pipeline_fit(cfg(), over, ic)
    assert e.value.code == "pipeline-dont-fit" and "1.5 num_gpus (the copy has 1) and 3 num_cpus" in e.value.cause
    plain = pipeline(tmp_path / "plain", "      - {name: Embed, ray_actor_options: {num_gpus: 4}}\n")
    assert pipeline_fit(cfg(), plain, ic) == []  # none scales on its own: nothing changes
    assert (
        pipeline_fit(cfg(), tmp_path / "none", ic) == []
        and pipeline_fit(dataclasses.replace(cfg(), v=2), over, ic) == []
    )

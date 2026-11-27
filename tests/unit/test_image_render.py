"""An own image's render (spec 3.3): weights primary at /opt/ml/model with no [code] dir, no data cache (spike K2);
SAGEMAKER_* env allowed and every other security setting refused, as on any container; [env] never overrides gpubox's
own names; isolation per network, on both bodies; the digest in the Model, so a moved tag is a new plan."""

import dataclasses
from typing import Any

import pytest

from gpubox import plan
from gpubox.card import view as card_view
from gpubox.card.lines import EngineCard
from gpubox.config import AppConfig, CodeConfig, TargetName
from gpubox.errors import GpuboxError
from gpubox.targets.prepare import image_selection, isolated_for
from gpubox.targets.sagemaker import own_image as oi, render
from gpubox.targets.sagemaker.aws import Stack
from gpubox.targets.sagemaker.target import check_stack_isolation, image_render
from tests.harness.helpers import BLANK
from tests.unit.test_own_image import D1, D2, DJL, URI, config

PINNED = oi.Pinned(oi.parse(URI), D1, 1, None, config(Entrypoint=["/serve"]), ())


def image_inputs(digest=D1, **kw):
    p = dataclasses.replace(PINNED, digest=digest)
    fields: dict[str, Any] = {
        "model": "org/m",
        "revision": "a" * 40,
        "weights_files": ("model.safetensors",),
        "engine": oi.engine_for(p, "ml.c6i.xlarge", ""),
        "bundle_sha256": None,
        "user_env": {"SAGEMAKER_MODEL_SERVER_WORKERS": "2"},
        "isolated": True,
    }
    return dataclasses.replace(BLANK, **{**fields, **kw})


def test_weights_are_the_primary_source_and_the_image_is_pinned():
    reqs = render.deploy_requests(image_inputs())
    c = next(r for r in reqs if r["kind"] == "model")["request"]["PrimaryContainer"]
    assert c["Image"] == "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server@" + D1
    assert c["ModelDataSource"]["S3DataSource"]["S3DataType"] == "S3Prefix"
    assert "AdditionalModelDataSources" not in c
    assert (
        c["Environment"]["GPUBOX_WEIGHTS"] == "/opt/ml/model"
        and c["Environment"]["SAGEMAKER_MODEL_SERVER_WORKERS"] == "2"
    )
    ic = next(r for r in reqs if r["kind"] == "inference-component")["request"]["Specification"]
    assert ic["DataCacheConfig"] == {"EnableCaching": False}  # spike K2: no IC caches
    render.lint(reqs, engine=image_inputs().engine)
    render.validate(reqs)


def test_a_moved_tag_is_another_plan():
    a = plan.hashed_requests(render.deploy_requests(image_inputs(D1)))
    b = plan.hashed_requests(render.deploy_requests(image_inputs(D2)))
    assert a != b  # Review Focus 5: the approval's re-render pins the new digest, so its hash differs: plan-changed


SETTINGS = ["VLLM_SERVER_DEV_MODE", "TRUST_REMOTE_CODE", "PROCESS_COUNT", "SM_VLLM_TRUST_REMOTE_CODE"]


@pytest.mark.parametrize("name", SETTINGS)
def test_an_image_gets_the_security_settings_lint_but_for_sagemaker_env(name):
    # spec 2.3 frees SAGEMAKER_* (and PYTHONPATH, which FORBIDDEN_ENV never names) for an image, nothing else; config
    # refuses these first with a user's fix (Task 2), so this is render.lint's backstop for a library caller
    inp = image_inputs(user_env={"SAGEMAKER_MODEL_SERVER_WORKERS": "2", "PYTHONPATH": "/srv", name: "1"})
    with pytest.raises(GpuboxError) as e:
        render.lint(render.deploy_requests(inp), engine=inp.engine)
    assert e.value.code == "lint" and name in e.value.cause


def test_an_aws_dlc_gets_the_same_security_settings_lint():
    # "image checks skipped" (decisions-2026-10-16) is the image config's contract checks, never gpubox's env lint
    dlc = oi.engine_for(oi.pin(None, oi.parse(DJL)), "ml.c6i.xlarge", "")
    for name in SETTINGS:
        inp = image_inputs(engine=dlc, user_env={name: "1"})
        with pytest.raises(GpuboxError) as e:
            render.lint(render.deploy_requests(inp), engine=inp.engine)
        assert e.value.code == "lint" and name in e.value.cause, name
    ok = image_inputs(engine=dlc)  # SAGEMAKER_MODEL_SERVER_WORKERS: spec 2.3's own example is AWS's inference toolkit
    render.lint(render.deploy_requests(ok), engine=ok.engine)


@pytest.mark.parametrize("name", ["HF_HUB_OFFLINE", "GPUBOX_MODEL_ID", "GPUBOX_WEIGHTS"])
def test_an_images_env_never_overrides_gpuboxs_own(name):
    # as the Ray branch (Task 4's test_user_env_never_overrides_gpuboxs_env); config refuses these names first
    # (GPUBOX_* for every app, config.IMAGE_ENV_NAMES for an image), so a clash here is a library caller's bug
    with pytest.raises(ValueError, match=name):
        render.deploy_requests(image_inputs(user_env={name: "0"}))


@pytest.mark.parametrize(("network", "want"), [("", True), ("isolated", True), ("open", None)])
def test_an_image_app_renders_its_network_on_the_model_and_the_endpoint_config(tmp_path, network, want):
    # the image path's twin of test_network.py's blank-app test: through image_render, as plan_deploy wires it
    cfg = AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="org/m",
        revision="a" * 40,
        template="",
        target=TargetName.SAGEMAKER,
        v=3,
        image=URI,
        network=network,
    )
    iso = isolated_for(image_selection(cfg), tmp_path, cfg)
    eng = image_render(PINNED, cfg, instance="ml.c6i.xlarge", isolated=iso)
    reqs = render.deploy_requests(image_inputs(engine=eng.engine, ic=eng.ic, isolated=eng.isolated))
    got = [
        next(r for r in reqs if r["kind"] == k)["request"].get("EnableNetworkIsolation")
        for k in ("model", "endpoint-config")
    ]
    assert got == [want, want]
    render.lint(reqs, engine=eng.engine)


def image_cfg(**kw):
    base: dict[str, Any] = {
        "deployment": "my-app-0a1b2c",
        "app": "my-app",
        "model": "org/m",
        "revision": "a" * 40,
        "template": "",
        "target": "sagemaker",
        "v": 3,
        "image": URI,
    }
    return AppConfig(**{**base, **kw})


def image_ctx(cfg, files=(("config.json", 5), ("model.safetensors", 100), ("handler.py", 7))):
    from gpubox.config import UserConfig
    from gpubox.detect import Detection
    from gpubox.detect.hub import HubMeta
    from gpubox.targets.base import PlanContext

    meta = HubMeta(
        repo="org/m",
        sha="a" * 40,
        library_name=None,
        pipeline_tag=None,
        architectures=(),
        tags=(),
        gated=False,
        files=files,
    )
    return PlanContext("deploy", cfg, UserConfig(), "us-east-1", Detection(meta=meta, task=None, accelerator="cpu"))


def test_prepare_stages_no_repo_code_and_bundles_only_a_code_dir(gpubox_home, tmp_path):
    from gpubox import state
    from gpubox.targets.prepare import prepare

    app = tmp_path / "app-dir"
    (app / "app").mkdir(parents=True)
    (app / "app" / "serve.py").write_text("x = 1\n")
    state.put_deployment("my-app-0a1b2c", {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    p = prepare(image_ctx(image_cfg()))
    assert (p.sel.task, p.sel.engine, p.sel.accelerator) == ("custom", "image", "cpu")
    assert p.bundle is None and p.deps is None  # no [code]: no bundle, nothing vendored, no written-code gate
    assert [n for n, _ in p.selected] == ["config.json", "model.safetensors"]  # handler.py is code: not staged
    assert p.contract is not None and p.contract.engine == "image" and p.contract.routes[0].path == "/predict"
    q = prepare(image_ctx(image_cfg(code=CodeConfig())))
    assert q.bundle is not None and "contract.json" in q.bundle.files
    gpu = image_selection(image_cfg(instance_type="ml.g6.xlarge"))
    assert gpu.accelerator == "gpu"


def test_an_image_plan_says_what_it_pinned(gpubox_home, tmp_path):
    from gpubox.engines import images
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.target import Picked, engine_doc, finish

    cfg = image_cfg()
    ctx = image_ctx(cfg)
    sel = image_selection(cfg)
    eng = image_render(PINNED, cfg, instance="ml.c6i.xlarge", isolated=True)
    inp = dataclasses.replace(image_inputs(), engine=eng.engine, ic=eng.ic, startup_s=eng.startup_s)
    reqs = render.deploy_requests(inp)
    smoke = {"body_base64": "e30=", "content_type": "application/json"}
    pinned = dataclasses.replace(PINNED, size=2 * 10**9, pushed_at="2026-10-16 10:00:00+00:00")
    from gpubox.contracts import catalog

    prepared = DeployPrepared(
        sel,
        ctx.detection.files,
        tmp_path,
        smoke,
        None,
        [("model.safetensors", 100)],
        100,
        catalog.load().contract("custom", "image", deployment=cfg.deployment),
    )
    got = finish(ctx, prepared, eng, reqs, {"region": "us-east-1"}, Picked("ml.c6i.xlarge", image=pinned))
    codes = [w["code"] for w in got.warnings]
    assert codes[-2:] == ["image-shared-role", "image-keep-digest"], codes
    assert "network-open" not in codes  # isolated by default (v 3): the image keeps the guard's isolation
    assert got.engine is not None
    doc = got.engine["image"]
    assert doc["uri"] == pinned.uri and doc["tag"] == "v3" and doc["bytes"] == 2 * 10**9 and doc["checked"] is True
    assert engine_doc(eng, sel)["family"] == "image" and "image" not in engine_doc(eng, sel)
    assert images.lock()["sagemaker"]  # the lock is untouched: an own image is never an entry in it
    shown = EngineCard.of({"engine": got.engine, "selection": got.selection, "contract": got.contract}).lines()
    want = "image:    gpubox/my-server@" + D1[:19] + " (tag v3, pushed 2026-10-16, 2.0 GB); patching it is yours"
    assert want in shown


def test_an_aws_dlc_is_isolated_by_default_and_honours_the_bootstrap_guard(tmp_path):
    cfg = AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="",
        revision="",
        template="",
        target=TargetName.SAGEMAKER,
        v=3,
        image=DJL,
    )
    iso = isolated_for(image_selection(cfg), tmp_path, cfg)
    assert iso is True
    p = oi.pin(None, oi.parse(DJL))
    eng = image_render(p, cfg, instance="ml.c6i.xlarge", isolated=iso)
    reqs = render.deploy_requests(image_inputs(engine=eng.engine, ic=eng.ic, isolated=eng.isolated))
    assert [
        next(r for r in reqs if r["kind"] == k)["request"].get("EnableNetworkIsolation")
        for k in ("model", "endpoint-config")
    ] == [True, True]
    open_cfg = dataclasses.replace(cfg, network="open")
    guard = Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        "gpubox-123456789012-us-east-1",
        "0.10.0-draft",
        parameters={"RequireNetworkIsolation": "true"},
    )
    check_stack_isolation(guard, cfg, isolated=iso)
    with pytest.raises(GpuboxError) as e:
        check_stack_isolation(guard, open_cfg, isolated=isolated_for(image_selection(open_cfg), tmp_path, open_cfg))
    assert e.value.code == "network-required-by-stack"


def test_image_unsupported_reaches_the_plan_warnings_and_the_card_like_shared_role(tmp_path):
    from gpubox.contracts import catalog
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.target import Picked, finish

    cfg = image_cfg(image=DJL, model="", revision="")
    ctx = image_ctx(cfg)
    sel = image_selection(cfg)
    pinned = oi.pin(None, oi.parse(DJL))
    eng = image_render(pinned, cfg, instance="ml.c6i.xlarge", isolated=True)
    inp = dataclasses.replace(image_inputs(), engine=eng.engine, ic=eng.ic, startup_s=eng.startup_s)
    smoke = {"body_base64": "e30=", "content_type": "application/json"}
    prepared = DeployPrepared(
        sel,
        ctx.detection.files,
        tmp_path,
        smoke,
        None,
        [],
        0,
        catalog.load().contract("custom", "image", deployment=cfg.deployment),
    )
    got = finish(
        ctx, prepared, eng, render.deploy_requests(inp), {"region": "us-east-1"}, Picked("ml.c6i.xlarge", image=pinned)
    )
    codes = [w["code"] for w in got.warnings]  # plan --json's `warnings` is list(tp.warnings)
    assert codes[-2:] == ["image-shared-role", "image-unsupported"], codes
    assert "image-keep-digest" not in codes
    # the card's lines, as gpubox approve and the consent page show
    notes = card_view.card_notes({"warnings": got.warnings})
    assert any(n.startswith("warning image-unsupported:") for n in notes), notes

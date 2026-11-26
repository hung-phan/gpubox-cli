"""network (deployment spec 2.2, 7.1; ruling R4): v 3 files are isolated unless they ask for open; v1 and v2 files keep
today's rule (prepare.isolated_for: custom and online-pip apps keep the network)."""

import dataclasses

import pytest

from gpubox.card.lines import EngineCard
from gpubox.config import AppConfig, TargetName
from gpubox.detect.configs import RepoFiles
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.targets.prepare import blank_selection, isolated_for
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import Stack
from gpubox.targets.sagemaker.plan_warnings import OPEN_WARNING
from gpubox.targets.sagemaker.target import check_stack_isolation
from tests.harness.helpers import BLANK

V3 = AppConfig(
    deployment="my-app-0a1b2c", app="my-app", model="", revision="", template="", target=TargetName.SAGEMAKER, v=3
)


@pytest.mark.parametrize(("network", "isolated"), [("", True), ("isolated", True), ("open", False)])
def test_v3_custom_code_is_isolated_unless_it_asks(tmp_path, network, isolated):
    cfg = dataclasses.replace(V3, network=network)
    assert isolated_for(blank_selection(cfg), tmp_path, cfg) is isolated


def test_v2_custom_code_keeps_todays_open_network(tmp_path):
    cfg = dataclasses.replace(V3, v=2)
    assert isolated_for(blank_selection(cfg), tmp_path, cfg) is False  # Review Focus 3: v2 behaviour unchanged


@pytest.mark.parametrize(("listed", "isolated"), [("tabulate==0.9.0\n", False), ("# nothing listed\n", True)])
def test_v2_catalog_app_with_code_requirements_keeps_the_network(tmp_path, listed, isolated):
    # Review Focus 3's network half (the plan and bundle half: Task 6's test_v2_pip_at_start.py): a v1/v2 Ray catalog
    # app whose app/code/requirements.txt lists a package pip-installs at start, so it keeps egress, as today
    (tmp_path / "app" / "code").mkdir(parents=True)
    (tmp_path / "app" / "code" / "requirements.txt").write_text(listed)
    cfg = dataclasses.replace(V3, v=2)
    catalog = dataclasses.replace(blank_selection(cfg), task="token-classification")
    assert isolated_for(catalog, tmp_path, cfg) is isolated
    assert isolated_for(catalog, tmp_path, dataclasses.replace(cfg, v=3)) is True  # v 3 vendors: no egress needed


def rendered_isolation(cfg, where) -> list:
    """EnableNetworkIsolation on the Model and the endpoint config as plan_deploy wires them: engine_render's flag into
    render.Inputs, then deploy_requests (None: the field is absent, so the container has egress)."""
    eng = engine_render(
        blank_selection(cfg), cfg, RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0, where=where
    )
    reqs = render.deploy_requests(
        dataclasses.replace(BLANK, engine=eng.engine, env=eng.env, ic=eng.ic, isolated=eng.isolated)
    )
    return [
        next(r for r in reqs if r["kind"] == k)["request"].get("EnableNetworkIsolation")
        for k in ("model", "endpoint-config")
    ]


@pytest.mark.parametrize(
    ("network", "v", "want"),
    [("", 3, [True, True]), ("open", 3, [None, None]), ("", 2, [None, None]), ("", 1, [None, None])],
)
def test_a_v3_blank_app_renders_isolated_on_the_model_and_the_endpoint_config(tmp_path, network, v, want):
    # render.lint checks isolation only for ENGINE_FAMILIES, so a call site that dropped cfg would pass make test and
    # show only in Task 20's T2; this pins the render itself (the image path's twin: Task 13's test_image_render.py)
    assert rendered_isolation(dataclasses.replace(V3, network=network, v=v), tmp_path) == want


def test_the_open_warning_names_everything_the_shared_role_reaches():
    says = OPEN_WARNING["message"]
    assert "weights, bundles and deps" in says and "gpubox/* image" in says and "SageMaker log group" in says


def _warnings(tmp_path, cfg) -> list[dict]:
    from gpubox.contracts import catalog
    from gpubox.targets.sagemaker.plan_warnings import plan_warnings

    sel = blank_selection(cfg)
    eng = engine_render(sel, cfg, RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0, where=tmp_path)
    contract = catalog.load().contract("chat", "vllm", deployment="d", models=("d",))
    return plan_warnings("d", sel, eng, "ml.c6i.xlarge", [], contract, {}, region="us-east-1", goal="balanced", v=cfg.v)


@pytest.mark.parametrize(("network", "warned"), [("", False), ("open", True)])
def test_plan_warnings_carry_network_open_only_for_an_open_render(tmp_path, network, warned):
    got = _warnings(tmp_path, dataclasses.replace(V3, network=network))
    assert any(w["code"] == "network-open" for w in got) is warned


@pytest.mark.parametrize("v", [1, 2])
def test_the_open_warning_for_a_v1_or_v2_file_names_a_fix_it_can_act_on(tmp_path, v):
    (w,) = [w for w in _warnings(tmp_path, dataclasses.replace(V3, v=v)) if w["code"] == "network-open"]
    assert "gpubox init --upgrade" in w["message"] and "Leave network unset" not in w["message"]
    (w3,) = [w for w in _warnings(tmp_path, dataclasses.replace(V3, network="open")) if w["code"] == "network-open"]
    assert w3["message"].endswith("Leave network unset for no egress")


@pytest.mark.parametrize(
    ("network", "words"), [("", "network isolated (no egress)"), ("open", "network open (egress)")]
)
def test_the_engine_line_and_plan_json_agree_with_the_render(tmp_path, network, words):
    from gpubox.targets.sagemaker.target import engine_doc

    cfg = dataclasses.replace(V3, network=network)
    sel = blank_selection(cfg)
    eng = engine_render(sel, cfg, RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0, where=tmp_path)
    doc = engine_doc(eng, sel)
    assert doc["network"] == ("open" if network else "isolated")
    line = next(x for x in EngineCard.of({"engine": doc}).lines() if x.startswith("engine:"))
    assert words in line


def stack(**params):
    return Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        "gpubox-123456789012-us-east-1",
        "0.10.0-draft",
        parameters=dict(params),
    )


@pytest.mark.parametrize("params", [{}, {"RequireNetworkIsolation": "false"}, {"RequireNetworkIsolation": "true"}])
def test_an_isolated_render_passes_any_stack(params):
    check_stack_isolation(stack(**params), V3, isolated=True)


@pytest.mark.parametrize("params", [{}, {"RequireNetworkIsolation": "false"}])
def test_an_open_render_passes_a_stack_without_the_guard(params):
    check_stack_isolation(stack(**params), dataclasses.replace(V3, network="open"), isolated=False)


@pytest.mark.parametrize(
    ("cfg", "fix"),
    [
        (dataclasses.replace(V3, network="open"), 'remove network = "open" from gpubox.toml'),
        (dataclasses.replace(V3, v=2), "gpubox init --upgrade"),  # a v2 custom app: open by today's rule, no key
    ],
)
def test_the_guard_refuses_an_open_render_with_the_fix_its_version_needs(cfg, fix):
    with pytest.raises(GpuboxError) as e:
        check_stack_isolation(stack(RequireNetworkIsolation="true"), cfg, isolated=False)
    assert e.value.code == "network-required-by-stack" and fix in e.value.fix
    assert "new Models and endpoint configs" in e.value.cause
    if cfg.v < 3:
        assert "app/code/requirements.txt" in e.value.fix and 'network = "open"' not in e.value.fix


@pytest.mark.parametrize("isolated", [True, False])
def test_the_guard_hands_back_the_one_flag_plan_renders_with(isolated):
    """plan_deploy's iso is the guard's answer (check_stack_isolation returns what it passed), so the refusal and
    engine_render's and the image path's isolation can't disagree."""
    cfg = V3 if isolated else dataclasses.replace(V3, network="open")
    assert check_stack_isolation(stack(), cfg, isolated=isolated) is isolated


def test_engine_render_takes_plans_isolation_over_its_own(tmp_path):
    """Task 12: plan computes the flag once (isolated_for) for the stack's refusal and passes it down, so the render
    can't disagree with the refusal. A v 3 open file would render open by itself; plan's value wins."""
    cfg = dataclasses.replace(V3, network="open")
    sel = blank_selection(cfg)
    kwargs = {"instance": "ml.c6i.xlarge", "weights_bytes": 0, "where": tmp_path}
    assert engine_render(sel, cfg, RepoFiles.EMPTY, **kwargs).isolated is False  # None: isolated_for decides
    assert engine_render(sel, cfg, RepoFiles.EMPTY, isolated=True, **kwargs).isolated is True
    assert engine_render(sel, V3, RepoFiles.EMPTY, isolated=False, **kwargs).isolated is False

"""The SageMaker target's refusals that stop before any AWS call (target.py), and resources.describe's guard on a kind
it has no reader for. Real plan contexts, a real ledger, consent store and events file in a private HOME, and
botocore's own config parser; no AWS call is made (the offline guard has cleared every credential)."""

import json

import boto3
import pytest
from botocore.exceptions import ConfigParseError, NoCredentialsError

from gpubox import instances, state, targets
from gpubox.config import APP_FILE, AppConfig, TargetName, UserConfig, write_app
from gpubox.detect import Detection
from gpubox.detect.hub import HubMeta
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ledger import Ledger
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker import resources
from gpubox.targets.sagemaker.aws import Aws, Stack
from gpubox.targets.sagemaker.lifecycle import plan_lifecycle
from gpubox.targets.sagemaker.render import ResourceNames, delete_request
from gpubox.targets.sagemaker.target import SageMakerTarget, _not_applied
from gpubox.templates.render import render_app
from tests.harness.helpers import PLANTS, SLOW_VIEW, deployed, printable, sample_doc

DEP = "gliner2-base-v1-5e7d1a"
HERO = "fastino/gliner2-base-v1"
SHA = "f9634218e53580c56edf0de97ca1a7d3f1c2354e"


def hero_cfg(model: str = HERO, instance_type: str | None = None) -> AppConfig:
    return AppConfig(
        deployment=DEP,
        app="gliner2-base-v1",
        model=model,
        revision=SHA,
        template="gliner2",  # provenance only: nothing in plan reads it
        target=TargetName.SAGEMAKER,
        region="us-east-1",
        instance_type=instance_type,
    )


def hero_detection() -> Detection:
    meta = HubMeta(
        repo=HERO,
        sha=SHA,
        library_name="gliner2",
        pipeline_tag=None,
        architectures=(),
        tags=(),
        gated=False,
        files=(("config.json", 236), ("model.safetensors", 833938108)),
    )
    return Detection(meta=meta, task=None, accelerator="cpu")


def ctx(command: str, cfg: AppConfig | None = None, detection: Detection | None = None) -> PlanContext:
    return PlanContext(
        command=command, app=cfg or hero_cfg(), user=UserConfig(), region="us-east-1", detection=detection
    )


def emitter() -> Emitter:
    return Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)


def test_a_model_with_no_detection_stops_before_any_aws_call():
    """a model but no Hub detection: make_plan detects only for deploy with a model"""
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx("deploy", hero_cfg(model=HERO), None))
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "no-detection", 10)
    assert e.value.fix == "plan through gpubox plan or targets.make_plan, which reads the Hub for a model"


def _detection(task, size, files=None) -> Detection:
    meta = HubMeta(
        repo=HERO,
        sha=SHA,
        library_name="any-library",
        pipeline_tag=task,
        architectures=(),
        tags=(),
        gated=False,
        files=files or (("config.json", 1), ("model.safetensors", size)),
    )
    return Detection(meta=meta, task=task, accelerator="cpu")


def test_a_deploy_plan_selects_the_engine_before_any_aws_call(gpubox_home, tmp_path):
    """Task 10: the task and engine come from the Hub files before any AWS call (prepare): a vLLM or TEI deployment
    stages no code file and builds no bundle; the instance candidates come from the selection's accelerator (no
    instance_candidates: plan_deploy reads sel.accelerator). A Ray app keeps the N7 gate and its bundle."""
    from gpubox.detect.configs import parse
    from gpubox.targets.prepare import prepare

    app = tmp_path / "app-dir"
    app.mkdir()
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    config = {"architectures": ["BertModel"], "model_type": "bert", "torch_dtype": "float32"}
    pooling = {"pooling_mode_cls_token": True}
    files = parse(
        {"config.json", "1_Pooling/config.json", "tokenizer.json", "model.safetensors"},
        {"config.json": json.dumps(config).encode(), "1_Pooling/config.json": json.dumps(pooling).encode()},
    )
    listing = (
        ("config.json", 1),
        ("model.safetensors", 133_000_000),
        ("model.py", 1),
        ("1_Pooling/config.json", 1),
        ("tokenizer.json", 1),
    )
    found = Detection(
        meta=replace_meta(_detection("feature-extraction", 133_000_000).meta, files=listing),
        task="feature-extraction",
        accelerator="cpu",
        files=files,
    )
    cfg = hero_cfg()
    cfg.invoke = None
    p = prepare(ctx("deploy", cfg, found))
    assert (p.sel.engine, p.sel.accelerator, p.bundle) == ("tei", "cpu", None)
    assert "model.py" not in [n for n, _ in p.selected] and p.size == 133_000_003
    from gpubox.templates.render import skeleton_sha256

    ray = Detection(meta=_detection(None, 833938108).meta, task=None, accelerator="cpu")
    render_app(app)
    state.update_deployment(DEP, skeleton_sha256=skeleton_sha256())
    with pytest.raises(GpuboxError) as e:  # the skeleton's load() is unwritten: refused before any AWS call
        prepare(ctx("deploy", hero_cfg(), ray))
    assert e.value.code == "app-not-written"


def test_trust_remote_code_names_the_code_that_runs_and_refuses_code_it_cant_stage(gpubox_home, tmp_path):
    """Part B: before any AWS call, a Ray app with the human's opt-in names the repo code it runs (first) and the
    repo's own requirements; another repo's code or an unstaged module is refused, and an engine refuses the key."""
    from dataclasses import replace

    from gpubox.detect.configs import parse
    from gpubox.targets.prepare import prepare
    from tests.unit.test_code_env_render import _tei_detection

    app = tmp_path / "app-dir"
    app.mkdir()
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    render_app(app)  # no skeleton_sha256 recorded: the app counts as written

    def found(auto_map: dict, listing: tuple) -> Detection:
        config = {"architectures": ["XModel"], "model_type": "x", "auto_map": auto_map}
        files = parse({n for n, _ in listing}, {"config.json": json.dumps(config).encode()})
        return Detection(
            meta=replace_meta(_detection(None, 1000).meta, files=listing), task=None, accelerator="cpu", files=files
        )

    listing = (
        ("config.json", 1),
        ("model.safetensors", 1000),
        ("modeling_x.py", 1),
        ("helper.py", 1),
        ("requirements.txt", 1),
    )
    cfg = replace(hero_cfg(), task="custom", invoke=None, trust_remote_code=True)
    p = prepare(ctx("deploy", cfg, found({"AutoModel": "modeling_x.X"}, listing)))
    assert [w["code"] for w in p.warnings[:2]] == ["runs-repo-code", "repo-requirements"]
    assert "modeling_x.py, and 1 other .py file staged (helper.py)" in p.warnings[0]["message"]
    assert SHA in p.warnings[0]["message"]
    plain = prepare(ctx("deploy", replace(cfg, trust_remote_code=False), found({"AutoModel": "modeling_x.X"}, listing)))
    assert not {"runs-repo-code", "repo-requirements"} & {w["code"] for w in plain.warnings}
    for auto_map, files, code in (
        ({"AutoModel": "org/other--modeling_x.X"}, listing, "remote-code-other-repo"),
        ({"AutoTokenizer": ["tok_x.T", None]}, listing, "remote-code-missing"),
    ):
        with pytest.raises(GpuboxError) as e:
            prepare(ctx("deploy", cfg, found(auto_map, files)))
        assert e.value.code == code
    with pytest.raises(GpuboxError) as e:
        prepare(
            ctx("deploy", replace(cfg, model_files=("*.safetensors", "*.json")), found({"A": "modeling_x.X"}, listing))
        )
    assert (e.value.code, e.value.fix) == ("remote-code-missing", "add it to model_files in gpubox.toml")
    with pytest.raises(GpuboxError) as e:  # TEI runs its own implementation: the key is for a Ray app only
        prepare(ctx("deploy", replace(hero_cfg(), invoke=None, trust_remote_code=True), _tei_detection()))
    assert e.value.code == "bad-config"


def test_trust_remote_code_checks_and_names_each_weights_repos_code(gpubox_home, tmp_path):
    """Part B with part C: each [weights.<name>] repo the app may load with trust_remote_code gets the main model's
    checks (another repo's code refused) and its code named on the card: with a main model, with none (a blank app),
    and on EKS, which plans through the same prepare."""
    from dataclasses import replace

    from gpubox.config import EksConfig, WeightsConfig
    from gpubox.detect.configs import parse
    from gpubox.targets.prepare import prepare

    app = tmp_path / "app-dir"
    app.mkdir()
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    render_app(app)
    listing = (("config.json", 1), ("model.safetensors", 1000), ("modeling_a.py", 1))

    def found(auto_map: dict, repo: str = HERO) -> Detection:
        config = {"architectures": ["AModel"], "model_type": "a", "auto_map": auto_map}
        files = parse({n for n, _ in listing}, {"config.json": json.dumps(config).encode()})
        return Detection(
            meta=replace_meta(_detection(None, 1000).meta, repo=repo, files=listing),
            task=None,
            accelerator="cpu",
            files=files,
        )

    main = replace(
        hero_cfg(),
        task="custom",
        invoke=None,
        trust_remote_code=True,
        v=3,
        weights={"enc": WeightsConfig("org/a", SHA)},
    )
    for cfg in (
        main,
        replace(main, model="", revision=""),
        replace(main, target=TargetName.EKS, eks=EksConfig("ctx", "team-a"), instance_type=None),
    ):
        c = replace(
            ctx("deploy", cfg, found({"AutoModel": "modeling_a.A"}) if cfg.model else None),
            extras={"enc": found({"AutoModel": "modeling_a.A"}, "org/a")},
        )
        named = [w["message"] for w in prepare(c).warnings if w["code"] == "runs-repo-code"]
        assert any("org/a" in m and "modeling_a.py" in m for m in named), (cfg.target, cfg.model, named)
        with pytest.raises(GpuboxError) as e:
            prepare(replace(c, extras={"enc": found({"AutoModel": "evil/b--modeling.M"}, "org/a")}))
        assert e.value.code == "remote-code-other-repo"
    plain = replace(main, trust_remote_code=False)
    c = replace(
        ctx("deploy", plain, found({"AutoModel": "modeling_a.A"})),
        extras={"enc": found({"AutoModel": "evil/b--modeling.M"}, "org/a")},
    )
    assert not any(w["code"] == "runs-repo-code" for w in prepare(c).warnings)  # without the key: unchanged


def replace_meta(meta: HubMeta, **kw) -> HubMeta:
    from dataclasses import replace

    return replace(meta, **kw)


def test_any_allowlisted_type_runs_the_app_and_a_bad_one_stops_before_aws():
    """No instance-mismatch any more: the type's family picks Ray CPU or Ray CUDA. An off-list type still stops."""
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx("deploy", hero_cfg(instance_type="ml.inf2.xlarge"), hero_detection()))
    assert e.value.code == "instance-not-allowed"
    assert instances.load()["ml.g6.xlarge"].gpu is not None


def test_a_deploy_plan_refuses_what_detection_refuses_before_any_aws_call():
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx("deploy", detection=_detection(None, 1, files=(("model.gguf", 10),))))
    assert e.value.code == "weights-format-dropped"
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx("deploy", detection=_detection(None, 2000 * 10**9)))  # past every type
    assert e.value.code == "model-too-large"


@pytest.mark.parametrize("command", ["invoke", "logs", "status"])
def test_plan_refuses_a_command_it_has_no_planner_for(command):
    """invoke, logs and status ship, but run without a plan: the refusal says so, not that they land later."""
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx(command))
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "not-implemented", 10)
    assert e.value.cause == f"SageMaker has no plan for `{command}`"
    assert (
        e.value.fix == f"only deploy, stop, start and down are planned; run `gpubox {command}` itself, without a plan"
    )


def test_apply_points_a_down_plan_at_gpubox_down():
    """apply() runs deploy, stop and start plans. A down plan applies through teardown(), which gpubox down calls, so
    apply's refusal (raised once the approval checks pass: tests/integration/aws/test_t2_preflight_paths.py) points
    there, not at a milestone that already shipped."""
    e = _not_applied("down")
    assert (e.cls, e.code, e.exit_code) == ("preflight", "not-implemented", 10)
    assert e.cause == "SageMaker's apply doesn't run a `down` plan"
    assert e.fix == "a down plan applies through teardown: run gpubox down"


def _ledger(*made: tuple[str, str]) -> Ledger:
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header",
        deployment=DEP,
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    for kind, name in made:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    return led


@pytest.mark.parametrize("command", ["stop", "start"])
def test_stop_and_start_refuse_a_deployment_with_no_live_ic(gpubox_home, command):
    """A deploy that stopped after create-endpoint (its IC never recorded), then one whose IC a redeploy deleted
    before it made the new one: neither has an IC to cap or wake."""
    n = ResourceNames.of(DEP)
    led = _ledger(("endpoint", n.endpoint))
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx(command))
    assert (e.value.cls, e.value.code) == ("preflight", "not-deployed")
    assert (e.value.cause, e.value.fix) == (f"{DEP} has no inference component", "run gpubox deploy")
    led.append("intent", resource_kind="inference-component", name=n.ic)
    led.append("created", resource_kind="inference-component", name=n.ic)
    led.append("deleted", resource_kind="inference-component", name=n.ic)
    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx(command))
    assert (e.value.code, e.value.cause) == ("not-deployed", f"{DEP} has no inference component")


def test_apply_and_teardown_refuse_an_approval_for_another_plan(gpubox_home, approve_plan):
    """The first check in _approved: an approval for another plan (another hash, or another deployment's) is a
    consent failure before the re-render, the role step or any write."""
    doc = sample_doc(deployment=DEP, instance_type="ml.c6i.xlarge")
    other = approve_plan(sample_doc(deployment=DEP, instance_type="ml.g6.xlarge"))  # same deployment, another hash
    elsewhere = approve_plan(sample_doc(deployment="gliner2-base-v1-0f0f0f", instance_type="ml.c6i.xlarge"))
    assert other.deployment == DEP and other.plan_hash != doc["plan_hash"]
    assert elsewhere.deployment != DEP
    down = sample_doc(
        deployment=DEP,
        command="down",
        requests=[delete_request("endpoint", f"gpubox-{DEP}")],  # the delete gpubox renders, so the name lint passes
    )
    sm = SageMakerTarget()
    for run, plan, approval in (
        (sm.apply, doc, other),
        (sm.apply, doc, elsewhere),
        (sm.teardown, down, other),
    ):
        with pytest.raises(GpuboxError) as e:
            run(plan, approval, emitter())
        assert (e.value.cls, e.value.code) == ("preflight", "plan-changed")
        assert (e.value.cause, e.value.fix) == ("the approval is for another plan", "plan again")
        assert e.value.emitted  # the consent event carries it, so no terminal event repeats it
        last = read_events(state.events_path(DEP))[-1]
        assert (last["phase"], last["status"], last["detail"]) == (
            "consent",
            "failed",
            {"plan_hash": plan["plan_hash"]},
        )
        assert last["error"]["code"] == "plan-changed"
    assert not state.ledger_path(DEP).exists()  # nothing was recorded, so nothing was written


BROKEN_AWS_CONFIG = "[profile gpubox\nregion = us-east-1\n"  # an unclosed section header


def test_a_deploy_plan_with_an_aws_config_that_does_not_parse_is_bad_aws_config(gpubox_home, tmp_path, monkeypatch):
    """`gpubox plan`'s path: past the local checks and the bundle, connect makes the source session from an AWS config
    botocore can't parse (a real parse of a real file). That's preflight/bad-aws-config naming the file, not botocore's
    ConfigParseError escaping as an internal error."""
    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, hero_cfg())
    render_app(app)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    broken = tmp_path / "aws-config"
    broken.write_text(BROKEN_AWS_CONFIG)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(broken))
    plan_ctx = PlanContext(
        command="deploy", app=hero_cfg(), user=UserConfig(), region="us-east-1", detection=hero_detection(), app_dir=app
    )
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(plan_ctx)
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "bad-aws-config", 10)
    assert e.value.fix.startswith(f"fix the syntax of {broken} (")
    assert isinstance(e.value.__cause__, ConfigParseError)


def test_a_deploy_plan_of_the_unedited_skeleton_is_app_not_written_before_any_aws_call(gpubox_home, tmp_path):
    """I1: init records that it wrote the skeleton. While app/deployment.py still has the skeleton's load() (or the
    predict() every route goes to), the deploy could only fail after the endpoint bills: plan refuses it before
    connect (no AWS config or credentials here). Both written, or no record (an app from before the record, or a
    deployment.py the user wrote before init), and plan goes on to connect (tests/unit/test_app_written.py has the
    edits that write nothing)."""
    from gpubox.templates.render import skeleton_sha256

    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, hero_cfg())
    render_app(app)
    entry = {"target": "sagemaker", "state": "initialized", "app_dir": str(app), "skeleton_sha256": skeleton_sha256()}
    state.put_deployment(DEP, entry)
    plan_ctx = PlanContext(
        command="deploy", app=hero_cfg(), user=UserConfig(), region="us-east-1", detection=hero_detection(), app_dir=app
    )
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(plan_ctx)
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "app-not-written", 10)
    assert e.value.cause == (
        f"{app / 'app' / 'deployment.py'} still has the skeleton's load() and predict(), which raise "
        "NotImplementedError: it loads and calls no model"
    )
    assert e.value.fix == (
        f"edit app/deployment.py to load and call {HERO}: write load(weights) and predict(model, call), the "
        "functions marked EDIT (or delete one, and what refers to it, if your app loads or answers its own way), and "
        "list in requirements.txt (beside gpubox.toml) only what they import that the image lacks; gpubox vendors it; "
        "then plan again"
    )  # final re-review RR-1: never every import, which would list the image's own torch and transformers
    code = app / "app" / "deployment.py"
    skeleton = code.read_text()
    code.write_text(skeleton.replace("def predict(model, call):", "def predict(model, call):\n    return model"))
    with pytest.raises(GpuboxError) as e:  # predict() written, load() not: still refused
        SageMakerTarget().plan(plan_ctx)
    assert e.value.code == "app-not-written" and "the skeleton's load(), which raises" in e.value.cause
    code.write_text(
        skeleton.replace("def predict(model, call):", "def predict(model, call):\n    return model").replace(
            "def load(weights: str):", "def load(weights: str):\n    return weights"
        )
    )
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(plan_ctx)
    assert e.value.code == "no-credentials"  # past the check: connect, with the offline guard's empty credentials
    code.write_text(skeleton)
    state.put_deployment(DEP, {k: v for k, v in entry.items() if k != "skeleton_sha256"})
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(plan_ctx)
    assert e.value.code == "no-credentials"


def test_the_gate_follows_the_route_the_apps_smoke_request_takes(gpubox_home, tmp_path):
    """N7, R25: with a second route given a handler of its own in HANDLERS, plan refuses while [invoke] sends the
    smoke to /predict, which falls through to the unwritten predict(), and goes on once it sends it to the written
    handler."""
    import dataclasses

    from gpubox.config import InvokeConfig
    from gpubox.templates.render import skeleton_sha256

    app = tmp_path / "hero"
    app.mkdir()
    cfg = dataclasses.replace(hero_cfg(), invoke=InvokeConfig("application/json", None, "route=/predict", None))
    write_app(app / APP_FILE, cfg)
    render_app(app)
    code = app / "app" / "deployment.py"
    code.write_text(
        code.read_text()
        .replace("def load(weights: str):", "def load(weights: str):\n    return weights")
        .replace("HANDLERS = {}", 'def embed(model, call):\n    return model\n\n\nHANDLERS = {"/embed": embed}')
    )
    entry = {"target": "sagemaker", "state": "initialized", "app_dir": str(app), "skeleton_sha256": skeleton_sha256()}
    state.put_deployment(DEP, entry)

    def plan(c):
        return SageMakerTarget().plan(
            PlanContext(
                command="deploy", app=c, user=UserConfig(), region="us-east-1", detection=hero_detection(), app_dir=app
            )
        )

    with pytest.raises(GpuboxError) as e:
        plan(cfg)
    assert e.value.code == "app-not-written" and "predict()" in e.value.cause
    embed = dataclasses.replace(cfg, invoke=InvokeConfig("application/json", None, "route=/embed", None))
    (app / APP_FILE).unlink()  # write_app is create-only (R2): the edit is a new file
    write_app(app / APP_FILE, embed)
    with pytest.raises(GpuboxError) as e:
        plan(embed)
    assert e.value.code == "no-credentials"  # past the gate


@pytest.mark.parametrize(
    ("task", "goal", "accelerator", "batch", "target"),
    [
        ("text-classification", "balanced", "cpu", "1", 2.0),
        ("text-classification", "throughput", "cpu", "8", 8.0),
        ("text-classification", "balanced", "gpu", "8", 8.0),
        ("text-classification", "latency", "gpu", "1", 2.0),
        ("summarization", "throughput", "cpu", "1", 2.0),  # a generation task: never batched
        ("custom", "throughput", "cpu", "1", 2.0),  # the skeleton: the agent's own code
    ],
)
def test_a_ray_plan_batches_only_a_batchable_task_on_a_gpu_or_for_throughput(
    tmp_path, task, goal, accelerator, batch, target
):
    """PS4 over real init-written apps: plan's GPUBOX_BATCH on the container and the scaling target that goes with
    it (8 with Serve's dynamic batching, else 2 in flight per copy), as engine_render renders them for the instance
    plan picks."""
    import dataclasses

    from gpubox.contracts.select import Selection
    from gpubox.detect.configs import parse
    from gpubox.engines import images
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.render import Inputs, deploy_requests
    from gpubox.templates.render import render_task_app

    if task == "custom":
        render_app(tmp_path)
    else:
        render_task_app(tmp_path, task=task, deployment=DEP)
    instance = instances.picks(accelerator)[0]
    sel = Selection(task, "ray", accelerator, "r", "t")
    cfg = dataclasses.replace(hero_cfg(instance_type=instance), goal=goal)
    eng = engine_render(sel, cfg, parse(set(), {}), instance=instance, weights_bytes=1, where=tmp_path)
    assert (eng.env, eng.target) == ({"GPUBOX_BATCH": batch}, target)
    reqs = deploy_requests(
        Inputs(
            deployment=DEP,
            app="a",
            model=HERO,
            revision=SHA,
            instance_type=instance,
            engine=images.for_instance(instance),
            bucket="b",
            runtime_role_arn="r",
            weights_files=("config.json",),
            bundle_sha256="ab" * 32,
            env=eng.env,
            ic=eng.ic,
            startup_s=eng.startup_s,
            target=eng.target,
        )
    )
    model = next(r["request"] for r in reqs if r["kind"] == "model")
    tracking = next(r["request"] for r in reqs if r["name"] == ResourceNames.of(DEP).tt_policy)
    assert model["PrimaryContainer"]["Environment"]["GPUBOX_BATCH"] == batch
    assert tracking["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == target


def test_a_ray_plan_bundles_its_contract_and_refuses_an_app_without_its_runtime(gpubox_home, tmp_path):
    """R26 and Task 15: a Ray app's contract is built before its bundle, which holds it as contract.json, the bytes
    the runtime loads; a copy of the runtime that differs is the plan's runtime-changed warning; an app that runs on
    the runtime without app/gpubox_serve/ is refused runtime-missing, before any AWS call."""
    import io
    import shutil
    import tarfile

    from gpubox.serve_runtime.contract import dumps
    from gpubox.targets.prepare import prepare

    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, hero_cfg())
    render_app(app)
    code = app / "app" / "deployment.py"
    code.write_text(
        code.read_text()
        .replace("def load(weights: str):", "def load(weights: str):\n    return weights")
        .replace("def predict(model, call):", "def predict(model, call):\n    return model")
    )
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    plan_ctx = PlanContext(
        command="deploy", app=hero_cfg(), user=UserConfig(), region="us-east-1", detection=hero_detection(), app_dir=app
    )
    p = prepare(plan_ctx)
    assert p.contract is not None and p.contract.task == "custom" and p.warnings == () and p.bundle is not None
    assert "contract.json" in p.bundle.files and "gpubox_serve/ingress.py" in p.bundle.files
    with tarfile.open(fileobj=io.BytesIO(p.bundle.data), mode="r:gz") as tar:
        held = tar.extractfile("contract.json")
        assert held is not None and held.read() == dumps(p.contract.to_dict())
    (app / "app" / "gpubox_serve" / "routes.py").write_text("# my own routing\n")
    assert [w["code"] for w in prepare(plan_ctx).warnings] == ["runtime-changed"]
    shutil.rmtree(app / "app" / "gpubox_serve")
    with pytest.raises(GpuboxError) as e:
        prepare(plan_ctx)
    assert (e.value.code, e.value.exit_code) == ("runtime-missing", 10) and "gpubox_serve" in e.value.cause
    # merge review init-2: the bundle's safe walk goes first, so a copy reached through a link is the bundle's
    # refusal (never read through the link by the runtime checks)
    elsewhere = tmp_path / "elsewhere"
    render_app(elsewhere)
    (app / "app" / "gpubox_serve").symlink_to(elsewhere / "app" / "gpubox_serve")
    with pytest.raises(GpuboxError) as e:
        prepare(plan_ctx)
    assert e.value.code == "bundle-symlink", e.value


def test_a_malformed_aws_config_at_the_role_step_is_bad_aws_config(gpubox_home, tmp_path, monkeypatch, approve_plan):
    """Past the re-render (stop plans from the ledger, no AWS call), connect's source profile is read from an AWS
    config botocore can't parse. botocore raises ConfigParseError when the session is made; that's bad-aws-config with
    a fix naming the file, emitted as the consent failure, and its cause carries no path (botocore's message does)."""
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, hero_cfg())
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app)})
    deployed(DEP)
    stop = targets.make_plan("stop", SageMakerTarget().config_for("stop", DEP), UserConfig.load(), region="us-east-1")
    approval = approve_plan(stop)
    broken = tmp_path / "aws-config"
    broken.write_text(BROKEN_AWS_CONFIG)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(broken))
    before = Ledger(state.ledger_path(DEP)).records()
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().apply(stop, approval, emitter())
    assert (e.value.cls, e.value.code) == ("preflight", "bad-aws-config")
    assert e.value.cause == "an AWS config or credentials file doesn't parse" and e.value.emitted
    assert e.value.fix.startswith(f"fix the syntax of {broken} (")
    assert isinstance(e.value.__cause__, ConfigParseError)
    last = read_events(state.events_path(DEP))[-1]
    assert (last["phase"], last["status"], last["error"]["code"]) == ("consent", "failed", "bad-aws-config")
    assert Ledger(state.ledger_path(DEP)).records() == before  # refused before any write


def test_describe_refuses_a_kind_it_has_no_reader_for_before_any_client_call():
    """A real Aws whose session has no credentials: a known kind reaches botocore (which can't sign, and a
    non-ClientError is never read as "not found"); an unknown kind is refused before any client is made."""
    stack = Stack("gpubox", "arn:aws:iam::2:role/gpubox", "arn:aws:iam::2:role/gpubox-runtime", "b", "0.7-draft")
    aws = Aws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)
    with pytest.raises(ValueError, match=r"^unknown resource kind 'bucket-policy'$"):
        resources.describe(aws, "bucket-policy", f"gpubox-{DEP}")
    with pytest.raises(NoCredentialsError):
        resources.describe(aws, "model", f"gpubox-{DEP}-0a1b2c3d")


def test_stop_and_start_carry_the_deployed_task_kind_unhashed(gpubox_home, tmp_path):
    """M9: the task kind is a deployed fact like the instance type: stop and start plans say it, from plan.json, and
    it isn't hashed (a hint until task endpoints select on it)."""
    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, hero_cfg())
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app)})
    deployed(DEP)
    plain = targets.make_plan("stop", SageMakerTarget().config_for("stop", DEP), UserConfig.load(), region="us-east-1")
    assert "task" not in plain
    last = state.last_plan(DEP) or {}
    state.atomic_write_json(state.plan_path(DEP), {**last, "task": "text-generation"})
    cfg = SageMakerTarget().config_for("start", DEP)
    assert cfg.task == "text-generation"
    stop = targets.make_plan("stop", SageMakerTarget().config_for("stop", DEP), UserConfig.load(), region="us-east-1")
    assert stop["task"] == "text-generation" and stop["plan_hash"] == plain["plan_hash"]


def test_a_semicolon_in_the_custom_attributes_warns_route_separator():
    from gpubox.targets.sagemaker.plan_warnings import route_warnings

    [w] = route_warnings("route=/predict;trace=1")
    assert w["code"] == "route-separator" and "','" in w["message"]
    assert route_warnings("route=/predict,trace=1") == [] and route_warnings(None) == []


@pytest.mark.parametrize("route", ["/a,b", "/a;x=1", "/a/../b"])
def test_a_bad_playground_route_is_refused_by_plan_before_any_aws_call(gpubox_home, tmp_path, route):
    """playground.json's route only needs a leading '/': one that could read as another path or add an attribute is
    bad-config at the app's own file, not a CustomAttributes string sent to AWS (no-credentials would mean plan
    went on to AWS)."""
    from gpubox.templates.render import skeleton_sha256

    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, hero_cfg())
    render_app(app)
    (app / "playground.json").write_text(json.dumps({"v": 1, "route": route}))
    state.put_deployment(
        DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app), "skeleton_sha256": skeleton_sha256()}
    )
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(
            PlanContext(
                command="deploy",
                app=hero_cfg(),
                user=UserConfig(),
                region="us-east-1",
                detection=hero_detection(),
                app_dir=app,
            )
        )
    assert e.value.code == "bad-config" and "playground.json" in e.value.cause and "route" in e.value.cause
    assert "playground.json" in e.value.fix


def _hero_app(tmp_path, view: dict):
    app = tmp_path / "hero"
    app.mkdir()
    write_app(app / APP_FILE, hero_cfg())
    render_app(app)  # no init record: the app-not-written gate is off
    (app / "playground.json").write_text(json.dumps(view))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    return PlanContext(
        command="deploy", app=hero_cfg(), user=UserConfig(), region="us-east-1", detection=hero_detection(), app_dir=app
    )


@pytest.mark.parametrize("plant", PLANTS.values(), ids=PLANTS)
def test_a_deploy_plan_refuses_a_route_a_terminal_would_act_on_before_any_aws_call(gpubox_home, tmp_path, plant):
    """C1: the render (gpubox plan and deploy, and the approval's re-render) refuses the project's route before a plan
    exists, so it never reaches the card: bad-config, with the path and the value escaped. No AWS config or
    credentials here: without the refusal the plan would go on to connect (no-credentials)."""
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(_hero_app(tmp_path, {"v": 1, "route": f"/predict{plant}"}))
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "bad-config", 10)
    assert printable(e.value.cause, newlines=False) and printable(e.value.fix, newlines=False)
    assert plant not in e.value.cause and "playground.json" in e.value.cause


def test_a_deploy_plan_never_runs_the_project_written_schema(gpubox_home, tmp_path):
    """I1: the render (gpubox plan and deploy, and the approval's re-render) reads the project's playground.json for
    the smoke's route and example only: its backtracking pattern, which would hold the GIL on a longer input, is never
    run (the example fails it, and the plan goes on, to connect: no credentials here)."""
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(_hero_app(tmp_path, SLOW_VIEW))
    assert e.value.code == "no-credentials"


def test_a_written_blank_app_prepares_with_nothing_to_stage(gpubox_home, tmp_path):
    """init --blank, load and predict written: prepare reads no Hub, stages nothing and bundles the app (the AWS half
    of its plan is the T2's). An unwritten one is refused with a cause and fix that name no model."""
    from gpubox.detect.configs import RepoFiles
    from gpubox.targets.prepare import prepare
    from gpubox.templates.render import skeleton_sha256
    from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function

    app = tmp_path / "blank"
    app.mkdir()
    cfg = hero_cfg(model="")
    write_app(app / APP_FILE, cfg)
    render_app(app)
    state.put_deployment(
        DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app), "skeleton_sha256": skeleton_sha256()}
    )
    blank_ctx = PlanContext(
        command="deploy", app=cfg, user=UserConfig(), region="us-east-1", detection=None, app_dir=app
    )
    with pytest.raises(GpuboxError) as e:
        prepare(blank_ctx)
    assert e.value.code == "app-not-written" and e.value.cause.endswith("NotImplementedError: it answers nothing yet")
    assert "load and call what your app serves:" in e.value.fix
    path = app / "app" / "deployment.py"
    path.write_text(write_function(write_function(path.read_text(), "load", BLANK_LOAD), "predict", BLANK_PREDICT))
    p = prepare(blank_ctx)
    assert (p.selected, p.size, p.files) == ([], 0, RepoFiles.EMPTY)
    assert (p.sel.task, p.sel.engine) == ("custom", "ray") and p.bundle is not None and p.contract is not None


def test_offered_means_a_rate_in_that_region_for_that_kind():
    assert not instances.offered("ml.c5n.xlarge", "us-east-1")  # a training-only row
    assert instances.offered("ml.c5n.xlarge", "us-east-1", training=True)
    assert instances.offered("ml.g6.xlarge", "us-west-2") and not instances.offered("ml.g6.xlarge", "eu-west-1")


def test_a_deployed_type_the_catalog_lacks_is_unknown_in_idle_and_bench_never_a_keyerror(gpubox_home):
    from gpubox import bench

    deployed(DEP)
    plan_json = state.last_plan(DEP) or {}
    state.atomic_write_json(
        state.plan_path(DEP), {**plan_json, "instance_type": "ml.made-up.xlarge", "price_per_hour": None}
    )
    tp = SageMakerTarget().plan(ctx("idle", hero_cfg()))
    assert tp.price_per_hour == "unknown" and tp.idle_tail == "unknown"
    cost = bench.cost_of(DEP)
    assert cost is not None and cost["cost_evidence"] == "unknown"


def test_repo_code_names_auto_maps_modules_counts_the_rest_and_skips_an_extra_with_no_code():
    from dataclasses import replace

    from gpubox.detect.configs import parse
    from gpubox.targets.prepare import repo_code

    def files(auto_map: dict | None):
        config = {"architectures": ["XModel"], "model_type": "x", **({"auto_map": auto_map} if auto_map else {})}
        return parse({"config.json"}, {"config.json": json.dumps(config).encode()})

    meta = _detection(None, 1000).meta
    cfg = replace(hero_cfg(), task="custom", trust_remote_code=True)
    many = [("modeling_x.py", 1), *((f"tests/t{i}.py", 1) for i in range(7))]
    msg = repo_code(cfg, meta, files({"AutoModel": "modeling_x.X"}), many)[0]["message"]
    assert msg.endswith(
        "modeling_x.py, and 7 other .py files staged (tests/t0.py, tests/t1.py, tests/t2.py, "
        "tests/t3.py, tests/t4.py, ...)"
    )
    weights_only = [("model.safetensors", 1000)]
    assert repo_code(cfg, meta, files(None), weights_only, extra=True) == []
    assert repo_code(cfg, meta, files(None), weights_only)[0]["message"].endswith("no .py file")

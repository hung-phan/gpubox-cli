"""The refactor's baseline (docs/plans/2026-11-11-refactor.md, S00): what a behaviour-preserving step must keep, pinned
as JSON under tests/unit/baseline/. Every --help text in command order, the events schemas, _done's text per command
and target, and for each target and engine its rendered requests or manifests, its plan document and plan_hash, and
the consent card. A missing baseline file is written and the test fails, so only a first run records one."""

import base64
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from gpubox import bench, engines, events, targets
from gpubox.card import view as card_view
from gpubox.cli import app, lifecycle as lifecycle_cli
from gpubox.cli.base import Globals
from gpubox.cli.lifecycle import _done
from gpubox.config import APP_FILE, TargetName, UserConfig, dump_app, load_app_bytes
from gpubox.contracts import catalog
from gpubox.contracts.select import Selection
from gpubox.detect.configs import RepoFiles, parse
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.ledger import RecordKind
from gpubox.plan import build_plan
from gpubox.ship.bundle import adapter_bundle
from gpubox.targets.base import Command, PlanContext, TargetPlan
from gpubox.targets.bedrock import target as bt
from gpubox.targets.cluster import spec
from gpubox.targets.eks import render as eks_render, sglang as eks_sglang, train as eks_train
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.prepare import DeployPrepared, blank_selection
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.target import Picked, engine_doc, finish, image_render
from tests.harness import eks_llm
from tests.harness.helpers import BLANK, SHA, WAN22_STAGED, wan22_render
from tests.unit import test_bedrock, test_bench, test_eks_render, test_eks_sglang, test_eks_train, test_train_render
from tests.unit.test_cluster_target import DOC
from tests.unit.test_image_render import PINNED, image_cfg, image_inputs
from tests.unit.test_render_engines import engine_inputs

BASELINE = Path(__file__).parent / "baseline"
REGION, ACCOUNT = "us-east-1", "123456789012"
APP_DIR = "/w/app"  # a fixed app_dir: it is hashed


def pinned(name: str, value, *, tmp: Path | None = None) -> None:
    text = json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n"
    if tmp is not None:
        text = text.replace(str(tmp), "<tmp>")
    path = BASELINE / f"{name}.json"
    if not path.exists():
        path.write_text(text)
        pytest.fail(f"wrote the baseline {path.name}; run again")
    assert text == path.read_text(), f"{path.name} changed"


# --help, every command and group, in the order the CLI lists them


def _paths(cmd, path: tuple[str, ...] = ()):
    yield path
    if hasattr(cmd, "commands"):  # a group (typer 0.27 vendors click: no click.Group to check)
        for name in cmd.list_commands(None):
            yield from _paths(cmd.commands[name], (*path, name))


def test_every_help_text(gpubox_home):
    env = {"HOME": str(gpubox_home), "COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"}
    out = {}
    for path in _paths(typer.main.get_command(app)):
        r = CliRunner().invoke(app, [*path, "--help"], env=env)
        assert r.exit_code == 0, (path, r.output)
        out[" ".join(("gpubox", *path))] = r.output.splitlines()
    pinned("help", out)


def test_the_events_schemas():
    pinned("events_schemas", {k: v for k, v in vars(events).items() if re.fullmatch(r"[A-Z_]*SCHEMAS?", k)})


# _done: what a finished apply prints, per command and target; with --json it prints nothing

DEP = "my-app-0a1b2c"
DONE = {
    "sagemaker-deploy": {"command": "deploy", "instance_type": "ml.c6i.xlarge"},
    "sagemaker-deploy-warm": {
        "command": "deploy",
        "instance_type": "ml.g6.xlarge",
        "min_copies": 2,
        "max_copies": 2,
        "per_instance": 2,
        "warnings": [{"code": "c", "message": "a model prefix kept"}],
    },
    "sagemaker-down": {
        "command": "down",
        "receipt": {
            "deleted": ["a", "b"],
            "kept": [{"kind": "runs", "reason": "its outputs stay"}],
            "leftovers": [],
            "warnings": [{"code": "lineage", "message": "3 lineage entities"}],
            "usd_upper_bound": 1.23456,
            "endpoint_hours": 2.5,
            "instances": 3,
        },
    },
    "sagemaker-down-one": {
        "command": "down",
        "receipt": {
            "deleted": ["a"],
            "kept": [],
            "leftovers": [],
            "warnings": [],
            "usd_upper_bound": 0.5,
            "endpoint_hours": 1,
            "instances": 1,
        },
    },
    "sagemaker-down-old": {  # a receipt from before Task 17A: no instances
        "command": "down",
        "receipt": {
            "deleted": [],
            "kept": [],
            "leftovers": [],
            "warnings": [],
            "usd_upper_bound": None,
            "endpoint_hours": 0,
        },
    },
    "sagemaker-training-down": {
        "command": "down",
        "receipt": {
            "deleted": ["a"],
            "kept": [],
            "leftovers": ["x"],
            "warnings": [],
            "usd_upper_bound": None,
            "endpoint_hours": 0,
            "training_jobs": [{"billable_s": 120}, {"billable_s": None}],
            "jobs_not_priced": 1,
            "usd_priced": 0.5,
        },
    },
    "sagemaker-idle-off": {"command": "idle", "idle": "off", "min_copies": 1, "max_copies": 1},
    "sagemaker-idle-on": {
        "command": "idle",
        "idle": "on",
        "min_copies": 0,
        "max_copies": 2,
        "idle_tail": {"to_zero_copies_s": 900, "to_zero_instances_s": 1200},
        "warm_s": 3600,
    },
    "sagemaker-idle-on-held": {
        "command": "idle",
        "idle": "on",
        "min_copies": 0,
        "max_copies": 1,
        "idle_tail": {"to_zero_copies_s": 900, "to_zero_instances_s": 1200},
        "idle_from": "always-warm",
    },
    "sagemaker-stop": {"command": "stop", "copies": 0, "instance_release_s": 600},
    "sagemaker-stop-late-wake": {"command": "stop", "copies": 0, "instance_release_s": 600, "late_wake_undone": True},
    "sagemaker-start": {
        "command": "start",
        "copies": 1,
        "idle_tail": {"to_zero_copies_s": 900, "to_zero_instances_s": 1200},
        "warnings": [{"code": "c", "message": "the copy is not held"}],
    },
    "sagemaker-start-off": {"command": "start", "copies": 2, "idle": "off"},
    "sagemaker-training-stop": {"command": "stop", "job": "j", "status": "Stopped"},
    "sagemaker-training-train": {
        "command": "train",
        "instance_type": "ml.c5.xlarge",
        "spot": True,
        "max_usd": "1.20",
    },
    "bedrock-deploy": {"command": "deploy", "target": "bedrock", "model": "vendor.model-a-v1:0"},
    "bedrock-down": {
        "command": "down",
        "target": "bedrock",
        "receipt": {"deleted": ["p"], "input_tokens": 12, "output_tokens": 34, "usd": 0.00123, "warnings": []},
    },
    "bedrock-down-unknown": {
        "command": "down",
        "target": "bedrock",
        "receipt": {"deleted": [], "input_tokens": None, "output_tokens": None, "usd": None, "warnings": []},
    },
    "eks-deploy": {"command": "deploy", "target": "eks", "namespace": "team-a", "context": "ctx", "idle": "on"},
    "eks-idle": {"command": "idle", "target": "eks", "idle": "off"},
    "eks-stop": {"command": "stop", "target": "eks", "deleted": True},
    "eks-stop-sglang": {"command": "stop", "target": "eks", "deleted": True, "engine": "sglang"},
    "eks-stop-again": {"command": "stop", "target": "eks", "deleted": False},
    "eks-stop-stranger": {
        "command": "stop",
        "target": "eks",
        "deleted": True,
        "warnings": [{"code": "c", "message": "a stranger"}],
    },
    "eks-start": {"command": "start", "target": "eks", "idle": "on"},
    "eks-down": {
        "command": "down",
        "target": "eks",
        "receipt": {"deleted": ["a"], "leftovers": [{"kind": "ConfigMap", "name": "x"}], "warnings": []},
    },
    "cluster-deploy": {"command": "deploy", "target": "cluster", "context": "ctx-arn"},
    "cluster-down": {
        "command": "down",
        "target": "cluster",
        "receipt": {
            "deleted": ["stack x"],
            "kept": ["ecr y"],
            "leftovers": [],
            "billable": 0,
            "errors": ["e"],
            "usd_fixed": 1.5,
            "hours": 2,
        },
    },
    "cluster-down-unpriced": {
        "command": "down",
        "target": "cluster",
        "receipt": {"deleted": [], "kept": [], "leftovers": [], "billable": 0, "errors": []},
    },
}


def test_done_text_per_command_and_target(gpubox_home, capsys):
    out = {}
    for name, result in DONE.items():
        view = targets.result_view(
            str(result.get("target", TargetName.SAGEMAKER))
        )  # the plan's: SageMaker's carry none
        _done(Globals(), view, {"deployment": DEP, **result})
        _done(Globals(json_out=True), view, {"deployment": DEP, **result})  # --json: _done prints nothing
        out[name] = capsys.readouterr().out.splitlines()
        # --json: the result line instead, as approve emits it (the fixture's detail, not a real apply's)
        events.Emitter(DEP, path=None, json_out=True).result({"deployment": DEP, **result, "via": "approve"})
        line = json.loads(capsys.readouterr().out)
        out[f"{name} --json"] = {**line, "ts": "<ts>"}
    run = {**test_bench.RUN, "instance_type": "ml.c6i.xlarge", "engine": "tei", "basis": "closed loop", "steps": []}
    out["benchmark"] = bench.run_lines(run)
    pinned("done", out)


# The plans: requests or manifests, the plan document with its hash, and the card, per target and engine


def plan_doc(cfg, tp: TargetPlan, command: str = "deploy") -> dict:
    """`card` is what both consent surfaces show the person; `plan_text` is what `gpubox plan` prints, which is what
    the agent reads and what the skill's prose points at. They are different renderings (trial 24: the skill named a
    `cost:` line, which the card has and `gpubox plan` does not), so both are pinned."""
    doc = build_plan(command=command, app=cfg, revision_sha=SHA, tp=tp, app_dir=APP_DIR)
    lines, recap = card_view.card_lines(doc, None)
    return {"plan": doc, "card": lines, "plan_text": lifecycle_cli._plan_lines(doc), "recap": recap}


def tp_of(reqs: list[dict], **kw) -> TargetPlan:
    fields = {"account": ACCOUNT, "region": REGION}
    return TargetPlan(fields, reqs, kw.pop("instance_type", None), kw.pop("price", "unknown"), "unknown", **kw)


def _smoke(name: str = "chat.json", route: str | None = "route=/v1/chat/completions") -> dict:
    body = base64.b64encode(catalog.load().filled(name)).decode()
    return {"body_base64": body, "content_type": "application/json", **({"custom_attributes": route} if route else {})}


def sagemaker_case(case: str):
    """(cfg, eng, sel, files, instance, reqs, smoke, image) for one engine on SageMaker."""
    from tests.unit.test_plan_engine_lines import cfg as llm_cfg

    if case == "ray":
        c = dataclasses.replace(BLANK_CFG, instance_type="ml.c6i.xlarge")
        sel = blank_selection(c)
        eng = engine_render(sel, c, RepoFiles.EMPTY, instance="ml.c6i.xlarge", weights_bytes=0)
        reqs = render.deploy_requests(dataclasses.replace(BLANK, env=eng.env, ic=eng.ic, isolated=eng.isolated))
        return c, eng, sel, RepoFiles.EMPTY, "ml.c6i.xlarge", reqs, {"body_base64": "e30=", "content_type": "a/j"}, None
    if case == "image":
        c = image_cfg()
        sel = Selection("custom", "image", "cpu", "own image", "")
        eng = image_render(PINNED, c, instance="ml.c6i.xlarge", isolated=True)
        reqs = render.deploy_requests(image_inputs(engine=eng.engine, ic=eng.ic, startup_s=eng.startup_s))
        pin = dataclasses.replace(PINNED, size=2 * 10**9, pushed_at="2026-10-16 10:00:00+00:00")
        return c, eng, sel, RepoFiles.EMPTY, "ml.c6i.xlarge", reqs, {"body_base64": "e30=", "content_type": "a/j"}, pin
    if case == "sglang":
        eng = wan22_render()
        sel = Selection("text-to-video", "sglang", "gpu", "r", "t")
        c = llm_cfg(task="text-to-video")
        adapter = adapter_bundle()
        reqs = render.deploy_requests(
            engine_inputs(
                "sglang",
                "ml.p4d.24xlarge",
                engine=eng.engine,
                env=eng.env,
                ic=eng.ic,
                startup_s=eng.startup_s,
                target=eng.target,
                bundle_sha256=adapter.sha256,
                bundle_files=adapter.files,
                weights_files=tuple(n for n, _ in WAN22_STAGED),
            )
        )
        return c, eng, sel, RepoFiles.EMPTY, "ml.p4d.24xlarge", reqs, _smoke("jobs-ping.json", "route=/jobs"), None
    if case == "tei":
        mt = sorted(engines.TeiCaps.load().model_types("cpu"))[0]
        files = parse({"config.json"}, {"config.json": json.dumps({"model_type": mt}).encode()})
        sel = Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls")
        c = llm_cfg(task="embeddings")
        instance = "ml.c6i.xlarge"
    else:  # vllm-gpu, vllm-cpu
        files, sel = eks_llm.files(), Selection("chat", "vllm", case.removeprefix("vllm-"), "r", "t")
        c = llm_cfg(task="chat")
        instance = "ml.g6.xlarge" if case == "vllm-gpu" else "ml.c8g.2xlarge"
    eng = engine_render(sel, c, files, instance=instance, weights_bytes=10**9)
    family = "tei" if case == "tei" else "vllm"
    reqs = render.deploy_requests(
        engine_inputs(
            family, instance, engine=eng.engine, env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target
        )
    )
    smoke = _smoke("embed.json", None) if case == "tei" else _smoke()
    return c, eng, sel, files, instance, reqs, smoke, None


BLANK_CFG = dataclasses.replace(
    image_cfg(image=None),
    deployment=BLANK.deployment,
    app=BLANK.app,
    model="",
    revision="",
    template="blank",
)


@pytest.mark.parametrize("case", ["ray", "image", "vllm-gpu", "vllm-cpu", "tei", "sglang"])
def test_sagemaker_plan_per_engine(gpubox_home, tmp_path, case):
    c, eng, sel, files, instance, reqs, smoke, image = sagemaker_case(case)
    p = DeployPrepared(sel, files, tmp_path, smoke, None, [("model.safetensors", 10**9)], 10**9)
    ctx = PlanContext("deploy", c, UserConfig(), REGION, None)
    tp = finish(ctx, p, eng, reqs, {"account": ACCOUNT, "region": REGION}, Picked(instance, image=image))
    pinned(f"sagemaker_{case}", {"engine_doc": engine_doc(eng, sel), **plan_doc(c, tp)}, tmp=tmp_path)


# The three lines `gpubox plan` prints for a plan none of the cases above builds, so test_skill's check covers the
# labels the skill sends the agent to instead of listing them as uncovered: own weights from an S3 prefix
# (`weights:`), a gated repo (`access:`) and deploy --from-run's verdict (`eval gate:`).
GATED = {"gated": "auto", "private": False, "licence": "apache-2.0"}
GATE = {
    "verdict": "passed",
    "job": "tune-0a1b2c-1",
    "metric": "f1",
    "base": 0.3612,
    "tuned": 0.8043,
    "n": 120,
    "delta": 0.4431,
    "why": "the tuned run beats the base by more than the margin",
}


def test_sagemaker_own_weights_plan(gpubox_home, tmp_path):
    """An S3 prefix as the source: plan's `weights:` line names it, its size and its bill. `weights_source` is what
    ship.sources.request_fields gives the renderer, so the request is the real one, not one built here."""
    c, eng, sel, files, instance, reqs, smoke, image = sagemaker_case("tei")
    reqs = render.deploy_requests(
        engine_inputs(
            "tei",
            instance,
            engine=eng.engine,
            env=eng.env,
            ic=eng.ic,
            startup_s=eng.startup_s,
            target=eng.target,
            weights_source={"Source": "s3://a-bucket/models/encoder/", "SourceFiles": 2, "SourceRegion": "us-west-2"},
        )
    )
    p = DeployPrepared(sel, files, tmp_path, smoke, None, [("model.safetensors", 10**9)], 10**9)
    ctx = PlanContext("deploy", c, UserConfig(), REGION, None)
    tp = finish(ctx, p, eng, reqs, {"account": ACCOUNT, "region": REGION}, Picked(instance, image=image))
    pinned("sagemaker_own_weights", {**plan_doc(c, tp)}, tmp=tmp_path)


def test_sagemaker_gated_repo_plan(gpubox_home, tmp_path):
    """A gated repo: plan's `access:` line says what the person already agreed to."""
    c, eng, sel, files, instance, reqs, smoke, image = sagemaker_case("tei")
    p = DeployPrepared(sel, files, tmp_path, smoke, None, [("model.safetensors", 10**9)], 10**9)
    ctx = PlanContext("deploy", c, UserConfig(), REGION, None)
    tp = finish(ctx, p, eng, reqs, {"account": ACCOUNT, "region": REGION}, Picked(instance, image=image))
    doc = build_plan(command="deploy", app=c, revision_sha=SHA, tp=tp, app_dir=APP_DIR, access=GATED)
    lines, recap = card_view.card_lines(doc, None)
    pinned(
        "sagemaker_gated",
        {"plan": doc, "card": lines, "plan_text": lifecycle_cli._plan_lines(doc), "recap": recap},
        tmp=tmp_path,
    )


def test_sagemaker_from_run_plan(gpubox_home, tmp_path):
    """deploy --from-run: plan's `eval gate:` line carries the verdict the person approves (R9)."""
    c, eng, sel, files, instance, reqs, smoke, image = sagemaker_case("tei")
    p = DeployPrepared(sel, files, tmp_path, smoke, None, [("model.safetensors", 10**9)], 10**9)
    ctx = PlanContext("deploy", c, UserConfig(), REGION, None)
    tp = finish(ctx, p, eng, reqs, {"account": ACCOUNT, "region": REGION}, Picked(instance, image=image))
    pinned("sagemaker_from_run", {**plan_doc(c, dataclasses.replace(tp, gate=GATE))}, tmp=tmp_path)


def test_sagemaker_training_plan(gpubox_home):
    reqs = [test_train_render.entry()]
    pinned("sagemaker_training", {**plan_doc(test_train_render.CFG, tp_of(reqs), "train")})


def test_bedrock_plan(gpubox_home):
    c = test_bedrock.cfg()
    reqs = bt.requests_for(c, source=bt.fm_arn(c.model, REGION), live=False, deployed_model="")
    rates = {"input_per_1k": "0.003", "output_per_1k": "0.015", "source": "pricing-api", "as_of": "2026-10-20"}
    tp = tp_of(reqs, smoke=bt.smoke(), token_price=rates)
    pinned("bedrock", {**plan_doc(c, tp)})


def test_cluster_plan(gpubox_home):
    c = dataclasses.replace(BLANK_CFG, deployment=DEP, app="hyperpod", template="", target="cluster", cluster=DOC)
    reqs = spec.requests_for(DEP, DOC, found={}, body="")
    pinned("cluster", {**plan_doc(c, tp_of(reqs, price=spec.price_of(DOC)))})


def eks_doc(c, manifests: list[dict], bundle) -> dict:
    reqs = deploy_plan.requests_for(manifests, None, None, bundle=bundle)
    tp = TargetPlan({"context": "ctx", "namespace": c.eks.namespace}, reqs, None, "unknown", "unknown")
    return plan_doc(c, tp)  # the plan's requests carry the manifests


def test_eks_ray_plan(gpubox_home, tmp_path):
    b = test_eks_render.build(tmp_path)
    c = test_eks_render.cfg()
    m = eks_render.manifests(c, image=test_eks_render.IMAGE, bundle=b, env={}, fetch=None)
    pinned("eks_ray", eks_doc(c, m, b), tmp=tmp_path)


def test_eks_llm_plan(gpubox_home):
    c = eks_llm.cfg()
    m, _ = deploy_plan.llm_render(
        eks_llm.ctx_of(c), eks_llm.prepared(), image=images.engine("ray-llm").uri, fetch=eks_llm.FETCH
    )
    pinned("eks_vllm", eks_doc(c, m, None))


def test_eks_sglang_plan(gpubox_home):
    c = test_eks_sglang.CFG
    reqs = eks_sglang.requests_for(test_eks_sglang.manifests(), {})  # none live: every manifest a create
    tp = TargetPlan({"context": "ctx", "namespace": test_eks_sglang.NS}, reqs, None, "unknown", "unknown")
    pinned("eks_sglang", {**plan_doc(c, tp), "statefulset": eks_sglang.RUNS})


def test_eks_training_plan(gpubox_home, tmp_path):
    from gpubox.ship import bundle as bundles
    from gpubox.templates.render import render_train

    render_train(tmp_path)
    b = bundles.build(tmp_path / "train", extra={eks_render.DRIVER: test_eks_train.train.DRIVER.read_bytes()})
    c = test_eks_train.cfg()
    sa, cm, job = test_eks_train.job_of(c, b)
    reqs = [eks_train.k8s_request(m, None) for m in (sa, cm)]
    reqs.append({"kind": "rayjob", "name": job["metadata"]["name"], "action": "create", "api": "kubectl:apply"})
    reqs[-1] |= {"request": job, "flow": eks_train.FLOW}  # train.plan's rayjob request
    pinned("eks_training", plan_doc(c, tp_of(reqs, instance_type="p4d.24xlarge"), "train"), tmp=tmp_path)


def test_the_cli_imports_without_botocore():
    """The CLI loads botocore only once a command needs AWS (the UI's half: test_invoke_classify); S07 and S17 keep it."""
    code = "import sys, gpubox.cli; print('botocore' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.strip() == "False"


# S02: the str enums format, serialize and dump as their bare values; gpubox.toml per target round-trips byte for byte


def test_the_enums_are_their_values():
    for member in (TargetName.EKS_TRAINING, Command.BENCHMARK, RecordKind.CREATED):
        assert [f"{member}", str(member), json.dumps(member)] == [member.value, member.value, f'"{member.value}"']
    assert [c.value for c in Command] == ["deploy", "stop", "start", "idle", "down", "benchmark", "train"]


def test_app_files_and_the_target_error(gpubox_home, tmp_path):
    cfgs = {
        "sagemaker": BLANK_CFG,
        "sagemaker-training": test_train_render.CFG,
        "eks": test_eks_render.cfg(),
        "eks-training": test_eks_train.cfg(),
        "bedrock": test_bedrock.cfg(),
        "cluster": dataclasses.replace(BLANK_CFG, deployment=DEP, template="", target=TargetName.CLUSTER, cluster=DOC),
    }
    out: dict[str, object] = {}
    for name, c in cfgs.items():
        text = dump_app(c)
        back = load_app_bytes(text.encode(), tmp_path / APP_FILE)
        assert back.target is TargetName(name) and dump_app(back) == text
        out[name] = text.splitlines()
    bad = dump_app(BLANK_CFG).replace('target = "sagemaker"', 'target = "ec2"')
    with pytest.raises(GpuboxError) as e:
        load_app_bytes(bad.encode(), tmp_path / APP_FILE)
    out["bad-target"] = str(e.value)
    pinned("app_files", out, tmp=tmp_path)

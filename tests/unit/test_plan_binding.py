"""P6 design 5.4 and 5.5's binding guarantee (R140, R177, R6, G8, G9): what's hashed, what never is, the gpubox.toml
keys and their bounds, and that the approval's re-render carries the plan's own inputs."""

import copy
import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from gpubox import config, state, targets
from gpubox.config import APP_FILE, AppConfig, TargetName, UserConfig, dump_app
from gpubox.consent import Approval
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, SchemaError, read_events, validate_doc
from gpubox.ledger import Ledger
from gpubox.plan import HASHED, build_plan, public_view
from gpubox.ship.bundle import build
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import approve_operator
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.targets.sagemaker.writer import LedgeredWriter
from gpubox.templates.render import render_app
from tests.harness.helpers import DEP, SHA, deployed
from tests.harness.stand_in import BundleTarget, target_plan as tp

APP = AppConfig(DEP, "gliner2-base-v1", "fastino/gliner2-base-v1", "main", "gliner2", TargetName.SAGEMAKER, "us-east-1")
REPO = Path(__file__).resolve().parents[2]


def test_token_price_is_hashed_and_a_plan_without_it_hashes_as_before():
    """Bedrock's rates are on the card the person approves (B6); every other plan keeps its hash (golden: ff72ba8)."""
    base = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp())
    assert "token_price" in HASHED and "token_price" not in base
    assert base["plan_hash"] == "6febdf400708cb6d3dea0938ed2c8bc76709daedd7ea5a5f3666bc2f3701d1e8"
    rates = {"input_per_1k": "0.003", "output_per_1k": "0.015", "source": "pricing-api", "as_of": "2026-10-20"}
    priced = [
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(token_price=price))["plan_hash"]
        for price in (rates, {**rates, "output_per_1k": "0.016"}, "unknown")
    ]
    assert len({base["plan_hash"], *priced}) == 4


def test_hashed_covers_wake_warm_idle_and_app_dir():
    """The idle the human approves is hashed with the window (N1): it's what lets a later start have no window."""
    assert {"wake", "warm_s", "idle", "app_dir"} <= set(HASHED)
    base = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=14400), app_dir="/w/a")
    for other in (
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="traffic", warm_s=14400), app_dir="/w/a"),
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=3600), app_dir="/w/a"),
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=None), app_dir="/w/a"),
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=14400), app_dir="/w/b"),
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=14400)),
        build_plan(
            command="deploy",
            app=dataclasses.replace(APP, idle="off"),
            revision_sha=SHA,
            tp=tp(wake="start", warm_s=14400),
            app_dir="/w/a",
        ),
    ):
        assert other["plan_hash"] != base["plan_hash"]
    assert (base["wake"], base["warm_s"], base["idle"], base["app_dir"]) == ("start", 14400, "on", "/w/a")
    validate_doc("plan", public_view(base))
    validate_doc("plan", public_view(build_plan(command="down", app=APP, revision_sha=SHA, tp=tp())))  # all None
    for bad in ({"wake": "always"}, {"warm_s": "4h"}, {"app_dir": 7}, {"idle": "sometimes"}):
        with pytest.raises(SchemaError):
            validate_doc("plan", {**public_view(base), **bad})


def _checkout_plan(where) -> dict:
    """A deploy plan for one checkout, from the product's own pieces offline: the 5.3 bundle of its app/, the render
    of that bundle into the request set, and the plan builder with the app dir as given (however it is spelled)."""
    b = build(Path(where) / "app")
    inp = render.Inputs(
        deployment=DEP,
        app="gliner2-base-v1",
        model="fastino/gliner2-base-v1",
        revision=SHA,
        instance_type="ml.c6i.xlarge",
        engine=images.for_instance("ml.c6i.xlarge"),
        bucket="gpubox-123456789012-us-east-1",
        runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
        weights_files=("config.json",),
        bundle_sha256=b.sha256,
        bundle_files=b.files,
    )
    return build_plan(
        command="deploy", app=APP, revision_sha=SHA, tp=tp(requests=render.deploy_requests(inp)), app_dir=where
    )


def test_the_same_checkout_hashes_the_same_however_it_is_spelled(gpubox_home, tmp_path, monkeypatch):
    """D1 and the CI-versus-human decision (Interfaces): one absolute, lexically normal path per app dir, so
    `--dir ./hero` and the absolute path an agent passes hash the same; the same bytes in another checkout path (CI's)
    hash differently, and so does a changed file in this one."""
    render_app(tmp_path / "hero")
    shutil.copytree(tmp_path / "hero", tmp_path / "ci" / "hero")
    monkeypatch.chdir(tmp_path)
    h = _checkout_plan(str(tmp_path / "hero"))
    assert h["app_dir"] == str(tmp_path / "hero")
    for spelled in ("hero", "./hero", "ci/../hero", tmp_path / "hero"):
        assert _checkout_plan(spelled)["plan_hash"] == h["plan_hash"], spelled
    ci = _checkout_plan(str(tmp_path / "ci" / "hero"))
    assert ci["requests"] == h["requests"] and ci["plan_hash"] != h["plan_hash"]  # same bytes, another path
    code = tmp_path / "hero" / "app" / "deployment.py"
    code.write_text(code.read_text() + "\n# edited\n")
    assert _checkout_plan("hero")["plan_hash"] != h["plan_hash"]


def test_the_plan_still_lists_what_the_bundle_left_out():
    """Commit 4135ac1's `excluded` key survives the P6 rewrite, unhashed."""
    left = [{"path": "app/id_utils.py", "pattern": "id_*"}]
    a = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(excluded=left))
    assert a["excluded"] == left
    assert a["plan_hash"] == build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp())["plan_hash"]


def test_resource_names_and_the_deployment_id_must_be_ascii():
    """R167: a resource name or a deployment ID with a look-alike letter (a Cyrillic es) never reaches a plan."""
    bad = [{"kind": "endpoint", "name": "gpubox-" + chr(0x0441) + "hat-a1b2c3", "action": "create", "request": {}}]
    with pytest.raises(GpuboxError) as e:
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(requests=bad))
    assert e.value.code == "non-ascii-name" and "resource name" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        build_plan(
            command="deploy", app=dataclasses.replace(APP, deployment=chr(0x0441) + DEP[1:]), revision_sha=SHA, tp=tp()
        )
    assert e.value.code == "non-ascii-name" and "deployment ID" in e.value.cause


def test_unknown_target_fields_are_a_bug():
    with pytest.raises(ValueError, match="unknown target fields"):
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(target_fields={"zone": "a"}))


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [(None, config.WARM_DEFAULT_S), ("15m", 900), ("4h", 14400), ("24h", 86400), ("90m", 5400), ("none", None)],
)
def test_warm_parses_with_a_4h_default(raw, seconds, tmp_path):
    assert config.WARM_DEFAULT_S == 14400
    assert config.parse_warm(raw, tmp_path / APP_FILE) == seconds


@pytest.mark.parametrize("raw", ["14m", "25h", "0m", "4 h", "4", "４h", 14400, ["4h"], "forever", "4h\n"])
def test_warm_outside_15_minutes_to_24_hours_is_refused(raw, tmp_path):
    """A full-width digit (U+FF14) is refused too: gpubox.toml is the project's, and only ASCII digits are a number."""
    with pytest.raises(GpuboxError) as e:
        config.parse_warm(raw, tmp_path / APP_FILE)
    assert e.value.code == "bad-config" and "warm" in e.value.cause


@pytest.mark.parametrize(
    ("seconds", "text"), [(None, "none"), (900, "15m"), (5400, "90m"), (14400, "4h"), (86400, "24h")]
)
def test_format_warm_round_trips(seconds, text, tmp_path):
    assert config.format_warm(seconds) == text
    assert config.parse_warm(text, tmp_path / APP_FILE) == seconds


def write_toml(tmp_path, extra: str) -> Path:
    p = tmp_path / APP_FILE
    p.write_text(
        f'v = 1\ndeployment = "{DEP}"\napp = "a"\nmodel = "fastino/gliner2-base-v1"\nrevision = "main"\n'
        f'template = "gliner2"\ntarget = "sagemaker"\n{extra}'
    )
    return p


@pytest.mark.usefixtures("gpubox_home")
def test_wake_and_warm_in_gpubox_toml(tmp_path):
    cfg = config.load_app(write_toml(tmp_path, ""))
    assert (cfg.wake, cfg.warm_s, cfg.wake_set) == (config.WAKE_DEFAULT, 14400, False)
    assert "wake" not in config.dump_app(cfg)  # never written for the human: their card choice is carried instead
    named = config.load_app(write_toml(tmp_path, 'wake = "start"\n'))
    assert named.wake_set and 'wake = "start"' in config.dump_app(named)
    cfg = config.load_app(write_toml(tmp_path, 'wake = "traffic"\nwarm = "none"\n'))
    assert (cfg.wake, cfg.warm_s) == ("traffic", None)  # a shared deployment, approved with no window (3.6 item 5)
    cfg = config.load_app(write_toml(tmp_path, 'idle = "off"\nwarm = "2h"\n'))
    assert cfg.warm_s is None  # idle off: always warm, no window applies (3.6 item 4)
    with pytest.raises(GpuboxError) as e:
        config.load_app(write_toml(tmp_path, 'wake = "start"\nwarm = "none"\n'))  # nothing would end it
    assert 'needs `wake = "traffic"`' in e.value.cause
    for bad in ('wake = "always"\n', 'wake = ["start"]\n'):
        with pytest.raises(GpuboxError) as e:
            config.load_app(write_toml(tmp_path, bad))
        assert '`wake` must be "start" or "traffic"' in e.value.cause
    again = config.load_app_bytes(
        config.dump_app(config.load_app(write_toml(tmp_path, 'warm = "90m"\n'))).encode(), tmp_path / APP_FILE
    )
    assert again.warm_s == 5400


def test_wake_defaults_to_what_the_committed_s4_evidence_allows():
    """Task 0's table (R17): `start` only with S4's committed pass, else the fail-safe `traffic`."""
    evidence = json.loads((REPO / "docs/spikes/p6/s4s5s8.json").read_text(encoding="utf-8"))
    assert ("start" if evidence["s4"]["passed"] is True else "traffic") == config.WAKE_DEFAULT
    assert AppConfig(DEP, "a", "", "", "custom", TargetName.SAGEMAKER).wake == config.WAKE_DEFAULT


def test_a_deploy_carries_the_last_approved_wake(gpubox_home):
    """Q4/R5: the "Will others call this?" answer is the approved plan's `wake` (plan.json in ~/.gpubox, which an
    approved apply writes). The next deploy whose gpubox.toml doesn't name `wake` carries it; gpubox.toml's own `wake`
    wins."""
    cfg = AppConfig(
        deployment=DEP,
        app="a",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="gliner2",
        target=TargetName.SAGEMAKER,
        region="us-east-1",
    )
    assert targets.deploy_choices(cfg, None) == {}
    assert targets.deploy_choices(cfg, {"command": "deploy", "wake": "traffic"}) == {"wake": "traffic"}
    assert targets.deploy_choices(cfg, {"command": "start", "wake": "start"}) == {"wake": "start"}
    assert targets.deploy_choices(cfg, {"command": "deploy"}) == {}  # a plan from before P6: the default applies
    assert targets.deploy_choices(cfg, {"command": "down", "wake": None}) == {}
    named = dataclasses.replace(cfg, wake="start", wake_set=True)
    assert targets.deploy_choices(named, {"command": "deploy", "wake": "traffic"}) == {}


def _offline_user(gpubox_home) -> None:
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')


def test_the_approved_rerender_carries_the_plans_own_inputs(gpubox_home):
    """G9: a `start` plans what is deployed (the deploy's approved wake and window, from plan.json and the ledger), and
    its approval's re-render does the same, so the hash matches and the apply goes on to the operator assume (which
    fails here: no credentials), never to plan-changed, whichever window and wake the deployment was approved with."""
    _offline_user(gpubox_home)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    deployed(DEP)
    last = state.last_plan(DEP)
    assert last is not None
    em, hashes = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False), set()
    windows = (
        {},
        {"wake": "traffic", "warm_s": 3600},
        {"wake": "traffic", "warm_s": None},
        {"wake": "start", "warm_s": 1800},
    )
    for window in windows:
        state.atomic_write_json(state.plan_path(DEP), {**last, **window})
        doc = targets.make_plan("start", targets.config_for("start", DEP), UserConfig.load(), region="us-east-1")
        hashes.add(doc["plan_hash"])
        approval = Approval(DEP, doc["plan_hash"], "fixture", "2026-10-12T10:00:00.000Z")
        with pytest.raises(GpuboxError) as e:
            approve_operator(doc, approval, em)
        assert e.value.code == "no-credentials", e.value.to_dict()
    assert len(hashes) == 4


def test_stop_and_start_carry_the_deployed_wake_and_only_start_has_a_window(gpubox_home):
    """A deployment from before P6 (no `wake` in plan.json) plans with the defaults (design 11.3-4); one deployed with
    traffic wake and a 1 h window keeps both on its next start, and a stop has no window of its own."""
    _offline_user(gpubox_home)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    deployed(DEP)
    old = SageMakerTarget().config_for("start", DEP)
    assert (old.wake, old.warm_s) == (config.WAKE_DEFAULT, config.WARM_DEFAULT_S)
    last = state.last_plan(DEP)
    assert last is not None
    state.atomic_write_json(state.plan_path(DEP), {**last, "wake": "traffic", "warm_s": 3600})
    start = targets.make_plan(
        "start", SageMakerTarget().config_for("start", DEP), UserConfig.load(), region="us-east-1"
    )
    stop = targets.make_plan("stop", SageMakerTarget().config_for("stop", DEP), UserConfig.load(), region="us-east-1")
    assert (start["wake"], start["warm_s"], start["app_dir"]) == ("traffic", 3600, None)
    assert (stop["wake"], stop["warm_s"], stop["app_dir"]) == ("traffic", None, None)


@pytest.fixture
def bundle_target(gpubox_home, tmp_path):
    """A blank app (no model, so no Hub read) whose gpubox.toml and index entry are what `gpubox init` writes."""
    _offline_user(gpubox_home)
    hero = tmp_path / "hero"
    render_app(hero)
    cfg = AppConfig(DEP, "gliner2-base-v1", "", "", "gliner2", TargetName.SAGEMAKER, "us-east-1")
    (hero / APP_FILE).write_text(dump_app(cfg))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(hero)})
    targets.register(BundleTarget())
    try:
        yield hero
    finally:
        targets.unregister("sagemaker")


def test_make_plan_hashes_the_bundle_and_the_planned_dir(bundle_target, tmp_path, monkeypatch):
    """G8: the plan names the bundle by its sha256 (the bytes themselves never reach the doc); a deploy hashes its app
    dir as an absolute path (`--dir hero` and the indexed path agree), a lifecycle command hashes none, and the last
    approved wake is carried."""
    hero, user = bundle_target, UserConfig.load()
    monkeypatch.chdir(tmp_path)
    doc = targets.make_plan(
        "deploy", SageMakerTarget().config_for("deploy", DEP), user, region="us-east-1", app_dir=hero
    )
    assert build(hero / "app").sha256 == doc["requests"][0]["request"]["Sha256"] and "artifacts" not in doc
    assert doc["app_dir"] == str(hero) and doc["wake"] == config.WAKE_DEFAULT
    relative = targets.make_plan(
        "deploy", SageMakerTarget().config_for("deploy", DEP), user, region="us-east-1", app_dir=Path("hero")
    )
    assert relative["plan_hash"] == doc["plan_hash"]
    state.atomic_write_json(state.plan_path(DEP), {"command": "deploy", "wake": "traffic", "warm_s": 14400})
    carried = targets.make_plan(
        "deploy", SageMakerTarget().config_for("deploy", DEP), user, region="us-east-1", app_dir=hero
    )
    assert carried["wake"] == "traffic"
    deployed(DEP)  # once something is deployed, a start plans what is, even when given the app dir: none is hashed
    start = targets.make_plan(
        "start", SageMakerTarget().config_for("start", DEP), user, region="us-east-1", app_dir=hero
    )
    assert start["app_dir"] is None and start["command"] == "start"


def test_a_quality_risk_gained_between_the_card_and_the_apply_is_plan_changed(bundle_target):
    """Fix round 1, consent-init-1: the apply's own re-render (_approved), minutes after the card, of a plan approved
    without a quality risk whose gpubox.toml has since gained one: the eval gate's refusal (whose fix says to re-run a
    gated command with the flag) is plan-changed instead, as consent.rendered makes it on the card. A plan approved
    with the risk renders on, to the operator assume."""
    from gpubox.contracts import engine_args as knobs
    from tests.harness.stand_in import BundleTarget

    plain = targets.make_plan(
        "deploy",
        SageMakerTarget().config_for("deploy", DEP),
        UserConfig.load(),
        region="us-east-1",
        app_dir=bundle_target,
    )
    risky = targets.make_plan(
        "deploy",
        SageMakerTarget().config_for("deploy", DEP),
        UserConfig.load(),
        region="us-east-1",
        app_dir=bundle_target,
        accept_quality_risk=True,
    )

    class Gated(BundleTarget):
        """The stand-in once gpubox.toml holds [engine_args] dtype = "float32" (the real gate decides)."""

        def plan(self, ctx):
            knobs.check("vllm", {"dtype": "float32"}, accept_quality_risk=ctx.accept_quality_risk)
            return super().plan(ctx)

    targets.register(Gated())
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        approve_operator(plain, Approval(DEP, plain["plan_hash"], "approve", "t"), em)
    assert (e.value.code, e.value.fix) == ("plan-changed", "plan again and approve the new plan"), e.value.to_dict()
    assert "quality risk" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        approve_operator(risky, Approval(DEP, risky["plan_hash"], "approve", "t"), em)
    assert e.value.code == "no-credentials", e.value.to_dict()


def test_the_approved_rerender_carries_the_plans_app_dir(bundle_target):
    """G9 for a deploy: the re-render plans the plan's own app dir, so a deploy planned with --dir re-renders to the
    same hash and goes on to the operator assume (no credentials here). app/ edited after the approval stops it with
    plan-changed, before any write."""
    hero = bundle_target
    doc = targets.make_plan(
        "deploy", SageMakerTarget().config_for("deploy", DEP), UserConfig.load(), region="us-east-1", app_dir=hero
    )
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    approval = Approval(DEP, doc["plan_hash"], "fixture", "2026-10-12T10:00:00.000Z")
    with pytest.raises(GpuboxError) as e:
        approve_operator(doc, approval, em)
    assert e.value.code == "no-credentials", e.value.to_dict()
    code = hero / "app" / "deployment.py"
    code.write_text(code.read_text() + "\n# edited after approval\n")
    with pytest.raises(GpuboxError) as e:
        approve_operator(doc, approval, em)
    assert e.value.code == "plan-changed"


def test_rerender_takes_only_the_records_identity_and_its_plans_four_inputs(bundle_target):
    """P6 salvage T2, section 3: targets.rerender renders a pending record's plan as gpubox plan does (the target's
    config_for and make_plan). From the record it takes the deployment and the command, and from its plan only the app
    dir, the region, the instance type and whether it took a quality risk (consent.PLAN_INPUTS, read as a boolean:
    merge review consent-2): everything else in it (an agent can edit it) is never read, so the render is the plan's
    own. Another instance type renders another plan; another app dir is app-dir-moved; a risk planted in an intact
    record renders a plan whose quality_risk differs, so consent refuses it plan-changed, naming quality_risk."""
    from gpubox import consent
    from gpubox.plan import plan_hash

    assert (consent.PLAN_INPUTS, consent.RISK_INPUT) == (("app_dir", "region", "instance_type"), "quality_risk")
    hero = bundle_target
    doc = targets.make_plan(
        "deploy", SageMakerTarget().config_for("deploy", DEP), UserConfig.load(), region="us-east-1", app_dir=hero
    )
    junk = {k: "planted" for k in doc if k not in {"app_dir", "region", "instance_type"}}
    rec = {
        "deployment": DEP,
        "command": "deploy",
        "plan_hash": "0" * 64,
        "warnings": [],
        "plan": {**junk, "app_dir": doc["app_dir"], "region": "us-east-1", "instance_type": doc["instance_type"]},
    }
    assert targets.rerender(rec) == doc
    other = targets.rerender({**rec, "plan": {**rec["plan"], "instance_type": "ml.g6.xlarge"}})
    assert other["instance_type"] == "ml.g6.xlarge" and other["plan_hash"] != doc["plan_hash"]
    with pytest.raises(GpuboxError) as e:
        targets.rerender({**rec, "plan": {**rec["plan"], "app_dir": str(hero.parent)}})
    assert e.value.code == "app-dir-moved"
    with pytest.raises(GpuboxError) as e:  # the record's command, not its plan's: a deploy's app dir with a stop
        targets.rerender({**rec, "command": "stop"})
    assert e.value.code == "not-deployed"
    planted = {**doc, "quality_risk": ["planted"]}
    planted.pop("plan_hash", None)
    planted["plan_hash"] = plan_hash(planted)
    risky = {"deployment": DEP, "command": "deploy", "plan_hash": planted["plan_hash"], "plan": planted}
    assert consent.PendingRecord.from_dict(risky).intact()
    with pytest.raises(GpuboxError) as e:
        consent.rendered(risky)
    assert e.value.code == "plan-changed" and e.value.cause.endswith(": its quality_risk differs"), e.value.cause


def test_rerender_takes_the_quality_risk_the_plan_was_made_with(bundle_target):
    """Final review docs I1 on P6's flow: a deploy made with --accept-quality-risk records the risk (`quality_risk`,
    hashed), and the approval's own render takes the same risk, so it renders the same plan (and its card shows the
    risk); the same record without it renders a plan without the risk, which is another plan."""
    hero = bundle_target
    risky = targets.make_plan(
        "deploy",
        SageMakerTarget().config_for("deploy", DEP),
        UserConfig.load(),
        region="us-east-1",
        app_dir=hero,
        accept_quality_risk=True,
    )
    assert risky["quality_risk"] == ["pooling=mean"]
    plan = {"app_dir": risky["app_dir"], "region": "us-east-1", "instance_type": risky["instance_type"]}
    rec = {"deployment": DEP, "command": "deploy", "plan_hash": risky["plan_hash"], "plan": plan}
    assert targets.rerender({**rec, "plan": {**plan, "quality_risk": risky["quality_risk"]}}) == risky
    plain = targets.rerender(rec)
    assert "quality_risk" not in plain and plain["plan_hash"] != risky["plan_hash"]


def test_an_edit_after_the_rerender_is_plan_changed_at_the_bundle_phase(bundle_target):
    """R1 (it replaces P6's T2 pause and snapshot): app/ edited once the approval's re-render passed, before the
    upload, is caught where the bundle is built for upload. apply.deploy builds it in memory and compares its sha256
    with the approved request's, so it fails `plan-changed` at the `bundle` phase, before any S3 call, and the bytes
    it would upload are only ever the bytes it hashed. The session here has no credentials: nothing reaches AWS."""
    import boto3

    from gpubox.targets.sagemaker import apply
    from gpubox.targets.sagemaker.aws import OperatorAws, Stack

    hero = bundle_target
    doc = targets.make_plan(
        "deploy", SageMakerTarget().config_for("deploy", DEP), UserConfig.load(), region="us-east-1", app_dir=hero
    )
    code = hero / "app" / "deployment.py"
    code.write_text(code.read_text() + "\n# edited after the re-render\n")
    stack = Stack(
        "gpubox", "arn:aws:iam::123456789012:role/gpubox", "r", "gpubox-123456789012-us-east-1", "0.9.1-draft"
    )
    aws = OperatorAws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        apply.deploy(doc, em, aws=aws, app_dir=hero)
    assert (e.value.code, e.value.cause) == ("plan-changed", "app/ changed after the plan was approved")
    failed = [ev for ev in read_events(state.events_path(DEP)) if ev["status"] == "failed"]
    assert [ev["phase"] for ev in failed] == ["bundle"]


def _applied(doc: dict) -> None:
    """What an apply records before its first call (apply.deploy, lifecycle.run): the ledger's plan record (the
    header for a first plan) and plan.json."""
    LedgeredWriter(None, Ledger(state.ledger_path(DEP))).record_plan(doc)
    state.atomic_write_json(state.plan_path(DEP), doc)


def test_a_deploy_keeps_its_bundle_request_where_a_stop_or_a_start_leaves_it(gpubox_home):
    """Task 17 review M-6: plan.json holds the last approved plan of any command, so a stop or a start overwrites the
    deploy's bundle request there; apply.deploy also keeps that request (and only that) in deployments/<id>/deployed.json,
    which the consent view reads to diff the next deploy's code."""
    from gpubox.targets.sagemaker import apply
    from tests.harness.helpers import sample_doc

    files = {"app/a.py": "1"}
    bundle = {
        "kind": "bundle",
        "name": "s3://b/bundles/" + "a" * 64 + ".tar.gz",
        "action": "create",
        "request": {"Sha256": "a" * 64, "Files": list(files), "FileSha256": files},
    }
    doc = sample_doc(
        requests=[bundle, {"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "create", "request": {}}]
    )
    assert state.last_deploy(DEP) is None
    apply.record_deployed(doc)
    assert state.last_deploy(DEP) == {"v": 1, "plan_hash": doc["plan_hash"], "requests": [bundle]}
    assert state.deployed_path(DEP) == state.dep_dir(DEP) / "deployed.json"


def _serving(gpubox_home, wake: str, warm_s: int | None, idle: str = "on") -> None:
    """The hero deployed (ledger and index), then a deploy approved with this wake, window and idle applied over it."""
    _offline_user(gpubox_home)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    deployed(DEP)
    app = dataclasses.replace(APP, idle=idle)
    _applied(build_plan(command="deploy", app=app, revision_sha=SHA, tp=tp(wake=wake, warm_s=warm_s)))


def _plan(command: str, **kw) -> dict:
    return targets.make_plan(
        command, SageMakerTarget().config_for(command, DEP), UserConfig.load(), region="us-east-1", **kw
    )


@pytest.mark.parametrize(
    ("wake", "warm_s", "idle"),
    [
        ("start", 7200, "on"),
        ("traffic", 3600, "on"),
        ("traffic", None, "on"),
        ("traffic", None, "off"),
        ("start", None, "off"),
    ],
)
def test_a_start_after_a_stop_rearms_the_deploys_window(gpubox_home, wake, warm_s, idle):
    """I1: a stop warms nothing, so its own window is None, and lifecycle.run writes that stop plan to plan.json; the
    start after it still re-arms the window, and the idle, the deploy was approved with, stop after stop. (start,
    None) is an idle = "off" deployment: always warm, approved that way."""
    _serving(gpubox_home, wake, warm_s, idle)
    for _ in range(2):
        stop = _plan("stop")
        assert (stop["wake"], stop["warm_s"], stop["idle"]) == (wake, None, idle)
        _applied(stop)
        start = _plan("start")
        assert (start["wake"], start["warm_s"], start["idle"]) == (wake, warm_s, idle)
        _applied(start)


def test_a_ledger_without_a_recorded_idle_infers_it_from_the_window(gpubox_home):
    """A window recorded before idle was (round 1's records): (start, None) can only have been approved for
    idle = "off", so that is the idle a start plans with; any other window plans idle on."""
    _offline_user(gpubox_home)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    deployed(DEP)
    ledger = Ledger(state.ledger_path(DEP))
    ledger.append("plan", plan_hash="1" * 64, command="deploy", wake="start", warm_s=None)
    assert (_plan("start")["warm_s"], _plan("start")["idle"]) == (None, "off")
    ledger.append("plan", plan_hash="2" * 64, command="start", wake="traffic", warm_s=None)
    assert _plan("start")["idle"] == "on"


def test_a_stop_over_a_ledger_without_a_window_falls_back_to_the_defaults(gpubox_home):
    """A ledger from before the window was recorded (the deploy's plan record has none), then a stop in plan.json: the
    start plans the defaults, never the stop's own None."""
    _offline_user(gpubox_home)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    deployed(DEP)  # the header records no window
    stop = _plan("stop")
    state.atomic_write_json(state.plan_path(DEP), stop)
    Ledger(state.ledger_path(DEP)).append("plan", plan_hash=stop["plan_hash"], command="stop")
    assert (stop["wake"], stop["warm_s"]) == (config.WAKE_DEFAULT, None)
    assert (_plan("start")["wake"], _plan("start")["warm_s"]) == (config.WAKE_DEFAULT, config.WARM_DEFAULT_S)


def test_the_last_approved_start_window_is_the_one_rearmed(gpubox_home):
    """A start approved with another window is the person's latest choice: the next start after a stop re-arms that
    one, not the deploy's."""
    _serving(gpubox_home, "start", 7200)
    _applied(build_plan(command="start", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=1800)))
    _applied(_plan("stop"))
    assert _plan("start")["warm_s"] == 1800


def test_a_down_then_a_deploy_keeps_the_humans_traffic_wake(bundle_target):
    """M8, Q4/R5: the down plan (no wake) that plan.json then holds doesn't hide the person's last approved wake from
    the next deploy of the same deployment."""
    hero = bundle_target
    _applied(build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="traffic", warm_s=14400)))
    down = build_plan(command="down", app=APP, revision_sha=SHA, tp=tp())
    Ledger(state.ledger_path(DEP)).append("plan", plan_hash=down["plan_hash"], command="down")  # as teardown does
    state.atomic_write_json(state.plan_path(DEP), down)
    assert down["wake"] is None and _plan("deploy", app_dir=hero)["wake"] == "traffic"


def test_an_idle_off_deploy_may_have_no_window(bundle_target):
    """idle = "off" is the one start-wake deployment with no window (an always-warm copy the person approved): its
    deploy plans (start, None)."""
    hero = bundle_target
    assert _plan("deploy", app_dir=hero)["warm_s"] == config.WARM_DEFAULT_S
    cfg = AppConfig(
        DEP, "gliner2-base-v1", "", "", "gliner2", TargetName.SAGEMAKER, "us-east-1", idle="off", warm_s=None
    )
    (hero / APP_FILE).write_text(dump_app(cfg))
    doc = _plan("deploy", app_dir=hero)
    assert (doc["wake"], doc["warm_s"]) == ("start", None)


def test_a_window_is_whole_minutes_in_every_schema_and_shown_exactly():
    """M1: a plan's warm_s is whole minutes from 15 min to 24 h, so format_warm shows exactly what is hashed, and a
    round trip (format, then parse) can't move the hash."""
    with pytest.raises(ValueError, match="whole minutes"):
        config.format_warm(1000)
    doc = public_view(build_plan(command="start", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=960)))
    validate_doc("plan", doc)
    for bad in (1000, 840, 86460):
        with pytest.raises(SchemaError):
            validate_doc("plan", {**doc, "warm_s": bad})


def test_the_apply_refuses_requests_the_approved_hash_does_not_cover(gpubox_home):
    """M3: the doc's requests are what the apply executes, so the doc must hash to its own plan_hash before anything
    else; a re-render alone would pass (it reproduces the approved hash), and the apply would run the edited requests."""
    _serving(gpubox_home, "start", 7200)
    doc = _plan("start")
    edited = copy.deepcopy(doc)
    edited["requests"][0]["request"]["MaxCapacity"] = 5  # five copies, under the hash approved for one
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    approval = Approval(DEP, doc["plan_hash"], "fixture", "2026-10-12T10:00:00.000Z")
    with pytest.raises(GpuboxError) as e:
        approve_operator(edited, approval, em)
    assert (e.value.code, e.value.cause) == ("plan-changed", "the plan's contents don't match its hash")
    with pytest.raises(GpuboxError) as e:
        approve_operator(doc, approval, em)
    assert e.value.code == "no-credentials"  # the unedited doc goes on to the operator assume


def test_the_eval_gate_is_hashed_and_a_plan_without_one_hashes_as_before():
    """R9: the gate's verdict is part of what the person approves, so the hash binds it; a plan with none has no
    `gate` key, so every other plan hashes as before. plan --json's schema takes it."""
    base = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp())
    failed = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(gate={"verdict": "failed", "why": "w"}))
    passed = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(gate={"verdict": "passed", "why": "w"}))
    assert "gate" in HASHED and "gate" not in base and failed["gate"] == {"verdict": "failed", "why": "w"}
    assert len({base["plan_hash"], failed["plan_hash"], passed["plan_hash"]}) == 3
    validate_doc("plan", public_view(failed))
    with pytest.raises(SchemaError):
        validate_doc("plan", {**public_view(failed), "gate": {"why": "w"}})


AUTO = {"gated": "auto", "private": False, "licence": "mit"}


def test_hub_access_is_hashed_and_a_plan_without_it_hashes_as_before():
    """W5: a gated or private repo's access is on the card, so the hash binds it; a public, ungated repo's plan has
    no `hub_access` key and hashes as it did. plan --json's schema takes it."""
    base = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp())
    auto = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), access=AUTO)
    manual = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), access={**AUTO, "gated": "manual"})
    assert "hub_access" in HASHED and "hub_access" not in base and auto["hub_access"] == AUTO
    assert len({base["plan_hash"], auto["plan_hash"], manual["plan_hash"]}) == 3
    none = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), access=None)
    assert json.dumps(none) == json.dumps(base)  # byte for byte; its hash is the golden one (test_token_price_...)
    validate_doc("plan", public_view(auto))
    for junk in (
        {"gated": "auto"},
        {**AUTO, "gated": 5},
        {**AUTO, "private": "no"},
        {**AUTO, "licence": {"x": 1}},
        {**AUTO, "licence": "x" * 201},
        {**AUTO, "token": "x"},
    ):
        with pytest.raises(SchemaError):
            validate_doc("plan", {**public_view(auto), "hub_access": junk})


def test_a_gate_verdict_that_changes_after_filing_is_plan_changed(gpubox_home):
    """The approving process renders the plan again (consent.rendered): a verdict other than the one filed (the run's
    eval.json rewritten since) is plan-changed, naming the gate, before anything shows."""
    from gpubox import consent
    from tests.harness.stand_in import PlannedTarget, file_plan

    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    t = PlannedTarget(gate={"verdict": "failed", "why": "the 95% lower bound -0.0100 <= +0.00"})
    targets.register(t)
    try:
        rec = file_plan()
        assert consent.rendered(rec)["gate"]["verdict"] == "failed"
        t.fields["gate"] = {"verdict": "passed", "why": "the 95% lower bound +0.0100 > +0.00"}
        with pytest.raises(GpuboxError) as e:
            consent.rendered(rec)
    finally:
        targets.unregister("sagemaker")
    assert e.value.code == "plan-changed" and "its gate differs" in e.value.cause, e.value.to_dict()

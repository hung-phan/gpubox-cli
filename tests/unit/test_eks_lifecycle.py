"""EKS stop and start (M4b Task 3, ruling 26): their plans from the index, the ledger and plan.json alone (no kubectl
call: PATH holds none), down after a stop, invoke of a stopped deployment, ruling 38's generation across a stop and a
start, and the CLI's result lines. The ledger and plan.json are written as the approving process writes them; the k3d
tier runs the applies (tests/integration/k3d/test_k3d_lifecycle.py)."""

import dataclasses

import pytest
import yaml

from gpubox import config, state, targets
from gpubox.cli.base import Globals
from gpubox.cli.lifecycle import _done
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events, validate_doc
from gpubox.invoke import eks as invoke_eks
from gpubox.invoke.request import InvokeRequest
from gpubox.ledger import Ledger
from gpubox.plan import build_plan, plan_hash, public_view
from gpubox.targets.eks import card as eks_card, portforward, rayservice, target, teardown, workload
from gpubox.targets.eks.plan import lifecycle as deployed_plan
from gpubox.targets.eks.view import EksView
from tests.unit.test_eks_idle import CFG, DEP, deployed, idle_plan

RS, CM = f"gpubox-{DEP}", f"gpubox-{DEP}-code"
WARM = dataclasses.replace(CFG, idle="off", preset="warm")


@pytest.fixture(autouse=True)
def no_kubectl(tmp_path, monkeypatch):
    """No kubectl on PATH: a call to it would end kubectl-missing, so each test shows it made none."""
    bare = tmp_path / "bare"
    bare.mkdir()
    monkeypatch.setenv("PATH", str(bare))


def doc_of(command: str) -> dict:
    """The plan document, made as `gpubox stop|start` and its approval's re-render make it: from what is deployed."""
    doc = targets.make_plan(command, target.EksTarget().config_for(command, DEP), config.UserConfig(), region=None)
    validate_doc("plan", public_view(doc))
    return doc


def stopped() -> None:
    """What an approved stop leaves in the ledger: its plan record, then the RayService's `deleted`."""
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, {"deployment": DEP, "command": "stop", "plan_hash": "5" * 64})
    led.append("deleted", resource_kind="rayservice", name=RS)
    state.update_deployment(DEP, target="eks", state="stopped")


def codes(doc: dict) -> list[str]:
    return [w["code"] for w in doc["warnings"]]


def scaling(doc: dict) -> dict:
    (rs,) = [r for r in doc["requests"] if r["kind"] == "rayservice"]
    return yaml.safe_load(rs["request"]["spec"]["serveConfigV2"])["applications"][0]["deployments"][0][
        "autoscaling_config"
    ]


# ---- stop ------------------------------------------------------------------------------------------------------


def test_stop_plans_the_rayservice_delete_and_nothing_once_stopped(gpubox_home, tmp_path):
    plan, _live = deployed(tmp_path)
    doc = doc_of("stop")
    assert doc["requests"] == [
        {
            "kind": "rayservice",
            "name": RS,
            "action": "delete",
            "api": "kubectl:delete",
            "request": {"kind": "rayservice", "name": RS},
        }
    ]
    teardown.lint(doc["requests"], DEP)  # down's linter takes it as it is
    assert codes(doc) == ["eks-stop"] and "keeps the code ConfigMap" in eks_card.STOP["message"]
    assert (doc["smoke"], doc["contract"]) == (plan["smoke"], plan["contract"])  # carried for the next start
    stopped()
    doc = doc_of("stop")
    assert (doc["requests"], codes(doc)) == ([], ["already-stopped"])


def test_down_after_a_stop_deletes_only_the_configmap(gpubox_home, tmp_path):
    deployed(tmp_path)
    stopped()
    reqs = teardown.down_requests(Ledger(state.ledger_path(DEP)).replay(), DEP)
    assert [(r["kind"], r["name"], r["action"]) for r in reqs] == [("configmap", CM, "delete")]
    assert codes(doc_of("down")) == []  # first-user trial 4: a down has no scaling to warn about


def test_a_stop_plan_naming_another_object_is_refused_before_any_cluster_call(gpubox_home, tmp_path):
    deployed(tmp_path)
    doc = doc_of("stop")
    other = "gpubox-other-a1b2c3"
    doc["requests"] = [{**doc["requests"][0], "name": other, "request": {"kind": "rayservice", "name": other}}]
    with pytest.raises(GpuboxError) as e:
        target.EksTarget().apply(doc, None, None)  # neither the approval nor the emitter is reached
    assert e.value.code == "lint"


# ---- start -----------------------------------------------------------------------------------------------------


def test_start_of_a_stopped_deployment_creates_the_deployed_request_again(gpubox_home, tmp_path):
    plan, _live = deployed(tmp_path)
    stopped()
    doc = doc_of("start")
    assert [(r["kind"], r["action"]) for r in doc["requests"]] == [
        ("configmap", "none"),
        ("rayservice", "create"),
        ("bundle", "none"),
    ]
    (rs,) = [r for r in doc["requests"] if r["kind"] == "rayservice"]
    assert rs["request"] == plan["requests"][1]["request"] and rs["live"] is None  # byte for byte, a new object
    assert doc["requests"][0]["request"] == plan["requests"][0]["request"]  # the ConfigMap the check proves live
    assert codes(doc) == ["eks-start", "eks-idle", "eks-one-worker", "eks-in-cluster-callers"]
    assert (doc["smoke"], doc["contract"], doc["wake"], doc["idle"]) == (plan["smoke"], plan["contract"], "start", "on")


@pytest.mark.parametrize("how", ["idle off", "preset warm"])
def test_a_warm_deployment_starts_warm(gpubox_home, tmp_path, how):
    """I5's case: after `idle off`'s apply (plan.json then holds its RayService request) and a stop, start creates the
    request with min_replicas 1, and so does a deploy with preset warm."""
    _plan, live = deployed(tmp_path, cfg=WARM if how == "preset warm" else CFG)
    if how == "idle off":  # what lifecycle.idle writes: the ledger's plan record, then plan.json
        off = build_plan(
            command="idle", app=dataclasses.replace(CFG, idle="off"), revision_sha="", tp=idle_plan(live, "off")
        )
        workload.record(Ledger(state.ledger_path(DEP)), off)
        state.atomic_write_json(state.plan_path(DEP), off)
    stopped()
    doc = doc_of("start")
    assert (scaling(doc)["min_replicas"], doc["idle"]) == (1, "off")
    assert codes(doc)[:2] == ["eks-start", "eks-warm"]


@pytest.mark.parametrize("cfg", [CFG, WARM], ids=["idle-on", "idle-off"])
def test_start_of_a_deployment_that_isnt_stopped_only_sends_the_deploys_smoke(gpubox_home, tmp_path, cfg):
    plan, _live = deployed(tmp_path, cfg=cfg)
    doc = doc_of("start")
    assert (doc["requests"], doc["smoke"], doc["contract"]) == ([], plan["smoke"], plan["contract"])
    want = ["eks-start-wakes", "eks-idle"] if cfg.idle == "on" else ["eks-warm"]  # a warm worker needs no wake
    assert codes(doc) == [*want, "eks-one-worker", "eks-in-cluster-callers"]
    assert eks_card.start_wakes()["message"].endswith("it scales to zero again after 20 idle minutes")
    assert (eks_card.IDLE["on"] in doc["warnings"]) == (cfg.idle == "on")  # every idle-on card's in-cluster wake line


def test_start_without_the_code_configmap_is_not_deployed(gpubox_home, tmp_path):
    deployed(tmp_path)
    stopped()
    Ledger(state.ledger_path(DEP)).append("deleted", resource_kind="configmap", name=CM)  # a down killed part way
    with pytest.raises(GpuboxError) as e:
        doc_of("start")
    assert e.value.code == "not-deployed" and e.value.fix.startswith(f"run gpubox down -d {DEP}")


def killed_start(tmp_path) -> tuple[dict, dict]:
    """A start that died between its RayService's `intent` and `created` (apply_objects' window), after a stop."""
    plan, live = deployed(tmp_path)
    stopped()
    Ledger(state.ledger_path(DEP)).append("intent", resource_kind="rayservice", name=RS)
    return plan, {"metadata": {**live["metadata"], "uid": "u-made", "generation": 1}}


def test_a_killed_start_resumes_from_what_it_made(gpubox_home, tmp_path):
    """Review minor 2: nothing made is created again; what it made, with the request's spec hash, is adopted with no
    apply (action none), as deploy's resume adopts one; a changed one is a foreign edit."""
    plan, made = killed_start(tmp_path)
    st, last = Ledger(state.ledger_path(DEP)).replay(), state.last_plan(DEP) or {}
    assert [(r["action"], r["live"]) for r in deployed_plan.start_requests(st, last, None)[1:2]] == [("create", None)]
    (rs,) = deployed_plan.start_requests(st, last, made)[1:2]
    assert (rs["action"], rs["live"], rs["request"]) == (
        "none",
        rayservice.identity(made),
        plan["requests"][1]["request"],
    )
    edited = {"metadata": {**made["metadata"], "annotations": {"gpubox/spec-sha256": "0" * 64}}}
    with pytest.raises(GpuboxError) as e:
        deployed_plan.start_requests(st, last, edited)
    assert (e.value.code, e.value.fix) == ("foreign-edit", "run gpubox stop, then gpubox start")


def test_a_killed_starts_plan_reads_what_it_made(gpubox_home, tmp_path):
    """The resume's one cluster read: with no kubectl on PATH it is kubectl-missing, never a smoke-only start."""
    killed_start(tmp_path)
    with pytest.raises(GpuboxError) as e:
        doc_of("start")
    assert e.value.code == "kubectl-missing"


@pytest.mark.parametrize("command", ["stop", "start"])
@pytest.mark.parametrize(("indexed", "code"), [("deleted", "not-deployed"), ("down-incomplete", "down-incomplete")])
def test_a_deleted_or_half_down_deployment_has_no_stop_or_start(gpubox_home, tmp_path, command, indexed, code):
    deployed(tmp_path)
    state.update_deployment(DEP, target="eks", state=indexed)
    with pytest.raises(GpuboxError) as e:
        doc_of(command)
    assert e.value.code == code


@pytest.mark.parametrize("command", ["stop", "start"])
def test_a_ledger_with_no_rayservice_is_not_deployed(gpubox_home, command):
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header",
        deployment=DEP,
        target="eks",
        plan_hash="1" * 64,
        command="deploy",
        context="ctx",
        cluster_arn="a",
        cluster_server="https://a",
        cluster_ca_sha256="0" * 64,
        namespace="team-a",
    )
    with pytest.raises(GpuboxError) as e:
        doc_of(command)
    assert (e.value.code, e.value.cause) == ("not-deployed", f"{DEP} has no RayService")


@pytest.mark.parametrize("command", ["stop", "start"])
def test_an_approval_for_another_plan_is_refused_before_any_cluster_call(gpubox_home, tmp_path, command):
    deployed(tmp_path)
    doc = doc_of(command)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        target.EksTarget().apply(doc, Approval(DEP, "9" * 64, "fixture", "now"), em)
    assert (e.value.code, e.value.emitted) == ("plan-changed", True)
    assert [x["phase"] for x in read_events(state.events_path(DEP)) if x["status"] == "failed"] == ["consent"]
    assert plan_hash(doc) == doc["plan_hash"]


# ---- ruling 38 across a stop and a start, and invoke -------------------------------------------------------------


def test_a_foreign_edit_after_a_stop_and_a_start_is_still_refused(gpubox_home, tmp_path):
    """The stop leaves the deleted object's generation record; start overwrites it with its new object's (rayservice.prove
    once Ready). Until then the new object is unrecorded (the check can't run), after it an outside edit is refused."""
    _plan, live = deployed(tmp_path)
    stopped()
    led = Ledger(state.ledger_path(DEP))
    led.append("intent", resource_kind="rayservice", name=RS)  # start's apply_objects
    led.append("created", resource_kind="rayservice", name=RS, uid="u-new")
    new = {"metadata": {**live["metadata"], "uid": "u-new", "generation": 1}}
    assert deployed_plan.foreign_edit(led.replay(), new) is None and deployed_plan.unrecorded(led.replay(), new)
    rayservice.record_generation(led, new)  # start's prove, once Ready
    assert deployed_plan.unrecorded(led.replay(), new) == [] and idle_plan(new, "off").requests[1]["action"] == "update"
    with pytest.raises(GpuboxError) as e:
        idle_plan({"metadata": {**new["metadata"], "generation": 2}}, "off")
    assert e.value.code == "foreign-edit"


def test_invoke_of_a_stopped_deployment_is_zero_copies_with_no_kubectl_call(gpubox_home, tmp_path):
    deployed(tmp_path)
    stopped()
    with pytest.raises(GpuboxError) as e:
        invoke_eks.EksCaller(portforward.Forwards(), DEP).call(InvokeRequest(b"{}", route="/"))
    assert (e.value.cls, e.value.code, e.value.fix) == ("invoke", "zero-copies", "run `gpubox start` (needs consent)")


# ---- the CLI's result lines --------------------------------------------------------------------------------------


def test_a_stranger_stop_leaves_is_a_warning_and_not_deleted(capsys):
    """Review minor 1: teardown.delete returns a same-named RayService the ledger didn't record; stop counts it out of
    `deleted` and warns foreign-object, and its line never says the head and workers are gone."""
    plan = {"deployment": DEP, "namespace": "team-a", "requests": [{"kind": "rayservice", "name": RS}]}
    assert rayservice.stop_result(plan, []) == {"command": "stop", "deployment": DEP, "target": "eks", "deleted": 1}
    result = rayservice.stop_result(plan, [{"kind": "rayservice", "name": RS}])
    (w,) = result["warnings"]
    assert (result["deleted"], w["code"]) == (0, "foreign-object") and w["message"].startswith(
        f"rayservice {RS} in team-a isn't the one gpubox made, so gpubox left it as it is"
    )
    _done(Globals(), EksView(), result)
    lines = capsys.readouterr().out.strip().splitlines()
    head = f"{DEP}: stop done; gpubox's own RayService is gone, but one of its name that gpubox didn't make is still there."
    assert lines == [head, f"warning foreign-object: {w['message']}"]


def test_the_stop_and_start_lines(capsys):
    _done(Globals(), EksView(), {"command": "stop", "deployment": DEP, "target": "eks", "deleted": 1})
    out = capsys.readouterr().out.strip()
    assert out.startswith(f"{DEP}: stop done; the head and every worker are gone") and "ConfigMap stays" in out
    _done(Globals(), EksView(), {"command": "stop", "deployment": DEP, "target": "eks", "deleted": 0})
    assert capsys.readouterr().out.startswith(f"{DEP}: stop done; it was stopped already. gpubox start brings it back")
    for idle in ("on", "off"):
        _done(Globals(), EksView(), {"command": "start", "deployment": DEP, "target": "eks", "idle": idle})
        assert capsys.readouterr().out.strip() == (
            f"{DEP}: start done; it serves ({eks_card.IDLE[idle]['message']}). "
            f"Try: gpubox invoke -d {DEP} --data '<json>'."
        )


def test_start_hold_is_refused_on_eks(gpubox_home, tmp_path):
    """Keep warm is SageMaker's (2026-10-24): `gpubox start --hold` on EKS is refused, not silently ignored."""
    deployed(tmp_path)
    stopped()
    cfg = target.EksTarget().config_for("start", DEP)
    cfg.hold_s = 1800
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("start", cfg, config.UserConfig(), region=None)
    assert (e.value.code, e.value.cause) == ("bad-config", "`start --hold` applies only to target sagemaker")


def test_only_deploy_start_and_idle_pin_hyperpod():
    # review I2: _approved also serves stop and down, which must never pin
    assert frozenset({"deploy", "start", "idle"}) == target.PINNED


def test_a_body_that_is_not_one_json_object_has_no_doc_for_the_copies():
    """open_call's body read above one SGLang copy: JSON is its doc; anything else (or too deep) goes to copy 0."""
    assert invoke_eks._json(b'{"prompt": "a"}') == {"prompt": "a"}
    assert invoke_eks._json(b"not json") is None
    assert invoke_eks._json(b"[" * 100_000) is None  # RecursionError

"""The EKS plan's pure parts (M4 plan Task 4): the refusals on a DeployPrepared built from fixture rows (as the SageMaker
tests build theirs), the private-only quota, the ledger's identity (ruling 25), the requests over API-shaped live
objects (ruling 12, 24), and config_for from a real ledger and plan.json in a temp HOME."""

import dataclasses
from pathlib import Path

import pytest
import yaml

from gpubox import config, state
from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.contracts import select as selecting
from gpubox.detect.configs import RepoFiles
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger, LedgerState, Resource
from gpubox.ship import bundle as bundles, deps, vendor
from gpubox.targets import base
from gpubox.targets.eks import preflight, render, target
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.prepare import DeployPrepared, vendored_for
from gpubox.templates.render import REQUIREMENTS_TEXT, render_app

DEP, NS = "app-a1b2c3", "team-a"
CFG = AppConfig(DEP, "app", "", "", "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3)
RAY_CPU = selecting.Selection("custom", "ray", "cpu", "own code", "no model")
FIELDS = {
    "context": "ctx",
    "cluster_arn": "arn:aws:eks:us-west-2:000000000000:cluster/c",
    "cluster_server": "https://a.example:443",
    "cluster_ca_sha256": "ab" * 32,
    "namespace": NS,
}


def prepared(sel=RAY_CPU, **kw) -> DeployPrepared:
    return dataclasses.replace(DeployPrepared(sel, RepoFiles.EMPTY, Path(), {}, None, [], 0), **kw)


def vendored() -> vendor.Vendored:
    pin = vendor.Pin("gbx-alpha", "1.0", "gbx-alpha==1.0 \\\n    --hash=sha256:" + "a" * 64)
    lock = vendor.Lock(
        "requirements.txt",
        "11" * 32,
        "k",
        "sha256:" + "0" * 64,
        "22" * 32,
        "3.13",
        "x86_64-manylinux_2_34",
        (pin,),
        ("numpy==2.5.3",),
    )
    return vendor.Vendored(
        vendor.Input("requirements.txt", b"gbx-alpha==1.0\n", "requirements.txt"),
        lock,
        deps.Packed("cd" * 32, 1_410_000, 3, Path("x")),
    )


def refused(cfg: AppConfig, p: DeployPrepared, gated: bool = False) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        preflight.refusals(cfg, p, gated)
    assert e.value.cls == "preflight"
    return e.value


REFUSALS = {
    "engine-not-on-eks": (
        CFG,
        prepared(dataclasses.replace(RAY_CPU, task="embeddings", engine="tei")),
        False,
        'set `engine = "ray"` where the task allows it',
    ),
    "image-not-on-eks": (
        dataclasses.replace(CFG, image="x"),
        prepared(dataclasses.replace(RAY_CPU, engine="image")),
        False,
        "remove `image`",
    ),
    "configmap-no-deps": (CFG, prepared(deps=vendored()), False, "S3 mode ships vendored deps"),
    "gated-on-eks": (dataclasses.replace(CFG, model="org/gated"), prepared(), True, "pods never get your token"),
    "eks-needs-v3": (dataclasses.replace(CFG, v=2), prepared(), False, "run gpubox init --upgrade"),
    "source-on-configmap": (dataclasses.replace(CFG, source="./my-model"), prepared(), False, "S3 mode stages them"),
}


@pytest.mark.parametrize("code", REFUSALS)
def test_each_refusal_names_its_fix(code):
    cfg, p, gated, fix = REFUSALS[code]
    e = refused(cfg, p, gated)
    assert e.code == code and fix in e.fix
    assert "RBAC" not in e.fix and "Role" not in e.fix  # what the person lacks, never a gpubox RBAC command


def test_s3_mode_takes_vendored_deps_and_a_gated_model():
    """M4b ruling 36: S3 mode stages from the person's machine and ships the deps in the one prefix."""
    preflight.refusals(dataclasses.replace(CFG, model="org/gated"), prepared(deps=vendored()), True, s3=True)
    with pytest.raises(GpuboxError):  # what S3 mode doesn't change still holds
        preflight.refusals(dataclasses.replace(CFG, image="x"), prepared(), False, s3=True)


def test_a_ray_cpu_app_with_no_deps_passes():
    preflight.refusals(CFG, prepared(), False)
    preflight.refusals(dataclasses.replace(CFG, eks=EksConfig("ctx", NS, ship="configmap")), prepared(), False)


def test_inits_own_requirements_file_passes(tmp_path):
    """The comment-only requirements.txt gpubox init writes vendors nothing (deps None), so ConfigMap mode takes it."""
    (tmp_path / "requirements.txt").write_text(REQUIREMENTS_TEXT)
    p = prepared(deps=vendored_for(CFG, RAY_CPU, tmp_path))
    assert p.deps is None
    preflight.refusals(CFG, p, False)


def test_a_quota_with_both_limits_at_zero_is_private():
    hard = {"services.loadbalancers": "0", "services.nodeports": "0"}
    assert preflight.private_quota([{"spec": {"hard": {"pods": "10"}}}, {"spec": {"hard": hard}}])
    assert not preflight.private_quota([{"spec": {"hard": {**hard, "services.nodeports": "1"}}}])
    assert not preflight.private_quota([{"spec": {"hard": {"services.loadbalancers": "0"}}}])
    assert not preflight.private_quota([])
    printed = yaml.safe_load(preflight.quota_yaml(NS))  # the YAML the warning prints is such a quota, in NS
    assert preflight.private_quota([printed]) and printed["metadata"]["namespace"] == NS
    assert "\n" not in preflight.quota_yaml(NS)


def live_state(**header) -> LedgerState:
    res = Resource("rayservice", f"gpubox-{DEP}", "created", {"uid": "u-1"})
    return LedgerState(
        header={"deployment": DEP, "target": "eks", **FIELDS, **header}, resources={(res.resource_kind, res.name): res}
    )


def test_the_ledger_identity_refuses_another_namespace_while_objects_live():
    preflight.ledger_identity(LedgerState(), FIELDS)  # no ledger yet
    preflight.ledger_identity(live_state(), FIELDS)  # the same context, cluster and namespace
    for k, other in (("namespace", "team-b"), ("cluster_server", "https://b.example:443"), ("context", "c2")):
        with pytest.raises(GpuboxError) as e:
            preflight.ledger_identity(live_state(**{k: other}), FIELDS)
        assert e.value.code == "identity-mismatch" and e.value.fix.startswith(f"`gpubox down -d {DEP}` first")
        assert "arn:" not in e.value.fix and "000000000000" not in e.value.fix  # the cluster's name, never its ARN
    done = live_state(namespace="team-b")
    done.resources["rayservice", f"gpubox-{DEP}"].status = "deleted"
    preflight.ledger_identity(done, FIELDS)  # a finished generation: any identity may deploy it


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    where = tmp_path_factory.mktemp("app")
    render_app(where)
    b = bundles.build(where / "app")
    return render.manifests(CFG, image=images.engine("ray-cpu").uri, bundle=b, env={}, fetch=None), b


def live_rs(m, *, generation=1, version="100", spec=None) -> dict:
    sha = spec or m[1]["metadata"]["annotations"]["gpubox/spec-sha256"]
    return {
        "metadata": {
            "name": m[1]["metadata"]["name"],
            "uid": "u-1",
            "generation": generation,
            "resourceVersion": version,
            "annotations": {"gpubox/spec-sha256": sha},
        },
        "status": {"observedGeneration": generation, "conditions": [{"type": "Ready", "status": "True"}]},
    }


def live_cm(m, bundle_sha=None) -> dict:
    return {
        "metadata": {
            "name": m[0]["metadata"]["name"],
            "uid": "u-2",
            "annotations": {"gpubox/bundle": bundle_sha or m[0]["metadata"]["annotations"]["gpubox/bundle"]},
        }
    }


def test_no_live_rayservice_creates_both_and_lists_the_view_only_records(built):
    m, b = built
    reqs = deploy_plan.requests_for(m, None, None, bundle=b)
    assert [(r["kind"], r["action"], r["api"]) for r in reqs] == [
        ("configmap", "create", "kubectl:apply"),
        ("rayservice", "create", "kubectl:apply"),
        ("bundle", "none", "none"),
    ]
    assert reqs[0]["request"] is m[0] and reqs[1]["request"] is m[1] and reqs[1]["live"] is None
    assert reqs[2]["request"] == {"Sha256": b.sha256, "Files": list(b.files), "FileSha256": dict(b.file_sha256)}
    with_model = deploy_plan.requests_for(m, None, None, bundle=b, selected=[("config.json", 10), ("model.bin", 99)])
    assert with_model[-1] == {
        "kind": "weights",
        "name": f"gpubox-{DEP}",
        "action": "none",
        "api": "none",
        "request": {"Files": ["config.json", "model.bin"], "Sizes": {"config.json": 10, "model.bin": 99}},
    }


def test_the_same_spec_and_bundle_with_the_code_configmap_is_a_no_op(built):
    m, b = built
    reqs = deploy_plan.requests_for(m, live_rs(m), live_cm(m), bundle=b)
    assert [r["action"] for r in reqs[:2]] == ["none", "none"]
    assert reqs[1]["live"] == {
        "uid": "u-1",
        "generation": 1,
        "spec_sha256": live_rs(m)["metadata"]["annotations"]["gpubox/spec-sha256"],
    }


def test_a_status_only_change_leaves_the_requests_and_the_hash_alone(built):
    """KubeRay's status writes bump resourceVersion, never generation (review I3): the plan hashes neither the version
    nor the status, so an approval made before one still matches; a spec change (a new generation) doesn't."""
    from gpubox.ids import content_hash

    m, b = built
    before = deploy_plan.requests_for(m, live_rs(m), live_cm(m), bundle=b)
    after = deploy_plan.requests_for(m, {**live_rs(m, version="101"), "status": {}}, live_cm(m), bundle=b)
    assert content_hash(before) == content_hash(after)
    assert content_hash(before) != content_hash(
        deploy_plan.requests_for(m, live_rs(m, generation=2), live_cm(m), bundle=b)
    )


def test_other_commands_are_not_implemented_naming_m4b():
    ctx = base.PlanContext(command="train", app=CFG, user=config.UserConfig(), region=None, detection=None)
    with pytest.raises(GpuboxError) as e:
        target.EksTarget().plan(ctx)
    assert (e.value.code, e.value.fix) == ("not-implemented", "it lands in M4b")
    with pytest.raises(GpuboxError) as e:
        target.EksTarget().config_for("logs", DEP)
    assert e.value.code == "not-implemented" and "`gpubox logs`" in e.value.cause


def test_a_flag_that_differs_from_eks_is_refused_before_any_kubectl():
    for context, namespace in (("other", None), (None, "team-b")):
        ctx = base.PlanContext(
            command="deploy",
            app=CFG,
            user=config.UserConfig(),
            region=None,
            detection=None,
            context=context,
            namespace=namespace,
        )
        with pytest.raises(GpuboxError) as e:
            deploy_plan.DeployPlanner.of(ctx).plan()
        assert (e.value.code, e.value.fix) == ("context-differs", "edit [eks] in gpubox.toml")


def test_down_and_invoke_plan_what_the_ledger_and_the_last_plan_hold(gpubox_home):
    ledger = Ledger(state.ledger_path(DEP))
    with pytest.raises(GpuboxError) as e:
        target.EksTarget().config_for("down", DEP)
    assert e.value.code == "not-deployed"
    ledger.append("header", deployment=DEP, target="eks", plan_hash="0" * 64, command="deploy", **FIELDS)
    state.atomic_write_json(
        state.plan_path(DEP),
        {"command": "deploy", "model": "org/m", "revision": "a" * 40, "task": "custom", "region": "nope"},
    )
    for command in ("down", "invoke"):
        cfg = target.EksTarget().config_for(command, DEP)
        assert (cfg.target, cfg.model, cfg.revision, cfg.task, cfg.region, cfg.v) == (
            "eks",
            "org/m",
            "a" * 40,
            "custom",
            None,
            config.VERSION,
        )
        assert cfg.eks == EksConfig("ctx", NS)


def test_ledger_identity_refuses_a_changed_hyperpod_arn_only_when_both_have_one():
    arn = "arn:aws:sagemaker:us-east-1:123456789012:cluster/aaaaaaaaaaaa"
    st = live_state(hyperpod_arn=arn)
    preflight.ledger_identity(st, FIELDS)  # gone: allowed
    preflight.ledger_identity(live_state(), {**FIELDS, "hyperpod_arn": arn})  # appeared: allowed
    preflight.ledger_identity(st, {**FIELDS, "hyperpod_arn": arn})
    with pytest.raises(GpuboxError, match="identity-mismatch"):
        preflight.ledger_identity(st, {**FIELDS, "hyperpod_arn": arn.replace("a" * 12, "b" * 12)})


# kubectl's own words for a resource the cluster doesn't serve, as kube.classify wraps them
NO_TYPE = GpuboxError(
    "preflight", "kubectl-failed", 'could not read: error: the server doesn\'t have a resource type "localqueues"', ""
)


def test_kueue_read_classifies_found_absent_and_unserved():
    assert preflight.kueue_of({"metadata": {"name": "gpubox-test-localqueue"}}, None) == "queue"
    assert preflight.kueue_of(None, None) == "served"  # NotFound with the CRD served: Kueue runs, no queue here
    assert preflight.kueue_of(None, NO_TYPE) == "none"
    assert preflight.kueue_of(None, GpuboxError("preflight", "forbidden", "...", "")) == "unread"
    other = GpuboxError("preflight", "cluster-unreachable", "...", "")
    with pytest.raises(GpuboxError) as e:
        preflight.kueue_of(None, other)
    assert e.value is other


@pytest.mark.parametrize(
    ("state", "codes"),
    [("queue", ["kueue-not-used"]), ("served", ["kueue-not-used"]), ("unread", ["queue-unread"]), ("none", [])],
)
def test_the_kueue_note_says_gpubox_doesnt_submit_through_kueue(state, codes):
    notes = preflight.kueue_lines(state, "gpubox-test")
    assert [n["code"] for n in notes] == codes
    assert all("doesn't submit through Kueue" in n["message"] for n in notes)
    assert all(("LocalQueue gpubox-test-localqueue;" in n["message"]) == (state == "queue") for n in notes)


def test_a_served_kueue_points_at_task_governances_team_namespaces():
    """Task 3 review minor 3: under HyperPod task governance the team queues live in hyperpod-ns-<team>."""
    (served,) = preflight.kueue_lines("served", "gpubox-test")
    assert "hyperpod-ns-<team>" in served["message"]
    assert "hyperpod-ns-" not in preflight.kueue_lines("queue", "gpubox-test")[0]["message"]


def test_the_requirements_comment_names_the_recorded_images_versions():
    """Its versions come from engines/freeze/, so they match what vendoring resolves against (trial 13: the comment
    was hand-written and said nothing of the multi-node image)."""
    from gpubox.templates import render

    assert render._pins("ray-cpu.txt")["torch"] in REQUIREMENTS_TEXT
    assert f"torch {render._pins('ray-llm.txt')['torch']}" in REQUIREMENTS_TEXT
    assert f"transformers {render._pins('ray-cpu.txt')['transformers']} and more" in REQUIREMENTS_TEXT  # trial 19
    assert f"transformers {render._pins('ray-llm.txt')['transformers']}." in REQUIREMENTS_TEXT

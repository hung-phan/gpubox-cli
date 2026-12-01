"""S3 mode on EKS (M4b Task 9, rulings 36 and 37): the ship-mode rule, the S3 render and its linter, the ServiceAccount's
plan rows, start, down's order, the Pod Identity role `bootstrap print --eks` prints, and pod_failure's reading of
the S3 copy. Pure, or on real files in a temp HOME; the k3d tier applies the objects (tests/integration/k3d/
test_k3d_s3.py). Every account here is the twelve-zero placeholder."""

import copy
import dataclasses
import json
import re

import pytest
import yaml

from gpubox import state
from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.consent import Approval
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.ship import bundle as bundles, model_dir
from gpubox.targets.eks import card as eks_card, rayservice, render, ship as eks_ship, target, teardown, workload
from gpubox.targets.eks.plan import deploy as deploy_plan, lifecycle as deployed_plan
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.sagemaker import bootstrap, render as sm_render, teardown as sm_teardown
from gpubox.targets.sagemaker.aws import Stack
from gpubox.templates.render import render_app
from tests.harness.eks_llm import FETCH as LLM_FETCH, cfg as llm_cfg, ctx_of, prepared as llm_prepared

DEP, NS = "app-a1b2c3", "team-a"
ACCOUNT, REGION = "0" * 12, "us-east-1"
BUCKET = f"gpubox-{ACCOUNT}-{REGION}"
STACK = Stack("gpubox", f"arn:aws:iam::{ACCOUNT}:role/gpubox", f"arn:aws:iam::{ACCOUNT}:role/r", BUCKET, "0.12.0-draft")
ARN = f"arn:aws:eks:{REGION}:{ACCOUNT}:cluster/c"
WHERE = (BUCKET, REGION)
DIGEST = "d" * 64
PREFIX = f"bundles/eks/{DEP}/{DIGEST}/"  # this deployment's own prefix (fix round 1, I1): its deps and manifest
SHA = "f171d7baecaf37b5da5a3616d8833b9969753535"
WEIGHTS = f"weights/org--m/{SHA}/"  # the staged weights the worker copies (human 2026-10-30: no second copy)
S3 = {"bucket": BUCKET, "prefix": PREFIX, "weights": WEIGHTS, "region": REGION, "deps": False}
DEPS = {**S3, "deps": True}
IMAGE = images.engine("ray-cpu").uri
FETCH = {"revision": SHA, "files": ["config.json"]}
CFG = AppConfig(DEP, "app", "org/m", SHA, "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3)
SA = f"gpubox-{DEP}"
S3_ENV = [{"name": "AWS_REGION", "value": REGION}, {"name": "AWS_EC2_METADATA_DISABLED", "value": "true"}]
VOID = [{"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"}]  # a pod with no GPU (render.NO_GPU_ENV; M4c try 2)


def built(tmp_path, files: dict[str, str] | None = None) -> bundles.Bundle:
    render_app(tmp_path)
    for rel, text in (files or {}).items():
        (tmp_path / "app" / rel).write_text(text)
    return bundles.build(tmp_path / "app")


def s3_render(tmp_path, s3: dict = S3, files: dict[str, str] | None = None, cfg: AppConfig = CFG) -> list[dict]:
    return render.manifests(cfg, image=IMAGE, bundle=built(tmp_path, files), env={}, fetch=FETCH, s3=s3)


def cluster(m: list[dict]) -> dict:
    return m[-1]["spec"]["rayClusterConfig"]


def pod(m: list[dict], role: str = "worker") -> dict:
    c = cluster(m)
    return (c["headGroupSpec"] if role == "head" else c["workerGroupSpecs"][0])["template"]["spec"]


def env(m: list[dict], role: str = "worker") -> dict:
    return {e["name"]: e["value"] for e in pod(m, role)["containers"][0]["env"]}


def serve_env(m: list[dict]) -> dict:
    return yaml.safe_load(m[-1]["spec"]["serveConfigV2"])["applications"][0]["runtime_env"]["env_vars"]


def refused(m: list[dict], fragment: str) -> None:
    with pytest.raises(GpuboxError) as e:
        render.lint(m, DEP, NS, None, WHERE)
    assert (e.value.cls, e.value.code) == ("preflight", "lint") and fragment in e.value.cause, e.value.cause


# ---- the ship-mode rule (ruling 36) ------------------------------------------------------------------------------


OTHER = "1" * 12


@pytest.mark.parametrize("ship", ["s3", None])  # 2026-11-10: unset is S3 mode, refused alike
def test_s3_mode_unless_configmap_is_asked(ship):
    assert eks_ship.PodIdentity(ACCOUNT, STACK, True).mode(ship, ARN) == ("s3", None)
    assert eks_ship.PodIdentity(ACCOUNT, STACK, False).mode("configmap", ARN) == ("configmap", None)
    with pytest.raises(GpuboxError) as e:
        eks_ship.PodIdentity(ACCOUNT, STACK, False).mode(ship, ARN)
    assert (e.value.cls, e.value.code) == ("preflight", "pod-identity-missing")
    assert "gpubox bootstrap print --eks" in e.value.fix and 'ship = "configmap"' in e.value.fix
    mode, warning = eks_ship.PodIdentity(ACCOUNT, STACK, None).mode(ship, ARN)
    assert mode == "s3" and warning is not None and warning["code"] == "pod-identity-unread"


@pytest.mark.parametrize("ship", ["s3", None])
@pytest.mark.parametrize(
    ("arn", "account", "stack", "why"),
    [
        ("k3d-x", None, False, "the cluster has no AWS account"),
        (ARN, OTHER, True, "your AWS session is in another account"),
        (ARN, ACCOUNT, False, f"no gpubox stack in {REGION}"),
        (ARN, None, False, "gpubox couldn't read your AWS session"),
    ],
)
def test_s3_mode_where_it_cant_run_is_refused(ship, arn, account, stack, why):
    with pytest.raises(GpuboxError) as e:
        eks_ship.PodIdentity(account, STACK if stack else None, True).mode(ship, arn)
    assert (e.value.cls, e.value.code) == ("preflight", "s3-mode-unavailable") and why in e.value.cause
    assert 'ship = "configmap"' in e.value.fix


def test_an_app_with_nothing_to_copy_plans_in_configmap_mode_with_no_pod_identity_read(tmp_path):
    """A real CPU EKS run (2026-11-10): `gpubox init --blank`, ship unset, was refused pod-identity-missing, and after
    the bootstrap failed its own lint (a ServiceAccount no pod ran as). Nothing to copy: ConfigMap mode."""
    blank, p = dataclasses.replace(CFG, model="", revision=""), llm_prepared()
    for ship in (None, "s3", "configmap"):
        assert eks_ship.ship_of(ship, blank, p, None) == "configmap"
    # no AWS read at all: this profile doesn't exist, so any read would fail
    assert (
        eks_ship.PodIdentity.read("configmap", ARN, profile="gpubox-no-such", stack="s", namespace=NS, dep=DEP)
        == eks_ship.PodIdentity()
    )
    with pytest.raises(GpuboxError):  # S3 mode's first read does fail on it
        eks_ship.PodIdentity.read(None, ARN, profile="gpubox-no-such", stack="s", namespace=NS, dep=DEP)
    m = render.manifests(blank, image=IMAGE, bundle=built(tmp_path), env={}, fetch=None)
    assert [x["kind"] for x in m] == ["ConfigMap", "RayService"]
    render.lint(m, DEP, NS, None, WHERE)
    # the apps that copy keep the S3 default and its refusals
    extra = sm_render.Extra("bert", "org/b", SHA, (("config.json", 1),), ())
    for c, q, meta in (
        (CFG, p, object()),
        (blank, dataclasses.replace(p, extras=(extra,)), None),
        (dataclasses.replace(blank, from_run="r"), p, None),
    ):
        assert eks_ship.ship_of(None, c, q, meta) is None
        assert eks_ship.PodIdentity(ACCOUNT, STACK, True).mode(eks_ship.ship_of(None, c, q, meta), ARN) == ("s3", None)
    assert eks_ship.ship_of("configmap", CFG, p, object()) == "configmap"


# ---- the S3 render ---------------------------------------------------------------------------------------------


def test_the_s3_render_adds_the_service_account_and_no_network_policy(tmp_path):
    m = s3_render(tmp_path)
    assert [x["kind"] for x in m] == ["ServiceAccount", "ConfigMap", "RayService"] and render.KINDS == (
        "ServiceAccount",
        "ConfigMap",
        "RayService",
        "RayJob",
        "Service",
        "StatefulSet",
    )
    sa = m[0]
    assert (sa["apiVersion"], sa["metadata"]["name"], sa["metadata"]["namespace"]) == ("v1", SA, NS)
    assert sa["automountServiceAccountToken"] is False and sa["metadata"]["labels"] == render.labels_of(CFG)
    assert sa == render.service_account(CFG)
    assert pod(m)["serviceAccountName"] == SA and "serviceAccountName" not in pod(m, "head")
    assert pod(m, "head").get("initContainers") is None
    render.lint(m, DEP, NS, None, WHERE)


def test_the_workers_init_container_copies_the_staged_weights_exactly(tmp_path):
    (init,) = pod(s3_render(tmp_path))["initContainers"]
    assert init == {
        "name": "gpubox-weights",
        "image": IMAGE,
        "command": [
            "python3",
            "-c",
            render.COPY_SCRIPT,
            "gpubox-copy",
            "4",  # a CPU worker's 4 processes
            f"s3://{BUCKET}/{WEIGHTS}",
            "/gpubox/model/gpubox-weights",
        ],
        "env": S3_ENV + VOID,  # a CPU worker
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "1Gi"}},
        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
        "terminationMessagePolicy": "FallbackToLogsOnError",
        "volumeMounts": [{"name": "model", "mountPath": "/gpubox/model"}],
    }
    assert init == {**render.s3_fetcher(IMAGE, BUCKET, WEIGHTS, REGION), "env": S3_ENV + VOID}
    gpu = render.s3_fetcher(IMAGE, BUCKET, WEIGHTS, REGION, gpu=True)
    assert gpu["resources"]["limits"] == {"memory": "32Gi"} and gpu["command"][4] == "16"
    weights, deps = pod(s3_render(tmp_path / "d", DEPS))["initContainers"]  # the weights, then its own deps
    assert (weights, deps) == (
        {**init},
        {**render.s3_deps_fetcher(IMAGE, BUCKET, PREFIX, REGION), "env": S3_ENV + VOID},
    )
    assert "initContainers" not in pod(s3_render(tmp_path / "n", {**S3, "weights": None}))  # nothing to copy


def test_the_ray_container_reads_the_weights_and_deps_from_the_model_mount(tmp_path):
    m = s3_render(tmp_path)
    assert env(m)["PYTHONPATH"] == env(m, "head")["PYTHONPATH"] == "/gpubox/app"
    assert serve_env(m)["GPUBOX_WEIGHTS"] == "/gpubox/model/gpubox-weights"
    assert {"name": "model", "mountPath": "/gpubox/model", "readOnly": True} in pod(m)["containers"][0]["volumeMounts"]
    assert {"name": "model", "emptyDir": {}} in pod(m)["volumes"]
    assert "weights" not in {v["name"] for v in pod(m)["volumes"]}  # ConfigMap mode's emptyDir is gone
    d = s3_render(tmp_path / "d", DEPS)
    assert env(d)["PYTHONPATH"] == env(d, "head")["PYTHONPATH"] == "/gpubox/app:/gpubox/model/gpubox-deps"


def test_with_vendored_deps_the_head_copies_them_and_runs_as_the_service_account(tmp_path):
    m = s3_render(tmp_path, DEPS)
    head = pod(m, "head")
    assert head["serviceAccountName"] == SA
    (init,) = head["initContainers"]
    assert init == {
        **render.s3_fetcher(IMAGE, BUCKET, WEIGHTS, REGION),
        "name": "gpubox-deps",
        "env": S3_ENV + VOID,
        "command": [*render.S3_COMMAND, "4", f"s3://{BUCKET}/{PREFIX}gpubox-deps/", "/gpubox/model/gpubox-deps"],
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "1Gi"}},
    }
    assert init == {**render.s3_deps_fetcher(IMAGE, BUCKET, PREFIX, REGION), "env": S3_ENV + VOID}
    assert init["resources"]["limits"] == {"memory": "1Gi"}
    assert {"name": "model", "emptyDir": {}} in head["volumes"]
    assert "GPUBOX_WEIGHTS" not in env(m, "head")
    render.lint(m, DEP, NS, None, WHERE)


def test_the_digest_holds_no_code_so_a_code_edit_keeps_the_cluster(tmp_path):
    """The one prefix is model_dir.ModelDirSpec(<the empty bundle>, deps, weights, oids).digest(): an edit to deployment.py changes
    the ConfigMap and serveConfigV2 only."""
    empty = bundles.build_files([])
    assert (
        model_dir.ModelDirSpec(empty.sha256, None, "weights/org--m/x/", {}).digest()
        == model_dir.ModelDirSpec(bundles.build_files([]).sha256, None, "weights/org--m/x/", {}).digest()
    )
    a = s3_render(tmp_path / "a")
    code = (tmp_path / "a" / "app" / "deployment.py").read_text()
    b = s3_render(tmp_path / "b", files={"deployment.py": code + "\n# an edit\n"})
    assert render.cluster_hash(a[-1]) == render.cluster_hash(b[-1]) and a[1] != b[1]


def test_an_llm_in_s3_mode_reads_its_weights_from_the_model_mount():
    m, _lines = deploy_plan.llm_render(
        ctx_of(llm_cfg()),
        llm_prepared(),
        image=images.engine("ray-llm").uri,
        fetch=LLM_FETCH,
        s3={**S3, "prefix": f"bundles/eks/{llm_cfg().deployment}/{DIGEST}/"},
    )
    assert [x["kind"] for x in m] == ["ServiceAccount", "RayService"]
    app = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])["applications"][0]
    assert app["args"]["llm_configs"][0]["model_loading_config"]["model_source"] == "/gpubox/model/gpubox-weights"
    assert pod(m)["initContainers"][0]["command"][-1] == "/gpubox/model/gpubox-weights"
    dep = llm_cfg().deployment
    render.lint(m, dep, NS, None, WHERE)
    bad = copy.deepcopy(m)
    rs = bad[-1]
    doc = yaml.safe_load(rs["spec"]["serveConfigV2"])
    doc["applications"][0]["args"]["llm_configs"][0]["model_loading_config"]["model_source"] = "/gpubox/weights"
    rs["spec"]["serveConfigV2"] = yaml.safe_dump(doc, sort_keys=False)
    with pytest.raises(GpuboxError) as e:
        render.lint(bad, dep, NS, None, WHERE)
    assert "model_loading_config" in e.value.cause


# ---- the lint breakers -------------------------------------------------------------------------------------------


def _head_sa(m):
    pod(m, "head")["serviceAccountName"] = SA


def _whole_prefix(m):
    pod(m, "head")["initContainers"][0]["command"][-2] = f"s3://{BUCKET}/{PREFIX}"


def _other_deps_prefix(m):
    pod(m, "head")["initContainers"][0]["command"][-2] = f"s3://{BUCKET}/{PREFIX}gpubox-weights/"


def _other_sa(m):
    m[0]["metadata"]["name"] = "default"


def _worker_other_sa(m):
    pod(m)["serviceAccountName"] = "default"


def _other_bucket(m):
    pod(m)["initContainers"][0]["command"][-2] = f"s3://gpubox-{OTHER}-{REGION}/{WEIGHTS}"


def _every_weights(m):  # the whole staging cache, every model's weights
    pod(m)["initContainers"][0]["command"][-2] = f"s3://{BUCKET}/weights/"


def _other_procs(m):  # a process count gpubox never sets
    pod(m)["initContainers"][0]["command"][-3] = "999"


def _other_script(m):  # the copy script replaced
    pod(m)["initContainers"][0]["command"][2] = "aws s3 sync s3://anything /gpubox/model"


def _weights_elsewhere(m):  # the right weights into another directory
    pod(m)["initContainers"][0]["command"][-1] = "/gpubox/model"


def _outside(m):
    pod(m)["initContainers"][0]["command"][-2] = f"s3://{BUCKET}/bundles/models/{DIGEST}/"  # SageMaker's shared one


def _other_deployment(m):
    pod(m)["initContainers"][0]["command"][-2] = f"s3://{BUCKET}/bundles/eks/other-a1b2c3/{DIGEST}/"


def _id_prefix_trick(m):  # re-review minor 3: a prefix match without the slash, here past the revision
    pod(m)["initContainers"][0]["command"][-2] = f"s3://{BUCKET}/weights/org--m/{SHA}-x/"


def _no_metadata_off(m):
    pod(m)["initContainers"][0]["env"] = S3_ENV[:1]


def _sa_after(m):
    m[:] = [m[1], m[2], m[0]]


def _token_on(m):
    m[0]["automountServiceAccountToken"] = True


BREAKERS = {  # name: (the deps the render had, the edit, what the cause names)
    "head-sa-without-deps": (S3, _head_sa, "serviceAccountName"),
    "deps-copies-the-whole-prefix": (DEPS, _whole_prefix, "gpubox-deps"),
    "deps-copies-another-prefix": (DEPS, _other_deps_prefix, "gpubox-deps"),
    "another-service-account": (S3, _other_sa, "metadata.name"),
    "the-worker-as-another-account": (S3, _worker_other_sa, "serviceAccountName"),
    "another-bucket": (S3, _other_bucket, "gpubox-weights"),
    "every-models-weights": (S3, _every_weights, "gpubox-weights"),
    "the-weights-elsewhere": (S3, _weights_elsewhere, "gpubox-weights"),
    "other-procs": (S3, _other_procs, "gpubox-weights"),
    "other-script": (S3, _other_script, "gpubox-weights"),
    "the-shared-model-prefixes": (S3, _outside, "gpubox-weights"),
    "another-deployments-copy": (S3, _other_deployment, "gpubox-weights"),
    "id-prefix-trick": (S3, _id_prefix_trick, "gpubox-weights"),
    "metadata-not-off": (S3, _no_metadata_off, "env"),
    "the-service-account-after-the-rayservice": (S3, _sa_after, "ServiceAccount"),
    "a-mounted-token": (S3, _token_on, "automountServiceAccountToken"),
}


@pytest.mark.parametrize("name", BREAKERS)
def test_each_lint_breaker_is_refused(tmp_path, name):
    s3, edit, fragment = BREAKERS[name]
    m = s3_render(tmp_path, s3)
    edit(m)
    refused(m, fragment)


def test_s3_manifests_on_a_cluster_with_no_aws_account_are_refused(tmp_path):
    with pytest.raises(GpuboxError) as e:
        render.lint(s3_render(tmp_path), DEP, NS)
    assert e.value.code == "lint" and "AWS account" in e.value.cause


def test_s3_where_reads_the_bucket_and_region_from_the_cluster_arn():
    assert render.s3_where(ARN) == WHERE and render.s3_where("k3d-gpubox-test") is None


# ---- the ServiceAccount's plan rows ------------------------------------------------------------------------------


def _live_rs(m: list[dict]) -> dict:
    return {
        "metadata": {"name": SA, "uid": "u-rs", "generation": 1, "annotations": dict(m[-1]["metadata"]["annotations"])}
    }


def _sa_row(reqs: list[dict]) -> dict:
    (row,) = [r for r in reqs if r["kind"] == "serviceaccount"]
    return row


def test_the_service_account_row_follows_the_live_one(tmp_path):
    b = built(tmp_path)
    m = render.manifests(CFG, image=IMAGE, bundle=b, env={}, fetch=FETCH, s3=S3)
    row = _sa_row(deploy_plan.requests_for(m, None, None, bundle=b))
    assert (row["name"], row["action"], row["api"], row["request"]) == (SA, "create", "kubectl:apply", m[0])
    assert [r["kind"] for r in deploy_plan.requests_for(m, None, None, bundle=b)][:3] == [
        "serviceaccount",
        "configmap",
        "rayservice",
    ]
    live = copy.deepcopy(m[0])
    assert _sa_row(deploy_plan.requests_for(m, _live_rs(m), m[1], bundle=b, service_account=live))["action"] == "none"
    live["metadata"]["annotations"]["gpubox/spec-sha256"] = "0" * 64
    assert _sa_row(deploy_plan.requests_for(m, _live_rs(m), m[1], bundle=b, service_account=live))["action"] == "update"
    # a code edit stays in place whether the ServiceAccount is there or not
    code = (tmp_path / "app" / "deployment.py").read_text()
    (tmp_path / "app" / "deployment.py").write_text(code + "\n# an edit\n")
    b2 = bundles.build(tmp_path / "app")
    m2 = render.manifests(CFG, image=IMAGE, bundle=b2, env={}, fetch=FETCH, s3=S3)
    for sa, action in ((m[0], "none"), (None, "create")):
        reqs = deploy_plan.requests_for(
            m2, _live_rs(m), m[1], bundle=b2, service_account=sa, deployed=dict(b.file_sha256)
        )
        rs = EksPlan({"requests": reqs}).request(Kind.RAYSERVICE)
        assert (rs["flow"], _sa_row(reqs)["action"]) == ("eks-code-redeploy", action)


# ---- start --------------------------------------------------------------------------------------------------------


FIELDS = {
    "context": "ctx",
    "cluster_arn": ARN,
    "cluster_server": "https://a.example:443",
    "cluster_ca_sha256": "ab" * 32,
    "namespace": NS,
}


def s3_deployed(tmp_path) -> dict:
    """An S3 deploy's plan.json and ledger, as the approving process writes them, then a stop."""
    b = built(tmp_path)
    m = render.manifests(CFG, image=IMAGE, bundle=b, env={}, fetch=FETCH, s3=S3)
    reqs = [
        *deploy_plan.requests_for(m, None, None, bundle=b),
        {
            "kind": "model-dir",
            "name": f"s3://{BUCKET}/{PREFIX}",
            "action": "create",
            "api": "s3:BuildModelPrefix",
            "request": {"Bucket": BUCKET, "Prefix": PREFIX},
        },
    ]
    plan = {
        "deployment": DEP,
        "command": "deploy",
        "plan_hash": "1" * 64,
        **FIELDS,
        "ship_mode": "s3",
        "account": ACCOUNT,
        "region": REGION,
        "idle": "on",
        "wake": "start",
        "warm_s": None,
        "requests": reqs,
    }
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.atomic_write_json(state.plan_path(DEP), plan)
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, plan)
    for kind, name in (("serviceaccount", SA), ("configmap", f"{SA}-code"), ("rayservice", SA)):
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name, uid=f"u-{kind}")
    led.append("deleted", resource_kind="rayservice", name=SA)  # a stop
    state.update_deployment(DEP, target="eks", state="stopped")
    return plan


def test_start_of_a_stopped_s3_deployment_plans_only_the_rayservice(gpubox_home, tmp_path):
    plan = s3_deployed(tmp_path)
    reqs = deployed_plan.start_requests(Ledger(state.ledger_path(DEP)).replay(), plan)
    assert [(r["kind"], r["action"]) for r in reqs if r["api"] != "none"] == [
        ("serviceaccount", "none"),
        ("configmap", "none"),
        ("rayservice", "create"),
    ]


def test_start_reads_the_service_account_and_refuses_one_gone(gpubox_home, tmp_path, monkeypatch):
    s3_deployed(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    monkeypatch.setenv("PATH", str(bare))  # no kubectl: the one live read fails kubectl-missing
    ctx = dataclasses.replace(ctx_of(CFG), command="start", app=target.EksTarget().config_for("start", DEP))
    with pytest.raises(GpuboxError) as e:
        deployed_plan.DeployedPlanner(ctx).start()
    assert e.value.code == "kubectl-missing"
    Ledger(state.ledger_path(DEP)).append("deleted", resource_kind="serviceaccount", name=SA)
    with pytest.raises(GpuboxError) as e:
        deployed_plan.DeployedPlanner(ctx).start()
    assert (e.value.code, e.value.fix) == ("s3-objects-missing", "gpubox deploy")


# ---- down --------------------------------------------------------------------------------------------------------


def test_down_deletes_the_rayservice_then_the_service_account_then_the_configmap(gpubox_home, tmp_path):
    s3_deployed(tmp_path)
    led = Ledger(state.ledger_path(DEP))
    led.append("intent", resource_kind="rayservice", name=SA)  # started again
    led.append("created", resource_kind="rayservice", name=SA, uid="u-again")
    reqs = teardown.down_requests(led.replay(), DEP)
    assert [r["kind"] for r in reqs] == ["rayservice", "serviceaccount", "configmap"]
    teardown.lint(reqs, DEP)
    assert ("serviceaccount", f"gpubox/deployment={DEP}") in teardown.sweep_selectors(DEP)


@pytest.mark.parametrize(
    ("plan", "accounts"),
    [
        ({"ship_mode": "configmap", "requests": [{"kind": "rayservice"}, {"kind": "configmap"}]}, False),
        ({"requests": []}, False),  # nothing left to delete, no mode recorded
        ({"ship_mode": "s3", "requests": []}, True),
        ({"ship_mode": "configmap", "requests": [{"kind": "serviceaccount"}]}, True),  # the ledger holds one
    ],
)
def test_down_sweeps_service_accounts_only_where_there_may_be_one(plan, accounts):
    """A ConfigMap mode down lists no ServiceAccount, so preflight.RIGHTS (no ServiceAccount read) suffice for it."""
    kinds = [k for k, _ in teardown.sweep_selectors(DEP, accounts=teardown.has_accounts(plan))]
    assert ("serviceaccount" in kinds) is accounts and kinds[1] == "raycluster"


def test_down_refuses_a_ledger_naming_another_service_account(gpubox_home, tmp_path):
    s3_deployed(tmp_path)
    led = Ledger(state.ledger_path(DEP))
    led.append("intent", resource_kind="serviceaccount", name="default")
    with pytest.raises(GpuboxError) as e:
        teardown.lint(teardown.down_requests(led.replay(), DEP), DEP)
    assert e.value.code == "lint" and "default" in e.value.cause


def test_down_releases_the_ledgers_blobs_under_the_clusters_account(gpubox_home, tmp_path):
    s3_deployed(tmp_path)
    led = Ledger(state.ledger_path(DEP))
    led.append("blob", bucket=BUCKET, prefix=PREFIX, content_hash="e" * 64, role="model-dir")
    reqs = teardown.down_requests(led.replay(), DEP)
    assert [r["kind"] for r in reqs] == ["serviceaccount", "configmap", "model-dir"]
    teardown.lint(reqs, DEP, account=ACCOUNT, region=REGION)
    with pytest.raises(GpuboxError):
        teardown.lint(reqs, DEP)  # a blob needs the plan's account and region
    doc = deployed_plan.DeployedPlanner(
        dataclasses.replace(ctx_of(CFG), command="down", app=target.EksTarget().config_for("down", DEP))
    ).down()
    assert (doc.target_fields["account"], doc.target_fields["region"]) == (ACCOUNT, REGION)


# ---- pod_failure on the S3 copy ----------------------------------------------------------------------------------


def _failed(name: str, command: list[str], message: str) -> list[dict]:
    return [
        {
            "metadata": {"name": "p"},
            "spec": {"initContainers": [{"name": name, "command": command}]},
            "status": {
                "initContainerStatuses": [
                    {"name": name, "lastState": {"terminated": {"exitCode": 255, "message": message}}}
                ]
            },
        }
    ]


COPY = [*render.S3_COMMAND, f"s3://{BUCKET}/{PREFIX}", "/gpubox/model"]


@pytest.mark.parametrize("name", ["gpubox-weights", "gpubox-deps"])
def test_a_copy_without_pod_identity_names_the_association(name):
    e = rayservice.pod_failure(_failed(name, COPY, "\nfatal error: Unable to locate credentials\n"))
    assert e is not None and (e.cls, e.code) == ("ship", "weights-fetch-failed")
    assert "Unable to locate credentials" in e.cause and "Pod Identity association" in e.fix


def test_the_copys_own_command_says_it_is_s3_whatever_its_message():
    """Fix round 1, M4: the pod spec's init command decides, never `s3://` in the text."""
    e = rayservice.pod_failure(_failed("gpubox-weights", COPY, "Could not connect to the endpoint URL: https://x/"))
    assert e is not None and e.fix == rayservice.S3_FIX and "S3 copy" in e.cause
    e = rayservice.pod_failure(
        _failed("gpubox-weights", COPY, "An error occurred (403) when calling HeadObject: Forbidden")
    )
    assert e is not None and e.fix == rayservice.POD_IDENTITY_FIX
    hf = ["hf", "download", "--revision", SHA, "--local-dir", "/gpubox/weights", "--", "org/m"]
    e = rayservice.pod_failure(_failed("gpubox-weights", hf, "Error: s3://-looking text in a Hub error"))
    assert e is not None and "huggingface.co" in e.fix and "S3 copy" not in e.cause


def test_down_on_a_cluster_gpubox_didnt_make_names_the_admins_removal_lines():
    """Trial 23: S3 mode's Pod Identity role, policy and association on another cluster are the admin's (bootstrap
    print --eks), so the down plan has none of them: the receipt says they stay and gives the admin's three lines in
    order. A gpubox-made cluster's down deletes them (no note), and ConfigMap mode has none."""
    from gpubox.targets.blobs import blob_request

    blob = blob_request("weights", BUCKET, WEIGHTS, DEP)
    plan = {"deployment": DEP, "cluster_arn": ARN, "namespace": NS, "requests": [blob]}
    note = teardown.admin_role_note(plan)
    assert note is not None and note["code"] == "pod-identity-stays"
    lines = bootstrap.eks_remove(REGION, "c", NS, DEP)
    assert note["message"].endswith("The admin removes them with: " + "; ".join(lines))
    assert lines[0].startswith("aws eks delete-pod-identity-association --cluster-name c --region us-east-1 ")
    assert f"--namespace {NS} --service-account {SA} " in lines[0] and "associationId" in lines[0]
    assert lines[1:] == [
        f"aws iam delete-role-policy --role-name {render.eks_role(DEP)} --policy-name gpubox-model-read",
        f"aws iam delete-role --role-name {render.eks_role(DEP)}",
    ]
    made = {"kind": "iam-role", "name": render.eks_role(DEP), "action": "delete", "request": {}}
    assert teardown.admin_role_note({**plan, "requests": [blob, made]}) is None
    assert teardown.admin_role_note({**plan, "requests": []}) is None
    assert teardown.admin_role_note({**plan, "cluster_arn": "k3d-c"}) is None


def test_stage_weights_detail_adds_the_model_dirs_build_to_the_weights():
    """Trial 23: the model-dir build's detail ("files": 0, the weights being referenced) no longer replaces the
    weights' count: the files add up, and reused holds only when both were."""
    out = {"reused": False, "files": 4, "bytes": 268064743}
    workload.add_model_dir(out, {"reused": False, "files": 0})
    assert out == {"reused": False, "files": 4, "bytes": 268064743}
    out = {"reused": True, "files": 4}
    workload.add_model_dir(out, {"reused": False, "files": 2})
    assert out == {"reused": False, "files": 6}
    out = {"reused": True}
    workload.add_model_dir(out, {"reused": True})
    assert out == {"reused": True}


# ---- bootstrap print --eks ---------------------------------------------------------------------------------------


def test_eks_print_grants_only_this_deployments_own_prefix_and_its_pinned_weights():
    """Human 2026-10-30: the role reads its own prefix and the model's pinned revision as staged (weights/<org>--<name>
    /<sha>, so -nocode and -files-* selections of that revision too), and writes only its own jobs/<id>/ (SGLang's
    results on Ray Serve, 2026-11-13), and nothing else."""
    pinned = f"weights/org--m/{SHA}"
    doc = bootstrap.eks_print(ACCOUNT, REGION, BUCKET, "c", NS, DEP, pinned)
    (trust,) = doc["trust_policy"]["Statement"]
    assert trust["Principal"] == {"Service": "pods.eks.amazonaws.com"}
    assert sorted(trust["Action"]) == ["sts:AssumeRole", "sts:TagSession"]
    # fix round 1, M1: the session tags EKS Pod Identity sets pin the cluster, the namespace and the account
    assert trust["Condition"] == {
        "StringEquals": {
            "aws:RequestTag/eks-cluster-arn": ARN,
            "aws:RequestTag/kubernetes-namespace": NS,
            "aws:RequestTag/kubernetes-service-account": SA,
        }
    }
    statements = doc["permissions_policy"]["Statement"]
    own, jobs = f"bundles/eks/{DEP}/", f"jobs/{DEP}/"
    assert [(s["Action"], s["Resource"]) for s in statements] == [
        ("s3:GetObject", [f"arn:aws:s3:::{BUCKET}/{own}*", f"arn:aws:s3:::{BUCKET}/{pinned}*"]),
        ("s3:ListBucket", f"arn:aws:s3:::{BUCKET}"),
        (["s3:PutObject", "s3:GetObject", "s3:DeleteObject"], f"arn:aws:s3:::{BUCKET}/{jobs}*"),
    ]
    assert statements[1]["Condition"] == {"StringLike": {"s3:prefix": [f"{own}*", f"{pinned}*", f"{jobs}*"]}}
    # the policy names no other prefix: every bucket path and s3:prefix in it is its own, its jobs' or the pinned one's
    text = json.dumps(doc["permissions_policy"])
    paths = re.findall(rf"arn:aws:s3:::{BUCKET}/([^\"]*)", text) + statements[1]["Condition"]["StringLike"]["s3:prefix"]
    assert paths and all(x.startswith((own, pinned, jobs)) for x in paths), paths
    assert render.WEIGHTS_SOURCE.match(f"s3://{BUCKET}/{WEIGHTS}") and WEIGHTS.startswith(pinned)
    no_model = bootstrap.eks_print(ACCOUNT, REGION, BUCKET, "c", NS, DEP)["permissions_policy"]["Statement"]
    assert no_model[0]["Resource"] == [f"arn:aws:s3:::{BUCKET}/{own}*"]
    assert len(doc["commands"]) == 3
    line = doc["commands"][-1]
    assert "create-pod-identity-association" in line and f"--namespace {NS}" in line
    assert f"--service-account {SA}" in line and f"--role-arn arn:aws:iam::{ACCOUNT}:role/gpubox-eks-{DEP}" in line
    assert "put-role-policy line again after a revision change" in bootstrap.eks_text(doc)


def test_a_configmap_plan_needs_no_operator_session():
    """ConfigMap mode's view-only bundle and weights records are no S3 request: its apply and down make no AWS call."""
    view = [{"kind": k, "name": "x", "action": "none", "api": "none", "request": {}} for k in ("bundle", "weights")]
    plan = {"ship_mode": "configmap", "requests": view}
    gate = target.KubeConsent(plan, Approval(DEP, "0" * 64, "fixture", "t"), Emitter(DEP, path=None, json_out=False))
    assert gate.operator() is None
    assert teardown.blob_requests(view) == []


@pytest.mark.parametrize("ship", ["s3", None])
def test_an_association_to_another_role_is_refused_naming_it(ship):
    """Fix round 1, M2: S3 mode needs the association's role to be gpubox-eks-<id>."""
    with pytest.raises(GpuboxError) as e:
        eks_ship.PodIdentity(ACCOUNT, STACK, "someone-elses-role").mode(ship, ARN)
    assert e.value.code == "pod-identity-missing" and "someone-elses-role" in e.value.cause


def test_down_refuses_another_deployments_eks_prefix(gpubox_home, tmp_path):
    s3_deployed(tmp_path)
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "blob", bucket=BUCKET, prefix=f"bundles/eks/other-a1b2c3/{DIGEST}/", content_hash="e" * 64, role="model-dir"
    )
    with pytest.raises(GpuboxError) as e:
        teardown.lint(teardown.down_requests(led.replay(), DEP), DEP, account=ACCOUNT, region=REGION)
    assert e.value.code == "foreign-resource"


def test_down_refuses_this_ids_prefix_with_a_suffix(gpubox_home, tmp_path):
    """Re-review minor 3: bundles/eks/<id>-x/ isn't this deployment's prefix."""
    s3_deployed(tmp_path)
    led = Ledger(state.ledger_path(DEP))
    led.append("blob", bucket=BUCKET, prefix=f"bundles/eks/{DEP}-x/{DIGEST}/", content_hash="e" * 64, role="model-dir")
    with pytest.raises(GpuboxError) as e:
        teardown.lint(teardown.down_requests(led.replay(), DEP), DEP, account=ACCOUNT, region=REGION)
    assert e.value.code == "foreign-resource"


# ---- a redeploy's release of the superseded copy (final review I3) ----------------------------------------------

OLD = f"bundles/eks/{DEP}/{'e' * 64}/"
W_OLD, W_NEW = f"weights/org--m/{'1' * 40}/", f"weights/org--m/{SHA}/"  # render.weights_prefix's shape


def staged(led: Ledger, prefix: str, weights: str) -> None:
    led.append("blob", bucket=BUCKET, prefix=weights, content_hash="r", role="weights")
    led.append("blob", bucket=BUCKET, prefix=prefix, content_hash="e", role="model-dir")


def blobs_of(prefix: str, weights: str) -> list[dict]:
    return [{"kind": "weights", "request": {"Prefix": weights}}, {"kind": "model-dir", "request": {"Prefix": prefix}}]


def test_a_redeploy_with_a_new_digest_releases_the_old_copy_and_weights(gpubox_home, tmp_path):
    """The superseded bundles/eks/<id>/<digest>/ and the weights the deployment no longer reads become release
    requests (each with its own lease, linted), rendered once; the kept ones and one already released aren't."""
    s3_deployed(tmp_path)
    led = Ledger(state.ledger_path(DEP))
    staged(led, OLD, W_OLD)
    staged(led, PREFIX, W_NEW)
    gone = eks_ship.s3_releases(led.replay(), blobs_of(PREFIX, W_NEW), DEP, ACCOUNT, REGION)
    assert [(r["kind"], r["request"]["Prefix"], r["action"], r["step"]) for r in gone] == [
        ("model-dir", OLD, "delete", "release-prefix"),
        ("weights", W_OLD, "delete", "release-prefix"),
    ]
    assert all(DEP in r["request"]["Lease"] for r in gone)
    assert sm_teardown.release_requests({"requests": gone}) == gone  # what ready's release_prefixes runs, both kinds
    assert (
        eks_ship.s3_releases(led.replay(), blobs_of(OLD, W_OLD), DEP, ACCOUNT, REGION)[0]["request"]["Prefix"] == PREFIX
    )
    led.append("setting", key="released:" + OLD, value="done")
    assert [
        r["request"]["Prefix"]
        for r in eks_ship.s3_releases(led.replay(), blobs_of(PREFIX, W_NEW), DEP, ACCOUNT, REGION)
    ] == [W_OLD]


def test_staging_skips_a_plans_release_requests():
    """stage-weights stages only the plan's creates: a release request is ready's, never built as a prefix."""
    plan = {
        "requests": [
            {"kind": "model-dir", "api": "s3:DeleteObjects", "action": "delete", "step": "release-prefix"},
            {"kind": "configmap", "api": "kubectl:apply", "action": "create"},
        ]
    }
    assert workload.staged(plan) == []


def test_an_update_that_moves_no_blob_plans_them_none_and_still_stages_them():
    """A redeploy whose weights and prefix the last applied plan staged (a Serve arg change) plans both `none`, so the
    card lists no create; a moved prefix stays a create; a down's plan.json (its deletes) keeps nothing. The apply
    still stages both: a complete prefix is reused by its manifest."""
    w = {"kind": "weights", "name": f"s3://{BUCKET}/{W_NEW}", "action": "create", "api": "s3:StageWeights"}
    d = {"kind": "model-dir", "name": f"s3://{BUCKET}/{PREFIX}", "action": "create", "api": "s3:BuildModelPrefix"}
    moved = {**d, "name": f"s3://{BUCKET}/{OLD}"}
    plan = eks_ship.staged_before([w, moved], [w, d])
    assert [r["action"] for r in plan] == ["none", "create"]
    # a `none` was staged too
    assert [r["action"] for r in eks_ship.staged_before([w, moved], plan)] == [
        "none",
        "none",
    ]
    assert [r["action"] for r in eks_ship.staged_before([w], [{**w, "action": "delete"}])] == ["create"]
    assert workload.staged({"requests": plan}) == plan


def test_the_heads_deps_copy_tells_the_nvidia_runtime_void_too(tmp_path):
    """M4c try 2: every container of a pod with no GPU, its init containers included, gets NVIDIA_VISIBLE_DEVICES=void,
    and the linter's exact init env allows exactly that."""
    from gpubox.targets.eks import render

    m = render.manifests(
        CFG,
        image=IMAGE,
        bundle=built(tmp_path, {"requirements.txt": "humanize\n"}),
        env={},
        fetch=FETCH,
        s3={**S3, "deps": True},
    )
    head = m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    (copy,) = head["initContainers"]
    assert {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"} in copy["env"]
    render.lint(m, CFG.deployment, NS, None, (BUCKET, REGION))


def test_a_redeploy_whose_weights_move_says_the_role_needs_its_policy_again(tmp_path):
    """Human 2026-10-30: the role reads one pinned revision, so a worker copying other weights (a new revision, or a
    deployment from before the change) puts pod-identity-policy on the card; the same source or a first deploy none."""
    m = s3_render(tmp_path)[-1]
    assert eks_card.weights_moved(None, m) is None and eks_card.weights_moved(m, m) is None
    other = copy.deepcopy(m)
    pod([other])["initContainers"][0]["command"][-2] = f"s3://{BUCKET}/{PREFIX}"  # the old layout's own copy
    line = eks_card.weights_moved(other, m)
    assert line and line["code"] == "pod-identity-policy" and WEIGHTS in line["message"]
    assert eks_card.weights_moved(other, s3_render(tmp_path / "n", {**S3, "weights": None})[-1]) is None

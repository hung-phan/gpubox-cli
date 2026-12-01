"""The approved EKS deploy on the real KubeRay operator (M4 plan Task 5, Step 6): plan, approve (the approve_plan
fixture), then EksTarget.apply as gpubox approve runs it, with the harness's kubeconfig as KUBECONFIG. A blank echo app
and a small ungated model serve through a port-forward on 127.0.0.1, the namespace holds only ClusterIP Services, and
the Review Focus refusals (a moved context, a foreign object, no egress for the weights, a killed apply) stop where the
plan says; an unchanged redeploy is a no-op, and a changed one plans in place (test_k3d_redeploy applies them). Each
test ends with the harness's namespace delete (k3d_ns) until Task 7's down."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox import state, targets
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import FLOWS, Emitter, parse_ts, read_events
from gpubox.ledger import HEADER_TARGET_FIELDS, Ledger
from gpubox.targets.eks import kube, rayservice
from tests.harness import kube_harness as kh
from tests.harness.helpers import write_function
from tests.integration.k3d.conftest import kubeconfig_copy, run

pytestmark = pytest.mark.network

NS = kh.NAMESPACE
ROOT = Path(__file__).resolve().parents[3]
MODEL = "dslim/distilbert-NER"  # tests/fixtures/models.json: small and ungated
# test code, not product code: a load and predict the cluster tiers write over init's (their S3 rung adds a vendored
# import to load)
LOAD = '    from transformers import pipeline\n\n    return pipeline("token-classification", model=weights, device=-1)'
PREDICT = '    return [{k: getattr(v, "item", lambda: v)() for k, v in e.items()} for e in model(call.doc["inputs"])]'
MANAGED = "--selector=app.kubernetes.io/managed-by=gpubox"


def full_plan(d: Path) -> dict:
    """The full plan document (its requests too), made the way the CLI makes it."""
    return targets.make_plan("deploy", load_app(d / APP_FILE), UserConfig.load(), region=None, app_dir=d)


def deploy(doc: dict, approve_plan) -> dict:
    dep = doc["deployment"]
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    return targets.get("eks").apply(doc, approve_plan(doc), em)


def refused(doc: dict, approve_plan) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        deploy(doc, approve_plan)
    assert e.value.emitted
    return e.value


def done(dep: str) -> list[str]:
    return [
        e["phase"]
        for e in read_events(state.events_path(dep))
        if e["status"] == "succeeded" and e["phase"] not in {"plan", "state"}
    ]


def seconds(dep: str) -> dict:
    """Each phase's time from its started to its end, and the whole deploy's from bundle to ready."""
    evs, out, start = read_events(state.events_path(dep)), {}, {}
    for e in evs:
        if e["status"] == "started":
            start[e["phase"]] = parse_ts(e["ts"])
        elif e["phase"] in start:
            out[e["phase"]] = round((parse_ts(e["ts"]) - start[e["phase"]]).total_seconds(), 1)
    out["deploy"] = round(sum(out.values()), 1)
    return out


def get(cluster, kind: str, *args: str) -> dict:
    return json.loads(kh.kubectl(cluster, "get", kind, *args, "--output=json", namespace=NS).stdout)


def labelled(cluster) -> list[str]:
    return [
        f"{k}/{i['metadata']['name']}" for k in ("configmap", "rayservice") for i in get(cluster, k, MANAGED)["items"]
    ]


def check_smoke(dep: str) -> dict:
    (smoke,) = [
        e["detail"] for e in read_events(state.events_path(dep)) if e["phase"] == "smoke" and e["status"] == "succeeded"
    ]
    assert 200 <= smoke["http_status"] < 300, smoke
    return smoke


def test_a_blank_app_deploys_and_serves(echo, approve_plan):
    cluster, _home, d, dep = echo
    result = deploy(full_plan(d), approve_plan)
    assert result == {
        "command": "deploy",
        "deployment": dep,
        "target": "eks",
        "namespace": NS,
        "context": cluster.admin_context,
        "idle": "on",
    }
    print("DEPLOY-SECONDS blank", json.dumps(seconds(dep)))  # the report's measured times (-s)
    assert done(dep) == FLOWS["eks-deploy"][2:]  # bundle ... ready, in order; consent never failed
    assert [e for e in read_events(state.events_path(dep)) if e["status"] == "failed"] == []
    check_smoke(dep)
    header = Ledger(state.ledger_path(dep)).records()[0]
    assert {k: header[k] for k in HEADER_TARGET_FIELDS["eks"]} == {
        "context": cluster.admin_context,
        **kube.cluster_of(cluster.admin_context),
        "namespace": NS,
    }
    labels = {"app.kubernetes.io/managed-by": "gpubox", "gpubox/deployment": dep}
    code, rs = get(cluster, "configmap", f"gpubox-{dep}-code"), get(cluster, "rayservice", f"gpubox-{dep}")
    for obj, annotation in ((code, "gpubox/bundle"), (rs, "gpubox/spec-sha256")):
        assert labels.items() <= obj["metadata"]["labels"].items() and obj["metadata"]["labels"]["gpubox/app"]
        assert obj["metadata"]["annotations"][annotation]
    assert (state.get_deployment(dep) or {})["state"] == "serving"


def _names(cluster, kind: str) -> set[str]:
    return {i["metadata"]["name"] for i in get(cluster, kind)["items"]}


def kuberays_own(cluster, kind: str) -> set[str]:
    """The autoscaler's ServiceAccount, Role or RoleBinding KubeRay made (M4b ruling 28, B1(a)): its labels, and one
    controller ownerReference, the RayCluster it is named after."""
    found = set()
    for i in get(cluster, kind, "--selector=app.kubernetes.io/created-by=kuberay-operator")["items"]:
        meta, rc = i["metadata"], i["metadata"]["labels"].get("ray.io/cluster")
        assert [(o["kind"], o["name"], o.get("controller")) for o in meta["ownerReferences"]] == [
            ("RayCluster", rc, True)
        ] and meta["name"] == rc, meta
        found.add(meta["name"])
    return found


def test_only_clusterip_services_exist_after_deploy(echo, approve_plan):
    """Review Focus 5: after a real deploy every Service is ClusterIP, nothing is an Ingress (nor a Gateway or an
    HTTPRoute, where the API serves them), and gpubox made no RBAC object or ServiceAccount: the only new ones are
    KubeRay's own for the autoscaler (one each, owned by the RayCluster)."""
    cluster, _home, d, _dep = echo
    rbac = {k: _names(cluster, k) for k in ("role", "rolebinding", "serviceaccount")}
    deploy(full_plan(d), approve_plan)
    ours = {k: kuberays_own(cluster, k) for k in rbac}
    assert len(ours["serviceaccount"]) == 1 and ours["role"] == ours["rolebinding"] == ours["serviceaccount"], ours
    services = get(cluster, "service")["items"]
    assert services and {s["spec"]["type"] for s in services} == {"ClusterIP"}
    assert get(cluster, "ingresses.networking.k8s.io")["items"] == []
    for kind in ("gateways.gateway.networking.k8s.io", "httproutes.gateway.networking.k8s.io"):
        r = kh.kubectl(cluster, "get", kind, "--output=json", namespace=NS, check=False)
        absent = b"the server doesn't have a resource type" in r.stderr  # no Gateway API here
        assert absent or (r.returncode == 0 and json.loads(r.stdout)["items"] == []), r.stderr
    assert {k: _names(cluster, k) - ours[k] for k in rbac} == rbac


@pytest.fixture
def ner(k3d_ns, gpubox_home, tmp_path, monkeypatch):
    """`gpubox init dslim/distilbert-NER --on eks`: init's own task app, unedited (2026-11-03: it wrote the blank
    skeleton on EKS, so this fixture wrote load and predict itself)."""
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    d = tmp_path / "ner"
    r = run(
        gpubox_home,
        "init",
        MODEL,
        "--on",
        "eks",
        "--context",
        cluster.admin_context,
        "-n",
        NS,
        "--dir",
        str(d),
        "--json",
    )
    assert r.exit_code == 0, r.stdout + r.stderr
    toml = d / "gpubox.toml"  # k3d names no EKS cluster ARN, so no S3 mode (the default)
    toml.write_text(toml.read_text().replace("[eks]\n", '[eks]\nship = "configmap"\n'))
    doc = json.loads(r.stdout.splitlines()[-1])
    assert doc["edit"] == [] and doc["warnings"] == [], doc  # a complete app: nothing for the agent to write
    return cluster, d, doc["deployment"]


def test_a_model_app_fetches_its_weights_in_the_pod(ner, approve_plan):
    cluster, d, dep = ner
    doc = full_plan(d)
    deploy(doc, approve_plan)
    print("DEPLOY-SECONDS model", json.dumps(seconds(dep)))
    check_smoke(dep)
    (files,) = [r["request"]["Files"] for r in doc["requests"] if r["kind"] == "weights"]
    (worker,) = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=worker")["items"]
    listed = (
        kh.kubectl(
            cluster,
            "exec",
            worker["metadata"]["name"],
            "--container=ray-worker",
            "--",
            "ls",
            "-A",
            "/gpubox/weights",
            namespace=NS,
        )
        .stdout.decode()
        .split()
    )
    assert set(listed) - {".cache"} == {f.split("/", 1)[0] for f in files}  # hf's own .cache/ beside them (S5)
    # xet in the weights emptyDir (HF_HOME there, its chunk cache off): within its memory limit, no second copy
    (fetch,) = [c for c in worker["status"]["initContainerStatuses"] if c["name"] == "gpubox-weights"]  # and KubeRay's
    done = fetch["state"]["terminated"]
    assert (done["reason"], done["exitCode"]) == ("Completed", 0), fetch
    took = (parse_ts(done["finishedAt"]) - parse_ts(done["startedAt"])).total_seconds()
    sizes = (
        kh.kubectl(
            cluster,
            "exec",
            worker["metadata"]["name"],
            "--container=ray-worker",
            "--",
            "bash",
            "-c",
            "du -sb /gpubox/weights; du -sb /gpubox/weights/.cache",
            namespace=NS,
        )
        .stdout.decode()
        .split()
    )
    total, cache = int(sizes[0]), int(sizes[2])
    print("FETCH", json.dumps({"seconds": took, "weights_bytes": total, "cache_bytes": cache}))
    assert cache < total / 10, sizes


def test_apply_refuses_a_context_moved_to_another_cluster(echo, approve_plan, tmp_path, monkeypatch):
    """Review Focus 1: the context now sits on a cluster entry named otherwise (the same server): the approval stops
    consent/identity-mismatch before its re-render and before any write."""
    cluster, _home, d, _dep = echo
    doc = full_plan(d)

    def renamed(cfg: dict) -> None:
        cfg["clusters"][0]["name"] = "k3d-renamed"
        for c in cfg["contexts"]:
            c["context"]["cluster"] = "k3d-renamed"

    monkeypatch.setenv("KUBECONFIG", kubeconfig_copy(cluster, tmp_path / "moved", renamed))
    e = refused(doc, approve_plan)
    assert e.code == "identity-mismatch" and "name" in e.cause
    (failed,) = [x for x in read_events(state.events_path(doc["deployment"])) if x["status"] == "failed"]
    assert failed["phase"] == "consent"
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    assert labelled(cluster) == []


def test_apply_check_refuses_a_foreign_object_and_leaves_it(echo, approve_plan):
    """Review Focus 2: a ConfigMap of gpubox's name that this deployment didn't create stops apply-check
    (foreign-object, naming it), and stays byte for byte as it was."""
    cluster, _home, d, dep = echo
    name = f"gpubox-{dep}-code"
    other = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "namespace": NS},
        "data": {"theirs": "keep me"},
    }
    create(cluster, other)
    before = get(cluster, "configmap", name)
    e = refused(full_plan(d), approve_plan)
    assert (e.code, name in e.cause) == ("foreign-object", True)
    assert done(dep) == ["bundle"]  # apply-check runs before stage-weights (759c24f3): nothing staged
    after = get(cluster, "configmap", name)
    assert (after["data"], after["metadata"]["resourceVersion"]) == (
        {"theirs": "keep me"},
        before["metadata"]["resourceVersion"],
    )
    assert labelled(cluster) == []


def create(cluster, doc: dict) -> None:
    kh.kubectl(cluster, "create", "--filename=-", namespace=NS, input=json.dumps(doc).encode())


def quota(name: str, hard: dict) -> dict:
    return {"apiVersion": "v1", "kind": "ResourceQuota", "metadata": {"name": name}, "spec": {"hard": hard}}


def test_a_quota_refusal_at_the_dry_run_is_dry_run_refused(echo, approve_plan):
    """The server's own refusal at apply-check's dry run (here a namespace quota on ConfigMaps) is dry-run-refused,
    with its cause, before any write."""
    cluster, _home, d, dep = echo
    create(cluster, quota("configmaps", {"count/configmaps": "1"}))  # kube-root-ca.crt is the one
    e = refused(full_plan(d), approve_plan)
    assert e.code == "dry-run-refused" and "exceeded quota" in e.cause, e.cause
    assert done(dep) == ["bundle"] and labelled(cluster) == []  # refused before stage-weights


def test_a_pod_the_namespace_quota_refuses_is_unschedulable_with_its_hint(echo, approve_plan, monkeypatch):
    """Review M7: KubeRay's create of the worker refused by a ResourceQuota leaves no pod to read, so the RayCluster's
    own event says why, at pods-scheduled's deadline (30 s here, 15 min in the product)."""
    cluster, _home, d, _dep = echo
    create(cluster, quota("one-pod", {"pods": "1"}))
    kh.k3d_pull(images.engine("ray-cpu").uri)  # the 30 s are the worker's, not a cold head's pull (fix round 1)
    monkeypatch.setattr(rayservice, "SCHEDULE_S", 30)
    e = refused(full_plan(d), approve_plan)
    assert (e.cls, e.code) == ("capacity", "unschedulable") and "ResourceQuota" in e.fix, e.cause
    assert "exceeded quota" in e.cause and "still run" in e.cause


def test_weights_fetch_failure_fails_fast(ner, approve_plan):
    """Review Focus 3: with the worker's egress denied (k3s enforces NetworkPolicy) its init container can't reach the
    Hub: ship/weights-fetch-failed within 5 min of image-pull's start, with the fetch's message, saying what still
    runs. The head keeps its egress: its autoscaler asks the API server for the worker (M4b ruling 27)."""
    cluster, d, dep = ner
    deny = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": "deny-egress"},
        "spec": {"podSelector": {"matchLabels": {"ray.io/node-type": "worker"}}, "policyTypes": ["Egress"]},
    }
    create(cluster, deny)
    e = refused(full_plan(d), approve_plan)
    assert (e.cls, e.code) == ("ship", "weights-fetch-failed"), e.cause
    assert "still run" in e.cause and f"gpubox down -d {dep}" in e.cause
    took = seconds(dep)
    print("WEIGHTS-FETCH-FAILED", json.dumps(took), e.cause)
    assert took["image-pull"] < 300


def test_a_head_with_no_egress_names_the_autoscaler(echo, approve_plan, monkeypatch):
    """With every egress denied, the head's autoscaler can't reach the API server, so KubeRay never makes the worker
    and no event says why: pods-scheduled's deadline (3 min here, 15 in the product) names the autoscaler, the head's
    egress and the autoscaler's log."""
    cluster, _home, d, _dep = echo
    deny = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": "deny-egress"},
        "spec": {"podSelector": {}, "policyTypes": ["Egress"]},
    }
    create(cluster, deny)
    monkeypatch.setattr(rayservice, "SCHEDULE_S", 180)
    e = refused(full_plan(d), approve_plan)
    assert (e.cls, e.code) == ("capacity", "unschedulable") and "never asked for one" in e.cause, e.cause
    (head,) = get(cluster, "pod", "--selector=ray.io/node-type=head")["items"]
    assert f"kubectl logs {head['metadata']['name']} -c autoscaler" in e.fix and "egress" in e.fix, e.fix


def test_a_resumed_deploy_adopts_what_a_killed_one_made(echo, approve_plan, tmp_path):
    """Review Focus 4: the approved apply runs in a child process, SIGKILLed once the RayService's `created` is in the
    ledger; the next deploy adopts both objects with no LedgerError, and no second object appears."""
    cluster, _home, d, dep = echo
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(full_plan(d)))
    child = subprocess.Popen(
        [sys.executable, "-m", "tests.integration.k3d.apply_child", str(path)],
        cwd=ROOT,
        env=os.environ.copy(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    ledger, end = Ledger(state.ledger_path(dep)), time.monotonic() + 300
    try:
        while not any(
            r["kind"] == "created" and r["resource_kind"] == "rayservice"
            for r in (ledger.records() if ledger.path.exists() else [])
        ):
            assert child.poll() is None, child.stderr.read().decode()[-2000:] if child.stderr else ""
            assert time.monotonic() < end, "the child never recorded the RayService"
            time.sleep(0.2)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait(30)
    made = {k: (i["metadata"]["uid"]) for k in ("configmap", "rayservice") for i in get(cluster, k, MANAGED)["items"]}
    doc = full_plan(d)
    assert {r["action"] for r in doc["requests"]} == {"none"}  # both made: nothing to change
    deploy(doc, approve_plan)
    check_smoke(dep)
    assert {
        k: (i["metadata"]["uid"]) for k in ("configmap", "rayservice") for i in get(cluster, k, MANAGED)["items"]
    } == made
    assert {r.status for r in ledger.replay().resources.values()} == {"created"}


def test_an_unchanged_deploy_is_a_no_op_and_a_changed_one_plans_in_place(echo, approve_plan):
    cluster, _home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    rs, code = get(cluster, "rayservice", f"gpubox-{dep}"), get(cluster, "configmap", f"gpubox-{dep}-code")
    again = full_plan(d)
    assert {r["action"] for r in again["requests"]} == {"none"}
    deploy(again, approve_plan)
    assert (state.get_deployment(dep) or {})["state"] == "serving"
    applied = [e for e in read_events(state.events_path(dep)) if e["phase"] == "apply" and e["status"] == "succeeded"]
    assert applied[-1]["detail"]["reused"] is True
    assert get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]["generation"] == rs["metadata"]["generation"]
    assert (
        get(cluster, "configmap", f"gpubox-{dep}-code")["metadata"]["resourceVersion"]
        == code["metadata"]["resourceVersion"]
    )
    src = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(write_function(src, "predict", '    return {"changed": call.doc}'))
    changed = full_plan(d)
    assert [(r["action"], r.get("flow")) for r in changed["requests"][:2]] == [
        ("update", None),
        ("update", "eks-code-redeploy"),
    ]

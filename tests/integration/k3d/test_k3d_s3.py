"""S3 mode on the real KubeRay operator (M4b Task 9, ruling 36), for $0: no AWS call is made. The S3 render passes the
CRD's server-side dry run; its three objects apply in kind order through the product's apply phase (as EksTarget.apply
runs it after stage-weights, which needs AWS); a head that copies vendored deps, with no Pod Identity on k3d, fails
fast and is named; KubeRay binds its autoscaler Role to gpubox's ServiceAccount; a Pod Identity-audience token can't
call the API server while the API server's own can; and down removes the ServiceAccount only after the pods are gone.
The account is the twelve-zero placeholder."""

from __future__ import annotations

import json
import threading
import time

import pytest

from gpubox import state
from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.engines import images
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.ship import bundle as bundles
from gpubox.targets.eks import kube, rayservice, render, workload
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.templates.render import render_app
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import MANAGED, NS, get
from tests.integration.k3d.test_k3d_down import down

pytestmark = pytest.mark.network

DEP = "echo-a1b2c3"
SA = f"gpubox-{DEP}"
BUCKET, REGION = f"gpubox-{'0' * 12}-us-east-1", "us-east-1"
S3 = {"bucket": BUCKET, "prefix": f"bundles/eks/{DEP}/{'0' * 64}/", "region": REGION, "deps": True}  # vendored deps
IMAGE = images.engine("ray-cpu").uri
FAIL_S = 300
# The token pair (ruling 36's check): one SelfSubjectAccessReview for `patch pods`, sent with each token; it prints
# only each answer's status and `allowed`, never a token
CHECK = f"""
import json, ssl, urllib.error, urllib.request
ctx = ssl.create_default_context(cafile="/t/ca.crt")
body = json.dumps({{"apiVersion": "authorization.k8s.io/v1", "kind": "SelfSubjectAccessReview",
                   "spec": {{"resourceAttributes": {{"namespace": "{NS}", "verb": "patch", "resource": "pods"}}}}}})
url = "https://kubernetes.default.svc/apis/authorization.k8s.io/v1/selfsubjectaccessreviews"
for name in ("api", "pi"):
    with open("/t/" + name) as f:
        headers = {{"Authorization": "Bearer " + f.read().strip(), "Content-Type": "application/json"}}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body.encode(), headers=headers), context=ctx,
                                    timeout=10) as r:
            print(json.dumps([name, r.status, json.load(r)["status"].get("allowed")]))
    except urllib.error.HTTPError as e:
        print(json.dumps([name, e.code, None]))
"""


@pytest.fixture
def k(k3d_ns, monkeypatch):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    return kube.Kube(cluster.admin_context, kh.NAMESPACE)


def manifests(k: kube.Kube, tmp_path) -> tuple[list[dict], bundles.Bundle]:
    cfg = AppConfig(DEP, "echo", "", "", "custom", TargetName.EKS, eks=EksConfig(k.context, k.namespace), v=3)
    render_app(tmp_path)
    b = bundles.build(tmp_path / "app")
    m = render.manifests(cfg, image=IMAGE, bundle=b, env={}, fetch=None, s3=S3)
    render.lint(m, DEP, k.namespace, None, (BUCKET, REGION))
    return m, b


def test_the_s3_render_passes_the_server_dry_run(k, tmp_path):
    m, _b = manifests(k, tmp_path)
    assert [x["kind"] for x in m] == ["ServiceAccount", "ConfigMap", "RayService"]
    k.apply(m, dry_run=True)  # server-side, strict field validation
    for kind in ("serviceaccount", "configmap", "rayservice"):
        assert k.items(kind, f"gpubox/deployment={DEP}") == []


def sa_exists(cluster) -> bool:
    out = kh.kubectl(cluster, "get", f"serviceaccount/{SA}", "--ignore-not-found=true", "--output=json", namespace=NS)
    return bool(out.stdout.strip())


def until(read, done, seconds: float, what: str):
    end = time.monotonic() + seconds
    while not done(got := read()):
        assert time.monotonic() < end, f"{what} within {seconds:.0f} s: {str(got)[-1500:]}"
        time.sleep(2)
    return got


def token_pair(cluster, run_id: str) -> list:
    """The check pod: run-labelled, as gpubox-<id> with no automounted token, holding the API server's default-audience
    token, a Pod Identity-audience one and the cluster's CA. Deleted before it returns."""
    name = f"gpubox-token-pair-{run_id}"[:63].rstrip("-")
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "namespace": NS, "labels": {kh.RUN_LABEL: run_id}},
        "spec": {
            "serviceAccountName": SA,
            "automountServiceAccountToken": False,
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "check",
                    "image": IMAGE,
                    "command": ["python", "-c", CHECK],
                    "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                    "volumeMounts": [{"name": "t", "mountPath": "/t", "readOnly": True}],
                }
            ],
            "volumes": [
                {
                    "name": "t",
                    "projected": {
                        "sources": [
                            {"serviceAccountToken": {"path": "api", "expirationSeconds": 3607}},
                            {
                                "serviceAccountToken": {
                                    "path": "pi",
                                    "audience": "pods.eks.amazonaws.com",
                                    "expirationSeconds": 3607,
                                }
                            },
                            {"configMap": {"name": "kube-root-ca.crt", "items": [{"key": "ca.crt", "path": "ca.crt"}]}},
                        ]
                    },
                }
            ],
        },
    }
    kh.kubectl(cluster, "create", "--filename=-", namespace=NS, input=json.dumps(pod).encode())
    try:
        until(
            lambda: get(cluster, "pod", name).get("status", {}).get("phase"),
            lambda p: p in {"Succeeded", "Failed"},
            FAIL_S,
            "the token pair pod finishes",
        )
        out = kh.kubectl(cluster, "logs", name, namespace=NS).stdout.decode()
    finally:
        kh.kubectl(cluster, "delete", f"pod/{name}", "--wait=true", "--ignore-not-found=true", namespace=NS)
    return [json.loads(line) for line in out.splitlines() if line.startswith("[")]


def test_s3_objects_apply_in_order_and_down_removes_them(k3d_ns, gpubox_home, k, approve_plan, tmp_path):
    cluster, run_id = k3d_ns
    kh.k3d_pull(IMAGE)
    m, b = manifests(k, tmp_path)
    fields = {"context": k.context, **kube.cluster_of(k.context), "namespace": NS}
    plan: dict = {
        "deployment": DEP,
        "command": "deploy",
        "plan_hash": "1" * 64,
        **fields,
        "ship_mode": "s3",
        "account": "0" * 12,
        "region": REGION,
        "idle": "on",
        "wake": "start",
        "warm_s": None,
        "requests": deploy_plan.requests_for(m, None, None, bundle=b),
    }
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.atomic_write_json(state.plan_path(DEP), plan)
    ledger = Ledger(state.ledger_path(DEP))
    workload.record(ledger, plan)
    state.update_deployment(
        DEP, target="eks", context=k.context, cluster_arn=fields["cluster_arn"], namespace=NS, state="deploying"
    )
    reqs = [r for r in plan["requests"] if r["api"] == "kubectl:apply"]
    phases = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    rayservice.apply_objects(k, ledger, plan, reqs, {(r["kind"], r["name"]): None for r in reqs}, True, phases)
    made = [r["resource_kind"] for r in ledger.records() if r["kind"] == "created"]
    assert made == ["serviceaccount", "configmap", "rayservice"]

    # the head copies the vendored deps first, and with no Pod Identity on k3d (no credentials, metadata off) it fails
    def head_failure():
        heads = k.items("pods", f"gpubox/deployment={DEP},ray.io/node-type=head")
        return rayservice.pod_failure(heads)

    e = until(head_failure, lambda x: x is not None, FAIL_S, "the head's gpubox-deps copy fails")
    assert (e.cls, e.code) == ("ship", "weights-fetch-failed") and "gpubox-deps" in e.cause, e
    assert "Unable to locate credentials" in e.cause and "Pod Identity association" in e.fix, e

    # ruling 36's reading of rbac.go:65-80: KubeRay makes no ServiceAccount of its own, and binds its Role to ours
    assert get(cluster, "serviceaccount", "--selector=app.kubernetes.io/created-by=kuberay-operator")["items"] == []
    bindings = until(
        lambda: get(cluster, "rolebinding", "--selector=app.kubernetes.io/created-by=kuberay-operator")["items"],
        bool,
        60,
        "KubeRay's autoscaler RoleBinding",
    )
    assert [[(s["kind"], s["name"]) for s in rb["subjects"]] for rb in bindings] == [[("ServiceAccount", SA)]]

    # the token pair: the API server's token is allowed through KubeRay's RoleBinding; Pod Identity's is unauthorized
    answers = token_pair(cluster, run_id)
    assert [(a[0], a[2]) for a in answers] == [("api", True), ("pi", None)] and answers[1][1] == 401, answers

    # down: the RayService, then the ServiceAccount once no labelled pod is left, then the ConfigMap
    polls: list[tuple[int, bool]] = []
    out: dict = {}
    t = threading.Thread(target=lambda: out.update(result=down(DEP, approve_plan)), daemon=True)
    t.start()
    while t.is_alive():  # the pods first, then the ServiceAccount, each poll
        pods = get(cluster, "pod", f"--selector=gpubox/deployment={DEP}")["items"]
        polls.append((len(pods), sa_exists(cluster)))
        time.sleep(0.2)
    t.join()
    assert "result" in out, "down failed (its events say why)"
    assert polls[0][0] > 0 and all(sa or not n for n, sa in polls), polls  # the account outlived every pod
    deleted = [r["resource_kind"] for r in Ledger(state.ledger_path(DEP)).records() if r["kind"] == "deleted"]
    assert deleted == ["rayservice", "serviceaccount", "configmap"]
    for kind in ("serviceaccount", "configmap", "rayservice", "pod"):
        assert get(cluster, kind, MANAGED)["items"] == [], kind

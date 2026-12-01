"""The EKS plan on the real KubeRay CRD (M4 plan Task 4, Step 7): `gpubox plan` of a blank echo app, through the CLI
with the harness's kubeconfig as KUBECONFIG (never ~/.kube/config), makes reads only: every object in `gpubox-test`
keeps its resourceVersion and nothing new appears. No image is pulled: nothing is applied."""

from __future__ import annotations

import json
import time

import pytest
import yaml

from gpubox import state, targets
from gpubox.card import view as card_view
from gpubox.ledger import Ledger
from gpubox.targets.eks import kube, preflight
from tests.harness import kube_harness as kh
from tests.integration.k3d.conftest import kubeconfig_copy, run

pytestmark = pytest.mark.network

NS = kh.NAMESPACE
KINDS = (
    "configmap",
    "serviceaccount",
    "pod",
    "rayservice",
    "raycluster",
    "role",
    "rolebinding",
    "resourcequota",
    "networkpolicy",
    "deployment",
    "service",
    "endpointslice",
)


def objects(cluster) -> dict[tuple[str, str], str]:
    """Every object of KINDS in the namespace, by kind and name, with its resourceVersion."""
    out = {}
    for kind in KINDS:
        items = json.loads(kh.kubectl(cluster, "get", kind, "--output=json", namespace=NS).stdout)["items"]
        out |= {(kind, i["metadata"]["name"]): i["metadata"]["resourceVersion"] for i in items}
    return out


def settled(cluster) -> dict[tuple[str, str], str]:
    """objects() once the namespace's own controllers made their two objects (so they can't read as the plan's)."""
    end = time.monotonic() + 60
    while not {("serviceaccount", "default"), ("configmap", "kube-root-ca.crt")} <= (found := objects(cluster)).keys():
        assert time.monotonic() < end, f"the namespace's default objects never appeared: {sorted(found)}"
        time.sleep(1)
    return found


def plan(home, d) -> dict:
    r = run(home, "plan", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


def test_the_plan_only_reads_and_a_private_only_quota_silences_its_warning(echo):
    cluster, home, d, dep = echo
    before = settled(cluster)
    doc = plan(home, d)
    assert objects(cluster) == before  # every resourceVersion kept, nothing new
    pinned = kube.cluster_of(cluster.admin_context)
    assert {k: doc[k] for k in ("context", "namespace", "ship_mode", *pinned)} == {
        "context": cluster.admin_context,
        "namespace": NS,
        "ship_mode": "configmap",
        **pinned,
    }
    assert (doc["instance_type"], doc["price_per_hour"]) == (None, "unknown")
    assert doc["idle_tail"] == {"to_zero_copies_s": 1200, "to_zero_instances_s": None}
    assert [(r["kind"], r["name"], r["action"]) for r in doc["resources"]] == [
        ("configmap", f"gpubox-{dep}-code", "create"),
        ("rayservice", f"gpubox-{dep}", "create"),
        ("bundle", f"gpubox-{dep}-code", "none"),
    ]
    warned = {w["code"]: w["message"] for w in doc["warnings"]}
    assert {"eks-idle", "eks-one-worker", "eks-in-cluster-callers", "no-private-quota"} <= warned.keys()
    assert "quota-unreadable" not in warned
    # the same plan again, and the approval's own re-render, hash the same
    assert plan(home, d)["plan_hash"] == doc["plan_hash"]
    fresh = targets.rerender({"deployment": dep, "command": "deploy", "plan": doc})
    assert fresh["plan_hash"] == doc["plan_hash"]
    card, _recap = card_view.card_lines(fresh, None)  # what gpubox approve shows: the where line names the server
    assert any(pinned["cluster_server"] in line and NS in line for line in card), card
    text = run(home, "plan", "--dir", str(d))
    assert (
        text.exit_code == 0
        and "warning eks-in-cluster-callers: Any pod in the cluster can reach the Ray head" in text.stdout
    )
    assert objects(cluster) == before
    # the warning's own YAML, applied as an admin would, is the private-only quota the next plan reads
    quota = yaml.safe_load(warned["no-private-quota"].split("can add this one: ", 1)[1])
    kh.kubectl(cluster, "create", "--filename=-", namespace=NS, input=json.dumps(quota).encode())
    after = plan(home, d)
    assert "no-private-quota" not in {w["code"] for w in after["warnings"]}
    assert after["plan_hash"] == doc["plan_hash"]  # warnings aren't hashed


def test_a_context_on_another_cluster_entry_stops_at_the_ledger_check(echo, tmp_path, monkeypatch):
    """Ruling 25: while the ledger has live objects under the k3d cluster entry, a plan whose context now names another
    entry (the same server) is refused identity-mismatch, before any other read."""
    cluster, home, d, dep = echo
    fields = kube.cluster_of(cluster.admin_context)
    ledger = Ledger(state.ledger_path(dep))
    ledger.append(
        "header",
        deployment=dep,
        target="eks",
        context=cluster.admin_context,
        namespace=NS,
        plan_hash="0" * 64,
        command="deploy",
        **fields,
    )
    ledger.append("intent", resource_kind="configmap", name=f"gpubox-{dep}-code")
    plan(home, d)  # the same entry: the ledger agrees

    def renamed(doc: dict) -> None:
        doc["clusters"][0]["name"] = "k3d-renamed"
        for c in doc["contexts"]:
            c["context"]["cluster"] = "k3d-renamed"

    monkeypatch.setenv("KUBECONFIG", kubeconfig_copy(cluster, tmp_path / "moved-kubeconfig", renamed))
    r = run(home, "plan", "--dir", str(d), "--json")
    assert r.exit_code == 10, r.stdout
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "identity-mismatch" and err["fix"] == (
        f"`gpubox down -d {dep}` first; it still has objects in {NS} on {fields['cluster_arn']}"
    )


def test_the_plan_needs_the_persons_own_rights_and_warns_when_it_cant_read_quotas(echo, tmp_path, monkeypatch):
    """The plan's rights check on a real identity: the namespace's `default` ServiceAccount (the admin's kubeconfig
    impersonating it). With no rights it is access-missing, naming the verb, resource and namespace; with exactly the
    rights the check names (a Role the harness binds in gpubox-test), the plan passes, and since that identity can't
    list ResourceQuotas, it warns quota-unreadable."""
    cluster, home, d, _dep = echo
    sa = f"system:serviceaccount:{NS}:default"

    def as_default(doc: dict) -> None:
        for u in doc["users"]:
            u["user"]["as"] = sa

    monkeypatch.setenv("KUBECONFIG", kubeconfig_copy(cluster, tmp_path / "as-default", as_default))
    r = run(home, "plan", "--dir", str(d), "--json")
    assert r.exit_code == 10, r.stdout
    err = json.loads(r.stdout)["error"]
    assert (err["code"], err["fix"]) == ("access-missing", "ask your cluster admin for it")
    assert err["cause"].endswith(f"lacks get on rayservices.ray.io in {NS}")
    rules = kh.rules_of(preflight.RIGHTS)  # the one list (test_k3d_rights runs the whole flow with it)
    rbac = "rbac.authorization.k8s.io"
    items = [
        {
            "apiVersion": f"{rbac}/v1",
            "kind": "Role",
            "metadata": {"name": "plan-rights", "namespace": NS},
            "rules": rules,
        },
        {
            "apiVersion": f"{rbac}/v1",
            "kind": "RoleBinding",
            "metadata": {"name": "plan-rights", "namespace": NS},
            "subjects": [{"kind": "ServiceAccount", "name": "default", "namespace": NS}],
            "roleRef": {"apiGroup": rbac, "kind": "Role", "name": "plan-rights"},
        },
    ]
    kh.kubectl(
        cluster,
        "create",
        "--filename=-",
        namespace=NS,
        input=json.dumps({"apiVersion": "v1", "kind": "List", "items": items}).encode(),
    )
    end = time.monotonic() + 30  # the API server's RBAC cache takes the binding within seconds
    while (r := run(home, "plan", "--dir", str(d), "--json")).exit_code and time.monotonic() < end:
        time.sleep(1)
    assert r.exit_code == 0, r.stdout
    codes = {w["code"] for w in json.loads(r.stdout)["warnings"]}
    assert "quota-unreadable" in codes and "no-private-quota" not in codes


def test_eks_nodes_on_a_ray_app_is_refused_before_the_cluster_reads(echo):
    """[eks] nodes is one SGLang video job over nodes: a Ray app's plan with it stops at eks-nodes-sglang-only."""
    cluster, home, d, _dep = echo
    before = settled(cluster)
    toml = d / "gpubox.toml"
    toml.write_text(toml.read_text().replace("[eks]\n", "[eks]\nnodes = 2\n"))
    r = run(home, "plan", "--dir", str(d), "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code != 0 and err["code"] == "eks-nodes-sglang-only" and "remove nodes" in err["fix"], r.stdout
    assert objects(cluster) == before

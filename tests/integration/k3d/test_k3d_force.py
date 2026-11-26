"""Ruling 38 on a live RayService (M4b plan Task 2, Step 6): KubeRay's finalizer Update writes only the
`scaleStrategy: {}` gpubox renders, so a forced re-apply of the unchanged manifest changes no generation; an idle flip
applies forced and in place, the ledger's generation following each; and an edit made outside gpubox is refused
`foreign-edit` by the next idle plan, which then writes nothing."""

from __future__ import annotations

import json

import pytest
import yaml

from gpubox import consent, state
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.eks import rayservice
from gpubox.targets.eks.kube import Kube
from tests.harness import kube_harness as kh
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import NS, deploy, full_plan, get
from tests.integration.k3d.test_k3d_down import operator_replicas, wait_operator
from tests.integration.k3d.test_k3d_idle import approved, filed, landed, raycluster

pytestmark = pytest.mark.network


def generation(dep: str) -> int:
    return Ledger(state.ledger_path(dep)).replay().settings[rayservice.GENERATION]["generation"]


def live(cluster, dep: str) -> dict:
    return get(cluster, "rayservice", f"gpubox-{dep}")


def test_an_unchanged_reapply_succeeds(echo, approve_plan):
    cluster, _home, d, dep = echo
    doc = full_plan(d)
    deploy(doc, approve_plan)
    before = live(cluster, dep)["metadata"]["generation"]
    assert generation(dep) == before
    (rs,) = [r["request"] for r in doc["requests"] if r["kind"] == "rayservice"]
    Kube(cluster.admin_context, NS).apply([rs])  # the product's apply, forced: kubectl exits 0
    assert live(cluster, dep)["metadata"]["generation"] == before  # the finalizer's Update changed no spec


def test_an_idle_flip_applies_forced(echo, approve_plan):
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    rc = raycluster(cluster)["metadata"]
    seen = [generation(dep)]
    for verb in ("off", "on"):
        approved(filed(home, d, dep, verb))
        now = live(cluster, dep)["metadata"]["generation"]
        assert generation(dep) == now and now > seen[-1], (verb, now, seen)
        seen.append(now)
        same = raycluster(cluster)["metadata"]
        assert (same["name"], same["uid"]) == (rc["name"], rc["uid"])  # in place: no pending cluster
    print("GENERATIONS", seen)


def test_an_idle_whose_reconcile_fails_leaves_the_next_one_free(echo, approve_plan, monkeypatch):
    """Review I2: with the KubeRay operator scaled to 0 (ruling 17's one exception, our own k3d cluster), `idle off`'s
    forced apply lands and its reconcile fails no-operator. What landed is on record already: plan.json holds the idle
    request and the ledger its generation. Once the operator is back, the next idle plans with no foreign-edit, and
    applies."""
    cluster, home, d, dep = echo
    deployed = full_plan(d)
    deploy(deployed, approve_plan)
    replicas = operator_replicas(cluster)
    monkeypatch.setattr(rayservice, "RECONCILE_S", 10)
    try:
        operator_replicas(cluster, 0)
        wait_operator(cluster, up=False)
        off = filed(home, d, dep, "off")
        with pytest.raises(GpuboxError) as e:
            approved(off)
        assert (e.value.cls, e.value.code) == ("preflight", "no-operator"), e.value
        assert generation(dep) == live(cluster, dep)["metadata"]["generation"]  # recorded before the reconcile
        landed(dep, off, deployed)
    finally:
        operator_replicas(cluster, replicas)
        wait_operator(cluster, up=True)
    monkeypatch.setattr(rayservice, "RECONCILE_S", 60)
    on = filed(home, d, dep, "on")  # no foreign-edit: the generation that landed was recorded
    approved(on)
    assert generation(dep) == live(cluster, dep)["metadata"]["generation"]
    landed(dep, on, deployed)


def test_a_foreign_edit_is_refused(echo, approve_plan):
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    rs = live(cluster, dep)
    doc = yaml.safe_load(rs["spec"]["serveConfigV2"])
    doc["applications"][0]["runtime_env"]["env_vars"]["EDITED"] = "by hand"
    patch = json.dumps({"spec": {"serveConfigV2": yaml.safe_dump(doc, sort_keys=False)}})
    kh.kubectl(cluster, "patch", f"rayservice/gpubox-{dep}", "--type=merge", f"--patch={patch}", namespace=NS)
    records = Ledger(state.ledger_path(dep)).records()
    r = run(home, "idle", "off", "--dir", str(d), "--json")
    err = json.loads(r.stdout.strip().splitlines()[-1])["error"]
    assert r.exit_code == 10 and (err["class"], err["code"]) == ("preflight", "foreign-edit"), r.stdout
    assert err["cause"].startswith(f"someone changed gpubox-{dep} outside gpubox")
    assert err["fix"] == "re-run gpubox deploy to take it back"
    assert [p for p in consent.list_pending() if p["deployment"] == dep and p["command"] == "idle"] == []
    assert Ledger(state.ledger_path(dep)).records() == records
    assert "EDITED" in live(cluster, dep)["spec"]["serveConfigV2"]  # left as it is

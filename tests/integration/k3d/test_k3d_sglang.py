"""The SGLang StatefulSet's apply checks and its first wait on the real API server (k3d, $0): sglang.check's refusals
(a same-named object this deployment didn't make, a live StatefulSet changed since the plan, a reused object gone,
a spec the server's dry run refuses) and its pass, then come_up's pods-scheduled wait on a node that isn't the
p4d.24xlarge its selector names, which names the scheduler's reason; status_of before the apply (not-deployed) and
with the pod pending (creating), and prove's not-the-plan on a hash that isn't the live one. The render is the unit tests'
(tests/unit/test_eks_sglang.py) in `gpubox-test`; no SGLang pod ever runs, so no SGLang image is pulled. On one node,
SGLang on Ray Serve's head and Ops (test_sglang_on_ray_serve_starts_its_head_and_ops_with_no_gpu)."""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.targets.eks import kube, render, sglang
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import get
from tests.integration.k3d.test_k3d_idle import until
from tests.unit.test_eks_sglang import BUCKET, CFG, DEP, REGION, manifests
from tests.unit.test_eks_sglang_serve import manifests as serve_manifests

pytestmark = pytest.mark.network
NS = kh.NAMESPACE


def code(fn) -> str:
    with pytest.raises(GpuboxError) as e:
        fn()
    return e.value.code


def test_the_checks_refuse_then_pass_and_a_gpu_pod_stays_unscheduled(k3d_ns, monkeypatch, tmp_path):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    kb = kube.Kube(cluster.admin_context, NS)
    assert CFG.eks is not None
    cfg = dataclasses.replace(CFG, eks=dataclasses.replace(CFG.eks, context=kb.context, namespace=NS))
    m = manifests(cfg)
    keys = [(x["kind"].lower(), x["metadata"]["name"]) for x in m]
    assert sglang.status_of(kb, DEP) == ("not-deployed", None, [])
    kh._admin(
        cluster,
        "apply",
        f"--namespace={NS}",
        "--filename=-",
        input=json.dumps({"kind": "List", "apiVersion": "v1", "items": m}).encode(),
    )
    live = {k: kb.get(*k) for k in keys}
    plan = {"deployment": DEP, "namespace": NS, "context": kb.context, **kube.cluster_of(kb.context)}
    led = Ledger(tmp_path / "ledger.ndjson")
    led.append(
        "header", deployment=DEP, target="eks", plan_hash="0" * 64, **{k: plan[k] for k in plan if k != "deployment"}
    )
    assert code(lambda: sglang.check(kb, plan, sglang.requests_for(m, live), live, led.replay())) == "foreign-object"
    for kind, name in keys:  # a killed apply's intents: the labelled objects are adopted
        led.append("intent", resource_kind=kind, name=name)
    st = led.replay()
    assert code(lambda: sglang.check(kb, plan, sglang.requests_for(m, {}), live, st)) == "plan-changed"
    reqs = sglang.requests_for(m, live)
    assert reqs[0]["action"] == "none", reqs  # the code ConfigMap at the live bundle: reused
    assert code(lambda: sglang.check(kb, plan, reqs, {**live, keys[0]: None}, st)) == "plan-changed"
    upd = copy.deepcopy(reqs)
    upd[-1]["action"] = "update"  # a changed spec: the server's dry run decides
    bad = copy.deepcopy(upd)
    bad[-1]["request"]["spec"]["replicas"] = -1
    assert code(lambda: sglang.check(kb, plan, bad, live, st)) == "dry-run-refused"
    assert sglang.check(kb, plan, upd, live, st) is True

    phases = Phases(Emitter(DEP, path=tmp_path / "events.ndjson", json_out=False, echo=False))
    with pytest.raises(GpuboxError) as e:
        sglang.come_up(kb, {**plan, "requests": reqs}, phases.run, schedule_s=30)
    assert e.value.code == "unschedulable" and "node affinity/selector" in e.value.cause, e.value  # p4d.24xlarge's
    said, d, found = sglang.status_of(kb, DEP)  # the live StatefulSet, its pod pending: creating, not failed
    assert d is not None and (said, d["metadata"]["name"], bool(found)) == (
        "creating",
        render.rayservice_name(DEP),
        True,
    )
    other = copy.deepcopy(reqs)  # a plan whose StatefulSet hash isn't the live one's: ruling 10's proof refuses
    other[-1]["request"]["metadata"]["annotations"]["gpubox/spec-sha256"] = "0" * 64
    with pytest.raises(GpuboxError) as e:
        sglang.prove(kb, {**plan, "command": "deploy", "requests": other})
    assert e.value.code == "not-the-plan" and "spec-sha256" in e.value.cause, e.value


def test_sglang_on_ray_serve_starts_its_head_and_ops_with_no_gpu(k3d_ns):
    """[eks] nodes = 1's RayService (research 2026-11-13) on the real KubeRay operator and Ray: the head becomes ready
    with the autoscaler parsing both custom resources (their quoting: trap 1), the controller imports gpubox's Serve
    app from the code ConfigMap, and Ops runs on the head's own resource and answers ping there, its env read in
    __init__ (trap 3); Engine waits for a GPU worker no k3d node has, so the worker pod stays unscheduled and the
    sglang image is never pulled."""
    cluster, _run = k3d_ns
    kb = kube.Kube(cluster.admin_context, NS)
    assert CFG.eks is not None
    cfg = dataclasses.replace(CFG, eks=dataclasses.replace(CFG.eks, context=kb.context, namespace=NS))
    m = serve_manifests(cfg)
    render.lint(m, DEP, NS, None, (BUCKET, REGION))
    items = json.dumps({"kind": "List", "apiVersion": "v1", "items": m}).encode()
    kh._admin(cluster, "apply", f"--namespace={NS}", "--filename=-", input=items)

    def ping() -> tuple[str, dict]:
        heads = get(cluster, "pod", f"--selector=gpubox/deployment={DEP},ray.io/node-type=head")["items"]
        up = [p for p in heads if p["status"].get("phase") == "Running"]
        if not up:
            return "", {}
        name = up[0]["metadata"]["name"]
        r = kh.kubectl(
            cluster,
            "exec",
            name,
            "--container=ray-head",
            "--",
            "curl",
            "-s",
            "--max-time",
            "5",
            "-d",
            '{"op": "ping"}',
            "http://localhost:8000/",
            namespace=NS,
            check=False,
        )
        try:
            return name, json.loads(r.stdout)
        except ValueError:
            return name, {}

    (head, said), took = until(ping, lambda got: got[1].get("ok") is True, 900)
    assert said == {"ok": True, "output": "video"}, said
    pod = get(cluster, "pod", head)
    restarts = {c["name"]: c.get("restartCount", 0) for c in pod["status"]["containerStatuses"]}
    assert restarts.get("autoscaler") == 0, restarts  # plain JSON there crash-loops it on JSONDecodeError
    log = kh.kubectl(cluster, "logs", head, "--container=autoscaler", "--tail=2000", namespace=NS).stdout
    assert b"JSONDecodeError" not in log
    workers = get(cluster, "pod", f"--selector=gpubox/deployment={DEP},ray.io/node-type=worker")["items"]
    assert all(p["status"].get("phase") == "Pending" for p in workers), [p["status"].get("phase") for p in workers]
    print("K3D-SGLANG-SERVE", json.dumps({"ops_ping_after_s": took, "workers_pending": len(workers)}))


def test_a_call_to_a_deployment_whose_object_is_gone_is_not_deployed(k3d_ns, gpubox_home, monkeypatch):
    """invoke.eks.ready on the real API server: the ledger says gpubox made the SGLang StatefulSet, or (wake = start)
    the RayService, and the cluster has neither, so a call is refused not-deployed before any port-forward."""
    from gpubox import state
    from gpubox.invoke import eks

    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    kb = kube.Kube(cluster.admin_context, NS)
    for dep, kind in (("sgl-gone-a1b2c3", sglang.KIND), ("ray-gone-a1b2c3", None)):
        state.put_deployment(dep, {"target": "eks", "state": "serving"})
        led = Ledger(state.ledger_path(dep))
        pinned = kube.cluster_of(kb.context)
        led.append(
            "header", deployment=dep, target="eks", plan_hash="0" * 64, context=kb.context, namespace=NS, **pinned
        )
        if kind:
            led.append("intent", resource_kind=kind, name=render.rayservice_name(dep))
        with pytest.raises(GpuboxError) as e:
            eks.ready(dep)
        assert e.value.code == "not-deployed" and render.rayservice_name(dep) in e.value.cause, e.value

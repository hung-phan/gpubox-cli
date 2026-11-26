"""`gpubox status` of an EKS deployment (M4 plan Task 6; M4b ruling 29): the apply lock, then the RayService, its pods
and its active RayCluster's worker counts, read under the ledger's context and pinned to its cluster. No token, and no
AWS call but a HyperPod deployment's two read-only node reads (M4c); it writes only what SageMaker's status writes:
the index and a `state` event (sagemaker.status.persist)."""

from __future__ import annotations

import contextlib

from gpubox import consent, state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.events import read_events
from gpubox.ledger import Ledger
from gpubox.targets.eks import hyperpod, render, sglang
from gpubox.targets.eks.kube import Kube, pin
from gpubox.targets.eks.rayservice import pod_failure, ready, serve_state
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.sagemaker.status import persist, recorded


def failure(rs: dict, pods: list[dict], names: list[str], *, serving: bool = False) -> GpuboxError | None:
    """What stopped the deployment for good (apply's own tests, so status and deploy agree), or None. `serving` (a
    worker up): a failed health check is a replica Serve replaces while the others serve, not a failure."""
    try:
        serve_state(rs, names, health_restarts_ok=serving)
    except GpuboxError as e:
        return e
    return pod_failure(pods)


def counts(rc_status: dict | None, nodes: int = 1) -> tuple[int, int] | None:
    """(desired, ready) workers from a RayCluster's status (pure; ruling 29): both are omitempty, so a missing count is
    0; None when the status has no `state` yet (KubeRay hasn't reconciled it). A copy spanning `nodes` workers
    (RayServiceView.copy_nodes) shows one of them ready: only the node with its Serve replica runs a proxy, which
    KubeRay's readiness probe reads; so a ready worker stands for its copy's `nodes`, at most `desired`."""
    st = rc_status or {}
    if "state" not in st:
        return None
    desired, ready = st.get("desiredWorkerReplicas", 0), st.get("readyWorkerReplicas", 0)
    return desired, ready if nodes == 1 else min(desired, ready * nodes)


def state_of(
    rs: dict | None, pods: list[dict], names: list[str], *, busy: str | None, counts: tuple[int, int] | None
) -> str:
    """Pure. An apply that holds the lock decides first (`busy`); then no RayService, a failure, Ready and every named
    Serve application RUNNING (as deploy waits), else still creating. Serving, the workers decide (ruling 29): none
    desired is scaled-to-zero (the RayService stays Ready at zero: the head's proxy serves), none ready, or a cluster
    not reconciled yet, is waking; one ready serves (status's workers say how many: invoke sends then too), and
    Serve's UNHEALTHY app while one replica restarts is serving, not failed (spike 2026-11-10: 39 of 40 served)."""
    if busy:
        return busy
    if rs is None:
        return "not-deployed"
    up = bool(counts and counts[1])
    if failure(rs, pods, names, serving=up):
        return "failed"
    if serve_state(rs, names, health_restarts_ok=up) not in {"running", "replacing"} or not ready(rs):
        return "creating"
    if counts is None:
        return "waking"
    return "scaled-to-zero" if counts[0] == 0 else "serving" if up else "waking"


def active_cluster(kube: Kube, rs: dict | None) -> dict | None:
    """The RayService's active RayCluster, or None (needs get on rayclusters.ray.io: preflight.RIGHTS)."""
    name = (((rs or {}).get("status") or {}).get("activeServiceStatus") or {}).get("rayClusterName")
    return kube.get("raycluster", name) if name else None


def hyperpod_part(header: dict, rs: dict | None, profile: str | None = None) -> dict | None:
    """A HyperPod deployment's `hyperpod` entry: the live worker's instance type's group and nodes; None, with no AWS
    call, on plain EKS, with no RayService, or when its worker names no instance type."""
    arn, itype = header.get("hyperpod_arn"), RayServiceView(rs).worker_type if rs else None
    return hyperpod.health(arn, itype, profile) if arn and itype else None


def busy_of(dep: str) -> str | None:
    """`deploying` while a deploy holds the lock, else `updating` (a down); None when no apply runs."""
    if not consent.ApplyLock.held(dep):
        return None
    plans = [e for e in read_events(state.events_path(dep)) if e["phase"] == "plan" and e["status"] == "started"]
    return "deploying" if plans and plans[-1]["detail"].get("command") == "deploy" else "updating"


def status(dep: str, profile: str | None = None) -> dict:
    """The index's state with no cluster call for a stopped or deleted deployment, and while an apply holds the lock
    (it writes the index and the state events itself, so no mid-apply `failed` is kept); else read live, then
    persisted. The lock is probed again after the reads, right before the writes."""
    indexed = (state.get_deployment(dep) or {}).get("state", "initialized")
    doc = {"v": 1, "deployment": dep, "target": TargetName.EKS, "state": indexed}
    st = Ledger(state.ledger_path(dep)).replay()
    header = st.header
    if indexed in {"deleted", "stopped"} or header is None:
        return doc
    if busy := busy_of(dep):
        return {**doc, "state": busy}
    kube = Kube(header["context"], header["namespace"])
    pin(kube.context, header)
    if sglang.deployed(st):  # EKS step 1: the StatefulSet's pods
        live, d, pods = sglang.status_of(kube, dep)
        doc: dict = {**doc, "context": kube.context, "namespace": kube.namespace, "state": busy_of(dep) or live}
        if (n := sglang.workers(d)) is not None:
            doc["workers"] = {"ready": n[1], "desired": n[0]}
        if live == "failed" and (e := pod_failure(pods) or sglang.restarted(pods, render.nodes_of(d or {}))):
            # the node's own conditions too: this line is the whole record a person gets, and the pod's status
            # cannot show that its node's network is down (sglang.with_node_health, 2026-11-17)
            e = sglang.with_node_health(e, pods, sglang.node_health(kube), kube.context)
            doc["fix"] = f"{e.cause}; {e.fix}"
        if busy_of(dep) is None:
            doc["state"] = recorded(indexed, doc["state"])
            persist(dep, doc, indexed)
        return doc
    rs = kube.get("rayservice", render.rayservice_name(dep))
    pods = kube.items("pods", f"gpubox/deployment={dep}")
    names = render.app_names([rs]) if rs else []
    workers = counts((active_cluster(kube, rs) or {}).get("status"), RayServiceView(rs).copy_nodes if rs else 1)
    doc = {**doc, "context": kube.context, "namespace": kube.namespace}
    busy = busy_of(dep)  # probed again, right before the writes
    doc["state"] = state_of(rs, pods, names, busy=busy, counts=workers)
    if rs and workers:
        doc["workers"] = {"ready": workers[1], "desired": workers[0]}
    if (hp := hyperpod_part(hyperpod.header_of(st), rs, profile)) is not None:  # --profile, else [aws] profile
        doc["hyperpod"] = hp
        with contextlib.suppress(GpuboxError):  # the Inference Add-on beside it (M4d), read-only; a failed read: none
            doc["inference_addon"] = hyperpod.inference_addon(kube.context)
    if rs and (e := failure(rs, pods, names, serving=bool(workers and workers[1]))) and doc["state"] == "failed":
        doc["fix"] = f"{e.cause}; {e.fix}"
    if busy is None:
        doc["state"] = recorded(indexed, doc["state"])
        persist(dep, doc, indexed)
    return doc

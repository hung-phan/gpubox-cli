"""The namespace a deploy or a training run needs on a cluster gpubox made (trial 16; human 2026-11-15, option 1: gpubox
acts as the admin there): the plan lists `create namespace <ns>` as a request (hashed, on the card) when the namespace
isn't there, and the approved apply makes it, labelled as gpubox's. A gpubox down never deletes it (others share it);
`gpubox cluster delete` takes it with the cluster. On any other cluster a missing namespace stays a refusal
(preflight.namespace_missing)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.targets.eks import preflight

if TYPE_CHECKING:
    from gpubox.targets.eks.kube import Kube

KIND, API = "namespace", "kubectl:create"  # not kubectl:apply: the workloads' apply leaves it to make()
LABELS = {"app.kubernetes.io/managed-by": "gpubox"}


def manifest(name: str) -> dict:
    return {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": name, "labels": dict(LABELS)}}


def plan(kube: Kube, made: bool) -> tuple[list[dict], list[dict]]:
    """The plan's request to make the namespace and the card's line for it, when `made` (a cluster gpubox made) lacks
    it (one read; nothing when it is there, or the person's kube identity may not read namespaces, as
    preflight.namespace_missing)."""
    if not made or preflight.namespace_missing(kube) is None:
        return [], []
    ns = kube.namespace
    req = {"kind": KIND, "name": ns, "action": "create", "api": API, "request": manifest(ns)}
    return [req], [
        {
            "code": "namespace-create",
            "message": f"the namespace {ns} isn't on this cluster, which gpubox made: the apply makes it, labelled "
            "app.kubernetes.io/managed-by=gpubox; gpubox down leaves it (others may use it), and gpubox cluster "
            "delete takes it with the cluster",
        }
    ]


def planned(plan: dict) -> dict | None:
    """The plan's namespace request (pure), or None."""
    return next((r for r in plan.get("requests") or [] if r.get("api") == API), None)


def lint(plan: dict) -> None:
    """The request is exactly the plan's namespace, as manifest() makes it (pure): plan.json is a trust boundary."""
    if (r := planned(plan)) is not None and (
        r.get("kind") != KIND
        or r.get("action") != "create"
        or r.get("name") != plan.get("namespace")
        or r.get("request") != manifest(str(plan.get("namespace")))
    ):
        raise GpuboxError(
            "preflight", "lint", "the plan's namespace request isn't its own namespace's create", "plan again"
        )


def make(kube: Kube, plan: dict) -> bool:
    """The approved apply's create of the plan's namespace, before any pod; False when the plan has none or the
    namespace is there already (made since the plan, or by a resumed apply)."""
    lint(plan)
    if (r := planned(plan)) is None or kube.get("namespace", r["name"]) is not None:
        return False
    try:
        kube.run("create", "--filename=-", input=json.dumps(r["request"]).encode())
    except GpuboxError:
        if kube.get("namespace", r["name"]) is None:  # AlreadyExists, from a race with another create, is no failure
            raise
    return True

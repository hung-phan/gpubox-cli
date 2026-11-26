"""The approved EKS idle (M4b ruling 27): one forced apply of the RayService whose scaled Serve deployments idle as the
plan says; only serveConfigV2 changes, so KubeRay applies it in place. stop and start are the workload's
(RayServiceWorkload, SglangWorkload)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox import state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.targets.eks import rayservice, workload
from gpubox.targets.eks.kube import pin
from gpubox.targets.eks.plan_view import EksPlan, Kind

if TYPE_CHECKING:
    from gpubox.targets.eks.kube import Kube


def idle(plan: dict, emit, *, kube: Kube) -> dict:
    """The flow's `idle` phase, after consent (KubeConsent.approved): apply-check's refusals (foreign objects, the live
    identity the plan read, the dry run split by kind), the RayService's forced apply, then at once what landed: its
    generation (ruling 38), the ledger's plan record with the idle, and plan.json, the last applied RayService
    request the next idle reads. So a reconcile that fails, or a run killed during it, leaves the next idle free (no
    false foreign-edit). Then the reconcile, and the generation again. The object already has KubeRay's finalizer and
    check proved it at the plan's identity, so no Update of KubeRay's moves the generation recorded here."""
    dep = plan["deployment"]
    applied = EksPlan(plan).applied
    reqs, rs = applied.requests, applied.request(Kind.RAYSERVICE)
    ledger, phases = Ledger(state.ledger_path(dep)), Phases(emit)
    with phases.run("idle"):
        live = {(r["kind"], r["name"]): kube.get(r["kind"], r["name"]) for r in reqs}
        rayservice.check(kube, plan, reqs, live, ledger.replay(), phases)
        pin(plan["context"], plan)
        kube.apply([rs["request"]])
        if (landed := kube.get("rayservice", rs["name"])) is None:
            raise GpuboxError(
                "preflight",
                "apply-unseen",
                f"rayservice {rs['name']} isn't there right after its apply",
                f"gpubox down -d {dep}, then deploy it again",
            )
        rayservice.record_generation(ledger, landed)
        workload.record(ledger, plan)
        state.atomic_write_json(state.plan_path(dep), plan)
        rayservice.record_generation(ledger, rayservice.reconcile(kube, plan, rs["name"]))
    return {"command": "idle", "deployment": dep, "target": TargetName.EKS, "idle": plan["idle"]}

"""Which EKS workload a deploy plan applies, or a deployment runs: SGLang's StatefulSet or a KubeRay RayService."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox.targets.eks import sglang
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.rayservice import RayServiceWorkload
from gpubox.targets.eks.sglang import SglangWorkload

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.ledger import LedgerState
    from gpubox.targets.eks.workload import Workload

WORKLOADS: dict[Kind, Callable[[dict], Workload]] = {  # a deploy plan's first kind here picks its workload
    Kind.STATEFULSET: SglangWorkload,
    Kind.RAYSERVICE: RayServiceWorkload,
}


def workload_for(plan: dict) -> Workload:
    """The workload a deploy plan applies: SGLang's for a StatefulSet request, else the RayService's."""
    view = EksPlan(plan)
    return next((w for kind, w in WORKLOADS.items() if view.find(kind)), RayServiceWorkload)(plan)


def workload_of(st: LedgerState) -> type[SglangWorkload | RayServiceWorkload]:
    """The deployed workload's class, from the ledger alone (sglang.deployed: it made a StatefulSet)."""
    return SglangWorkload if sglang.deployed(st) else RayServiceWorkload

"""What a deployment of each target offers the person: the commands that read or change it, whether it has a
playground and container logs, and how it bills. gpubox ui's pages and `gpubox ui`'s playground links read it, so
none of them names a target. A target this build lacks offers nothing."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from enum import Enum

from gpubox.config import TargetName


class CostBasis(str, Enum):
    """What a cost so far counts: "upper-bound" (each endpoint's time at its most instances, like down's receipt) or
    "own-parts" (a cluster's own parts at the plan's $/h; the nodes its pools launch bill on top)."""

    UPPER_BOUND = "upper-bound"
    OWN_PARTS = "own-parts"


@dataclass(frozen=True)
class Cost:
    """A live deployment's cost so far, as its target counts it (gpubox ui's status route)."""

    usd: float | None
    endpoint_hours: float | None = None
    basis: CostBasis = CostBasis.UPPER_BOUND


@dataclass(frozen=True)
class Offers:
    """`commands`: terminal commands with the deployment's ID at {dep}; each one but status and logs files a plan. `billing`:
    "instances" (a rate times the instances running), "token" (Bedrock: per token) or "run" (a training job's, over once
    it ends). `estimate`: its rate is an estimate (an EKS run's nodes are the cluster's: EC2's rate x [train] nodes).
    `cost_so_far`: "module:function" that counts a live deployment's Cost from its ID and status doc, imported on first
    use (boto3); None: no cost so far (a training job's is in its status lines, Bedrock's tokens only down reads, and an
    EKS deployment's nodes are the cluster's)."""

    commands: tuple[str, ...] = ()
    playground: bool = False
    logs: bool = False
    billing: str = "instances"
    estimate: bool = False
    cost_so_far: str | None = None

    def cost(self, dep: str, doc: dict) -> Cost | None:
        if self.cost_so_far is None:
            return None
        module, fn = self.cost_so_far.split(":")
        return getattr(importlib.import_module(module), fn)(dep, doc)


def _cmds(*verbs: str) -> tuple[str, ...]:
    return tuple(f"gpubox {v} -d {{dep}}" for v in verbs)


SERVING = Offers(_cmds("status", "logs --since 1h", "stop", "start", "down"), playground=True, logs=True)
RUN = Offers(_cmds("status", "logs --since 1h", "stop", "down"), logs=True, billing="run")  # a run takes no start
OFFERS: dict[str, Offers] = {
    TargetName.SAGEMAKER: replace(SERVING, cost_so_far="gpubox.targets.sagemaker.receipt:so_far"),
    TargetName.SAGEMAKER_TRAINING: RUN,
    TargetName.BEDROCK: Offers(_cmds("status", "down"), playground=True, billing="token"),  # no logs, stop or start
    TargetName.EKS: SERVING,
    TargetName.EKS_TRAINING: replace(RUN, estimate=True),
    # a cluster: status and its own delete; stop, start and logs are refused for it (cli.base.NOT_FOR_HYPERPOD)
    TargetName.CLUSTER: Offers(
        (*_cmds("status"), "gpubox cluster delete -d {dep}"), cost_so_far="gpubox.targets.cluster.target:so_far"
    ),
}
NOTHING = Offers()


def of(target: object) -> Offers:
    """The offers of `target`: an index value may be anything (it is a file the person can edit)."""
    return OFFERS.get(target, NOTHING) if isinstance(target, str) else NOTHING

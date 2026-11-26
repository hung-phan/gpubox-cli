"""What gpubox approve prints once an EKS apply is done (base.ResultView), for a RayService or SGLang deployment and
a training run (whose down is the EKS down)."""

from __future__ import annotations

import json

from gpubox import bench, state
from gpubox.targets.eks import efa_pool
from gpubox.targets.eks.card import IDLE, idle_card
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.sglang import RUNS
from gpubox.targets.training_view import training_lines


class EksView:
    def lines(self, result: dict) -> list[str]:
        dep, command = result["deployment"], result["command"]
        if (trained := training_lines(result)) is not None:
            return trained
        if command == "benchmark":
            return bench.run_lines(result)
        if command == "deploy":  # reached by a port-forward; idle as approved (M4b)
            return [
                (
                    f"{dep} serves in {result['namespace']} on {result['context']} ({self.idle_words(dep, result['idle'])}; "
                    f"other pods in the cluster can call it). Try: gpubox invoke -d {dep} --data '<json>'; gpubox down "
                    "removes it."
                )
            ]
        if command == "idle":
            return [f"{dep}: idle {result['idle']} done; {self.idle_words(dep, result['idle'])}."]
        if command == "stop":
            return self._stop(result)
        if command == "start":
            return [
                (
                    f"{dep}: start done; it serves ({self.idle_words(dep, result['idle'])}). Try: gpubox invoke -d {dep} "
                    "--data '<json>'."
                )
            ]
        return self._down(result)

    @staticmethod
    def idle_words(dep: str, idle: str) -> str:
        """The EKS idle words for what was applied: an SGLang StatefulSet's (no Ray, no idle), the last applied plan's
        RayService (its own floors, F1), else the defaults' words (no plan.json, or one without a RayService)."""
        try:
            plan = json.loads(state.plan_path(dep).read_text())
            if EksPlan(plan).find(Kind.STATEFULSET):
                return RUNS
            rs = EksPlan(plan).request(Kind.RAYSERVICE)["request"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
            return IDLE[idle]["message"]
        return idle_card(idle, rs)["message"]

    @staticmethod
    def _stop(result: dict) -> list[str]:
        left = [f"warning {w['code']}: {w['message']}" for w in result.get("warnings", [])]  # a stranger it left
        what = (
            "gpubox's own RayService is gone, but one of its name that gpubox didn't make is still there"
            if left
            else "the SGLang pod is gone (replicas 0; the node pool may then release its node). gpubox start brings "
            "it back, a cold start of minutes"
            if result["deleted"] and result.get("engine") == "sglang"
            else "the head and every worker are gone (the node pool may then release their nodes); the code "
            "ConfigMap stays. gpubox start brings it back, a cold start of minutes"
            if result["deleted"]
            else "it was stopped already. gpubox start brings it back, a cold start of minutes"
        )
        return [f"{result['deployment']}: stop done; {what}.", *left]

    @staticmethod
    def _down(result: dict) -> list[str]:
        """down's result line. The nodes are the cluster's, gpubox-made or not, so there is no price to give -- except
        above one node, where the deployment had a node group of its own (efa_pool) whose nodes billed by the hour for
        exactly as long as it was deployed, and saying they billed with the cluster would be wrong."""
        rec = result["receipt"]
        left = [f"left: {x['kind']} {x['name']}" for x in rec["leftovers"]]
        whose = (
            "its own node group's nodes, which billed by the hour while it was deployed and are gone now"
            if any(isinstance(x, dict) and x.get("kind") == efa_pool.NODEGROUP for x in rec["deleted"])
            else "the cluster's nodes, which bill with the cluster"
        )
        return [
            (
                f"{result['deployment']} is down: {len(rec['deleted'])} removed, {len(left)} left. "
                f"Cost: unknown (its pods ran on {whose})."
            ),
            *left,
            *[f"warning {w['code']}: {w['message']}" for w in rec.get("warnings", [])],
        ]

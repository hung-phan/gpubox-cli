"""Which catalog row an EKS worker's node is (M4b ruling 34, pure): read from the `[eks] node_selector` labels that
name a node's type or its GPU. The row is for hardware only (GPUs, vCPUs, memory), never for price: on EKS the node
is the cluster's, and Karpenter picks it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox import instances

if TYPE_CHECKING:
    from gpubox.instances import Instance

INSTANCE_LABEL = "node.kubernetes.io/instance-type"
GPU_LABELS = ("eks.amazonaws.com/instance-gpu-name", "karpenter.k8s.aws/instance-gpu-name")


def row_for(node_selector: dict[str, str]) -> Instance | None:
    """The `ml.<ec2 type>` row for an instance-type label (HyperPod's nodes carry the `ml.` name itself); else, for a GPU-name label, the smallest row (fewest GPUs,
    then fewest vCPUs) whose GPU model is that name, ignoring case; else None."""
    rows = instances.load()
    if (ec2 := node_selector.get(INSTANCE_LABEL)) is not None:
        return rows.get(ec2 if ec2.startswith("ml.") else f"ml.{ec2}")
    name = next((node_selector[k] for k in GPU_LABELS if k in node_selector), None)
    if name is None:
        return None
    named = [r for r in rows.values() if r.gpu and str(r.gpu["model"]).lower() == name.lower()]
    return min(named, key=lambda r: (r.gpu["count"] if r.gpu else 0, r.vcpu)) if named else None


def cpu_amd64(itype: str) -> tuple[int, int] | None:
    """(vCPUs, GiB) of an amd64 CPU type: its hosting row, else its training row (ml.t3.* is one); None otherwise."""
    if (row := instances.load().get(itype)) is not None:
        return (row.vcpu, row.memory_gib) if row.gpu is None and row.arch == "amd64" else None
    t = instances.training().get(itype)
    return (t["vcpu"], t["memory_gib"]) if t and t["gpu"] is None and t["arch"] == "amd64" else None

"""The recorded HyperPod API shapes (tests/fixtures/hyperpod), shared by test_eks_hyperpod and test_doctor so neither
test module imports the other (M4c review M14)."""

import json
import re
from pathlib import Path

from gpubox.targets.eks import hyperpod

DATA = Path(__file__).parents[1] / "fixtures" / "hyperpod"
EKS = "arn:aws:eks:us-east-1:123456789012:cluster/team-eks"
# A real run's cluster, as the scrubbed shapes name it: the deployment test-<run>-<hex6> becomes this one fixed ID, so
# every ARN and name of it (the HyperPod cluster's Orchestrator ARN, EKS's own ARN) scrubs the same way
REAL_DEP = "test-real-0a1b2c"
REAL_EKS = f"arn:aws:eks:us-east-1:123456789012:cluster/gpubox-{REAL_DEP}"


def scrubbed(doc, run: str, dep: str | None = None) -> dict:
    """An API response with every identifier replaced by a fixed fake (Global Constraints): the deployment ID (first,
    so the names built on it agree), the account, the run, the HyperPod cluster ID, instance, subnet, group, VPC and
    ENI IDs, hostnames and the EKS endpoint (pure)."""
    text = json.dumps(doc, default=str, sort_keys=True)
    if dep:
        text = text.replace(dep, REAL_DEP)
    for pattern, fake in (
        (r"\d{12}", "123456789012"),
        (re.escape(run), "real"),
        (r"(cluster/)[a-z0-9]{12}\b", r"\g<1>abcdefgh1234"),
        (r"\b(i|subnet|sg|vpc|eni|vpce)-[0-9a-f]{8,17}\b", r"\g<1>-0123456789abcdef0"),
        (r"ip-\d+-\d+-\d+-\d+", "ip-10-42-0-1"),
        (r"[0-9A-F]{32}", "ABCD" * 8),
    ):
        text = re.sub(pattern, fake, text)
    return json.loads(text)


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text())


NODES = load("list_cluster_nodes.json")["ClusterNodeSummaries"]
STATIC = hyperpod.hyperpod_of(load("describe_cluster_static.json"), NODES)
KARPENTER = hyperpod.hyperpod_of(
    load("describe_cluster_karpenter.json"), load("list_cluster_nodes_karpenter.json")["ClusterNodeSummaries"]
)

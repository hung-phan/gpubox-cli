"""The managed node group that runs one deployment's multi-node EFA workers (human 2026-11-18: Auto Mode by default,
a node group for the EFA case).

Why a node group at all, when Auto Mode provisions everything else for free. Three things only a launch template can
give, and all three matter above one node:

1. **The AMI.** Auto Mode runs Bottlerocket, which attaches the EFA interface and never gives it an address, so the
   node monitoring agent reports `NetworkingReady: False` / `InterfaceNotUp` and EKS replaces the node 30 minutes
   later -- deleting the job's pods with a minimal grace period, PodDisruptionBudgets ignored. Measured 2026-11-18:
   AL2023 configures the same interface, and the condition never appears (`nvidia.com/gpu` 8 and
   `vpc.amazonaws.com/efa` 4 on a p4d, with no condition at all). Auto Mode takes no AMI choice and no repair
   configuration, so this is the only way to stop that clock.
2. **One Availability Zone.** EFA works only inside an AZ, and nothing in the Auto Mode path pins a deployment's
   nodes to one: a 2-node deploy that happened to land together did so because the capacity reservation was in one
   AZ, not by construction. A node group has one subnet, so it cannot land split.
3. **The interface layout and the reservation.** Card 0 as `efa` (ENA and EFA), the rest as `efa-only`, which take
   no IP and no netdev at all; and the capacity reservation named, so a p4d comes from capacity already paid for.

One node group per deployment, sized exactly `replicas x nodes`, scaled to zero by a stop and deleted by a down:
the instance type comes from the deployment's own `[eks] node_selector`, so a shared pool could not serve two
deployments on different types anyway.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox import config, ids
from gpubox.efa import EFA_LABEL, GPU_RESOURCE, POOL_LABEL
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.targets import aws_session
from gpubox.targets.cluster.spec import POOL_TAINT, addon_request
from gpubox.targets.eks.kube import region_of

if TYPE_CHECKING:
    import boto3

    from gpubox.config import AppConfig
    from gpubox.instances import Instance
    from gpubox.ledger import Ledger
    from gpubox.targets.eks.kube import Kube

LT, NODEGROUP, ADDON = "launchtemplate", "nodegroup", "eks-addon"
# What an AL2023 node needs on an Auto Mode cluster, which serves all of this to its own nodes internally, outside the
# Kubernetes API's view. This list is gpubox's own ADDONS (what a HyperPod cluster installs, for the same reason: its
# nodes are not Auto Mode's) plus the node monitoring agent. Each one was measured 2026-11-18 by its absence:
#   vpc-cni, kube-proxy  -- a node without them stays NotReady, and NotReady is itself a repair condition
#   eks-pod-identity-agent -- nothing serves the credential endpoint, so S3 mode's weights copy fails with
#                             "Error when retrieving credentials from container-role ... Connect timeout"
#   coredns -- an Auto Mode cluster has no CoreDNS at all: no kube-dns Service, no pods, nothing behind the
#              172.20.0.10 the kubelet puts in every pod's resolv.conf, so a node group's pods resolve nothing
#              (connect to its port 53 is refused outright) and every call by name fails
#   eks-node-monitoring-agent -- what reports a node that is genuinely broken The human's 2026-10-27 ruling keeps a
# plain Auto Mode cluster free of networking add-ons, so the deploy that needs them installs them, and a cluster that
# never runs a multi-node deployment stays exactly as it was. Measured 2026-11-18: on Auto Mode nodes all three sit at
# 0 desired (their DaemonSets match no node) and change nothing; the monitoring agent is what reports a node that is
# genuinely broken. They stay after a down: the next multi-node deploy needs them, and they cost nothing.
NODE_ADDONS = ("vpc-cni", "kube-proxy", "coredns", "eks-pod-identity-agent", "eks-node-monitoring-agent")
AMI_TYPE = "AL2023_x86_64_NVIDIA"  # the driver, the container toolkit and the EFA kernel module; no device plugins
# Exactly the gpubox-gpu Karpenter pool's taints, so the workers' own tolerations already fit and nothing else lands on
# a node the deployment pays for (the device plugins tolerate everything).
TAINTS = (
    {"key": GPU_RESOURCE, "effect": "NO_SCHEDULE"},
    {"key": POOL_TAINT, "value": "gpu", "effect": "NO_SCHEDULE"},
)
# InterfaceNotUp and InterfaceNotRunning never mean a broken node on an EFA instance (see the module docstring), and
# AL2023 does not report them. Kept as insurance, because a future AMI could: EKS accepts the override and echoes it
# back, though no run has had to exercise it. 10 is the API's minimum wait.
REPAIR_REASONS = ("InterfaceNotUp", "InterfaceNotRunning")
MIN_WAIT_MINS = 10
# Measured 2026-11-18: a 2-node p4d group reached ACTIVE in 2 min 41 s, and its delete took over 15 minutes with its
# nodes already terminated -- EKS drains the group, then deletes its scaling group and instance profile. So the delete
# gets twice the wait of the create, and the create's own is generous for a bigger group pulling the AMI on more nodes.
READY_S, GONE_S, POLL_S = 900, 1800, 15
ROOT_DEVICE = "/dev/xvda"  # the EKS AL2023 AMI's root volume
# Measured 2026-11-18: the AMI default is 20 GiB, which DiskPressures the node before the engine image is even
# unpacked. The floor carries the OS, the engine image and the adapter (about 25 GiB of images); the headroom carries
# the weights copy, which lands in an emptyDir on the node. gp3 at its top throughput, because the copy is the one
# thing a deploy waits on: 1000 MiB/s instead of the 125 MiB/s default turns a 144 GiB copy from 20 minutes into 3.
ROOT_FLOOR_GIB, ROOT_HEADROOM, ROOT_IOPS, ROOT_MBPS = 100, 1.15, 16000, 1000
# nodeadm merges this with the NodeConfig EKS appends for a managed node group (eks/latest/userguide/al2023.html).
# RAID0 puts containerd, the kubelet and so every emptyDir on the instance store -- 8 x 1 TB of NVMe at about 30 GB/s
# on a p4d, which is what Auto Mode's Bottlerocket does by itself and why Auto Mode never showed the disk problem. On
# a type with no instance store it finds no disks and the root volume above carries the work.
LOCAL_STORAGE = """MIME-Version: 1.0
Content-Type: multipart/mixed; boundary="//"

--//
Content-Type: application/node.eks.aws

apiVersion: node.eks.aws/v1alpha1
kind: NodeConfig
spec:
  instance:
    localStorage:
      strategy: RAID0

--//--
"""
# A measured create of a 2-node p4d group took about 5 minutes to ACTIVE (2026-11-18); a bigger group pulls its AMI on
# more nodes. GONE_S: a delete drains and terminates them.
READY_S, GONE_S, POLL_S = 900, 900, 15


CREATE = {LT: "ec2:CreateLaunchTemplate", NODEGROUP: "eks:CreateNodegroup", ADDON: "eks:CreateAddon"}
UPDATE = {NODEGROUP: "eks:UpdateNodegroupConfig"}
DELETE = {LT: "ec2:DeleteLaunchTemplate", NODEGROUP: "eks:DeleteNodegroup"}
KINDS = (NODEGROUP, LT)  # down's order: the node group holds the launch template; the add-ons stay
# The stack outputs a pool is built from (infra/lib/cluster.ts, infra/lib/efa-nodes.ts)
ROLE_OUT, POD_SG_OUT, EFA_SG_OUT, SUBNETS_OUT = "EfaNodeRoleArn", "ClusterSg", "FrameSg", "PrivateSubnets"


def name(dep: str) -> str:
    return f"gpubox-{dep}"


def ec2_type(catalog_type: str) -> str:
    """The EC2 instance type from the catalog's key (pure): the catalog is SageMaker-keyed (`ml.p4d.24xlarge`), and
    a node group names the EC2 type."""
    return catalog_type.removeprefix("ml.")


def no_efa(instance: str, nodes: int) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "eks-nodes-need-efa",
        f"[eks] nodes = {nodes} needs a node type with EFA, and {ec2_type(instance)} has none",
        'set node_selector to an EFA type ("p4d.24xlarge", "p5.48xlarge"), or remove nodes from [eks]',
    )


def foreign(kind: str, named: str, dep: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "eks-efa-pool-foreign",
        f"a {kind} named {named} exists that gpubox didn't make for {dep} (no gpubox:deployment tag of {dep})",
        f"delete that {kind} if it is yours to delete, then deploy again",
    )


def type_changed(dep: str, live: str, wanted: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "eks-efa-pool-type-changed",
        f"{dep}'s node group {name(dep)} runs {live}, and this deploy asks {wanted}; a node group's instance type is "
        "fixed once it exists",
        f"run gpubox down {dep}, then deploy again (the deploy makes the node group for the new type)",
    )


def older_cluster(cluster: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "eks-cluster-before-efa",
        f"{cluster} was made before gpubox's EFA node group, so its stack holds no node role for one, and above one "
        "node the pods would wait for a node group gpubox can't make",
        # measured 2026-11-18: a second `cluster create` resumes and reports `stack: none`. It updates an existing
        # stack only to add HyperPod observability, and a general update needs its own confirmation step, because it
        # also replaces the cluster's SSM host (the AL2023 AMI parameter re-resolves on every update).
        "remove nodes from [eks] to serve on one node; or make a cluster with this gpubox version "
        "(gpubox cluster create) and deploy there. Running cluster create on this one again resumes it and leaves "
        "the stack as it is",
    )


def ours(tags: dict | list | None, dep: str) -> bool:
    """Whether gpubox made this launch template or node group for `dep` (pure): its gpubox:deployment tag is `dep`.
    EKS answers with a tag map, EC2 with a list of {Key, Value}."""
    got = tags if isinstance(tags, dict) else {t["Key"]: t["Value"] for t in tags or []}
    return got.get("gpubox:deployment") == dep


def pick_subnet(subnets: dict[str, str], zone: str = "") -> str:
    """The one subnet the node group uses (pure): in `zone` when a capacity reservation names one (the nodes must come
    from the zone that holds the capacity), else the first by ID, so two deploys of one app land together."""
    in_zone = sorted(s for s, z in subnets.items() if not zone or z == zone)
    if not in_zone:
        raise GpuboxError(
            "preflight",
            "eks-efa-pool-no-subnet",
            f"the cluster has no private subnet in {zone}, where its capacity reservation is",
            "make the cluster again with --vpc and a private subnet in that zone, or use a reservation in a zone the "
            "cluster has",
        )
    return in_zone[0]


def reservation_for(described: list[dict], instance: str) -> tuple[str, str]:
    """The cluster's capacity reservation for this node type, as (its ID, its zone), or ("", "") when none of them is
    (pure; from describe_capacity_reservations). Only an active one with room for a node counts: a node group that
    targets a full or expired reservation gets no capacity at all."""
    for r in described:
        room = r.get("AvailableInstanceCount", 0)
        if r.get("InstanceType") == ec2_type(instance) and r.get("State") == "active" and room > 0:
            return str(r.get("CapacityReservationId", "")), str(r.get("AvailabilityZone", ""))
    return "", ""


@dataclass(frozen=True)
class Live:
    """What exists already, as the plan reads it (None: not there). `lt`: describe_launch_templates' LaunchTemplate;
    `nodegroup`: describe_nodegroup's nodegroup; `addons`: the cluster's add-on names (list_addons)."""

    lt: dict | None = None
    nodegroup: dict | None = None
    addons: tuple[str, ...] = ()


def _request(kind: str, named: str, action: str, body: dict) -> dict:
    api = "none" if action == "none" else (CREATE if action == "create" else UPDATE)[kind]
    return {"kind": kind, "name": named, "action": action, "api": api, "request": body}


@dataclass(frozen=True)
class EfaPool:
    """One deployment's EFA node group and its launch template, as the plan asks for them."""

    dep: str
    app: str
    cluster: str
    subnet: str  # ONE subnet: EFA works only inside an AZ
    instance: str  # the catalog key, e.g. ml.p4d.24xlarge
    cards: int  # the type's EFA devices (instances.Instance.efa)
    nodes: int  # replicas x [eks] nodes
    node_role: str  # the node group's node role (not the operator role)
    pod_sg: str  # the cluster security group, so the node reaches the control plane
    efa_sg: str  # a security group that allows all traffic to itself only, which EFA requires
    reservation: str = ""
    weights_gib: float = 0.0  # the model the pods copy onto the node, which sizes the root volume

    def __post_init__(self) -> None:
        if self.cards < 1:
            raise no_efa(self.instance, self.nodes)

    @property
    def label(self) -> dict[str, str]:
        """The node labels: the deployment whose workers select this pool, and the flag the device plugins select (one
        DaemonSet per cluster cannot match a per-deployment value, so the nodes carry both)."""
        return {POOL_LABEL: self.dep, EFA_LABEL: "true"}

    @property
    def root_gib(self) -> int:
        """The node's root volume (pure). Measured 2026-11-18: without this the node takes the AMI default of 20 GiB,
        the engine image alone does not fit, and the kubelet reports DiskPressure; Auto Mode hid it because
        Bottlerocket puts both on the instance store by itself. With LOCAL_STORAGE below, a type with NVMe disks uses
        those for containerd and the kubelet instead, so this volume carries the OS alone; a type without them falls
        back to it, so it holds the images and the deployment's own weights copy."""
        return ROOT_FLOOR_GIB + int(self.weights_gib * ROOT_HEADROOM)

    def launch_template(self) -> dict:
        """CreateLaunchTemplate's body (pure). Card 0 carries ENA and EFA and takes the node's address; every other
        card is `efa-only`, which has no netdev at all, so nothing can report it down. No public IP on any of them.
        The root volume and the local-storage user data are what give the node room for the images and the weights."""
        interfaces = [
            {
                "DeviceIndex": 0,
                "NetworkCardIndex": 0,
                "InterfaceType": "efa",
                "DeleteOnTermination": True,
                "AssociatePublicIpAddress": False,
                "Groups": [self.efa_sg, self.pod_sg],
            }
        ]
        interfaces += [
            {
                "DeviceIndex": 1,
                "NetworkCardIndex": card,
                "InterfaceType": "efa-only",
                "DeleteOnTermination": True,
                # The same pair as card 0, measured 2026-11-18: EFA's RDMA traffic carries no IP header, so a group
                # whose egress is only `0.0.0.0/0` does not permit it, and a card in such a group alone failed the
                # NCCL handshake (libfabric prov_errno 4126, "reachable by EFA device but handshake failed") while
                # card 0 carried its channels. The cluster's own group always holds EFA's self-referencing egress
                # rule, so every card rides in both, and a cluster gpubox did not make needs no change.
                "Groups": [self.efa_sg, self.pod_sg],
            }
            for card in range(1, self.cards)
        ]
        data: dict = {
            "NetworkInterfaces": interfaces,
            # IMDSv2 only, and one hop so a pod cannot reach the node's credentials
            "MetadataOptions": {"HttpTokens": "required", "HttpPutResponseHopLimit": 2},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": ids.aws_tags(self.app, self.dep)}],
            "BlockDeviceMappings": [
                {
                    "DeviceName": ROOT_DEVICE,
                    "Ebs": {
                        "VolumeSize": self.root_gib,
                        "VolumeType": "gp3",
                        "Iops": ROOT_IOPS,
                        "Throughput": ROOT_MBPS,
                        "Encrypted": True,
                        "DeleteOnTermination": True,
                    },
                }
            ],
            "UserData": base64.b64encode(LOCAL_STORAGE.encode()).decode(),
        }
        if self.reservation:
            data["CapacityReservationSpecification"] = {
                "CapacityReservationTarget": {"CapacityReservationId": self.reservation}
            }
        return {
            "LaunchTemplateName": name(self.dep),
            "LaunchTemplateData": data,
            "TagSpecifications": [{"ResourceType": "launch-template", "Tags": ids.aws_tags(self.app, self.dep)}],
        }

    def nodegroup(self) -> dict:
        """CreateNodegroup's body (pure): one subnet, the deployment's own instance type, exactly the nodes it needs,
        and node repair on with the EFA reasons set to NoAction."""
        return {
            "clusterName": self.cluster,
            "nodegroupName": name(self.dep),
            "nodeRole": self.node_role,
            "subnets": [self.subnet],
            "instanceTypes": [ec2_type(self.instance)],
            "amiType": AMI_TYPE,
            "launchTemplate": {"name": name(self.dep)},
            "scalingConfig": {"minSize": self.nodes, "maxSize": self.nodes, "desiredSize": self.nodes},
            "labels": self.label,
            "taints": [dict(t) for t in TAINTS],
            "tags": {t["Key"]: t["Value"] for t in ids.aws_tags(self.app, self.dep)},
            "nodeRepairConfig": {
                "enabled": True,
                "nodeRepairConfigOverrides": [
                    {
                        "nodeMonitoringCondition": "NetworkingReady",
                        "nodeUnhealthyReason": reason,
                        "minRepairWaitTimeMins": MIN_WAIT_MINS,
                        "repairAction": "NoAction",
                    }
                    for reason in REPAIR_REASONS
                ],
            },
        }

    def scaling(self, nodes: int) -> dict:
        """UpdateNodegroupConfig's body for a stop (0) or a start (`replicas x nodes`)."""
        return {
            "clusterName": self.cluster,
            "nodegroupName": name(self.dep),
            "scalingConfig": {"minSize": nodes, "maxSize": max(nodes, 1), "desiredSize": nodes},
        }

    def read(self, source: boto3.Session, region: str) -> Live:
        """What exists of the two, read-only under the person's session."""
        from botocore.exceptions import ClientError  # lazy, as pod_role.PodRoles.apply's

        ec2, eks = (source.client(n, region_name=region, config=aws_session.CONFIG) for n in ("ec2", "eks"))
        with aws_session.reads("read the deployment's EFA node group"):
            try:
                lt = ec2.describe_launch_templates(LaunchTemplateNames=[name(self.dep)])["LaunchTemplates"][0]
            except ClientError as e:
                if "NotFound" not in str(e.response.get("Error", {}).get("Code", "")):
                    raise
                lt = None
            try:
                ng = eks.describe_nodegroup(clusterName=self.cluster, nodegroupName=name(self.dep))["nodegroup"]
            except eks.exceptions.ResourceNotFoundException:
                ng = None
            addons = eks.list_addons(clusterName=self.cluster)["addons"]
        return Live(lt, ng, tuple(addons))

    def requests(self, live: Live) -> list[dict]:
        """The plan's requests (pure): the add-ons an AL2023 node needs and the cluster hasn't got (NODE_ADDONS), then
        the launch template and the node group, each create, update or none against what the account holds. One of
        either name that gpubox didn't make for this deployment is refused, as is a node group of another instance
        type: a node group's type is fixed once it exists, so that one needs a down first."""
        ng, want = live.nodegroup, self.nodegroup()
        if live.lt is not None and not ours(live.lt.get("Tags"), self.dep):
            raise foreign(LT, name(self.dep), self.dep)
        if ng is not None and not ours(ng.get("tags"), self.dep):
            raise foreign(NODEGROUP, name(self.dep), self.dep)
        if ng is not None and list(ng.get("instanceTypes") or []) != want["instanceTypes"]:
            raise type_changed(self.dep, str((ng.get("instanceTypes") or [""])[0]), want["instanceTypes"][0])
        at = (ng.get("scalingConfig") or {}).get("desiredSize") if ng else None
        return [
            # shortcut: an add-on already on the cluster is left as it is, so one installed before gpubox had
            # configuration values for it keeps the old ones -- a cluster whose eks-node-monitoring-agent predates
            # spec.NODE_MONITORING needs one `aws eks update-addon` by hand (the command is in
            # docs/product-decisions.md); upgrade: read each present add-on's configurationValues and update the ones
            # that are not gpubox's, which needs eks:UpdateAddon and a conflict policy that won't stomp a user's own.
            *(
                _request(ADDON, a, "create", addon_request(self.cluster, a))
                for a in NODE_ADDONS
                if a not in live.addons
            ),
            # shortcut: a launch template gpubox made is reused as it is, so a capacity reservation added to the
            # cluster between two deploys of one deployment reaches its nodes only after a down; upgrade: a new
            # template version when a deploy may change the body.
            _request(LT, name(self.dep), "none" if live.lt else "create", self.launch_template()),
            _request(
                NODEGROUP,
                name(self.dep),
                "create" if ng is None else "none" if at == self.nodes else "update",
                want if ng is None else self.scaling(self.nodes),
            ),
        ]

    def note(self) -> dict:
        """The card's line: what the pool is, what it bills, and that a stop and a down take it away."""
        return {
            "code": "eks-efa-pool",
            "message": f"over {self.nodes} node(s) gpubox makes its own node group {name(self.dep)} for this "
            f"deployment: {self.nodes} x {ec2_type(self.instance)} on AL2023 in one subnet (EFA works only inside an "
            f"Availability Zone), with {self.cards} EFA device(s) a node"
            + (f" from capacity reservation {self.reservation}" if self.reservation else "")
            + f", each with a {self.root_gib} GiB root volume and the instance store for the images and the weights"
            + "; every node bills while the deployment runs, a stop scales the group to 0 and a down deletes it. "
            f"An AL2023 node also needs {len(NODE_ADDONS)} EKS add-ons an Auto Mode cluster doesn't have "
            f"({', '.join(NODE_ADDONS)}): the deploy adds any that are missing, they stay after a down for the next "
            "such deploy, and they run on no Auto Mode node",
        }


def reservations_of(kube: Kube) -> list[str]:
    """The capacity reservation IDs the cluster's GPU NodeClass targets (gpubox cluster create --capacity-reservation),
    read from the live cluster so any machine's deploy finds them; none when the NodeClass isn't there or can't be
    read, in which case EC2 still uses an open reservation by itself."""
    from gpubox.targets.cluster.spec import NODECLASS

    try:
        doc = kube.get("nodeclass", NODECLASS)
    except GpuboxError:
        return []
    terms = ((doc or {}).get("spec") or {}).get("capacityReservationSelectorTerms") or []
    return [str(t["id"]) for t in terms if t.get("id")]


def plan_of(
    cfg: AppConfig,
    out: dict[str, str],
    *,
    kube: Kube,
    source: boto3.Session,
    region: str,
    cluster: str,
    nodes: int,
    row: Instance,
    weights_gib: float = 0.0,
) -> tuple[list[dict], list[dict]]:
    """A multi-node deploy's node group requests on a cluster gpubox made, and the card's line: the subnet in the
    cluster's capacity reservation's zone (or the first), the type's EFA cards, and what the account already holds, all
    read-only under the person's own session. A cluster whose stack is from before the EFA node role is refused: its
    pods would wait for a node group that nothing can make."""
    if ROLE_OUT not in out:
        raise older_cluster(cluster)
    ec2 = source.client("ec2", region_name=region, config=aws_session.CONFIG)
    with aws_session.reads("read the cluster's subnets and capacity reservations"):
        ids = reservations_of(kube)
        held = ec2.describe_capacity_reservations(CapacityReservationIds=ids)["CapacityReservations"] if ids else []
        reservation, zone = reservation_for(held, row.type)
        found = ec2.describe_subnets(SubnetIds=out[SUBNETS_OUT].split(","))["Subnets"]
    subnets = {s["SubnetId"]: s["AvailabilityZone"] for s in found}
    pool = EfaPool(
        dep=cfg.deployment,
        app=cfg.app,
        cluster=cluster,
        subnet=pick_subnet(subnets, zone),
        instance=row.type,
        cards=row.efa,
        nodes=nodes,
        node_role=out[ROLE_OUT],
        pod_sg=out[POD_SG_OUT],
        efa_sg=out[EFA_SG_OUT],
        reservation=reservation,
        weights_gib=weights_gib,
    )
    return pool.requests(pool.read(source, region)), [pool.note()]


def planned(plan: dict) -> list[dict]:
    """The plan's own node group requests (pure), in plan order: the add-ons the apply makes as well, which no down
    deletes (KINDS, and so the ledger, hold the two that are this deployment's own)."""
    return [r for r in plan.get("requests") or [] if r.get("kind") in {*KINDS, ADDON}]


def lifecycle_request(reqs: list[dict], nodes: int) -> list[dict]:
    """stop's and start's node group request (pure), from the deploy's own plan.json alone: the group scaled to 0, or
    back to the `nodes` the StatefulSet's replicas need. None when the deployment has no node group of its own (not a
    gpubox cluster, or one node), and none for a launch template, which a stop and a start leave as it is."""
    ng = next((r for r in reqs if r.get("kind") == NODEGROUP), None)
    if ng is None:
        return []
    body = ng.get("request") or {}
    return [
        _request(
            NODEGROUP,
            str(ng.get("name")),
            "update",
            {
                "clusterName": body.get("clusterName"),
                "nodegroupName": body.get("nodegroupName"),
                "scalingConfig": {"minSize": nodes, "maxSize": max(nodes, 1), "desiredSize": nodes},
            },
        )
    ]


def lifecycle_note(reqs: list[dict], nodes: int) -> list[dict]:
    """The card's line for a stop or a start of a deployment that has its own node group (pure). On EKS a plan names no
    instance and no rate, because the cluster's own pools pick the node, and that reads as "no instance" on a command
    that is in fact about to launch whole GPU instances. This line says what the scaling does to real hardware."""
    ng = next((r for r in reqs if r.get("kind") == NODEGROUP), None)
    if ng is None:
        return []
    # a pool that already existed at deploy time recorded the scaling update, which carries no type
    kind = ((ng.get("request") or {}).get("instanceTypes") or [""])[0]
    did = (
        "scales its node group to 0: the nodes drain and stop billing, and the group itself stays"
        if nodes == 0
        else f"scales its node group back to {f'{nodes} x {kind}' if kind else f'{nodes} node(s)'}, which bill from "
        "the moment they launch, and the model loads again from the start"
    )
    return [
        {"code": "eks-efa-pool-lifecycle", "message": f"this deployment has a node group of its own, so this {did}"}
    ]


def names(dep: str) -> dict[str, str]:
    """The ledger names of the two (pure): both are named after the deployment."""
    return {LT: name(dep), NODEGROUP: name(dep)}


def lint(plan: dict) -> None:
    """Each request names this deployment's own launch template or node group, in the plan's own cluster (pure):
    plan.json is a trust boundary, as teardown.lint's names are."""
    dep, n = plan["deployment"], names(plan["deployment"])
    cluster = str(plan.get("cluster_arn", "")).rsplit("/", 1)[-1]
    for r in planned(plan):
        kind, body = r["kind"], r.get("request") or {}
        if kind == ADDON:
            if r.get("name") not in NODE_ADDONS or body != addon_request(cluster, str(r.get("name"))):
                raise GpuboxError(
                    "preflight",
                    "lint",
                    f"the plan asks for the add-on {shown(str(r.get('name')))}, which isn't one an EFA node needs "
                    f"on {cluster}",
                    "plan the deploy again",
                )
            continue
        named = body.get("LaunchTemplateName") if kind == LT else body.get("nodegroupName")
        if r.get("name") != n[kind] or named != n[kind] or (kind != LT and body.get("clusterName") != cluster):
            raise GpuboxError(
                "preflight",
                "lint",
                f"the plan names {shown(str(kind))} {shown(str(r.get('name')))}, which isn't {dep}'s own on {cluster}",
                "plan the deploy again",
            )


@dataclass
class EfaPools:
    """One approved deploy's, stop's, start's or down's node group calls, under the person's own session, each write
    under the write-ahead ledger (`intent` before the call, `created` after, so a killed apply's down still finds it).
    It reuses what gpubox made for this deployment and never changes or deletes what it didn't make (its tags)."""

    plan: dict
    ledger: Ledger
    session: boto3.Session | None = None

    def __post_init__(self) -> None:
        if self.session is None:
            region = region_of(self.plan["cluster_arn"]) or ""
            self.session = aws_session.source_session(config.UserConfig.load().aws.profile, region)

    @property
    def dep(self) -> str:
        return self.plan["deployment"]

    def client(self, named: str):
        if self.session is None:
            raise ValueError("EfaPools has a session")  # __post_init__'s
        return self.session.client(named, config=aws_session.CONFIG)

    def apply(self) -> int:
        """The launch template, then the node group, each as the plan says (create, update or none), then the wait
        until its nodes have joined; how many it wrote."""
        from botocore.exceptions import ClientError  # lazy, as pod_role.PodRoles.apply's

        lint(self.plan)
        done = 0
        for r in planned(self.plan):
            kind, named = r["kind"], r["name"]
            if kind == ADDON:  # the cluster's, not this deployment's: no ledger record, and no down deletes it
                done += self._addon(r)
                continue
            res = self.ledger.replay().resources.get((kind, named))
            if res is None or res.status == "deleted":
                self.ledger.append("intent", resource_kind=kind, name=named)
            try:
                arn = {LT: self._lt, NODEGROUP: self._nodegroup}[kind](r)
            except ClientError as e:
                raise aws_session.aws_error(e, f"write the EFA {kind} {named}") from e
            if res is None or res.status != "created":
                self.ledger.append("created", resource_kind=kind, name=named, **({"arn": arn} if arn else {}))
            done += int(r["action"] != "none")
        self.wait()
        return done

    def _addon(self, r: dict) -> int:
        """One of NODE_ADDONS, with gpubox's tags; 1 when it made it, 0 when it was already there."""
        eks = self.client("eks")
        try:
            eks.create_addon(**r["request"], tags=self.tags)
        except eks.exceptions.ResourceInUseException:
            return 0  # another deployment's deploy, or a resumed apply
        except eks.exceptions.ClientException as e:
            raise aws_session.aws_error(e, f"create the add-on {r['name']}") from e
        return 1

    @property
    def tags(self) -> dict[str, str]:
        """gpubox's own tags, as the plan's node group request carries them (ids.aws_tags); empty on a plan whose
        group already exists, which is also a plan whose add-ons already exist."""
        ng = next((r["request"] for r in planned(self.plan) if r["kind"] == NODEGROUP), {})
        return dict(ng.get("tags") or {})

    def _lt(self, r: dict) -> str:
        from botocore.exceptions import ClientError

        ec2, q = self.client("ec2"), r["request"]
        if r["action"] == "create":
            try:
                return ec2.create_launch_template(**q)["LaunchTemplate"]["LaunchTemplateId"]
            except ClientError as e:
                if "AlreadyExists" not in str(e.response.get("Error", {}).get("Code", "")):
                    raise
                # a resumed apply's, or one made since the plan: reused only if it is gpubox's
        got = ec2.describe_launch_templates(LaunchTemplateNames=[q["LaunchTemplateName"]])["LaunchTemplates"][0]
        if not ours(got.get("Tags"), self.dep):
            raise foreign(LT, q["LaunchTemplateName"], self.dep)
        return str(got["LaunchTemplateId"])

    def _nodegroup(self, r: dict) -> str:
        eks, q = self.client("eks"), r["request"]
        if r["action"] == "update":
            eks.update_nodegroup_config(**q)
        elif r["action"] == "create":
            try:
                return str(eks.create_nodegroup(**q)["nodegroup"]["nodegroupArn"])
            except eks.exceptions.ResourceInUseException:
                pass  # a resumed apply's: reused only if it is gpubox's
        got = eks.describe_nodegroup(clusterName=q["clusterName"], nodegroupName=q["nodegroupName"])["nodegroup"]
        if not ours(got.get("tags"), self.dep):
            raise foreign(NODEGROUP, q["nodegroupName"], self.dep)
        return str(got["nodegroupArn"])

    def wait(self, deadline_s: int = READY_S) -> float | None:
        """Until the node group is ACTIVE, which EKS reports once its nodes have joined the cluster, so the pods have
        somewhere to go; the seconds it took (None: the plan asked for no node group, or for 0 nodes). A group that
        can't come up (no capacity, a bad AMI) is reported here, with what EKS says is wrong with it, instead of as
        pods that never schedule many minutes later."""
        q = next((r["request"] for r in planned(self.plan) if r["kind"] == NODEGROUP), None)
        if q is None or not (q.get("scalingConfig") or {}).get("desiredSize"):
            return None
        eks, t0 = self.client("eks"), time.monotonic()
        status, issues = "", []
        while time.monotonic() - t0 < deadline_s:
            got = eks.describe_nodegroup(clusterName=q["clusterName"], nodegroupName=q["nodegroupName"])["nodegroup"]
            status = str(got.get("status", ""))
            issues = [str(i.get("message", i.get("code", ""))) for i in (got.get("health") or {}).get("issues") or []]
            if status == "ACTIVE" and not issues:
                return round(time.monotonic() - t0, 1)
            if status in {"CREATE_FAILED", "DEGRADED"} or issues:
                break
            time.sleep(POLL_S)
        raise GpuboxError(
            "ship",
            "efa-pool-not-ready",
            f"the node group {q['nodegroupName']} is {status or 'unread'} {round(time.monotonic() - t0)} s after its "
            f"create, not ACTIVE" + (f": {'; '.join(issues)}" if issues else ""),
            f"check the node group in the EKS console, then deploy again (it resumes from the ledger); gpubox down "
            f"-d {self.dep} removes it",
        )

    def scale(self) -> None:
        """A stop's or start's own call: the group to the plan's own size, 0 on a stop and the deployment's nodes on a
        start, which then waits for them as a deploy does; a stop leaves the scale-in to EKS."""
        from botocore.exceptions import ClientError

        q = next((r["request"] for r in planned(self.plan) if r["kind"] == NODEGROUP), None)
        if q is None:
            return
        lint(self.plan)
        nodes = (q.get("scalingConfig") or {}).get("desiredSize")
        try:
            self.client("eks").update_nodegroup_config(**q)
        except ClientError as e:
            raise aws_session.aws_error(e, f"scale the EFA node group {q['nodegroupName']} to {nodes}") from e
        if nodes:
            self.wait()

    def delete(self, r: dict) -> dict | None:
        """down's delete of the node group or its launch template, then its `deleted` record. One gpubox didn't make
        is left as it is and returned. The node group goes first (ORDER) and its delete is waited for: a launch
        template in use can't be deleted."""
        from botocore.exceptions import ClientError

        kind, named = r["kind"], names(self.dep)[r["kind"]]
        try:
            left = self._drop_lt(named) if kind == LT else self._drop_nodegroup(named)
        except ClientError as e:
            raise aws_session.aws_error(e, f"delete the EFA {kind} {named}") from e
        self.ledger.append("deleted", resource_kind=kind, name=r["name"])
        return {"kind": kind, "name": r["name"]} if left else None

    def _drop_lt(self, named: str) -> bool:
        from botocore.exceptions import ClientError

        ec2 = self.client("ec2")
        try:
            got = ec2.describe_launch_templates(LaunchTemplateNames=[named])["LaunchTemplates"][0]
        except ClientError as e:
            if "NotFound" in str(e.response.get("Error", {}).get("Code", "")):
                return False
            raise
        if not ours(got.get("Tags"), self.dep):
            return True
        ec2.delete_launch_template(LaunchTemplateName=named)
        return False

    def _drop_nodegroup(self, named: str) -> bool:
        """Deletes the node group, if it is gpubox's, and waits until it is gone (its nodes are what bills, and the
        launch template can't go before it); True when it is another's."""
        eks = self.client("eks")
        cluster = str(self.plan["cluster_arn"]).rsplit("/", 1)[-1]
        try:
            got = eks.describe_nodegroup(clusterName=cluster, nodegroupName=named)["nodegroup"]
        except eks.exceptions.ResourceNotFoundException:
            return False
        if not ours(got.get("tags"), self.dep):
            return True
        if got.get("status") != "DELETING":
            eks.delete_nodegroup(clusterName=cluster, nodegroupName=named)
        t0 = time.monotonic()
        while time.monotonic() - t0 < GONE_S:
            try:
                eks.describe_nodegroup(clusterName=cluster, nodegroupName=named)
            except eks.exceptions.ResourceNotFoundException:
                return False
            time.sleep(POLL_S)
        raise GpuboxError(
            "teardown",
            "efa-pool-leftover",
            f"the node group {named} is still deleting {GONE_S} s after the delete was asked for; its nodes are gone "
            "by then, so nothing is billing, but the group itself is still there",
            f"run gpubox down -d {self.dep} again: it waits for the same delete, and the launch template goes with it",
        )

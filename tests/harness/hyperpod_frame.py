"""The HyperPod tier's cluster (M4c's frame, M4d Task 11): one private HyperPod EKS cluster per test run, made and
deleted by the product itself. `gpubox cluster create --name test-<run>` (approved on a pty, as a person approves it)
builds it in the SageMaker test account, us-east-1 only, private (the synthesized cluster stack: nodes in private subnets, out through a
NAT gateway per AZ alone in its NAT-only subnet, no public IP on anything of ours, the EKS API public (IAM-authenticated) and private,
reached by the SSM tunnel on 127.0.0.1);
`gpubox cluster tunnel` holds that tunnel for the session; `gpubox cluster delete` deletes it, then the reaper for
the run checks nothing is left (tests/reaper/reap.py, by exact name plus both tags).

`Frame.up()` keeps the test-only steps around the product: the detached watchdog and the session limit (HP_SESSION_S),
the GPU group's limit (HP_GPU_S, from before the create, since the g5 bills from its launch), the team `gpubox-test`'s
compute allocation (task governance), and the room check. `Frame.down()` deletes what only the harness knows (the
namespace, the S3-mode apps' roles), stops the tunnel, runs `gpubox cluster delete`, then the reaper, always.

`python -m tests.harness.hyperpod_frame --inventory [--gpu]`: the read-only inventory (counts and quotas only, never a name or
ID of anyone else's resource); exit 1 naming what is short."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import yaml

from gpubox.targets.cluster import spec, tunnel
from tests.harness import kube_harness as kh, testenv

if TYPE_CHECKING:
    from pathlib import Path

REGION = "us-east-1"  # the human's 2026-10-25 answer: HyperPod runs in us-east-1 only
# A test run's gpubox-made cluster: gpubox-<deployment>, the deployment test-<run>-<hex6> (kh.new_run: 8 hex)
FRAME_RE = re.compile(r"gpubox-test-[0-9a-f]{8}-[0-9a-f]{6}")
HP_SESSION_S = 4 * 3600  # the session's wall clock; then straight to teardown (ruling 48)
# the GPU group is deleted this long after the create is filed (it bills from its launch); 3 h: the p4d LLM benchmark
# (2026-11-02) runs about 1 h after the probe and the small LLM
HP_GPU_S = 3 * 3600
CREATE_S, DELETE_S = 90 * 60, 90 * 60  # gpubox cluster create's and delete's approved applies, at most
# The detached watchdog's reap: past the session's limit and a whole delete after it, so it never races Frame.down's
# delete (review I3, pre-run review item 11); a second reaper on the run then waits for the first (reap.run_lock)
WATCHDOG_S = HP_SESSION_S + DELETE_S + 1800
GPU_WATCHDOG_S = HP_GPU_S + 900  # the detached GPU watchdog: the GPU limit survives the driver
TEAM = kh.NAMESPACE  # the compute allocation's team: the tests deploy only in gpubox-test (human, 2026-10-25)
AUTO_GPU = "p4d.24xlarge"  # make test-cluster's GPU rung: its [eks] node_selector (human 2026-10-29: the account has P quota; g4dn hit EC2 capacity)
AUTO_GPU_NAME = "A100"  # what nvidia-smi and torch name AUTO_GPU's GPU
# the zone of the human's p4d capacity (human 2026-10-29: pin the zone in the tests, not in gpubox); its reservation is
# targeted, so Auto Mode launches beside it on demand there, never into it
AUTO_GPU_ZONE = "us-east-1b"
EKS_MINOR = "1.37"  # the Kubernetes minor a gpubox cluster creates (infra/lib/cluster-eks.ts): one edit per upgrade
GROUPS = {
    "cpu": "ml.m5.2xlarge",
    "gpu": "ml.p4d.24xlarge",  # every GPU test on p4d (human 2026-11-02; was ml.g5.xlarge)
}  # 2 x cpu always (2xlarge: Kueue, task governance and the observability pods left an xlarge too little for a 2-CPU Ray pod, hyperpod try 6); 1 x gpu in the GPU session
GPU_GROUP = spec.group_name(GROUPS["gpu"])  # the HyperPod group the GPU watchdog deletes (M4e ruling 59)
TOOLS = spec.TOOLS
VERSION_ARGS = {
    "session-manager-plugin": ["--version"],
    "helm": ["version", "--short"],
    "aws": ["--version"],
    "git": ["--version"],
    "kubectl": ["version", "--client"],
}
# AWS's inline policy for HyperPod on EKS (the cluster stack's NodeRole, ruling 46), Resource "*"
NODE_ACTIONS = (
    "ec2:AssignPrivateIpAddresses",
    "ec2:AttachNetworkInterface",
    "ec2:CreateNetworkInterface",
    "ec2:CreateNetworkInterfacePermission",
    "ec2:DeleteNetworkInterface",
    "ec2:DeleteNetworkInterfacePermission",
    "ec2:DescribeInstances",
    "ec2:DescribeInstanceTypes",
    "ec2:DescribeNetworkInterfaces",
    "ec2:DescribeTags",
    "ec2:DescribeVpcs",
    "ec2:DescribeDhcpOptions",
    "ec2:DescribeSubnets",
    "ec2:DescribeSecurityGroups",
    "ec2:DetachNetworkInterface",
    "ec2:ModifyNetworkInterfaceAttribute",
    "ec2:UnassignPrivateIpAddresses",
    "ecr:BatchCheckLayerAvailability",
    "ecr:BatchGetImage",
    "ecr:GetAuthorizationToken",
    "ecr:GetDownloadUrlForLayer",
    "eks-auth:AssumeRoleForPodIdentity",
)
ZONE_TYPES = (
    "m5.2xlarge",
    GROUPS["gpu"].removeprefix("ml."),
    "t3.nano",
)  # every zone holds the groups' nodes (the SSM instance in the first)


def _needs() -> dict[str, dict]:
    from gpubox.targets.eks import hyperpod

    (hc, hm), (wc, wm) = hyperpod.HEAD_NEEDS, hyperpod.WORKER_NEEDS
    return {
        "head": {"cpu": hc, "memory_gib": hm, "pods": 1, "gpus": 0},
        "worker": {"cpu": wc, "memory_gib": wm, "pods": 1, "gpus": 0},
        "worker_gpu": {"cpu": wc, "memory_gib": wm, "pods": 1, "gpus": 1},
    }


NEEDS = _needs()
HEAD_PLUS_WORKER = {k: NEEDS["head"][k] + NEEDS["worker"][k] for k in NEEDS["head"]}  # run 1's one node (review I7)
# kubectl's errors when the tunnel's connection fails (m4h test-cluster try 1: `EOF`, `TLS handshake timeout`)
CONNECT_ERROR = re.compile(r"Unable to connect to the server|TLS handshake timeout|\bEOF\b")
PROBE_S = 60  # the second tunnel's kubectl version, at most

# --- pure ---------------------------------------------------------------------------------------------------------


def log_tail(text: str, lines: int = 20) -> list[str]:
    """The last `lines` lines of a tunnel log, each SSM session ID masked (it carries the caller's session name)."""
    return [re.sub(r"(SessionId:?\s*)\S+", r"\1<session>", x)[:300] for x in text.splitlines()[-lines:]]


def stops(inv: dict, *, gpu: bool, hyperpod: bool = True) -> list[str]:
    """What in the inventory stops the session (pure): a VPC count at its quota, an EKS cluster count at its quota, a
    HyperPod quota the run needs below its need, a leftover frame, a missing tool.
    Nothing is deleted to make room: the main session asks the human."""
    q = inv["quotas"]
    if lost := [n for n in QUOTAS if n not in q]:
        return [f"quota {n!r} not found by name" for n in lost]
    found = []
    if inv["vpcs"] >= q["VPCs per Region"]:
        found.append(f"VPCs per Region: {inv['vpcs']} of {q['VPCs per Region']:g} used, the frame needs one more")
    if inv["eks_clusters"] >= q["Clusters"]:
        found.append(f"EKS Clusters: {inv['eks_clusters']} of {q['Clusters']:g} used")
    # the NAT network: an Elastic IP and a NAT gateway in each of the frame's AZs, and one internet gateway
    if inv["eips"] + 2 > q[EIP_QUOTA]:  # gpubox takes as many zones as the quota has IPs left, never under two
        found.append(f"{EIP_QUOTA}: {inv['eips']} of {q[EIP_QUOTA]:g} used, the frame needs at least 2 more")
    if inv["nat_gateways_max_az"] >= q[NAT_QUOTA]:
        found.append(
            f"{NAT_QUOTA}: an AZ has {inv['nat_gateways_max_az']} of {q[NAT_QUOTA]:g}, the frame needs one more"
        )
    if inv["internet_gateways"] >= q[IGW_QUOTA]:
        found.append(f"{IGW_QUOTA}: {inv['internet_gateways']} of {q[IGW_QUOTA]:g} used, the frame needs one more")
    # one cluster per test run (human, 2026-10-26): 2 x the cpu group, and the g5 in the GPU session (both --hyperpod groups)
    needs = (
        {
            f"{GROUPS['cpu']} for cluster usage": 2,
            f"{GROUPS['gpu']} for cluster usage": 0,  # not pre-checked: CreateCluster says (human 2026-11-02)
            "Total number of instances allowed across SageMaker HyperPod clusters": 3 if gpu else 2,
        }
        if hyperpod
        else {P_QUOTA: 96 if gpu else 0}
    )  # make test-cluster: no HyperPod group, the p4d.24xlarge's 96 vCPUs
    found += [f"{n}: {q[n]:g} < {need}" for n, need in needs.items() if q[n] < need]
    if (b := BUCKET_QUOTA[0]) in q and inv.get("buckets", 0) >= q[b]:
        found.append(f"{b}: {inv['buckets']} of {q[b]:g} used, the frame needs one more")
    if inv["leftover_hyperpod"] or inv["leftover_eks"] or inv["leftover_stacks"] or inv.get("leftover_buckets"):
        found.append(
            f"a gpubox-test-<run>-<hex6> cluster is left (HyperPod {inv['leftover_hyperpod']}, EKS {inv['leftover_eks']}, "
            f"stacks {inv['leftover_stacks']}, buckets {inv.get('leftover_buckets', 0)}): reap its run first"
        )
    found += [f"tool {t} is missing" for t, v in inv["tools"].items() if v is None]
    return found


def watchdog_argv(
    repo: Path, python: Path | str, run: str, delay_s: int = WATCHDOG_S, *, gpu: bool = False
) -> list[str]:
    """A detached watchdog (pure; review I3): sleep past the session's limit, then reap the run, whatever became of
    the driver; with `gpu`, past the GPU limit, then delete the run's GPU group (--drop-gpu)."""
    q = shlex.quote
    what = f"tests.harness.hyperpod_frame --drop-gpu {q(run)}" if gpu else f"tests.reaper.reap --run {q(run)} --apply"
    return ["/bin/sh", "-c", f"sleep {delay_s} && cd {q(str(repo))} && exec {q(str(python))} -m {what}"]


def gpu_drop_targets(found: list[tuple[str, dict, list[str]]]) -> list[str]:
    """The clusters whose GPU group (GPU_GROUP) the GPU watchdog deletes (pure): a test run's own (the reaper's frame_owned: the
    name and both tags), and only while the group is there. `found`: (name, tags, group names)."""
    from tests.reaper import reap

    return [n for n, tags, groups in found if reap.frame_owned(n, tags) and GPU_GROUP in groups]


def drop_gpu_of(run: str) -> int:
    """--drop-gpu: the run's cluster's GPU group deleted, by the admin test profile (STS-pinned first)."""
    from tests.spike import sm

    s = sm.session()
    smc = s.client("sagemaker")
    names = [
        c["ClusterName"] for c in _count(smc, "list_clusters", "ClusterSummaries", NameContains=f"gpubox-test-{run}-")
    ]
    found = []
    for name in names:
        c = smc.describe_cluster(ClusterName=name)
        tags = {t["Key"]: t["Value"] for t in smc.list_tags(ResourceArn=c["ClusterArn"]).get("Tags", [])}
        found.append((name, tags, [g["InstanceGroupName"] for g in c.get("InstanceGroups", [])]))
    for name in gpu_drop_targets(found):
        smc.update_cluster(ClusterName=name, InstanceGroupsToDelete=[GPU_GROUP])
        print(f"drop-gpu: deleting group {GPU_GROUP} of {name}", file=sys.stderr)
    return 0


def retry(call, *, tries: int = 3, wait_s: float = 30, sleep=time.sleep) -> bool:
    """`call()` up to `tries` times, `wait_s` apart; whether one succeeded (the GPU group's delete, review I2)."""
    for n in range(tries):
        try:
            call()
            return True
        except Exception:
            if n + 1 < tries:
                sleep(wait_s)
    return False


def ladder_role(run: str) -> str:
    """The add-on ladder's Pod Identity role (test_ladder): a gpubox-test-* name the reaper takes with the run's tag."""
    return f"gpubox-test-{run}-ladder"


def gpu_group_request(dep: str, doc: dict, out: dict) -> dict:
    """add_gpu's UpdateCluster (pure; M4c's add_gpu): the g5 group, 1 x ml.g5.xlarge, shaped as the product's
    CreateCluster shapes a group (spec.create_cluster_request: its name, lifecycle script, role and subnet)."""
    one = spec.create_cluster_request(dep, {**doc, "hyperpod": [[GROUPS["gpu"], 1]]}, out)
    return {"ClusterName": one["ClusterName"], "InstanceGroups": one["InstanceGroups"]}


def _tags(run: str) -> list[dict]:
    return [{"Key": "gpubox:app", "Value": f"test-{run}"}]


def compute_quota_request(run: str, cluster_arn: str, *, gpu: bool) -> dict:
    """Task governance's compute allocation for the team `gpubox-test` (pure): the run's groups, one instance each.
    gpubox cluster delete removes it with the cluster (ruling 55)."""
    types = [GROUPS["cpu"], GROUPS["gpu"]] if gpu else [GROUPS["cpu"]]
    return {
        "Name": f"gpubox-test-{run}-{TEAM}",
        "ClusterArn": cluster_arn,
        "ActivationState": "Enabled",
        "ComputeQuotaConfig": {
            "ComputeQuotaResources": [{"InstanceType": t, "Count": 1} for t in types],
            "ResourceSharingConfig": {"Strategy": "DontLend"},
            "PreemptTeamTasks": "Never",
        },
        "ComputeQuotaTarget": {"TeamName": TEAM},
        "Tags": _tags(run),
    }


def room(node: dict, pods: list[dict]) -> dict:
    """A node's allocatable cpu, memory, pods and GPUs less what its live pods already request (pure)."""
    from gpubox.targets.eks.preflight import parse_quantity

    alloc = node["status"]["allocatable"]
    live = [p for p in pods if (p.get("status") or {}).get("phase") not in {"Succeeded", "Failed"}]

    def asked(key: str):
        return sum(
            (
                parse_quantity(((c.get("resources") or {}).get("requests") or {}).get(key, "0"))
                for p in live
                for c in p["spec"]["containers"]
            ),
            start=parse_quantity("0"),
        )

    gib = 1 << 30
    return {
        "cpu": round(float(parse_quantity(alloc["cpu"]) - asked("cpu")), 3),
        "memory_gib": round(float((parse_quantity(alloc["memory"]) - asked("memory")) / gib), 3),
        "pods": int(alloc["pods"]) - len(live),
        "gpus": int(alloc.get("nvidia.com/gpu", "0")) - int(asked("nvidia.com/gpu")),
    }


def fits(left: dict, need: dict) -> list[str]:
    """Each resource `left` holds less of than `need` asks (pure)."""
    return [f"{k}: {left[k]:g} left, {need[k]:g} needed" for k in need if left[k] < need[k]]


# --- the read-only inventory (Step 2) -----------------------------------------------------------------------------

P_QUOTA = "Running On-Demand P instances"  # vCPUs: make test-cluster's p4d.24xlarge needs 96
# The NAT network's quotas, by the names Service Quotas lists (read 2026-10-27; defaults 5, 5 and 5)
EIP_QUOTA, NAT_QUOTA, IGW_QUOTA = (
    "EC2-VPC Elastic IPs",
    "NAT gateways per Availability Zone",
    "Internet gateways per Region",
)
QUOTAS = {
    "VPCs per Region": "vpc",
    "Clusters": "eks",
    EIP_QUOTA: "ec2",
    NAT_QUOTA: "vpc",
    IGW_QUOTA: "vpc",
    f"{GROUPS['cpu']} for cluster usage": "sagemaker",
    f"{GROUPS['gpu']} for cluster usage": "sagemaker",
    "Total number of instances allowed across SageMaker HyperPod clusters": "sagemaker",
    P_QUOTA: "ec2",
}
BUCKET_QUOTA = (
    "General purpose buckets",
    "s3",
)  # read when Service Quotas names it; the default is 10,000, never tight


def nat_max_az(nats: list[dict], zones: dict[str, str]) -> int:
    """The most live NAT gateways in any one AZ (pure): `zones` maps each NAT's subnet to its AZ."""
    from collections import Counter

    return max(Counter(zones.get(n["SubnetId"]) for n in nats).values(), default=0)


def _count(client, op: str, key: str, **kw) -> list:
    return [x for page in client.get_paginator(op).paginate(**kw) for x in page[key]]


def _tool(name: str) -> str | None:
    try:
        r = subprocess.run([name, *VERSION_ARGS[name]], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = (r.stdout or r.stderr).strip().splitlines()
    return line[0][:80] if r.returncode == 0 and line else None


def inventory(session) -> dict:
    """Step 2's reads (read-only): counts and quotas, and whether a frame of ours is left. Never a name or ID of
    anyone else's resource: other HyperPod clusters are counted from ListClusters, never described."""
    sm, eks, ec2, cfn = (session.client(c) for c in ("sagemaker", "eks", "ec2", "cloudformation"))
    hp = [c["ClusterName"] for c in _count(sm, "list_clusters", "ClusterSummaries")]
    ek = _count(eks, "list_clusters", "clusters")
    alive = [
        s["StackName"] for s in _count(cfn, "list_stacks", "StackSummaries") if s["StackStatus"] != "DELETE_COMPLETE"
    ]
    buckets = [b["Name"] for b in _count(session.client("s3"), "list_buckets", "Buckets")]  # counted, never shown
    nats = [n for n in _count(ec2, "describe_nat_gateways", "NatGateways") if n["State"] in {"pending", "available"}]
    zones = (
        {
            s["SubnetId"]: s["AvailabilityZone"]
            for s in ec2.describe_subnets(SubnetIds=sorted({n["SubnetId"] for n in nats}))["Subnets"]
        }
        if nats
        else {}
    )
    sq = session.client("service-quotas")
    quotas = {}
    for name, service in [*QUOTAS.items(), BUCKET_QUOTA]:
        codes = [
            q["QuotaCode"]
            for q in _count(sq, "list_service_quotas", "Quotas", ServiceCode=service)
            if q["QuotaName"] == name
        ]
        if len(codes) == 1:
            quotas[name] = sq.get_service_quota(ServiceCode=service, QuotaCode=codes[0])["Quota"]["Value"]
    return {
        "account_pinned": True,
        "region": session.region_name,
        "hyperpod_clusters": len(hp),
        "leftover_hyperpod": any(FRAME_RE.fullmatch(n) for n in hp),
        "eks_clusters": len(ek),
        "leftover_eks": any(FRAME_RE.fullmatch(n) for n in ek),
        "vpcs": len(_count(ec2, "describe_vpcs", "Vpcs")),
        "eips": len(ec2.describe_addresses()["Addresses"]),
        "nat_gateways_max_az": nat_max_az(nats, zones),
        "internet_gateways": len(_count(ec2, "describe_internet_gateways", "InternetGateways")),
        "network_interfaces": len(_count(ec2, "describe_network_interfaces", "NetworkInterfaces")),
        "leftover_stacks": sum(bool(FRAME_RE.fullmatch(n)) for n in alive),
        "buckets": len(buckets),
        "leftover_buckets": sum(bool(FRAME_RE.fullmatch(b.removeprefix("sagemaker-"))) for b in buckets),
        "quotas": quotas,
        "tools": {t: _tool(t) for t in TOOLS},
    }


# --- the frame ----------------------------------------------------------------------------------------------------


class Frame:
    """One session's cluster, made by the product (M4d Task 11). `up` files `gpubox cluster create` and approves it on
    a pty, holds `gpubox cluster tunnel` open, then runs the test-only steps; `down` always ends in `gpubox cluster
    delete` and the reaper. The session's wall clock (HP_SESSION_S) and the GPU group's (HP_GPU_S) are timers in this
    process: past them it interrupts itself (pytest then tears down) or deletes the GPU group. A detached watchdog in
    its own session (its PID and start time in <work>/watchdog.json) reaps the run WATCHDOG_S after up() starts,
    whatever became of this process; down() stops it once the reaper has taken everything. On any abnormal exit the
    main session's first action is still `python -m tests.reaper.reap --run <run> --apply`, then `--verify`."""

    def __init__(
        self, work: Path, *, run: str | None = None, gpu: bool = False, hyperpod: bool = True, ladder: bool = False
    ) -> None:
        from tests.integration.aws import t2
        from tests.reaper import reap
        from tests.spike import sm

        if sm.REGION != REGION or testenv.get("AWS_REGION", REGION) != REGION:
            raise RuntimeError(f"the HyperPod frame runs in {REGION} only: set GPUBOX_AWS_REGION and AWS_REGION")
        self.s = sm.session()  # the STS pin to GPUBOX_AWS_ACCOUNT, before any other call
        self.work, self.run, self.gpu = work, run or kh.new_run(), gpu
        # M4e: `hyperpod` False is make test-cluster's plain Auto Mode cluster (its GPU the gpubox-gpu pool's p4d);
        # `ladder` the --hyperpod cluster made with no add-ons (spec.ADDONS_SWITCH), which test_ladder adds
        self.hyperpod, self.ladder = hyperpod, ladder
        # GPUBOX_TEST_HYPERPOD_MIG (test_mig.py's session alone): the GPU group created with --mig <config>
        self.mig = testenv.get("GPUBOX_TEST_HYPERPOD_MIG", "")
        self.gpu_added = False  # the ladder's session adds its g5 group only for the GPU module (add_gpu)
        self.bucket = reap.harness_bucket(sm.ACCOUNT)
        self.times: dict[str, float] = {}
        self.facts: dict = {}
        self.out: dict = {}
        self.dep: str | None = None  # the cluster's deployment ID, once the create is filed
        self.name = ""  # gpubox-<dep>: the stack, the EKS cluster and the HyperPod cluster
        self.hp_arn = ""
        self.cluster: kh.Cluster | None = None
        self.tunnel: subprocess.Popen | None = None
        self.s3_roles: list[str] = []  # the S3-mode apps' Pod Identity roles, recorded before their create-role
        self.quota_id: str | None = None
        self.held = contextlib.ExitStack()  # the tier's locks, held until the cluster is gone
        self.timers: list[threading.Timer] = []
        self.watchdogs: list[subprocess.Popen] = []
        self.stopping = threading.Event()  # set by down(): a drop_gpu still waiting returns rather than interrupting
        config = t2.write_config(work / "aws-config", testenv.aws_config())
        files = {"AWS_CONFIG_FILE": str(config), "AWS_SHARED_CREDENTIALS_FILE": str(testenv.aws_credentials_file())}
        self.profile, self.files = sm.ADMIN_PROFILE, files
        self.env = kh._aws_env(
            work, {"AWS_PROFILE": sm.ADMIN_PROFILE, **files, "AWS_REGION": REGION, "AWS_DEFAULT_REGION": REGION}
        )
        # gpubox as the person runs it: its own HOME, whose [aws] profile is the admin test profile (ruling 57)
        home = work / "home"
        (home / ".gpubox").mkdir(parents=True, mode=0o700)
        (home / ".gpubox" / "config.toml").write_text(
            f'[aws]\nprofile = "{sm.ADMIN_PROFILE}"\nregion = "{REGION}"\nstack = "gpubox"\n', encoding="utf-8"
        )
        self.g = t2.T2(home=home, tmp=work, config=config, admin=self.s)

    def _kubectl(self, *args: str) -> dict:
        assert self.cluster is not None
        try:
            return json.loads(
                kh._run(
                    [
                        kh.KUBECTL,
                        f"--kubeconfig={self.cluster.kubeconfig}",
                        f"--context={self.cluster.admin_context}",
                        *args,
                        "--output=json",
                    ],
                    env=self.env,
                ).stdout
            )
        except RuntimeError as e:
            if CONNECT_ERROR.search(str(e)):
                self.tunnel_failure(str(e))
            raise

    def tunnel_failure(self, error: str) -> None:
        """Once per run, when kubectl through the tunnel can't connect (try 1: the SSM session stayed Connected, and
        whether the session stalled or the host's path to the API broke wasn't known): the host's SSM sessions and
        instance status, whether the tunnel's process lives, both logs' tails, and a second tunnel's kubectl version.
        Scrubbed into facts["tunnel_failure"]; each read on its own, so one failure keeps the rest."""
        if "tunnel_failure" in self.facts:
            return
        self.facts["tunnel_failure"] = {}
        from tests.spike import m4e_probe as mp

        got: dict = {"error": error[-400:], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        host = self.out.get("SsmInstanceId", "")

        def read(key: str, fn) -> None:
            try:
                got[key] = fn()
            except Exception as e:  # evidence for a failure already under way
                got[key] = f"{type(e).__name__} {e}"[:400]

        ssm, ec2 = self.s.client("ssm"), self.s.client("ec2")
        read(
            "ssm_sessions",
            lambda: {
                state: [
                    {k: str(x.get(k)) for k in ("Status", "StartDate", "EndDate")}
                    for x in ssm.describe_sessions(State=state, Filters=[{"key": "Target", "value": host}])["Sessions"]
                ]
                for state in ("Active", "History")
            },
        )
        read(
            "instance_status",
            lambda: [
                {
                    "state": x["InstanceState"]["Name"],
                    "system": x["SystemStatus"]["Status"],
                    "instance": x["InstanceStatus"]["Status"],
                }
                for x in ec2.describe_instance_status(InstanceIds=[host], IncludeAllInstances=True)["InstanceStatuses"]
            ],
        )
        got["tunnel_alive"] = self.tunnel is not None and self.tunnel.poll() is None
        # the CLI's own output, and the forward's (aws ssm and its session-manager-plugin, stdout and stderr)
        logs = {
            "tunnel_out": self.work / "tunnel.out",
            "tunnel_log": self.g.home / ".gpubox" / "deployments" / str(self.dep) / "tunnel.log",
        }
        for key, path in logs.items():
            read(key, lambda path=path: log_tail(path.read_text(encoding="utf-8", errors="replace")))
        read("probe", self._probe_tunnel)
        self.facts["tunnel_failure"] = mp.scrub(got)

    def _probe_tunnel(self) -> dict:
        """A second SSM forward to the same API on another free port, and `kubectl version` through it: it answers when
        the host's path to the API still works (so the first session stalled); stopped by its own handle."""
        assert self.cluster is not None
        port, log = tunnel.free_port(), self.work / "tunnel-probe.log"
        p = tunnel.start(
            instance=self.out["SsmInstanceId"],
            host=self.out["EksEndpointHost"],
            port=port,
            region=REGION,
            env=self.env,
            log=log,
        )
        try:
            path = self.work / "kubeconfig-probe"
            text = self.cluster.kubeconfig.read_text(encoding="utf-8")
            kh._private(path, text.replace(f"127.0.0.1:{self.out['Port']}", f"127.0.0.1:{port}").encode())
            r = kh._run(
                [
                    kh.KUBECTL,
                    f"--kubeconfig={path}",
                    f"--context={self.cluster.admin_context}",
                    "version",
                    "--output=json",
                    f"--request-timeout={PROBE_S}s",
                ],
                env=self.env,
                check=False,
                timeout=PROBE_S + 30,
            )
            if r.returncode == 0:
                return {"ok": True, "server": json.loads(r.stdout)["serverVersion"]["gitVersion"]}
            return {
                "ok": False,
                "error": r.stderr.decode(errors="replace").strip()[-400:],
                "log": log_tail(log.read_text(encoding="utf-8", errors="replace")),
            }
        finally:
            tunnel.stop(p)

    @property
    def gpu_group(self) -> bool:
        """Whether the cluster has (or is created with) the g5 group: the HyperPod GPU session's, from the create, or
        with the ladder from add_gpu on, so the g5 never bills through the ladder."""
        return self.gpu and self.hyperpod and (not self.ladder or self.gpu_added)

    def _timed(self, step: str, fn) -> None:
        t = time.monotonic()
        fn()
        self.times[step] = round(time.monotonic() - t, 1)

    def _timer(self, seconds: float, fn, *args) -> None:
        t = threading.Timer(seconds, fn, args)
        t.daemon = True
        t.start()
        self.timers.append(t)

    def _start_watchdog(self) -> None:
        """The reap watchdog, and in the GPU session the GPU one, each detached in its own session (PIDs in
        <work>/watchdog.json)."""
        log = (self.work / "watchdog.log").open("ab")
        argvs = [watchdog_argv(testenv.REPO, sys.executable, self.run)]
        if self.gpu_group:  # the g5 group bills from its launch; the p4d only while a worker runs
            argvs.append(watchdog_argv(testenv.REPO, sys.executable, self.run, GPU_WATCHDOG_S, gpu=True))
        for argv in argvs:
            self.watchdogs.append(
                subprocess.Popen(
                    argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            )
        doc = {
            "pids": [w.pid for w in self.watchdogs],
            "run": self.run,
            "fires_after_s": WATCHDOG_S,
            "gpu_fires_after_s": GPU_WATCHDOG_S if self.gpu_group else None,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (self.work / "watchdog.json").write_text(json.dumps(doc), encoding="utf-8")

    def create_args(self) -> list[str]:
        """The create the tier asks for (pure). The plain Auto Mode cluster: the GPU pools (no cap; the tests' [eks]
        node_selector names AUTO_GPU, so only a p4d launches) or none. The HyperPod one: groups 2 x the cpu group and,
        with the GPU session, the g5; task governance on; no Auto Mode GPU pool. The GPU pools launch into the .env's
        GPUBOX_TEST_CAPACITY_RESERVATION first when it names one."""
        if not self.hyperpod:
            cr = testenv.get("GPUBOX_TEST_CAPACITY_RESERVATION") if self.gpu else ""
            return [
                "cluster",
                "create",
                "--name",
                f"test-{self.run}",
                *([] if self.gpu else ["--no-gpu"]),
                *(["--capacity-reservation", cr] if cr else []),
            ]
        return [
            "cluster",
            "create",
            "--name",
            f"test-{self.run}",
            "--no-gpu",
            "--hyperpod",
            f"{GROUPS['cpu']}:2",
            *(["--hyperpod", f"{GROUPS['gpu']}:1"] if self.gpu_group else []),
            *(["--mig", self.mig] if self.mig and self.gpu_group else []),
            "--task-governance",
        ]

    def _deployment(self) -> str | None:
        """The cluster's deployment ID from the test HOME's index (create added it before filing the plan)."""
        path = self.g.home / ".gpubox" / "index.json"
        deps = json.loads(path.read_text(encoding="utf-8"))["deployments"] if path.is_file() else {}
        return next((d for d, e in deps.items() if e.get("target") == "cluster"), None)

    def _settings(self) -> dict:
        from gpubox.ledger import Ledger

        return Ledger(self.g.home / ".gpubox" / "deployments" / str(self.dep) / "ledger.ndjson").replay().settings

    def up(self) -> None:
        """The watchdog and the session timer, the GPU group's timer, `gpubox cluster create` approved on a pty, the
        tunnel, the kubeconfig, then the test-only steps: the team's compute allocation and the room check."""
        self._start_watchdog()
        self._timer(HP_SESSION_S, os.kill, os.getpid(), signal.SIGINT)
        if self.gpu_group:
            self._timer(HP_GPU_S, self.drop_gpu)
        self._timed("create", self._create)
        self._timed("tunnel", self._tunnel)
        if self.hyperpod and not self.ladder:  # the ladder's nodes (and Kueue) run only once it added the add-ons
            self._timed("task_governance", self._compute_quota)
            self._timed("room", self._room)

    def _create(self) -> None:
        code, out = self.g.pty(*self.create_args(), timeout=CREATE_S)
        (self.work / "create.out").write_text(out, encoding="utf-8")  # this run's own names: never the test output
        self.dep = self._deployment()
        if code != 0 or self.dep is None:
            raise RuntimeError(f"gpubox cluster create exited {code} (its output: {self.work / 'create.out'})")
        self.name = spec.names(self.dep)["hyperpod"]
        settings = self._settings()
        self.hp_arn = settings.get("hyperpod_arn", "")  # none on a plain Auto Mode cluster
        stack = self.s.client("cloudformation").describe_stacks(StackName=self.name)["Stacks"][0]
        self.out = {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}
        self.out.update(EksArn=settings["eks_arn"], Port=int(settings["tunnel_port"]))

    def _tunnel(self) -> None:
        """`gpubox cluster tunnel` for the session in its own process group, then this run's kubeconfig: gpubox's own
        file's entry, copied 0600 into the session's directory (never ~/.kube/config)."""
        log = (self.work / "tunnel.out").open("ab")
        self.tunnel = subprocess.Popen(
            [sys.executable, "-m", "gpubox", "cluster", "tunnel", "-d", str(self.dep)],
            cwd=testenv.REPO,
            env=self.g.env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        end = time.monotonic() + 120
        while not tunnel.up(self.out["Port"]):
            if self.tunnel.poll() is not None or time.monotonic() > end:
                raise RuntimeError(f"gpubox cluster tunnel didn't come up (its output: {self.work / 'tunnel.out'})")
            time.sleep(1)
        own = yaml.safe_load((self.g.home / ".gpubox" / "kubeconfig").read_text(encoding="utf-8"))
        # ruling 56: ~/.kube/config is never written (kubectl's own discovery cache, ~/.kube/cache/, may be there)
        assert "current-context" not in own and not (self.g.home / ".kube" / "config").exists()
        path = self.work / "kubeconfig"
        kh._private(path, json.dumps({**own, "current-context": self.out["EksArn"]}).encode())
        self.cluster = kh.frame_cluster(self.work, path, self.out["EksArn"], env=self.env)
        self.facts["kubernetes"] = self._kubectl("version")["serverVersion"]["gitVersion"]

    def _compute_quota(self) -> None:
        """The team `gpubox-test`'s allocation on the cluster's groups (test-only: allocations are an admin's)."""
        made = self.s.client("sagemaker").create_compute_quota(
            **compute_quota_request(self.run, self.hp_arn, gpu=self.gpu_group)
        )
        self.quota_id = made["ComputeQuotaId"]
        end = time.monotonic() + 600
        while (q := self.s.client("sagemaker").describe_compute_quota(ComputeQuotaId=self.quota_id))["Status"] in {
            "Creating",
            "Updating",
        } and time.monotonic() < end:
            time.sleep(10)
        if q["Status"] not in {"Created", "Updated"}:  # try 2: CreateFailed on a cluster with no add-ons yet
            raise RuntimeError(f"the compute quota is {q['Status']}: {q.get('FailureReason') or 'no reason given'}")

    def rooms(self) -> dict[str, dict]:
        out = {}
        for n in _ready(self._kubectl("get", "nodes")["items"]):
            pods = self._kubectl(
                "get", "pods", "--all-namespaces", f"--field-selector=spec.nodeName={n['metadata']['name']}"
            )
            out[n["metadata"]["name"]] = {
                "type": n["metadata"]["labels"].get(spec.INSTANCE_LABEL),
                "left": room(n, pods["items"]),
            }
        return out

    def _room(self) -> None:
        """The $0 check before any deploy: each CPU node holds a worker (one holds the head), and with the GPU session
        the GPU node holds the GPU worker."""
        rooms = self.rooms()
        self.facts["room"] = list(rooms.values())
        by_type: dict[str, list[dict]] = {}
        for r in rooms.values():
            by_type.setdefault(r["type"], []).append(r["left"])
        short = [s for left in by_type.get(GROUPS["cpu"], []) for s in fits(left, NEEDS["worker"])]
        if len(by_type.get(GROUPS["cpu"], [])) < 2:
            short.append(f"{len(by_type.get(GROUPS['cpu'], []))} Ready {GROUPS['cpu']} nodes, 2 needed")
        if self.gpu_group:
            gpu = by_type.get(GROUPS["gpu"], [])
            short += fits(gpu[0], NEEDS["worker_gpu"]) if gpu else [f"no Ready {GROUPS['gpu']} node"]
        if short:
            raise RuntimeError(f"the nodes can't hold what gpubox will put there: {short} (see facts['room'])")

    def add_gpu(self) -> None:
        """The ladder session's g5 group, added to this same cluster for the GPU module only (M4c's add_gpu):
        UpdateCluster, then HP_GPU_S and the detached GPU watchdog start as the call returns (the g5 bills from its
        launch), then its node Ready with its GPU allocatable (at most 45 min), the team's compute allocation gains
        the g5, and the room check. `gpubox cluster delete`'s DeleteCluster takes the group with the cluster; the
        reaper's frame kinds are unchanged."""
        t = time.monotonic()
        doc = json.loads((self.g.home / ".gpubox" / "deployments" / str(self.dep) / "cluster.json").read_text())
        sm = self.s.client("sagemaker")
        sm.update_cluster(**gpu_group_request(str(self.dep), doc, self.out))
        self.gpu_added = True
        self._timer(HP_GPU_S, self.drop_gpu)
        log = (self.work / "watchdog.log").open("ab")
        self.watchdogs.append(
            subprocess.Popen(
                watchdog_argv(testenv.REPO, sys.executable, self.run, GPU_WATCHDOG_S, gpu=True),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        end = time.monotonic() + 2700
        while not spec.gpus_ready(self._kubectl("get", "nodes")["items"], GROUPS["gpu"], 1):
            info = sm.describe_cluster(ClusterName=self.name)
            if info["ClusterStatus"] in spec.CLUSTER_FAILED or time.monotonic() > end:
                # with the bare message, run 1 of the GPU module (2026-11-26) ended with no reason at all, and the
                # cluster was already deleted: name the group's counts and the node's own status here instead
                raise RuntimeError(
                    f"the added GPU group's node wasn't Ready with its GPU within 45 min: {self._gpu_why(info)}"
                )
            time.sleep(30)
        if self.quota_id:  # task governance's GPU part: the gpubox-test team's allocation includes the g5
            version = sm.describe_compute_quota(ComputeQuotaId=self.quota_id)["ComputeQuotaVersion"]
            config = compute_quota_request(self.run, self.hp_arn, gpu=True)["ComputeQuotaConfig"]
            sm.update_compute_quota(ComputeQuotaId=self.quota_id, TargetVersion=version, ComputeQuotaConfig=config)
        self._room()
        self.times["add_gpu"] = round(time.monotonic() - t, 1)

    def _gpu_why(self, info: dict) -> str:
        """Why the GPU group holds no Ready node, for add_gpu's error: the cluster's status and failure, the group's
        counts, and each node's own InstanceStatus, whose message carries the reason EC2 gives (no capacity, a
        lifecycle script that failed). No instance ID, because the message reaches the test log."""
        group = next((g for g in info.get("InstanceGroups") or [] if g.get("InstanceGroupName") == GPU_GROUP), {})
        nodes: list[str] = []
        with contextlib.suppress(Exception):  # a diagnostic never replaces the failure it explains
            summaries = self.s.client("sagemaker").list_cluster_nodes(
                ClusterName=self.name, InstanceGroupNameContains=GPU_GROUP
            )["ClusterNodeSummaries"]
            nodes = [
                f"{(n.get('InstanceStatus') or {}).get('Status')} {(n.get('InstanceStatus') or {}).get('Message', '')}".strip()
                for n in summaries
            ]
        return (
            f"cluster {info['ClusterStatus']} {info.get('FailureMessage', '')}, group {group.get('Status')} "
            f"{group.get('CurrentCount')}/{group.get('TargetCount')}, nodes {nodes or 'none'}"
        )

    def drop_gpu(self) -> None:
        """The GPU group deleted (HP_GPU_S reached): retried, and when it still fails the session interrupts itself, so
        teardown deletes the whole cluster rather than the g5 billing on (review I2)."""
        sm = self.s.client("sagemaker")
        if self.name and retry(lambda: sm.update_cluster(ClusterName=self.name, InstanceGroupsToDelete=[GPU_GROUP])):
            end = time.monotonic() + 1200  # an accepted delete can still fail behind the scenes (re-review)
            while time.monotonic() < end and not self.stopping.is_set():
                try:
                    groups = sm.describe_cluster(ClusterName=self.name)["InstanceGroups"]
                except Exception:  # a failed read is retried, and the deadline still interrupts
                    groups = [{"InstanceGroupName": GPU_GROUP}]
                if not any(g["InstanceGroupName"] == GPU_GROUP for g in groups):
                    return
                time.sleep(60)
        self._interrupt()

    def _interrupt(self) -> None:
        """SIGINT to this session, unless down() has begun: it deletes the whole cluster anyway (final review M6)."""
        if not self.stopping.is_set():
            os.kill(os.getpid(), signal.SIGINT)

    def _drop_namespace(self) -> None:
        if self.cluster is not None and (doc := kh.namespace_doc(self.cluster)) and kh.owned(doc, self.run) == "ours":
            kh.delete_namespace(self.cluster, doc["metadata"]["uid"], self.run)

    def _drop_s3_role(self) -> None:
        """The S3-mode apps' Pod Identity roles by the names the tests recorded (pod_identity), whatever their tags
        (review M6): bootstrap's create-role adds none, so a session killed before tag-role leaves one the reaper can't
        see. A role's name is gpubox-eks-<deployment>, and init picks the deployment's ID (2026-10-30: the tests' `-d
        hp-<run>-s3` was never one, and 58 roles leaked past the old exact names)."""
        iam = self.s.client("iam")
        for name in (*self.s3_roles, ladder_role(self.run)):
            try:
                for p in iam.list_role_policies(RoleName=name)["PolicyNames"]:
                    iam.delete_role_policy(RoleName=name, PolicyName=p)
                for p in iam.list_attached_role_policies(RoleName=name)["AttachedPolicies"]:
                    iam.detach_role_policy(RoleName=name, PolicyArn=p["PolicyArn"])
                iam.delete_role(RoleName=name)
            except iam.exceptions.NoSuchEntityException:
                pass

    def _stop_tunnel(self) -> None:
        if self.tunnel is not None and self.tunnel.poll() is None:
            os.killpg(self.tunnel.pid, signal.SIGTERM)  # only the process group this driver started
            self.tunnel.wait(timeout=30)

    def _delete(self) -> None:
        """`gpubox cluster delete`, approved on a pty; its receipt goes to <work>/delete.out (this run's names)."""
        self.dep = self.dep or self._deployment()
        if self.dep is None:
            return  # nothing was filed: the reaper still sweeps the run
        code, out = self.g.pty("cluster", "delete", "-d", self.dep, timeout=DELETE_S)
        (self.work / "delete.out").write_text(out, encoding="utf-8")
        if code != 0:
            raise RuntimeError(f"gpubox cluster delete exited {code} (its output: {self.work / 'delete.out'})")
        # trial 16: its plan says what goes with the stack: the helm release, the kubeconfig entry, the namespaces made
        words = " ".join(out.split())  # the pty wraps lines
        need = ["helm release kuberay-operator", "~/.gpubox/kubeconfig entry"]
        need += [f"namespace {n} on this cluster goes with it" for n in self.facts.get("gpubox_made_namespaces", [])]
        if gone := [x for x in need if x not in words]:
            raise RuntimeError(f"the cluster delete's plan doesn't say {gone} (its output: {self.work / 'delete.out'})")
        # the delete again (it resumes from what is left: here nothing) and status after it, as a person retries
        again, out = self.g.pty("cluster", "delete", "-d", self.dep, timeout=900)
        (self.work / "delete-again.out").write_text(out, encoding="utf-8")
        st = self.g.cli("status", "-d", self.dep, "--json", timeout=300)
        after = json.loads(st.stdout or b"{}") or {}
        self.facts["after_delete"] = {
            "delete_again": again,
            "status": after.get("state"),
            "context": "context" in after,
        }
        if after.get("state") != "deleted" or "context" in after:  # trial 16: no stale context once it is gone
            raise RuntimeError(
                f"gpubox status after the cluster delete: {after.get('state')}, context kept: {'context' in after}"
            )
        if again != 0:
            raise RuntimeError(
                f"a second gpubox cluster delete exited {again} (its output: {self.work / 'delete-again.out'})"
            )

    def down(self) -> None:
        """The harness's part of teardown, then `gpubox cluster delete`, then the reaper for this run, whatever failed
        before it."""
        errors = []
        self.stopping.set()  # first: a drop_gpu still waiting returns rather than interrupting the steps below
        try:
            for t in self.timers:
                t.cancel()
            for step in (self._drop_namespace, self._drop_s3_role, self._stop_tunnel, self._delete, self._nat_gone):
                try:
                    self._timed(step.__name__.strip("_"), step)
                except Exception as e:
                    errors.append(f"{step.__name__}: {e}")
        finally:  # a Ctrl-C in the steps above still reaps the run
            t = time.monotonic()
            code = self._reap()
            self.times["reap"] = round(time.monotonic() - t, 1)
            if code:
                err = (self.work / "reap.err").read_text(encoding="utf-8", errors="replace")[-kh.TAIL :]
                errors.append(f"reap --run {self.run} --apply exited {code} (the watchdog stays as a backstop): {err}")
            else:
                for w in self.watchdogs:
                    if w.poll() is None:
                        os.killpg(w.pid, signal.SIGTERM)  # the group this driver started, by its recorded PID
        if errors:
            raise RuntimeError("; ".join(errors))

    def _nat_gone(self) -> None:
        """The NAT network's billing parts gone with the stack: no live NAT gateway or Elastic IP tagged with this run
        (the reaper's --verify then finds none either)."""
        ec2, app = self.s.client("ec2"), f"test-{self.run}"
        nats = [
            n
            for n in _count(
                ec2, "describe_nat_gateways", "NatGateways", Filter=[{"Name": "tag:gpubox:app", "Values": [app]}]
            )
            if n["State"] not in {"deleted", "failed"}
        ]
        ips = ec2.describe_addresses(Filters=[{"Name": "tag:gpubox:app", "Values": [app]}])["Addresses"]
        self.facts["nat_after_delete"] = {"nat_gateways": len(nats), "elastic_ips": len(ips)}
        if nats or ips:
            raise RuntimeError(
                f"after gpubox cluster delete: {len(nats)} NAT gateway(s), {len(ips)} Elastic IP(s) left"
            )

    def _reap(self) -> int:
        """The reaper for this run in its own session, so a Ctrl-C can't kill it mid-delete (review I3); its output
        (this run's own ARNs) goes to <work>/reap.json, never the test output."""
        with (self.work / "reap.json").open("wb") as out, (self.work / "reap.err").open("wb") as err:
            p = subprocess.Popen(
                [sys.executable, "-m", "tests.reaper.reap", "--run", self.run, "--apply"],
                cwd=testenv.REPO,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            while True:
                try:
                    return p.wait()
                except KeyboardInterrupt:
                    print(f"hyperpod frame: the reaper for {self.run} is deleting; waiting for it", file=sys.stderr)


def _ready(nodes: list[dict]) -> list[dict]:
    return [n for n in nodes if any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"]["conditions"])]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tests.harness.hyperpod_frame")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--inventory", action="store_true", help="Step 2's read-only inventory: counts and quotas")
    g.add_argument("--drop-gpu", metavar="RUN", help="the GPU watchdog: delete the run's own cluster's group gpu")
    ap.add_argument("--gpu", action="store_true", help="with --inventory: check run 2's needs too")
    ap.add_argument("--auto", action="store_true", help="with --inventory: make test-cluster's needs (no HyperPod)")
    a = ap.parse_args(argv)
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)  # the test account's .env, as tests/conftest.py loads it
    if a.drop_gpu:
        return drop_gpu_of(a.drop_gpu)
    from tests.spike import sm

    if sm.REGION != REGION or testenv.get("AWS_REGION", REGION) != REGION:
        print(f"inventory: set GPUBOX_AWS_REGION={REGION} AWS_REGION={REGION}", file=sys.stderr)
        return 2
    inv = inventory(sm.session())  # the STS pin first
    found = stops(inv, gpu=a.gpu, hyperpod=not a.auto)
    print(json.dumps({**inv, "stops": found}, indent=2))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

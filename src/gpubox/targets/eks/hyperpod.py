"""SageMaker HyperPod clusters that orchestrate the context's EKS cluster (M4c, rulings 19 and 40-44): read-only
calls under the person's own AWS session, and pure functions over the API's own response dicts. gpubox makes no
HyperPod write, and never imports the `hyp` CLI."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox import config, instances
from gpubox.errors import GpuboxError
from gpubox.targets import aws_session
from gpubox.targets.eks import hardware, render
from gpubox.targets.eks.kube import region_of

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from gpubox.config import AppConfig
    from gpubox.ledger import LedgerState

READS = ("sagemaker:ListClusters", "sagemaker:DescribeCluster", "sagemaker:ListClusterNodes")
LIVE = frozenset({"InService", "Updating", "SystemUpdating"})  # DescribeCluster's ClusterStatus that serves pods
# The HyperPod Inference Add-on (M4d Task 10; research 2026-10-26-hyperpod-inference-addon.md): its CRD and namespace
ADDON_CRD = "inferenceendpointconfigs.inference.sagemaker.aws.amazon.com"
ADDON_NS = "hyperpod-inference-system"
ADDON_IMAGE = "hyperpod-inference-operator"  # the manager container's repository (the chart's values.yaml)
READ_CONFIG = aws_session.QUICK_READ  # plan, status, doctor: an unreachable API must not stall them (review I6)
PIN_CONFIG = aws_session.CONFIG  # before a write: retry, then fail closed


@dataclass(frozen=True)
class Group:
    name: str
    types: tuple[str, ...]
    running: dict[str, int]  # its Running nodes by their own InstanceType (a flexible group mixes types)
    taints: tuple[dict, ...]  # KubernetesConfig.CurrentTaints, as the API gives them


@dataclass(frozen=True)
class HyperPod:
    arn: str
    name: str
    status: str
    karpenter: bool
    groups: tuple[Group, ...]
    auto_head: bool = (
        False  # M4e ruling 66: its EKS cluster runs Auto Mode's general-purpose pool, so the head goes there
    )

    def live(self) -> HyperPod:
        """The found cluster, refused unless its ClusterStatus serves pods (LIVE)."""
        if self.status not in LIVE:
            raise GpuboxError(
                "preflight",
                "hyperpod-not-in-service",
                f"HyperPod cluster {self.name}, which runs this EKS cluster, is {self.status}",
                "retry once it is InService",
            )
        return self

    def pools(self) -> dict[str, list[Group]]:
        """The groups by instance type: groups that share a type are one pool."""
        out: dict[str, list[Group]] = {}
        for g in self.groups:
            for t in g.types:
                out.setdefault(t, []).append(g)
        return out

    def _pool(self, itype: str, groups: list[Group], tolerations: list[dict]) -> tuple[int, str | None]:
        """(the running `itype` nodes of the groups whose every taint is tolerated, why none of them is usable)."""
        ok = [g for g in groups if all(tolerated(x, tolerations) for x in g.taints)]
        if not ok:
            first = next(x for g in groups for x in g.taints if not tolerated(x, tolerations))
            return 0, f"tainted {_shown(first)}: add it to [eks] tolerations if your team may use this group"
        running = sum(g.running.get(itype, 0) for g in ok)
        return running, None if self.karpenter or running else "no running node and no autoscaling"

    def health_of(self, itype: str | None, nodes: list[dict]) -> dict:
        """`gpubox status`'s HyperPod entry (pure): the groups of the worker's instance type and their nodes of that type,
        counted by InstanceStatus.Status (every group and node when the worker names no type)."""
        groups = [g.name for g in self.groups if itype is None or itype in g.types]
        counted = Counter(
            (n.get("InstanceStatus") or {}).get("Status", "?")
            for n in nodes
            if n.get("InstanceGroupName") in groups and (itype is None or n.get("InstanceType") == itype)
        )
        return {"cluster": self.name, "group": ", ".join(groups), "type": itype, "nodes": dict(counted)}

    def pick_worker(
        self,
        *,
        gpu: bool,
        tolerations: list[dict],
        fits: Callable[[str], str | None],
        rate: Callable[[str], float | None],
        want: str | None = None,
    ) -> tuple[str, int]:
        """Ruling 42's worker pick (pure): (the cheapest usable, fitting, tolerated amd64 hosting-catalog type of the right
        kind, then the one with the most running nodes; its tolerated pool's running nodes). `want` ([eks]
        node_selector's type, with or without ml.) narrows it. `tolerations`: what the worker will carry ([eks]
        tolerations, and GPU_TOLERATION on a GPU worker). `fits`: the type's first plain-EKS refusal, None if it fits."""
        want = want if want is None or want.startswith("ml.") else f"ml.{want}"
        ok, reasons, rows = [], [], instances.load()
        for t, groups in sorted(self.pools().items()):
            if want and t != want:
                continue
            row = rows.get(t)
            running, unusable = self._pool(t, groups, tolerations)
            why = (
                "not in gpubox's hosting catalog"
                if row is None
                else "not amd64"
                if row.arch != "amd64"
                else ("a CPU type" if gpu else "a GPU type")
                if bool(row.gpu) != gpu
                else "too small for the worker"
                if not gpu and not _holds((row.vcpu, row.memory_gib), WORKER_NEEDS)
                else unusable or fits(t)
            )
            if why:
                reasons.append(f"{t}: {why}")
            else:
                ok.append(_ranked(t, running, rate, (instances.gpu_count(t), rows[t].vcpu)))
        if not ok:
            raise _no(
                "hyperpod-no-group",
                self,
                "the worker",
                reasons or [f"{want}: no group has it"],
                "add an instance group that fits, tolerate its taints in [eks] tolerations, or name one of the "
                f"cluster's types in [eks] node_selector ({hardware.INSTANCE_LABEL})",
            )
        return min(ok)[4:]

    def pick_head(
        self,
        *,
        rate: Callable[[str], float | None],
        workers: int = 1,
        llm: bool = False,
        eks: config.EksConfig | None = None,
    ) -> tuple[str, int]:
        """Ruling 42's head pick (pure): (the cheapest usable untainted amd64 CPU type that holds head_needs(`workers`),
        its running nodes)."""
        needs = head_needs(workers, llm=llm, eks=eks)
        ok, reasons = [], []
        for t, groups in sorted(self.pools().items()):
            shape = hardware.cpu_amd64(t)
            running, unusable = self._pool(t, groups, [])  # the head tolerates nothing
            why = (
                "not an amd64 CPU type gpubox knows"
                if shape is None
                else "too small for the head"
                if not _holds(shape, needs)
                else unusable
            )
            if why or shape is None:  # shape None always has a why
                reasons.append(f"{t}: {why}")
            else:
                ok.append(_ranked(t, running, rate, (0, shape[0])))
        if not ok:
            cpu, gib = (math.ceil(n / instances.CPU_USABLE) for n in needs)  # the instance whose usable share holds it
            raise _no(
                "hyperpod-no-head-group",
                self,
                f"the Ray head ({needs[0]:g} CPU and {needs[1]:g} GiB with the autoscaler's container)",
                reasons,
                f"the cluster needs an untainted amd64 CPU instance group of at "
                f"least {cpu} vCPUs and {gib} GiB for the Ray head (ask your cluster admin), or set a smaller [eks] "
                "head_cpu or head_memory (the plan warns eks-head-small)",
            )
        return min(ok)[4:]


def orchestrates(described: dict, eks_arn: str) -> bool:
    return ((described.get("Orchestrator") or {}).get("Eks") or {}).get("ClusterArn") == eks_arn


def autoscaled(described: dict) -> bool:
    a = described.get("AutoScaling") or {}
    return (a.get("Mode"), a.get("AutoScalerType"), a.get("Status")) == ("Enable", "Karpenter", "InService")


def types_of(group: dict) -> tuple[str, ...]:
    """A group's instance types: a flexible group's CurrentInstanceTypes, else its InstanceType."""
    flexible = (group.get("InstanceRequirements") or {}).get("CurrentInstanceTypes")
    return tuple(flexible) if flexible else ((group["InstanceType"],) if group.get("InstanceType") else ())


def hyperpod_of(described: dict, nodes: list[dict]) -> HyperPod:
    running: Counter[tuple[str, str]] = Counter(
        (n["InstanceGroupName"], n["InstanceType"])
        for n in nodes
        if (n.get("InstanceStatus") or {}).get("Status") == "Running"
    )
    groups = tuple(
        Group(
            name := g.get("InstanceGroupName", ""),
            types_of(g),
            {t: k for (gn, t), k in running.items() if gn == name},
            tuple((g.get("KubernetesConfig") or {}).get("CurrentTaints") or ()),
        )
        for g in described.get("InstanceGroups") or []
    )
    return HyperPod(
        described["ClusterArn"], described["ClusterName"], described["ClusterStatus"], autoscaled(described), groups
    )


def unread(cause: str) -> dict:
    return {
        "code": "hyperpod-unread",
        "message": f"gpubox couldn't read whether a SageMaker HyperPod cluster runs "
        f"this EKS cluster ({cause}), so it plans as plain EKS: no node-health affinity and no instance-group "
        f"sizing; your AWS session needs {', '.join(READS)} (read-only)",
    }


def auto_head(compute: dict | None) -> bool:
    """Whether the head goes to Auto Mode (M4e ruling 66, pure): computeConfig enabled with general-purpose."""
    return bool((compute or {}).get("enabled")) and "general-purpose" in ((compute or {}).get("nodePools") or [])


def auto_mode_note(compute: dict | None, gpubox_cluster: bool = False) -> dict | None:
    """The design's amd64-head warning (section 4; ruling 19): Auto Mode without its general-purpose pool, unless
    gpubox made the cluster (its own gpubox-cpu pool holds the head; M4h keeps only Auto Mode's `system` pool)."""
    if (
        gpubox_cluster
        or not (compute or {}).get("enabled")
        or "general-purpose" in ((compute or {}).get("nodePools") or [])
    ):
        return None
    return {
        "code": "amd64-pool-unseen",
        "message": "EKS Auto Mode runs here without its general-purpose node pool, "
        "so the head and a CPU worker need an amd64 CPU node pool of your own, which gpubox can't see: without "
        "one the pods stay Pending",
    }


def moved(described: dict | None, plan: dict) -> str | None:
    if described is None:
        return "is gone"
    if not orchestrates(described, plan["cluster_arn"]):
        return "now orchestrates another EKS cluster"
    if described.get("ClusterStatus") not in LIVE:
        return f"is {described.get('ClusterStatus')}"
    return None


def matched(described: Iterable[dict], eks_arn: str) -> dict | None:
    """The HyperPod cluster that orchestrates `eks_arn` (pure over DescribeCluster's answers, read lazily): the first
    live one (a Failed or Deleting one left behind is passed over: M4c final review), else the first match."""
    first = None
    for d in described:
        if orchestrates(d, eks_arn):
            if d.get("ClusterStatus") in LIVE:
                return d
            first = first or d
    return first


def refusal(described: dict | None, plan: dict) -> GpuboxError | None:
    """pin's answer on the plan's HyperPod cluster as DescribeCluster gave it (None: ResourceNotFound) (pure): the
    identity-mismatch refusal when it moved, else None."""
    if why := moved(described, plan):
        return GpuboxError(
            "preflight",
            "identity-mismatch",
            f"the plan's HyperPod cluster {plan['hyperpod_arn'].rsplit('/', 1)[-1]} {why}",
            "plan again from the context that holds this deployment",
        )
    return None


PINS = ("deploy", "start", "idle")  # the plans whose ledger record names their HyperPod cluster (workload.record)


def header_of(st: LedgerState) -> dict:
    """The ledger header with the HyperPod cluster the newest deploy, start or idle named (pure): a later plan's, not
    the generation's first; None drops it. Plan records from before they carried it are skipped."""
    h = {k: v for k, v in (st.header or {}).items() if k != "hyperpod_arn"}
    arn = next((r["hyperpod_arn"] for r in reversed([st.header or {}, *st.plans]) if "hyperpod_arn" in r), None)
    return {**h, "hyperpod_arn": arn} if arn else h


def _pages(call, key: str, **kwargs) -> list[dict]:
    out, token = [], None
    while True:
        page = call(**kwargs, **({"NextToken": token} if token else {}))
        out += page.get(key) or []
        if not (token := page.get("NextToken")):
            return out


def gpubox_made(eks_arn: str, profile: str | None) -> bool:
    """Whether gpubox cluster create made this EKS cluster (spec.made_by_gpubox on its tags; read-only), so a deploy
    from any machine goes on its tainted pools with its PriorityClasses; False when it can't be read."""
    from gpubox.targets.cluster.spec import made_by_gpubox

    if (region := region_of(eks_arn)) is None:
        return False
    try:
        s = aws_session.source_session(profile, region)
        with aws_session.reads("read the EKS cluster"):
            c = s.client("eks", region_name=region, config=READ_CONFIG).describe_cluster(
                name=eks_arn.rsplit("/", 1)[-1]
            )["cluster"]
    except (GpuboxError, OSError):
        return False
    return made_by_gpubox(c.get("tags") or {}, c.get("name", ""))


def stack_outputs(eks_arn: str, profile: str | None) -> dict[str, str]:
    """A gpubox-made cluster's stack outputs (the stack is named as its EKS cluster; read-only): the GCS cache address
    (spec.gcs_address), and what a multi-node deployment's own EFA node group needs (efa_pool.Facts). Empty for a
    stack that can't be read, so a deploy goes on without the parts that need it."""
    if (region := region_of(eks_arn)) is None:
        return {}
    try:
        s = aws_session.source_session(profile, region)
        with aws_session.reads("read the cluster's stack"):
            stack = s.client("cloudformation", region_name=region, config=READ_CONFIG).describe_stacks(
                StackName=eks_arn.rsplit("/", 1)[-1]
            )["Stacks"][0]
    except (GpuboxError, OSError):
        return {}
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs") or []}


def lookup(eks_arn: str, profile: str | None) -> tuple[HyperPod | None, list[dict]]:
    """Ruling 40: (the HyperPod cluster that orchestrates `eks_arn`, the notes); (None, []) for a context that isn't
    an EKS ARN, without any AWS call."""
    region = region_of(eks_arn)
    if region is None:
        return None, []
    try:
        s = aws_session.source_session(profile, region)
        with aws_session.reads("read the SageMaker HyperPod clusters"):
            sm = s.client("sagemaker", region_name=region, config=READ_CONFIG)
            found = matched(
                (
                    sm.describe_cluster(ClusterName=c["ClusterArn"])
                    for c in _pages(sm.list_clusters, "ClusterSummaries")
                ),
                eks_arn,
            )
            nodes = (
                _pages(sm.list_cluster_nodes, "ClusterNodeSummaries", ClusterName=found["ClusterArn"]) if found else []
            )
    except GpuboxError as e:
        return None, [unread(e.cause)]
    except OSError as e:  # botocore lets a credential_process that can't start through (aws.caller's rule)
        return None, [unread(aws_session.unstartable_process(e, "read the SageMaker HyperPod clusters").cause)]
    try:
        with aws_session.reads("read the EKS cluster"):
            eks = s.client("eks", region_name=region, config=READ_CONFIG)
            cluster = eks.describe_cluster(name=eks_arn.rsplit("/", 1)[-1])["cluster"]
        compute = cluster.get("computeConfig")
        from gpubox.targets.cluster.spec import made_by_gpubox

        ours = made_by_gpubox(cluster.get("tags") or {}, cluster.get("name", ""))
    except (GpuboxError, OSError):
        compute, ours = None, False  # optional: no note, and the head on a HyperPod group (M4c ruling 42)
    if found is None:
        return None, [n for n in (auto_mode_note(compute, ours),) if n]
    return dataclasses.replace(hyperpod_of(found, nodes).live(), auto_head=auto_head(compute)), []


def pin(plan: dict) -> None:
    """Ruling 41: before a deploy write, the plan's HyperPod cluster still orchestrates its EKS cluster. It reads in
    the user's config profile, the session the approving process's re-render uses."""
    if not (arn := plan.get("hyperpod_arn")):
        return
    from botocore.exceptions import ClientError  # lazy, as ship.PodIdentity.read

    region = arn.split(":")[3]
    try:
        with aws_session.reads("read the plan's HyperPod cluster"):
            sm = aws_session.source_session(config.UserConfig.load().aws.profile, region).client(
                "sagemaker", region_name=region, config=PIN_CONFIG
            )
            try:
                described = sm.describe_cluster(ClusterName=arn)
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") != "ResourceNotFound":
                    raise
                described = None
    except GpuboxError as e:
        e.cause = f"the plan's HyperPod cluster can't be read before the write: {e.cause}"
        raise
    except OSError as e:  # botocore lets a credential_process that can't start through (aws.caller's rule)
        raise aws_session.unstartable_process(e, "read the plan's HyperPod cluster") from e
    if e := refusal(described, plan):
        raise e


def health(hyperpod_arn: str, itype: str | None, profile: str | None = None) -> dict:
    """HyperPod.health_of for the ledger's HyperPod cluster: DescribeCluster and ListClusterNodes as `profile` (status's
    --profile), else the user's config profile (pin's session), quick reads; a failed read is {"unread": cause}, and
    status goes on."""
    region = hyperpod_arn.split(":")[3]
    try:
        with aws_session.reads("read the HyperPod cluster's nodes"):
            sm = aws_session.source_session(
                profile or config.UserConfig.load().aws.profile, region, flag=bool(profile)
            ).client("sagemaker", region_name=region, config=READ_CONFIG)
            nodes = _pages(sm.list_cluster_nodes, "ClusterNodeSummaries", ClusterName=hyperpod_arn)
            hp = hyperpod_of(sm.describe_cluster(ClusterName=hyperpod_arn), nodes)
    except GpuboxError as e:
        return {"unread": e.cause}
    except OSError as e:  # botocore lets a credential_process that can't start through (aws.caller's rule)
        return {"unread": aws_session.unstartable_process(e, "read the HyperPod cluster's nodes").cause}
    return hp.health_of(itype, nodes)


# ---- the group pick (ruling 42, pure) -------------------------------------------------------------------------------


def head_needs(workers: int, *, llm: bool = False, eks: config.EksConfig | None = None) -> tuple[float, float]:
    """The head's (CPUs, GiB) for `workers` (render.head_size, [eks]'s overrides too), plus the autoscaler's
    container (pure)."""
    cpu, mem = render.head_size(workers, llm=llm, eks=eks)
    return config.cpu_cores(cpu) + 0.5, config.memory_gib(mem) + 0.5


HEAD_NEEDS = head_needs(1)
WORKER_NEEDS = (float(render.WORKER_CPU), float(render.WORKER_MEMORY_GIB))


def tolerated(taint: dict, tolerations: list[dict]) -> bool:
    """Kubernetes' rule (pure): a toleration with the taint's key (or none, with Exists), an empty or equal effect,
    and Exists or an equal value."""
    for t in tolerations:
        key = t.get("key") or None
        # PreferNoSchedule counts as NoSchedule on purpose: gpubox stays off a group it was asked to prefer not to use
        if key not in {None, taint["Key"]} or t.get("effect") not in {None, "", taint["Effect"]}:
            continue
        if t.get("operator") == "Exists" or (key and (t.get("value") or "") == (taint.get("Value") or "")):
            return True
    return False


def _shown(taint: dict) -> str:
    return f"{taint['Key']}{'=' + taint['Value'] if taint.get('Value') else ''}:{taint['Effect']}"


def _holds(shape: tuple[int, int], needs: tuple[float, float]) -> bool:
    return shape[0] * instances.CPU_USABLE >= needs[0] and shape[1] * instances.CPU_USABLE >= needs[1]


def _no(code: str, hp: HyperPod, what: str, reasons: list[str], fix: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        code,
        f"no instance group of HyperPod cluster {hp.name} fits {what}: {'; '.join(reasons) or 'it has none'}",
        fix,
    )


def _ranked(
    itype: str, running: int, rate: Callable[[str], float | None], size: tuple[int, int]
) -> tuple[float, int, int, int, str, int]:
    """The HyperPod rate (unknown last), then the most running nodes, then the smallest `size` (GPUs, vCPUs), then
    the name."""
    usd = rate(itype)
    return (usd if usd is not None else float("inf"), -running, *size, itype, running)


def placed(cfg: AppConfig, itype: str) -> AppConfig:
    """`cfg` with [eks] node_selector narrowed to `itype` (pure); its tolerations untouched."""
    eks = cfg.eks
    if eks is None:
        raise ValueError("an EKS plan needs gpubox.toml's [eks]")
    return dataclasses.replace(
        cfg, eks=dataclasses.replace(eks, node_selector={**eks.node_selector, hardware.INSTANCE_LABEL: itype})
    )


# ---- the card's money lines (ruling 44, pure) -----------------------------------------------------------------------

QUOTA = (
    "under task governance, a RayCluster your admin's Kueue admits holds your team's quota for its declared size "
    "while it exists, idle or not: gpubox stop gives it back, idle doesn't; gpubox doesn't submit through the "
    "queue in this build"
)


def money(usd: float) -> str:
    """A rate as money (pure): at least two decimals, up to the table's four ($1.00, $1.408, $0.0408)."""
    return f"{usd:.4f}".rstrip("0") if round(usd, 2) != usd else f"{usd:.2f}"


def _at(itype: str, region: str) -> str:
    r = instances.cluster_rate(itype, region)
    return (
        f"${money(r['usd'])}/h (HyperPod's {region} rate, {r['as_of']})"
        if r
        else "HyperPod's rate (not in gpubox's table)"
    )


def money_lines(
    hp: HyperPod,
    *,
    worker: str,
    worker_running: int,
    head: str | None,
    head_running: int,
    gpus: int,
    kueue: str,
    region: str,
    part: str = "",
) -> list[dict]:
    """What the deployment costs on the card (ruling 44): static groups bill the cluster whether it runs or not;
    Karpenter may add a worker node at HyperPod's rate, and a head node, which bills until stop or down, when none
    runs; under Kueue (`kueue` "queue" or "served") the quota line. `head` None: the head is on Auto Mode. `part`:
    [eks] partition, one MIG slice the worker uses."""
    on_auto = "an EKS Auto Mode node (gpubox-cpu on a gpubox cluster; its EC2 rate plus 12%, billed while it runs)"
    if not hp.karpenter:
        uses = f"one {part} slice" if part else f"{gpus} GPU{'s' if gpus != 1 else ''}" if gpus else "CPU"
        lines = [
            {
                "code": "hyperpod-static",
                "message": f"uses {uses} of the cluster's {worker} nodes ({worker_running} "
                f"running), billed by the HyperPod cluster whether this runs or not; the head runs on "
                f"{f'its {head} nodes' if head else on_auto}",
            }
        ]
    else:
        also = (
            (
                f", and 1 x {head} for the head at {_at(head, region)}, billed until gpubox stop or down"
                if head
                else f", and the head on {on_auto}"
            )
            if head_running == 0
            else ""
        )
        lines = [
            {
                "code": "hyperpod-karpenter",
                "message": f"may add up to 1 x {worker} at {_at(worker, region)} while "
                f"the worker runs{also}; idle scales the worker to zero and Karpenter removes the worker's node",
            }
        ]
    return lines + ([{"code": "hyperpod-quota", "message": QUOTA}] if kueue in {"queue", "served"} else [])


def addon_of(crd: dict | None, deployments: list[dict]) -> dict:
    """Whether the Inference Add-on's CRD is present, and the operator's version: its manager image's tag (a digest
    reference, or no operator, gives None) (pure)."""
    images = [
        c.get("image", "")
        for d in deployments
        for c in ((d.get("spec") or {}).get("template") or {}).get("spec", {}).get("containers") or []
    ]
    ref = next((i for i in images if i.rsplit("/", 1)[-1].split(":", 1)[0] == ADDON_IMAGE), None)
    tail = (ref or "").rsplit("/", 1)[-1]
    version = tail.rsplit(":", 1)[1] if ref and "@" not in tail and ":" in tail else None
    return {"present": crd is not None, "version": version}


def inference_addon(context: str) -> dict:
    """addon_of from the cluster (read-only): the CRD (cluster-scoped), then the Deployments in ADDON_NS, which a
    Forbidden or a missing namespace leaves unread (version None). A CRD read that fails is `unread`, with its cause."""
    import json

    from gpubox.targets.eks.kube import Kube

    kube = Kube(context, ADDON_NS)
    try:
        crd = kube.get("crd", ADDON_CRD)
    except GpuboxError as e:  # a kube access that can't read CRDs cluster-wide (real try 2: the confined runner's)
        return {"present": None, "version": None, "unread": e.cause}
    try:
        deps = json.loads(kube.run("get", "--output=json", "--", "deployments"))["items"]
    except GpuboxError:
        deps = []
    return addon_of(crd, deps)

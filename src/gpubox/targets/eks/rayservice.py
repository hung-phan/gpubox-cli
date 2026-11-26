"""The KubeRay RayService workload (RayServiceWorkload: its deploy steps under workload.DeployFlow, its stop and
start) and the apply steps every EKS apply shares (M4 plan Task 5; rulings 10, 12, 13 and 25; M4b rulings 30, 31 and
36). After consent (KubeConsent.approved): the ledger's record, then each phase of the RayService record's flow. events.FLOWS["eks-deploy"]
(a first deploy, and a redeploy KubeRay builds a new cluster for): S3 mode's staging (the weights from this machine and
the code-free one prefix, under the operator session), the code bundle, the apply-check (foreign objects,
the live RayService's identity, the server's dry run, the delete right), the apply in KINDS order under the write-ahead
ledger, the waits KubeRay reports nothing for on the cluster it builds (the operator's reconcile, the pods' scheduling,
their containers, Serve's applications and the switch to it), the proof through the API that what serves is the plan's,
and one real call through a port-forward on 127.0.0.1, whose answer carries the plan's bundle.
FLOWS["eks-code-redeploy"] (a code edit, in place): the ConfigMap, the kubelet's mount sync, the RayService, then
Serve's applications on the same cluster, and a smoke that only the plan's bundle passes. The interpreters are pure,
over API-shaped dicts. Nothing here is RBAC, a gate or Ray auth: privacy on EKS is no ingress."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import re
import time
from typing import TYPE_CHECKING

import httpx

from gpubox import state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.escape import cut
from gpubox.invoke.errors import classify
from gpubox.invoke.reply import Reply
from gpubox.invoke.wait import wait_served
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.serve_runtime import stamp
from gpubox.serve_runtime.routes import route_of
from gpubox.targets.aws_session import scrub
from gpubox.targets.base import Command
from gpubox.targets.eks import hyperpod, pod_role, portforward, preflight, render
from gpubox.targets.eks.kube import K8sObject, pin
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.workload import record
from gpubox.targets.smoke import smoke_of

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from gpubox.events import Emitter, PhaseDetail
    from gpubox.ledger import LedgerState, Resource
    from gpubox.targets.base import TargetPlan
    from gpubox.targets.eks.kube import Kube
    from gpubox.targets.eks.workload import DeployedPlans, DeployFlow

POLL_S = 2
RECONCILE_S, SCHEDULE_S, START_S, PULL_S, SMOKE_S = 60, 15 * 60, 30 * 60, 5 * 60, 30 * 60  # interfaces 5.9
NEED_PODS = 2  # the head and the one CPU worker
FAILED = ("DEPLOY_FAILED", "UNHEALTHY")
# Serve's own words for a replica of the target version that failed its health check (deployment_state.py:4803-4814,
# ray-2.59.0, the pinned Ray): in an in-place redeploy, a replica on a mount not yet synced (stamp.STAMP_RESTART_S),
# which Serve replaces (ruling 30)
HEALTH_FAILED = re.compile(r"health check failed", re.IGNORECASE)
# Ruling 30: the decision rule's larger measured mount sync (S6's 80.8 s on the head) plus 40 s, rounded up
MOUNT_SYNC_S = 121
READY_S = 120  # the worker's readiness probe passes a few seconds after Serve's smoke (k3d: test_k3d_invoke)
PULLING = ("ErrImagePull", "ImagePullBackOff")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")  # hf's coloured error lines (k3d spike S5)
# the aws CLI's, with no role, or one that can't read the prefix (HeadObject's bare 403)
NO_IDENTITY = re.compile(r"Unable to locate credentials|AccessDenied|Forbidden|\(403\)")
POD_IDENTITY_FIX = (
    "the pod's ServiceAccount has no working EKS Pod Identity association: an admin applies what gpubox "
    "bootstrap print --eks prints (the role and the association), then gpubox deploy again"
)
S3_FIX = (
    "the pod copies the model's prefix from the gpubox bucket as its Pod Identity role: check the role's S3 "
    "read and the namespace's egress to S3, then gpubox deploy again"
)
CAUSE_MAX = 300
GENERATION = "generation"  # the ledger setting record_generation writes (ruling 38)


def sizes(rs: dict | None = None) -> str:
    """What the pods ask, for a fix text (pure): the head's, and the worker's from the plan's RayService request `rs`
    (a GPU worker's GPUs too); with none, the CPU worker's."""
    try:
        worker = rs["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]  # pyrefly: ignore[unsupported-operation]  None raises TypeError
        req = worker["resources"]["requests"]
    except (KeyError, IndexError, TypeError):
        req = render.worker_resources(None, 0)["requests"]
    try:  # M4g: the head's size follows [scale] max (render.head_size)
        ray_head = rs["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]["containers"][0]  # pyrefly: ignore[unsupported-operation]  None raises TypeError
        head = ray_head["resources"]["requests"]
    except (KeyError, IndexError, TypeError):
        head = {"cpu": render.HEAD_CPU, "memory": render.HEAD_MEMORY}
    key = render.accelerator({"requests": req})
    gpus = f" and {req[key]} {key}" if key in req else ""
    return (
        f"the head asks {head.get('cpu')} CPU and {head.get('memory')}, the worker {req.get('cpu')} CPU, "
        f"{req.get('memory')}{gpus}"
    )


GPU_POOL = (
    "a GPU worker needs a GPU node pool: amd64, its labels matching [eks] node_selector, and every taint "
    "but nvidia.com/gpu in [eks] tolerations"
)
AFFINITY = re.compile(r"didn't match Pod's node affinity/selector")
TAINT = re.compile(r"untolerated taint")
TAINT_KEY = re.compile(r"untolerated taint\S* \{([^:}]+)")  # each taint's key, as the scheduler names it
NO_CAPACITY = "InsufficientCapacityError"  # Karpenter's event when EC2 refuses the node it asked for
HINTS = (  # what a FailedScheduling (or a pod create KubeRay was refused) says, and what the cluster lacks
    (
        re.compile(r"insufficient capacity|InsufficientInstanceCapacity", re.IGNORECASE),
        (
            "EC2 has no instance of that type to launch in the cluster's zones now, so Karpenter asked and was "
            "refused: deploy again later, or name another instance type. A capacity reservation your account holds "
            "for the type is used only by a cluster that names it: gpubox cluster create --capacity-reservation "
            "<its id>"
        ),
    ),
    (
        re.compile(r"Insufficient nvidia\.com/gpu"),
        (
            f"no node has a free GPU the worker asks for; {GPU_POOL}; ask your "
            "cluster admin for one, or wait for Karpenter, then deploy again"
        ),
    ),
    (
        re.compile(r"Insufficient nvidia\.com/mig-"),
        (
            "no node has a free MIG slice of the [eks] partition the worker asks for; the slices other pods hold "
            "free up when they stop, or your cluster admin adds a node with that MIG layout"
        ),
    ),
    (
        re.compile(r"Insufficient (cpu|memory)"),
        ("no node has room for the pods (<sizes>); ask your cluster admin for room, then deploy again"),
    ),
    (
        AFFINITY,
        (
            "no node matches the pods' selectors: the pinned Ray "
            "image is amd64 only, so the head selects kubernetes.io/arch: amd64 (an untainted CPU node), and the worker that "
            f"plus [eks] node_selector; {GPU_POOL}"
        ),
    ),
    (
        TAINT,
        (
            "the nodes that fit carry taints the pods don't tolerate: add the worker's to "
            "[eks] tolerations (the head never tolerates one, so it needs an untainted amd64 "
            f"CPU node); {GPU_POOL}"
        ),
    ),
    (
        re.compile(r"quota|forbidden", re.IGNORECASE),
        (
            "the namespace refused the pods (a ResourceQuota or LimitRange, "
            "say: <sizes>); ask your cluster admin to allow them, then deploy "
            "again"
        ),
    ),
)  # each fix's <sizes> is sizes() of the plan's RayService


def identity(live: dict | None) -> dict | None:
    """A live RayService as the plan hashes it: its uid, generation and gpubox/spec-sha256, never its resourceVersion
    (ruling 12: KubeRay's status writes bump that)."""
    if live is None:
        return None
    m = live["metadata"]
    return {
        "uid": m["uid"],
        "generation": m["generation"],
        "spec_sha256": (m.get("annotations") or {}).get("gpubox/spec-sha256"),
    }


def record_generation(ledger: Ledger, rs: dict) -> None:
    """Ruling 38, condition 2: the RayService's generation after gpubox's own apply of it (a deploy's once Ready; an
    idle's as soon as its apply returns, then once reconciled), which a later plan compares with the live one
    (plan.lifecycle.foreign_edit)."""
    m = rs["metadata"]
    ledger.append(
        "setting", key=GENERATION, value={"kind": "rayservice", "uid": m["uid"], "generation": m["generation"]}
    )


def reverted_paths(live: dict, merged: dict) -> list[str]:
    """The dotted `spec` paths where `merged` (the forced apply's server-side dry run) differs from `live` (pure):
    what a forced apply would revert. A list of another length differs whole."""

    def walk(a, b, path: str):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in dict.fromkeys([*a, *b]):
                yield from walk(a.get(k), b.get(k), f"{path}.{k}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                yield from walk(x, y, f"{path}[{i}]")
        elif a != b:
            yield path

    return list(walk(live.get("spec"), merged.get("spec"), "spec"))


def _true(obj: dict, condition: str) -> bool:
    return any(
        c.get("type") == condition and c.get("status") == "True"
        for c in (obj.get("status") or {}).get("conditions") or []
    )


def foreign(
    manifests: list[dict], live: Mapping[tuple[str, str], dict | None], st: LedgerState, dep: str
) -> str | None:
    """Ruling 13 (pure): the first object about to be applied that exists already and isn't this deployment's, or
    None. Its own: the ledger shows it `created` with the live UID, or it is a killed apply's `intent` whose
    gpubox/deployment label names this deployment (adopted)."""
    for m in manifests:
        name = m["metadata"]["name"]
        if (obj := live.get((m["kind"].lower(), name))) is None:
            continue
        res, meta = st.resources.get((m["kind"].lower(), name)), K8sObject(obj).meta
        created = res is not None and res.status == "created" and res.ref.get("uid") == meta.get("uid")
        adopted = (
            res is not None and res.status == "intent" and (meta.get("labels") or {}).get("gpubox/deployment") == dep
        )
        if not (created or adopted):
            return name
    return None


def scheduled(pods: list[dict], want: int) -> bool:
    """Whether `want` pods (the head and the worker) exist and each has PodScheduled=True."""
    return sum(_true(p, "PodScheduled") for p in pods if not K8sObject(p).meta.get("deletionTimestamp")) >= want


def _but_autoscaler(pod: dict) -> dict:
    """The pod without its autoscaler container's status: the head's own containers."""
    st = pod.get("status") or {}
    own = [c for c in st.get("containerStatuses") or [] if c.get("name") != "autoscaler"]
    return {**pod, "status": {**st, "containerStatuses": own}}


HYPERPOD_TAINTS = "sagemaker.amazonaws.com/"  # the taints HyperPod's health checks put on a node (Facts H4)


def unschedulable(
    events: list[dict], pods: Sequence[dict] = (), *, schedule_s: int | None = None, rs: dict | None = None
) -> GpuboxError:
    """pods-scheduled's deadline (never before it: Karpenter may still be launching, SkyPilot's lesson): the newest
    FailedScheduling of the pods, or KubeRay's refused pod create on the RayCluster (a namespace quota: the pod was never
    made, review M7), as capacity/unschedulable with what the cluster lacks. With no such event, a scheduled head and
    no worker pod at all: the head's own failure, else KubeRay's in-tree autoscaler never asked for the worker (M4b
    ruling 27), which its log says why (a NetworkPolicy blocking the head's egress to the API server, say); but while
    the head itself is still starting (pulling its image: minutes for the Ray CUDA one on a cold node), only that.
    `rs`: the plan's RayService request, whose sizes the fixes state."""
    schedule_s = schedule_s or SCHEDULE_S  # read at the call: tests set SCHEDULE_S
    took = f"{schedule_s // 60} min" if schedule_s >= 60 else f"{schedule_s} s"
    if box := next((e for e in events if e.get("reason") == "FailedCreatePodSandBox"), None):
        # scheduled, but the node's CNI gave the pod no network (hyperpod try 3): not a capacity problem
        name = (box.get("involvedObject") or {}).get("name")
        node = next(
            ((p.get("spec") or {}).get("nodeName") for p in pods if K8sObject(p).meta.get("name") == name), None
        )
        return GpuboxError(
            "container",
            "pod-sandbox",
            f"pod {name} on node {node or 'unknown'} got no network in "
            f"{took}: {cut(scrub(str(box.get('message', ''))), CAUSE_MAX)}",
            "that node's VPC CNI "
            "(the aws-node pod on it) failed: kubectl -n kube-system logs <its aws-node pod> -c aws-node "
            "and -c aws-eks-nodeagent say why; delete the stuck pod for a fresh try, then run gpubox "
            "deploy again",
        )
    heads = [p for p in pods if (K8sObject(p).meta.get("labels") or {}).get("ray.io/node-type") == "head"]
    # only a head, and it has its node: its FailedScheduling is stale, the head's own state says why (cluster try 3)
    placed = bool(heads) and len(heads) == len(pods) and scheduled(heads, len(heads))
    # A capacity refusal wins over the scheduler's own newer message, because the scheduler then describes the
    # cluster as it is (one CPU node, with a taint the pod doesn't tolerate) while the cause is that EC2 gave
    # Karpenter no node at all. Reading the newest event alone sent the probe of 2026-11-26 after a taint for 30 min.
    why = next(
        (str(e.get("message", "")) for e in events if e.get("reason") == NO_CAPACITY and not placed), ""
    ) or next(
        (
            str(e.get("message", ""))
            for e in events
            if (e.get("reason") == "FailedScheduling" and not placed)
            or str(e.get("reason", "")).startswith(("FailedCreate", "FailedToCreate"))
        ),
        "",
    )
    if not why and scheduled(heads, 1) and len(heads) == len(pods):
        if e := pod_failure([_but_autoscaler(p) for p in heads], pull_s=PULL_S):
            return (
                e  # the head's own failure (its pull, a crash-looping ray-head): the autoscaler can't work without it
            )
        ray = [c for _, c in _statuses(heads) if c.get("name") == "ray-head"]
        if c := next((c for c in ray if c.get("restartCount") and (c.get("lastState") or {}).get("terminated")), None):
            last = c["lastState"]["terminated"]  # running again between exits: no CrashLoopBackOff to read
            return GpuboxError(
                "container",
                "crash-loop",
                f"container ray-head keeps exiting ({c['restartCount']} "
                f"restarts): its last run ended {last.get('reason')} with exit code "
                f"{last.get('exitCode')}",
                "its logs say why: gpubox logs, or kubectl logs --previous on its pod",
            )
        if not any("running" in (c.get("state") or {}) for c in ray):  # the autoscaler starts with it
            reason = next((r for c in ray if (r := _waiting(c).get("reason"))), "not started")
            pull = " and pulling its image" if any(e.get("reason") == "Pulling" for e in events) else ""
            return GpuboxError(
                "capacity",
                "unschedulable",
                f"no worker pod was made in {took}: the "
                f"head pod is still starting ({reason}{pull}), and KubeRay's autoscaler in it asks for "
                "the worker only once it runs",
                "a cold node pulls the pinned Ray image for minutes (the "
                "CUDA one is several GB): run gpubox deploy again in a few minutes, which waits again on "
                "the same RayService while the pull goes on, or ask your cluster admin to pre-pull the "
                "image on the CPU node pool",
            )
        exits = any(c.get("name") == "autoscaler" and c.get("restartCount") for _, c in _statuses(heads))
        return GpuboxError(
            "capacity",
            "unschedulable",
            f"no worker pod was made in {took}: KubeRay's "
            f"autoscaler, in the head pod, never asked for one{' (it keeps exiting)' if exits else ''}",
            "the autoscaler needs the head's egress to the cluster's API server (a NetworkPolicy that "
            f"blocks it stops the worker); its log says why: kubectl logs {K8sObject(heads[0]).meta.get('name')} "
            "-c autoscaler",
        )
    unknown = "ask your cluster admin why no node takes the pods (<sizes>, amd64), then deploy again"
    hint, fix = next(((p, f) for p, f in HINTS if p.search(why)), (None, unknown))
    fix = fix.replace("<sizes>", sizes(rs))
    if hint is AFFINITY and RayServiceView(rs).on_hyperpod:
        fix = (
            f"no Schedulable node ({render.HEALTH}) matches: HyperPod may be checking or replacing the group's "
            f"nodes; or {fix}"
        )
    keys = TAINT_KEY.findall(why)
    if hint is TAINT and keys and all(k.startswith(HYPERPOD_TAINTS) for k in keys):
        fix = (
            f"HyperPod is health-checking or repairing those nodes (their {', '.join(sorted(set(keys)))} taint, "
            "which it removes once the node passes; a new node's deep health check takes about 2 hours): don't "
            "tolerate it; wait, then deploy again"
        )
    said = f": {cut(scrub(why), CAUSE_MAX)}" if why else ", and Kubernetes gave no reason"
    return GpuboxError("capacity", "unschedulable", f"the head and worker pods weren't scheduled in {took}{said}", fix)


def _statuses(pods: list[dict]):
    for p in pods:
        st = p.get("status") or {}
        for key in ("initContainerStatuses", "containerStatuses"):
            for c in st.get(key) or []:
                yield key == "initContainerStatuses", c


def _waiting(c: dict) -> dict:
    return (c.get("state") or {}).get("waiting") or {}


def pulling(pods: list[dict]) -> bool:
    return any(_waiting(c).get("reason") in PULLING for _, c in _statuses(pods))


CRASH_MAX = 300  # the runtime message a crash-loop failure quotes, about three lines


def pod_failure(pods: list[dict], *, pull_s: float = 0) -> GpuboxError | None:
    """A container failure that won't heal (pure; review I15: `state` and `lastState`, of init containers too), or
    None. `pull_s`: how long a pull has been failing; ErrImagePull and ImagePullBackOff count after PULL_S."""
    return next((e for p in pods if (e := _pod_failure(p, pull_s))), None)


def _pod_failure(pod: dict, pull_s: float) -> GpuboxError | None:
    # an S3 mode copy (ruling 36) is an init container whose own command is the aws CLI's (fix round 1, M4)
    copies = {
        c.get("name")
        for c in (pod.get("spec") or {}).get("initContainers") or []
        if list(c.get("command") or [])[:3] == list(render.S3_COMMAND[:3])
    }
    for init, c in _statuses([pod]):
        name, reason = c.get("name"), _waiting(c).get("reason", "")
        last = (c.get("state") or {}).get("terminated") or (c.get("lastState") or {}).get("terminated") or {}
        fetches = name in {render.FETCHER, render.DEPS_FETCHER} or str(name).startswith(render.EXTRA_FETCHER)
        if init and fetches and last.get("exitCode", 0) != 0:
            # its last two lines: hf's error and URL (its Hint line dropped), or a traceback's last frame and error
            text = ANSI.sub("", str(last.get("message") or last.get("reason") or "")).splitlines()
            said = " ".join(" ".join([x for x in text if x.strip() and not x.startswith("Hint:")][-2:]).split())
            s3 = name in copies
            fix = (
                (POD_IDENTITY_FIX if NO_IDENTITY.search(said) else S3_FIX)
                if s3
                else (
                    "the worker downloads the model from the Hub itself, so its namespace needs egress to huggingface.co "
                    "(a NetworkPolicy, a private VPC or a proxy stops it; S3 mode stages from your machine: remove [eks] "
                    'ship = "configmap"); fix that, then gpubox down and deploy again'
                )
            )
            return GpuboxError(
                "ship",
                "weights-fetch-failed",
                f"{f'the S3 copy {name}' if s3 else 'the weights fetch'} "
                f"exited {last.get('exitCode')}: {cut(scrub(said), CAUSE_MAX)}",
                fix,
            )
        if reason == "InvalidImageName" or (reason in PULLING and pull_s >= PULL_S):
            return GpuboxError(
                "container",
                "image-pull",
                f"container {name} can't pull its image ({reason}): "
                f"{cut(scrub(str(_waiting(c).get('message', ''))), CAUSE_MAX)}",
                "the nodes need to pull "
                "the pinned Ray image from ECR: check their pull rights and egress to ECR, then gpubox "
                "down and deploy again",
            )
        if reason == "CrashLoopBackOff":
            # the runtime's own words (a StartError's: why the container couldn't even start; M4c try 2)
            said = " ".join(ANSI.sub("", str(last.get("message") or "")).split())
            told = f": {cut(scrub(said), CRASH_MAX)}" if said else ""
            return GpuboxError(
                "container",
                "crash-loop",
                f"container {name} keeps exiting: its last run ended "
                f"{last.get('reason')} with exit code {last.get('exitCode')}{told}",
                "its logs say why: gpubox logs, or kubectl logs --previous on its pod",
            )
    return None


def running(pods: list[dict], want: int) -> bool:
    return (
        sum(
            bool(cs := (p.get("status") or {}).get("containerStatuses"))
            and all("running" in (c.get("state") or {}) for c in cs)
            for p in pods
        )
        >= want
    )


def _applications(rs: dict) -> dict:
    """Serve's applications, the pending cluster's over the active one's (review I2: a new cluster's are pending)."""
    st = rs.get("status") or {}
    return {
        **((st.get("activeServiceStatus") or {}).get("applicationStatuses") or {}),
        **((st.get("pendingServiceStatus") or {}).get("applicationStatuses") or {}),
    }


def serve_state(rs: dict, names: list[str], *, health_restarts_ok: bool = False) -> str:
    """`running` once every named application is RUNNING, else `deploying`; one that failed raises (pure), unless
    `health_restarts_ok` (an in-place redeploy, or status with a worker up) and Serve says a health check failed: a
    replica Serve replaces, `replacing` when every other application is RUNNING."""
    apps, replacing = _applications(rs), set()
    for n in names:
        if (s := (apps.get(n) or {}).get("status")) in FAILED:
            # the application's own message only names its failed deployments; theirs say why
            deps = (apps[n].get("serveDeploymentStatuses") or {}).items()
            said = " ".join(
                " ".join(
                    [
                        str(apps[n].get("message", "")),
                        *(f"{d}: {v['message']}" for d, v in deps if v.get("status") != "HEALTHY" and v.get("message")),
                    ]
                ).split()
            )
            if health_restarts_ok and HEALTH_FAILED.search(said):
                replacing.add(n)
                continue
            raise GpuboxError(
                "health",
                "serve-deploy-failed",
                f"Serve application {n} is {s}: {cut(scrub(said), CAUSE_MAX)}",
                "the app's import or its replica's start failed (the "
                "message says which); fix app/, then gpubox down and deploy again",
            )
    if not all((apps.get(n) or {}).get("status") == "RUNNING" for n in names if n not in replacing):
        return "deploying"
    return "replacing" if replacing else "running"


def switched(rs: dict, cluster: str | None) -> bool:
    """Whether `cluster` serves alone: the active one, with no pending one beside it (a NewCluster upgrade done)."""
    st = rs.get("status") or {}
    pending = (st.get("pendingServiceStatus") or {}).get("rayClusterName")
    return cluster is None or (not pending and (st.get("activeServiceStatus") or {}).get("rayClusterName") == cluster)


def stuck(rs: dict | None, err: GpuboxError, dep: str) -> GpuboxError:
    """A wait's deadline during a NewCluster upgrade (pure; ruling 31): upgrade-stuck, naming the old cluster that
    KubeRay keeps serving, with the wait's own cause; any other deadline's error as it is."""
    st = (rs or {}).get("status") or {}
    active = (st.get("activeServiceStatus") or {}).get("rayClusterName")
    pending = (st.get("pendingServiceStatus") or {}).get("rayClusterName")
    if not (active and pending):
        return err
    return GpuboxError(
        "capacity",
        "upgrade-stuck",
        f"KubeRay's new RayCluster {pending} didn't take over ({err.cause}); the old RayCluster {active} still serves",
        "KubeRay keeps the old cluster "
        f"serving; gpubox down -d {dep}, then deploy (an outage) if the cluster can't make room",
    )


def ready(rs: dict) -> bool:
    """Ready=True on the generation KubeRay last saw; only then does it make the serve Service (review I7)."""
    return RayServiceView(rs).reconciled and _true(rs, "Ready")


def proven(rs: dict | None, code: dict | None, plan: dict) -> str | None:
    """Ruling 10's proof through the API (pure; M4b ruling 30 drops its pods): what differs from the plan, or None. The
    RayService carries the plan's spec hash on its reconciled generation, and the code ConfigMap the plan's bundle;
    the smoke's answer then carries the bundle too (post_smoke). An LLM's plan holds no ConfigMap (ruling 35): its
    proof is the RayService's alone, everything it serves being in that spec (env-only)."""
    cm = EksPlan(plan).find(Kind.CONFIGMAP)
    bundle = K8sObject(cm["request"]).annotation("gpubox/bundle") if cm else None
    if K8sObject(rs).spec_sha != K8sObject(EksPlan(plan).request(Kind.RAYSERVICE)["request"]).spec_sha:
        return "the RayService's gpubox/spec-sha256 isn't the plan's"
    if not RayServiceView(rs).reconciled:
        return "KubeRay hasn't reconciled the RayService's generation"
    if cm and K8sObject(code).annotation("gpubox/bundle") != bundle:
        return "the code ConfigMap's gpubox/bundle isn't the plan's"
    return None


def new_code(rs: dict, live: dict | None) -> bool:
    """Whether the RayService `rs` gives its replicas a bundle the `live` one doesn't (pure; review I2): an in-place
    redeploy then waits MOUNT_SYNC_S and smokes strictly, a resumed one whose ConfigMap already landed included."""
    return bool(RayServiceView(rs).served_bundles - RayServiceView(live).served_bundles)


def post_smoke(
    port: int, plan: dict, *, deadline_s: float = SMOKE_S, reopen: Callable[[], int] | None = None, strict: bool = False
) -> PhaseDetail:
    """The plan's smoke request, POSTed to 127.0.0.1:`port` at its route (custom_attributes' route=, as the app's
    ingress reads it), until it answers 2xx from the plan's bundle: a loading answer (classify) and a refused or
    dropped connection are tried again on the SageMaker schedule (wait_served); a refused one first reopens the forward
    (`reopen` gives the new port). Anything else, load-failed included, ends it at once. Ruling 30: a 2xx whose
    stamp.HEADER isn't the plan's bundle is loading too (an old replica), and so is one with none in an in-place
    redeploy of new code, whose replicas all check their mount (eks-runtime-stale saw to it); elsewhere none is a
    runtime copy from before the check (`strict`: deploy's new_code). Past the deadline that is not-the-plan.
    {"http_status", "attempt", "seconds"}."""
    req, want = smoke_of(plan), EksPlan(plan).wanted_bundle
    llm = EksPlan(plan).is_llm  # ruling 35: GET /v1/models lists the deployment before the POST
    body, at, last = base64.b64decode(req["body_base64"]), {"port": port}, {"stale": None}
    headers = {
        "Content-Type": req.get("content_type", "application/json"),
        **({"Accept": req["accept"]} if req.get("accept") else {}),
    }
    path = route_of(req.get("custom_attributes")) or "/"

    def send() -> Reply:
        last["stale"] = None  # the deadline's error is this try's, a timeout's too
        try:  # never a proxy from the environment for 127.0.0.1
            with httpx.Client(trust_env=False, timeout=60) as client:
                if llm:
                    models_listed(client.get(f"http://127.0.0.1:{at['port']}/v1/models"), plan["deployment"])
                r = client.post(f"http://127.0.0.1:{at['port']}{path}", content=body, headers=headers)
        except httpx.TransportError as e:
            if isinstance(e, httpx.ConnectError) and reopen is not None:
                at["port"] = reopen()
            raise GpuboxError(
                "invoke", "timeout", f"the Serve port didn't answer ({type(e).__name__})", "retry in a minute"
            ) from None
        got = r.headers.get(stamp.HEADER)
        if r.is_success and want is not None and got != want and (got is not None or strict):
            last["stale"] = f"bundle {cut(got, 64)}" if got is not None else f"no {stamp.HEADER}"
            raise GpuboxError(
                "invoke",
                "model-loading",
                f"a replica answered with {last['stale']}, not the plan's",
                "retry in a minute",
            )
        if r.is_success:
            return Reply(r.status_code, r.content, r.headers.get("content-type", ""))
        raise classify(r.status_code, f"http-{r.status_code}", r.text, engine="ray")

    try:
        return wait_served(send, deadline_s=deadline_s)
    except GpuboxError:
        if last["stale"] is None or want is None:
            raise
        raise GpuboxError(
            "preflight",
            "not-the-plan",
            f"what serves isn't the approved {plan.get('command')}: its "
            f"replicas still answered with {last['stale']}, not the plan's {want[:12]}, after "
            f"{deadline_s:.0f} s",
            "the pods' code mount didn't take the plan's ConfigMap: gpubox deploy again; if it repeats, "
            f"gpubox down -d {plan.get('deployment')}, then deploy",
        ) from None


def models_listed(r: httpx.Response, dep: str) -> None:
    """An LLM's GET /v1/models answer (ruling 35): it lists `dep`, the one model the plan serves, else not-the-plan; a
    failure is classified as the POST's is (a loading answer is waited on)."""
    if not r.is_success:
        raise classify(r.status_code, f"http-{r.status_code}", r.text, engine="ray")
    try:
        ids = [m.get("id") for m in r.json().get("data") or [] if isinstance(m, dict)]
    except (ValueError, AttributeError):
        ids = []
    if dep not in ids:
        raise GpuboxError(
            "preflight",
            "not-the-plan",
            f"GET /v1/models lists {cut(', '.join(map(str, ids)), 120) or 'no model'}, not the plan's {dep}",
            "plan again and approve the new plan",
        )


def smoke(kube: Kube, plan: dict, *, deadline_s: float = SMOKE_S, strict: bool = False) -> PhaseDetail:
    """post_smoke through a port-forward of the serve Service on 127.0.0.1, reopened when it refuses. A reopen that
    fails (no running pod behind the Service for kubectl's 30 s, after the proof found it Ready) ends the smoke at
    once with kubectl's words: a pod gone after Ready is a failure to show, not a load to wait on."""
    service = render.serve_service(plan["deployment"])
    with contextlib.ExitStack() as stack:

        def reopen() -> int:
            stack.close()
            return stack.enter_context(portforward.forward(kube, service))

        return post_smoke(reopen(), plan, deadline_s=deadline_s, reopen=reopen, strict=strict)


def poll(read, done, end: float):
    """read() every POLL_S until done(it): (it, True), or (the last one, False) past `end`."""
    while True:
        got = read()
        if done(got):
            return got, True
        if time.monotonic() >= end:
            return got, False
        time.sleep(POLL_S)


def still_runs(dep: str) -> Callable[[GpuboxError], GpuboxError]:
    """Phases.on_failure once the RayService exists: the cause says what still runs and names gpubox down."""
    note = f"the RayService's head and worker pods still run, and their nodes bill: gpubox down -d {dep} removes them"

    def add(err: GpuboxError) -> GpuboxError:
        if note not in err.cause:
            err.cause = f"{err.cause} ({note})"
        return err

    return add


def before(res: Resource | None, obj: dict | None) -> list[str]:
    """The ledger records an object takes before its apply (pure; ruling 25, review I9): none when the ledger already
    shows it `created` with the live UID, else an `intent`, after a `deleted` for a `created` one that is gone since."""
    if res is not None and res.status == "created":
        return [] if obj is not None and res.ref.get("uid") == K8sObject(obj).meta.get("uid") else ["deleted", "intent"]
    return ["intent"]


def updated(r: dict, steps: list[str], obj: dict | None, changed: bool) -> bool:
    """Whether this apply updates the RayService gpubox made (the ledger's `created` with the live UID, so before()
    adds no step; pure). Ruling 38: its generation is then recorded as soon as the apply lands, as idle's is, so a
    redeploy that fails before prove leaves no false foreign-edit. A create's waits for prove, after KubeRay's
    finalizer Update."""
    return r["kind"] == "rayservice" and changed and obj is not None and not steps


def apply_objects(
    kube: Kube, ledger: Ledger, plan: dict, reqs: list[dict], live: dict, changed: bool, phases: Phases
) -> None:
    """Each object in KINDS order under the write-ahead ledger: before()'s records; the apply (none for an unchanged
    plan, ruling 12); the object read back; `created` with its UID (`adopted` when it was there already), or an
    update's generation (updated). Only the RayService's apply is forced (kube.apply_args, ruling 38)."""
    st = ledger.replay()
    for r in reqs:
        kind, name, obj = r["kind"], r["name"], live[r["kind"], r["name"]]
        steps = before(st.resources.get((kind, name)), obj)
        for step in steps:
            ledger.append(step, resource_kind=kind, name=name)
        if changed:
            pin(plan["context"], plan)
            hyperpod.pin(plan)  # ruling 41: each further write of the deploy, as the context's pin
            if kind == "rayservice":  # before the call: once the server takes it, a Ctrl-C mid-call leaves it running
                phases.on_failure = still_runs(plan["deployment"])
            kube.apply([r["request"]])
        if steps or updated(r, steps, obj, changed):
            got = kube.get(kind, name)
            if got is None:
                raise GpuboxError(
                    "preflight",
                    "apply-unseen",
                    f"{kind} {name} isn't there right after its apply",
                    "deploy again; it resumes from the ledger",
                )
            if steps:
                ledger.append(
                    "created",
                    resource_kind=kind,
                    name=name,
                    uid=K8sObject(got).meta["uid"],
                    **({"adopted": True} if obj is not None else {}),
                )
            else:
                record_generation(ledger, got)
        if kind == "serviceaccount" and pod_role.planned(plan):  # its pods start next: their identity must work first
            pod_role.PodRoles(plan, ledger).ready(kube)


def check(kube: Kube, plan: dict, reqs: list[dict], live: dict, st: LedgerState, phases: Phases) -> bool:
    """apply-check's refusals, before any write, the ledger's included; True when the plan changes something (ruling
    12: all `none` applies nothing). Only a RayService that is this deployment's (foreign passed) still runs."""
    dep, ns = plan["deployment"], plan["namespace"]
    if name := foreign([r["request"] for r in reqs], live, st, dep):
        raise GpuboxError(
            "preflight",
            "foreign-object",
            f"{name} is in {ns} already, and this deployment didn't create it, so gpubox leaves it as it is",
            "remove it yourself if it is yours to remove, or deploy under another deployment ID (gpubox init)",
        )
    rs = EksPlan(plan).request(Kind.RAYSERVICE)
    if live["rayservice", rs["name"]] is not None:
        phases.on_failure = still_runs(dep)
    if identity(live["rayservice", rs["name"]]) != rs.get("live"):
        raise GpuboxError(
            "preflight",
            "plan-changed",
            "the live RayService changed after the plan",
            "plan again and approve the new plan",
        )
    if gone := [r["name"] for r in reqs if r["action"] == "none" and live[r["kind"], r["name"]] is None]:
        raise GpuboxError(
            "preflight",
            "plan-changed",
            f"{gone[0]} is gone since the plan, which reuses it",
            "plan again and approve the new plan",
        )
    changed = any(r["action"] != "none" for r in reqs)
    if changed:
        try:
            kube.diff([r["request"] for r in reqs])
        except GpuboxError as e:
            if e.code not in {"kubectl-failed", "forbidden"}:
                raise
            raise dry_run_refused(e.cause, ns) from None
    if not kube.can_i("delete", "rayservices.ray.io"):
        raise GpuboxError(
            "preflight",
            "access-missing",
            f"your kube identity lacks delete on rayservices.ray.io in {ns}, and gpubox down will need it",
            "ask your cluster admin for it",
        )
    return changed


def dry_run_refused(cause: str, ns: str) -> GpuboxError:
    """dry-run-refused for a dry run the cluster refused (pure): a missing namespace is named in the cause and the fix
    (2026-11-02: the generic fix sent the person to their admin for a namespace nobody had made; trial 15: the
    scrubbed cause showed it as <name>); else kubectl's cause says why."""
    if "namespaces" in cause and "not found" in cause:
        return GpuboxError(
            "preflight",
            "dry-run-refused",
            f"the cluster's dry run found no namespace {ns}",
            f"the namespace {ns} doesn't exist: create it (kubectl create namespace {ns}) or set [eks] namespace in "
            "gpubox.toml to one that exists, then plan again",
        )
    return GpuboxError(
        "preflight",
        "dry-run-refused",
        cause,
        "the cluster refused the objects at its dry run (the cause says why: an admission policy, a quota or a "
        "right you lack); ask your cluster admin, then deploy again",
    )


def reconcile(kube: Kube, plan: dict, name: str) -> dict:
    """The RayService once KubeRay has reconciled its generation, on the plan's pinned cluster; no-operator when it
    doesn't within RECONCILE_S."""
    pin(plan["context"], plan)
    rs, ok = poll(
        lambda: kube.get("rayservice", name), lambda r: RayServiceView(r).reconciled, time.monotonic() + RECONCILE_S
    )
    if not ok:
        raise GpuboxError(
            "preflight",
            "no-operator",
            f"no KubeRay operator reconciles this namespace: the "
            f"RayService's generation wasn't reconciled in {RECONCILE_S} s",
            f"ask your cluster admin to install KubeRay 1.6 or later: {preflight.KUBERAY_INSTALL}",
        )
    return rs


def come_up(
    kube: Kube, plan: dict, step: Callable[[str], contextlib.AbstractContextManager], *, schedule_s: int | None = None
) -> None:
    """The waits KubeRay reports nothing for, on the plan's pinned cluster, for the RayCluster KubeRay builds (ruling
    31: target_cluster, the pending one in a NewCluster upgrade) and its pods: the operator's reconcile, the pods'
    scheduling, their containers, then Serve's applications, Ready and the switch (serve_up). A deadline while the old
    cluster still serves is upgrade-stuck. Each runs inside step(its phase): a deploy's own phases (Phases.run), or a
    start's one `start` phase holding them all."""
    dep, schedule_s = plan["deployment"], schedule_s or SCHEDULE_S
    rs_name = render.rayservice_name(dep)
    with step("operator-reconcile"):
        cluster = RayServiceView(reconcile(kube, plan, rs_name)).target_cluster
    sel = f"ray.io/cluster={cluster}" if cluster else f"gpubox/deployment={dep}"
    with step("pods-scheduled"):
        pin(plan["context"], plan)
        pods, ok = poll(
            lambda: kube.items("pods", sel), lambda p: scheduled(p, NEED_PODS), time.monotonic() + schedule_s
        )
        if not ok:
            why = unschedulable(
                _scheduling_events(kube, pods, rs_name),
                pods,
                schedule_s=schedule_s,
                rs=EksPlan(plan).request(Kind.RAYSERVICE)["request"],
            )
            raise stuck(kube.get("rayservice", rs_name), why, dep)
    end = time.monotonic() + START_S  # image-pull to ready
    with step("image-pull"):
        pin(plan["context"], plan)
        since: list[float] = []  # when a pull first failed, while it keeps failing

        def failed_or_running(pods: list[dict]) -> bool:
            since[:] = (since or [time.monotonic()]) if pulling(pods) else []
            if e := pod_failure(pods, pull_s=time.monotonic() - since[0] if since else 0):
                raise e
            return running(pods, NEED_PODS)

        _, ok = poll(lambda: kube.items("pods", sel), failed_or_running, end)
        if not ok:
            raise stuck(
                kube.get("rayservice", rs_name),
                GpuboxError(
                    "container",
                    "timeout",
                    f"the containers didn't all run in {START_S // 60} min",
                    "kubectl describe on the deployment's pods says why",
                ),
                dep,
            )
    with step("serve-deploy"):
        serve_up(kube, plan, cluster, end)


def serve_up(kube: Kube, plan: dict, cluster: str | None, end: float, *, health_restarts_ok: bool = False) -> None:
    """Serve's applications all RUNNING (serve_state) and the RayService Ready by `end`, served by `cluster` alone
    (switched; None: any); past `end`, upgrade-stuck while KubeRay still serves from the old cluster, else a timeout."""
    pin(plan["context"], plan)
    dep = plan["deployment"]
    names = render.app_names([r["request"] for r in plan["requests"] if r["api"] == "kubectl:apply"])

    def up(rs: dict | None) -> bool:
        return (
            rs is not None
            and serve_state(rs, names, health_restarts_ok=health_restarts_ok) == "running"
            and ready(rs)
            and switched(rs, cluster)
        )

    rs, ok = poll(lambda: kube.get("rayservice", render.rayservice_name(dep)), up, end)
    if not ok:
        raise stuck(
            rs,
            GpuboxError(
                "health",
                "timeout",
                f"Serve's applications weren't all running and the RayService Ready in {START_S // 60} min",
                "kubectl describe rayservice says why",
            ),
            dep,
        )


def at_zero(kube: Kube, rs: dict | None) -> bool:
    """Whether the live RayService serves from one RayCluster alone, scaled to zero workers (status.counts, ruling 29):
    an unchanged deploy then waits for no pod, and its smoke wakes the worker, as a start's does at zero."""
    from gpubox.targets.eks import status  # status imports this module

    cluster = RayServiceView(rs).target_cluster
    if rs is None or cluster is None or not switched(rs, cluster):  # being made, or an upgrade under way
        return False
    return (status.counts((status.active_cluster(kube, rs) or {}).get("status")) or (1, 0))[0] == 0


def all_ready(workers: tuple[int, int] | None) -> bool:
    """Whether KubeRay counts every desired worker ready (status.counts' (desired, ready); pure): what invoke and
    status check, so a deploy's `ready` means a call goes through."""
    return workers is not None and workers[1] >= workers[0]


def workers_ready(kube: Kube, plan: dict) -> None:
    """Wait, up to READY_S, until all_ready on the RayService's active cluster, else a health timeout."""
    from gpubox.targets.eks import status  # status imports this module

    pin(plan["context"], plan)
    name = render.rayservice_name(plan["deployment"])

    def read() -> tuple[int, int] | None:
        rs = kube.get("rayservice", name)
        return status.counts(
            (status.active_cluster(kube, rs) or {}).get("status"), RayServiceView(rs).copy_nodes if rs else 1
        )

    got, ok = poll(read, all_ready, time.monotonic() + READY_S)
    if not ok:
        raise not_ready(got)


def not_ready(workers: tuple[int, int] | None) -> GpuboxError:
    """workers_ready's timeout (pure): the last (desired, ready) read, a cluster not reconciled yet as 0 of 1."""
    desired, up = workers or (1, 0)
    return GpuboxError(
        "health",
        "timeout",
        f"KubeRay counted {up} of {desired} workers ready {READY_S} s after the smoke passed",
        "kubectl describe the worker pod: its readiness probe says why",
    )


def in_place(kube: Kube, ledger: Ledger, plan: dict, reqs: list[dict], live: dict, phases: Phases) -> dict:
    """eks-code-redeploy's apply (ruling 30): S3 mode's ServiceAccount when it changes, the code ConfigMap;
    MOUNT_SYNC_S for the kubelet to sync every pod's mount, the head's included (Serve's build task imports
    deployment.py there), skipped when the RayService gives the replicas no new bundle (new_code: a resumed redeploy
    whose ConfigMap already landed still waits); then the RayService, whose serveConfigV2 change makes Serve restart
    its replicas on the new files. The phase detail's mount_sync_s says how long it waited."""
    sa, cm = map(EksPlan({"requests": reqs}).find, (Kind.SERVICEACCOUNT, Kind.CONFIGMAP))
    rs = EksPlan(plan).request(Kind.RAYSERVICE)
    for r in (x for x in (sa, cm) if x is not None):  # an LLM has no ConfigMap (ruling 35), ConfigMap mode no account
        apply_objects(kube, ledger, plan, [r], live, r["action"] != "none", phases)
    wait = MOUNT_SYNC_S if cm is not None and new_code(rs["request"], live["rayservice", rs["name"]]) else 0
    time.sleep(wait)
    apply_objects(kube, ledger, plan, [rs], live, True, phases)
    return {"mount_sync_s": wait}


def prove(kube: Kube, ledger: Ledger, plan: dict) -> None:
    """Before a deploy's or a start's smoke, on the plan's pinned cluster: ruling 10's proof that what serves is the
    plan's (proven), then the RayService's generation once Ready (record_generation, ruling 38): a first deploy's, a
    redeploy's, a forced take-back's and a start's alike."""
    dep = plan["deployment"]
    pin(plan["context"], plan)
    rs = kube.get("rayservice", render.rayservice_name(dep))
    code = kube.get("configmap", render.code_name(dep)) if EksPlan(plan).find(Kind.CONFIGMAP) else None
    if why := proven(rs, code, plan):
        raise GpuboxError(
            "preflight",
            "not-the-plan",
            f"what serves isn't the approved {plan['command']}: {why}",
            "plan again and approve the new plan",
        )
    record_generation(ledger, rs)  # pyrefly: ignore[bad-argument-type]  proven: the RayService is there


@dataclasses.dataclass
class RayServiceWorkload:
    """A KubeRay RayService's deploy steps, stop and start. An in-place redeploy (eks-code-redeploy: code_only)
    applies through in_place, stages nothing (its prefix is there) and waits for Serve alone (serve_up, which lets
    Serve replace a replica that found its mount unsynced); an unchanged one at zero workers (at_zero) waits for Serve
    alone too, its smoke waking the worker; any other runs every wait (come_up). `ready` waits for KubeRay's ready
    worker count (workers_ready), but not on the same cluster at zero workers. A failure once the RayService exists
    says what still runs (still_runs). `strict` and `zero` are what the apply found."""

    plan: dict
    strict: bool = False
    zero: bool = False

    @property
    def code_only(self) -> bool:
        return EksPlan(self.plan).flow == "eks-code-redeploy"

    @property
    def stages(self) -> bool:
        return not self.code_only

    def check(self, flow: DeployFlow, live: dict) -> bool:
        return check(flow.kube, self.plan, flow.requests, live, flow.ledger.replay(), flow.phases)

    def apply(self, flow: DeployFlow, live: dict, changed: bool, out: PhaseDetail) -> None:
        plan, reqs = self.plan, flow.requests
        if self.code_only:
            out.update(in_place(flow.kube, flow.ledger, plan, reqs, live, flow.phases))
        else:
            apply_objects(flow.kube, flow.ledger, plan, reqs, live, changed, flow.phases)
        flow.landed(out, changed)
        rs = live["rayservice", render.rayservice_name(flow.dep)]
        self.strict = self.code_only and new_code(EksPlan(plan).request(Kind.RAYSERVICE)["request"], rs)
        self.zero = (self.code_only or not changed) and at_zero(flow.kube, rs)  # the same cluster, at zero workers

    def come_up(self, flow: DeployFlow, live: dict, changed: bool) -> None:
        if self.code_only or self.zero:
            with flow.phases.run("serve-deploy"):
                rs = live["rayservice", render.rayservice_name(flow.dep)]
                serve_up(
                    flow.kube,
                    self.plan,
                    RayServiceView(rs).target_cluster,
                    time.monotonic() + START_S,
                    health_restarts_ok=self.code_only,
                )
        else:
            come_up(flow.kube, self.plan, flow.phases.run, schedule_s=flow.schedule_s)

    def prove(self, flow: DeployFlow) -> None:
        prove(flow.kube, flow.ledger, self.plan)

    def smoke(self, flow: DeployFlow) -> PhaseDetail:
        return smoke(flow.kube, self.plan, strict=self.strict)

    def ready(self, flow: DeployFlow) -> None:
        if not self.zero:  # at zero the smoke woke a worker, as a start's does: invoke says waking until it is up
            workers_ready(flow.kube, self.plan)

    def stop(self, emit: Emitter, connect: Callable[[], Kube]) -> dict:
        """The flow's `stop` phase, after consent: the delete requests linted before any cluster call, as down's;
        the ledger's `plan` record, then the RayService's delete as down's (teardown.delete: verified NotFound with
        its RayClusters and pods; a stuck finalizer is reported, never removed). The code ConfigMap stays, and so
        does plan.json: its RayService request is what start applies again. An already-stopped plan deletes nothing.
        The index says `stopped` once the delete is verified."""
        from gpubox.targets.eks import teardown  # teardown imports this module

        plan, dep = self.plan, self.plan["deployment"]
        teardown.lint(plan["requests"], dep)
        kube = connect()
        ledger, phases, t0 = Ledger(state.ledger_path(dep)), Phases(emit), time.monotonic()
        record(ledger, plan)
        with phases.run("stop") as out:
            strangers = [
                x for r in plan["requests"] if (x := teardown.delete(kube, ledger, plan, r, teardown.DEADLINE_S))
            ]
            result = stop_result(plan, strangers)
            out.update(seconds=round(time.monotonic() - t0, 1), deleted=result["deleted"], leftovers=len(strangers))
        state.update_deployment(dep, state="stopped")
        return result

    def start(self, emit: Emitter, connect: Callable[[], Kube]) -> dict:
        """The flow's `start` and `smoke` phases, after consent and the ledger's `plan` record. A stopped
        deployment's plan creates the RayService: the deploy's apply-check (the code ConfigMap it reuses must still be
        the ledger's), the apply of the RayService alone, and the deploy's waits, all in `start`; then, as a deploy's
        smoke, the proof and the new object's generation (ruling 38: it replaces the deleted one's record, so a later
        edit is still caught), then the smoke, then KubeRay's ready worker count (workers_ready), so a call right
        after it goes through. A resumed start's plan reuses the RayService a killed start made (action `none`): no
        apply, only its `created` record (apply_objects adopts it), the waits and the rest. Any other plan makes no
        cluster write: its smoke is what wakes a worker at zero. plan.json stays the deploy's or the last idle's. A
        failure once the index left `stopped` says `failed`, as a deploy's does."""
        plan, dep = self.plan, self.plan["deployment"]
        kube = connect()
        reqs = EksPlan(plan).applied.requests
        ledger, phases, t0 = Ledger(state.ledger_path(dep)), Phases(emit), time.monotonic()
        record(ledger, plan)
        changed = False
        try:
            with phases.run("start") as out:
                if reqs:
                    live = {(r["kind"], r["name"]): kube.get(r["kind"], r["name"]) for r in reqs}
                    changed = check(kube, plan, reqs, live, ledger.replay(), phases)
                    state.update_deployment(dep, state="creating")  # before the write: status reads the cluster now
                    rs = [r for r in reqs if r["kind"] == "rayservice"]
                    apply_objects(kube, ledger, plan, rs, live, changed, phases)
                    come_up(kube, plan, lambda _phase: contextlib.nullcontext())
                out.update(seconds=round(time.monotonic() - t0, 1), reused=not changed)
            with phases.run("smoke") as out:
                if reqs:
                    prove(kube, ledger, plan)  # it pins the cluster first
                else:
                    pin(plan["context"], plan)
                out.update(smoke(kube, plan))
                if reqs:  # the deploy's ready, inside start's terminal phase: at zero (no reqs) invoke says waking
                    workers_ready(kube, plan)
        except BaseException:
            if (state.get_deployment(dep) or {}).get("state") != "stopped":
                state.update_deployment(dep, state="failed")
            raise
        state.update_deployment(dep, state="serving")
        return {"command": "start", "deployment": dep, "target": TargetName.EKS, "idle": plan["idle"]}

    @staticmethod
    def plan_lifecycle(planner: DeployedPlans, _st: LedgerState, command: Command) -> TargetPlan:
        """stop's and start's RayService plans (DeployedPlanner.rayservice_stop and rayservice_start)."""
        return planner.rayservice_stop() if command == Command.STOP else planner.rayservice_start()


def stop_result(plan: dict, strangers: list[dict]) -> dict:
    """stop's result (pure): how many of its own objects it deleted, and a foreign-object warning for each same-named
    one that isn't the ledger's (teardown.delete left it as it is; the ledger's own was gone already)."""
    warnings = [
        {
            "code": "foreign-object",
            "message": f"{x['kind']} {x['name']} in {plan['namespace']} isn't the one "
            "gpubox made, so gpubox left it as it is, and it may bill; remove it yourself if it is yours to remove, "
            "then gpubox start brings gpubox's back",
        }
        for x in strangers
    ]
    return {
        "command": "stop",
        "deployment": plan["deployment"],
        "target": TargetName.EKS,
        "deleted": len(plan["requests"]) - len(strangers),
        **({"warnings": warnings} if warnings else {}),
    }


def _scheduling_events(kube: Kube, pods: list[dict], rs_name: str) -> list[dict]:
    """The pods' events, newest first, then the RayCluster's own (a refused pod create: review M7)."""
    found = [e for p in pods for e in kube.events("Pod", K8sObject(p).meta["name"])]
    found.sort(key=lambda e: e.get("lastTimestamp") or e.get("eventTime") or "", reverse=True)
    cluster = RayServiceView(kube.get("rayservice", rs_name)).target_cluster
    return found + (kube.events("RayCluster", cluster) if cluster else [])

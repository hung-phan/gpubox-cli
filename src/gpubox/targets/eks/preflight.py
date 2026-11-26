"""The EKS plan's checks (M4 plan Task 4). `read` makes reads only, under the person's own kube identity: the cluster
answers, KubeRay's CRD is there, that identity holds the rights a deploy, an invoke and a down use in the namespace,
and the namespace's ResourceQuotas. The rest is pure: what M4a doesn't serve on EKS (refusals), the private-only
quota (private_quota), and the ledger's identity (ruling 25). Fix texts name what the person's own access lacks; gpubox
prints no RBAC (privacy is no ingress)."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import TYPE_CHECKING

import yaml

from gpubox import config, state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ledger import HEADER_TARGET_FIELDS
from gpubox.targets.eks import hardware, hyperpod, render
from gpubox.targets.eks.kube import route, shown_context
from gpubox.targets.sagemaker.engine_env import SGLANG_OUTPUT

if TYPE_CHECKING:
    from gpubox.config import AppConfig
    from gpubox.ledger import LedgerState
    from gpubox.targets.eks.kube import Kube
    from gpubox.targets.prepare import DeployPrepared

# What a deploy, a smoke, an invoke, a status and a down call in the namespace, as the person's own identity, from
# their kubectl calls: get (Kube.get), list (Kube.items, the sweep, Kube.events), create and patch (server-side apply
# and its dry run), delete; and kubectl port-forward svc/: get the Service, list (and watch, while none is up) its pods,
# get the pod, create pods/portforward. tests/integration/k3d/test_k3d_rights.py runs the whole flow with exactly these.
RIGHTS = (
    *(
        (verb, kind)
        for kind in ("rayservices.ray.io", "configmaps")
        for verb in ("get", "list", "create", "patch", "delete")
    ),
    *((verb, "rayclusters.ray.io") for verb in ("get", "list")),  # get: status and invoke read the active one's workers
    *((verb, "pods") for verb in ("get", "list", "watch")),
    ("get", "services"),
    ("create", "pods/portforward"),
    ("get", "pods/log"),  # gpubox logs (ruling 32)
    ("list", "events"),
)
# A training run's (spec 2026-11-06 B): its RayJob for the RayService, and no port-forward
TRAIN_RIGHTS = tuple(
    (verb, "rayjobs.ray.io" if kind == "rayservices.ray.io" else kind)
    for verb, kind in RIGHTS
    if kind != "pods/portforward"
)
# S3 mode's ServiceAccount (M4b ruling 36), checked only in S3 mode: the apply's create and patch, down's delete, and
# the get and list of the plan, start and down's sweep
RIGHTS_S3 = tuple((verb, "serviceaccounts") for verb in ("get", "list", "create", "patch", "delete"))
# A plan's identity probe (pod_role.PROBE_API, on a gpubox-made cluster): its create and delete, down's delete of a
# killed apply's, and the token bound to it
RIGHTS_PROBE = (("create", "pods"), ("delete", "pods"), ("create", "serviceaccounts/token"))
# A gpubox-made cluster's missing namespace, which the apply makes (namespace.py): the one cluster-scoped right
RIGHTS_NAMESPACE = (("create", "namespaces"),)
# A multi-node deploy on a gpubox-made cluster reads the GPU NodeClass for the cluster's capacity reservations, so its
# own node group launches into the capacity the cluster was made with (efa_pool.reservations_of)
RIGHTS_POOL = (("get", "nodeclasses.eks.amazonaws.com"),)
KUBERAY_INSTALL = (
    "helm install kuberay-operator kuberay-operator --repo https://ray-project.github.io/kuberay-helm/ "
    "--version 1.7.0 --namespace kuberay-system --create-namespace"
)
PRIVATE_LIMITS = ("services.loadbalancers", "services.nodeports")  # product-decisions' EKS guard
IDENTITY = HEADER_TARGET_FIELDS[TargetName.EKS]  # what the ledger header pins
EKS_LLM_TASKS = frozenset({"chat", "completion"})  # ruling 35's vLLM tasks on Ray Serve LLM: text only, as eks.md says
EKS_SGLANG_TASKS = frozenset(SGLANG_OUTPUT)  # SGLang diffusion on one node, outside Ray (EKS step 1, 2026-11-11)
EKS_TASKS = {"vllm": EKS_LLM_TASKS, "sglang": EKS_SGLANG_TASKS}  # the engines EKS serves, but a Ray app's
# An SGLang deployment's (EKS step 1): its StatefulSet and headless Service for the RayService, no KubeRay object
SGLANG_RIGHTS = (
    *(
        (verb, kind)
        for kind in ("statefulsets.apps", "services", "configmaps")
        for verb in ("get", "list", "create", "patch", "delete")
    ),
    *((verb, "pods") for verb in ("get", "list", "watch", "delete")),  # delete: a changed spec replaces the pods
    ("create", "pods/portforward"),
    ("get", "pods/log"),
    ("list", "events"),
)


def on_eks(engine: str, task: str) -> bool:
    """Whether EKS serves `task` on `engine` (pure): any Ray app, vLLM's text LLMs, SGLang's diffusion."""
    return engine == "ray" or task in EKS_TASKS.get(engine, frozenset())


def quota_yaml(namespace: str) -> str:
    """The private-only ResourceQuota an admin can add, as one line of YAML (a warning is one line)."""
    doc = {
        "apiVersion": "v1",
        "kind": "ResourceQuota",
        "metadata": {"name": "private-only", "namespace": namespace},
        "spec": {"hard": dict.fromkeys(PRIVATE_LIMITS, "0")},
    }
    return yaml.safe_dump(doc, default_flow_style=True, sort_keys=False, width=10**4).strip()


def private_quota(quotas: list[dict]) -> bool:
    """Whether one of the namespace's ResourceQuotas holds both LoadBalancer and NodePort Services at 0."""
    return any(
        all(str(((q.get("spec") or {}).get("hard") or {}).get(k)) == "0" for k in PRIVATE_LIMITS) for q in quotas
    )


def quotas(kube: Kube) -> tuple[list[dict], dict | None]:
    """The namespace's ResourceQuotas ([] when they can't be read), and the warning they make, if any."""
    try:
        quotas = json.loads(kube.run("get", "--output=json", "--", "resourcequotas"))["items"]
    except GpuboxError as e:
        if e.code != "forbidden":
            raise
        return [], {
            "code": "quota-unreadable",
            "message": f"your kube identity can't list ResourceQuotas in "
            f"{kube.namespace}, so gpubox can't tell whether the namespace allows LoadBalancer or NodePort "
            "Services (gpubox makes neither)",
        }
    if private_quota(quotas):
        return quotas, None
    return quotas, {
        "code": "no-private-quota",
        "message": f"no ResourceQuota in {kube.namespace} holds LoadBalancer "
        "and NodePort Services at 0, so the namespace itself would allow one (gpubox makes neither); a "
        f"cluster admin can add this one: {quota_yaml(kube.namespace)}",
    }


QUANTITY = re.compile(r"([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)(m|k|M|G|T|P|E|Ki|Mi|Gi|Ti|Pi|Ei)?\Z")
SUFFIX = {
    "m": Fraction(1, 1000),
    "k": 10**3,
    "M": 10**6,
    "G": 10**9,
    "T": 10**12,
    "P": 10**15,
    "E": 10**18,
    "Ki": 2**10,
    "Mi": 2**20,
    "Gi": 2**30,
    "Ti": 2**40,
    "Pi": 2**50,
    "Ei": 2**60,
}
# Ruling 31: what a second RayCluster asks of a quota; CPU in millicores, memory in bytes. A quota's bare cpu and
# memory are requests (Kubernetes' own aliases).
QUOTA_KEYS = ("requests.cpu", "requests.memory", "limits.memory", "requests.nvidia.com/gpu", "pods")
ALIASES = {"requests.cpu": ("requests.cpu", "cpu"), "requests.memory": ("requests.memory", "memory")}


def parse_quantity(text: str) -> Fraction:
    """A Kubernetes quantity ("3500m", "4Gi", "1e3") in its base unit (pure); ValueError for anything else."""
    if not (m := QUANTITY.match(text.strip())):
        raise ValueError(f"not a Kubernetes quantity: {text[:40]!r}")
    return Fraction(m[1]) * SUFFIX.get(m[2] or "", 1)


def ask(c: dict) -> dict[str, Fraction]:
    """One container's ask by quota key (pure): CPU in millicores, memory in bytes, GPUs from its requests or, where
    only its limits name them, those (Kubernetes copies a limit-only ask into the request)."""
    req, lim = ((c.get("resources") or {}).get(k) or {} for k in ("requests", "limits"))
    return {
        "requests.cpu": parse_quantity(req.get("cpu", "0")) * 1000,
        "requests.memory": parse_quantity(req.get("memory", "0")),
        "limits.memory": parse_quantity(lim.get("memory", "0")),
        "requests.nvidia.com/gpu": parse_quantity(req.get("nvidia.com/gpu", lim.get("nvidia.com/gpu", "0"))),
    }


def need(rs: dict) -> dict[str, int]:
    """What KubeRay's second RayCluster of the rendered RayService asks of the namespace's quota (pure; ruling 31):
    the head pod, with the autoscaler's container KubeRay adds to it, and each worker group at its maxReplicas. A
    pod's ask is Kubernetes' own: the larger of the sum of its containers' and the biggest init container's."""
    cluster = rs["spec"].get("rayClusterConfig") or rs["spec"]["rayClusterSpec"]  # a RayService's, or a RayJob's
    auto = {"resources": (cluster.get("autoscalerOptions") or {}).get("resources") or {}}
    head = cluster["headGroupSpec"]["template"]["spec"]
    pods = [([*head["containers"], auto], head.get("initContainers") or [], 1)]
    for g in cluster["workerGroupSpecs"]:
        spec = g["template"]["spec"]
        pods.append((spec["containers"], spec.get("initContainers") or [], int(g.get("maxReplicas") or 0)))
    total = dict.fromkeys(QUOTA_KEYS, Fraction(0))
    zero = ask({})  # the resource keys, and what a pod with no init container asks before its containers start
    for containers, inits, n in pods:
        total["pods"] += n
        # audit 2026-11-17: the weights fetch's own limit (render.FETCH_LIMIT) tops a small GPU worker's, so the pod's
        # effective limits.memory is the fetch's, and the quota must hold that
        first = [zero, *(ask(c) for c in inits)]
        for key in zero:
            total[key] += n * max(sum(ask(c)[key] for c in containers), *(a[key] for a in first))
    return {k: int(v) for k, v in total.items()}


def headroom(quotas: list[dict], need: dict[str, int]) -> str | None:
    """The first quota resource whose hard minus used can't hold `need` (CPU in millicores), or None (pure)."""
    for q in quotas:
        st = q.get("status") or {}
        hard, used = st.get("hard") or (q.get("spec") or {}).get("hard") or {}, st.get("used") or {}
        for key, want in need.items():
            for k in ALIASES.get(key, (key,)):
                scale = 1000 if key == "requests.cpu" else 1
                if k in hard and (parse_quantity(hard[k]) - parse_quantity(used.get(k, "0"))) * scale < want:
                    return k
    return None


def namespace_missing(kube: Kube) -> GpuboxError | None:
    """namespace-missing when the namespace isn't on the cluster (trial 15: the deploy failed its dry run after the
    approval); None when it is, or when the kube identity may not read namespaces (the dry run then says). On a cluster
    gpubox made the plan makes it instead (read's `made`); the fix here is for any other: the person's own kubectl,
    with the context and the kubeconfig file spelled out (trial 16: placeholders cost the agent a round)."""
    try:
        if kube.get("namespace", kube.namespace) is not None:
            return None
    except GpuboxError as e:
        if e.code == "forbidden":
            return None
        raise
    r = route(kube.context)
    where = f"--kubeconfig {state.kubeconfig_path()} " if r is not None else ""
    return GpuboxError(
        "preflight",
        "namespace-missing",
        f"the namespace {kube.namespace} doesn't exist on the cluster",
        f"create it (a cluster admin's step: kubectl {where}--context {kube.context} create namespace "
        f"{kube.namespace}), or set [eks] namespace in gpubox.toml to one that exists (every cluster has `default`); "
        "then plan again",
    )


def read(
    kube: Kube,
    *,
    s3: bool = False,
    train: bool = False,
    sglang: bool = False,
    probe: bool = False,
    made: bool = False,
    pool: bool = False,
) -> tuple[list[dict], list[dict]]:
    """The plan's cluster reads, in order; raises on a refusal, returns the warnings and the namespace's ResourceQuotas
    ([] when unreadable). `s3`: S3 mode's plan, which checks RIGHTS_S3 too. `sglang`: an SGLang plan, which needs no
    KubeRay and checks SGLANG_RIGHTS. `probe`: a plan with the identity probe, which checks RIGHTS_PROBE. `made`: a
    gpubox-made cluster, where a missing namespace is no refusal: the plan lists its create (namespace.requests) and
    this checks the right to make it. `pool`: a deploy that makes its own EFA node group, which reads the cluster's
    GPU NodeClass (RIGHTS_POOL). Nothing here writes."""
    more = (*(RIGHTS_S3 if s3 else ()), *(RIGHTS_PROBE if probe else ()), *(RIGHTS_POOL if pool else ()))
    kube.run("version", "--output=json")  # reachable: kube.classify names an unreachable cluster or stale credentials
    if missing := namespace_missing(kube):
        if not made:
            raise missing
        more += RIGHTS_NAMESPACE
    if sglang:
        return _rights(kube, (*SGLANG_RIGHTS, *more))
    if train and not kube.explains("rayjobs.spec.submitterPodTemplate"):
        raise GpuboxError(
            "preflight",
            "kuberay-missing",
            f"context {shown_context(kube.context)} serves no KubeRay RayJob CRD (KubeRay 1.6 or later)",
            f"ask your cluster admin to install KubeRay 1.6 or later: {KUBERAY_INSTALL}",
        )
    if not train and not kube.explains("rayservices.spec.upgradeStrategy.type"):
        raise GpuboxError(
            "preflight",
            "kuberay-missing",
            f"context {shown_context(kube.context)} serves no KubeRay "
            "RayService CRD with spec.upgradeStrategy (KubeRay 1.6 or later)",
            f"ask your cluster admin to install KubeRay 1.6 or later: {KUBERAY_INSTALL}",
        )
    return _rights(kube, (*(TRAIN_RIGHTS if train else RIGHTS), *more))


def _rights(kube: Kube, rights: tuple[tuple[str, str], ...]) -> tuple[list[dict], list[dict]]:
    """read's rights checks, then the namespace's ResourceQuotas."""
    for verb, resource in rights:
        if not kube.can_i(verb, resource):
            raise GpuboxError(
                "preflight",
                "access-missing",
                f"your kube identity on {shown_context(kube.context)} lacks {verb} on {resource} in {kube.namespace}",
                "ask your cluster admin for it",
            )
    found, warned = quotas(kube)
    return [warned] if warned else [], found


def priority_class(kube: Kube, name: str | None) -> list[dict]:
    """[eks] priority_class_name's one cluster-scoped read (ruling 34): refused when the cluster has no such
    PriorityClass, a warning when the person's kube identity can't read it; gpubox never creates one."""
    if not name:
        return []
    try:
        found = kube.get("priorityclass", name)
    except GpuboxError as e:
        if e.code != "forbidden":
            raise
        return [
            {
                "code": "priority-class-unread",
                "message": f"your kube identity can't read PriorityClass {name}, so "
                "gpubox can't tell whether it exists; without it, Kubernetes refuses the pods",
            }
        ]
    if found is None:
        raise GpuboxError(
            "preflight",
            "priority-class-missing",
            f"[eks] priority_class_name names {name}, and the cluster has no such PriorityClass",
            "name one of the cluster's own (kubectl get priorityclasses), or remove "
            "priority_class_name; gpubox never creates one",
        )
    return []


LOCALQUEUE = "localqueues.kueue.x-k8s.io"  # kube.get takes the served preferred version (Kueue's v1beta2 today)
_KUEUE_COST = (
    "gpubox doesn't submit through Kueue in this build, so the RayService runs outside your team's queue and "
    "quota accounting; if your admin's Kueue manages workloads without a queue name, it may hold the pods: "
    "the deploy then fails unschedulable"
)


def kueue_of(found: dict | None, error: GpuboxError | None) -> str:
    """What the LocalQueue read says (pure; M4c ruling 43): "queue" (the namespace's queue exists), "served" (Kueue
    runs, no queue here), "none" (the cluster serves no Kueue) or "unread" (Forbidden); any other error re-raises."""
    if error is None:
        return "queue" if found is not None else "served"
    if error.code == "forbidden":
        return "unread"
    if error.code == "kubectl-failed" and "doesn't have a resource type" in error.cause:
        return "none"
    raise error


def kueue_lines(state: str, namespace: str) -> list[dict]:
    """kueue_of's state as the plan's warnings (pure): none for a cluster without Kueue."""
    if state == "none":
        return []
    if state == "unread":
        return [
            {
                "code": "queue-unread",
                "message": f"your kube identity can't read Kueue's LocalQueues in {namespace}, "
                f"so gpubox can't tell whether Kueue manages it; {_KUEUE_COST}",
            }
        ]
    has = (
        f"this namespace has Kueue's LocalQueue {namespace}-localqueue"
        if state == "queue"
        else (
            f"this cluster runs Kueue (no LocalQueue {namespace}-localqueue in {namespace}; HyperPod task governance "
            "makes its team queues in hyperpod-ns-<team> namespaces)"
        )
    )
    return [{"code": "kueue-not-used", "message": f"{has}; {_KUEUE_COST}"}]


def kueue_note(kube: Kube) -> tuple[list[dict], str]:
    """HyperPod's one optional namespaced read (ruling 43): the warnings and kueue_of's state."""
    try:
        found, error = kube.get(LOCALQUEUE, f"{kube.namespace}-localqueue"), None
    except GpuboxError as e:
        found, error = None, e
    state = kueue_of(found, error)
    return kueue_lines(state, kube.namespace), state


ROOM_KEYS = ("cpu", "memory", render.GPU)


def pod_requests(pod: dict) -> dict[str, Fraction]:
    """What the scheduler counts a pod as asking (pure): its containers and sidecars (restartPolicy Always init
    containers) summed, or a plain init container with the sidecars before it if more, plus the pod's overhead."""
    spec = pod.get("spec") or {}

    def ask(c: dict, k: str) -> Fraction:
        return parse_quantity(str(((c.get("resources") or {}).get("requests") or {}).get(k, "0")))

    out = {}
    for k in ROOM_KEYS:
        side, init = Fraction(0), Fraction(0)
        for c in spec.get("initContainers") or []:
            if c.get("restartPolicy") == "Always":
                side += ask(c, k)
            else:
                init = max(init, side + ask(c, k))
        run = side + sum((ask(c, k) for c in spec.get("containers") or []), Fraction(0))
        out[k] = max(run, init) + parse_quantity(str((spec.get("overhead") or {}).get(k, "0")))
    return out


def schedulable(nodes: list[dict]) -> list[dict]:
    """The nodes a HyperPod worker may land on (pure): Ready, not cordoned, and HyperPod-marked Schedulable (the
    worker's HEALTH_AFFINITY)."""
    return [
        n
        for n in nodes
        if not (n.get("spec") or {}).get("unschedulable")
        and (n["metadata"].get("labels") or {}).get(render.HEALTH) == "Schedulable"
        and any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"].get("conditions") or [])
    ]


def offered_slices(nodes: list[dict]) -> dict[str, dict[str, int]]:
    """The MIG slices the usable nodes allocate (pure): {resource: {instance type: count}} for each
    nvidia.com/mig-* resource on the Ready, uncordoned nodes that HyperPod, where it marks them, calls Schedulable."""
    out: dict[str, dict[str, int]] = {}
    for n in nodes:
        labels = n["metadata"].get("labels") or {}
        if (
            (n.get("spec") or {}).get("unschedulable")
            or labels.get(render.HEALTH, "Schedulable") != "Schedulable"
            or not any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"].get("conditions") or [])
        ):
            continue
        t = labels.get(hardware.INSTANCE_LABEL, "")
        for k, v in (n["status"].get("allocatable") or {}).items():
            if k.startswith("nvidia.com/mig-"):
                out.setdefault(k, {})[t] = out.get(k, {}).get(t, 0) + int(v)
    return out


def slices(kube: Kube) -> dict[str, dict[str, int]] | None:
    """offered_slices of the cluster's nodes (one read-only list); None when the person's kube identity can't list
    them."""
    try:
        return offered_slices(json.loads(kube.run("get", "--output=json", "--", "nodes"))["items"])
    except GpuboxError as e:
        if e.code != "forbidden":
            raise
        return None


def node_room(nodes: list[dict], pods: list[dict], *, dep: str, ns: str) -> tuple[tuple[int, int, int], ...]:
    """Each schedulable node's free room, (whole CPUs, whole GiB, GPUs) (pure): its allocatable less what its running
    pods ask (pod_requests), leaving out this deployment's own (the new cluster replaces them, ruling 31)."""
    used: dict[str, dict[str, Fraction]] = {}
    for p in pods:
        meta = p.get("metadata") or {}
        if (p.get("status") or {}).get("phase") in {"Succeeded", "Failed"} or (
            meta.get("namespace") == ns and (meta.get("labels") or {}).get("gpubox/deployment") == dep
        ):
            continue
        on = used.setdefault((p.get("spec") or {}).get("nodeName") or "", dict.fromkeys(ROOM_KEYS, Fraction(0)))
        for k, v in pod_requests(p).items():
            on[k] += v
    out = []
    for n in schedulable(nodes):
        have, taken = n["status"].get("allocatable") or {}, used.get(n["metadata"]["name"]) or {}
        free = {k: parse_quantity(str(have.get(k, "0"))) - taken.get(k, Fraction(0)) for k in ROOM_KEYS}
        cpu, gib, gpus = (max(0, int(v)) for v in (free["cpu"], free["memory"] / 2**30, free[render.GPU]))  # floored
        out.append((cpu, gib, gpus))
    return tuple(out)


def worker_room(kube: Kube, itype: str, *, dep: str) -> tuple[tuple[tuple[int, int, int], ...], list[dict]]:
    """(node_room of the worker type's nodes, the notes) by reads only: the nodes, then each schedulable one's pods
    in every namespace. Unreadable: no room (the catalog size) and a note."""
    try:
        sel = f"--selector={hardware.INSTANCE_LABEL}={itype}"
        nodes = json.loads(kube.run("get", sel, "--output=json", "--", "nodes"))["items"]
        pods = [
            p
            for n in schedulable(nodes)
            for p in json.loads(
                kube.run(
                    "get",
                    "--all-namespaces",
                    f"--field-selector=spec.nodeName={n['metadata']['name']}",
                    "--output=json",
                    "--",
                    "pods",
                )
            )["items"]
        ]
    except GpuboxError as e:
        return (), [
            {
                "code": "hyperpod-room-unread",
                "message": f"gpubox couldn't read how much of the {itype} nodes "
                f"other pods already ask ({e.cause}), so it sizes the worker from the instance type alone; if "
                "the worker stays Pending (Insufficient cpu or memory), ask your cluster admin for get on nodes "
                "and list on pods cluster-wide (read-only)",
            }
        ]
    return node_room(nodes, pods, dep=dep, ns=kube.namespace), []


def room_refusal(
    hp: hyperpod.HyperPod, itype: str, room: tuple[tuple[int, int, int], ...], gpus: int
) -> GpuboxError | None:
    """hyperpod-no-room when the emptiest `itype` node with `gpus` GPUs free holds less than MIN_GPU_WORKER (pure)."""
    free, (cpu, gib) = render.emptiest(room, gpus), render.MIN_GPU_WORKER
    if free is None or (free[0] >= cpu and free[1] >= gib):
        return None
    groups = ", ".join(g.name for g in hp.groups if itype in g.types)
    return GpuboxError(
        "preflight",
        "hyperpod-no-room",
        f"no Ready {itype} node of HyperPod cluster {hp.name}'s "
        f"group {groups} has room for the worker: the emptiest has {free[0]} CPU and {free[1]} GiB free "
        f"beside the pods it runs, and the worker needs at least {cpu} CPU and {gib} GiB",
        "ask your cluster admin to free room on the group's nodes or add a node, or name a bigger "
        f"type in [eks] node_selector ({hardware.INSTANCE_LABEL})",
    )


def refusals(cfg: AppConfig, p: DeployPrepared, gated: bool, *, s3: bool = False) -> None:
    """What EKS doesn't serve (pure): one worker (CPU or GPU, ruling 34) running a Ray app's own app/, or a vLLM
    selection that generates on Ray Serve LLM (M4b ruling 35); in ConfigMap mode with an ungated model fetched in the
    pod and no vendored deps, which S3 mode (`s3`, ruling 36) ships. `image` first: an own image's selection is engine
    `image`."""
    if cfg.image:
        raise GpuboxError(
            "preflight", "image-not-on-eks", "gpubox.toml sets `image`", "own images on EKS land later; remove `image`"
        )
    if cfg.v < config.VERSION:
        raise GpuboxError(
            "preflight",
            "eks-needs-v3",
            f"gpubox.toml is v {cfg.v}; the EKS target needs v {config.VERSION}",
            "run gpubox init --upgrade",
        )
    if not on_eks(p.sel.engine, p.sel.task):  # M4b ruling 35; SGLang diffusion (EKS step 1)
        raise GpuboxError(
            "preflight",
            "engine-not-on-eks",
            f"the plan serves this {shown(p.sel.task)} task on {p.sel.engine}, and EKS "
            "serves Ray apps, text chat and completion LLMs, and video and image generation",
            'set `engine = "ray"` where the task allows it, or deploy to SageMaker',
        )
    if p.sel.engine == "ray" and cfg.eks and cfg.eks.ingress_per_copy != 1:
        raise GpuboxError(
            "preflight",
            "bad-config",
            "`eks.ingress_per_copy` sizes the OpenAiIngress of an LLM that EKS serves on vLLM; a Ray app has none",
            "remove ingress_per_copy from [eks]",
        )
    if s3:
        return
    if p.deps is not None:
        names = ", ".join(x.name for x in p.deps.lock.vendored[:5])
        raise GpuboxError(
            "preflight",
            "configmap-no-deps",
            f"{p.deps.input.rel} needs packages the image doesn't have ({names})",
            "ConfigMap mode ships app/ only, on the packages the Ray image already has; S3 mode ships "
            'vendored deps: remove [eks] ship = "configmap" (gpubox bootstrap print --eks says what an admin applies)',
        )
    if cfg.source:
        raise GpuboxError(
            "preflight",
            "source-on-configmap",
            f"{shown(cfg.model)}'s files are in {shown(cfg.source)}, not on the Hub",
            "ConfigMap mode downloads the weights from the Hub in the pod; S3 mode stages them from there: remove "
            '[eks] ship = "configmap" (gpubox bootstrap print --eks says what an admin applies)',
        )
    for repo in [cfg.model] * gated + [e.repo for e in p.extras if e.gated]:  # [weights.<name>]'s too (part C)
        raise GpuboxError(
            "preflight",
            "gated-on-eks",
            f"{shown(repo)} is gated or private on the Hub",
            "pods never get your token, and ConfigMap mode downloads in the pod; S3 mode stages from your "
            'machine: remove [eks] ship = "configmap" (gpubox bootstrap print --eks says what an admin applies)',
        )


def ledger_identity(st: LedgerState, fields: dict) -> None:
    """Ruling 25: while the ledger's generation has live objects, they sit under its header's context, cluster and
    namespace, so a plan for any other one is refused (pure). A finished generation (down) passes."""
    h = st.header
    if h is None or not st.live():
        return
    arn = hyperpod.header_of(st).get("hyperpod_arn")  # the newest plan's, not the generation's first
    if arn and fields.get("hyperpod_arn") and arn != fields["hyperpod_arn"]:
        raise GpuboxError(
            "preflight",
            "identity-mismatch",
            "this plan's HyperPod cluster isn't the one this deployment's live objects sit on",
            f"`gpubox down -d {h.get('deployment')}` first; it still has objects in {h.get('namespace')}",
        )
    if all(h.get(k) == fields.get(k) for k in IDENTITY):
        return
    cluster = str(h.get("cluster_arn", "")).rsplit("/", 1)[-1]  # the cluster's own name, never its ARN
    raise GpuboxError(
        "preflight",
        "identity-mismatch",
        "this plan's context, cluster or namespace isn't the one this deployment's live objects sit in",
        f"`gpubox down -d {h.get('deployment')}` first; it still has objects in {h.get('namespace')} on {cluster}",
    )

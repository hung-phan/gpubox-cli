"""SGLang diffusion on EKS (EKS step 1, research 2026-11-11): the pinned SGLang image and gpubox's adapter, as on
SageMaker, run as a StatefulSet of [scale] max copies, each one pod on every GPU of each of [eks] nodes nodes, outside
Ray. In S3 mode the ServiceAccount, then the adapter's code ConfigMap, above one pod the headless Service that names
the pods (the ranks' rendezvous, in-cluster callers), then the StatefulSet. gpubox reaches a copy's rank 0 only
through a loopback `kubectl port-forward pod/gpubox-<id>-<k x nodes>` (no ClusterIP, no ingress), where the adapter
answers /ping and /invocations on the Serve port; a job's state lives in its copy, so `tries` sends a new job to a
copy with a free replica and a job's later calls to the copy that holds it. Above one node every pod asks its node's
EFA, and the deploy fails when NCCL fell back to TCP (slower than one node, measured). stop and start set the replicas
to 0 and back; down deletes it as the RayService (teardown)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import re
import time
from typing import TYPE_CHECKING

from gpubox import config, efa, state
from gpubox.config import TargetName
from gpubox.contracts import catalog
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.ledger import HEADER_TARGET_FIELDS, Ledger
from gpubox.phases import Phases
from gpubox.targets.base import Command, TargetPlan
from gpubox.targets.eks import (
    efa_pool,
    hardware,
    namespace,
    portforward,
    preflight,
    rayservice,
    render,
    teardown,
    workload,
)
from gpubox.targets.eks.kube import K8sObject, Kube, pin, shown_context
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.rayservice import identity
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.sagemaker.engine_env import SGLANG_OUTPUT
from gpubox.targets.smoke import smoke_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.events import Emitter, PhaseDetail
    from gpubox.ledger import LedgerState
    from gpubox.targets.base import PlanContext
    from gpubox.targets.eks.workload import DeployedPlans, DeployFlow
    from gpubox.targets.prepare import DeployPrepared

RUNS = "one SGLang pod on every GPU of each node until gpubox stop or down; it never scales to zero by itself"
ROUTE = "/invocations"  # the adapter's one call route, as SageMaker's InvokeEndpoint reaches it
READY_S = 45 * 60  # a p4d's start, the copy of ~150 GB of weights, and SGLang's load (SageMaker's T2: ~12 min)
GONE_S = 300  # stop: the pod's SIGTERM grace and its delete
GPU_UNKNOWN = (
    "[eks] node_selector names no GPU node type gpubox knows, so it can't split the node for SGLang",
    (
        'name one: [eks.node_selector] "node.kubernetes.io/instance-type" = "p4d.24xlarge" '
        "(gpubox init --on eks --instance-type writes it)"
    ),
)
ONE_NODE = {
    "code": "eks-sglang",
    "message": "SGLang runs as one pod on every GPU of each node, outside Ray: the nodes bill whole while the pods "
    "run, until gpubox stop or down; idle and wake don't apply (the pods never scale to zero by themselves); "
    "gpubox invoke --job and gpubox ui send a new job to a copy with a free GPU set, through a port-forward on "
    "127.0.0.1, and its later calls to that copy",
}
# [eks] nodes (human 2026-11-11: an opt-in suggestion, never automatic). A 144 GB video model, 15 s 1344x768 at 10 steps on
# p4d.24xlarge, the warm job (docs/spikes/bench/eks-sglang.json): 199 s on 1 node, 110 s on 2 over EFA (1.8x, 1.1x the
# node-seconds), 261 s on 2 over TCP; 4 over EFA denoise faster, but SGLang's VAE decode takes minutes there
MEASURED = (
    "measured on a 144 GB video model (15 s of 1344x768, p4d.24xlarge): a 50-step job with an image condition takes "
    "521.3 s on 2 nodes against 903.1 s on 1 (1.73x faster, 1.15x the node cost a job), and at 10 steps 110 s "
    "against 199 s (1.8x); a short job gains nothing (a distilled 8-step model's 5 s video: 16 s on 1 or 2)"
)
# Measured 2026-11-18 on a gpubox-made Auto Mode cluster: every p4d reported NetworkingReady False with reason
# InterfaceNotUp, because Bottlerocket attaches the EFA interface and never configures it, and EKS replaces a node in
# that state after 30 minutes (node-repair.html: on Auto Mode the reason is ignored, the pods are deleted with a
# minimal grace period, and both PodDisruptionBudgets and karpenter.sh/do-not-disrupt are bypassed). On a gpubox
# cluster this is now gone: the deploy makes its own AL2023 node group (efa_pool), which reports nothing wrong. On
# anyone else's cluster the warning stands, and only the accidental brake (repair stops above 20% unhealthy nodes in a
# pool, and a pool of EFA nodes only is 100% unhealthy) holds it off.
NODE_REPAIR = (
    "on this cluster a job over 30 minutes can be killed: an EFA interface the CNI leaves unaddressed makes every EFA "
    "node report NetworkingReady False, and EKS replaces a node in that state after 30 minutes, deleting its pods "
    "with a minimal grace period (it ignores PodDisruptionBudgets). Nothing happens while every node in the GPU pool "
    "has EFA, because repair stops above 20% unhealthy nodes in a pool; it can happen once that pool also runs GPU "
    "nodes without EFA. Keep a job under 30 minutes (the measured one is 8.7), or expect to send it again. A cluster "
    "gpubox made is not affected: its multi-node nodes run on an AL2023 node group gpubox makes for the deployment"
)
NODES_SUGGEST = (
    "a long video job can run over 2 nodes: set nodes = 2 in [eks] (2 nodes bill; EFA between them); "
    f"{MEASURED}. For more jobs an hour or a lower cost, let Serve run more one-node replicas instead "
    "([scale] max = 2: 18 to 35 jobs an hour measured)"
)
SLOW_DECODE = (
    "SGLang's VAE decode is slow over 4 nodes: measured 479 s against 34 s on 2, so a job took longer "
    "than on 1 node; use 2"
)
NODE_FLAGS = {  # above one node: the measured run's (auto mode probes num_gpus local GPUs; warmup reads pod 0's files)
    "--performance-mode": "manual",
    "--layerwise-offload-components": "default",
    "--warmup-mode": "off",
    "--encoder-parallel": "replicate",
}
KIND = "statefulset"
LAYOUT_ARGS = ("ulysses_degree", "ring_degree", "enable_cfg_parallel", "performance_mode", "use_fsdp_inference")


def deployed(st: LedgerState) -> bool:
    """Whether the ledger's deployment is SGLang's (pure): it made a StatefulSet."""
    header = st.header or {}
    name = render.rayservice_name(str(header.get("deployment")))
    return (KIND, name) in st.resources


def plan(
    ctx: PlanContext,
    p: DeployPrepared,
    *,
    kube: Kube,
    fields: dict,
    region: str,
    reader,
    mode: str,
    account: str | None,
    notes: list[dict],
    s3: dict | None,
    blobs: list[dict],
    fetch: dict | None,
    releases: Callable[[list[dict]], list[dict]],
    probe: bool = False,
    outputs: dict[str, str] | None = None,
) -> TargetPlan:
    """The SGLang deploy plan: the node's catalog row ([eks] node_selector), SageMaker's SGLang render on it
    (engine_render: [engine_args] checked, diffusion_layout.sglang_layout's split, the adapter's env), the pinned
    images in the cluster's region, the manifests and their linter, then the cluster reads and the live objects.
    `outputs`: a gpubox-made cluster's stack outputs, which this deployment's own EFA node group is built from."""
    cfg = ctx.app
    eks = cfg.eks
    if eks is None or fetch is None or p.bundle is None:
        raise ValueError("an SGLang plan has [eks], a model and the adapter bundle")
    refuse_layout_args(eks.nodes, cfg.engine_args)  # before the render: its own check measures one node (see there)
    row, eng, lay, gpus, video = rendered(ctx, p)
    env = eng.env
    lo, copies = config.bounds(cfg)
    if copies > 1 and lo != copies:
        raise GpuboxError(
            "preflight",
            "eks-sglang-copies-fixed",
            f"[scale] asks {lo} to {copies} copies, and over [eks] nodes SGLang's copies never scale by themselves",
            f'set preset = "fixed" and max = {copies} in [scale] (each copy bills its nodes while deployed)',
        )
    pool, pool_notes = [], []
    if eks.nodes > 1:
        refuse_nodes(eks.nodes, video=video, efa=row.efa, lay=lay, args=cfg.engine_args)
        env = {**env, "GPUBOX_SGLANG_ARGV": spread(env["GPUBOX_SGLANG_ARGV"], eks.nodes, gpus, lay.split)}
        if eks.gpubox_cluster:  # its own node group, which the apply makes before any pod (human 2026-11-18)
            pool, pool_notes = efa_pool.plan_of(
                cfg,
                outputs or {},
                kube=kube,
                source=reader,
                region=region,
                cluster=str(fields["cluster_arn"]).rsplit("/", 1)[-1],
                nodes=eks.nodes * copies,
                row=row,
                weights_gib=p.size / 2**30,
            )
    image = images.served(reader, eng.engine, region).uri
    copier = images.served(reader, images.engine(render.SGLANG_COPIER), region).uri
    sts = render.sglang_statefulset(
        cfg,
        image=image,
        copier=copier,
        bundle=p.bundle,
        env=env,
        row=row,
        gpus=gpus,
        fetch=fetch,
        s3=s3,
    )
    m = [*([render.service_account(cfg)] if s3 else []), render.code_configmap(cfg, p.bundle)]
    m += [*([render.sglang_service(cfg)] if render.sglang_headless(cfg) else []), sts]
    render.lint(
        m,
        cfg.deployment,
        eks.namespace,
        eks.priority_class_name,
        render.s3_where(fields["cluster_arn"]),
        gpubox_cluster=eks.gpubox_cluster,
        top="StatefulSet",
    )
    lines = [
        ONE_NODE,
        layout_line(row, lay, sts, pool=bool(pool)),
        *nodes_lines(eks.nodes, video=video, efa=row.efa, split=lay.split, gpus=gpus, made=eks.gpubox_cluster),
        *([copies_line(copies, eks.nodes)] if copies > 1 else []),
        *pool_notes,
    ]
    found, _quotas = preflight.read(
        kube,
        s3=s3 is not None,
        sglang=True,
        probe=probe,
        made=eks.gpubox_cluster,
        pool=bool(pool),  # its own node group: the plan read the cluster's NodeClass for its capacity reservations
    )
    found += preflight.priority_class(kube, eks.priority_class_name)
    ns_reqs, ns_notes = namespace.plan(kube, eks.gpubox_cluster)
    name = render.rayservice_name(cfg.deployment)
    live = {
        (KIND, name): kube.get(KIND, name),
        ("service", name): kube.get("service", name),
        ("configmap", render.code_name(cfg.deployment)): kube.get("configmap", render.code_name(cfg.deployment)),
        ("serviceaccount", name): kube.get("serviceaccount", name) if s3 else None,
    }
    reqs = requests_for(m, live) + gone_service(name, live["service", name], render.sglang_headless(cfg))
    reqs += ([] if s3 else [weights_record(name, p.selected)]) + blobs
    reqs += releases(blobs)
    reqs = [*ns_reqs, *reqs, *pool]
    contract = catalog.load().contract(p.sel.task, "sglang", deployment=cfg.deployment, models=(cfg.deployment,))
    where = {"account": account, "region": region} if s3 else {}
    return TargetPlan(
        target_fields={**fields, "ship_mode": mode, **where},
        requests=reqs,
        instance_type=None,
        price_per_hour="unknown",
        idle_tail="unknown",
        warnings=[*lines, *ns_notes, *notes, *found, *p.warnings],
        wake=cfg.wake,
        smoke=p.smoke,
        contract=contract.to_dict(),
    )


def rendered(ctx: PlanContext, p: DeployPrepared):
    """The node's catalog row ([eks] node_selector), SageMaker's SGLang render on it (engine_render: [engine_args]
    checked, diffusion_layout.sglang_layout's split, the adapter's env), its layout, the node's GPUs (the pod holds
    them all; SGLang's replicas use gpus x replicas of them), and whether the model makes video."""
    cfg = ctx.app
    row = hardware.row_for(cfg.eks.node_selector if cfg.eks else {})
    if row is None or not row.gpu:
        raise GpuboxError("preflight", "gpu-unknown", *GPU_UNKNOWN)
    eng = engine_render(
        p.sel,
        dataclasses.replace(cfg, instance_type=row.type),
        p.files,
        instance=row.type,
        weights_bytes=p.size,
        accept_quality_risk=ctx.accept_quality_risk,
        staged=p.selected,
    )
    if eng.sglang is None:
        raise ValueError("an SGLang render has a layout")
    return row, eng, eng.sglang, int(row.gpu["count"]), SGLANG_OUTPUT[p.sel.task] == "video"


def layout_line(row, lay, pod_of: dict, *, pool: bool = False) -> dict:
    """The card's layout line (pure), from the StatefulSet whose sglang container it reads. `pool`: the deployment's
    own EFA node group makes the nodes (efa_pool), so Karpenter does not pick them."""
    res = pod_of["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"]
    who = "gpubox makes the nodes (its own node group)" if pool else "Karpenter picks the node, not gpubox"
    return {
        "code": "eks-sglang-layout",
        "message": f"SGLang on {row.type.removeprefix('ml.')}: {lay.replicas} replica(s) of {lay.gpus} GPUs "
        f"({lay.why}); the pod asks {row.gpu['count']} {render.GPU}, {res['cpu']} CPU and {res['memory']}; {who}; "
        "price unknown (the cluster's)",
    }


# [eks] nodes = 1 (research 2026-11-13): SGLang beside Ray Serve, scaled by [scale] as an LLM's copies
SERVE = {
    "code": "eks-sglang-serve",
    "message": "SGLang runs beside Ray Serve, one replica a node on all its GPUs, [scale] min to max replicas as an "
    "LLM's (each node bills whole while it runs; a new one serves in 7 to 14 min, which a job waits out at min 0). "
    "A job is one call held open until its result is in your gpubox bucket at jobs/<id>/<job id> (the deployment's "
    "role writes only there; you pay for what stays): Serve queues the jobs past one a replica and adds a node for "
    'a backlog. gpubox invoke --job holds that call (name the job with "id" to find it again if the call drops); '
    "a pod in the cluster POSTs it to gpubox-<id>-serve-svc.<namespace>.svc:8000 (a long call sends spaces until its "
    "JSON, an error's status in it as http_status). status, fetch and delete read S3 "
    "and never wait for a job",
}
NEEDS_S3 = (
    "SGLang on Ray Serve puts each job's result in the gpubox bucket (S3 mode), and this plan is in ConfigMap mode",
    'remove ship = "configmap" from [eks], then set up S3 mode (gpubox bootstrap print --eks prints the role)',
)


def jobs_render(ctx: PlanContext, p: DeployPrepared, *, reader, region: str, s3: dict | None):
    """[eks] nodes = 1's manifests (research 2026-11-13): S3 mode's ServiceAccount, the code ConfigMap of `p`'s
    bundle (the adapter and the Serve app: adapter_bundle with jobs), and the RayService whose worker pod holds the
    StatefulSet's sglang container (render.sglang_rayservice, the adapter at JOBS_PORT on 127.0.0.1); with the
    card's lines. ConfigMap mode is refused: the jobs live in S3."""
    if s3 is None or p.bundle is None:
        raise GpuboxError("preflight", "eks-sglang-needs-s3", *NEEDS_S3)
    cfg = ctx.app
    row, eng, lay, gpus, video = rendered(ctx, p)
    image = images.served(reader, eng.engine, region).uri
    ray = images.served(reader, images.engine(render.SGLANG_COPIER), region).uri
    bundle = p.bundle
    sts = render.sglang_statefulset(
        cfg,
        image=image,
        copier=ray,
        bundle=bundle,
        env={**eng.env, "GPUBOX_SGLANG_BIND": "127.0.0.1"},
        row=row,
        gpus=gpus,
        fetch={},
        s3=s3,
        port=render.JOBS_PORT,
    )
    rs = render.sglang_rayservice(cfg, image=ray, sglang=sts, s3=s3, output=SGLANG_OUTPUT[p.sel.task], bundle=bundle)
    lines = [SERVE, layout_line(row, lay, sts), *nodes_lines(1, video=video, efa=row.efa, split=lay.split, gpus=gpus)]
    return [render.service_account(cfg), render.code_configmap(cfg, bundle), rs], lines


def copies_line(copies: int, nodes: int) -> dict:
    """The card's [scale] copies line (pure): what runs, what bills, and where a job goes."""
    return {
        "code": "eks-sglang-copies",
        "message": f"{copies} copies ([scale] max), each its own {nodes} node(s): all {copies * nodes} nodes bill "
        "whole; gpubox invoke --job and gpubox ui send a new job to a copy with a free GPU set (each queues 2 a GPU "
        "set when all are busy), and its later calls to that copy. A pod in the cluster calls copy k at "
        f"gpubox-<id>-<k x {nodes}>.gpubox-<id>.<namespace>.svc:8000 (POST /invocations): it submits with "
        '"queue": false to each copy in turn, then without it on busy (429), and sends the job\'s status, fetch '
        "and delete to the copy that took it",
    }


def refuse_layout_args(nodes: int, args: dict) -> None:
    """[engine_args] that would set the layout, refused above one node (pure): gpubox sets the one measured layout
    across the nodes itself.

    `plan` asks this BEFORE it renders, because the render's own check measures a user's split against one node's GPUs
    (diffusion_layout: a replica is one node there) and refuses a correct two-node split with gpus-dont-split, naming a
    product the user must not set. That message sent the montage session's human looking for a gpubox bug on
    2026-11-17; the rule they had hit is this one."""
    layout = [k for k in LAYOUT_ARGS if k in args]
    if nodes > 1 and layout:
        raise GpuboxError(
            "preflight",
            "eks-nodes-layout",
            f"[eks] nodes = {nodes}: [engine_args] sets {', '.join(layout)}, and gpubox sets the layout across "
            "nodes itself (Ulysses in a node, ring across them: the measured split)",
            "remove them, or nodes from [eks]",
        )


def refuse_nodes(nodes: int, *, video: bool, efa: int, lay, args: dict) -> None:
    """[eks] nodes > 1's refusals (pure): a video job only (an image is a second or two), a node type with EFA (over
    TCP the measured job is slower than on one node), the model one replica on a node's GPUs with its DiT there, not
    streamed from host memory (the ranks split it no other way), and no [engine_args] layout (refuse_layout_args)."""
    refuse_layout_args(nodes, args)
    if not video:
        why = ("eks-nodes-video-only", "one image takes seconds on one node", "remove nodes from [eks]")
    elif not efa:
        why = (
            "eks-nodes-need-efa",
            "its node type has no EFA, and over TCP a job is slower than on one node",
            'pick a type with EFA ("p4d.24xlarge", "p5.48xlarge"), or remove nodes from [eks]',
        )
    elif lay.replicas != 1 or lay.streams:
        why = (
            "eks-nodes-layout",
            "the model isn't one replica on one node's GPUs with its DiT on them",
            "remove nodes from [eks]",
        )
    else:
        return
    raise GpuboxError("preflight", why[0], f"[eks] nodes = {nodes}: {why[1]}", why[2])


def spread(raw: str, nodes: int, gpus: int, split: tuple[int, int] | None) -> str:
    """GPUBOX_SGLANG_ARGV over `nodes` nodes of `gpus` GPUs (pure): every GPU, the node's Ulysses x ring with the ring
    `nodes` times longer (Ulysses all-to-all stays inside a node, on NVLink), FSDP as hybrid (sharded in a node,
    replicated across), and NODE_FLAGS. The adapter adds --nnodes, --node-rank and --dist-init-addr."""
    flat = json.loads(raw)
    flags = dict(zip(flat[::2], flat[1::2], strict=True))
    u, r = split or (gpus, 1)
    flags |= {"--num-gpus": str(gpus * nodes), "--ulysses-degree": str(u), "--ring-degree": str(r * nodes)}
    if flags.get("--use-fsdp-inference") == "true":
        flags |= {"--hsdp-shard-dim": str(gpus), "--hsdp-replicate-dim": str(nodes)}
    flags |= NODE_FLAGS
    return json.dumps([x for kv in flags.items() for x in kv])


def nodes_lines(
    nodes: int, *, video: bool, efa: int, split: tuple[int, int] | None, gpus: int, made: bool = False
) -> list[dict]:
    """The card's [eks] nodes lines (pure): above one node what runs and bills, and at 4 the slow decode; on one node
    of a video model on a type with EFA, the suggestion (opt-in, never automatic: it costs more a job). `made`: a
    cluster gpubox made, whose own node group answers the node-repair warning (efa_pool), so it is not shown."""
    if nodes == 1:
        return [{"code": "eks-sglang-nodes", "message": NODES_SUGGEST}] if video and efa else []
    u, r = split or (gpus, 1)
    out = [
        {
            "code": "eks-sglang-nodes",
            "message": f"one job runs over {nodes} nodes ([eks] nodes): a pod on each, all {nodes} nodes bill "
            f"whole; Ulysses {u} in a node x ring {r * nodes}, hybrid FSDP; EFA: in use, {efa} devices a node "
            "(the deploy checks that NCCL takes EFA, and fails if it fell back to TCP); "
            f"{MEASURED}",
        }
    ]
    if not made:  # a gpubox cluster's own node group reports no false condition (efa_pool)
        out.append({"code": "eks-sglang-node-repair", "message": NODE_REPAIR})
    return [*out, {"code": "eks-sglang-slow-decode", "message": SLOW_DECODE}] if nodes >= 4 else out


def nccl_network(log: str) -> str | None:
    """The network NCCL took, from its INIT lines in a pod's log (pure): "efa" when every communicator took
    aws-ofi-nccl's libfabric and it picked the efa provider, "socket" when any took another (TCP), or None before NCCL
    started."""
    nets = set(re.findall(r"NCCL INFO Using network (\w+)", log))
    if not nets:
        return None
    return "efa" if nets == {"Libfabric"} and "NET/OFI Selected provider is efa" in log else "socket"


def weights_record(name: str, selected) -> dict:
    """ConfigMap mode's view-only record of the files the init container fetches, for the card."""
    files = list(selected)
    return {
        "kind": "weights",
        "name": name,
        "action": "none",
        "api": "none",
        "request": {"Files": [f for f, _ in files], "Sizes": dict(files)},
    }


def requests_for(manifests: list[dict], live: dict) -> list[dict]:
    """One request per manifest (pure; ruling 12): a create with none live; none at the live spec hash (the code
    ConfigMap: the live bundle; the Service: its spec) and, for the StatefulSet, its nodes running; else an update. The
    StatefulSet carries the live identity the apply checks again, and the eks-deploy flow."""
    reqs = []
    for m in manifests:
        kind, name = m["kind"].lower(), m["metadata"]["name"]
        obj = live.get((kind, name))
        if kind == "configmap":
            same = obj is not None and K8sObject(obj).annotation("gpubox/bundle") == K8sObject(m).annotation(
                "gpubox/bundle"
            )
        elif kind == "service":  # its spec is the deployment's alone (lint), and the server adds its own fields
            same = obj is not None
        else:
            same = obj is not None and K8sObject(obj).spec_sha == K8sObject(m).spec_sha
        if kind == KIND and obj is not None:
            same = same and (obj.get("spec") or {}).get("replicas") == render.replicas_of(m) and not stale(obj)
        action = "create" if obj is None else "none" if same else "update"
        r = {"kind": kind, "name": name, "action": action, "api": "kubectl:apply", "request": m}
        if kind == KIND:
            r |= {"live": identity(obj), "flow": "eks-deploy"}
        reqs.append(r)
    return reqs


def stale(d: dict) -> bool:
    """Whether some pod still runs an older revision of the StatefulSet (pure): OnDelete leaves them until gpubox
    deletes them, so a deploy killed between its apply and that delete leaves them for the next one to replace.
    updatedReplicas counts the pods on the update revision; currentRevision never moves under OnDelete (real run
    2026-11-11: every pod on the new revision, currentRevision still the old one), so it isn't read."""
    st, want = d.get("status") or {}, int((d.get("spec") or {}).get("replicas") or 0)
    return int(st.get("updatedReplicas") or 0) < want


def gone_service(name: str, live: dict | None, headless: bool) -> list[dict]:
    """On one node and one copy (not `headless`), the headless Service an earlier deploy left (pure): its delete
    request; else none."""
    if headless or live is None:
        return []
    return [
        {
            "kind": "service",
            "name": name,
            "action": "delete",
            "api": "kubectl:delete",
            "request": {"kind": "service", "name": name},
        }
    ]


def engine_changed(st: LedgerState, statefulset: bool) -> None:
    """A deployment ID's kind is fixed while it is deployed (pure): SGLang's StatefulSet ([eks] nodes > 1) and a
    RayService (a Ray app, an LLM, or SGLang on Ray Serve) never share one ID, so neither deploy replaces, or deletes
    the pods of, the other's."""
    kinds = {r.resource_kind for r in st.live()}
    other = "rayservice" if statefulset else KIND
    if other in kinds:
        names = {"rayservice": "a RayService", KIND: "SGLang's StatefulSet over [eks] nodes"}
        raise GpuboxError(
            "preflight",
            "engine-changed",
            f"this deployment runs {names[other]} now, and the plan deploys "
            f"{names[KIND if other == 'rayservice' else 'rayservice']} under the same ID",
            # `down` first restages the weights, which is an hour and real money on a big model. A new ID reuses the
            # staged blob, which is content-keyed and shared, so only the order matters (2026-11-17: a person paid
            # the restage to change one key).
            "to keep the staged weights, deploy the new setup under a new deployment ID first (gpubox init ... then "
            "deploy), then gpubox down this one; its weights are shared, so nothing is staged twice. Or run gpubox "
            "down first and deploy this ID again, which stages the weights afresh",
        )


def check(kube: Kube, plan: dict, reqs: list[dict], live: dict, st: LedgerState) -> bool:
    """apply-check's refusals before any write (rayservice.check's, for a StatefulSet): a same-named object this deployment
    didn't make, a live StatefulSet changed since the plan, a reused object gone, then the server's dry run and the
    delete right down needs. True when the plan changes something."""
    dep, ns = plan["deployment"], plan["namespace"]
    if name := rayservice.foreign([r["request"] for r in reqs], live, st, dep):
        raise GpuboxError(
            "preflight",
            "foreign-object",
            f"{name} is in {ns} already, and this deployment didn't create it, so gpubox leaves it as it is",
            "remove it yourself if it is yours to remove, or deploy under another deployment ID (gpubox init)",
        )
    d = EksPlan({"requests": reqs}).request(Kind.STATEFULSET)
    if identity(live[KIND, d["name"]]) != d.get("live"):
        raise GpuboxError(
            "preflight", "plan-changed", "the live StatefulSet changed after the plan", "plan again and approve it"
        )
    if gone := [r["name"] for r in reqs if r["action"] == "none" and live[r["kind"], r["name"]] is None]:
        raise GpuboxError(
            "preflight", "plan-changed", f"{gone[0]} is gone since the plan, which reuses it", "plan again"
        )
    changed = any(r["action"] != "none" for r in reqs)
    if changed:
        try:
            kube.diff([r["request"] for r in reqs])
        except GpuboxError as e:
            if e.code not in {"kubectl-failed", "forbidden"}:
                raise
            raise rayservice.dry_run_refused(e.cause, ns) from None
    if not kube.can_i("delete", "statefulsets.apps"):
        raise GpuboxError(
            "preflight",
            "access-missing",
            f"your kube identity lacks delete on statefulsets.apps in {ns}, and gpubox down will need it",
            "ask your cluster admin for it",
        )
    return changed


def still_runs(dep: str) -> Callable[[GpuboxError], GpuboxError]:
    """Phases.on_failure once the StatefulSet exists: what still bills, and gpubox down."""
    note = f"the SGLang pods still run, and their nodes bill: gpubox stop or gpubox down -d {dep} removes them"

    def add(err: GpuboxError) -> GpuboxError:
        if note not in err.cause:
            err.cause = f"{err.cause} ({note})"
        return err

    return add


def pods(kube: Kube, dep: str) -> list[dict]:
    return kube.items("pods", f"gpubox/deployment={dep}")


def come_up(kube: Kube, plan: dict, step, *, schedule_s: int | None = None) -> None:
    """The waits for the pods, on the plan's pinned cluster: scheduled (a node each from Karpenter), their init
    containers' weights copy and their image (pod_failure ends it at once), then the adapters up: the StatefulSet's
    ready replicas (the adapter's /ping). Each inside step(its phase): a deploy's own phases, or a start's one phase."""
    dep, name = plan["deployment"], render.rayservice_name(plan["deployment"])
    sts = EksPlan(plan).request(Kind.STATEFULSET)["request"]
    n, nodes = render.replicas_of(sts), render.nodes_of(sts)
    end = time.monotonic() + (schedule_s or rayservice.SCHEDULE_S)
    with step("pods-scheduled"):
        pin(plan["context"], plan)
        found, ok = rayservice.poll(lambda: pods(kube, dep), lambda p: rayservice.scheduled(p, n), end)
        if not ok:
            events = [e for x in found for e in kube.events("Pod", x["metadata"]["name"])]
            raise rayservice.unschedulable(events, found, schedule_s=schedule_s or rayservice.SCHEDULE_S, rs=None)
    end = time.monotonic() + READY_S
    with step("image-pull"):
        _, ok = rayservice.poll(
            lambda: pods(kube, dep), lambda p: _failed_or(p, rayservice.running(p, n), nodes, kube), end
        )
        if not ok:
            raise GpuboxError(
                "container", "timeout", f"the pods didn't run in {READY_S // 60} min", "kubectl describe the pods"
            )
    with step("serve-deploy"):
        _, ok = rayservice.poll(
            lambda: (kube.get(KIND, name), pods(kube, dep)),
            lambda got: _failed_or(got[1], ready(got[0]), nodes, kube),
            end,
        )
        if not ok:
            raise GpuboxError(
                "health",
                "timeout",
                f"SGLang didn't answer /ping in {READY_S // 60} min",
                f"gpubox logs -d {dep} says why (the adapter's and SGLang's lines)",
            )


def node_health(kube: Kube | None) -> list[dict]:
    """Every node, for with_node_health, or none. Read on the way out of a failure only, so it costs one kubectl and
    never slows a poll; a read the role may not have (or a cluster mid-change) must never replace the real error,
    so it is suppressed rather than raised."""
    if kube is None:
        return []
    with contextlib.suppress(Exception):
        return json.loads(kube.run("get", "--output=json", "--", "nodes"))["items"]
    return []


def _failed_or(found: list[dict], done: bool, nodes: int, kube: Kube | None = None) -> bool:
    if e := rayservice.pod_failure(found) or restarted(found, nodes):
        # only here, on the way out: an unhealthy node is the cause a pod's own status cannot show (with_node_health)
        raise with_node_health(e, found, node_health(kube), kube.context if kube else "")
    return done


def restarted(found: list[dict], nodes: int) -> GpuboxError | None:
    """Above one node, a rank whose container restarted (pure): the other ranks lost it, so its jobs hang. The deploy
    and start make fresh pods (restarts 0), so any restart since then counts; one node's copy restarts on its own.

    The cause carries how the dead run ended (lastState.terminated), because that record does not keep: `--previous`
    holds one container, so by the third restart the first reason is gone for good, and a run killed by the kernel
    or a peer printed nothing to its log anyway. A real 2026-11-17 hunt cost a person ~$70 of p4d time because this
    error named the restart and not the reason."""
    if nodes < 2:
        return None
    for p in found:
        worst = max(
            (p.get("status") or {}).get("containerStatuses") or [],
            key=lambda c: int(c.get("restartCount") or 0),
            default={},
        )
        if n := int(worst.get("restartCount") or 0):
            last = (worst.get("lastState") or {}).get("terminated") or {}
            code = last.get("exitCode")
            # exit 1 "Error" is what a killed SGLang child looks like: the adapter is pid 1 and returns 1, so the
            # kernel's own OOMKilled never reaches the container's status (audit of the 2026-11-17 hunt)
            why = f" ({last.get('reason') or 'no reason'}, exit code {code})" if last else ""
            return GpuboxError(
                "health",
                "rank-restarted",
                f"pod {p['metadata']['name']} restarted {n} time(s){why}, and the other nodes' ranks lost it, "
                "so jobs hang",
                "gpubox stop, then gpubox start",
            )
    return None


# A node condition that is False and is not the kubelet's own Ready: the EKS node monitoring agent raises these, and
# Auto Mode's auto-repair may take 20 min or more to act on one, or never.
#
# This is CONTEXT for a failure that already happened, never a verdict, and the reason is a measurement from
# 2026-11-17: every p4d of a gpubox-made cluster reported NetworkingReady=False (InterfaceNotUp, "eth1 ... is not
# up") while NCCL on those same nodes logged "Using network Libfabric" 208 times with via NET/Libfabric/1/GDRDMA and
# no Socket line at all, and a cross-node job ran. An EFA-only interface takes no IP address by design (EKS's EFA
# page), so the agent calls it down and RDMA works over it anyway. A deploy gate on this condition was written and
# removed the same day: it would have refused every multi-node GPU deploy on such a cluster.
#
# What does distinguish a dead fabric from this: NCCL's own "Using network" line (Libfabric, or Socket when it fell
# back), which gpubox logs shows.
NODE_CONDITIONS = (
    "NetworkingReady",
    "AcceleratedHardwareReady",
    "KernelReady",
    "ContainerRuntimeReady",
    "StorageReady",
)


def unhealthy_node(nodes: list[dict], on: set[str]) -> str:
    """The first unhealthy condition of the nodes in `on`, as "NetworkingReady is False (InterfaceNotUp)" (pure), or
    "". Node names are instance IDs, never account information, but the condition alone is what a person acts on."""
    for node in nodes:
        if (node.get("metadata") or {}).get("name") not in on:
            continue
        for c in (node.get("status") or {}).get("conditions") or []:
            if c.get("type") in NODE_CONDITIONS and str(c.get("status")) == "False":
                return f"{c['type']} is False ({c.get('reason') or 'no reason'})"
    return ""


def with_node_health(err: GpuboxError, pods: list[dict], nodes: list[dict], context: str = "") -> GpuboxError:
    """`err` with what the ranks' nodes say about themselves, as context and not as a verdict (NODE_CONDITIONS says
    why: a healthy EFA node reports InterfaceNotUp, because an EFA-only interface takes no IP by design). So the
    words are "says", the condition is offered as something to weigh, and the fix points at the one signal that
    does tell a dead fabric from a working one: NCCL's own network line.

    The read is spelled out with both flags, because gpubox keeps its own kubeconfig and never writes ~/.kube/config:
    KUBECONFIG alone left a person's kubectl pointing at localhost:8080 (2026-11-17)."""
    on = {(p.get("spec") or {}).get("nodeName") for p in pods if (p.get("spec") or {}).get("nodeName")}
    bad = unhealthy_node(nodes, {n for n in on if n})
    if not bad:
        return err
    ctx = f" --context {shown_context(context)}" if context else ""
    dep = next((p["metadata"]["name"].rsplit("-", 1)[0] for p in pods if (p.get("metadata") or {}).get("name")), "")
    err.cause = f"{err.cause}; its node says {bad}"
    err.fix = (
        f"{err.fix}. That condition may be a red herring: AWS reports InterfaceNotUp for an EFA interface that holds "
        f"no IP address, which is how EFA-only interfaces are meant to run. What tells you the fabric really failed "
        f"is NCCL's own line in `gpubox logs{f' -d {dep}' if dep else ''}`: `Using network Libfabric` means EFA "
        f"carried the traffic, `Using network Socket` means it fell back. `kubectl --kubeconfig "
        f"{state.kubeconfig_path()}{ctx} get nodes -o wide` shows the nodes"
    )
    return err


def ready(d: dict | None) -> bool:
    """Whether the StatefulSet runs all its replicas ready, on the generation it last saw (pure)."""
    st = (d or {}).get("status") or {}
    meta = (d or {}).get("metadata") or {}
    want = int(((d or {}).get("spec") or {}).get("replicas") or 0)
    return (
        bool(d)
        and not stale(d)
        and st.get("observedGeneration") == meta.get("generation")
        and st.get("readyReplicas", 0) >= max(want, 1)
    )


def network(kube: Kube, plan: dict) -> PhaseDetail:
    """Above one node, after the smoke: NCCL's network in EVERY pod's log (nccl_network), not only each copy's rank 0.

    Rank 0's log says that rank 0 joined on EFA and nothing about the others. The 2026-11-18 deadlock was exactly
    that shape -- rank 0 spinning, rank 1 never in the job -- and a rank-0-only check called it "ready, network=efa".
    A rank whose log has no NCCL network line never formed the communicator, which this now refuses by name. TCP
    fails the deploy, as a job over it is slower than on one node (measured); one node has no NCCL between nodes."""
    sts = deployed_sts(kube, plan)
    if render.nodes_of(sts) == 1:
        return {}
    for pod in ranks(plan["deployment"], sts):
        log = kube.run("logs", "--container=sglang", "--", pod.removeprefix("pod/"), timeout=120)
        if (net := nccl_network(log.decode("utf-8", "replace"))) != "efa":
            raise efa_not_used(net, pod)
    return {"network": "efa"}


def efa_not_used(net: str | None, pod: str = "") -> GpuboxError:
    where = f" in {pod.removeprefix('pod/')}" if pod else ""
    took = {
        "socket": "took TCP sockets, not EFA",
        None: "logged no network at all, so that rank never joined the job's communicator",
    }.get(net, f"took {net}, not EFA")
    return GpuboxError(
        "health",
        "efa-not-used",
        f"NCCL{where} {took}, so a job would run slower than on one node (or not run at all)",
        "check that the nodes have EFA (kubectl get nodes shows vpc.amazonaws.com/efa allocatable) and the "
        "cluster lets pods ask it (on Auto Mode a pod that asks gets it); then deploy again, or remove nodes "
        "from [eks] and deploy one node",
    )


def prove(kube: Kube, plan: dict) -> None:
    """Ruling 10's proof before the smoke: the live StatefulSet carries the plan's spec hash, and the code ConfigMap
    its bundle."""
    dep = plan["deployment"]
    pin(plan["context"], plan)
    d = kube.get(KIND, render.rayservice_name(dep))
    cm = kube.get("configmap", render.code_name(dep))
    want = {r["kind"]: r["request"] for r in plan["requests"] if r["api"] == "kubectl:apply"}
    why = (
        "the StatefulSet's gpubox/spec-sha256 isn't the plan's"
        if K8sObject(d).spec_sha != K8sObject(want[KIND]).spec_sha
        else "the code ConfigMap's gpubox/bundle isn't the plan's"
        if K8sObject(cm).annotation("gpubox/bundle") != K8sObject(want["configmap"]).annotation("gpubox/bundle")
        else None
    )
    if why:
        raise GpuboxError(
            "preflight", "not-the-plan", f"what serves isn't the approved {plan['command']}: {why}", "plan again"
        )


def heads(dep: str, sts: dict | None) -> list[str]:
    """Each copy's rank 0, in copy order, as kubectl port-forward names it (pure): pod k x nodes is copy k's."""
    n = render.nodes_of(sts or {})
    return [render.sglang_target(dep, k * n) for k in range(render.nodes_of(sts or {}, render.COPIES))]


def ranks(dep: str, sts: dict | None) -> list[str]:
    """EVERY pod, copy by copy and rank by rank (pure): copy k's rank r is pod k x nodes + r. The health checks that
    only read a head (`network`) miss a rank that never joined, which is what a one-sided deadlock looks like."""
    n = render.nodes_of(sts or {})
    copies = render.nodes_of(sts or {}, render.COPIES)
    return [render.sglang_target(dep, k * n + r) for k in range(copies) for r in range(n)]


BUSY = {429, 503}  # the copy is full, or still loading: a new job tries the next


def tries(doc: object, heads: list[str], ask: Callable[[str, dict], int]) -> list[tuple[str, dict]]:
    """Where one adapter call goes, in order, with the fields added to its body (pure but for `ask`: one call to a
    copy, its HTTP status). A submit tries each copy with a free replica first (`queue: false`, which the adapter
    checks under its submit lock, so two callers never both take one), then each that can queue it; the caller takes
    the next on BUSY. A job's other calls go to the copy whose status knows the job (200; else the first not 404:
    a copy that can't answer); the rest to copy 0."""
    if len(heads) < 2 or not isinstance(doc, dict):
        return [(heads[0], {})]
    if doc.get("op") == "submit":
        return [(h, {"queue": False}) for h in heads] + [(h, {}) for h in heads]
    if "id" in doc:
        said = {h: ask(h, {"op": "status", "id": doc["id"]}) for h in heads}
        held = next((h for h, s in said.items() if s == 200), None) or next(
            (h for h, s in said.items() if s != 404), heads[0]
        )
        return [(held, {})]
    return [(heads[0], {})]


def deployed_sts(kube: Kube, plan: dict) -> dict:
    """The StatefulSet this command works on: the plan's own request when it has one, else the deployed one, read
    from the cluster.

    A start of a deployment that is already running applies nothing, so `lifecycle_plan` gives it no request, and a
    start still smokes on purpose (_scale) -- so looking the request up in an empty list raised StopIteration, an
    internal error in a person's hands (traceback c0d3d96330f4, 2026-11-17, a nodes = 2 start). The cluster is the
    right fallback: the pods are a property of what is deployed, which is what `gpubox invoke` reads too
    (invoke.eks.ready)."""
    if (req := next((r for r in plan.get("requests") or [] if r.get("kind") == KIND), None)) is not None:
        return req["request"]
    dep = plan["deployment"]
    if (live := kube.get(KIND, render.rayservice_name(dep))) is None:
        raise GpuboxError(
            "preflight",
            "not-deployed",
            f"{render.rayservice_name(dep)} isn't in {kube.namespace}, though gpubox made it",
            f"gpubox down -d {dep}, then deploy it again",
        )
    return live


def smoke_heads(kube: Kube, plan: dict) -> list[str]:
    """Each copy's adapter address for the smoke (deployed_sts says which StatefulSet)."""
    return heads(plan["deployment"], deployed_sts(kube, plan))


def smoke(kube: Kube, plan: dict, *, deadline_s: float = rayservice.SMOKE_S) -> PhaseDetail:
    """The plan's smoke (the app's [invoke] example, a ping job) POSTed to each copy's adapter /invocations through a
    port-forward, until it answers 2xx (rayservice.post_smoke's waits)."""
    req = smoke_of(plan)
    at = {**plan, "smoke": {**req, "custom_attributes": f"route={ROUTE}"}}
    out: PhaseDetail = {}
    for head in smoke_heads(kube, plan):
        with contextlib.ExitStack() as stack:

            def reopen(head: str = head) -> int:
                stack.close()
                return stack.enter_context(portforward.forward(kube, head))

            out = rayservice.post_smoke(reopen(), at, deadline_s=deadline_s, reopen=reopen)
    return out


def lifecycle_plan(st: LedgerState, last: dict, command: str) -> TargetPlan:
    """stop's and start's plan, from the ledger and plan.json alone (pure): the deployed StatefulSet request at 0
    replicas (stop) or its nodes (start), linted as the deploy's; none when it already is (already-stopped, or a start
    of a running one, whose smoke still runs)."""
    h = st.header or {}
    dep, ns = str(h.get("deployment")), str(h.get("namespace"))
    reqs = [dict(r) for r in last.get("requests") or [] if r.get("api") == "kubectl:apply"]
    if not any(r["kind"] == KIND for r in reqs):
        raise GpuboxError("preflight", "not-deployed", f"{dep}'s last plan applied no StatefulSet", "run gpubox deploy")
    stopped = (state.get_deployment(dep) or {}).get("state") == "stopped"
    d = EksPlan({"requests": reqs}).request(Kind.STATEFULSET)
    d.update(request=render.scaled_to(d["request"], 0 if command == "stop" else None), live=None, action="update")
    for r in reqs:
        if r["kind"] != KIND:
            r["action"] = "none"
    running = render.nodes_of(d["request"]) * render.nodes_of(d["request"], render.COPIES)
    at = 0 if command == "stop" else running
    pool = efa_pool.lifecycle_request(last.get("requests") or [], at)
    made = _pooled(d["request"])  # a gpubox-made cluster's render: its pool and its priority class
    render.lint(
        [r["request"] for r in reqs],
        dep,
        ns,
        None if made else _priority(d["request"]),
        render.s3_where(str(h.get("cluster_arn"))),
        gpubox_cluster=made,
        top="StatefulSet",
    )
    act = (command == "stop") != stopped
    return TargetPlan(
        target_fields={k: h[k] for k in HEADER_TARGET_FIELDS[TargetName.EKS]},
        requests=[d, *pool] if act else [],
        instance_type=None,
        price_per_hour="unknown",
        idle_tail="unknown",
        warnings=(
            [STOP if command == "stop" else START, *efa_pool.lifecycle_note(last.get("requests") or [], at)]
            if act
            else []
        ),
        wake=last.get("wake"),
        smoke=last.get("smoke"),
        contract=last.get("contract"),
    )


STOP = {
    "code": "eks-stop",
    "message": "the SGLang pods stop (replicas 0), and their nodes go when Karpenter frees them",
}
START = {
    "code": "eks-start",
    "message": "the SGLang pods start again (nodes x copies) on new nodes: a node start, the weights copy and "
    "SGLang's load",
}


def _pod(d: dict) -> dict:
    return d["spec"]["template"]["spec"]


def _pooled(d: dict) -> bool:
    """Whether the StatefulSet's pod selects one of gpubox's own node groups: the GPU Karpenter pool on one node, or
    above one node this deployment's EFA node group (efa_pool). Only a gpubox-made cluster's render does either."""
    selector = _pod(d).get("nodeSelector") or {}
    return selector.get(render.NODEPOOL) in {render.POOL, render.GPU_MIXED} or efa.POOL_LABEL in selector


def _priority(d: dict) -> str | None:
    return _pod(d).get("priorityClassName")


@dataclasses.dataclass(frozen=True)
class SglangWorkload:
    """SGLang's StatefulSet (EKS step 1): its deploy steps under workload.DeployFlow (events.FLOWS["eks-deploy"]'s
    phases that apply: the adapter's ConfigMap, apply-check, S3 mode's staging, the apply in KINDS order under the
    ledger then plan.json, the pods' waits (come_up, skipped when nothing changed and it is ready), the proof and the
    smoke, then `ready`, which releases S3 mode's earlier copies), and its stop and start (scale). A changed spec
    deletes the old pods (OnDelete), so all ranks restart on it together. Above one node the smoke's phase also checks
    NCCL took EFA (network). A failure once the StatefulSet exists names what bills."""

    plan: dict

    @property
    def stages(self) -> bool:
        return True  # S3 mode's staging, every deploy

    def check(self, flow: DeployFlow, live: dict) -> bool:
        return check(flow.kube, self.plan, flow.requests, live, flow.ledger.replay())

    def apply(self, flow: DeployFlow, live: dict, changed: bool, out: PhaseDetail) -> None:
        plan, dep, kube, reqs = self.plan, flow.dep, flow.kube, flow.requests
        old = live[KIND, render.rayservice_name(dep)]
        if old is not None or changed:
            flow.phases.on_failure = still_runs(dep)
        rayservice.apply_objects(kube, flow.ledger, plan, reqs, live, changed, flow.phases)
        if old is not None and (
            K8sObject(old).spec_sha
            != K8sObject(EksPlan({"requests": reqs}).request(Kind.STATEFULSET)["request"]).spec_sha
            or stale(old)
        ):
            # the StatefulSet's own pods only (its pod-name label), never another kind's
            sel = f"gpubox/deployment={dep},statefulset.kubernetes.io/pod-name"
            kube.run("delete", "pods", f"--selector={sel}", "--wait=false")
        for r in plan["requests"]:
            if r["api"] == "kubectl:delete":  # nodes 2 -> 1: the headless Service
                teardown.delete(kube, flow.ledger, plan, r, teardown.DEADLINE_S)
        flow.landed(out, changed)

    def come_up(self, flow: DeployFlow, live: dict, changed: bool) -> None:
        if changed or not ready(flow.kube.get(KIND, render.rayservice_name(flow.dep))):
            come_up(flow.kube, self.plan, flow.phases.run, schedule_s=flow.schedule_s)

    def prove(self, flow: DeployFlow) -> None:
        prove(flow.kube, self.plan)

    def smoke(self, flow: DeployFlow) -> PhaseDetail:
        return {**smoke(flow.kube, self.plan), **network(flow.kube, self.plan)}

    def ready(self, flow: DeployFlow) -> None:
        """The pods' ready replicas were come_up's: nothing more to wait for."""

    def stop(self, emit: Emitter, connect: Callable[[], Kube]) -> dict:
        return self._scale(emit, kube=connect())

    def start(self, emit: Emitter, connect: Callable[[], Kube]) -> dict:
        return self._scale(emit, kube=connect())

    @staticmethod
    def plan_lifecycle(planner: DeployedPlans, st: LedgerState, command: Command) -> TargetPlan:
        return lifecycle_plan(st, state.last_plan(planner.dep) or {}, command)

    def _scale(self, emit: Emitter, *, kube: Kube) -> dict:
        """The approved stop or start: the ledger's `plan` record, then the StatefulSet applied at its replicas; a
        stop waits until its pods are gone, a start for the pods' waits and the smoke. A plan with no request (already
        stopped, or a start of a running deployment) applies nothing; a start still smokes."""
        plan = self.plan
        dep, command = plan["deployment"], plan["command"]
        ledger, phases, t0 = Ledger(state.ledger_path(dep)), Phases(emit), time.monotonic()
        workload.record(ledger, plan)
        reqs = plan["requests"]
        try:
            with phases.run(command) as out:
                pin(plan["context"], plan)
                if reqs:
                    kube.apply([reqs[0]["request"]])
                if reqs and command == "stop":
                    _, ok = rayservice.poll(lambda: pods(kube, dep), lambda p: not p, time.monotonic() + GONE_S)
                    if not ok:
                        raise GpuboxError(
                            "teardown",
                            "leftovers",
                            f"an SGLang pod is still there {GONE_S} s after the stop",
                            "stop again",
                        )
                if reqs and efa_pool.planned(plan):  # its own node group: 0 on a stop, its nodes on a start
                    efa_pool.EfaPools(plan, ledger).scale()
                if reqs and command == "start":
                    state.update_deployment(dep, state="creating")
                    come_up(kube, plan, lambda _phase: contextlib.nullcontext())
                out.update(seconds=round(time.monotonic() - t0, 1))
            if command == "start":
                with phases.run("smoke") as out:
                    out.update(smoke(kube, plan))
                    if reqs:  # pods started again: NCCL chose its network again
                        out.update(network(kube, plan))
        except BaseException:
            if command == "start":
                state.update_deployment(dep, state="failed")
            raise
        state.update_deployment(dep, state="stopped" if command == "stop" else "serving")
        out = {"command": command, "deployment": dep, "target": TargetName.EKS, "idle": plan.get("idle")}
        return {**out, "deleted": len(reqs), "engine": "sglang"} if command == "stop" else out  # the CLI's stop line


def status_of(kube: Kube, dep: str) -> tuple[str, dict | None, list[dict]]:
    """The live state of an SGLang deployment (status.status's reads): not-deployed, failed (pod_failure's), serving
    (its replicas ready), else creating; with the StatefulSet and its pods."""
    d = kube.get(KIND, render.rayservice_name(dep))
    found = pods(kube, dep)
    if d is None:
        return "not-deployed", None, found
    if rayservice.pod_failure(found) or restarted(found, render.nodes_of(d)):
        return "failed", d, found
    return ("serving" if ready(d) else "creating"), d, found


def workers(d: dict | None) -> tuple[int, int] | None:
    """(desired, ready) copies of the StatefulSet, as status.counts gives a RayCluster's replicas (pure). shortcut:
    ready is the ready pods over nodes, so above one node 2 half-ready copies count as 1; read the pods if it misleads."""
    if d is None:
        return None
    n = render.nodes_of(d)
    return int((d.get("spec") or {}).get("replicas") or 0) // n, int(
        (d.get("status") or {}).get("readyReplicas") or 0
    ) // n


def serves_jobs(dep: str) -> bool:
    """Whether the deployment's last plan serves SGLang on Ray Serve (research 2026-11-13): its submit is held open."""
    rs = EksPlan(state.last_plan(dep) or {"requests": []}).find(Kind.RAYSERVICE)
    return rs is not None and RayServiceView(rs["request"]).jobs


def job_sender(forwards: portforward.Forwards, dep: str, *, held: bool = False) -> Callable[[dict], dict]:
    """gpubox invoke --job's one call: a job op POSTed through `forwards` (invoke.eks.read_call: to the copy tries
    chooses, or the Serve Service), its JSON answer (an error status as the invoke error the body says). `held`: a
    submit waits out its whole job (gpubox invoke --job's longest wait)."""
    from gpubox.invoke.eks import READ_S, read_call
    from gpubox.invoke.errors import classify
    from gpubox.invoke.sagemaker import JOB_DEADLINE_S

    def send(op: dict) -> dict:
        read_s = JOB_DEADLINE_S if held and op.get("op") == "submit" else READ_S
        body, headers = json.dumps(op).encode(), {"Content-Type": "application/json"}
        r = read_call(forwards, dep, ROUTE, body, headers, read_s=read_s)
        if not 200 <= r.status < 300:
            raise classify(r.status, "ModelError", r.body.decode(errors="replace"), engine="sglang")
        doc = json.loads(r.body)
        if isinstance(doc, dict) and type(said := doc.pop("http_status", None)) is int:  # a held call's own status
            raise classify(said, "ModelError", json.dumps(doc), engine="sglang")
        return doc

    return send

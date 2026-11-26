"""The EKS deploy plan (M4 plan Tasks 4 to 7), read-only (rulings 6, 7, 8, 12, 14, 24 and 25): the context's
cluster entry, the ledger's identity, prepare's selection and bundle, preflight's refusals, the render and its
linter, preflight's cluster reads, and the live objects, as one request per manifest."""

from __future__ import annotations

import dataclasses
import json
import re
from typing import TYPE_CHECKING

from gpubox import config, engines, instances, state
from gpubox.contracts import catalog, engine_args, sizing
from gpubox.engines import images
from gpubox.engines.planners import FIT_CODES, engine_render
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ledger import Ledger
from gpubox.ship import bundle as bundles
from gpubox.targets import aws_session
from gpubox.targets.base import PlanContext, TargetPlan
from gpubox.targets.cluster import spec as cluster_spec
from gpubox.targets.eks import hardware, hyperpod, namespace, pod_role, preflight, rayservice, render, sglang
from gpubox.targets.eks.card import (
    GCS_OFF,
    IDLE,
    IN_PLACE,
    LOG_ENV,
    SHOWN_PATHS,
    UNCHANGED,
    card,
    efa_line,
    fill_lines,
    for_copy,
    head_small,
    idle_tail,
    ingress_note,
    logs_to_stderr,
    new_cluster,
    spot_note,
    tracing_note,
    weights_moved,
)
from gpubox.targets.eks.kube import K8sObject, Kube, check_context, cluster_of, region_of, shown_context
from gpubox.targets.eks.plan.lifecycle import foreign_edit, unrecorded
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.rayservice import identity
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.ship import BOOTSTRAP_EKS, PodIdentity, ShipMode, s3_of, s3_releases, ship_of, staged_before
from gpubox.targets.prepare import prepare
from gpubox.targets.sagemaker import aws as sm_aws, render as sm_render
from gpubox.targets.sagemaker.models import partition_too_small

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from gpubox.config import AppConfig, EksConfig
    from gpubox.engines.planners import EngineRender
    from gpubox.instances import Instance
    from gpubox.ship.bundle import Bundle
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.train import RunSource


INSTALLS_FIX = (
    "M4a serves apps with no extra packages on EKS; remove the install keys from config.yaml, or deploy on SageMaker"
)


STALE_FIX = "re-init into a new directory and move app/deployment.py over, or gpubox down then deploy"


STAMP_FILE = "gpubox_serve/stamp.py"  # the runtime's bundle check (ruling 30): a copy from before M4b has none


# A take-back that reverts a path in rayClusterConfig makes KubeRay build a cluster, unless its hash mutes that path
# (ruling 31: util.go:645-668, v1.7.1): the workers' replicas, bounds and WorkersToDelete, any template's tolerations
# and scheduling gates
NEW_CLUSTER_PATH = re.compile(
    r"spec\.rayClusterConfig(?!\.workerGroupSpecs\[\d+\]\.(replicas|minReplicas|maxReplicas|"
    r"scaleStrategy)\b|\.(headGroupSpec|workerGroupSpecs\[\d+\])\.template\.spec\."
    r"(tolerations|schedulingGates)\b)"
)


def requests_for(
    manifests: list[dict],
    live: dict | None,
    code: dict | None,
    *,
    bundle: Bundle | None,
    selected: Sequence[tuple[str, int]] = (),
    reverted: list[str] | None = None,
    deployed: Mapping[str, str] | None = None,
    service_account: dict | None = None,
    extras: Sequence[sm_render.Extra] = (),
) -> list[dict]:
    """One request per manifest (pure; ruling 12), then ruling 24's view-only bundle and weights records, which apply
    and down skip by their `api`. The code ConfigMap: a create with none live, an update when its bundle differs,
    else none. The RayService (M4b rulings 30, 31 and 38), with the flow its apply runs: a create with none live
    (eks-deploy); none with the render's spec hash and the ConfigMap unchanged, unless someone changed it outside
    gpubox (`reverted`: the spec paths its forced take-back reverts); else an update on the same cluster, in place
    (eks-code-redeploy), else KubeRay's NewCluster (eks-deploy). The same cluster is the render's cluster hash, or for
    a take-back no reverted path KubeRay hashes (NEW_CLUSTER_PATH). An in-place update whose ConfigMap changes is refused
    eks-runtime-stale when this bundle's app/gpubox_serve/, or the deployed one's (`deployed`: plan.json's bundle
    record's FileSha256), is a copy from before M4b (no STAMP_FILE): its replicas would load the old files. The live
    RayService is hashed by its uid, generation and annotation, never its resourceVersion (KubeRay's status writes
    bump that). An LLM's (ruling 35: the RayService alone, `bundle` None) has no ConfigMap or bundle record. S3 mode's
    ServiceAccount comes first: a create with none live (`service_account`), none at the same spec hash, else an
    update; it doesn't change the RayService's flow."""
    by = {m["kind"]: m for m in manifests}
    sa = by.get("ServiceAccount")
    sa_action = (
        "create"
        if service_account is None
        else "none"
        if K8sObject(service_account).annotations.get("gpubox/spec-sha256")
        == K8sObject(sa).annotations.get("gpubox/spec-sha256")
        else "update"
    )
    cm, rs = by.get("ConfigMap"), by["RayService"]  # an LLM has no ConfigMap (ruling 35)
    meta, ident = rs["metadata"], identity(live)
    cm_action = (
        "none"
        if cm is None
        or (
            code is not None
            and K8sObject(code).annotations.get("gpubox/bundle") == K8sObject(cm).annotations["gpubox/bundle"]
        )
        else "create"
        if code is None
        else "update"
    )
    new_cluster = (
        any(NEW_CLUSTER_PATH.match(p) for p in reverted)
        if reverted is not None
        else K8sObject(live).annotations.get(render.CLUSTER) != meta["annotations"][render.CLUSTER]
    )
    if ident is None:
        action, flow = "create", "eks-deploy"
    elif reverted is None and ident["spec_sha256"] == meta["annotations"]["gpubox/spec-sha256"] and cm_action == "none":
        action, flow = "none", "eks-deploy"
    elif new_cluster:
        action, flow = "update", "eks-deploy"
    else:
        action, flow = "update", "eks-code-redeploy"
        for whose, files in (("this", dict(bundle.file_sha256) if bundle else {}), ("the deployed", deployed or {})):
            if cm_action != "none" and STAMP_FILE not in files:
                raise GpuboxError(
                    "preflight",
                    "eks-runtime-stale",
                    f"{whose} bundle's app/gpubox_serve/ is a copy from "
                    "before M4b, with no bundle check, and an in-place redeploy needs it, so that no "
                    "replica loads the old files",
                    STALE_FIX,
                )
    reqs = [
        *(
            [
                {
                    "kind": "serviceaccount",
                    "name": sa["metadata"]["name"],
                    "action": sa_action,
                    "api": "kubectl:apply",
                    "request": sa,
                }
            ]
            if sa
            else []
        ),
        *(
            [
                {
                    "kind": "configmap",
                    "name": cm["metadata"]["name"],
                    "action": cm_action,
                    "api": "kubectl:apply",
                    "request": cm,
                }
            ]
            if cm
            else []
        ),
        {
            "kind": "rayservice",
            "name": meta["name"],
            "action": action,
            "api": "kubectl:apply",
            "request": rs,
            "live": ident,
            "flow": flow,
        },
        *(
            [
                {
                    "kind": "bundle",
                    "name": cm["metadata"]["name"],
                    "action": "none",
                    "api": "none",
                    "request": {
                        "Sha256": bundle.sha256,
                        "Files": list(bundle.files),
                        "FileSha256": dict(bundle.file_sha256),
                    },
                }
            ]
            if cm and bundle
            else []
        ),
    ]
    if selected:  # the files the worker's init container fetches (render._fetcher), shown on the card
        reqs.append(
            {
                "kind": "weights",
                "name": meta["name"],
                "action": "none",
                "api": "none",
                "request": {"Files": [f for f, _ in selected], "Sizes": dict(selected)},
            }
        )
    reqs += [
        {
            "kind": "weights",
            "name": meta["name"],
            "action": "none",
            "api": "none",
            "request": {"Files": [f for f, _ in e.files], "Sizes": dict(e.files), "Name": e.name},
        }
        for e in extras
    ]
    return reqs


def overwritten(live: dict, paths: list[str]) -> dict:
    """Ruling 38's take-back, on the deploy card (pure): the spec paths the forced apply reverts (at most SHOWN_PATHS,
    then how many more), and that the fields gpubox doesn't render stay as the outside edit left them."""
    shown = (
        ", ".join([*paths[:SHOWN_PATHS], *([f"+{len(paths) - SHOWN_PATHS} more"] if len(paths) > SHOWN_PATHS else [])])
        or "nothing gpubox renders"
    )
    return {
        "code": "foreign-edit",
        "message": f"someone changed {live['metadata']['name']} outside gpubox; this "
        f"deploy overwrites: {shown}; the fields gpubox doesn't render stay as that edit left them",
    }


def changes(
    reqs: list[dict], live: dict | None, *, reverted: list[str] | None, quotas: list[dict], ns: str
) -> list[dict]:
    """What a deploy over a live RayService does, on its card (pure; M4b rulings 30, 31 and 38): nothing, in place,
    or KubeRay's second cluster, which a namespace ResourceQuota without room for it refuses at plan (quota-too-small);
    the take-back's reverted paths (`reverted`, overwritten); and an idle this deploy changes back to gpubox.toml's
    (a gpubox idle since set the other one)."""
    rs = EksPlan({"requests": reqs}).request(Kind.RAYSERVICE)
    if live is None:
        return []
    if rs["action"] == "none":
        return [for_copy(UNCHANGED, rs["request"])]
    was, now = RayServiceView(live).idle, RayServiceView(rs["request"]).idle
    out = (
        [
            {
                "code": "eks-idle-change",
                "message": f"this deploy turns idle {now}, as gpubox.toml says; the deployment "
                f"runs with idle {was} now (a gpubox idle {was} set it): set idle in gpubox.toml to keep it",
            }
        ]
        if ({was, now} <= set(IDLE) and was != now)
        else []
    )
    out += [overwritten(live, reverted)] if reverted is not None else []
    if rs["flow"] == "eks-code-redeploy":
        return [*out, for_copy(IN_PLACE, rs["request"])]
    if short := preflight.headroom(quotas, preflight.need(rs["request"])):
        dep = rs["request"]["metadata"]["labels"]["gpubox/deployment"]
        raise GpuboxError(
            "preflight",
            "quota-too-small",
            f"a ResourceQuota in {ns} leaves too little {short} for KubeRay's second RayCluster beside the running one",
            f"gpubox down -d {dep}, then deploy: an outage",
        )
    cluster = rs["request"]["spec"]["rayClusterConfig"]
    worker, head = (
        g["template"]["spec"]["containers"][0] for g in (cluster["workerGroupSpecs"][0], cluster["headGroupSpec"])
    )
    return [*out, new_cluster(worker["resources"], head["resources"]), *([] if logs_to_stderr(live) else [LOG_ENV])]


SELECTOR_LABELS = f"{hardware.INSTANCE_LABEL}, or {' or '.join(hardware.GPU_LABELS)}"


def gpu_worker(
    cfg: AppConfig, p: DeployPrepared, image: str = "the Ray CUDA image"
) -> tuple[Instance | None, int, list[dict]]:
    """Ruling 34's worker hardware (pure): (the node's catalog row, its whole GPUs (0: a CPU worker), the card lines).
    The worker runs on GPU when the selection's accelerator is GPU, `gpus` is set, or [eks] node_selector names a GPU
    type (hardware.row_for); `gpus = "all"` is the row's count, else `gpus`, else 1. Refused: a selector arch other
    than amd64, a GPU worker on a CPU row or with more GPUs than it has, "all" without a row, and weights that don't
    fit the GPUs' memory by instances.FIT_HEADROOM. `image`: what the card says the head's node pulls."""
    eks = cfg.eks
    if eks is None:
        raise ValueError("an EKS plan needs gpubox.toml's [eks]")
    if (arch := eks.node_selector.get("kubernetes.io/arch", "amd64")) != "amd64":
        raise GpuboxError(
            "preflight",
            "arch-not-amd64",
            f"[eks] node_selector selects kubernetes.io/arch: {shown(arch)}",
            # the reason, so nobody spends a day looking for an arm64 image: checked 2026-11-18, AWS's ray DLC
            # repository has 592 tags and no arm64 one, and upstream Ray's arm64 image is Ray's bare base, without
            # the serving libraries a template imports or the aws and hf CLIs a copy runs
            "remove it: gpubox's pinned Ray images are amd64 only, because AWS publishes no arm64 Ray image, "
            "so every pod selects amd64. The node pools accept both architectures, the images do not",
        )
    row = hardware.row_for(eks.node_selector)
    # The catalog is SageMaker's hosting types, not every EC2 type, so an unknown one warns rather than refuses
    unknown = (
        [
            {
                "code": "instance-type-unknown",
                "message": f"[eks] node_selector names {hardware.INSTANCE_LABEL} "
                f"{shown(eks.node_selector[hardware.INSTANCE_LABEL])}, which gpubox's catalog doesn't have, so it can't "
                "tell whether that is a GPU type: the worker asks a GPU only when the model needs one or gpus is set",
            }
        ]
        if hardware.INSTANCE_LABEL in eks.node_selector and row is None
        else []
    )
    part = eks.partition
    if not (p.sel.accelerator == "gpu" or cfg.gpus is not None or (row is not None and row.gpu) or part):
        if mine := next((t for t in eks.tolerations if render.tolerates_gpu(t)), None):
            raise GpuboxError(
                "preflight",
                "cpu-tolerates-gpu",
                f"[eks] tolerations holds {shown(str(mine))}, which "
                f"tolerates the {render.GPU} taint, and this worker runs on CPU",
                "remove it, or narrow "
                f"it to your pool's own taint key: a CPU worker that tolerates {render.GPU} can land on, "
                "and hold, a GPU node",
            )
        return None, 0, unknown
    if row is not None and not row.gpu:
        raise GpuboxError(
            "preflight",
            "gpus-on-cpu",
            f"the worker needs a GPU, and [eks] node_selector names {row.type.removeprefix('ml.')}, a CPU type",
            "select a GPU type or GPU name in [eks] node_selector",
        )
    if cfg.gpus == "all" and row is None:
        raise GpuboxError(
            "preflight",
            "gpu-unknown",
            'gpus = "all", and [eks] node_selector names no node type or '
            "GPU gpubox knows, so it can't tell how many GPUs that is",
            f"set gpus to a number, or name the node in [eks] node_selector ({SELECTOR_LABELS}; "
            "gpubox init --on eks --instance-type <EC2 type> writes it)",
        )
    check_partition(cfg, row)
    gpus = int(row.gpu["count"]) if cfg.gpus == "all" and row and row.gpu else int(cfg.gpus or 1)
    res = render.worker_resources(row, gpus, part=part)["requests"]
    accel = render.slice_resource(part) if part else render.GPU
    lines = [
        {
            "code": "eks-gpu",
            "message": f"the worker asks {gpus} {accel} ({res['cpu']} CPU, {res['memory']}) "
            "on a GPU node pool's node: it tolerates nvidia.com/gpu:NoSchedule and [eks] tolerations, and selects "
            "amd64 and [eks] node_selector; Karpenter picks the node, not gpubox; price unknown (the cluster's); "
            f"the head's CPU node pulls {image} too, which costs minutes on each cold start",
        }
    ]
    if row is None or not row.gpu:
        return (
            None,
            gpus,
            [
                *lines,
                *unknown,
                {
                    "code": "gpu-fit-unchecked",
                    "message": "[eks] node_selector names no node type "
                    f"or GPU gpubox knows ({SELECTOR_LABELS}), so gpubox can't check that the model "
                    f"fits; the worker asks {gpus} GPU, {res['cpu']} CPU and {res['memory']}",
                },
            ],
        )
    if gpus > row.gpu["count"]:
        raise GpuboxError(
            "preflight",
            "too-many-gpus",
            f"gpus = {gpus}, and {row.type.removeprefix('ml.')} has {row.gpu['count']} GPUs",
            "lower gpus, or select a bigger type in [eks] node_selector",
        )
    if part:  # instances.fit's need, against the slice's memory
        if p.size and (need := instances.fit(p.size, row.type)["need_gb"]) > instances.partition_gb(part):
            raise partition_too_small(part, cfg.model, f"it needs about {need:g} GB")
        return row, gpus, lines
    if p.size and not (fit := instances.fit(p.size, row.type, gpus=gpus))["ok"]:
        raise GpuboxError(
            "preflight",
            "gpu-too-small",
            f"the model needs {fit['need_gb']} GB and {gpus} "
            f"{row.gpu['model']} hold {fit['have_gb']} GB ({fit['against']})",
            "select a bigger GPU in [eks] node_selector, or raise the top-level gpus (it is not an [eks] key)",
        )
    return row, gpus, lines


def check_partition(cfg: AppConfig, row: Instance | None) -> None:
    """[eks] partition's refusals that need no cluster (pure): one slice a worker (partition-tp), and a profile of the
    worker type's GPU (partition-not-supported, partition-unknown), or of some GPU gpubox knows when no type is named."""
    part = render.part_of(cfg)
    if not part:
        return
    if cfg.gpus not in (None, 1) or cfg.engine_args.get("enable_expert_parallel") is True:  # noqa: PLR6201  gpus is an int or "all"
        raise GpuboxError(
            "preflight",
            "partition-tp",
            f"[eks] partition {part} is a slice of one GPU, and gpus or expert parallel asks for more than one",
            "remove `gpus` and enable_expert_parallel, or remove [eks] partition",
        )
    if row is not None and row.gpu:
        known = instances.partitions_of(row.type, eks=True)
        if known is None:
            raise GpuboxError(
                "preflight",
                "partition-not-supported",
                f"{row.type.removeprefix('ml.')}'s {row.gpu['model']} has no MIG slices",
                "name an A100, H100, H200 or B200 type in [eks] node_selector, or remove [eks] partition",
            )
        profiles = list(known[1])
    else:
        profiles = sorted({s.removeprefix("nvidia.com/") for s in render.SLICES})
    if part not in profiles:
        raise GpuboxError(
            "preflight",
            "partition-unknown",
            f"[eks] partition {shown(part)} isn't a MIG profile of "
            f"{row.type.removeprefix('ml.') if row and row.gpu else 'any GPU gpubox knows'}",
            f"use one of {', '.join(profiles)}",
        )


def partition_offered(
    found: dict[str, dict[str, int]] | None, part: str, *, auto: bool, hyperpod: bool, dep: str
) -> dict[str, int] | None:
    """[eks] partition against preflight.slices' `found` (pure): the slices of `part` each instance type's usable
    nodes offer; None when the nodes can't be read. Refused partition-not-offered when no node offers one, naming what
    the nodes offer and who turns MIG on: `auto` a gpubox-made Auto Mode cluster, `hyperpod` a HyperPod one."""
    if found is None:
        return None
    if by_type := {t: n for t, n in found.get(render.slice_resource(part), {}).items() if n}:
        return by_type
    others = ", ".join(sorted(found)) or "no MIG slice at all"
    mig = f"all-{part.removeprefix('mig-')}"
    fix = (
        f"EKS Auto Mode can't run MIG: add a HyperPod group with it (gpubox cluster create -d <cluster> --hyperpod "
        f"TYPE:COUNT --mig {mig})"
        if auto and not hyperpod
        else f"your cluster admin sets the HyperPod instance group's label nvidia.com/mig.config = {mig} with HyperPod's "
        "GPU Operator (gpubox cluster create --hyperpod TYPE:COUNT --mig makes one)"
        if hyperpod
        else "your cluster admin turns MIG on (the NVIDIA GPU Operator, mixed strategy)"
    )
    raise GpuboxError(
        "preflight",
        "partition-not-offered",
        f"no schedulable node offers {render.slice_resource(part)} ([eks] partition); the nodes offer {others}",
        f"{fix}; or remove [eks] partition from {dep}'s gpubox.toml",
    )


def partition_line(part: str, row: Instance | None, offered: dict[str, int] | None) -> dict:
    """[eks] partition's card line (pure): the slice's compute and memory, from the worker type's GPU (else the first
    offering type's), and how many the schedulable nodes offer (`offered` None: unread)."""
    if row is None or not row.gpu:
        row = next((r for t in offered or {} if (r := hardware.row_for({hardware.INSTANCE_LABEL: t}))), None)
    units = instances.partitions_of(row.type, eks=True) if row and row.gpu else None
    share = f"{units[1][part][0]} of {units[0][0]} compute, " if units and part in units[1] else ""
    count = (
        f"{sum(offered.values())} on the cluster's schedulable nodes"
        if offered is not None
        else "gpubox couldn't read the nodes (get on nodes, cluster-wide), so it can't tell how many the cluster has"
    )
    return {
        "code": "eks-partition",
        "message": f"partition: {part} ({share}{instances.partition_gb(part):g} GB): "
        f"{count}; the node bills whole, and the slice's share of it is an estimate",
    }


GPU_UNKNOWN_LLM = (
    "vLLM sizes its KV cache from the GPU's memory; name the node type: gpubox init --on eks --instance-type "
    f"<EC2 type> (like p4d.24xlarge) writes it, or set [eks] node_selector's {hardware.INSTANCE_LABEL} or "
    f"{hardware.GPU_LABELS[0]}"
)


LLM_IMAGE_FIX = (
    f"the EKS LLM image runs vLLM {engines.VllmCaps.load(render.LLM_KEY).version}; deploy it on SageMaker (vLLM "
    f"{engines.VllmCaps.load().version})"
)


def typed(merged: dict[str, str]) -> dict:
    """engine_args.merge's strings as the values Ray Serve LLM hands vLLM (pure; ruling 35): each read back by
    json.loads ("true" is True, "8192" is 8192, a JSON table a dict), else kept as the string ("auto")."""
    out = {}
    for key, text in merged.items():
        try:
            out[key] = json.loads(text)
        except ValueError:
            out[key] = text
    return out


def llm_render(
    ctx: PlanContext,
    p: DeployPrepared,
    *,
    image: str,
    fetch: dict,
    s3: dict | None = None,
    hp: render.Placement | None = None,
) -> tuple[list[dict], list[dict]]:
    """Ruling 35's LLM (manifests, card lines): the catalog row of [eks] node_selector (gpu-unknown without one), the
    architecture in the EKS image's vLLM, then SageMaker's vLLM render on that row with the ray-llm image's own
    contract (engine_render: [engine_args] checked, sized, and VllmPlanner.layout's GPUs a copy, one copy a pod), its
    engine_kwargs typed, and the worker on the layout's GPUs (gpu_worker). `s3` and `hp`: render.manifests'."""
    cfg = ctx.app
    row = hardware.row_for(cfg.eks.node_selector if cfg.eks else {})
    if row is None or not row.gpu:
        raise GpuboxError(
            "preflight",
            "gpu-unknown",
            "[eks] node_selector names no GPU node type or GPU gpubox knows, so it can't size the LLM",
            GPU_UNKNOWN_LLM,
        )
    check_partition(cfg, row)
    caps, raw = engines.VllmCaps.load(render.LLM_KEY), dict(cfg.engine_args)
    archs = engine_args.overridden(p.files.config, raw).get("architectures")  # as vLLM loads it (hf_overrides)
    arch = archs[0] if isinstance(archs, list) and archs and isinstance(archs[0], str) else ""
    if caps.resolve(arch, "generate") not in caps.architectures_for(p.sel.task):
        raise GpuboxError(
            "preflight",
            "architecture-unsupported",
            f"the EKS LLM image's vLLM {caps.version} doesn't serve {shown(arch) or 'this model'} for {p.sel.task}",
            LLM_IMAGE_FIX,
        )
    meta = ctx.detection.meta if ctx.detection else None

    part = render.part_of(cfg)  # SageMaker's MIG sizing: the slice's memory, tensor parallel 1
    sized = dataclasses.replace(cfg, partition=part, instance_type=row.type) if part else cfg

    def on(nodes: int) -> EngineRender:
        return engine_render(
            p.sel,
            sized,
            p.files,
            instance=row.type,
            weights_bytes=p.size,
            accept_quality_risk=ctx.accept_quality_risk,
            params=dict(meta.dtypes) if meta else None,
            engine=images.engine(render.LLM_KEY),
            nodes=nodes,
        )

    pp, count, most = 1, int(row.gpu["count"]), config.bounds(cfg)[1]
    try:
        eng = on(1)
    except GpuboxError as e:  # human 2026-10-30: too large for one node, pipeline parallel over the fewest that hold it
        if e.code not in BIG or cfg.gpus not in {None, "all", count}:
            raise
        pp, eng = pipeline_nodes(on, e)
        node = row.type.removeprefix("ml.")
        if pp > render.PP_MAX or hp is not None:
            why = (
                f"gpubox spans at most {render.PP_MAX}"
                if hp is None
                else "gpubox spans nodes on plain EKS and Auto Mode only, not yet on HyperPod"
            )
            raise GpuboxError(
                e.cls, e.code, f"{e.cause}; one copy would span {pp} {node} nodes, and {why}", e.fix
            ) from None
        if most * pp > config.EKS_MAX_REPLICAS:
            raise GpuboxError(
                "preflight",
                "bad-config",
                f"[scale] max {most} copies of {pp} {node} nodes each is "
                f"{most * pp} workers, over the {config.EKS_MAX_REPLICAS} an EKS deploy runs",
                f"lower [scale] max to {config.EKS_MAX_REPLICAS // pp} or less",
            ) from None
    if eng.size is None or eng.layout is None:
        raise ValueError("a vLLM render on a GPU type has a size and a layout")
    tp = eng.layout.gpus
    # vllm_env wrote engine_args.merge's result as SM_VLLM_<KEY>: read back, not merged a second time
    merged = {k: v for k in engine_args.VLLM if (v := eng.env.get(f"SM_VLLM_{k.upper()}")) is not None}
    # the goal's vLLM performance mode, as on SageMaker: an EngineArgs field in vLLM 0.26, so Ray hands it the engine
    mode = {"performance_mode": m} if (m := eng.env.get("SM_VLLM_PERFORMANCE_MODE")) else {}
    kwargs = {
        **typed(merged),
        **mode,
        "gpu_memory_utilization": sizing.UTILIZATION,
        **({"tensor_parallel_size": tp} if tp > 1 else {}),
        **({"pipeline_parallel_size": pp} if pp > 1 else {}),
        **({"otlp_traces_endpoint": render.LLM_TRACES} if cfg.eks and cfg.eks.tracing else {}),
    }
    # past one node the sizing above checked the fit over every node's GPUs: gpu_worker's one-node fit check is off
    _row, gpus, lines = gpu_worker(
        dataclasses.replace(cfg, gpus=tp), p if pp == 1 else dataclasses.replace(p, size=0), "the Ray LLM image"
    )
    if pp > 1:
        lines.append(
            {
                "code": "eks-pipeline-parallel",
                "message": f"the model is too large for one "
                f"{row.type.removeprefix('ml.')} node: one copy spans {pp} of them (tensor parallel {tp} per "
                f"node, pipeline parallel {pp}), all billing together while it runs; a scale-out adds {pp} "
                f"nodes at once ([scale] max {most}: {most * pp} nodes at most); every node downloads "
                "the full weights at each start; the cluster needs that many nodes of the type (a capacity "
                "reservation, say)",
            }
        )
    m = render.llm_manifests(
        cfg,
        image=image,
        kwargs=kwargs,
        target=sizing.target(eng.size, tp),
        fetch=fetch,
        row=row,
        gpus=gpus,
        s3=s3,
        hp=hp,
    )
    return m, lines


BIG = frozenset({"model-too-large", "kv-too-small"})  # one node's GPUs don't hold the weights and a KV cache


def pipeline_nodes(on: Callable[[int], EngineRender], refused: GpuboxError) -> tuple[int, EngineRender]:
    """(the fewest nodes, 2 or more, whose GPUs hold the model and a usable KV cache, the render over them) by `on`'s
    sizing (pure), searched past render.PP_MAX to config.EKS_MAX_REPLICAS so a refusal names the count; `refused`
    (one node's refusal) past that or where tensor parallel can't split it."""
    for nodes in range(2, config.EKS_MAX_REPLICAS + 1):
        try:
            return nodes, on(nodes)
        except GpuboxError as e:
            if e.code not in BIG:
                raise
    raise refused


# The refusals another instance type may lift: SageMaker's fit codes, gpu_worker's GPU fit, and an image that doesn't
# run on the type's GPU (images.py)
TYPE_CODES = FIT_CODES | {
    "gpu-too-small",
    "instance-not-allowed",
    "partition-not-supported",
    "partition-unknown",
    "partition-too-small",
}


def hp_selector(eks: EksConfig) -> None:
    """hyperpod-node-selector (pure): on HyperPod, [eks] node_selector names nothing but the instance type."""
    if extra := sorted(set(eks.node_selector) - {hardware.INSTANCE_LABEL}):  # HyperPod nodes carry no pool label
        raise GpuboxError(
            "preflight",
            "hyperpod-node-selector",
            f"[eks] node_selector names {', '.join(extra)}, "
            "which this HyperPod cluster's nodes don't carry, so the worker would never schedule",
            f"drop {', '.join(extra)} from [eks] node_selector: on HyperPod gpubox picks the instance "
            f"group ({hardware.INSTANCE_LABEL} narrows it)",
        )


def place(
    ctx: PlanContext,
    p: DeployPrepared,
    hp: hyperpod.HyperPod,
    *,
    region: str,
    image: str,
    fetch: dict | None,
    s3: dict | None,
    offered: dict[str, int] | None = None,
) -> tuple[AppConfig, render.Placement, dict]:
    """Ruling 42 on HyperPod: (the app with [eks] node_selector narrowed to the worker's group type, the head's
    placement, and the picks with their pools' running nodes, as money_lines takes them). Each type is tried by the
    plain-EKS sizing (llm_render for vLLM, else gpu_worker) on that type; with [eks] partition, only a type whose
    nodes offer the slice (`offered`, partition_offered's; None: unread, any type)."""
    cfg = ctx.app
    eks = cfg.eks
    if eks is None:
        raise ValueError("an EKS plan needs gpubox.toml's [eks]")
    hp_selector(eks)
    own = hardware.row_for(eks.node_selector)  # the person's own type, as gpu_worker reads it (review M9)
    gpu = (
        p.sel.accelerator == "gpu"
        or cfg.gpus is not None
        or p.sel.engine == "vllm"
        or bool(own is not None and own.gpu)
        or bool(eks.partition)
    )

    def region_rate(t: str) -> float | None:
        r = instances.cluster_rate(t, region)
        return r["usd"] if r else None

    def fits(t: str) -> str | None:
        if eks.partition and offered is not None and not offered.get(t):
            return f"its nodes offer no {render.slice_resource(eks.partition)}"
        probe = hyperpod.placed(cfg, t)
        try:
            if p.sel.engine == "vllm":  # hp: llm_render refuses a copy over several nodes there
                llm_render(
                    dataclasses.replace(ctx, app=probe),
                    p,
                    image=image,
                    fetch=fetch or {},
                    s3=s3,
                    hp=render.Placement(None),
                )
            else:
                gpu_worker(probe, p)
        except GpuboxError as e:
            if e.code not in TYPE_CODES:  # it holds on every type: its own fix, not "add an instance group"
                raise
            return e.cause
        return None

    tols = [*([render.GPU_TOLERATION] if gpu else []), *eks.tolerations]
    worker, w_running = hp.pick_worker(
        gpu=gpu, tolerations=tols, fits=fits, rate=region_rate, want=eks.node_selector.get(hardware.INSTANCE_LABEL)
    )
    # M4e ruling 66: on an Auto Mode orchestrator the head goes to general-purpose, no group picked for it
    most = config.bounds(cfg)[1] if p.bundle is None or p.sel.engine == "vllm" else render.worker_ceiling(cfg, p.bundle)
    head, h_running = (
        (None, 0) if hp.auto_head else hp.pick_head(rate=region_rate, workers=most, llm=p.sel.engine == "vllm", eks=eks)
    )
    picks = {"worker": worker, "worker_running": w_running, "head": head, "head_running": h_running}
    return hyperpod.placed(cfg, worker), render.Placement(head_type=head, head_auto=hp.auto_head), picks


def located(ctx: PlanContext) -> tuple[Kube, dict, str, EksConfig]:
    """Where a plan acts, from the kubeconfig alone: the [eks] context and namespace (a flag that differs is refused:
    the approval re-renders with none), the cluster entry that context names, and its region, where AWS publishes
    the DLC images."""
    eks = ctx.app.eks
    if eks is None:
        raise ValueError("an EKS plan needs gpubox.toml's [eks]")  # config.load_app refuses target eks without it
    if (ctx.context or eks.context, ctx.namespace or eks.namespace) != (eks.context, eks.namespace):
        raise GpuboxError(
            "preflight",
            "context-differs",
            f"--context or -n names another context or namespace than "
            f"gpubox.toml's [eks] ({shown_context(eks.context)}, {eks.namespace})",
            "edit [eks] in gpubox.toml",
        )
    check_context(eks.context)
    fields = {"context": eks.context, **cluster_of(eks.context), "namespace": eks.namespace}
    region = region_of(fields["cluster_arn"]) or images.lock()["region"]  # any region: the cluster is there
    images.in_region(images.engine("ray-cpu"), region)  # before any read: a region AWS publishes no DLC image in
    return Kube(eks.context, eks.namespace), fields, region, eks


@dataclasses.dataclass(frozen=True)
class DeployPlanner:
    """One EKS deploy plan, by reads only. `profile`: the person's AWS profile, resolved once (--profile, else
    [aws] profile), for every read the plan makes under their own session."""

    ctx: PlanContext
    profile: str | None

    @classmethod
    def of(cls, ctx: PlanContext) -> DeployPlanner:
        return cls(ctx, ctx.profile or ctx.user.aws.profile)

    def from_run(self, p: DeployPrepared, mode: str, region: str, *, image_key: str) -> RunSource | None:
        """deploy --from-run on EKS (spec 2026-11-06 B, plan step 9): the eks-training run's output as the gate read it
        (sagemaker.train.run_source, read with gpubox's read-only session in the cluster's region), in S3 mode and through
        a Ray app's code (GPUBOX_RUN); None without from_run."""
        ctx = self.ctx
        cfg = ctx.app
        if not cfg.from_run:
            return None
        if mode != ShipMode.S3 or p.bundle is None or p.sel.engine == "vllm":
            raise GpuboxError(
                "preflight",
                "from-run-needs-s3",
                f"from_run serves {cfg.from_run}'s output from the "
                "deployment's own S3 prefix, through your own Ray app code (GPUBOX_RUN)",
                f'remove ship = "configmap" from [eks] ({BOOTSTRAP_EKS}) on a Ray app, or remove from_run',
            )
        from gpubox.targets.sagemaker.train import run_source

        aws = sm_aws.connect(ctx.user, region=region, deployment=cfg.deployment, write=False, profile=ctx.profile)
        meta = ctx.detection.meta if cfg.model and ctx.detection else None
        vendored = [f"{q.name}=={q.version}" for q in p.deps.lock.vendored] if p.deps else []
        uri = images.served(aws_session.source_session(self.profile, region), images.engine(image_key), region).uri
        with aws_session.reads("read the training run's output and eval"):
            return run_source(
                cfg.from_run,
                aws,
                engine_uri=uri,
                shipped=vendored,
                model=cfg.model,
                revision=meta.sha if meta else "",
                on=config.TargetName.EKS_TRAINING,
            )

    def plan(self) -> TargetPlan:
        """The deploy plan, by reads only: the [eks] context and namespace (a flag that differs is refused: the approval
        re-renders with none), the cluster entry that context names (the kubeconfig only), the ledger's identity, then
        every refusal that needs no cluster (prepare's, preflight.refusals, the render's in the cluster's region and its
        linter), and only then the cluster reads (preflight.read) and the live objects, which requests_for and changes
        classify against the render. A live RayService someone changed outside gpubox (foreign_edit) adds one server-side
        dry run of the forced apply (Kube.merged), which writes nothing: the card names what it reverts."""
        ctx = self.ctx
        cfg = ctx.app
        kube, fields, region, eks = located(ctx)
        reader = aws_session.source_session(self.profile, region)  # images.served's, outside `checked`
        hp, hp_notes = hyperpod.lookup(fields["cluster_arn"], self.profile)
        if hp:
            fields["hyperpod_arn"] = hp.arn
        st = Ledger(state.ledger_path(cfg.deployment)).replay()
        preflight.ledger_identity(st, fields)
        p = prepare(dataclasses.replace(ctx, region=region))
        if p.sel.engine == "sglang" and eks.nodes == 1:  # on Ray Serve: the Serve app rides the adapter's ConfigMap
            p = dataclasses.replace(p, bundle=bundles.adapter_bundle(jobs=True))
        meta = ctx.detection.meta if cfg.model and ctx.detection else None
        ship = ship_of(eks.ship, cfg, p, meta)
        made = cluster_spec.cluster_of_context(state.load_index(), fields["cluster_arn"])  # this machine made it
        gpubox_made = bool(made) or hyperpod.gpubox_made(fields["cluster_arn"], self.profile)  # or its tags say so
        pod = PodIdentity.read(
            ship,
            fields["cluster_arn"],
            profile=self.profile,
            stack=ctx.user.aws.stack,
            namespace=eks.namespace,
            dep=cfg.deployment,
        )
        mode, ship_note = pod.mode(ship, fields["cluster_arn"], creates=gpubox_made)
        account, stack = pod.account, pod.stack
        preflight.refusals(cfg, p, bool(meta and (meta.gated or meta.private)), s3=mode == ShipMode.S3)
        fetch = {"revision": meta.sha, "files": [f for f, _ in p.selected]} if meta else None
        run = self.from_run(p, mode, region, image_key="ray-cuda" if p.sel.accelerator == "gpu" else "ray-cpu")
        s3, blobs = s3_of(cfg, p, meta, stack.bucket, region, run) if mode == ShipMode.S3 and stack else (None, [])
        if s3 is not None and stack:  # trial 23: the apply assumes the operator role; refused here, before "yes"
            sm_aws.assume_read(reader, stack, region, sm_aws.session_name(cfg.deployment))
        roles, role_notes = (
            pod_role.plan_of(cfg, pod, aws_session.source_session(self.profile, region), region, fields["cluster_arn"])
            if s3 is not None and gpubox_made
            else ([], [])
        )
        vllm = p.sel.engine == "vllm"  # ruling 35, which preflight.refusals let through only when it generates
        if vllm and fetch is None:
            raise ValueError("a vLLM plan has a model")
        # the head's too (34)
        llm_image = images.served(reader, images.engine(render.LLM_KEY), region).uri if vllm else ""
        outputs: dict[str, str] = {}
        if gpubox_made:  # its classes, pools
            outputs = hyperpod.stack_outputs(fields["cluster_arn"], self.profile)
            gcs = cluster_spec.gcs_address(outputs)  # its GCS cache (M4g)
            hp_notes = [*hp_notes, *([] if gcs else [GCS_OFF])]
            cfg = dataclasses.replace(cfg, eks=dataclasses.replace(eks, gpubox_cluster=True, gcs_redis=gcs))
            ctx = dataclasses.replace(ctx, app=cfg)
            # its heads go to gpubox-cpu, never a HyperPod group, and its system-only Auto Mode is no missing pool
            hp = dataclasses.replace(hp, auto_head=True) if hp else None
            hp_notes = [n for n in hp_notes if n["code"] != "amd64-pool-unseen"]
        on_sts = p.sel.engine == "sglang" and eks.nodes > 1  # SGLang's StatefulSet; on one node, on Ray Serve
        sglang.engine_changed(Ledger(state.ledger_path(cfg.deployment)).replay(), on_sts)
        if eks.nodes > 1 and p.sel.engine != "sglang":
            raise GpuboxError(
                "preflight",
                "eks-nodes-sglang-only",
                f"[eks] nodes = {eks.nodes} runs one SGLang video job over nodes, and this app serves on {p.sel.engine}",
                "remove nodes from [eks]; [scale] max sets the copies of other apps",
            )
        # SGLang diffusion: on Ray Serve, or over [eks] nodes a StatefulSet outside Ray
        if p.sel.engine == "sglang" and (hp is not None or run is not None or eks.partition):
            raise GpuboxError(
                "preflight",
                "engine-not-on-eks",
                "gpubox serves SGLang diffusion on plain EKS and Auto Mode, on whole GPU nodes, from the Hub model",
                "deploy it to SageMaker, or to a plain EKS or Auto Mode cluster without from_run or [eks] partition",
            )
        if on_sts:
            tp = sglang.plan(
                ctx,
                p,
                kube=kube,
                fields=fields,
                region=region,
                reader=reader,
                mode=mode,
                account=account,
                notes=[*([ship_note] if ship_note else []), *role_notes, *hp_notes],
                outputs=outputs,
                s3=s3,
                blobs=blobs,
                fetch=fetch,
                releases=lambda b: s3_releases(st, b, cfg.deployment, account, region) if s3 and account else [],
                probe=pod_role.probe_of({"requests": roles}) is not None,  # the plan's identity probe: its rights
            )
            return dataclasses.replace(tp, requests=[*tp.requests, *roles])
        offered = (
            partition_offered(
                preflight.slices(kube), eks.partition, auto=bool(made), hyperpod=hp is not None, dep=cfg.deployment
            )
            if eks.partition
            else None
        )
        placement, picks = None, {}
        if hp is not None:  # ruling 42: the pick narrows [eks] node_selector, then the plain-EKS sizing runs on it
            cfg, placement, picks = place(
                ctx, p, hp, region=region, image=llm_image, fetch=fetch, s3=s3, offered=offered
            )
            ctx = dataclasses.replace(ctx, app=cfg)
            # other pods hold part of the node (hyperpod try 7): fit the worker
            if instances.gpu_count(picks["worker"]):
                room, room_notes = preflight.worker_room(kube, picks["worker"], dep=cfg.deployment)
                placement, hp_notes = dataclasses.replace(placement, room=room), [*hp_notes, *room_notes]
        if p.sel.engine == "sglang":  # research 2026-11-13: the StatefulSet's sglang container in the worker pod
            m, gpu_lines = sglang.jobs_render(ctx, p, reader=reader, region=region, s3=s3)
            contract = catalog.load().contract(
                p.sel.task, "sglang", deployment=cfg.deployment, models=(cfg.deployment,)
            )
        elif vllm:
            image = llm_image
            m, gpu_lines = llm_render(ctx, p, image=image, fetch=fetch or {}, s3=s3, hp=placement)
            contract = catalog.load().contract(p.sel.task, "vllm", deployment=cfg.deployment, models=(cfg.deployment,))
        else:
            if p.bundle is None or p.contract is None:
                raise ValueError("a Ray app's plan has a bundle and a contract")  # prepare's, once the refusals passed
            row, gpus, gpu_lines = gpu_worker(cfg, p)
            image = images.served(
                reader, images.engine("ray-cuda" if gpus else "ray-cpu"), region
            ).uri  # the head's too
            try:
                m = render.manifests(
                    cfg,
                    image=image,
                    bundle=p.bundle,
                    env=cfg.env,
                    fetch=fetch,
                    row=row,
                    gpus=gpus,
                    s3=s3,
                    hp=placement,
                    extras=p.extras,
                )
            except GpuboxError as e:
                if e.code != "config-installs-at-start":
                    raise
                raise GpuboxError(
                    e.cls, e.code, e.cause, INSTALLS_FIX
                ) from None  # SageMaker's fix names requirements.txt
            contract = p.contract
        if (
            hp
            and placement
            and (
                no_room := preflight.room_refusal(
                    hp, picks["worker"], placement.room, RayServiceView(m[-1]).worker_gpus
                )
            )
        ):
            raise no_room
        # "Karpenter picks the node, not gpubox; price unknown" is wrong here: gpubox picked the group
        if hp is not None:
            gpu_lines = [line for line in gpu_lines if line["code"] != "eks-gpu"]
        render.lint(
            m,
            cfg.deployment,
            eks.namespace,
            eks.priority_class_name,
            render.s3_where(fields["cluster_arn"]),
            gpubox_cluster=bool(cfg.eks and cfg.eks.gpubox_cluster),
        )
        if made:  # M4e ruling 67
            excluded = cluster_spec.pool_excludes(
                cluster_spec.load(made),
                cfg.eks.node_selector if cfg.eks else {},
                RayServiceView(m[-1]).worker_gpus,
                dep=made,
                spot=bool(cfg.eks and cfg.eks.spot),
            )
            gpu_lines += [excluded] if excluded else []
        if placement is None:  # HyperPod's node is its instance group's: its money lines say what it bills
            gpu_lines += fill_lines(cfg, m[-1])
        # filled's ceiling, if it raised it
        if note := head_small(cfg.eks, RayServiceView(m[-1]).max_workers, llm=vllm):
            gpu_lines.append(note)
        if cfg.eks and (note := spot_note(cfg.eks.spot, cfg.eks.gpubox_cluster and placement is None)):
            gpu_lines.append(note)
        if cfg.eks and cfg.eks.efa:
            gpu_lines.append(
                efa_line(
                    render.worker_efa(cfg, hardware.row_for(cfg.eks.node_selector), RayServiceView(m[-1]).worker_gpus),
                    hp is not None,
                )
            )
        if cfg.eks and cfg.eks.partition:
            gpu_lines.append(partition_line(cfg.eks.partition, hardware.row_for(cfg.eks.node_selector), offered))
        if cfg.eks and (note := tracing_note(cfg.eks.tracing, cfg.eks.gpubox_cluster)):
            gpu_lines.append(note)
        if vllm and (note := ingress_note(eks.ingress_per_copy, m[-1])):
            gpu_lines.append(note)
        found, quotas = preflight.read(
            kube, s3=s3 is not None, probe=pod_role.probe_of({"requests": roles}) is not None, made=gpubox_made
        )
        found += preflight.priority_class(kube, eks.priority_class_name)
        ns_reqs, ns_notes = namespace.plan(kube, gpubox_made)
        if hp is not None:  # ruling 43: warn only; the state feeds Task 4's quota line
            k_lines, k_state = preflight.kueue_note(kube)
            money = hyperpod.money_lines(
                hp, **picks, gpus=RayServiceView(m[-1]).worker_gpus, kueue=k_state, region=region, part=eks.partition
            )
            gpu_lines += [x for x in money if x["code"] != "hyperpod-quota"]  # after the GPU lines (ruling 44)
            found += k_lines + [
                x for x in money if x["code"] == "hyperpod-quota"
            ]  # the quota line after the warning it explains
        live = kube.get("rayservice", render.rayservice_name(cfg.deployment))
        code = kube.get("configmap", render.code_name(cfg.deployment))
        account_live = kube.get("serviceaccount", render.rayservice_name(cfg.deployment)) if s3 else None
        moved = foreign_edit(st, live) is not None
        reverted = rayservice.reverted_paths(live, kube.merged(m[-1])) if live is not None and moved else None
        last = (state.last_plan(cfg.deployment) or {}).get("requests") or []
        if s3 is not None and not roles and (note := weights_moved(live, m[-1])):  # the plan updates its own policy
            gpu_lines.append(note)
        deployed = next((r["request"].get("FileSha256") for r in last if r.get("kind") == "bundle"), None)
        blobs = staged_before(blobs, last) if live is not None else blobs  # down replaces plan.json and the RayService
        reqs = (
            requests_for(
                m,
                live,
                code,
                bundle=p.bundle,
                selected=() if s3 else p.selected,
                reverted=reverted,
                deployed=deployed,
                service_account=account_live,
                extras=() if s3 else p.extras,
            )
            + blobs
        )
        if s3 is not None and account is not None:
            reqs += s3_releases(st, blobs, cfg.deployment, account, region)
        reqs += roles
        redeploy = changes(reqs, live, reverted=reverted, quotas=quotas, ns=eks.namespace)
        reqs = [*ns_reqs, *reqs]
        warnings = [
            *card(cfg.idle, cfg.wake, m[-1]),
            *([ship_note] if ship_note else []),
            *ns_notes,
            *role_notes,
            *hp_notes,
            *gpu_lines,
            *found,
            *p.warnings,
            *redeploy,
            *(unrecorded(st, live) if live else []),
            *(run.warnings if run else ()),
        ]
        where = {"account": account, "region": region} if s3 else {}  # S3 mode's operator session (connect_operator)
        return TargetPlan(
            target_fields={**fields, "ship_mode": mode, **where},
            requests=reqs,
            instance_type=None,
            price_per_hour="unknown",
            idle_tail=idle_tail(m[-1]),
            warnings=warnings,
            wake=cfg.wake,
            excluded=list(p.bundle.excluded) if p.bundle else [],
            smoke=p.smoke,
            gate=run.gate if run else None,
            contract=contract.to_dict(),
        )

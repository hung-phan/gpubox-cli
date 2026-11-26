"""A training run on EKS (spec 2026-11-06 B): Ray Train on one KubeRay RayJob, the eks-training target. Its plan
(plan_train, read-only), its apply (run, after consent), its status, its stop, and its down (the EKS down, the RayJobs
first). S3 mode only: the weights, the vendored deps and the dataset go under the deployment's own prefix in the gpubox
bucket, and rank 0 writes the output to runs/<id>/<job>/output/model/, SageMaker's layout, so the gate reads it the
same way. No AWS call but the plan's reads, S3 mode's staging and the status's eval.json read."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox import config, consent, gate, instances, state, train_driver
from gpubox.card.cost import plan_cost
from gpubox.config import (
    APP_FILE,
    PYARROW,
    TRAIN_PYARROW,
    AppConfig,
    EksConfig,
    TargetName,
    TrainConfig,
    UserConfig,
    load_app,
)
from gpubox.engines import images
from gpubox.errors import GpuboxError, not_for_training, redact
from gpubox.ledger import HEADER_TARGET_FIELDS, Ledger
from gpubox.phases import Phases
from gpubox.targets import aws_session
from gpubox.targets.aws_session import scrub
from gpubox.targets.base import TargetPlan
from gpubox.targets.cluster import spec as cluster_spec
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.eks import (
    card as eks_card,
    hardware,
    hyperpod,
    logs as eks_logs,
    namespace,
    pod_role,
    preflight,
    rayservice,
    render,
    ship as eks_ship,
    target,
    teardown,
    workload,
)
from gpubox.targets.eks.kube import K8sObject, Kube, pin
from gpubox.targets.eks.plan import deploy as deploy_plan, lifecycle as deployed_plan
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.workload import DeployFlow
from gpubox.targets.sagemaker import aws as sm_aws, render as sm_render, train as sm_train
from gpubox.targets.sagemaker.status import persist, recorded
from gpubox.targets.sagemaker.teardown import existing_receipt, runs_name
from gpubox.train_launch import NCCL_ENV

if TYPE_CHECKING:
    from gpubox.instances import Instance
    from gpubox.ledger import LedgerState
    from gpubox.targets.base import PlanContext

DRIVER = Path(__file__).parents[2] / "train_driver.py"  # shipped in the code ConfigMap as render.DRIVER
OUT = f"{render.RAY_TMP}/gpubox-out"  # GPUBOX_OUT, in each pod's ray-tmp emptyDir
FLOW = "eks-train"
ENDED = ("trained", "stopped", "failed")
KEPT = (
    f"the run keeps what rank 0 last synced of GPUBOX_OUT (it syncs every {int(train_driver.SYNC_S)} s) in "
    f"runs/<id>/<job>/output/model/; with no complete {gate.EVAL_FILE} there, deploy --from-run refuses it"
)
STOP = {"code": "eks-train-stop", "message": f"deletes the RayJob: its pods stop at once, and {KEPT}"}
SPOT = {
    "code": "eks-train-spot",
    "message": f"[eks] spot: a spot reclaim of any node ends the run (backoffLimit 0, no resume); {KEPT}",
}
ESTIMATE = {
    "code": "eks-train-estimate",
    "message": "the nodes are the cluster's (its node pools pick them): the rate is "
    "the instance type's EC2 On-Demand rate x [train] nodes, an estimate",
}


def hardware_of(cfg: AppConfig) -> tuple[Instance, int]:
    """The run's node type and its GPUs (pure): [eks] node_selector's instance type, every GPU of it. Refused: no type
    gpubox knows, and more than one node without EFA."""
    eks, t = cfg.eks, sm_train._train(cfg)  # noqa: SLF001
    if eks is None:
        raise ValueError("an EKS training plan needs gpubox.toml's [eks]")
    row = hardware.row_for({k: v for k, v in eks.node_selector.items() if k == hardware.INSTANCE_LABEL})
    if row is None:
        raise GpuboxError(
            "preflight",
            "eks-train-needs-type",
            f"[eks] node_selector names no node type gpubox knows "
            f"({hardware.INSTANCE_LABEL}), so it can't count the GPUs or price the run",
            f'set [eks.node_selector] "{hardware.INSTANCE_LABEL}" = "p4d.24xlarge" (gpubox train init '
            "--on eks --instance-type writes it)",
        )
    gpus = int(row.gpu["count"]) if row.gpu else 0
    if t.nodes > 1 and not (gpus and row.efa and eks.efa):
        raise GpuboxError(
            "preflight",
            "train-nodes-need-efa",
            f"[train] nodes = {t.nodes}, and the worker isn't a GPU "
            "type with [eks] efa (the network that makes training across nodes pay)",
            "pick a GPU type with EFA (p4d.24xlarge, p5.48xlarge) and set efa = true in [eks], or [train] nodes = 1",
        )
    if eks.efa:
        eks_card.efa_line(render.worker_efa(cfg, row, gpus), False)  # efa-not-on-type for a type without
    return row, gpus


def spot_line(gpus: int, pooled: bool) -> dict:
    """[eks] spot's card line for a run (pure): on a gpubox cluster's pools (`pooled`) the workers go on the mixed
    pool, as a spot deploy's do (render.worker_pool), and a reclaim ends the run; elsewhere eks_card.spot_note's."""
    if not pooled:
        return eks_card.spot_note(True, False) or {}
    return {
        "code": "eks-train-spot",
        "message": f"[eks] spot: the workers run on spot or on-demand nodes "
        f"({render.worker_pool(bool(gpus), True)}), billed up to the on-demand rate; the head stays on on-demand. "
        f"AWS may reclaim a spot node on 2 minutes' notice, and that ends the run (backoffLimit 0, no resume); "
        f"{KEPT}",
    }


def hp_place(
    cfg: AppConfig, hp: hyperpod.HyperPod, row: Instance, gpus: int, region: str
) -> tuple[AppConfig, render.Placement, dict]:
    """HyperPod's pick for a run (pure; deploy_plan.place's rules): the worker group of [eks] node_selector's type whose
    taints the worker tolerates, and the head's CPU group (none on Auto Mode); (the app narrowed to the worker's
    group type, the placement, the picks as hyperpod.money_lines takes them)."""
    eks, t = cfg.eks, sm_train._train(cfg)  # noqa: SLF001
    if eks is None:
        raise ValueError("an EKS training plan needs gpubox.toml's [eks]")
    deploy_plan.hp_selector(eks)

    def rate(itype: str) -> float | None:
        r = instances.cluster_rate(itype, region)
        return r["usd"] if r else None

    tols = [*([render.GPU_TOLERATION] if gpus else []), *eks.tolerations]
    worker, w_running = hp.pick_worker(gpu=bool(gpus), tolerations=tols, fits=lambda _t: None, rate=rate, want=row.type)
    head, h_running = (None, 0) if hp.auto_head else hp.pick_head(rate=rate, workers=t.nodes, llm=gpus > 0, eks=eks)
    picks = {"worker": worker, "worker_running": w_running, "head": head, "head_running": h_running}
    return hyperpod.placed(cfg, worker), render.Placement(head_type=head, head_auto=hp.auto_head), picks


def advertises_efa(nodes: list[dict]) -> bool:
    """Whether a group's nodes give pods EFA (pure): some schedulable node, and each one's allocatable has render.EFA."""
    ready = preflight.schedulable(nodes)
    return bool(ready) and all(int((n["status"].get("allocatable") or {}).get(render.EFA, "0")) > 0 for n in ready)


def check_hp_efa(kube: Kube, itype: str) -> None:
    """[eks] efa on HyperPod: the worker group's nodes advertise render.EFA (one read of its nodes), else refused."""
    try:
        sel = f"--selector={hardware.INSTANCE_LABEL}={itype}"
        ok = advertises_efa(json.loads(kube.run("get", sel, "--output=json", "--", "nodes"))["items"])
        why = f"no schedulable {itype} node advertises {render.EFA}"
    except GpuboxError as e:
        ok, why = False, f"gpubox couldn't read the {itype} nodes ({e.cause})"
    if not ok:
        raise GpuboxError(
            "preflight",
            "hyperpod-train-no-efa",
            f"[eks] efa is set and {why}, so the workers would stay Pending",
            "ask your cluster admin to turn on the HyperPod cluster's EFA device plugin, "
            "or remove [eks] efa and set [train] nodes = 1",
        )


def check_pyarrow(p: sm_train.TrainPrepared, eng: images.Engine) -> None:
    """ray.train needs pyarrow: the image has it (ray-llm), or the run's requirements.txt must vendor it (ray-cpu)."""
    if f"\n{PYARROW}==" in (Path(__file__).parents[2] / eng.freeze).read_text(encoding="utf-8"):
        return
    if p.deps is None or PYARROW not in {x.name for x in p.deps.lock.vendored}:
        raise GpuboxError(
            "preflight",
            "eks-train-needs-pyarrow",
            "Ray Train imports pyarrow, and the Ray image lacks it",
            f"add {PYARROW}=={TRAIN_PYARROW} to requirements.txt beside gpubox.toml (gpubox train "
            "init --on eks writes it)",
        )


def run_env(cfg: AppConfig, *, revision: str, cpus: int, gpus: int, bucket: str | None, region: str) -> dict[str, str]:
    """The run's environment on both Ray containers (pure): sagemaker.train.run_env's at the pods' mounts, the node
    count, and with a bucket where rank 0 writes (the output prefix joins once the RayJob is named: render.rayjob)."""
    s3 = {"GPUBOX_BUCKET": bucket, **render.s3_env(region)} if bucket else {}
    # on GPU, NCCL logs its network choice as the SageMaker launcher has it (EFA's NET/OFI lines); [env] wins
    nccl = {k: v for k, v in NCCL_ENV.items() if k not in cfg.env} if gpus else {}
    return sm_train.run_env(
        cfg,
        data=render.S3_DATA,
        out=OUT,
        weights=render.S3_WEIGHTS,
        revision=revision,
        cpus=cpus,
        gpus=gpus,
        deps=None,
        extra={"GPUBOX_NODES": str(sm_train._train(cfg).nodes), **s3, **nccl},  # noqa: SLF001
    )


def k8s_request(manifest: dict, live: dict | None) -> dict:
    """A ServiceAccount's or the code ConfigMap's request (pure): a create with none live, none at the same spec hash
    or bundle, else an update."""
    key = "gpubox/bundle" if manifest["kind"] == "ConfigMap" else "gpubox/spec-sha256"
    same = live is not None and K8sObject(live).annotation(key) == K8sObject(manifest).annotations[key]
    return {
        "kind": manifest["kind"].lower(),
        "name": manifest["metadata"]["name"],
        "action": "create" if live is None else "none" if same else "update",
        "api": "kubectl:apply",
        "request": manifest,
    }


def last_job(st: LedgerState) -> str | None:
    """The newest RayJob the ledger records live."""
    jobs = [r.name for r in st.live() if r.resource_kind == "rayjob"]
    return jobs[-1] if jobs else None


def refuse(st: LedgerState, live: dict | None, name: str, running: dict | None) -> None:
    """train-running while the last RayJob (`running`) hasn't ended; run-exists when this exact run, which its name
    hashes, was made before (pure)."""
    if running is not None and ((running.get("status") or {}).get("jobDeploymentStatus") not in {"Complete", "Failed"}):
        raise GpuboxError(
            "preflight",
            "train-running",
            f"the last run, {running['metadata']['name']}, hasn't ended",
            "wait for it to end (gpubox status) or stop it (gpubox stop), then plan again",
        )
    if live is not None or ("rayjob", name) in st.resources:
        raise GpuboxError(
            "preflight",
            "run-exists",
            f"this exact run was made before ({name})",
            "change train/, the "
            "files in data/, [env], or [train] test or max_runtime, or gpubox down --purge to remove "
            "this deployment's runs and their outputs",
        )


def plan_train(ctx: PlanContext) -> TargetPlan:
    """The run's plan, by reads only, in plan_deploy's order: where it runs, the refusals that need no cluster (the
    hardware, S3 mode, the shared prepare, pyarrow, the rate and the budget), HyperPod's pick (hp_place), the render
    and its lint, then the cluster reads, the last run and the live objects."""
    cfg, t = ctx.app, sm_train._train(ctx.app)  # noqa: SLF001
    kube, fields, region, eks = deploy_plan.located(ctx)
    if eks.ship == "configmap":
        raise GpuboxError(
            "preflight",
            "eks-train-needs-s3",
            '[eks] ship = "configmap", and a run carries its data, weights and output through S3',
            f'remove ship = "configmap" from [eks]; {eks_ship.BOOTSTRAP_EKS}',
        )
    row, gpus = hardware_of(cfg)
    profile = ctx.profile or ctx.user.aws.profile
    hp, hp_notes = hyperpod.lookup(fields["cluster_arn"], profile)
    st = Ledger(state.ledger_path(cfg.deployment)).replay()
    preflight.ledger_identity(st, fields)
    key, ec2 = sm_train.EFA_IMAGE if gpus else "ray-cpu", row.type.removeprefix("ml.")  # a GPU run on EFA's image
    p = sm_train.prepared(
        dataclasses.replace(ctx, region=region), ec2, images.engine(key), {render.DRIVER: DRIVER.read_bytes()}
    )
    check_pyarrow(p, images.engine(key))
    made = bool(cluster_spec.cluster_of_context(state.load_index(), fields["cluster_arn"])) or hyperpod.gpubox_made(
        fields["cluster_arn"], profile
    )  # its pools and PriorityClasses, and the run's own Pod Identity role (human 2026-11-15, option 1)
    pod = eks_ship.PodIdentity.read(
        eks_ship.ShipMode.S3,
        fields["cluster_arn"],
        profile=profile,
        stack=ctx.user.aws.stack,
        namespace=eks.namespace,
        dep=cfg.deployment,
    )
    _mode, note = pod.mode(eks_ship.ShipMode.S3, fields["cluster_arn"], creates=made)
    account, stack = pod.account, pod.stack
    if stack is None or account is None:
        raise ValueError("PodIdentity.mode refuses S3 mode without the stack")
    if (rate := instances.cluster_rate(row.type, region) if hp else instances.ec2_rate(ec2, region)) is None:
        raise GpuboxError(
            "preflight",
            "eks-train-rate-unknown",
            f"gpubox has no {'HyperPod' if hp else 'EC2 On-Demand'} "
            f"rate of {ec2} in {region}, so it can't bound the run's cost",
            "pick a node type gpubox prices, or train on SageMaker",
        )
    price = sm_train.run_price(rate, t.nodes)
    most = sm_train.budget(t, ec2, price["usd"])
    meta = ctx.detection.meta if cfg.model and ctx.detection else None
    s3, blobs = eks_ship.s3_of(cfg, p, meta, stack.bucket, region)
    ds = dataclasses.replace(p.ds, root=f"{render.EKS_PREFIX}{cfg.deployment}/")
    s3["data"] = ds.prefix
    if made:
        cfg = dataclasses.replace(cfg, eks=dataclasses.replace(eks, gpubox_cluster=True))
        hp = dataclasses.replace(hp, auto_head=True) if hp else None  # its heads go to gpubox-cpu, as a deploy's
        hp_notes = [n for n in hp_notes if n["code"] != "amd64-pool-unseen"]
    placement, picks = None, {}
    if hp is not None:
        cfg, placement, picks = hp_place(cfg, hp, row, gpus, region)
        if gpus:  # other pods hold part of the node (hyperpod try 7): fit the worker, as a deploy's
            room, room_notes = preflight.worker_room(kube, picks["worker"], dep=cfg.deployment)
            placement, hp_notes = dataclasses.replace(placement, room=room), [*hp_notes, *room_notes]
            if no_room := preflight.room_refusal(hp, picks["worker"], room, gpus):
                raise no_room
    reader = aws_session.source_session(profile, region)
    roles, role_notes = pod_role.plan_of(cfg, pod, reader, region, fields["cluster_arn"]) if made else ([], [])
    image = images.served(reader, images.engine(key), region).uri
    cpus = int(render.worker_resources(row, gpus, placement.room if placement else ())["requests"]["cpu"])
    env = run_env(cfg, revision=meta.sha if meta else "", cpus=cpus, gpus=gpus, bucket=stack.bucket, region=region)
    manifests = [
        render.service_account(cfg),
        render.code_configmap(cfg, p.bundle),
        render.ManifestRenderer(cfg, render.PodInputs(image, render.code_items(p.bundle), s3, placement)).rayjob(
            env=env, row=row, gpus=gpus, bundle=p.bundle.sha256
        ),
    ]
    render.lint(
        manifests,
        cfg.deployment,
        eks.namespace,
        eks.priority_class_name,
        render.s3_where(fields["cluster_arn"]),
        gpubox_cluster=bool(cfg.eks and cfg.eks.gpubox_cluster),
        top="RayJob",
    )
    job = manifests[-1]
    pooled = bool(cfg.eks and cfg.eks.gpubox_cluster) and hp is None
    lines = [
        *([ESTIMATE] if hp is None else []),
        *([spot_line(gpus, pooled)] if eks.spot else []),
        *([eks_card.efa_line(render.worker_efa(cfg, row, gpus), False)] if eks.efa else []),
    ]
    if hp is not None:
        if eks.efa:
            check_hp_efa(kube, picks["worker"])
        k_lines, k_state = preflight.kueue_note(kube)
        lines += [*hyperpod.money_lines(hp, **picks, gpus=gpus, kueue=k_state, region=region), *k_lines]
    lines += hp_notes  # hyperpod-unread too: the run then plans as on plain EKS
    found, quotas = preflight.read(
        kube, s3=True, train=True, probe=pod_role.probe_of({"requests": roles}) is not None, made=made
    )
    found += preflight.priority_class(kube, eks.priority_class_name)
    ns_reqs, ns_notes = namespace.plan(kube, made)
    if short := preflight.headroom(quotas, preflight.need(job)):
        raise GpuboxError(
            "preflight",
            "quota-too-small",
            f"a ResourceQuota in {eks.namespace} leaves too little {short} for the run's pods",
            "ask your cluster admin to raise it, or lower [train] nodes",
        )
    running = kube.get("rayjob", last) if (last := last_job(st)) else None
    refuse(st, kube.get("rayjob", job["metadata"]["name"]), job["metadata"]["name"], running)
    reqs = [k8s_request(m, kube.get(m["kind"].lower(), m["metadata"]["name"])) for m in manifests[:2]]
    reqs += [
        {
            "kind": "rayjob",
            "name": job["metadata"]["name"],
            "action": "create",
            "api": "kubectl:apply",
            "request": job,
            "flow": FLOW,
        },
        *blobs,
        sm_train.dataset_entry(cfg, ds, bucket=stack.bucket),
        *roles,
    ]
    reqs = [*ns_reqs, *reqs]
    return TargetPlan(
        target_fields={**fields, "ship_mode": eks_ship.ShipMode.S3, "account": account, "region": region},
        requests=reqs,
        instance_type=ec2,
        price_per_hour=price,
        idle_tail="unknown",
        warnings=[most, *lines, *([note] if note else []), *ns_notes, *role_notes, *found, *p.warnings],
        excluded=list(p.bundle.excluded),
    )


def run_setting(plan: dict) -> dict:
    """What a run was made from, as the ledger setting run:<job> (sagemaker.train.run_setting's fields)."""
    job, data = (r["request"] if r else {} for r in map(EksPlan(plan).find, (Kind.RAYJOB, Kind.DATASET)))
    worker = job["spec"]["rayClusterSpec"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    return {
        "image_uri": worker["image"],
        "shipped": list((plan.get("deps") or {}).get("shipped", [])),
        "test_sha256": data.get("TestSha256", ""),
        "instance_type": plan["instance_type"],
        "model": plan["model"],
        "revision": plan["revision"],
    }


def run(plan: dict, emit, *, kube: Kube, aws, app_dir: Path) -> dict:
    """The approved run: the ledger's record and the index, the code ConfigMap's size, the cluster's dry run, S3
    mode's staging (the weights and deps, then the dataset), run:<job>, then on a gpubox-made cluster the run's Pod
    Identity role, policy and association (pod_role), and the ServiceAccount (its identity waited on), the ConfigMap and
    the RayJob under the write-ahead ledger. It returns once the RayJob exists; status, logs and down read it from
    there."""
    dep = plan["deployment"]
    flow = DeployFlow(plan, emit, kube=kube, aws=aws)
    ledger, phases, reqs = flow.ledger, flow.phases, flow.requests
    phases.on_failure = sm_train.train_fix
    workload.record(ledger, plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    state.update_deployment(
        dep, context=plan["context"], cluster_arn=plan["cluster_arn"], namespace=plan["namespace"], state="training"
    )
    job = EksPlan(plan).applied.request(Kind.RAYJOB)

    def refuse(live: dict) -> None:
        if name := rayservice.foreign([r["request"] for r in reqs], live, ledger.replay(), dep):
            raise GpuboxError(
                "preflight",
                "foreign-object",
                f"{name} is in {plan['namespace']} already, and this deployment didn't create it",
                "remove it yourself if it is yours to remove",
            )
        if live["rayjob", job["name"]] is not None:
            raise GpuboxError(
                "preflight",
                "plan-changed",
                f"{job['name']} is there since the plan",
                "plan again and approve the new plan",
            )
        try:
            kube.diff([r["request"] for r in reqs])
        except GpuboxError as e:
            if e.code not in {"kubectl-failed", "forbidden"}:
                raise
            raise rayservice.dry_run_refused(e.cause, plan["namespace"]) from None

    try:
        flow.bundle()
        live, _ = flow.apply_check(refuse)
        s3 = aws.client("s3") if aws is not None else None
        workload.stage(phases, plan, s3=s3, ledger=ledger)
        for r in (x for x in plan["requests"] if x["kind"] == "dataset"):
            sm_train.stage_dataset(
                phases, r, aws=aws, s3=s3, ledger=ledger, plan=plan, app_dir=app_dir, target=TargetName.EKS
            )
        ledger.append("setting", key=f"run:{job['name']}", value=run_setting(plan))
        with phases.run("create-training-job") as out:
            if pod_role.planned(plan):  # before any pod: the role the run's copies and output writes use
                out["pod_identity_writes"] = pod_role.PodRoles(plan, ledger).apply()
            rayservice.apply_objects(kube, ledger, plan, reqs, live, True, phases)
            out["instance_type"] = plan["instance_type"]
    except BaseException:
        state.update_deployment(dep, state="failed")
        raise
    return {
        "command": "train",
        "deployment": dep,
        "target": TargetName.EKS_TRAINING,
        "job": job["name"],
        "instance_type": plan["instance_type"],
        "spot": spot_of(job["request"]),
        "max_usd": plan_cost(plan, plan["requests"])["max_usd"],
    }


def spot_of(job: dict) -> bool:
    """Whether a RayJob's workers sit on a spot-and-on-demand pool (pure): [eks] spot on a gpubox cluster."""
    pod = job["spec"]["rayClusterSpec"]["workerGroupSpecs"][0]["template"]["spec"]
    return pod["nodeSelector"].get(render.NODEPOOL) in {render.worker_pool(g, True) for g in (False, True)}


def job_state(job: dict) -> tuple[str, str | None]:
    """The run's state from its RayJob's status (pure), and a failed run's fix: KubeRay's reason or message, scrubbed."""
    st = job.get("status") or {}
    deployment, status, reason = st.get("jobDeploymentStatus"), st.get("jobStatus"), st.get("reason")
    if deployment not in {"Complete", "Failed"}:
        return "training", None
    if status == "SUCCEEDED":
        return "trained", None
    if status == "STOPPED":
        return "stopped", None
    if reason == "DeadlineExceeded":
        return "failed", f"max runtime reached: {KEPT}; raise [train] max_runtime, then gpubox train run"
    why = scrub(redact(str(st.get("message") or reason or "no reason given")))[-300:]
    return "failed", f"the run failed ({why}): gpubox logs shows why; fix train.py or data/, then gpubox train run"


def job_doc(job: dict) -> dict:
    """The status doc's `job` and the ledger's job:<name> (pure): its name, KubeRay's two statuses and its times."""
    st = job.get("status") or {}
    return {
        "name": job["metadata"]["name"],
        "status": st.get("jobStatus"),
        "deployment_status": st.get("jobDeploymentStatus"),
        "start": st.get("startTime"),
        "end": st.get("endTime"),
    }


def status(dep: str, profile: str | None = None) -> dict:
    """`gpubox status` of a run on EKS: the ledger's last RayJob read under its context, pinned to its cluster, and
    once it trained its eval.json from S3 (the person's read-only session). No cluster call for a deleted run, one
    with no RayJob, or while an apply holds the lock. It records job:<name> once the run has ended."""
    indexed = (state.get_deployment(dep) or {}).get("state", "initialized")
    doc: dict = {"v": 1, "deployment": dep, "target": TargetName.EKS_TRAINING, "state": indexed}
    if indexed == "deleted":
        receipt = existing_receipt(dep)
        return {**doc, "receipt": receipt} if receipt is not None else doc
    ledger = Ledger(state.ledger_path(dep))
    st = ledger.replay()
    name, h = last_job(st), st.header
    doc["price_per_hour"] = DeployedRecord(dep).facts().get("price_per_hour", "unknown")  # the plan's, an estimate
    # stop deleted the newest RayJob: report it, not an earlier run's still-live one (the 2026-11-07 CPU run)
    if indexed == "stopped" and (gone := sm_train.eks_last_run(st)[0]) and gone != name:
        return {**doc, "kept": kept(dep, gone)}
    if h is None or name is None or consent.ApplyLock.held(dep):
        return doc
    kube = Kube(h["context"], h["namespace"])
    pin(kube.context, h)
    live = kube.get("rayjob", name)
    now, fix = (
        job_state(live)
        if live
        else ("failed", (f"the RayJob {name} is gone: gpubox down -d {dep}, then gpubox train run"))
    )
    doc |= {
        "context": kube.context,
        "namespace": kube.namespace,
        **({"job": job_doc(live)} if live else {}),
        **({"fix": fix} if fix else {}),
    }
    # the k3d tier has no bucket
    if now == "trained" and (state.last_plan(dep) or {}).get("ship_mode") == eks_ship.ShipMode.S3:
        doc["gate"] = gate.verdict(
            eval_of(dep, name, profile), st.settings.get(f"run:{name}", {}).get("test_sha256", "")
        )
    if live and now in ENDED and f"job:{name}" not in st.settings:
        ledger.append("setting", key=f"job:{name}", value=job_doc(live))
    if now in {"stopped", "failed"}:
        doc["kept"] = kept(dep, name)
    doc["state"] = recorded(indexed, now)
    persist(dep, doc, indexed)
    return doc


def kept(dep: str, job: str) -> str:
    """What an ended run that didn't train keeps (pure): KEPT at its own output prefix."""
    return KEPT.replace("runs/<id>/<job>/output/model/", render.run_output(dep, job))


def eval_of(dep: str, job: str, profile: str | None) -> bytes | None:
    """The run's eval.json (sagemaker.train.eval_body), read with gpubox's read-only session in the plan's region."""
    where = state.last_plan(dep) or {}
    aws = sm_aws.connect(UserConfig.load(), region=where["region"], deployment=dep, write=False, profile=profile)
    with aws_session.reads("read this run's eval"):
        return sm_train.eval_body(aws.client("s3"), aws.stack.bucket, render.run_output(dep, job) + gate.EVAL_FILE)


def plan_stop(ctx: PlanContext) -> TargetPlan:
    """From the index and the ledger alone (no kubectl call): the delete of the run's last RayJob, linted as down's. A
    run with no live RayJob, or whose index says it ended, is not-running."""
    dep = ctx.app.deployment
    st = Ledger(state.ledger_path(dep)).replay()
    name = last_job(st)
    if name is None or st.header is None or (state.get_deployment(dep) or {}).get("state") in ENDED:
        raise GpuboxError(
            "preflight",
            "not-running",
            f"{dep} has no run going",
            f"gpubox status -d {dep} shows how its last run ended; nothing bills while no run goes",
        )
    reqs = [
        {
            "kind": "rayjob",
            "name": name,
            "action": "delete",
            "api": teardown.API,
            "request": {"kind": "rayjob", "name": name},
        }
    ]
    teardown.lint(reqs, dep)
    return TargetPlan(
        target_fields={k: st.header[k] for k in HEADER_TARGET_FIELDS[TargetName.EKS_TRAINING]},
        requests=reqs,
        instance_type=None,
        price_per_hour="unknown",
        idle_tail="unknown",
        warnings=[STOP],
    )


def stop(plan: dict, emit, *, kube: Kube) -> dict:
    """The approved stop: the RayJob deleted, waited on until its pods are gone (teardown.delete), then stopped."""
    dep = plan["deployment"]
    indexed = (state.get_deployment(dep) or {}).get("state", "initialized")
    ledger, phases = Ledger(state.ledger_path(dep)), Phases(emit)
    phases.on_failure = lambda err: sm_train.train_fix(err, sm_train.STOP_FIX)
    workload.record(ledger, plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    name = plan["requests"][0]["name"]
    with phases.run("stop"):
        teardown.delete(kube, ledger, plan, plan["requests"][0], teardown.DEADLINE_S)
    if f"job:{name}" not in ledger.replay().settings:  # the RayJob is gone: what from-run reads of how it ended
        ledger.append("setting", key=f"job:{name}", value={"name": name, "status": "STOPPED"})
    state.update_deployment(dep, state=recorded(indexed, "stopped"))
    return {"command": "stop", "deployment": dep, "target": TargetName.EKS_TRAINING, "job": name, "status": None}


def plan_down(ctx: PlanContext) -> TargetPlan:
    """The EKS down (DeployedPlanner.down: the ledger's objects, the RayJobs first, and S3 mode's blobs), with --purge's
    delete of the run outputs in the cluster's account and region."""
    tp = deployed_plan.DeployedPlanner(ctx).down()
    if not ctx.app.purge:
        return tp
    where = teardown.where_of(Ledger(state.ledger_path(ctx.app.deployment)).replay().header or {})
    reqs = [*tp.requests, sm_render.delete_request("runs", runs_name(where, ctx.app.deployment))]
    teardown.lint(reqs, ctx.app.deployment, **where)
    return dataclasses.replace(tp, requests=reqs, target_fields={**tp.target_fields, **where})


class EksTrainingTarget:
    """A training run on EKS: its plans and applies are train's and stop's, its status the RayJob's, and its down the
    EKS down (target.approved_down)."""

    name = TargetName.EKS_TRAINING
    logs = staticmethod(eks_logs.read)

    def plan(self, ctx: PlanContext) -> TargetPlan:
        plans = {"train": plan_train, "stop": plan_stop, "down": plan_down}
        if ctx.command not in plans:
            raise not_for_training(ctx.command)
        return plans[ctx.command](ctx)

    def config_for(self, command: str, deployment: str) -> AppConfig:
        """`train` plans gpubox.toml; `stop` and `down` act on what is there: the ledger header's context and namespace,
        and the last plan's model and revision; the rest are an endpoint's (not-for-training)."""
        if command == "train":
            return load_app(state.indexed_app_dir(deployment) / APP_FILE)
        if command not in {"stop", "down"}:
            raise not_for_training(command)
        record = DeployedRecord(deployment)
        h, facts = record.ledger().header or {}, record.facts()
        return AppConfig(
            deployment=deployment,
            app=deployment,
            model=facts.get("model", ""),
            revision=facts.get("revision", ""),
            template="",
            task="",
            target=TargetName.EKS_TRAINING,
            eks=EksConfig(h["context"], h["namespace"]),
            train=TrainConfig(spot=False),
            v=config.VERSION,
        )

    def status(self, deployment: str, profile: str | None = None, serving: bool = False) -> dict:
        return status(deployment, profile)  # a run has no copy to read --serving from

    def apply(self, plan: dict, approval, emit) -> dict:
        if plan["command"] not in {"train", "stop"}:  # refused before any cluster call
            raise not_for_training(plan["command"])
        checks = target.KubeConsent(plan, approval, emit)
        if plan["command"] == "stop":
            teardown.lint(plan["requests"], plan["deployment"])
            return stop(plan, emit, kube=checks.approved())
        kube = checks.approved()
        return run(plan, emit, kube=kube, aws=checks.operator(), app_dir=state.indexed_app_dir(plan["deployment"]))

    def teardown(self, plan: dict, approval, emit) -> dict:
        return target.approved_down(plan, approval, emit)

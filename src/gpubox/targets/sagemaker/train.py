"""A training run (M1c): its pure parts (Task 6a: the CreateTrainingJob request, the dataset blob entry, the caps
and the spot or on-demand training quota), its plan (Task 6b: plan_train, read-only, and TrainingTarget, the
sagemaker-training target that routes it), its apply (Task 8: run, after consent), its status and stop (Task 9) and
its output as deploy --from-run serves it (Task 11b: run_source)."""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from botocore.exceptions import ClientError

from gpubox import config, gate, ids, instances, state
from gpubox.card.cost import STOP_WINDOW_S, plan_cost, train_max_usd
from gpubox.config import APP_FILE, TargetName, TrainConfig, UserConfig, load_app
from gpubox.engines import images
from gpubox.errors import GpuboxError, not_for_training, redact
from gpubox.escape import shown
from gpubox.ledger import Ledger
from gpubox.phases import FIX, Phases
from gpubox.ship import bundle as bundles, dataset, leases, model_dir, vendor, weights
from gpubox.ship.leases import lease_key
from gpubox.targets.aws_session import reads, scrub
from gpubox.targets.base import TargetPlan
from gpubox.targets.blobs import UPLOAD, blob_step, release_prefixes
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.prepare import deps_doc, not_offered
from gpubox.targets.sagemaker import allowlist, aws, logs as sagemaker_logs, preflight, render, target
from gpubox.targets.sagemaker.apply import bundle_phases, stage_weights
from gpubox.targets.sagemaker.aws import connect, pin
from gpubox.targets.sagemaker.lifecycle import plan_down
from gpubox.targets.sagemaker.receipt import job_usd
from gpubox.targets.sagemaker.resources import describe, is_gone
from gpubox.targets.sagemaker.status import busy_state, persist, recorded
from gpubox.targets.sagemaker.teardown import existing_receipt, made_jobs
from gpubox.targets.sagemaker.writer import LedgeredWriter

if TYPE_CHECKING:
    from gpubox.config import AppConfig, CodeConfig
    from gpubox.detect.hub import HubMeta
    from gpubox.ledger import LedgerState
    from gpubox.safe_read import File
    from gpubox.ship.dataset import Dataset
    from gpubox.targets.base import PlanContext
    from gpubox.targets.sagemaker.aws import OperatorAws

CODE_MOUNT, DATA_MOUNT, OUT_DIR = "/opt/ml/input/data/code", "/opt/ml/input/data/data", "/opt/ml/model"
SCRIPT = "train.py"
LAUNCH = "gpubox_launch.py"  # spec 2026-11-06 A: gpubox's torchrun launcher, in the code channel only for nodes > 1
LOG_GROUP = render.TRAINING_LOG_GROUP  # streams are prefixed "<job>/"
ENV_VALUE_MAX = 512  # CreateTrainingJob's TrainingEnvironmentValue: botocore doesn't check it, AWS would after staging
RUN_DONE = ("Completed", "Stopped")  # a run that ended and wrote its output (deploy --from-run serves only these)
RUNNING = ("InProgress", "Stopping")
SPOT_WARNING = {
    "code": "spot-restarts",
    "message": "spot: an interruption restarts train.py from the start (no "
    "checkpoints); the most this run bills is still its max runtime",
}
BINARY_TEST_WARNING = {
    "code": "overlap-binary",
    "message": "the test file isn't text: gpubox checked only for byte-identical copies of it",
}
TRAIN_FIX = {  # phases.FIX's and stage-weights' deploy words, as a train apply's failure says them (train_fix)
    FIX["ship"]: "run gpubox train run again; it reuses what was uploaded",
    FIX["preflight"]: "check the gpubox role's rights (gpubox bootstrap status), then run gpubox train run again",
    weights.MISMATCH_FIX: "plan again; if it fails again, the staged copy isn't what the Hub lists at this revision: "
    "gpubox down each app of this model at this revision (that removes it), then gpubox train run",
}
STOP_FIX = {  # the same for a stop's failure: run gpubox stop again, never deploy or another instance type
    FIX["capacity"]: "run gpubox stop again; gpubox status shows whether the job still runs (it bills until it ends)",
    FIX["preflight"]: "check the gpubox role's rights (gpubox bootstrap status), then run gpubox stop again",
}
# a job's TrainingJobStatus as the run's state (job_state); Deleting is a down's, as an endpoint's is `updating`
JOB_STATES = {
    "InProgress": "training",
    "Stopping": "training",
    "Completed": "trained",
    "Stopped": "stopped",
    "Failed": "failed",
    "Deleting": "updating",
}
ENDED = ("trained", "stopped", "failed")  # an index state with no job to stop (plan_stop)
STOP_WAIT_S, STOP_POLL_S = 300, 5
RUN_TOO_LARGE = (
    f"write fewer, larger files from train.py into GPUBOX_OUT (at most {bundles.MAX_FILES} files, paths "
    f"of {bundles.MAX_PATH_BYTES} bytes, {bundles.MAX_NAMES_BYTES} bytes of names), then train "
    "again"
)


def launch_extra(nodes: int) -> dict[str, bytes] | None:
    """The code bundle's gpubox file for a run on `nodes` instances: the torchrun launcher past one, else none."""
    if nodes == 1:
        return None
    return {LAUNCH: (Path(__file__).parents[2] / "train_launch.py").read_bytes()}


EFA_IMAGE = (
    "ray-llm"  # Ray with torch, ray.train, pyarrow, and the EFA stack (libfabric, aws-ofi-nccl); ray-cuda has none
)


def train_engine(gpu: bool, nodes: int) -> images.Engine:
    """A run's image: on several nodes the one with EFA (the 2026-11-06 2 x p4d run: ray-cuda's NCCL fell back to TCP
    sockets, 7.9 GB/s), else the Ray image a deployment serves on."""
    return images.engine(EFA_IMAGE) if gpu and nodes > 1 else images.variant("ray", "gpu" if gpu else "cpu")


def check_nodes(instance: str, nodes: int) -> None:
    """More than one instance only on a type with EFA (spec 2026-11-06 A): over TCP most multi-node runs are slower
    than one instance, and a GPU type has the GPUs torchrun starts a process for."""
    row = instances.load().get(instance)
    if nodes > 1 and not (row and row.efa and instances.training()[instance]["gpu"]):
        raise GpuboxError(
            "preflight",
            "train-nodes-need-efa",
            f"[train] nodes = {nodes}, and {instance} has no EFA "
            "(the network that makes training across instances pay)",
            "set instance_type to a GPU type with EFA (ml.p4d.24xlarge, ml.p5.48xlarge), or [train] nodes = 1",
        )


def output_prefix(dep: str, job: str) -> str:
    """Where SageMaker puts the job's /opt/ml/model with CompressionType NONE."""
    return f"runs/{dep}/{job}/output/model/"


def _train(cfg: AppConfig) -> TrainConfig:
    if cfg.train is None:  # config gives every training app one: only a library caller's other config lacks it
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"{cfg.deployment}'s config has no [train] table",
            f"a training run's gpubox.toml names target {TargetName.SAGEMAKER_TRAINING} and has a [train] table (gpubox "
            "train init writes both)",
        )
    return cfg.train


def run_env(
    cfg: AppConfig,
    *,
    data: str,
    out: str,
    weights: str,
    revision: str,
    cpus: int,
    gpus: int,
    deps: str | None,
    extra: dict[str, str],
) -> dict[str, str]:
    """train.py's environment (pure) at the target's paths: SageMaker's channels (job_env), or an EKS pod's mounts
    (eks.train.run_env); extra is the target's own, set before [env]."""
    env = {
        "HF_HUB_OFFLINE": "1",
        "GPUBOX_DATA": data,
        "GPUBOX_TEST": f"{data}/{_train(cfg).test}",
        "GPUBOX_OUT": out,
        "GPUBOX_CPUS": str(cpus),
    }
    if cfg.model:
        env |= {"GPUBOX_WEIGHTS": weights, "GPUBOX_MODEL_ID": cfg.model, "GPUBOX_REVISION": revision}
    if deps:
        env["PYTHONPATH"] = deps
    if gpus:
        env["GPUBOX_GPUS"] = str(gpus)
    env |= extra
    render._add_user_env(env, cfg.env)  # noqa: SLF001  # config refuses gpubox's own names first (RESERVED_ENV_NAMES)
    return env


def job_env(cfg: AppConfig, *, revision: str, instance: str, has_deps: bool) -> dict[str, str]:
    row, nodes = instances.training()[instance], _train(cfg).nodes
    return run_env(
        cfg,
        data=DATA_MOUNT,
        out=OUT_DIR,
        weights=f"{CODE_MOUNT}/{model_dir.WEIGHTS}",
        revision=revision,
        cpus=row["vcpu"],
        gpus=(row["gpu"] or {}).get("count", 0),
        deps=f"{CODE_MOUNT}/{model_dir.DEPS}" if has_deps else None,
        extra={"GPUBOX_NODES": str(nodes)} if nodes > 1 else {},
    )


def volume_gb(input_bytes: int) -> int:
    return max(30, math.ceil(2 * input_bytes / 10**9) + 10)  # the channels' copy, the output, and room


def _channel(name: str, uri: str) -> dict:
    return {
        "ChannelName": name,
        "InputMode": "File",
        "DataSource": {
            "S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}
        },
    }


def job_entry(
    cfg: AppConfig,
    *,
    bucket: str,
    role_arn: str,
    image_uri: str,
    code_prefix: str,
    data_prefix: str,
    env: dict[str, str],
    instance: str,
    input_bytes: int,
) -> dict:
    t = _train(cfg)
    body = {
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["python", f"{CODE_MOUNT}/{LAUNCH if t.nodes > 1 else SCRIPT}"],
        },
        "InputDataConfig": [
            _channel("code", f"s3://{bucket}/{code_prefix}"),
            _channel("data", f"s3://{bucket}/{data_prefix}"),
        ],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/runs/{cfg.deployment}/", "CompressionType": "NONE"},
        "ResourceConfig": {
            "InstanceType": instance,
            "InstanceCount": t.nodes,
            "VolumeSizeInGB": volume_gb(input_bytes),
            "KeepAlivePeriodInSeconds": 0,
        },  # S2: an absent KeepAlive is refused by IAM
        "StoppingCondition": {
            "MaxRuntimeInSeconds": t.max_runtime_s,
            **({"MaxWaitTimeInSeconds": 2 * t.max_runtime_s} if t.spot else {}),
        },
        "EnableNetworkIsolation": True,
        "EnableManagedSpotTraining": t.spot,
        "Environment": env,
    }
    name = ids.model_name(cfg.deployment, body)  # gpubox-<id>-<hash8>: the same request names the same job (R12)
    req = {"TrainingJobName": name, **body, "Tags": ids.aws_tags(cfg.app, cfg.deployment)}
    return {
        "kind": "training-job",
        "name": name,
        "action": "create",
        "api": "sagemaker:CreateTrainingJob",
        "request": req,
    }


def dataset_entry(cfg: AppConfig, ds: Dataset, *, bucket: str) -> dict:
    """The dataset blob. `Files`: the relative paths (a list); `Sizes`: {rel: bytes} (Task 7 uploads from them)."""
    return render._entry(  # noqa: SLF001
        "dataset",
        f"s3://{bucket}/{ds.prefix}",
        "s3:StageDataset",
        {
            "Bucket": bucket,
            "Prefix": ds.prefix,
            "Digest": ds.digest,
            "Dir": _train(cfg).data,
            "Test": ds.test,
            "TestSha256": ds.test_sha256,
            "Files": [rel for rel, _, _ in ds.files],
            "Sizes": {rel: n for rel, n, _ in ds.files},
            "Lease": lease_key(ds.prefix, cfg.deployment),
        },
    )


def check_caps(stack: aws.Stack, *, instance: str, cfg: AppConfig, price_usd: float) -> dict:
    need = f"{'.'.join(map(str, aws.TRAIN_MIN_VERSION))}-draft"
    if (v := aws.version_tuple(stack.version)) is None or v < aws.TRAIN_MIN_VERSION or not stack.train_role_arn:
        raise aws.stack_too_old(stack, need=need)
    types = stack.parameters["TrainInstanceTypes"]  # IAM's StringLike patterns, ml.* by default
    if not allowlist.stack_allows(types, instance, like=aws.caps_are_patterns(stack)):
        raise GpuboxError(
            "preflight",
            "instance-not-allowed",
            f"this account's gpubox stack leaves {instance} out of its TrainInstanceTypes: IAM refuses a training job on it",
            f"set instance_type in gpubox.toml to one it allows ({', '.join(x.strip() for x in types.split(','))}), "
            "or ask an admin to add "
            f"{instance} to TrainInstanceTypes",
        )
    t, cap = _train(cfg), int(stack.parameters["TrainMaxRuntimeSeconds"])
    if t.max_runtime_s > cap:
        raise GpuboxError(
            "preflight",
            "train-runtime-over-cap",
            f"max_runtime is {t.max_runtime_s}s, over this stack's TrainMaxRuntimeSeconds of {cap}s",
            f'lower [train] max_runtime to {config.format_duration(cap)} or less (a duration, like "6h"), or ask an '
            "admin to raise TrainMaxRuntimeSeconds",
        )
    return budget(t, instance, price_usd)


def budget(t: TrainConfig, instance: str, price_usd: float) -> dict:
    """The most a run bills (pure): `price_usd` an hour for its max runtime and the stop window, refused over [train]
    max_cost_usd (train-over-budget), else the card's train-max-cost line."""
    # shortcut: the output upload after the stop window isn't counted, bound it if big outputs make that matter
    cost = train_max_usd(price_usd, t.max_runtime_s)  # the card's max_usd, so both lines show one number
    if cost > t.max_cost_usd:
        raise GpuboxError(
            "preflight",
            "train-over-budget",
            f"{instance} for {t.max_runtime_s}s and {STOP_WINDOW_S}s to stop can cost ${cost:.2f}, over the cap of "
            f"${t.max_cost_usd:.2f}",
            "raise [train] max_cost_usd or lower max_runtime",
        )
    # first-user trial 6: the agent shows the person the most a run bills before asking for the approval
    return {
        "code": "train-max-cost",
        "message": f"the most this run bills: ${cost:.2f} ({instance} for max_runtime "
        f"{config.format_duration(t.max_runtime_s)} plus {STOP_WINDOW_S} s to stop; cap ${t.max_cost_usd:.2f})",
    }


# First-user trial 6: an empty requirements.txt left the agent unsure what the image has; trial 13: list only what
# the image lacks, as an app's requirements.txt (the skill said both)
IMAGE_PACKAGES = {
    "code": "image-packages",
    "message": "requirements.txt is missing or lists no packages: train.py gets the "
    "image's packages only (its comment names the main ones); list there, pinned, what it imports that the image "
    "lacks",
}


def quota_of(instance: str, region: str, value: float, *, spot: bool, count: int = 1) -> dict:
    row = instances.training()[instance]
    kind = "spot training" if spot else "training"
    return preflight.quota_check(
        instance,
        region,
        value,
        0,
        code=row["spot_quota_code" if spot else "quota_code"],
        name=f"{instance} for {kind} job usage",
        needed=count,
    )


def run_price(rate: dict, nodes: int, *, spot: bool = False) -> dict:
    """The run's rate (pure): one instance's training rate times the instances it spans. The table holds the on-demand
    rate: for a spot run the source says so (trial 19), since spot bills less and the max-cost line still counts this
    rate."""
    source = f"{rate['source']}, x {nodes} instances" if nodes > 1 else rate["source"]
    source += ", on-demand; spot bills less" if spot else ""
    if source == rate["source"]:
        return rate
    return {**rate, "usd": round(rate["usd"] * nodes, 4), "source": source}


@dataclass(frozen=True)
class TrainPrepared:
    """What a train plan settles before any AWS call (prepare)."""

    instance: str
    engine: images.Engine  # the pinned Ray Serve DLC for the instance's accelerator (R3)
    meta: HubMeta | None  # the base model's Hub listing (make_plan's read); None with no model
    selected: list[tuple[str, int]]  # the base weights staged (ship.weights.select, a Ray app's selection)
    ds: Dataset
    bundle: bundles.Bundle  # [code] dir (train/), at the code prefix's root
    deps: vendor.Vendored | None
    warnings: list[dict]


def no_deps_line(where: Path, code: CodeConfig, eng: images.Engine) -> dict:
    """The line when nothing ships: the image has every pinned package (gpubox.lock's `provided`, which vendor just
    wrote), else IMAGE_PACKAGES (no requirements, or none listed). Skill check 2026-11-08: a requirements.txt the
    image fully provides showed "no requirements.txt" and no deps line."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    inp = vendor.find_requirements(where, code)
    lines = vendor.requirement_lines(inp) if inp else []
    lock = vendor.reuse(where, inp, vendor.engine_freeze(eng)) if inp and lines else None
    if inp is None or lock is None:
        return IMAGE_PACKAGES
    listed = {canonicalize_name(Requirement(x).name) for x in lines}
    have = [p for p in lock.provided if canonicalize_name(p.split("==")[0]) in listed]  # what the person listed
    return {
        "code": "image-provides",
        "message": f"the image already has every package in {inp.rel} ({', '.join(have)}): nothing ships",
    }


def prepare(ctx: PlanContext) -> TrainPrepared:
    """The refusals and choices of a train plan that need no AWS call, in plan_deploy's order: an [env] value the job
    can't take, the instance and its image, the weights, the data and its overlap (R8), the code and its train.py,
    then the vendored deps (for the job's image, as a deploy's are for its own)."""
    cfg = ctx.app
    t = _train(cfg)
    for k, v in cfg.env.items():
        if len(v) > ENV_VALUE_MAX:
            raise GpuboxError(
                "preflight",
                "train-env-too-long",
                f"[env] {shown(k)} is {len(v)} characters; a training job takes at most {ENV_VALUE_MAX}",
                f"shorten it, or put it in a file in {config.code_of(cfg).dir}/ and read that",
            )
    instance = cfg.instance_type or instances.DEFAULT_TRAINING
    if ctx.region and not instances.offered(instance, ctx.region, training=True):
        raise not_offered(instance, ctx.region)
    eng = train_engine(bool(instances.training()[instance]["gpu"]), t.nodes)
    check_nodes(instance, t.nodes)
    return prepared(ctx, instance, eng, launch_extra(t.nodes))


def prepared(ctx: PlanContext, instance: str, eng: images.Engine, extra: dict[str, bytes] | None) -> TrainPrepared:
    """prepare's part every training target shares (an EKS run's too): the weights, the data and its overlap (R8),
    the code with gpubox's `extra` file and its train.py, then the vendored deps for `eng`, the run's image."""
    cfg = ctx.app
    t = _train(cfg)
    # make_plan reads the Hub for a model (with the planner's own login, M2b)
    meta = ctx.detection.meta if ctx.detection else None
    selected = weights.select(meta.files, code=True, patterns=cfg.model_files) if meta else []
    where = state.indexed_app_dir(cfg.deployment, ctx.app_dir)
    ds, files = dataset.scan(where / t.data, t.test)
    if hits := dataset.overlap(files, t.test):
        raise GpuboxError(
            "preflight",
            "train-test-overlap",
            f"{shown(t.data)}/{shown(t.test)} repeats in the training data: {', '.join(shown(h) for h in hits)}",
            "remove them from one side, dedup, and split by document or user (the skill's fine-tuning guide)",
        )
    code = config.code_of(cfg)
    bundle = bundles.build(where / code.dir, extra=extra)
    model_dir.check_files(bundle.files)
    if SCRIPT not in bundle.files:
        raise GpuboxError(
            "preflight",
            "train-script-missing",
            f"{code.dir}/{SCRIPT} is missing: the job runs it",
            "run gpubox train init in a new directory and copy your code over",
        )
    deps = vendor.vendor(where, code, eng)
    test = next(f.data for f in files if f.rel == t.test)
    warned = [
        *(deps.warnings if deps else (no_deps_line(where, code, eng),)),
        *([SPOT_WARNING] if t.spot else []),
        *([] if dataset.is_text(test) else [BINARY_TEST_WARNING]),
    ]
    return TrainPrepared(instance, eng, meta, selected, ds, bundle, deps, [dict(w) for w in warned])


def requests(cfg: AppConfig, p: TrainPrepared, *, bucket: str, role_arn: str) -> list[dict]:
    """The run's request set, each `create` (pure; plan_train marks what is there): the weights, the one code prefix
    (train/, the deps and the base weights: the `code` channel, R4), the dataset, then the job, whose name hashes it
    all (R12)."""
    picked = {n for n, _ in p.selected}
    oids = tuple((n, o) for n, o in p.meta.oids if n in picked) if p.meta else ()
    revision = p.meta.sha if p.meta else ""
    weights_pfx = render.weights_prefix(cfg.model, revision, code=True, files=cfg.model_files) if p.meta else None
    digest = model_dir.ModelDirSpec(
        p.bundle.sha256, p.deps.packed.sha256 if p.deps else None, weights_pfx, dict(oids)
    ).digest()
    inp = render.Inputs(
        deployment=cfg.deployment,
        app=cfg.app,
        model=cfg.model,
        revision=revision,
        instance_type=p.instance,
        engine=p.engine,
        bucket=bucket,
        runtime_role_arn="",  # no Model: the job runs as gpubox-train (`role_arn`)
        weights_files=tuple(n for n, _ in p.selected),
        bundle_sha256=p.bundle.sha256,
        bundle_files=p.bundle.files,
        bundle_file_sha256=p.bundle.file_sha256,
        weights_oids=oids,
        weights_sizes=tuple(p.selected),
        code_dir=config.code_of(cfg).dir,
        deps=(p.deps.packed.sha256, p.deps.packed.size, p.deps.lock.sha256) if p.deps else None,
        model_files=cfg.model_files,
        weights_left_out=tuple(weights.left_out(p.meta.files, p.selected)) if cfg.model_files and p.meta else (),
        one_prefix=digest,
    )
    env = job_env(cfg, revision=revision, instance=p.instance, has_deps=p.deps is not None)
    size = sum(n for _, n in p.selected) + p.ds.size + (p.deps.packed.size if p.deps else 0)
    job = job_entry(
        cfg,
        bucket=bucket,
        role_arn=role_arn,
        image_uri=p.engine.uri,
        code_prefix=model_dir.prefix(digest),
        data_prefix=p.ds.prefix,
        env=env,
        instance=p.instance,
        input_bytes=size,
    )
    return [*render.blob_requests(inp), dataset_entry(cfg, p.ds, bucket=bucket), job]


def last_job(st: LedgerState) -> str | None:
    """The newest training job the ledger records live (a down's deletes leave it out)."""
    jobs = [r.name for r in st.live() if r.resource_kind == "training-job"]
    return jobs[-1] if jobs else None


def check_running(d: dict | None) -> None:
    """train-running while the job `d` describes (DescribeTrainingJob; None: gone) is InProgress or Stopping (pure).
    A run waits for the last one, so every earlier job has ended when plan_releases drops its code prefix."""
    if d is not None and d["TrainingJobStatus"] in RUNNING:
        raise GpuboxError(
            "preflight",
            "train-running",
            f"the last run, {d['TrainingJobName']}, is still {d['TrainingJobStatus']}",
            "wait for it to end (gpubox status) or stop it (gpubox stop), then plan again",
        )


def refuse_running(sess, st: LedgerState) -> None:
    """check_running on the ledger's last job: one DescribeTrainingJob, none before the first run."""
    job = last_job(st)
    if job is not None:
        check_running(describe(sess, "training-job", job))


def check_new(d: dict | None) -> None:
    """run-exists when a job of the name this plan renders is already there (pure): its name hashes its request, so
    this exact run was made before (R12: re-plan, never resubmit unchanged)."""
    # shortcut: after a plain `down` (no job, the outputs kept), an identical run passes and writes into the kept
    # runs/<id>/<job>/ prefix beside its old files; refuse a non-empty output prefix here, with a T2, if that bites
    if d is not None:
        raise GpuboxError(
            "preflight",
            "run-exists",
            f"this exact run was made before ({d['TrainingJobName']}, {d['TrainingJobStatus']})",
            "change train/, the files in data/, [env], or [train] test, spot or "
            "max_runtime, or gpubox down --purge to remove this deployment's runs and their outputs",
        )


def plan_train(ctx: PlanContext) -> TargetPlan:
    """plan_deploy's read path with the job in place of the endpoint (read-only): prepare, then the stack's caps, the
    training quota, the last run, what of the run's blobs is there, and this deployment's earlier code prefixes."""
    from gpubox.targets.sagemaker.teardown import plan_releases

    cfg, p = ctx.app, prepare(ctx)
    t = _train(cfg)
    sess = connect(ctx.user, region=ctx.region, deployment=cfg.deployment, write=False, profile=ctx.profile)
    st = Ledger(state.ledger_path(cfg.deployment)).replay()
    LedgerView(st).check_identity(sess.account, sess.region)
    if not instances.offered(p.instance, sess.region, training=True):
        raise not_offered(p.instance, sess.region)
    price = run_price(instances.price(p.instance, sess.region, training=True), t.nodes, spot=t.spot)
    most = check_caps(sess.stack, instance=p.instance, cfg=cfg, price_usd=price["usd"])
    with reads("read the training quota, this run's inputs and its jobs"):
        code = instances.training()[p.instance]["spot_quota_code" if t.spot else "quota_code"]
        value = preflight.quota_value(sess.client("service-quotas"), code)
        quota = quota_of(p.instance, sess.region, value, spot=t.spot, count=t.nodes)
        if not quota["ok"]:
            raise preflight.quota_error([quota])
        refuse_running(sess, st)
        reqs = requests(
            cfg,
            dataclasses.replace(p, engine=images.served(sess.source or sess.session, p.engine, sess.region)),
            bucket=sess.stack.bucket,
            role_arn=sess.stack.train_role_arn,
        )
        check_new(describe(sess, "training-job", reqs[-1]["name"]))
        for r in reqs[:-1]:  # the blobs: reused when complete (their manifests), as a deploy's (preflight.live_state)
            if describe(sess, r["kind"], r["name"]) is not None:
                r["action"] = "none"
        code_dir = next(r for r in reqs if r["kind"] == "model-dir")
        # every earlier job has ended (refuse_running), so its code prefix, a full copy of the weights, can go
        reqs += plan_releases(st, code_dir["request"]["Prefix"], cfg.deployment, sess.account, sess.region)
    render.lint(reqs)
    render.validate(reqs)
    deps = None
    if p.deps:
        deps = deps_doc(
            p.deps, code_dir["action"], isolated=True, artifact=f"{code_dir['request']['Prefix']}{model_dir.DEPS}/"
        )
    return TargetPlan(
        target_fields={"account": sess.account, "region": sess.region},
        requests=reqs,
        instance_type=p.instance,
        price_per_hour=price,
        idle_tail="unknown",
        quota_checks=[quota],
        warnings=[most, *p.warnings],
        excluded=list(p.bundle.excluded),
        deps=deps,
    )


def check_dataset(q: dict, app_dir: Path) -> tuple[Dataset, list[File]]:
    """The approved dataset request's folder read again before anything of it is written, as model_dir_step re-makes
    the code: data/ edited since the plan is plan-changed, and the files returned are the bytes the plan hashed."""
    ds, files = dataset.scan(app_dir / q["Dir"], q["Test"])
    if ds.digest != q["Digest"]:
        raise GpuboxError(
            "preflight",
            "plan-changed",
            f"{q['Dir']}/ changed after the plan was approved",
            "plan again and approve the new plan",
        )
    return dataclasses.replace(ds, root=q["Prefix"].removesuffix(f"{ds.digest}/")), files  # the plan's prefix


def stage_dataset(
    phases: Phases, r: dict, *, aws, s3, ledger: Ledger, plan: dict, app_dir: Path, target: str | None = None
) -> None:
    """The stage-dataset phase (a SageMaker run's and an EKS run's): data/ read again (check_dataset), the ledger's
    blob, this deployment's lease, then the upload unless the prefix is there complete."""
    with phases.run("stage-dataset") as out:
        q = r["request"]
        ds, files = check_dataset(q, app_dir)
        ledger.append("blob", bucket=q["Bucket"], prefix=q["Prefix"], content_hash=ds.digest, role="dataset")
        leases.LeaseStore(s3, q["Bucket"]).put(q["Lease"], plan["deployment"], plan["plan_hash"], target=target)
        if blob_step("dataset", r["action"], lambda: describe(aws, "dataset", r["name"]) is not None) == UPLOAD:
            out.update(dataset.upload(s3, q["Bucket"], ds, files))
        else:
            out["reused"] = True


def run_setting(plan: dict) -> dict:
    """What a run was made from, kept as the ledger setting run:<job> (a later plan.json overwrites the plan): deploy
    --from-run's skew warnings and base check, and the eval gate's test file, read it."""
    job, data = (next(r["request"] for r in plan["requests"] if r["kind"] == k) for k in ("training-job", "dataset"))
    return {
        "image_uri": job["AlgorithmSpecification"]["TrainingImage"],
        "shipped": list((plan.get("deps") or {}).get("shipped", [])),
        "test_sha256": data["TestSha256"],
        "instance_type": plan["instance_type"],
        "model": plan["model"],
        "revision": plan["revision"],
    }


def train_fix(err: GpuboxError, words: dict[str, str] = TRAIN_FIX) -> GpuboxError:
    """run's on_failure: a ship or preflight failure says to run gpubox train run again, never to deploy (stop's:
    STOP_FIX)."""
    err.fix = words.get(err.fix, err.fix)
    return err


def run(plan: dict, emit, *, aws: OperatorAws, app_dir: Path) -> dict:
    """The approved train plan (R5): stage the weights, build the code prefix, upload the data, create the job. It
    returns once the job exists; status, logs and down read it from there."""
    dep, reqs = plan["deployment"], plan["requests"]
    ledger, phases, s3 = Ledger(state.ledger_path(dep)), Phases(emit), aws.client("s3")
    phases.on_failure = train_fix
    LedgeredWriter(aws, ledger).record_plan(plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    state.update_deployment(dep, account=plan["account"], region=plan["region"], state="training")
    # as deploy's: a release's model-dir deletes never reach the bundle phase (release_prefixes runs them)
    of = lambda kind: [r for r in reqs if r["kind"] == kind and r["action"] != "delete"]  # noqa: E731
    stage_weights(phases, plan, of("weights"), s3=s3, ledger=ledger)
    bundle_phases(phases, plan, of("model-dir"), aws=aws, s3=s3, ledger=ledger, app_dir=app_dir)
    stage_dataset(phases, of("dataset")[0], aws=aws, s3=s3, ledger=ledger, plan=plan, app_dir=app_dir)
    job = of("training-job")[0]
    ledger.append("setting", key=f"run:{job['name']}", value=run_setting(plan))
    with phases.run("create-training-job") as out:
        LedgeredWriter(aws, ledger).create(job)  # the ledger's intent, CreateTrainingJob, then created with its ARN
        out["instance_type"] = plan["instance_type"]
        warned = release_prefixes(plan, out, aws=aws, ledger=ledger)  # the earlier code prefixes plan_train releases
    return {
        "command": "train",
        "deployment": dep,
        "job": job["name"],
        "instance_type": plan["instance_type"],
        "spot": job["request"]["EnableManagedSpotTraining"] is True,
        "max_usd": plan_cost(plan, reqs)["max_usd"],
        **({"warnings": warned} if warned else {}),
    }


def eval_body(s3, bucket: str, key: str, etag: str | None = None) -> bytes | None:
    """The run's eval.json, at most gate.EVAL_CAP + 1 bytes of it (gate.verdict refuses one byte over, unparsed); None
    when the run wrote none. `etag`: only that version (run_source's listing), or S3 refuses the read."""
    try:
        body = s3.get_object(Bucket=bucket, Key=key, **({"IfMatch": etag} if etag else {}))["Body"]
    except ClientError as e:
        if is_gone(e):
            return None
        if mapped := model_dir.run_error(e, "preflight"):  # 412: not the ETag listed (run_source's IfMatch)
            raise mapped from e
        raise
    try:
        return body.read(gate.EVAL_CAP + 1)
    finally:
        body.close()


def job_state(d: dict) -> tuple[str, str | None]:
    """The run's state from its job's DescribeTrainingJob (pure), and a failed job's fix: its reason, scrubbed, and
    where to look."""
    status = d["TrainingJobStatus"]
    if status != "Failed":
        return JOB_STATES.get(status, "updating"), None
    why = scrub(redact(str(d.get("FailureReason") or "no reason given")))
    return "failed", f"the job failed ({why}): gpubox logs shows why; fix train.py or data/, then gpubox train run"


def job_doc(d: dict, price: dict | str) -> dict:
    """The status doc's `job` (pure): its name (the ledger's last live job, which may not be the newest run: a refused
    create leaves none), the seconds SageMaker trained and billed (none until the job ends) and what the billed ones
    cost at the approved rate (spot bills fewer of them at that rate), plus the storage volume, as the receipt prices
    the job (job_usd)."""
    billable = d.get("BillableTimeInSeconds")
    rate = price.get("usd") if isinstance(price, dict) else None
    res = d.get("ResourceConfig") or {}
    volume_s = (d.get("TrainingTimeInSeconds") or billable or 0) * int(res.get("InstanceCount") or 1)  # as job_record
    return {
        "name": d["TrainingJobName"],
        "status": d["TrainingJobStatus"],
        "secondary_status": d.get("SecondaryStatus"),
        "training_s": d.get("TrainingTimeInSeconds"),
        "billable_s": billable,
        "usd": job_usd(billable, rate, res.get("VolumeSizeInGB") or 30, volume_s)
        if billable is not None and rate is not None
        else None,
        "spot": d.get("EnableManagedSpotTraining") is True,
    }


def job_record(d: dict, region: str) -> dict:
    """What down records of an ended job, as the ledger setting job:<name> (pure): its status (deploy --from-run reads
    it), the seconds it billed (its training seconds while SageMaker hasn't filled BillableTimeInSeconds in: billed
    time is never more), its own type's training rate in its region, so each run is priced at its own ("unknown": a
    type this build doesn't list), and its storage volume's size and training seconds, the time it exists
    (receipt.training prices it too)."""
    res, trained = d.get("ResourceConfig") or {}, d.get("TrainingTimeInSeconds")
    billable, itype = d.get("BillableTimeInSeconds"), res.get("InstanceType")
    n = int(res.get("InstanceCount") or 1)  # SageMaker's billable seconds are one instance's wall clock: x the count
    billable, trained = (x * n if x is not None else None for x in (billable, trained))
    return {
        "status": d["TrainingJobStatus"],
        "billable_s": billable if billable is not None else trained,
        "training_s": trained,
        "price": instances.price(itype, region, training=True)
        if itype and instances.offered(itype, region, training=True)
        else "unknown",
        "volume_gb": res.get("VolumeSizeInGB"),
    }


def stop_job(aws, name: str, *, fix: str = "gpubox status shows when it has; it bills until then") -> dict | None:
    """StopTrainingJob while the job is InProgress, then DescribeTrainingJob every STOP_POLL_S until it has ended: the
    ended job's describe, None when it is gone. The stop's one step, and down's stop-billing (Task 10), whose `fix`
    for a job that doesn't stop in time is to run gpubox down again."""
    d = describe(aws, "training-job", name)
    if d is not None and d["TrainingJobStatus"] == "InProgress":
        try:
            aws.client("sagemaker").stop_training_job(TrainingJobName=name)
        except ClientError:  # a job that ended (or went) between the describe and the stop is refused: nothing to stop
            d = describe(aws, "training-job", name)
            if d is not None and d["TrainingJobStatus"] == "InProgress":
                raise
    deadline = time.monotonic() + STOP_WAIT_S
    while d is not None and d["TrainingJobStatus"] in RUNNING:
        if time.monotonic() > deadline:
            raise GpuboxError(
                "capacity", "timeout", f"the training job didn't stop within {STOP_WAIT_S // 60} min", fix
            )
        time.sleep(STOP_POLL_S)
        d = describe(aws, "training-job", name)
    return d


def answer(dep: str, d: dict | None, body: bytes | None = None) -> dict:
    """status's answer from its reads: `d`, the last job's DescribeTrainingJob (None: no live job, or it is gone), and
    `body`, its eval.json (eval_body). It ends as status.status does: an apply that holds the lock answers busy_state,
    else the state is recorded (a down that didn't finish stays down-incomplete) and persisted. A job whose ledger
    record is still the intent (CreateTrainingJob's reply was lost) is the run: it is recorded `created`."""
    indexed = (state.get_deployment(dep) or {}).get("state", "initialized")
    doc: dict = {"v": 1, "deployment": dep, "target": TargetName.SAGEMAKER_TRAINING, "state": indexed}
    if indexed == "deleted":  # down was approved: the receipt is for the agent
        receipt = existing_receipt(dep)
        return {**doc, "receipt": receipt} if receipt is not None else doc
    ledger = Ledger(state.ledger_path(dep))
    st = ledger.replay()
    if st.header is None:
        return doc
    facts = DeployedRecord(dep).facts()
    doc |= {
        "account": st.header["account"],
        "region": st.header["region"],
        "instance_type": facts.get("instance_type"),
        "price_per_hour": facts.get("price_per_hour", "unknown"),
    }
    if d is None:
        doc |= {"state": "failed", "fix": f"the last train run made no job: gpubox events -d {dep} shows why"}
    else:
        now, fix = job_state(d)
        doc |= {"state": now, "job": job_doc(d, doc["price_per_hour"]), **({"fix": fix} if fix else {})}
        if d["TrainingJobStatus"] in RUN_DONE:
            doc["gate"] = gate.verdict(body, st.settings.get(f"run:{d['TrainingJobName']}", {}).get("test_sha256", ""))
    busy = busy_state(dep, st)
    if busy is not None:  # the running apply writes the index and the ledger itself
        doc.pop("fix", None)
        return {**doc, "state": busy}
    if d is not None:
        LedgeredWriter(None, ledger).adopt({"kind": "training-job", "name": d["TrainingJobName"]}, d)
    if (kept := recorded(indexed, doc["state"])) != doc["state"]:  # down-incomplete: only gpubox down finishes it
        doc.pop("fix", None)
    doc["state"] = kept
    persist(dep, doc, indexed)
    return doc


def status(dep: str, *, profile: str | None = None) -> dict:
    """`gpubox status` of a run: one DescribeTrainingJob of the ledger's last job and, once it ended with an output,
    its eval.json (read-only, as the ledger header's account and region). No ledger, no live job or a deleted run:
    no AWS call."""
    st = Ledger(state.ledger_path(dep)).replay()
    job = last_job(st)
    if job is None or st.header is None or (state.get_deployment(dep) or {}).get("state") == "deleted":
        return answer(dep, None)
    aws = connect(UserConfig.load(), region=st.header["region"], deployment=dep, write=False, profile=profile)
    pin(aws, st.header["account"], st.header["region"])
    body = None
    with reads("describe this run's training job and read its eval"):
        d = describe(aws, "training-job", job)
        if d is not None and d["TrainingJobStatus"] in RUN_DONE:
            body = eval_body(aws.client("s3"), aws.stack.bucket, output_prefix(dep, job) + gate.EVAL_FILE)
    return answer(dep, d, body)


def plan_stop(ctx: PlanContext) -> TargetPlan:
    """From the index and the ledger alone (no AWS call, like plan_down): StopTrainingJob of the run's last job. A
    run with no live job, or whose index says it ended, is not-running."""
    dep = ctx.app.deployment
    st = Ledger(state.ledger_path(dep)).replay()
    job = last_job(st)
    if job is None or st.header is None or (state.get_deployment(dep) or {}).get("state") in ENDED:
        raise GpuboxError(
            "preflight",
            "not-running",
            f"{dep} has no training job running",
            f"gpubox status -d {dep} shows how its last run ended; nothing bills while no job runs",
        )
    reqs = [
        {
            "kind": "training-job",
            "name": job,
            "action": "update",
            "api": "sagemaker:StopTrainingJob",
            "request": {"TrainingJobName": job},
        }
    ]
    render.lint_names(reqs)  # an update carries no tags: the names-only lint
    render.validate(reqs)
    facts = DeployedRecord(dep).facts()
    return TargetPlan(
        target_fields={"account": st.header["account"], "region": st.header["region"]},
        requests=reqs,
        instance_type=facts.get("instance_type"),
        price_per_hour=facts.get("price_per_hour", "unknown"),
        idle_tail="unknown",
    )


def stop(plan: dict, emit, *, aws: OperatorAws) -> dict:
    """The approved stop (R11): stop_job on the plan's job, then the index says how the job ended (a down that didn't
    finish stays down-incomplete)."""
    dep, job = plan["deployment"], plan["requests"][0]["name"]
    indexed = (state.get_deployment(dep) or {}).get("state", "initialized")
    LedgeredWriter(aws, Ledger(state.ledger_path(dep))).record_plan(plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    phases = Phases(emit)
    phases.on_failure = lambda err: train_fix(err, STOP_FIX)
    with phases.run("stop"):
        d = stop_job(aws, job)
    state.update_deployment(dep, state=recorded(indexed, job_state(d)[0] if d else "failed"))
    return {"command": "stop", "deployment": dep, "job": job, "status": d["TrainingJobStatus"] if d else None}


@dataclass(frozen=True)
class RunSource:
    """A run's output as deploy --from-run serves it (run_source): one more source of the app's one prefix (R19)."""

    prefix: str  # runs/<id>/<job>/output/model/
    files: tuple[tuple[str, str], ...]  # (name under prefix, ETag listed): the apply copies only those bytes
    gate: dict  # gate.verdict of its eval.json, with the job it is of; never None (missing: no eval.json)
    warnings: tuple[dict, ...]  # skew_warnings


def last_run(st: LedgerState) -> tuple[str | None, str | None]:
    """The newest training job of the ledger AWS made, deleted ones too (a down keeps the run's output, R16), and the
    status down recorded for it in job:<name> (None: none recorded)."""
    jobs = made_jobs(st)
    if not jobs:
        return None, None
    rec = st.settings.get(f"job:{jobs[-1]}")
    return jobs[-1], rec.get("status") if isinstance(rec, dict) else None


def skew_warnings(setting: dict, *, engine_uri: str, shipped: list[str]) -> list[dict]:
    """R15's warnings (pure): the run (its run:<job> setting) trained on another image, or with other vendored pins,
    than this app serves with (wiki: ml-training/evaluation 9: compare train-time and serve-time inputs exactly)."""
    out = []
    if (trained := setting.get("image_uri")) != engine_uri:
        out.append(
            {
                "code": "train-serve-skew",
                "message": f"the run trained on {trained}, and this app serves on "
                f"{engine_uri}: its output may load or score differently",
            }
        )

    def pins(xs: list[str]) -> dict[str, str]:  # deps_doc's name==version
        return {n: v for n, _, v in (x.partition("==") for x in xs)}

    a, b = pins(setting.get("shipped") or []), pins(shipped)
    if diff := [
        f"{n} trained {a.get(n, 'none')}, served {b.get(n, 'none')}"
        for n in sorted(a.keys() | b.keys())
        if a.get(n) != b.get(n)
    ]:
        out.append({"code": "train-serve-skew", "message": f"vendored pins differ: {'; '.join(diff)}"})
    return out


# a RayJob's jobStatus, as eks.train.status records it in job:<name>, in SageMaker's TrainingJobStatus words
EKS_STATUS = {"SUCCEEDED": "Completed", "STOPPED": "Stopped", "FAILED": "Failed"}


def eks_last_run(st: LedgerState) -> tuple[str | None, str | None]:
    """An EKS run's newest RayJob, deleted ones too, and its end as status recorded it (EKS_STATUS; None: not yet)."""
    jobs = [n for kind, n in st.resources if kind == "rayjob" and isinstance(n, str)]
    if not jobs:
        return None, None
    rec = st.settings.get(f"job:{jobs[-1]}")
    return jobs[-1], EKS_STATUS.get(str(rec.get("status"))) if isinstance(rec, dict) else None


def check_target(train_dep: str, ran_on: object, on: str) -> None:
    """A run serves on the target it ran on (pure): a SageMaker run from a sagemaker app, an EKS run from an eks app."""
    if ran_on not in config.TRAININGS:
        raise GpuboxError(
            "preflight",
            "run-not-found",
            f"{train_dep} isn't a training run on this machine",
            f"gpubox ls lists runs (targets {', '.join(config.TRAININGS)})",
        )
    if ran_on != on:
        raise GpuboxError(
            "preflight",
            "from-run-other-target",
            f"{train_dep} ran on {ran_on}, and this app serves "
            f"on {'eks' if on == config.TargetName.EKS_TRAINING else 'sagemaker'}",
            "serve a run on the target it "
            "ran on: a sagemaker-training run from a sagemaker app, an eks-training run from an eks app",
        )


def run_source(
    train_dep: str,
    aws,
    *,
    engine_uri: str,
    shipped: list[str],
    model: str,
    revision: str,
    on: str = TargetName.SAGEMAKER_TRAINING,
) -> RunSource:
    """The last run of a training deployment as deploy --from-run serves it (read-only): on the training target `on`
    (an eks app's: eks-training), in this account and region, ended with its output (RUN_DONE), on this app's model
    and pinned revision (R15), its output listed with each ETag and its eval.json read at the ETag listed
    (run_output). The last run is the ledger's newest job, a downed one too (its status is the one down recorded,
    R16; on EKS the one status recorded), and each refusal names it."""
    from gpubox.targets.eks.kube import account_of, region_of

    st = Ledger(state.ledger_path(train_dep)).replay()
    head = st.header or {}
    check_target(train_dep, head.get("target"), on)
    eks = on == config.TargetName.EKS_TRAINING
    where = (
        (account_of(head["cluster_arn"]), region_of(head["cluster_arn"])) if eks else (head["account"], head["region"])
    )
    if where != (aws.account, aws.region):
        raise GpuboxError(
            "preflight",
            "run-elsewhere",
            f"{train_dep} ran in another account or region",
            "deploy from the account and region it ran in",
        )
    job, recorded = eks_last_run(st) if eks else last_run(st)
    if job is None:
        raise GpuboxError(
            "preflight",
            "run-not-done",
            f"{train_dep} has made no training job yet",
            f"gpubox train run in its directory, then deploy --from-run {train_dep} once it ends",
        )
    d = describe(aws, "training-job", job) if not eks and job == last_job(st) else None
    status = d["TrainingJobStatus"] if d else recorded
    if status == "Failed":
        raise GpuboxError(
            "preflight",
            "run-failed",
            f"{train_dep}'s last run, {job}, failed",
            f"gpubox logs -d {train_dep}; fix train.py, then gpubox train run",
        )
    if status not in RUN_DONE:
        raise GpuboxError(
            "preflight",
            "run-not-done",
            f"{train_dep}'s last run, {job}, isn't done ({status or 'no job of it in AWS, and no status recorded'})",
            f"wait for it to end (gpubox status -d {train_dep}), or gpubox train run again if it never ran",
        )
    setting = st.settings.get(f"run:{job}") or {}
    tm, tr = setting.get("model", ""), setting.get("revision", "")
    if (tm, tr) != (model, revision):
        raise GpuboxError(
            "preflight",
            "from-run-base-mismatch",
            f"{job} trained on {tm or 'no model'}@{tr[:12]}, and this app serves {model or 'no model'}@{revision[:12]}",
            "serve the run on the base "
            f"it trained on: set model and revision in gpubox.toml to {tm or 'none'} and "
            f"{tr or 'none'}",
        )
    prefix, s3, bucket = output_prefix(train_dep, job), aws.client("s3"), aws.stack.bucket
    # shortcut: nothing guards a down --purge racing this read or the apply's copy (no lease on runs/): a purge before
    # the copy fails its HeadObject (403 or 404: run-gone) and the re-plan refuses run-empty; lease the output if
    # purges race deploys
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    listed = sorted((o["Key"][len(prefix) :], o["ETag"]) for page in pages for o in page.get("Contents", []))
    etag = dict(listed).get(gate.EVAL_FILE)
    body = eval_body(s3, bucket, prefix + gate.EVAL_FILE, etag) if etag else None
    return run_output(job, prefix, listed, body, setting, engine_uri=engine_uri, shipped=shipped)


def run_output(
    job: str,
    prefix: str,
    listed: list[tuple[str, str]],
    body: bytes | None,
    setting: dict,
    *,
    engine_uri: str,
    shipped: list[str],
) -> RunSource:
    """run_source from its reads (pure): an output there (a `down --purge` leaves the job's Completed status and
    removes it), within the bundle's name caps, and its gate, always set: no eval.json is `missing` (fail closed), so
    "yes" never applies a from-run plan without a passed gate (gate.passed(None) is True)."""
    if not listed:
        raise GpuboxError(
            "preflight",
            "run-empty",
            f"{job} left nothing under {prefix}: its fit() saved nothing to "
            "GPUBOX_OUT, or gpubox down --purge removed the run's outputs",
            "train again (gpubox train "
            "run in its directory) and deploy once it ends, or remove from_run from "
            "gpubox.toml",
        )
    for name, _ in listed:  # each becomes <prefix>gpubox-run/<name> in the serving app's one prefix
        if "\\" in name or any(part in {"", ".", ".."} for part in name.split("/")):
            raise GpuboxError(
                "preflight",
                "run-bad-name",
                f"the output of {job} has a file gpubox won't copy: '{shown(name)}'",
                "save files under plain relative paths in GPUBOX_OUT (no empty, . "
                "or .. part, no leading / or backslash), then train again",
            )
    bundles.check_names([n for n, _ in listed], code="run-too-large", what=f"the output of {job}", fix=RUN_TOO_LARGE)
    verdict = {"job": job, **gate.verdict(body, setting.get("test_sha256", ""))}
    warned = skew_warnings(setting, engine_uri=engine_uri, shipped=shipped)
    return RunSource(prefix, tuple(listed), verdict, tuple(warned))


class TrainingTarget:
    """A training run (R2): a deployment whose target is sagemaker-training. Its plans and applies are `train`'s and
    `stop`'s, and so is its status; its down is an endpoint's (lifecycle.plan_down, target.approved_down) with its jobs'
    kinds (Task 10)."""

    name = TargetName.SAGEMAKER_TRAINING
    logs = staticmethod(sagemaker_logs.read)

    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "train":
            return plan_train(ctx)
        if ctx.command == "stop":
            return plan_stop(ctx)
        if ctx.command == "down":
            return plan_down(ctx)
        raise not_for_training(ctx.command)

    def apply(self, plan: dict, approval, emit) -> dict:
        if plan["command"] not in {"train", "stop"}:  # refused before the operator role is assumed
            raise not_for_training(plan["command"])
        operator = aws.approve_operator(plan, approval, emit)
        if plan["command"] == "stop":
            return stop(plan, emit, aws=operator)
        return run(plan, emit, aws=operator, app_dir=state.indexed_app_dir(plan["deployment"]))

    def config_for(self, command: str, deployment: str) -> AppConfig:
        """What a training deployment's `command` acts on: `train` plans gpubox.toml; `stop` and `down` act on what is
        there (target.deployed_config reads the ledger header's target), with [train]'s defaults; the rest are an
        endpoint's (not-for-training)."""
        if command == "train":
            return load_app(state.indexed_app_dir(deployment) / APP_FILE)
        if command in {"stop", "down"}:
            return dataclasses.replace(target.deployed_config(deployment), train=TrainConfig())
        raise not_for_training(command)

    def status(self, deployment: str, profile: str | None = None, serving: bool = False) -> dict:
        return status(deployment, profile=profile)  # a run has no copy to read --serving from: it answers without it

    def teardown(self, plan: dict, approval, emit) -> dict:
        return target.approved_down(plan, approval, emit)

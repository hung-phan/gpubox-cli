"""Plan to the exact boto3 request set that consent covers (spec section 4, part 2 S1). Pure: no AWS calls.

Names follow interfaces 5.7: the endpoint and the IC are `gpubox-<id>`, and the Model and endpoint config are
`gpubox-<id>-<hash8>`, where hash8 hashes the request body without its name and tags. Every create carries the
`gpubox:*` tags. Request entries are `{kind, name, action, api, request}`, run by apply in list order.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple

from botocore.exceptions import ParamValidationError
from botocore.validate import validate_parameters

from gpubox import ids, instances
from gpubox.config import WAKE_DEFAULT
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.ship import model_dir
from gpubox.ship.bundle import SECRET_SHAPES
from gpubox.ship.leases import BLOB_KINDS, lease_key
from gpubox.targets.aws_session import bundled_data_session

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from gpubox.engines.images import Engine

VARIANT = "AllTraffic"
DIM = "sagemaker:inference-component:DesiredCopyCount"
WEIGHTS_MOUNT = "/opt/ml/additional-model-data-sources/weights"  # M0 (d)
STARTUP_S = 1800
WAKE_POLICY_ARN = "${wake-policy-arn}"  # PutScalingPolicy returns the ARN (it holds a random ID); apply fills it in
IDLE_POLICY_ARN = "${idle-policy-arn}"  # the all-at-once scale-in's, filled in the same way
# The spike gates (R17, Task 0's table). Their fail-safe is False: no window, and no claim that a call at 0 copies
# wakes nothing. S4's and S5's passes are committed (docs/spikes/p6/s4s5s8.json), so both are on; test_warm_window
# and Task 23's gate test hold them to that evidence.
WINDOW_ENABLED = True  # S4: a scheduled Min 0 / Max 0 scales the IC in under traffic (with config.WAKE_DEFAULT)
WAKE_START_HOLDS_AT_ZERO = True  # S5: with no wake alarm, an invoke at 0 copies leaves the copies at 0
UNTAGGED = {"application-autoscaling:PutScalingPolicy", "application-autoscaling:PutScheduledAction"}  # no Tags API
WINDOW_GAP_S = 600  # the second action, for an IC that was Updating when the first fired (design 3.6 item 2)
WARM_UNTIL = "at(${warm-until})"  # apply fills in the window's end, so a re-render hashes the same
WARM_UNTIL_2 = "at(${warm-until-2})"
# The hold's end after an apply that ends serving (human, 2026-10-17: "wait for the deployment to be done"): apply
# fills in the time the apply is done plus the plan's idle tail to 0 copies (apply.idle_from_at), as it fills the window
IDLE_FROM = "at(${idle-from})"
CPU_IC = {"NumberOfCpuCoresRequired": 2, "MinMemoryRequiredInMb": 4096}  # M0 (a), ml.c6i.xlarge
GPU_IC = {
    "NumberOfCpuCoresRequired": 1,
    "MinMemoryRequiredInMb": 512,
    "NumberOfAcceleratorDevicesRequired": 1,
}  # M0 GPU sizing rule
# A GPU copy's CPU and memory, in proportion to the GPUs it reserves (2026-10-15): a quarter of each reserved GPU's
# share of the vCPUs and a 32nd of its share of the memory. On ml.g6.xlarge (4 vCPU, 16 GiB, one GPU) that is exactly
# GPU_IC, which M0 placed (the schedulable pool is far below the host there); on the 8-GPU A100 type 3 vCPU per GPU
# (about 1.5 physical cores: plan_warnings.CORES_FOR_VLLM counts physical ones, and its warning reads the instance's 48) and
# 4608 MB, well inside its pool.
GPU_CPU_SHARE, GPU_MEMORY_SHARE = 4, 32


def gpu_ic(instance_type: str, gpus: int = 1) -> dict:
    """The ComputeResourceRequirements of a copy that reserves `gpus` of `instance_type`'s GPUs (GPU_CPU_SHARE,
    GPU_MEMORY_SHARE): never more GPUs than the type has, and never on a CPU type."""
    i = instances.load()[instance_type]
    count = int(i.gpu["count"]) if i.gpu else 0
    if not 1 <= gpus <= count:
        raise ValueError(f"{instance_type} has {count} GPUs: a copy can't reserve {gpus}")
    return {
        "NumberOfCpuCoresRequired": max(GPU_IC["NumberOfCpuCoresRequired"], i.vcpu * gpus // (count * GPU_CPU_SHARE)),
        "MinMemoryRequiredInMb": max(
            GPU_IC["MinMemoryRequiredInMb"], i.memory_gib * 1024 * gpus // (count * GPU_MEMORY_SHARE)
        ),
        "NumberOfAcceleratorDevicesRequired": gpus,
    }


def cpu_ic(instance_type: str) -> dict:
    """vLLM's copy on a Graviton type (decision C): 1/instances.CPU_LLM_SHARE of its vCPUs (one thread a core there)
    and memory, CPU_IC's ratio on ml.c6i.xlarge carried over (untested). Ray CPU and TEI CPU keep CPU_IC."""
    i, share = instances.load()[instance_type], instances.CPU_LLM_SHARE
    return {"NumberOfCpuCoresRequired": i.vcpu // share, "MinMemoryRequiredInMb": i.memory_gib * 1024 // share}


def partition_ic(instance_type: str, partition: str, slots: int) -> dict:
    """A copy on one MIG partition (spec 2026-11-09): gpu_ic's CPU and memory shares over the `slots` partitions the
    instance has, not its GPUs."""
    i = instances.load()[instance_type]
    return {
        "NumberOfCpuCoresRequired": max(GPU_IC["NumberOfCpuCoresRequired"], i.vcpu // (slots * GPU_CPU_SHARE)),
        "MinMemoryRequiredInMb": max(
            GPU_IC["MinMemoryRequiredInMb"], i.memory_gib * 1024 // (slots * GPU_MEMORY_SHARE)
        ),
        "NumberOfAcceleratorDevicesRequired": 1,
        "AcceleratorPartitionType": partition,
    }


def default_ic(instance_type: str) -> dict:
    """The IC a render without plan's own (Inputs.ic None) reserves: CPU_IC, or one GPU's share (gpu_ic)."""
    return gpu_ic(instance_type, 1) if instances.load()[instance_type].gpu else dict(CPU_IC)


def instance_fields(instance_type: str, fallbacks: tuple[str, ...] = ()) -> dict:
    """The variant's type: InstanceType alone, or with fallbacks InstancePools by priority, the type first (SageMaker
    launches the first pool with capacity, scales out by priority and in from the lowest)."""
    if not fallbacks:
        return {"InstanceType": instance_type}
    return {"InstancePools": [{"InstanceType": t, "Priority": i} for i, t in enumerate((instance_type, *fallbacks), 1)]}


def variant_types(variant: dict) -> list[str]:
    """An endpoint config variant's instance types, by priority: its InstancePools', else its InstanceType."""
    pools = variant.get("InstancePools")
    if pools:
        return [p["InstanceType"] for p in sorted(pools, key=lambda p: p["Priority"])]
    return [variant["InstanceType"]] if variant.get("InstanceType") else []


def per_instance(instance_type: str, ic: dict | None) -> int:
    """The copies one instance runs (fill the node, 2026-10-23): its GPUs over the GPUs a copy reserves (`ic`, or
    default_ic's one), 1 on a CPU type or for a copy that reserves none. The instance bills whole, so gpubox fills
    it."""
    count = instances.gpu_count(instance_type)
    n = int((ic or default_ic(instance_type)).get("NumberOfAcceleratorDevicesRequired") or 0)  # Describe: 1.0
    return count // n if count and n else 1


def gpus_of(inp: Inputs) -> int:
    """The GPUs one copy of `inp` reserves (its IC, or default_ic's)."""
    return int((inp.ic or default_ic(inp.instance_type)).get("NumberOfAcceleratorDevicesRequired") or 0)


class ScalingBounds(NamedTuple):
    """The (min, max) copies a plan sets on its scalable target: a tuple, so callers unpack or pass it as one."""

    min: int
    max: int

    @classmethod
    def from_requests(cls, reqs: list) -> ScalingBounds:
        """The bounds of a plan's first scalable-target request that isn't a hold, a release or a delete (pure; the
        one copy of the rule), read as an untrusted doc, with the floor its hold's end at the idle tail sets when it
        has one (release_at: `gpubox idle on` keeps min copies 1 until then). (0, 1) when it names none, so a plan
        from before Task 17 prices one copy as before."""
        t = next(
            (
                r.get("request")
                for r in reqs
                if isinstance(r, dict)
                and r.get("kind") == "scalable-target"
                and not r.get("step")
                and r.get("action") != "delete"
                and isinstance(r.get("request"), dict)
            ),
            {},
        )
        at = next(
            (
                r.get("request")
                for r in reqs
                if isinstance(r, dict) and r.get("step") == "release-at" and isinstance(r.get("request"), dict)
            ),
            None,
        )
        floor = (at.get("ScalableTargetAction") or {}).get("MinCapacity") if isinstance(at, dict) else None
        number = lambda x: x if isinstance(x, int | float) and not isinstance(x, bool) else None  # noqa: E731
        lo, hi = number(t.get("MinCapacity") if floor is None else floor), number(t.get("MaxCapacity"))
        return cls(int(lo or 0), max(1, int(hi or 1)))


def instances_for(copies: int, per_instance: int) -> int:
    """The instances `copies` copies take, k a node (pure)."""
    return -(-copies // per_instance)


def models_nodes(copies_gpus: Sequence[tuple[int, int]], count: int) -> int:
    """The instances a [models] endpoint's max copies take (pure, F2): `copies_gpus` is each IC's (max copies, GPUs a
    copy reserves), `count` the instance's GPUs. Every model's copies by GPUs, but never fewer than one model's max
    copies (part D's ceiling: SageMaker may place one IC's copies an instance each). Uniform bounds give part D's
    ceiling, the max copies: the fit check keeps one copy of each within `count`."""
    by_gpus = -(-sum(c * g for c, g in copies_gpus) // count) if count else 0
    return max([by_gpus, *(c for c, _ in copies_gpus)])


def fixed(bounds: tuple[int, int], per_instance: int) -> bool:
    """A fixed count of 2 or more instances: no idle setting to change (idle.check_bounds, phases.warm_note)."""
    return bounds[0] == bounds[1] >= 2 * per_instance


RAY_ENGINES = ("ray-cpu", "ray-cuda")
# Engine containers: the engine serves the model, no app code (Task 10); SGLang's runs gpubox's adapter bundle
ENGINE_FAMILIES = ("tei", "vllm", "sglang")
# The IC's startup timeouts per engine (opinion): about three times spike V's measured IC starts on the L4 (vLLM 397 s,
# TEI CUDA 290 s; docs/spikes/te/v.json a.ic_s, c.ic_s); a Ray app's own load keeps STARTUP_S. apply's start watch
# stops a start that can't succeed at its first engine-fatal log line, so the margin bills only a real hang.
STARTUP_BY_ENGINE = {"vllm": 1200, "tei": 900, "ray": STARTUP_S}
# How long the start watch waits past the IC's own startup timeout (interfaces 5.9; ic_deadline)
IC_MARGIN_S = 300


def ic_deadline(ic_req: dict) -> int:
    """How long the IC wait runs per attempt: both container startup timeouts, which may run one after the other (the
    download, then the health check: deployment spec 12.3, ruling R6), plus IC_MARGIN_S. One formula for apply's start
    watch, reconcile's busy fix and consent's start bound."""
    params = ic_req["request"]["Specification"].get("StartupParameters", {})
    return (
        int(params.get("ModelDataDownloadTimeoutInSeconds", STARTUP_S))
        + int(params.get("ContainerStartupHealthCheckTimeoutInSeconds", STARTUP_S))
        + IC_MARGIN_S
    )


def start_bound_min(seconds: int) -> int:
    """Whole minutes of a start bound, rounded up: the one rounding for consent's card and reconcile's busy text."""
    return -(-seconds // 60)


# The target-tracking TargetValue, in-flight requests per copy (perf study 2.4): TEI's is Baseten's starting point,
# a Ray app's today's; vLLM's comes from its sizing (sizing.target).
# A Ray app's is PS4's: 2 in flight per copy (its max_ongoing_requests is 1.5 x that; a generation app's is 4, so its
# calls wait in the replica: RT3-A), or 8 when plan turns Serve's dynamic batching on (planners.ray_batches).
TARGET_BY_ENGINE = {"tei": 12.0, "ray": 2.0}
# Research change 17 (MinMemoryRequiredInMb stays M0's, not raised), and the Ray adapter's own deadline 2 s inside
# SageMaker's 60 s (R68, spike R2 (ii)): at 58 s it answers 504 {"error": "Request timeout"}, which the smoke reads as
# still starting (invoke.errors.STILL_STARTING). Serve then drops the request's model call only if it is still
# queued: a call already running on the model thread goes on, and the calls queued behind it wait for it. The stubs'
# deadline (max_time, 55 s, counted from the call's arrival at the replica: stubs.started_at, final review RT-3) stops
# it at its next generate step after that, so a call that waited for the model thread runs only what is left; each
# later window of a long-form speech decoder still runs one encoder pass. A generation app's calls wait in the
# replica, where that stamp sees them (max_ongoing_requests 4, max_queued_requests 1: final re-review RT3-A); only the
# one call Serve's own queue holds waits unstamped. The
# image's default of 300 s would hold the caller as long.
RAY_ENV = {"RAY_prestart_worker_first_driver": "0", "RAYSERVE_BACKEND_TIMEOUT": "58"}
# A secret-like env name: main's substring rule (token, secret, password, api key, credential anywhere in the name,
# so run-together HFTOKEN, APITOKEN, SECRETKEY or DBPASSWORD stay secrets) minus three benign shapes it took:
# `token` before `s` or `iz` (MAX_TOKENS, a count; TOKENIZERS_PARALLELISM) and `secret` before `ary`. A private key
# is added. A plural `..._TOKENS` list of secrets passes the name rule; SECRET_VALUE still sees token-shaped values.
SECRET_ENV = re.compile(r"(?i)token(?!s|iz)|secret(?!ary)|passw(?:or)?d|api[_-]?key|private[_-]?key|credential")
SECRET_VALUE = re.compile("|".join(SECRET_SHAPES))  # bundle.SECRET_SHAPES: the bundle scan's token shapes, as str
DELETE_ORDER = ("alarm", "scaling-policy", "scheduled-action", "scalable-target", "inference-component")
SCALING_KINDS = ("scalable-target", "scaling-policy", "alarm")
# The deploy's scalable target by default: scale to zero, at most one copy (a config's max raises it, k copies an
# instance). start's cap lifts max copies back to MAX_COPIES; the hold and the release change min copies only, so
# nothing else restates these.
MIN_COPIES, MAX_COPIES = 0, 1
PREFIX_AWARE = "prefix-aware"  # the one config.ROUTINGS value that carries parameters
ROUTING = {
    "least-outstanding": "LEAST_OUTSTANDING_REQUESTS",
    "random": "RANDOM",
    PREFIX_AWARE: "PREFIX_AWARE",
}
# PREFIX_AWARE's two parameters, which gpubox derives rather than offering as knobs (one best setup, human
# 2026-10-27). PrefixLength (1024-65536) is how much of the request is hashed to pick a copy: bytes of the
# InvokeEndpoint body, or characters of the message text on the OpenAI-compatible route. AWS's own example is 4096,
# which is about a thousand tokens: enough to cover a system prompt or a RAG preamble, and short enough that a
# growing multi-turn history still hashes the same for its first turns. Nothing gpubox can read tells it how long a
# person's shared prefix is, so this is the documented middle rather than a guess dressed as a calculation.
PREFIX_LENGTH = 4096
# ConcurrencyThreshold (1-1024) is where affinity gives way to load: at this many in flight on the chosen copy, the
# request goes to a less busy one. Derived from the copy's own target-tracking TargetValue (`target`, in-flight per
# copy) at the same 1.5x headroom Ray's max_ongoing_requests already uses over that target, so overflow begins above
# the concurrency autoscaling holds a copy at, not at it. At the target itself, affinity would be abandoned at the
# normal operating point and the strategy would do nothing.
THRESHOLD_HEADROOM = 1.5


def prefix_aware_config(target: float) -> dict:
    """PREFIX_AWARE's PrefixAwareRoutingConfig (pure): the fixed prefix length, and the threshold derived from the
    copy's in-flight target, clamped to the API's 1-1024."""
    return {
        "PrefixLength": PREFIX_LENGTH,
        "ConcurrencyThreshold": min(1024, max(1, math.ceil(target * THRESHOLD_HEADROOM))),
    }


# k > 1: fill one instance first. SageMaker refuses BINPACK without AvailabilityZoneBalance ("Member must not be
# null", the p4d T2 of 2026-10-23) though botocore marks it optional; PERMISSIVE only tries to balance zones
PACKED = {"PlacementStrategy": "BINPACK", "AvailabilityZoneBalance": {"EnforcementMode": "PERMISSIVE"}}
GUARD_PER_MIN = 600.0  # PS8 (tests/spike/perf/test_ps8.py:38): InvocationsPerCopy per copy per minute; it held 2 copies
# The endpoint config's MetricsConfig (botocore: CreateEndpointConfig.MetricsConfig), on by default (human 2026-11-09,
# spec 2026-11-09-log-retention-and-endpoint-metrics): enhanced metrics (per-instance, per-container and per-GPU
# dimensions) and detailed observability (the container's Prometheus metrics, per-GPU and host metrics, IC placement).
# [metrics] detailed = false sends METRICS_OFF: both said false, since SageMaker's default for a new config is
# detailed on. Either is in the config's name, so in the plan hash, and a change of it is a new endpoint config.
METRICS_CONFIG = {
    "EnableEnhancedMetrics": True,
    "EnableDetailedObservability": True,
    "MetricPublishFrequencyInSeconds": 60,
}
METRICS_OFF = {"EnableEnhancedMetrics": False, "EnableDetailedObservability": False}


@dataclass(frozen=True)
class Extra:
    """One [weights.<name>] repo as plan pinned it (part C): staged on its own, copied under the one prefix as
    gpubox-extra/<name>/."""

    name: str
    repo: str
    sha: str
    files: tuple[tuple[str, int], ...]  # (file, Hub bytes) staged
    oids: tuple[tuple[str, str], ...]  # (file, Hub oid)
    model_files: tuple[str, ...] = ()
    gated: bool = False  # gated or private on the Hub: read with the person's own login
    code: bool = False  # a [code_repos] repo (spec E2): its .py alone, named in GPUBOX_CODE_OF by repo, not by name

    @property
    def prefix(self) -> str:
        return weights_prefix(self.repo, self.sha, code=True, files=self.model_files)


@dataclass(frozen=True)
class Inputs:
    deployment: str
    app: str
    model: str
    revision: str  # the commit sha
    instance_type: str
    engine: Engine
    bucket: str
    runtime_role_arn: str
    weights_files: tuple[str, ...]
    bundle_sha256: str | None  # the app's code bundle (every Ray app has one)
    bundle_files: tuple[str, ...] = ()
    env: dict = field(default_factory=dict)  # an engine's env (engine_env); for Ray, what plan adds (_container)
    isolated: bool = False  # EnableNetworkIsolation on the Model and the endpoint config: no egress
    ic: dict | None = None  # ComputeResourceRequirements; None: default_ic (CPU_IC, or one GPU's share)
    startup_s: int = STARTUP_S  # ModelDataDownloadTimeout and ContainerStartupHealthCheckTimeout
    target: float = 5.0  # the target-tracking TargetValue: in-flight requests per copy (perf study 2.4)
    bundle_file_sha256: tuple[tuple[str, str], ...] = ()  # (file, sha256): consent's diff against what's deployed
    weights_oids: tuple[tuple[str, str], ...] = ()  # (file, Hub oid): the apply checks each staged file (G10)
    # (file, bytes) from the Hub listing plan read: staging refuses a file the disk can't take before its download
    weights_sizes: tuple[tuple[str, int], ...] = ()
    # sources.request_fields: a folder or an s3:// prefix staging reads instead of the Hub, with its region and keys
    weights_source: dict = field(default_factory=dict)
    wake: str = WAKE_DEFAULT  # "start": no wake path; "traffic": the wake policy and its alarm (P6 design 3.6)
    warm_s: int | None = None  # the warm window; None: none (traffic wake with warm = "none", or idle = "off")
    user_env: dict = field(default_factory=dict)  # the [env] table, rendered after gpubox's own env, never over it
    entrypoint: str | None = None  # SM_RAYSERVE_APP; None: the image runs config.yaml, else deployment:app
    code_dir: str = "app"  # the bundled directory under the app dir; in the bundle request only when not app
    deps: tuple[str, int, str] | None = None  # the vendored deps: (artifact sha256, bytes, gpubox.lock entry's sha256)
    model_files: tuple[str, ...] = ()  # gpubox.toml model_files: the globs that chose the staged files
    weights_left_out: tuple[str, ...] = ()  # the weight formats those globs leave out (plan's card names them)
    # Task 15: the digest (ship.model_dir.ModelDirSpec.digest) of a v 3 Ray app's one S3 prefix, which is then the Model's only
    # data source; None: the bundle, weights and deps ride as separate sources (v1, v2, library callers)
    one_prefix: str | None = None
    # M1c Task 11b: deploy --from-run's run output (train.RunSource): its prefix and each file's (name, ETag), copied
    # under the one prefix as gpubox-run/ (R19); None: no run
    run_prefix: str | None = None
    run_files: tuple[tuple[str, str], ...] = ()
    min_copies: int = MIN_COPIES  # the scalable target's MinCapacity: config.bounds(cfg)[0]
    max_copies: int = MAX_COPIES  # its MaxCapacity: config.bounds(cfg)[1]; per_instance copies fill an instance
    # the deployed endpoint config's MaxInstanceCount (the ledger's instance_ceiling setting); None: a first deploy.
    # A redeploy that lowers max_copies keeps it, so the endpoint config (and its name) stay the same (review E-6)
    instance_ceiling: int | None = None
    routing: str = "least-outstanding"  # config.ROUTINGS: the variant's RoutingStrategy
    surge: int = 0  # Task 17A: SURGE when the quota allows max + 1 instances (plan_deploy), else 0
    idle_after_s: int | None = None  # [scale] idle_after (config.AppConfig.idle_after_s): the idle pair at any k
    extras: tuple[Extra, ...] = ()  # [weights.<name>] (part C): under the one prefix only
    # Part D: a [models] deployment's slot (0: the main model's), and the extra models' own renders, each a slot >= 1
    slot: int | None = None
    models: tuple[Inputs, ...] = ()
    # [logs] retention_days: its log groups made first, tagged, with this retention; None: none made (a stack before
    # aws.LOGS_MIN_VERSION, whose groups SageMaker makes and never expire)
    log_retention_days: int | None = None
    metrics: bool = True  # [metrics] detailed: METRICS_CONFIG, else METRICS_OFF
    partitions: tuple[str, ...] = ()  # MIG: each GPU's AcceleratorPartitionLayouts types; (): whole GPUs, as before
    # instance pools (spike 2026-11-17): the fallback types after instance_type, by priority; (): InstanceType alone
    fallbacks: tuple[str, ...] = ()

    @property
    def per_instance(self) -> int:
        """The copies one instance runs (per_instance); 1 in a [models] deployment, whose copies share it."""
        return 1 if self.slot is not None else per_instance(self.instance_type, self.ic)

    @property
    def code(self) -> bool:
        """Whether the model dir may hold the repo's code files: only a Ray app's (R53; weights_prefix)."""
        return self.engine.family not in {*ENGINE_FAMILIES, "image"}


def ic_settings(family: str, accelerator: str, vllm_target: int) -> tuple[int, float]:
    """(Inputs.startup_s, Inputs.target) for an engine family: each family's startup timeout, and vLLM's sized target
    on a GPU (sizing.target), else the family's. `accelerator` is the instance's; a GPU copy's IC is gpu_ic."""
    if family == "vllm" and accelerator == "gpu":
        return STARTUP_BY_ENGINE["vllm"], float(vllm_target)
    return STARTUP_BY_ENGINE.get(family, STARTUP_S), TARGET_BY_ENGINE.get(family, 5.0)


CODE_FREE = "-nocode"  # the staging of a revision without the files an engine image runs as code (R53)


FILES_TAG = "-files-"  # a model_files selection's own staging, keyed by its globs (Task 8)


def selection_tag(files: Sequence[str]) -> str:
    """'' for the default selection; else -files-<16 hex>, the globs' sorted, de-duplicated digest: two selections of
    one revision never share (and grow) one prefix, and the same globs in any order do."""
    return FILES_TAG + ids.content_hash(sorted(set(files)))[:16] if files else ""


def extras_env(extras: Sequence[Extra], root: str) -> dict[str, str]:
    """GPUBOX_WEIGHTS_OF (part C): each [weights.<name>]'s folder under `root`, and GPUBOX_CODE_OF (spec E2): each
    [code_repos] repo's, by repo; each only when there is one, so no other render moves."""
    w = {e.name: f"{root}/{e.name}" for e in extras if not e.code}
    c = {e.repo: f"{root}/{e.name}" for e in extras if e.code}
    return {
        **({"GPUBOX_WEIGHTS_OF": json.dumps(w, separators=(",", ":"))} if w else {}),
        **({"GPUBOX_CODE_OF": json.dumps(c, separators=(",", ":"))} if c else {}),
    }


def weights_prefix(model: str, sha: str, *, code: bool = True, files: Sequence[str] = ()) -> str:
    """The revision's content-addressed weights. An engine's (code=False, ship.weights.select) has a prefix of its own,
    so a Ray app's staging of the same revision, which keeps the repo's *.py and requirements, never reaches it. A
    model_files selection (`files`) has a prefix of its own too (selection_tag): in a shared one, reuse_verdict would
    restage one selection's files beside another's, and each S3Prefix channel would copy both at every start."""
    return f"weights/{ids.app_dir_name(model)}/{sha}{'' if code else CODE_FREE}{selection_tag(files)}/"


TRAINING_LOG_GROUP = "/aws/sagemaker/TrainingJobs"  # shared by every training job; a job's streams are "<job>/..."
TRIAL_SUFFIX = "-aws-training-job"  # SageMaker names a job's trial component "<job>-aws-training-job"


SLOTS = 4  # a [models] deployment's slots: m0 (the main model, and the endpoint) and the extras' m1..m3


@dataclass(frozen=True)
class ResourceNames:
    """This deployment's AWS names (of). A [models] deployment's slot has its own: every name is gpubox-<dep>-m<slot>,
    the endpoint gpubox-<dep>-m0; a single model's are gpubox-<dep>, as ever."""

    endpoint: str
    ic: str
    resource_id: str
    tt_policy: str
    guard_policy: str
    wake_policy: str
    alarm: str
    idle_policy: str
    idle_alarm: str
    warm_until: str
    warm_until_2: str
    idle_from: str
    log_groups: tuple[str, str]

    @classmethod
    def of(cls, dep: str, slot: int | None = None) -> ResourceNames:
        """`slot`: a [models] deployment's (part D); None: a single model's names."""
        base = ids.endpoint_name(dep) if slot is None else f"gpubox-{dep}-m{slot}"
        endpoint = base if slot is None else f"gpubox-{dep}-m0"
        return cls(
            endpoint=endpoint,
            ic=base,
            resource_id=f"inference-component/{base}",
            tt_policy=f"{base}-tt",
            guard_policy=f"{base}-guard",
            wake_policy=f"{base}-wake",
            alarm=f"{base}-wake-alarm",
            idle_policy=f"{base}-idle",
            idle_alarm=f"{base}-idle-alarm",
            warm_until=f"{base}-warm-until",
            warm_until_2=f"{base}-warm-until-2",
            idle_from=f"{base}-idle-from",
            log_groups=(f"/aws/sagemaker/Endpoints/{endpoint}", f"/aws/sagemaker/InferenceComponents/{base}"),
        )

    def policy_of(self, action: str) -> str | None:
        """The scaling policy whose live ARN an alarm action placeholder (WAKE_POLICY_ARN, IDLE_POLICY_ARN) stands
        for, which apply fills in; None for any other action."""
        return {WAKE_POLICY_ARN: self.wake_policy, IDLE_POLICY_ARN: self.idle_policy}.get(action)


def slot_of(dep: str, name: str) -> int | None:
    """The [models] slot a per-IC name (or its scalable target's) belongs to, else None (pure)."""
    m = re.search(rf"gpubox-{re.escape(dep)}-m([0-{SLOTS - 1}])(?![0-9a-z])", name)
    return int(m[1]) if m else None


def live_slots(dep: str, made: Iterable[tuple[str, str]]) -> Sequence[int | None]:
    """The slots whose IC `made` (ledger (kind, name) pairs) holds, in order; [None] for a single-model deployment.
    The m0 endpoint counts too: a [models] deploy can fail before its first IC."""
    found = {slot_of(dep, name) for kind, name in made if kind in {"inference-component", "endpoint"}}
    return sorted(s for s in found if s is not None) or [None]


def is_multi(reqs: Sequence[dict], dep: str) -> bool:
    """Whether a plan's requests name [models] slots (session_policy's variant, pure)."""
    return any(
        slot_of(dep, str(r.get("name", ""))) is not None
        or slot_of(dep, str((r.get("request") or {}).get("ResourceId", ""))) is not None
        for r in reqs
    )


def _entry(kind: str, name: str, api: str, request: dict, action: str = "create") -> dict:
    return {"kind": kind, "name": name, "action": action, "api": api, "request": request}


def _named(dep: str, body: dict) -> str:
    return ids.model_name(dep, {k: v for k, v in body.items() if k != "Tags"})


def _add_user_env(env: dict, user_env: Mapping[str, str]) -> None:
    """`[env]` after gpubox's own names, never over them (Task 4). config refuses every name gpubox sets first
    (RESERVED_ENV_NAMES; an image's IMAGE_ENV_NAMES, Task 13), so a clash here is a library caller's bug."""
    clash = sorted(set(user_env) & set(env))
    if clash:
        raise ValueError(f"[env] sets gpubox's own {', '.join(clash)}")
    env |= dict(user_env)


def _container(inp: Inputs) -> dict:
    weights = (
        f"s3://{inp.bucket}/{weights_prefix(inp.model, inp.revision, code=inp.code, files=inp.model_files)}"
        if inp.model
        else ""
    )
    if inp.engine.family == "sglang":
        # gpubox's adapter bundle at /opt/ml/model (engine_env.SGLANG_PLUGIN), the code-free weights on their channel
        # (GPUBOX_WEIGHTS), as an own image's [code] (spec 3.3)
        if not inp.bundle_sha256:
            raise ValueError("an sglang copy runs gpubox's adapter bundle")
        return {
            "Image": inp.engine.uri,
            "Environment": dict(inp.env),
            "ModelDataSource": {
                "S3DataSource": {
                    "S3Uri": f"s3://{inp.bucket}/bundles/{inp.bundle_sha256}.tar.gz",
                    "S3DataType": "S3Object",
                    "CompressionType": "Gzip",
                }
            },
            "AdditionalModelDataSources": [
                {
                    "ChannelName": "weights",
                    "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
                }
            ],
        }
    if inp.engine.family in ENGINE_FAMILIES:
        # The weights are the primary data source: SageMaker puts an uncompressed S3Prefix at /opt/ml/model (M0 (g),
        # (j)), where SM_VLLM_MODEL and HF_MODEL_ID point. No bundle, no AdditionalModelDataSources.
        return {
            "Image": inp.engine.uri,
            "Environment": dict(inp.env),
            "ModelDataSource": {
                "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}
            },
        }
    if inp.engine.family == "image":
        env = {
            **({"GPUBOX_MODEL_ID": inp.model, "GPUBOX_REVISION": inp.revision} if inp.model else {}),
            **({"HF_HUB_OFFLINE": "1"} if inp.isolated else {}),
        }
        out: dict[str, Any] = {"Image": inp.engine.uri, "Environment": env}
        if inp.bundle_sha256:  # [code] dir: the bundle at /opt/ml/model, the weights on their channel (spec 3.3)
            out["ModelDataSource"] = {
                "S3DataSource": {
                    "S3Uri": f"s3://{inp.bucket}/bundles/{inp.bundle_sha256}.tar.gz",
                    "S3DataType": "S3Object",
                    "CompressionType": "Gzip",
                }
            }
            if inp.model:
                env["GPUBOX_WEIGHTS"] = WEIGHTS_MOUNT
                out["AdditionalModelDataSources"] = [
                    {
                        "ChannelName": "weights",
                        "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
                    }
                ]
        elif inp.model:  # the common case: the weights are the primary source at /opt/ml/model
            env["GPUBOX_WEIGHTS"] = "/opt/ml/model"
            out["ModelDataSource"] = {
                "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}
            }
        _add_user_env(env, inp.user_env)  # Task 4's one rule: after gpubox's own names, a clash refused
        return out
    if inp.engine.key in RAY_ENGINES:
        if not inp.bundle_sha256:
            raise ValueError("Ray apps need a code bundle")
        if inp.deps and not inp.one_prefix:  # only a v 3 Ray app vendors, and it always has the one prefix (Task 15)
            raise ValueError("vendored deps ride the model's one prefix: set one_prefix")
        gpu = instances.load()[inp.instance_type].gpu
        reserved = inp.ic or default_ic(inp.instance_type)
        env = {
            **(
                {
                    "GPUBOX_MODEL_ID": inp.model,
                    "GPUBOX_REVISION": inp.revision,
                    "GPUBOX_WEIGHTS": f"/opt/ml/model/{model_dir.WEIGHTS}" if inp.one_prefix else WEIGHTS_MOUNT,
                }
                if inp.model
                else {}  # a blank app (init --blank) has no model: nothing to read, nothing mounted
            ),
            # The IC gives a GPU copy the devices it reserves; the app's Ray replica asks for them (num_gpus),
            # since Ray hides GPUs from an actor that asks for none.
            **({"GPUBOX_GPUS": str(reserved["NumberOfAcceleratorDevicesRequired"])} if gpu else {}),
            # The IC's reserved cores: the replica's Ray num_cpus and torch's threads on its model thread (PS4).
            "GPUBOX_CPUS": str(reserved["NumberOfCpuCoresRequired"]),
            **RAY_ENV,
            # No egress (EnableNetworkIsolation): the Hub library is told so, and never waits on a connection that
            # can't open (Task 16); an app with the network keeps the library's default.
            **({"HF_HUB_OFFLINE": "1"} if inp.isolated else {}),
            **inp.env,  # plan's: GPUBOX_BATCH (planners.engine_render)
        }
        if inp.entrypoint:
            env["SM_RAYSERVE_APP"] = inp.entrypoint
        if inp.extras:  # part C: only the one prefix holds them
            if not inp.one_prefix:
                raise ValueError("[weights] ride the model's one prefix: set one_prefix")
            env |= extras_env(inp.extras, f"/opt/ml/model/{model_dir.EXTRA}")
        _add_user_env(env, inp.user_env)  # after every name gpubox sets, so a clash with any of them is refused
        if (
            inp.one_prefix
        ):  # Task 15: the app's files, the weights and the deps under one S3Prefix: nothing else, so cached
            if inp.deps:
                env["PYTHONPATH"] = f"/opt/ml/model/{model_dir.DEPS}"
            if inp.run_prefix:
                env["GPUBOX_RUN"] = f"/opt/ml/model/{model_dir.RUN}"
            return {
                "Image": inp.engine.uri,
                "Environment": env,
                "ModelDataSource": {
                    "S3DataSource": {
                        "S3Uri": f"s3://{inp.bucket}/{model_dir.prefix(inp.one_prefix)}",
                        "S3DataType": "S3Prefix",
                        "CompressionType": "None",
                    }
                },
            }
        out: dict[str, Any] = {
            "Image": inp.engine.uri,
            "Environment": env,
            "ModelDataSource": {
                "S3DataSource": {
                    "S3Uri": f"s3://{inp.bucket}/bundles/{inp.bundle_sha256}.tar.gz",
                    "S3DataType": "S3Object",
                    "CompressionType": "Gzip",
                }
            },
        }
        if inp.model:
            out["AdditionalModelDataSources"] = [
                {
                    "ChannelName": "weights",
                    "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
                }
            ]
        return out
    raise ValueError(f"no container render for engine {inp.engine.key}")


def log_group_request(name: str, days: int, tags: list[dict]) -> dict:
    """One of the deployment's log groups ([logs], spec 2026-11-09): CreateLogGroup with its tags, and the retention
    apply puts after it (`retention_days`, in the entry, so hashed). reconcile marks it `update` when it exists with
    another retention (only the retention is put), `none` with this one."""
    request = {"logGroupName": name, "tags": {t["Key"]: t["Value"] for t in tags}}
    return {**_entry("log-group", name, "logs:CreateLogGroup", request), "retention_days": days}


def blob_requests(inp: Inputs) -> list[dict]:
    """The blob entries a deploy or a training run stages, in order: the weights, then the model dir or the bundle. The
    weights' file list (a Hub repo the project names) takes the bundle's name caps (Task 17 re-review N2-1) and its
    file count cap, MAX_FILES (N3-1)."""
    from gpubox.escape import shown
    from gpubox.ship.bundle import check_names

    check_names(inp.weights_files, code="weights-too-large", what=f"the weights of {shown(inp.model)}")
    dep = inp.deployment
    out: list[dict] = []
    if inp.model:  # a blank app (init --blank) stages no weights
        prefix = weights_prefix(inp.model, inp.revision, code=inp.code, files=inp.model_files)
        out.append(
            _entry(
                "weights",
                f"s3://{inp.bucket}/{prefix}",
                "s3:StageWeights",
                {
                    "Bucket": inp.bucket,
                    "Prefix": prefix,
                    "Repo": inp.model,
                    "Revision": inp.revision,
                    "Files": list(inp.weights_files),
                    "Oids": dict(inp.weights_oids),
                    "Sizes": dict(inp.weights_sizes),
                    "Lease": lease_key(prefix, dep),
                    **inp.weights_source,
                    **(
                        {"Globs": list(inp.model_files), "LeftOut": list(inp.weights_left_out)}
                        if inp.model_files
                        else {}
                    ),
                },
            )
        )
    for e in inp.extras:
        check_names([f for f, _ in e.files], code="weights-too-large", what=f"the weights of {shown(e.repo)}")
        out.append(
            _entry(
                "weights",
                f"s3://{inp.bucket}/{e.prefix}",
                "s3:StageWeights",
                {
                    "Bucket": inp.bucket,
                    "Prefix": e.prefix,
                    "Repo": e.repo,
                    "Revision": e.sha,
                    "Files": [f for f, _ in e.files],
                    "Oids": dict(e.oids),
                    "Sizes": dict(e.files),
                    "Lease": lease_key(e.prefix, dep),
                    "Name": e.name,
                },
            )
        )
    if inp.one_prefix:
        mkey = model_dir.prefix(inp.one_prefix)
        out.append(
            _entry(
                "model-dir",
                f"s3://{inp.bucket}/{mkey}",
                "s3:BuildModelPrefix",
                {
                    "Bucket": inp.bucket,
                    "Prefix": mkey,
                    "Bundle": inp.bundle_sha256,
                    "BundleFiles": list(inp.bundle_files),
                    "FileSha256": dict(inp.bundle_file_sha256),
                    "Deps": inp.deps[0] if inp.deps else None,
                    "DepsLock": inp.deps[2] if inp.deps else None,
                    "Weights": weights_prefix(inp.model, inp.revision, code=inp.code, files=inp.model_files)
                    if inp.model
                    else None,
                    "Files": list(inp.weights_files),
                    "Oids": dict(inp.weights_oids),
                    "Lease": lease_key(mkey, dep),
                    **({"Dir": inp.code_dir} if inp.code_dir != "app" else {}),
                    **({"Run": inp.run_prefix, "RunFiles": [list(x) for x in inp.run_files]} if inp.run_prefix else {}),
                    **(
                        {
                            "Extras": [
                                {"Name": e.name, "Weights": e.prefix, "Files": [f for f, _ in e.files]}
                                for e in inp.extras
                            ]
                        }
                        if inp.extras
                        else {}
                    ),
                },
            )
        )
    elif inp.bundle_sha256:
        key = f"bundles/{inp.bundle_sha256}.tar.gz"
        out.append(
            _entry(
                "bundle",
                f"s3://{inp.bucket}/{key}",
                "s3:PutObject",
                {
                    "Bucket": inp.bucket,
                    "Key": key,
                    "Sha256": inp.bundle_sha256,
                    "Files": list(inp.bundle_files),
                    "FileSha256": dict(inp.bundle_file_sha256),
                    "Lease": lease_key(key, dep),
                    **({"Dir": inp.code_dir} if inp.code_dir != "app" else {}),
                },
            )
        )
    return out


def deploy_requests(inp: Inputs) -> list[dict]:
    """Every request a fresh deploy makes, in apply order, all `create` but the warm window's puts (`update`, last).
    `reconcile` then marks what exists. The weights and bundle entries carry this deployment's lease key
    (ship.leases), so consent covers the lease PUT. With wake = "start" (the default) there is no wake policy and no
    wake alarm, so a call at 0 copies can't start spend; the scalable target and target tracking stay (design 3.6).
    With `models` (part D): every Model, then the log groups, the one endpoint config and endpoint (the main model's),
    then each IC's block in slot order; the ceiling is max copies plus the surge (k = 1)."""
    if not inp.models:
        return _one(inp)
    parts = [_one(x) for x in (inp, *inp.models)]
    cut = [next(i for i, r in enumerate(part) if r["kind"] == "inference-component") for part in parts]
    blobs = {r["name"]: r for part, i in zip(parts, cut, strict=True) for r in part[:i] if r["kind"] in BLOB_KINDS}
    logs = {r["name"]: r for part, i in zip(parts, cut, strict=True) for r in part[:i] if r["kind"] == "log-group"}
    shared = [r for r in parts[0][: cut[0]] if r["kind"] in {"endpoint-config", "endpoint"}]
    models = [next(r for r in part if r["kind"] == "model") for part in parts]
    return [
        *blobs.values(),
        *models,
        *logs.values(),
        *shared,
        *(r for part, i in zip(parts, cut, strict=True) for r in part[i:]),
    ]


def _one(inp: Inputs) -> list[dict]:
    """deploy_requests for one model: its blobs, Model, log groups, endpoint config, endpoint, then its IC block."""
    out = blob_requests(inp)
    dep, n, tags = inp.deployment, ResourceNames.of(inp.deployment, inp.slot), ids.aws_tags(inp.app, inp.deployment)
    iso = {"EnableNetworkIsolation": True} if inp.isolated else {}  # in both bodies, so in both names (hashes)
    container = _container(inp)
    model: dict[str, Any] = {
        "ExecutionRoleArn": inp.runtime_role_arn,
        "PrimaryContainer": container,
        **iso,
        "Tags": tags,
    }
    model = {"ModelName": _named(dep, model), **model}
    # k copies fill an instance, so the instances max copies take are the ceiling. A live endpoint keeps its ceiling
    # while they fit under it (Task 17); a new one, or a max above it (a replace, d1), gets them plus the surge
    # instance, when the quota allows it (Task 17A)
    ami = images.ami_for(inp.engine, inp.instance_type)[0]  # by family: Ray CUDA's gpu-3-1 isn't on p6, g7 or g7e
    k = inp.per_instance
    nodes = (
        models_nodes([(x.max_copies, gpus_of(x)) for x in (inp, *inp.models)], instances.gpu_count(inp.instance_type))
        if inp.models
        else instances_for(inp.max_copies, k)
    )
    ceiling = (
        inp.instance_ceiling
        if inp.instance_ceiling is not None and nodes <= inp.instance_ceiling
        else nodes + inp.surge
    )
    variant: dict[str, Any] = {
        "VariantName": VARIANT,
        **instance_fields(inp.instance_type, inp.fallbacks),
        "InitialInstanceCount": 1,
        "ManagedInstanceScaling": {
            "Status": "ENABLED",
            "MinInstanceCount": 0,
            "MaxInstanceCount": ceiling,
            "ScaleInPolicy": {"Strategy": "IDLE_RELEASE"},
        },
        "RoutingConfig": {
            "RoutingStrategy": ROUTING[inp.routing],
            # the API takes this sub-object for PREFIX_AWARE only, and refuses it beside another strategy
            **({"PrefixAwareRoutingConfig": prefix_aware_config(inp.target)} if inp.routing == PREFIX_AWARE else {}),
        },
    }
    if ami:
        variant["InferenceAmiVersion"] = ami
    if inp.partitions:  # every GPU of every instance cut the same way, fixed for the endpoint's life
        variant["AcceleratorPartitionLayouts"] = [{"AcceleratorPartitionTypes": list(inp.partitions)}]
    config: dict[str, Any] = {
        "ExecutionRoleArn": inp.runtime_role_arn,
        "ProductionVariants": [variant],
        **iso,
        # before _named, so the config's name (and the plan hash) carries it; off is sent (SageMaker's default is on)
        "MetricsConfig": dict(METRICS_CONFIG if inp.metrics else METRICS_OFF),
        "Tags": tags,
    }
    config = {"EndpointConfigName": _named(dep, config), **config}
    ic = {
        "InferenceComponentName": n.ic,
        "EndpointName": n.endpoint,
        "VariantName": VARIANT,
        "Specification": {
            "ModelName": model["ModelName"],
            "ComputeResourceRequirements": dict(inp.ic or default_ic(inp.instance_type)),
            "StartupParameters": {
                "ModelDataDownloadTimeoutInSeconds": inp.startup_s,
                "ContainerStartupHealthCheckTimeoutInSeconds": inp.startup_s,
            },
            # Off, said: with the cache an update in place lost the old copy at once (spike K2), and left out,
            # SageMaker turned it on by itself for a vLLM IC on p4d (the vLLM T2 of 2026-10-18). Not with
            # AdditionalModelDataSources (v1/v2 bundles): SageMaker refuses caching there (Task 8), and False is untested
            **({} if "AdditionalModelDataSources" in container else {"DataCacheConfig": {"EnableCaching": False}}),
            **({"SchedulingConfig": PACKED} if k > 1 else {}),  # fill one instance first
        },
        "RuntimeConfig": {"CopyCount": min(inp.max_copies, max(k, inp.min_copies))},
        "Tags": tags,
    }
    target = {"ServiceNamespace": "sagemaker", "ResourceId": n.resource_id, "ScalableDimension": DIM}
    # With the idle pair (k > 1, or idle_after set) target tracking only scales out, so the all-at-once scale-in is the
    # only scale-in. Application Auto Scaling takes the policy with the largest capacity, so target tracking's one copy
    # fewer beat its 0 (the p4d T2's run 3, 2026-10-23: 8 -> 3 a copy every 6 min while the idle alarm stayed in ALARM)
    periods = idle_periods(inp)
    scale_in = {"DisableScaleIn": True} if periods is not None else {}
    wake_path = [
        _entry(
            "scaling-policy",
            n.wake_policy,
            "application-autoscaling:PutScalingPolicy",
            {
                "PolicyName": n.wake_policy,
                **target,
                "PolicyType": "StepScaling",
                "StepScalingPolicyConfiguration": {
                    "AdjustmentType": "ChangeInCapacity",
                    "MetricAggregationType": "Maximum",
                    "Cooldown": 60,
                    "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": k}],
                },
            },
        ),
        _entry(
            "alarm",
            n.alarm,
            "cloudwatch:PutMetricAlarm",
            {
                "AlarmName": n.alarm,
                "MetricName": "NoCapacityInvocationFailures",
                "Namespace": "AWS/SageMaker",
                "Dimensions": [{"Name": "InferenceComponentName", "Value": n.ic}],
                "Statistic": "Sum",
                "Period": 60,
                "EvaluationPeriods": 1,
                "Threshold": 1,
                "ComparisonOperator": "GreaterThanOrEqualToThreshold",
                "TreatMissingData": "missing",
                "AlarmActions": [WAKE_POLICY_ARN],
                "Tags": tags,
            },
        ),
    ]
    out += [
        _entry("model", model["ModelName"], "sagemaker:CreateModel", model),
        # before the endpoint and the IC, so SageMaker never makes them untagged and never-expiring
        *(log_group_request(g, inp.log_retention_days, tags) for g in n.log_groups if inp.log_retention_days),
        _entry("endpoint-config", config["EndpointConfigName"], "sagemaker:CreateEndpointConfig", config),
        _entry(
            "endpoint",
            n.endpoint,
            "sagemaker:CreateEndpoint",
            {"EndpointName": n.endpoint, "EndpointConfigName": config["EndpointConfigName"], "Tags": tags},
        ),
        _entry("inference-component", n.ic, "sagemaker:CreateInferenceComponent", ic),
        _entry(
            "scalable-target",
            n.resource_id,
            "application-autoscaling:RegisterScalableTarget",
            {
                **target,
                "MinCapacity": inp.min_copies,
                "MaxCapacity": inp.max_copies,
                "Tags": {t["Key"]: t["Value"] for t in tags},
            },
        ),
        _entry(
            "scaling-policy",
            n.tt_policy,
            "application-autoscaling:PutScalingPolicy",
            {
                "PolicyName": n.tt_policy,
                **target,
                "PolicyType": "TargetTrackingScaling",
                "TargetTrackingScalingPolicyConfiguration": {
                    "TargetValue": inp.target,
                    "ScaleInCooldown": 300,
                    "ScaleOutCooldown": 60,
                    **scale_in,
                    "PredefinedMetricSpecification": {
                        "PredefinedMetricType": "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution"
                    },
                },
            },
        ),
        *([guard_policy(n, target, scale_in)] if inp.max_copies > 1 and inp.min_copies != inp.max_copies else []),
        *(wake_path if inp.wake == "traffic" else []),
        *(idle_release(n, target, tags, periods) if periods is not None else []),
        *window_requests(dep, inp.warm_s, inp.slot),
        *tail_hold(dep, inp.min_copies, held=min(k, inp.max_copies), slot=inp.slot),
    ]
    return out


def guard_policy(n: ResourceNames, target: dict, scale_in: dict) -> dict:
    """PS8's guard: target tracking on invocations per copy per minute, so a concurrency collapse can't scale in the
    copies a heavy load still needs (it held 2 copies). Rendered for an auto deployment (max above 1, a floor below).
    `scale_in`: deploy_requests' DisableScaleIn at k > 1, else empty."""
    return _entry(
        "scaling-policy",
        n.guard_policy,
        "application-autoscaling:PutScalingPolicy",
        {
            "PolicyName": n.guard_policy,
            **target,
            "PolicyType": "TargetTrackingScaling",
            "TargetTrackingScalingPolicyConfiguration": {
                "TargetValue": GUARD_PER_MIN,
                "ScaleInCooldown": 300,
                "ScaleOutCooldown": 60,
                **scale_in,
                "PredefinedMetricSpecification": {
                    "PredefinedMetricType": "SageMakerInferenceComponentInvocationsPerCopy"
                },
            },
        },
    )


IDLE_PERIODS_DEFAULT = 15  # target tracking's own quiet window, the k > 1 idle alarm's since 2026-10-23


def idle_periods(inp: Inputs) -> int | None:
    """The idle alarm's one-minute periods, or None for no idle pair (pure): idle_after's minutes at any k, else 15
    at k > 1. At most 1440 (config.SPAN_MAX_S): PutMetricAlarm caps Period x EvaluationPeriods at 86 400 s."""
    if inp.idle_after_s is not None:
        return inp.idle_after_s // 60
    return IDLE_PERIODS_DEFAULT if inp.per_instance > 1 else None


def idle_release(n: ResourceNames, target: dict, tags: list[dict], periods: int = IDLE_PERIODS_DEFAULT) -> list[dict]:
    """The all-at-once scale-in (not SageMaker's IDLE_RELEASE, an instance strategy), at k > 1 or at any k once
    idle_after is set: at k > 1 target tracking scales in one copy per cooldown plus Updating, about 6 min (the p4d T2
    of 2026-10-23), so an idle instance billed about k x 6 min. This step sets 0 copies (ExactCapacity, kept within
    MinCapacity: a hold or a floor still wins) once ConcurrentRequestsPerCopy, the metric target tracking's
    PredefinedMetricType reads, has a Maximum < 0.001 for `periods` one-minute periods (15: target tracking's own
    scale-in window; idle_after's minutes). An IC at 0 copies sends no per-copy datapoint, and a plain alarm stayed in
    ALARM on the stale window and undid a wake from 0 copies (Task 0, docs/spikes/te/idle-wake.json), so the alarm
    reads FILL(m1, 1): a gap reads busy, it went OK 145 s after zero and still fired on a really idle copy (F2).
    While the alarm stays in ALARM, CloudWatch re-invokes the policy, so it also acts once a hold's min copies drop
    to 0."""
    metric = {
        "MetricName": "ConcurrentRequestsPerCopy",
        "Namespace": "AWS/SageMaker",
        "Dimensions": [{"Name": "InferenceComponentName", "Value": n.ic}],
    }
    return [
        _entry(
            "scaling-policy",
            n.idle_policy,
            "application-autoscaling:PutScalingPolicy",
            {
                "PolicyName": n.idle_policy,
                **target,
                "PolicyType": "StepScaling",
                "StepScalingPolicyConfiguration": {
                    "AdjustmentType": "ExactCapacity",
                    "MetricAggregationType": "Maximum",
                    "Cooldown": 60,
                    # below the threshold the upper bound is inclusive (StepAdjustment): 0 - 0.001 is in the step
                    "StepAdjustments": [{"MetricIntervalUpperBound": 0, "ScalingAdjustment": 0}],
                },
            },
        ),
        _entry(
            "alarm",
            n.idle_alarm,
            "cloudwatch:PutMetricAlarm",
            {
                "AlarmName": n.idle_alarm,
                "Metrics": [
                    {
                        "Id": "m1",
                        "ReturnData": False,
                        "MetricStat": {"Metric": metric, "Period": 60, "Stat": "Maximum"},
                    },
                    {"Id": "e1", "ReturnData": True, "Expression": "FILL(m1, 1)", "Label": "per-copy, gaps busy"},
                ],
                # 0 strictly below it, never at the edge; per copy, 1 request reads 0.001 or more below 1000 copies
                "EvaluationPeriods": periods,
                "Threshold": 0.001,
                "ComparisonOperator": "LessThanThreshold",
                "TreatMissingData": "notBreaching",
                "AlarmActions": [IDLE_POLICY_ARN],
                "Tags": tags,
            },
        ),
    ]


def idle_pair(dep: str, slot: int | None = None) -> set[tuple[str, str]]:
    """The (kind, name) of idle_release's policy and alarm."""
    n = ResourceNames.of(dep, slot)
    return {("scaling-policy", n.idle_policy), ("alarm", n.idle_alarm)}


def policy_resource_id(policy_name: str) -> str:
    """gpubox-<id>-tt, -guard, -wake and -idle scale inference-component/gpubox-<id>."""
    return f"inference-component/{policy_name.rsplit('-', 1)[0]}"


def window_resource_id(name: str) -> str:
    """gpubox-<id>-warm-until, -warm-until-2 and -idle-from act on inference-component/gpubox-<id>."""
    if name.endswith("-idle-from"):
        return f"inference-component/{name.removesuffix('-idle-from')}"
    return f"inference-component/{name.removesuffix('-2').removesuffix('-warm-until')}"


def window_requests(dep: str, warm_s: int | None, slot: int | None = None) -> list[dict]:
    """The warm window (design 3.6 item 2): at its end, Min 0 and Max 0, so the IC scales in whatever the traffic,
    and again WINDOW_GAP_S later. Always `update`: PutScheduledAction is an upsert, and each consented deploy and start
    sets a fresh window. The plan holds the WARM_UNTIL placeholders (apply.filled_window writes the times). None: no
    window (wake = "traffic" with warm = "none", or idle = "off"); none either while the gate is off (WINDOW_ENABLED)."""
    if not WINDOW_ENABLED or warm_s is None:
        return []
    n = ResourceNames.of(dep, slot)
    return [
        _entry(
            "scheduled-action",
            name,
            "application-autoscaling:PutScheduledAction",
            {
                "ServiceNamespace": "sagemaker",
                "ScheduledActionName": name,
                "ResourceId": n.resource_id,
                "ScalableDimension": DIM,
                "Schedule": schedule,
                "ScalableTargetAction": {"MinCapacity": 0, "MaxCapacity": 0},
            },
            "update",
        )
        for name, schedule in ((n.warm_until, WARM_UNTIL), (n.warm_until_2, WARM_UNTIL_2))
    ]


def legacy_wake(dep: str, slot: int | None = None) -> set[tuple[str, str]]:
    """What a deployment from before P6 has that wake = "start" never renders (G11): the wake alarm and its policy."""
    n = ResourceNames.of(dep, slot)
    return {("alarm", n.alarm), ("scaling-policy", n.wake_policy)}


def unrendered(dep: str, reqs: list[dict], wake: str, slot: int | None = None) -> set[tuple[str, str]]:
    """What may still be live under this deployment's names that the render `reqs` doesn't name, so plan reads it
    (preflight.live_state's extra) and reconcile deletes it: a legacy wake path under wake = "start" (G11), an
    earlier warm window when this render has none (I-2): else its action would cap the deployment at 0 copies at its
    time, against the card the human approved ("no warm window"), and the all-at-once scale-in of a k > 1 render."""
    n = ResourceNames.of(dep, slot)
    out = legacy_wake(dep, slot) if wake == "start" else set()
    if not any(r["kind"] == "scheduled-action" and not r.get("step") for r in reqs):
        out |= {("scheduled-action", n.warm_until), ("scheduled-action", n.warm_until_2)}
    if step_of(reqs, RELEASE_AT) is None:  # a floor of 1 or more: an earlier hold's end would drop it to 0 (2026-10-17)
        out.add(("scheduled-action", n.idle_from))
    if not any(r["name"] == n.guard_policy for r in reqs):  # auto -> fixed, demo, warm or max 1: the guard goes
        out.add(("scaling-policy", n.guard_policy))
    if not any(r["name"] == n.idle_policy for r in reqs):  # k back to 1: its all-at-once scale-in goes
        out |= idle_pair(dep, slot)
    return out


def by_delete_order(pairs) -> list[tuple[str, str]]:
    """(kind, name) pairs in DELETE_ORDER, then by name (pure)."""
    return sorted(pairs, key=lambda kn: (DELETE_ORDER.index(kn[0]), kn[1]))


def delete_request(kind: str, name: str) -> dict:
    """The delete call for one resource gpubox created (redeploys, `stop`'s window and `down`). The warm window's two
    scheduled actions, gpubox-<id>-warm-until and -warm-until-2, act on inference-component/gpubox-<id>."""
    if kind == "scheduled-action":
        return _entry(
            kind,
            name,
            "application-autoscaling:DeleteScheduledAction",
            {
                "ServiceNamespace": "sagemaker",
                "ScheduledActionName": name,
                "ResourceId": window_resource_id(name),
                "ScalableDimension": DIM,
            },
            "delete",
        )
    if kind in {"scalable-target", "scaling-policy"}:
        rid = name if kind == "scalable-target" else policy_resource_id(name)
        base = {"ServiceNamespace": "sagemaker", "ResourceId": rid, "ScalableDimension": DIM}
        if kind == "scalable-target":
            return _entry(kind, name, "application-autoscaling:DeregisterScalableTarget", base, "delete")
        return _entry(kind, name, "application-autoscaling:DeleteScalingPolicy", {"PolicyName": name, **base}, "delete")
    if kind == "log-streams":  # a job's streams (`name` is the job): teardown lists them, then deletes each
        request = {"logGroupName": TRAINING_LOG_GROUP, "logStreamNamePrefix": f"{name}/"}
        return _entry(kind, name, "logs:DeleteLogStream", request, "delete")
    # a run's outputs, s3://<bucket>/runs/<id>/ (down --purge's), and an SGLang Ray Serve deployment's job results,
    # s3://<bucket>/jobs/<id>/ (audit 2026-11-17: a failed or interrupted job leaves its own, and nothing else ever
    # deletes them). Both are a prefix delete of this deployment's own prefix.
    if kind in {"runs", "jobs"}:
        bucket, _, prefix = name.removeprefix("s3://").partition("/")
        return _entry(kind, name, "s3:DeleteObjects", {"Bucket": bucket, "Prefix": prefix}, "delete")
    api, key = {
        "alarm": ("cloudwatch:DeleteAlarms", None),
        "inference-component": ("sagemaker:DeleteInferenceComponent", "InferenceComponentName"),
        "endpoint": ("sagemaker:DeleteEndpoint", "EndpointName"),
        "endpoint-config": ("sagemaker:DeleteEndpointConfig", "EndpointConfigName"),
        "model": ("sagemaker:DeleteModel", "ModelName"),
        "log-group": ("logs:DeleteLogGroup", "logGroupName"),
        "training-job": ("sagemaker:DeleteTrainingJob", "TrainingJobName"),
        "trial-component": ("sagemaker:DeleteTrialComponent", "TrialComponentName"),
    }[kind]
    return _entry(kind, name, api, {"AlarmNames": [name]} if key is None else {key: name}, "delete")


RELEASE_PREFIX = "release-prefix"  # a deploy's removal of an earlier model prefix, after ready (Task 15): not N5's
HOLD, RELEASE = "hold", "release"  # start's hold on its copy around the smoke, and the release after it (N5)
# The hold's end at done + the idle tail (human, 2026-10-17): a serving apply sends it in place of RELEASE, which a
# failed or interrupted one still sends at once
RELEASE_AT = "release-at"
# Task 17A, zero-downtime updates (spike K: docs/spikes/2026-10-16-m1b-spikes-results.md, docs/spikes/m1b/rolling.json)
SURGE = 1  # one instance over max instances: it holds one instance's copies, where a changed copy starts beside the old
ROLL_API = "sagemaker:UpdateInferenceComponent"
ROLLBACK = "rollback"  # the plan's second update, sent only when the smoke fails (a step, like HOLD and RELEASE)
# A RollingUpdatePolicy's batch must be 5% to 50% of the desired copies (spike K's refusal): one copy from 2 copies on
ROLLING_MIN_COPIES = 2
ROLL_BAKE_S = 120  # between batches at 2 or more copies (R67: a Ray copy is healthy about 85 s before its app loads)
# The surge instance's launch, with margin (opinion): CPU fitted to spike K's 97 s and 108 s on ml.c6i.xlarge; a GPU
# the hour apply.ENDPOINT_DEADLINE_S waits, since a g6 endpoint took 27 min to come up (M0 (e)) and no GPU update is
# measured (review R1-6)
ROLL_LAUNCH_S = {"cpu": 600, "gpu": 3600}
ROLL_TIMEOUT_MAX_S = 28800  # SageMaker's ceiling for MaximumExecutionTimeoutInSeconds
SPEC_BLOCKS = ("StartupParameters", "ComputeResourceRequirements", "SchedulingConfig")
SPEC_READ = ("ModelName", *SPEC_BLOCKS, "DataCacheConfig")  # what Describe gives


def launch_s(ic_req: dict) -> int:
    """The surge instance's launch bound for this IC (pure): a GPU's when it reserves an accelerator."""
    compute = ic_req["request"]["Specification"].get("ComputeResourceRequirements") or {}
    return ROLL_LAUNCH_S["gpu" if compute.get("NumberOfAcceleratorDevicesRequired") else "cpu"]


def roll_request(name: str, spec: dict, *, policy: dict | None = None) -> dict:
    """UpdateInferenceComponent with a whole Specification (Task 17A). No RuntimeConfig (Application Auto Scaling owns
    the copy count) and no Tags (they stay from the create). `policy`: the DeploymentConfig apply adds over one batch of
    live copies (roll_policy, apply.roll_call), kept beside the request, hashed with it, and shown in the raw
    requests."""
    entry = _entry(
        "inference-component",
        name,
        ROLL_API,
        {"InferenceComponentName": name, "Specification": copy.deepcopy(spec)},
        "update",
    )
    return {**entry, "rolling_policy": policy} if policy else entry


def roll_policy(ic_req: dict, copies: int, per_instance: int = 1) -> dict:
    """The DeploymentConfig of an update at 2 or more copies (pure; Task 17A): one instance's copies a batch (one
    copy at k = 1), ROLL_BAKE_S between batches, the same a batch back on a rollback (SageMaker's default, 100%, needs
    a whole spare fleet; one surge instance holds one instance's copies), no alarm (zdu-design open question 4). The
    timeout covers every batch's launch (launch_s), start and bake (k = 1: each copy's), and at k > 1 one batch more
    (the surge instance): never under SageMaker's 600 s minimum (one batch's is at least 1140 s, at the 1 min startup
    timeouts), capped at its ROLL_TIMEOUT_MAX_S."""
    per_batch = ic_deadline(ic_req) + ROLL_BAKE_S + launch_s(ic_req)
    batches = copies if per_instance == 1 else instances_for(copies, per_instance) + 1
    batch = {"Type": "COPY_COUNT", "Value": per_instance}
    return {
        "RollingUpdatePolicy": {
            "MaximumBatchSize": batch,
            "WaitIntervalInSeconds": ROLL_BAKE_S,
            "MaximumExecutionTimeoutInSeconds": min(ROLL_TIMEOUT_MAX_S, batches * per_batch),
            "RollbackMaximumBatchSize": dict(batch),
        }
    }


def spec_differs(spec: dict, read: dict | None) -> bool:
    """Whether an IC Specification differs from one a Describe returned (pure; Task 17A): its ModelName, or any value
    `spec` sets in its other SPEC_READ blocks (2 == 2.0, so Describe's float cores match a rendered int). A block
    `spec` sets that `read` lacks differs: Describe returns every block the IC has (spike ds/c's readback), so the live
    IC hasn't got it. DataCacheConfig is one value, on or off: absent, {} and EnableCaching false are off on either side
    (Describe may leave off out), so an IC SageMaker cached by default (p4d, 2026-10-18) or one made before spike K2
    differs from gpubox's off, and its next deploy turns the cache off. SchedulingConfig is compared only when `spec`
    sets it (k > 1): Describe returns it (the p4d T2 of 2026-10-23 read BINPACK and PERMISSIVE back), and a k = 1 IC
    has none. The one rule for the plan (spec_changed) and
    the apply (check_live, and roll_outcome's verdict on the whole Specification: review R1-1)."""
    read = read or {}

    def caches(d: dict) -> bool:
        return bool((d.get("DataCacheConfig") or {}).get("EnableCaching"))

    if read.get("ModelName") != spec.get("ModelName") or caches(read) != caches(spec):
        return True
    for key in SPEC_BLOCKS:
        mine, theirs = spec.get(key), read.get(key)
        if not isinstance(mine, dict):
            continue
        if not isinstance(theirs, dict) or any(theirs.get(k) != v for k, v in mine.items()):
            return True
    return False


def spec_changed(spec: dict, live: Live) -> bool:
    """Whether the rendered IC Specification differs from the live IC's (pure; zdu-design open question 8): spec_differs
    against what live_state read. With no Specification read (`ic_spec` None) the Model alone decides, as before."""
    if live.ic_spec is None:
        return live.ic_model != spec.get("ModelName")
    return spec_differs(spec, {**live.ic_spec, "ModelName": live.ic_model})


def target_update(resource_id: str, *, min_copies: int, max_copies: int | None = None, step: str | None = None) -> dict:
    """RegisterScalableTarget on the IC's existing (tagged) scalable target: an update, so it carries no tags. It
    changes only the bounds it sends (Application Auto Scaling's API reference), so without `max_copies` max copies
    stays as it is (R2). `step` marks start's hold and its release, which run around the smoke, not in the steps."""
    req = {
        "ServiceNamespace": "sagemaker",
        "ResourceId": resource_id,
        "ScalableDimension": DIM,
        "MinCapacity": min_copies,
        **({"MaxCapacity": max_copies} if max_copies is not None else {}),
    }
    entry = _entry("scalable-target", resource_id, "application-autoscaling:RegisterScalableTarget", req, "update")
    return {**entry, "step": step} if step else entry


def step_of(reqs: list[dict], step: str) -> dict | None:
    """The plan's hold or release entry (N5), or None."""
    return next((r for r in reqs if r.get("step") == step), None)


def release_at(dep: str, floor: int, slot: int | None = None) -> dict:
    """The hold's end after an apply that ends serving (human, 2026-10-17: "we should wait for the deployment to be
    done before doing anything"): one PutScheduledAction that sets min copies back to `floor` at IDLE_FROM, which
    apply fills with the time the apply is done plus the plan's idle tail to 0 copies (apply.idle_from_at). Until
    then min copies stays 1, so the copy never scales to zero before the tail the card states, however soon this
    apply follows the last one; after it target tracking scales an idle copy in (the scale-in alarm has seen the
    whole tail by then). An upsert, like the window's: every serving apply puts it again (step RELEASE_AT)."""
    n = ResourceNames.of(dep, slot)
    req = {
        "ServiceNamespace": "sagemaker",
        "ScheduledActionName": n.idle_from,
        "ResourceId": n.resource_id,
        "ScalableDimension": DIM,
        "Schedule": IDLE_FROM,
        "ScalableTargetAction": {"MinCapacity": floor},
    }
    entry = _entry("scheduled-action", n.idle_from, "application-autoscaling:PutScheduledAction", req, "update")
    return {**entry, "step": RELEASE_AT}


def tail_hold(dep: str, floor: int, held: int = 1, slot: int | None = None) -> list[dict]:
    """A serving apply's hold through the idle tail after it (pure; human, 2026-10-17): the hold (min copies `held`:
    one instance's copies, never over the max), its release at once (RELEASE: what a failed or interrupted apply
    sends), and its release at the tail's end
    (RELEASE_AT: what an apply that ends serving sends instead). None for a floor of 1 or more: no copy goes below it."""
    if floor > 0:
        return []
    rid = ResourceNames.of(dep, slot).resource_id
    return [
        target_update(rid, min_copies=held, step=HOLD),
        target_update(rid, min_copies=floor, step=RELEASE),
        release_at(dep, floor, slot),
    ]


def lifecycle_requests(
    dep: str,
    command: str,
    *,
    has_target: bool,
    min_copies: int = MIN_COPIES,
    max_copies: int = MAX_COPIES,
    warm_s: int | None = None,
    window_made: Sequence[str] = (),
    legacy: Sequence[tuple[str, str]] = (),
    idle_made: Sequence[str] = (),
    per_instance: int = 1,
    slot: int | None = None,
) -> list[dict]:
    """`stop` caps the scalable target at 0, sets 0 copies, and deletes the window's actions the ledger records
    (`window_made`). `start` removes a legacy wake path (`legacy`, G11), puts a fresh window (`warm_s`) before it lifts
    the cap to 1 (M-3: a failed put leaves the cap at 0, never a copy that can wake with no window), then asks for one
    copy (the order M0 (h) proved, plus design 3.6). A start with no window deletes the old one the ledger records
    (I-2), else its action would cap the copy at 0 at its time. Scale to zero stays armed: min copies stays 0. Start
    then holds the copy it woke for its smoke (min copies 1), and releases it after (min copies 0 again), whatever the
    smoke's outcome (N5): target tracking can't release a copy whose model is still loading. A start that serves
    releases it only at its idle tail's end (tail_hold, human 2026-10-17); a stop deletes that end's action the
    ledger records (`idle_made`) with the window's, and so does a start at a floor of 1 or more, before its cap (its
    own floor holds the copy; a start at 0 puts its own end over the old one). A start asks for and holds one
    instance's copies (`per_instance`), never over the max."""
    if command not in {"stop", "start"}:
        raise ValueError(command)
    n = ResourceNames.of(dep, slot)
    copies = 0 if command == "stop" else min(max_copies, max(per_instance, min_copies))
    cap = 0 if command == "stop" else max_copies
    window = window_requests(dep, warm_s, slot) if has_target and command == "start" else []
    out = []
    if command == "start":
        out += [delete_request(k, name) for k, name in by_delete_order(legacy)]
        out += window or [delete_request("scheduled-action", name) for name in window_made]
        if min_copies >= 1:  # an earlier hold's end would set min copies 0 under this floor (fix 6 review M3)
            out += [delete_request("scheduled-action", name) for name in idle_made]
    if has_target:
        # a stop sends Min 0 under its Max 0; a start lifts to the deployed bounds
        out.append(target_update(n.resource_id, min_copies=0 if command == "stop" else min_copies, max_copies=cap))
    out.append(
        _entry(
            "inference-component",
            n.ic,
            "sagemaker:UpdateInferenceComponentRuntimeConfig",
            {"InferenceComponentName": n.ic, "DesiredRuntimeConfig": {"CopyCount": copies}},
            "update",
        )
    )
    if command == "stop":
        out += [delete_request("scheduled-action", name) for name in (*window_made, *idle_made)]
    if has_target and command == "start":
        rid = n.resource_id
        out += tail_hold(dep, min_copies, held=min(per_instance, max_copies), slot=slot) or [
            target_update(rid, min_copies=copies, step=HOLD),
            target_update(rid, min_copies=min_copies, step=RELEASE),
        ]
    return out


@dataclass
class Live:
    """What already exists under this deployment's names (read-only Describe calls in plan)."""

    blobs: set[str] = field(default_factory=set)  # entry names (s3 URIs) present in the bucket
    models: set[str] = field(default_factory=set)
    endpoint_configs: set[str] = field(default_factory=set)
    endpoint_config: str | None = None  # the live endpoint's config; None: no endpoint
    endpoint_status: str | None = None
    ic_model: str | None = None  # the live IC's Model; None: no IC
    ic_status: str | None = None
    scaling: set[tuple[str, str]] = field(default_factory=set)  # live (kind, name) of the target, policies, alarm
    ic_copies: tuple[int, int] | None = None  # the live IC's (current, desired) copies; None: not read
    target_max: int | None = None  # the scalable target's MaxCapacity: 0 after `stop`; None: no target
    target_min: int | None = None  # its MinCapacity: 1 while a start holds its copy (N5); None: no target
    policy_targets: dict[str, float] = field(default_factory=dict)  # a live target-tracking policy's TargetValue
    alarm_periods: dict[str, int] = field(default_factory=dict)  # a live alarm's EvaluationPeriods; -1: no Metrics
    no_scale_in: set[str] = field(default_factory=set)  # the live target-tracking policies with DisableScaleIn on
    ic_spec: dict | None = None  # the live IC's Specification, its SPEC_READ keys (Task 17A); None: not read
    # The min copies the ledger records as applied, set only while it records a hold (LedgerView.applied_floor): the
    # live MinCapacity may then be the hold's 1, not the old version's floor (Task 17A review I2); None: no hold
    applied_min: int | None = None
    log_retention: dict[str, int | None] = field(
        default_factory=dict
    )  # each live log group's days; None: never expires


def idle_error(
    live: Live,
    *,
    target_changed: bool = False,
    changed: bool = False,
    scale_in: bool = False,
    idle_after: bool = False,
    old_alarm: bool = False,
) -> GpuboxError:
    """A deploy with nothing to change, at 0 copies: it changes no copy count, so its smoke could never pass. Task 3's
    routing: point to `gpubox start` instead (a stopped deployment's target is capped at 0 copies, and so is one whose
    warm window ended). `target_changed`: the only change is `[scale] target` (a fix round 3 text of its own);
    `scale_in`: that change is only DisableScaleIn, on a k > 1 deployment made before run 3's fix.
    `idle_after`: the idle pair is added, changed (its periods, or a plain alarm from before Task 0's F2) or taken out;
    with `old_alarm` the live idle alarm is that plain one (live periods -1), gpubox's own upgrade (a text of its own).
    `changed`: a stopped deployment with something else to change (fix 6 re-review N2): its hold (min copies 1 over a
    cap of 0) would be refused, so it can't wake the copy its smoke needs."""
    stopped = live.target_max == 0
    code = "stopped" if stopped else "scaled-to-zero"
    if changed and stopped:
        return GpuboxError(
            "preflight",
            "stopped",
            "this deployment is at 0 copies with its cap at 0 (it was stopped, or its warm window ended), so the "
            "deploy's smoke has no copy to call, and its hold can't bring one up under the cap",
            "run `gpubox start` first (needs consent), then deploy again to apply the change",
        )
    if target_changed or idle_after:
        why = "stopped, or its warm window ended" if stopped else "idle"
        what = (
            "its idle alarm is from before gpubox's fix for a wake from 0 copies, and needs an upgrade"
            if old_alarm
            else "the idle tail (`idle_after`) changed"
            if idle_after
            else "its target tracking still scales in one copy at a time (made before gpubox turned that off for "
            "several copies an instance)"
            if scale_in
            else "the [scale] target changed"
        )
        then = (
            "upgrade it"
            if old_alarm
            else "apply it"
            if idle_after
            else "turn it off"
            if scale_in
            else "apply the new target"
        )
        return GpuboxError(
            "preflight",
            code,
            f"{what}, but this deployment is at 0 copies ({why}), and its smoke needs a copy",
            f"run `gpubox start` first (needs consent), then deploy again to {then}",
        )
    if stopped:
        return GpuboxError(
            "preflight",
            "stopped",
            "this deployment is at 0 copies with its cap at 0 (it was stopped, or its warm window ended) and the deploy "
            "has nothing to change",
            "run `gpubox start` to serve again with a fresh warm window (needs consent); deploy only after changing the "
            "app or the model",
        )
    return GpuboxError(
        "preflight",
        code,
        "this deployment is scaled to zero copies (idle) and the deploy has nothing to change",
        "run `gpubox start` to warm one copy up (needs consent); deploy only after changing the app or the model",
    )


def reconcile(reqs: list[dict], live: Live, *, wake: str = "traffic", can_roll: bool = False) -> list[dict]:
    """Mark existing resources `none`, recreate the IC with its scaling when its Specification changed, and delete what
    is still live that the fresh render doesn't name (unrendered; live_state probed it): a legacy wake path under
    wake = "start" (G11), and an earlier warm window under a render with none (I-2). An endpoint-level change replaces
    the endpoint (d1). The deployment ID comes from the endpoint's name. With `can_roll` (update.update_mode said
    rolling), a serving IC whose Specification changed is updated in place (`_rolled`), never deleted."""
    out = _reconcile(reqs, live, can_roll=can_roll)
    dep = next(r for r in reqs if r["kind"] == "endpoint")["name"].removeprefix("gpubox-")
    named = {(r["kind"], r["name"]) for r in out}
    old = [kn for kn in unrendered(dep, reqs, wake) if kn in live.scaling and kn not in named]
    return out + [delete_request(k, name) for k, name in by_delete_order(old)]


SLOT_KINDS = frozenset(DELETE_ORDER)  # a [models] slot's own kinds: its IC and what scales it


def own_names(dep: str, slot: int | None = None) -> set[tuple[str, str]]:
    """Every fixed (kind, name) one IC's names give (ResourceNames): the endpoint, the IC, its scaling, window and logs."""
    n = ResourceNames.of(dep, slot)
    return {
        ("endpoint", n.endpoint),
        ("inference-component", n.ic),
        ("scalable-target", n.resource_id),
        *(("scaling-policy", p) for p in (n.tt_policy, n.guard_policy, n.wake_policy, n.idle_policy)),
        ("alarm", n.alarm),
        ("alarm", n.idle_alarm),
        *(("scheduled-action", a) for a in (n.warm_until, n.warm_until_2, n.idle_from)),
        *(("log-group", g) for g in n.log_groups),
    }


def slot_reads(dep: str, slot: int | None) -> list[tuple[str, str]]:
    """What plan reads of a slot the render no longer names, so reconcile_models deletes what is there (pure)."""
    return sorted(kn for kn in own_names(dep, slot) if kn[0] in SLOT_KINDS)


def slot_requests(reqs: list[dict], dep: str, slot: int | None) -> list[dict]:
    """One slot's view of a [models] render (pure): the blobs, its own Model, the endpoint config and endpoint, then
    its IC block. The slot's Model is the one its IC names."""
    block = [r for r in reqs if r["kind"] in SLOT_KINDS and slot_of(dep, r["name"]) == slot]
    ic = next((r for r in block if r["kind"] == "inference-component" and r["action"] != "delete"), None)
    model = ic["request"].get("Specification", {}).get("ModelName") if ic else None
    shared = [r for r in reqs if r["kind"] not in SLOT_KINDS and (r["kind"] != "model" or r["name"] == model)]
    return shared + block


def plan_slots(plan: Mapping[str, Any]) -> Sequence[int | None]:
    """A plan's slots in apply order: [None] for a single model, else 0 (the main model) and each [models] model's."""
    models = plan.get("models") or []
    return [0, *sorted(m["slot"] for m in models)] if models else [None]


def slot_plan(plan: dict, slot: int | None) -> dict:
    """A [models] plan as one slot's own (pure): its requests (slot_requests) and its slot, with the model's smoke
    and contract past slot 0 (the main model's are the plan's). Apply, start and the smoke run each in turn."""
    m = next((x for x in plan.get("models") or [] if x["slot"] == slot), None)
    own = {"smoke": m["smoke"], "contract": m["contract"]} if m else {}
    return {**plan, **own, "requests": slot_requests(plan["requests"], plan["deployment"], slot), "slot": slot}


def reconcile_models(reqs: list[dict], lives: Mapping[int, Live], *, dep: str, wake: str) -> list[dict]:
    """reconcile for a [models] render (part D): each slot's block against its own Live (`lives`, one per slot the
    render or the ledger names), the shared entries once. A changed IC is recreated while the others serve: no update
    in place. A slot no longer declared has its IC and scaling deleted. The endpoint is never replaced: another
    instance type, routing or AMI is models-endpoint-change."""
    config = next(r for r in reqs if r["kind"] == "endpoint-config")["name"]
    marks: dict[tuple[str, str], str] = {}
    gone: list[dict] = []
    blocks: list[dict] = []
    idle: list[Live] = []
    for s, live in sorted(lives.items()):
        if live.endpoint_config not in {None, config}:
            raise GpuboxError(
                "preflight",
                "models-endpoint-change",
                "this change needs a new endpoint (another "
                "instance type, routing, image AMI or partition layout), and a [models] endpoint is never replaced in "
                "place: its models would all go down at once",
                "run gpubox down, then gpubox deploy",
            )
        sub = slot_requests(reqs, dep, s)
        if not any(r["kind"] == "inference-component" for r in sub):  # a removed model: its IC and scaling go
            there = {kn for kn in slot_reads(dep, s) if kn in live.scaling}
            if live.ic_status is not None:
                there.add(("inference-component", ResourceNames.of(dep, s).ic))
            gone += [delete_request(k, name) for k, name in by_delete_order(there)]
            continue
        done = _reconcile(sub, live, idle_ok=True)
        if any(r.get("idle") for r in done):
            idle.append(live)
        marks |= {(r["kind"], r["name"]): r["action"] for r in done if r["kind"] not in SLOT_KINDS}
        named = {(r["kind"], r["name"]) for r in done}
        old = [kn for kn in unrendered(dep, sub, wake, s) if kn in live.scaling and kn not in named]
        blocks += [r for r in done if r["kind"] in SLOT_KINDS]
        blocks += [delete_request(k, name) for k, name in by_delete_order(old)]
    if idle and len(idle) == len(lives) and not gone:  # nothing changes anywhere: single-model mode's refusal
        raise idle_error(idle[0])
    shared = [
        {**copy.deepcopy(r), "action": marks.get((r["kind"], r["name"]), r["action"])}
        for r in reqs
        if r["kind"] not in SLOT_KINDS
    ]
    return shared + gone + blocks


# Task 17A (review R2-11): about 600 s after every update in place SageMaker releases the surge instance (spike K)
SURGE_RELEASE_FIX = (
    "wait for it to settle (gpubox status), then plan again: about 10 min after an update in place SageMaker releases "
    "its second instance, and the endpoint is Updating for a minute or more while it does"
)


def _runtime_updates(reqs: list[dict], live: Live) -> list[dict]:
    """Tasks 16-17's runtime changes on a reused scalable target and its policies, in place (perf design 2.3): new
    bounds (with `wait_copies` when a raised floor brings the copy the smoke needs), then a new target value or
    DisableScaleIn, an upsert. Returns the retargeted policies, which an idle deploy's check leaves aside (they change
    no copy count)."""
    target = next((r for r in reqs if r["kind"] == "scalable-target" and not r.get("step")), None)
    if target is not None and target["action"] == "none":
        lo, hi = target["request"]["MinCapacity"], target["request"]["MaxCapacity"]
        # A runtime change goes in place, unless the cap is 0 (stopped, or its warm window ended): then start lifts it
        # to the deployed bounds, and idle_error says so. A lower min only is N5's release after the smoke, so the
        # copy the smoke calls stays up until then.
        # Against the applied floor while the ledger records a hold (fix 6 review M6: a tail hold's MinCapacity 1
        # isn't the floor), else the live MinCapacity
        floor = live.applied_min if live.applied_min is not None else (live.target_min or 0)
        if live.target_max not in {None, 0} and (hi != live.target_max or lo > floor):
            target.update(target_update(target["name"], min_copies=lo, max_copies=hi))  # no Tags on an update
            if (live.ic_copies or (0, 0))[0] < lo:
                target["wait_copies"] = lo  # the smoke needs the copy this floor brings: arm waits for it
    retarget = []  # a new target value (gpubox.toml's [scale] target) is an upsert: PutScalingPolicy
    for r in reqs:
        if r["kind"] != "scaling-policy" or r["action"] != "none" or r["name"] not in live.policy_targets:
            continue
        spec = r["request"].get("TargetTrackingScalingPolicyConfiguration")
        # or a DisableScaleIn the live policy lacks: a k > 1 deployment made before run 3's fix (2026-10-23)
        flipped = (r["name"] in live.no_scale_in) != bool((spec or {}).get("DisableScaleIn"))
        if spec and (live.policy_targets[r["name"]] != spec["TargetValue"] or flipped):
            retarget.append(r)
    # idle_after changed, or a plain alarm from before F2 (-1): PutMetricAlarm is an upsert (Tags ignored).
    # shortcut: only a change in periods (or -1) updates a live alarm; a future change to the alarm's body with the
    # same periods (Threshold, Expression) must extend this check, or live alarms keep their old body
    for r in reqs:
        periods = r["request"].get("EvaluationPeriods") if "Metrics" in r["request"] else None
        if r["action"] == "none" and periods is not None and live.alarm_periods.get(r["name"], periods) != periods:
            retarget.append(r)
    for r in retarget:
        r["action"] = "update"
    return retarget


def _reconcile(reqs: list[dict], live: Live, *, can_roll: bool = False, idle_ok: bool = False) -> list[dict]:
    """Mark existing resources `none`, and recreate the IC with its scaling when its Specification changed (M1a
    redeploy), or, with `can_roll`, update a serving one in place (_rolled). An endpoint-level change (another
    instance type or endpoint config) replaces the endpoint (d1): the live scaling, the IC and the endpoint are deleted
    right before the new endpoint's create, in teardown order, and never rolled. The warm window's puts stay `update`
    (a fresh window each time; live_state never reads them)."""
    reqs = copy.deepcopy(reqs)
    get = {r["kind"]: r for r in reqs if not r.get("step")}  # the resources; never tail_hold's steps
    ep, ic = get["endpoint"], get["inference-component"]
    if live.endpoint_status == "UpdateRollbackFailed":  # Task 17A: only AWS Support clears it (zdu-design)
        raise GpuboxError(
            "preflight",
            "rollback-failed",
            "this deployment's endpoint is UpdateRollbackFailed: an "
            "update's rollback couldn't finish; it still serves, but only AWS Support clears that state",
            "run gpubox down, then gpubox deploy (gpubox logs shows why the update failed)",
        )
    if live.endpoint_status in {
        "Creating",
        "Updating",
        "SystemUpdating",
        "Deleting",
        "RollingBack",
    } or live.ic_status in {"Creating", "Updating", "Deleting"}:
        fix = "wait for it to settle (gpubox status), then plan again"
        if live.ic_status == "Creating":  # a crash-looping container keeps the IC Creating for good (M0 (f))
            # S1: this IC's own startup timeout plus the start watch's margin (ic_deadline, apply's too), not Ray's
            minutes = start_bound_min(ic_deadline(ic))
            fix = (
                f"wait for it (gpubox status); if it has been Creating for more than {minutes} min it is stuck in a "
                "crash loop (M0 (f)) and still billing: run gpubox down; after a deploy that stopped with "
                "engine-start-failed, run gpubox down now"
            )
        elif live.endpoint_status == "Updating" and live.ic_status == "InService":  # the surge instance's release
            fix = SURGE_RELEASE_FIX
        raise GpuboxError("preflight", "busy", "this deployment is changing right now", fix)
    if live.endpoint_status == "Failed":
        raise GpuboxError(
            "preflight",
            "endpoint-failed",
            "this deployment's endpoint failed",
            "run gpubox down, then gpubox deploy (gpubox logs shows why it failed)",
        )
    replace = live.endpoint_config not in {None, ep["request"]["EndpointConfigName"]}
    for r in reqs:
        k = r["kind"]
        if k == "log-group" and r["name"] in live.log_retention:  # there: only a changed retention is put
            r["action"] = "none" if live.log_retention[r["name"]] == r.get("retention_days") else "update"
        if (
            (k in BLOB_KINDS and r["name"] in live.blobs)
            or (k == "model" and r["name"] in live.models)
            or (k == "endpoint-config" and r["name"] in live.endpoint_configs)
            or (k == "endpoint" and live.endpoint_config is not None and not replace)
        ):
            r["action"] = "none"
    if replace:  # d1: a new endpoint config; the new endpoint takes the old one's name, so the old goes first
        deletes = _ic_deletes(reqs, live, ic["name"], ic=live.ic_status is not None)
        deletes.append(delete_request("endpoint", ep["name"]))
        pos = reqs.index(ep)
        return reqs[:pos] + deletes + reqs[pos:]
    if live.ic_model is None:
        return reqs
    if not spec_changed(ic["request"]["Specification"], live) and live.ic_status == "InService":
        for r in reqs:
            if not r.get("step") and (r["kind"] == "inference-component" or (r["kind"], r["name"]) in live.scaling):
                r["action"] = "none"
        target = get.get("scalable-target")
        updates = _runtime_updates(reqs, live)
        retargeted = {id(r) for r in updates}
        # A window alone can't make an idle deploy's smoke pass: it changes no copy count. Nor can a new target value
        # at 0 copies, so it says `start` first (its own text), and is applied only when something else runs. The
        # hold through the idle tail (tail_hold) doesn't count either: a deploy with nothing else to change at 0
        # copies is refused, and `start` wakes the copy (fix 6 review M1).
        idle_alarm = f"{ic['name']}-idle-alarm"  # ResourceNames', by the IC's base: a [models] slot's too
        pair = {("scaling-policy", f"{ic['name']}-idle"), ("alarm", idle_alarm)}
        idle_rows = {id(r) for r in reqs if (r["kind"], r["name"]) in pair and r["action"] != "none"}
        # added, changed, or taken out (the pair live but not rendered: reconcile deletes it after this)
        idle_change = bool(idle_rows) or bool(pair & live.scaling) != any((r["kind"], r["name"]) in pair for r in reqs)
        # A [models] slot whose own block is unchanged stays at 0 copies (apply skips it); the shared rows that
        # change are another slot's
        if idle_ok and live.ic_copies == (0, 0) and not retargeted and not idle_change:
            return [
                {
                    **r,
                    "action": "none" if r["kind"] in SLOT_KINDS else r["action"],
                    **({"idle": True} if r is ic else {}),
                }
                for r in reqs
                if not r.get("step")
            ]
        if live.ic_copies == (0, 0) and all(
            r["action"] == "none"
            # shortcut: a retention change alone at 0 copies is refused like no change; it lands with the next one
            for r in reqs
            if r["kind"] not in {"scheduled-action", "log-group"}
            and not r.get("step")
            and id(r) not in retargeted | idle_rows
        ):
            if idle_change:
                raise idle_error(live, idle_after=True, old_alarm=live.alarm_periods.get(idle_alarm) == -1)
            config = "TargetTrackingScalingPolicyConfiguration"
            policies = [r for r in updates if r["kind"] == "scaling-policy"]  # never an alarm row (I3)
            # DisableScaleIn alone: the same TargetValue, so a k > 1 deployment made before run 3's fix
            same = all(live.policy_targets[r["name"]] == r["request"][config]["TargetValue"] for r in policies)
            raise idle_error(live, target_changed=bool(retargeted), scale_in=bool(policies) and same)
        if live.ic_copies == (0, 0) and live.target_max == 0:
            raise idle_error(live, changed=True)  # fix 6 re-review N2: under a cap of 0 its hold can't wake a copy
        hold = step_of(reqs, HOLD)
        if live.ic_copies == (0, 0) and hold is not None:
            # Something else changes at 0 copies (a wake path, say): the hold before the smoke (one instance's copies)
            # brings them up, which bills from then, so the card says so (review M1: sagemaker.card.hold_line)
            hold["wakes"] = True
        cap = live.target_max or 0
        if hold is not None and cap >= 1:  # an upgrade's live Max is 1: RegisterScalableTarget refuses a Min over it
            hold["request"]["MinCapacity"] = min(hold["request"]["MinCapacity"], cap)
        if (
            target is not None
            and target["action"] == "none"
            and step_of(reqs, RELEASE) is None
            and (live.target_min or 0) > target["request"]["MinCapacity"]
        ):
            # A killed start's hold (N5), or a lower floor: released to the rendered min after the smoke.
            reqs.append(target_update(target["name"], min_copies=target["request"]["MinCapacity"], step=RELEASE))
        return reqs
    # review I1: never with no scalable target (a deploy that ended before arming): no hold or window can act on it
    if can_roll and live.ic_status == "InService" and live.ic_spec is not None and live.target_max is not None:
        return _rolled(reqs, live, live.ic_spec)
    pos = reqs.index(ic)
    return reqs[:pos] + _ic_deletes(reqs, live, ic["name"]) + reqs[pos:]


def _ic_deletes(reqs: list[dict], live: Live, ic_name: str, *, ic: bool = True) -> list[dict]:
    """A recreate's deletes: the live scaling in DELETE_ORDER, then (with `ic`) the IC."""
    live_scaling = [r for r in reqs if not r.get("step") and (r["kind"], r["name"]) in live.scaling]
    deletes = [
        delete_request(r["kind"], r["name"]) for r in sorted(live_scaling, key=lambda r: DELETE_ORDER.index(r["kind"]))
    ]
    if ic:
        deletes.append(delete_request("inference-component", ic_name))
    return deletes


def _rolled(reqs: list[dict], live: Live, back: dict) -> list[dict]:
    """Task 17A: a serving IC whose Specification changed, updated in place, never deleted. The scaling stays (`none`,
    with Tasks 16-17's runtime changes in place); at the IC's place the hold (min copies at least 1 through the update
    and the smoke: at k > 1 the live desired copies, else the old floor, `kept_min`, so it never raises the old
    version's copy count right before the update: a raised floor goes in place after it, before the smoke
    (apply.raise_floor), and the hold never goes over
    the live max, which RegisterScalableTarget refuses; `kept_min` is the live min the plan read, or the ledger's
    applied floor while it records a hold (review I2), and what apply.kept_release puts back when SageMaker keeps the
    old version), the update, and gpubox's rollback to `back`, the Specification the plan read (step
    ROLLBACK: sent only when the smoke fails); at the end N5's release, once, which a serving update at a floor of 0
    sends at its idle tail's end instead (RELEASE_AT, human 2026-10-17). The window's puts stay `update`
    (scheduled actions aren't scaling kinds): update-ic puts them before the hold (apply.roll). A deployment that can
    have more than one batch of copies carries the rolling policy beside each update (roll_policy); apply sends it
    only when the live IC has that many."""
    ic = next(r for r in reqs if r["kind"] == "inference-component")
    target = next(r for r in reqs if r["kind"] == "scalable-target" and not r.get("step"))
    config = next(r for r in reqs if r["kind"] == "endpoint-config")
    k = per_instance(
        variant_types(config["request"]["ProductionVariants"][0])[0],
        ic["request"]["Specification"].get("ComputeResourceRequirements"),
    )
    # its own hold and release below; the hold's end at the idle tail (RELEASE_AT) stays where tail_hold put it
    reqs = [r for r in reqs if r.get("step") not in {HOLD, RELEASE}]
    for r in reqs:
        if not r.get("step") and (r["kind"], r["name"]) in live.scaling:
            r["action"] = "none"
    _runtime_updates(reqs, live)
    lo, hi = ScalingBounds.from_requests(reqs)
    copies = max(hi, live.target_max or 0)

    def updated(spec: dict) -> dict:
        entry = roll_request(ic["name"], spec)
        if copies < ROLLING_MIN_COPIES:
            return entry
        return roll_request(ic["name"], spec, policy=roll_policy(entry, copies, per_instance=k))

    pos = reqs.index(ic)
    # what the old version keeps if the update never takes: its floor, never a leftover hold's 1 (review I2)
    kept = live.target_min if live.target_min is not None else lo
    if live.applied_min is not None:
        kept = min(kept, live.applied_min)
    # The old floor at k = 1 (controller ruling on review Minor 3); the live desired copies at k > 1 (lead ruling on
    # the idle release review I1), so the all-at-once scale-in can't cut what serves mid-update. Either never scales
    # the old version up before the update (apply.live_hold lowers it to a scale-in since the plan), and never sends a
    # Min over the live Max
    floor = max(1, (live.ic_copies or (0, 0))[1] if k > 1 else kept)
    held = min(floor, live.target_max or floor)
    return [
        *reqs[:pos],
        {**target_update(target["name"], min_copies=held, step=HOLD), "kept_min": kept},
        updated(ic["request"]["Specification"]),
        {**updated(back), "step": ROLLBACK},
        *reqs[pos + 1 :],
        target_update(target["name"], min_copies=lo, step=RELEASE),
    ]


@cache
def _shape(service: str, operation: str):
    # bundled_data_session, not botocore's default: reading a shape needs no profile, and a default session resolves
    # AWS_PROFILE and dies on one the AWS config in use doesn't hold (measured 2026-11-22: plan crashed that way)
    return bundled_data_session().get_service_model(service).operation_model(operation).input_shape


def validate(reqs: list[dict]) -> None:
    """Check every AWS request against botocore's bundled service model (offline; no request is sent)."""
    for r in reqs:
        service, op = r["api"].split(":", 1)
        if service == "s3":
            continue  # gpubox's own staging, upload and prefix-delete steps, not one AWS call
        try:
            validate_parameters(r["request"], _shape(service, op))
            if r.get("rolling_policy"):  # Task 17A: the DeploymentConfig apply adds over one batch of live copies
                validate_parameters({**r["request"], "DeploymentConfig": r["rolling_policy"]}, _shape(service, op))
        except ParamValidationError as e:
            raise ValueError(f"{r['api']} request for {r['name']} is malformed: {e}") from e


GPUBOX_NAMES = ("gpubox-", "inference-component/gpubox-")
NAME_KEYS = ("ResourceId", "InferenceComponentName", "EndpointName")  # the request's own resource, where it has one


def _lint_error(msg: str) -> GpuboxError:
    return GpuboxError("preflight", "lint", msg, "this is a gpubox render bug; report it")


def lint_names(reqs: list[dict]) -> None:
    """The names-only part of `lint` (pure): every entry, and the resource its request acts on, is gpubox-*, and
    SageMaker names fit 63 characters. `stop` and `start` run it on their updates, which carry no tags, so a mistyped
    update can never reach a foreign IC or scalable target."""
    for r in reqs:
        if r["kind"] in {*BLOB_KINDS, "log-group"}:
            continue
        for name in [r["name"], *(r["request"][k] for k in NAME_KEYS if k in r["request"])]:
            if not str(name).startswith(GPUBOX_NAMES):
                raise _lint_error(f"{name} isn't a gpubox-* name")
        if r["api"].startswith("sagemaker:") and len(r["name"]) > 63:
            raise _lint_error(f"{r['name']} is longer than SageMaker's 63 characters")


def lint(reqs: list[dict], engine: Engine | None = None) -> None:
    """Refuse renders that break the private, tagged, pinned rules (spec 7 and 9.7). Every container: no secret-like
    name or value, and no security setting (engine_env.forbidden). With the plan's `engine` (plan_deploy passes it:
    the requests name no gpubox-only field), a vLLM or TEI Model is network isolated, its env names are gpubox's own
    only (R58), and vLLM is at or above the CVE floor. `stop`, `start` and the Ray tests lint without one."""
    from gpubox.engines.images import VLLM_FLOOR, version_tuple
    from gpubox.targets.sagemaker.engine_env import ENGINE_ENV_NAMES, SGLANG_ONLY, SGLANG_PLUGIN, forbidden

    bad = _lint_error
    lint_names(reqs)
    want = {"gpubox:app", "gpubox:deployment", "gpubox:version"}
    for r in reqs:
        req, api = r["request"], r["api"]
        if r["action"] in {"create", "none"} and r["kind"] not in {*BLOB_KINDS, "log-group"}:
            tags = req.get("Tags")
            keys = set(tags) if isinstance(tags, dict) else {t["Key"] for t in tags or []}
            if api not in UNTAGGED and not want <= keys:  # lint_names still checks their names and ResourceId
                raise bad(f"{r['name']} is missing gpubox tags")
        if api == "sagemaker:CreateEndpointConfig":
            for v in req["ProductionVariants"]:
                for t in variant_types(v):
                    if instances.load()[t].gpu is not None and not v.get("InferenceAmiVersion"):
                        raise bad(f"GPU instance {t} without an InferenceAmiVersion")
            family = engine.family if engine is not None else ""
            if family in ENGINE_FAMILIES and req.get("EnableNetworkIsolation") is not True:
                raise bad(
                    f"endpoint config {r['name']} runs {family} without network isolation; engine deployments "
                    "are isolated"
                )
        if api == "sagemaker:CreateModel":
            env = req["PrimaryContainer"].get("Environment", {})
            for k, v in env.items():
                if (k not in ENGINE_ENV_NAMES and SECRET_ENV.search(k)) or SECRET_VALUE.search(v):
                    raise bad(f"container environment variable {k} looks like a secret")
            bad_env = forbidden(env)
            if engine is not None and engine.family == "image":  # spec 2.3 frees SAGEMAKER_* for an image, nothing else
                bad_env = [k for k in bad_env if not k.startswith("SAGEMAKER_")]
            if bad_env:
                raise bad(f"{r['name']} sets {', '.join(bad_env)}, a security setting gpubox never renders")
            if engine is None or engine.family not in ENGINE_FAMILIES:
                continue
            if req.get("EnableNetworkIsolation") is not True:
                raise bad(
                    f"{r['name']} runs {engine.family} without network isolation; engine deployments are isolated"
                )
            sglang = engine.family == "sglang"
            plugin = {k for k, v in SGLANG_PLUGIN.items() if env.get(k) == v} if sglang else set()
            unlisted = sorted(set(env) - (ENGINE_ENV_NAMES if sglang else ENGINE_ENV_NAMES - SGLANG_ONLY) - plugin)
            if unlisted:
                raise bad(f"{unlisted[0]} isn't an engine env name gpubox renders (the engine env is allowlist-only)")
            if engine.family == "vllm" and version_tuple(engine.version) < VLLM_FLOOR:
                floor = ".".join(map(str, VLLM_FLOOR))
                raise bad(f"vLLM {engine.version} is below gpubox's floor {floor} (CVE-2026-24779)")

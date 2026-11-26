"""gpubox.toml (per app) and ~/.gpubox/config.toml (user defaults), interfaces doc 5.2 and 5.3.

Both reject unknown keys, so neither file can carry consent, credentials or keys.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, cast, overload

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import tomli_w

from gpubox import fsops, ids, instances, safe_read
from gpubox.capped import read_small
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.serve_runtime.routes import RouteError, normalize, route_of

APP_FILE = "gpubox.toml"
UI_PORT = 8000  # gpubox ui's default port (human, 2026-10-13: "for gpubox, use default port 8000"), on loopback
# gpubox.toml's versions: 1 wrote the Hub's pipeline_tag as `task` (a hint); 2 (init since Task 10) writes the task it
# chose; 3 (M1b) adds the deployment spec's keys (its "v2": ruling R1) and names the warm window `warm_window` (R10).
HINT_VERSION, TASK_VERSION, VERSION = 1, 2, 3
VERSIONS = (HINT_VERSION, TASK_VERSION, VERSION)
V3_KEYS = frozenset(
    {
        "code",
        "env",
        "startup_timeout",
        "model_files",
        "network",
        "image",
        "gpu_ami",
        "warm_window",
        "train",
        "from_run",
        "gpus",
        "trust_remote_code",
        "rerank_template",
        "weights",
        "models",
        "code_repos",
        "logs",
        "metrics",
        "partition",
        "source",
    }
)


class TargetName(str, Enum):
    """gpubox.toml's `target`: where a deployment runs. Formats as its bare value on every Python (no StrEnum on 3.10)."""

    SAGEMAKER = "sagemaker"
    SAGEMAKER_TRAINING = "sagemaker-training"  # M1c: a SageMaker training job (gpubox train); [train] is its table
    EKS = "eks"
    EKS_TRAINING = "eks-training"  # spec 2026-11-06 B: a Ray Train RayJob on EKS (gpubox train --on eks)
    BEDROCK = "bedrock"  # M2a: a Bedrock model behind one application inference profile
    CLUSTER = "cluster"

    __str__ = str.__str__
    __format__ = str.__format__


# Ordered tuples, not sets: their order is printed in errors and the events schemas
TARGETS = tuple(TargetName)
SAGEMAKER_TARGETS = (TargetName.SAGEMAKER, TargetName.SAGEMAKER_TRAINING)
# the targets whose deployment is a run: [train], gpubox train
TRAININGS = (
    TargetName.SAGEMAKER_TRAINING,
    TargetName.EKS_TRAINING,
)
EKS_TARGETS = (TargetName.EKS, TargetName.EKS_TRAINING)  # the targets that live in a cluster: [eks]
SERVING_TARGETS = (TargetName.SAGEMAKER, TargetName.EKS)  # the endpoints on gpubox-run instances: your own app's code
# ray.train imports pyarrow and the Ray images lack it (k3d, 2026-11-06): a run on EKS vendors this pin (its wheel
# fits the images' Python 3.13 on x86_64)
PYARROW, TRAIN_PYARROW = "pyarrow", "21.0.0"
# no copies: no idle, wake or warm window in gpubox.toml
NO_ENDPOINT = (
    TargetName.SAGEMAKER_TRAINING,
    TargetName.EKS_TRAINING,
    TargetName.BEDROCK,
)
APP_KEYS = {  # every version's keys; _app_from refuses V3_KEYS below v 3 and `warm` at v 3
    "v",
    "deployment",
    "app",
    "model",
    "revision",
    "template",
    "task",
    "target",
    "region",
    "instance_type",
    "idle",
    "wake",
    "warm",
    "eks",
    "invoke",
    "engine",
    "engine_args",
    "scale",
    *V3_KEYS,
}
CODE_KEYS = {"dir", "entrypoint", "requirements", "system_packages"}
TRAIN_KEYS = {"data", "test", "spot", "max_runtime", "max_cost_usd", "nodes"}
TRAIN_NODES_MAX = 8  # distributed training (2026-11-06): the instances one run spans
# deploy-only keys: a training job has no endpoint, engine, scaling or idle window, and always runs network isolated
NOT_FOR_TRAINING = (
    "image",
    "engine",
    "engine_args",
    "scale",
    "invoke",
    "wake",
    "warm_window",
    "network",
    "idle",
    "gpu_ami",
    "startup_timeout",
    "task",
    "trust_remote_code",
    "weights",
    "models",
    "rerank_template",
    "partition",
    "source",
)
NOT_FOR_BEDROCK = (
    "image",
    "engine",
    "engine_args",
    "scale",
    "wake",
    "warm_window",
    "network",
    "idle",
    "gpu_ami",
    "startup_timeout",
    "model_files",
    "train",
    "from_run",
    "code",
    "env",
    "template",
    "trust_remote_code",
    "weights",
    "models",
    "rerank_template",
    "partition",
    "source",
)
# [models.<name>] (part D): extra engine models, one inference component each, on the main model's endpoint. The cap
# is the GPU count and a first version's size, not the session policy (its -m? slot names fit any count)
MODELS_MAX = 3
MODEL_KEYS = {"model", "revision", "task", "engine", "engine_args", "gpus", "model_files", "scale", "partition"}
MODEL_SCALE_KEYS = {"preset", "min", "max"}  # F2: a model's own bounds; the rest of [scale] is the deployment's
MODEL_ENGINES = ("vllm", "tei", "sglang")
TRAIN_RUNTIME_MIN_S, TRAIN_RUNTIME_MAX_S = 60, 36_000  # R14: the stack's TrainMaxRuntimeSeconds tops out at 10 h
NETWORKS = ("isolated", "open")
# botocore's ProductionVariantInferenceAmiVersion values for GPUs (the neuron one is for Inferentia, never allowlisted)
GPU_AMIS = (
    "al2-ami-sagemaker-inference-gpu-2",
    "al2-ami-sagemaker-inference-gpu-2-1",
    "al2-ami-sagemaker-inference-gpu-3-1",
    "al2023-ami-sagemaker-inference-gpu-4-1",
)
ECR_URI = re.compile(
    r"(?P<account>[0-9]{12})\.dkr\.ecr\.(?P<region>[a-z0-9-]+)\.amazonaws\.com/(?P<repo>[a-z0-9][a-z0-9._/-]{0,255})"
    r"(?::(?P<tag>[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})|@(?P<digest>sha256:[0-9a-f]{64}))\Z"
)
ENTRYPOINT = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*\Z")
DIR_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}\Z")
REQUIREMENT_FILES = ("requirements.txt", "pyproject.toml")  # R12: uv.lock and pylock.toml are exported first
ENV_KEY = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*\Z")
ENV_MAX_ENTRIES, ENV_VALUE_MAX, ENV_TOTAL_MAX = 90, 1024, 32 * 1024  # spec 2.3; SageMaker allows 100, gpubox keeps 10
RESERVED_ENV_PREFIXES = ("GPUBOX_", "AWS_")  # every runtime
ENGINE_ENV_PREFIXES = ("SAGEMAKER_",)  # gpubox owns these containers' env (engine, not image)
# The names gpubox sets in a Ray container, reserved from [env]. Not engine_env.ENGINE_ENV_NAMES (the vLLM/TEI
# allowlist render.lint exempts from the secret lint): a different set, so a different name. The one list of them:
# render.RAY_ENV's two, HF_HUB_OFFLINE (an isolated copy), PYTHONPATH (Task 6's deps), SM_RAYSERVE_APP (Task 4), and
# the image's own two (spec 2.3). config can't import render (render imports config), so Task 4's
# test_every_name_gpubox_sets_on_a_ray_container_is_reserved renders every one and checks it is here (or GPUBOX_*).
RESERVED_ENV_NAMES = frozenset(
    {
        "PYTHONPATH",
        "SM_RAYSERVE_APP",
        "RAYSERVE_BACKEND_URL",
        "CA_REPOSITORY_ARN",
        "RAY_prestart_worker_first_driver",
        "RAYSERVE_BACKEND_TIMEOUT",
        "HF_HUB_OFFLINE",
        "HF_MODULES_CACHE",
        "GPUBOX_WEIGHTS_OF",
    }
)
# The names render's image branch sets beside GPUBOX_* (Task 13: HF_HUB_OFFLINE on an isolated copy), reserved from an
# image's [env] too; render._container's image branch refuses any clash as the Ray branch does (a library caller).
IMAGE_ENV_NAMES = frozenset({"HF_HUB_OFFLINE"})
ENV_FIX = "remove it: [env] is plain text anyone who can describe the Model reads, so it holds no secrets (spec 5)"
MODEL_FILES_MAX = 64
# [weights.<name>] (2026-11-04, part C): another repo's weights in a custom Ray app, at GPUBOX_WEIGHTS_OF[<name>]
# a [weights.<name>] or [models.<name>] table's name (fullmatch)
TABLE_NAME = re.compile(r"[a-z0-9-]{1,31}")
WEIGHTS_MAX = 8
WEIGHTS_KEYS = {"model", "revision", "model_files"}
# [code_repos] (spec E2): each repo auto_map names code in, staged as plan's extra code-<n> (sorted), its .py alone
CODE_FILES = ("*.py",)
CODE_EXTRA = re.compile(r"code-[0-9]+")  # fullmatch: the name a [weights.<name>] can't take beside [code_repos]
_DURATION = re.compile(r"([0-9]{1,4})([smh])\Z")
STARTUP_MIN_S, STARTUP_MAX_S = 60, 3600  # both IC StartupParameters (60-3600 s)
INVOKE_KEYS = ("content_type", "accept", "custom_attributes", "example", "routes")  # spec 2.2; `stream` comes in M2
ENGINES = ("ray", "tei", "vllm", "sglang")  # deployment spec 3.1; empty: the plan selects by task and goal
GOALS = ("balanced", "latency", "throughput", "cost")  # perf design 2.2
SCALE_KEYS = {
    "goal",
    "preset",
    "min",
    "max",
    "target",
    "routing",
    "hold",
    "idle_after",
    "scale_out_after",
    "scale_in_after",
}
# EKS: Serve's upscale_delay_s and downscale_delay_s (Ray's defaults 30 s and 600 s); a second to an hour
DELAY_MIN_S, DELAY_MAX_S = 1, 3600
SPAN_MIN_S, SPAN_MAX_S = 15 * 60, 24 * 3600  # hold and idle_after; 24 h = CloudWatch's 1440 one-minute periods
# perf design 2.3: demo scales to 0; warm keeps one instance (k copies); auto is min..max with target tracking and
# PS8's guard; fixed is max..max. All priced. min and max are instances, each running k copies (render.per_instance).
PRESETS = ("demo", "warm", "auto", "fixed")
SCALE_MAX = 4  # the account-wide default quotas (instances across endpoints, per endpoint) allow this many
# `[scale] routing`: the endpoint's router. prefix-aware sends requests that start alike to the copy that
# already holds that prefix in its KV cache, which needs two copies to have any effect (see plan_warnings).
ROUTINGS = ("least-outstanding", "random", "prefix-aware")
ENGINE_ARG_KEY = re.compile(r"[a-z][a-z0-9_]{0,63}")  # used with fullmatch: `$` lets a trailing newline through
ENGINE_ARGS_MAX = 4096  # serialized characters: they become container env values (1024 each) and consent lines
ROUTES_MAX = 32
HEADER_MAX = 1024  # InvokeEndpoint's ContentType, Accept and CustomAttributes: at most 1024 printable ASCII characters
TASK_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")  # fullmatch; a Hub pipeline_tag, such as text-generation
EKS_KEYS = {
    "context",
    "namespace",
    "ship",
    "node_selector",
    "tolerations",
    "priority_class_name",
    "spot",
    "efa",
    "tracing",
    "head_cpu",
    "head_memory",
    "partition",
    "health_check_s",
    "ingress_per_copy",
    "nodes",
}
# [eks] ingress_per_copy (human 2026-11-10): an LLM's OpenAiIngress replicas per model copy, by halves and doubles so
# the render's numbers stay exact; 1 measured best (8B, one A100 a copy, spike 2026-11-10), 2 is Ray's 2:1, 0.125 the old 1:8
INGRESS_PER_COPY = (0.125, 0.25, 0.5, 1, 2, 4)
EKS_NODES_MAX = 4  # [eks] nodes: one SGLang video job over 1-4 nodes (measured to 4, docs/spikes/bench/eks-sglang.json)
HEALTH_CHECK_S = (5, 60)  # [eks] health_check_s: the worker readiness probe's period; 5 is KubeRay's own
MIG_PROFILE = re.compile(r"mig-[1-7]g\.[0-9]{1,3}gb")  # fullmatch; [eks] partition, as NVIDIA's device plugin names it
EKS_MAX_REPLICAS = 64  # [scale] max on EKS: a bound on a typo's node bill; each replica is one worker node
AWS_KEYS = {"profile", "region", "stack"}  # one stack `gpubox`: operator + runtime roles (human, 2026-10-11)
USER_EKS_KEYS = {"context"}
# [eks] head_cpu and head_memory: Kubernetes quantities, fullmatch; "2", "1.5" or "1500m", and "16Gi" or "512Mi"
CPU_QUANTITY = re.compile(r"([0-9]{1,5})m|[0-9]{1,2}(\.[0-9]{1,3})?")
MEMORY_QUANTITY = re.compile(r"([0-9]{1,6})(Gi|Mi)")
HEAD_CPU_RANGE, HEAD_GIB_RANGE = (0.5, 64), (1, 512)
# [logs] retention_days (spec 2026-11-09), and gpubox cluster create --log-retention-days: CloudWatch's own values
LOG_RETENTION_DAYS = (
    1,
    3,
    5,
    7,
    14,
    30,
    60,
    90,
    120,
    150,
    180,
    365,
    400,
    545,
    731,
    1096,
    1827,
    2192,
    2557,
    2922,
    3288,
    3653,
)
LOG_RETENTION_DEFAULT = 30
TOML_AT = re.compile(r"\((at line \d+, column \d+|at end of document)\)\Z")  # the suffix every tomllib error ends in
# S4 passed and its evidence is committed (docs/spikes/p6/s4s5s8.json, Task 0's table), so the default is "start"; the
# fail-safe without that evidence is "traffic" (R17), and Task 23's gate test holds the two together.
WAKE_DEFAULT = "start"
WAKE_CHOICES = ("start", "traffic")
WARM_DEFAULT_S, WARM_MIN_S, WARM_MAX_S = 4 * 3600, 15 * 60, 24 * 3600
_WARM = re.compile(r"([0-9]{1,4})([mh])\Z")  # ASCII digits only: \d would take a full-width 4 as a 4
# A warm window in a plan: whole minutes from 15 min to 24 h, or null, so format_warm shows exactly what is hashed.
WARM_S_SCHEMA = {
    "oneOf": [{"type": "null"}, {"type": "integer", "minimum": WARM_MIN_S, "maximum": WARM_MAX_S, "multipleOf": 60}]
}
NO_WINDOW = '`{key} = "none"` needs `wake = "traffic"`: with wake = "start" nothing would end the spend'


@dataclass
class EksConfig:
    context: str
    namespace: str
    ship: str | None = None
    node_selector: dict[str, str] = field(default_factory=dict)
    tolerations: list[dict] = field(default_factory=list)
    priority_class_name: str | None = None
    spot: bool = False  # the workers alone on a gpubox cluster's spot-and-on-demand pools (human 2026-10-28)
    efa: bool = False  # each GPU worker asks its type's EFA devices (human 2026-10-30: an option; serving gained none)
    tracing: bool = True  # the CloudWatch add-on's OpenTelemetry injection on both Ray pods (human 2026-10-29)
    head_cpu: str | None = None  # the Ray head's CPU request; None: render.head_size's (human 2026-10-30)
    head_memory: str | None = None  # its memory request and limit; None: render.head_size's
    gpubox_cluster: bool = False  # set by the plan on a gpubox-made cluster (its PriorityClasses), never by the toml
    gcs_redis: str | None = None  # set by the plan: a gpubox-made cluster's GCS cache (rediss://), never by the toml
    health_check_s: int = 5  # the worker readiness probe's period (HEALTH_CHECK_S); 5: KubeRay's own
    partition: str = ""  # MIG (spec 2026-11-09): the worker asks one nvidia.com/<partition>; "": whole GPUs
    ingress_per_copy: float = 1  # an LLM's ingress replicas per model copy (INGRESS_PER_COPY); 1: the measured best
    nodes: int = 1  # SGLang diffusion: one job over this many nodes, over EFA (human 2026-11-11: an opt-in option)


@dataclass
class InvokeConfig:
    """`[invoke]`: how to call the app, for `gpubox invoke`, the UI's request editor, its script panel and the
    deploy's smoke request (spec 2.2). No cloud effect: nothing to apply when it changes."""

    content_type: str | None = None
    accept: str | None = None
    custom_attributes: str | None = None  # raw InvokeEndpoint CustomAttributes, sent as it is
    example: str | None = None  # a file under the app directory: the default request body (any bytes)
    # the paths a custom container serves (normalized, unique); Task 9 and the UI read them
    routes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CodeConfig:
    """`[code]` (spec 2.2): the bundled directory, its Ray Serve import path, and the requirements file gpubox
    vendors. None means the default: config.yaml in the directory, else deployment:app; the search order for
    requirements (ship.vendor.find_requirements)."""

    dir: str = "app"
    entrypoint: str | None = None
    requirements: str | None = None


@dataclass(frozen=True)
class WeightsConfig:
    """One `[weights.<name>]` table: a Hub repo at a pinned revision (plan refuses "" with the sha to pin), and the
    globs that pick its files, as the top-level model_files does."""

    model: str
    revision: str = ""
    model_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainConfig:
    """`[train]` (M1c): the data folder under the project, the held-out test file under it, spot, and the run's
    limits (max_runtime, and the cost cap the human approves)."""

    data: str = "data"
    test: str = "test.jsonl"
    spot: bool = True
    max_runtime_s: int = 7200
    max_cost_usd: float = 25.0
    nodes: int = 1  # distributed training (spec 2026-11-06): the instances (SageMaker) or GPU nodes (EKS) one run spans


@dataclass(frozen=True)
class ModelSpec:
    """One `[models.<name>]` table: an extra engine model, served by its own inference component (part D)."""

    name: str
    model: str
    revision: str
    task: str
    engine: str = ""  # one of MODEL_ENGINES; empty: the plan selects by task and goal (never Ray)
    engine_args: dict = field(default_factory=dict)
    gpus: int | str | None = None
    model_files: tuple[str, ...] = ()
    preset: str = ""  # F2: its own `scale` preset (config.bounds reads these three); "": the main model's bounds
    scale_min: int = 0
    scale_max: int = 1
    partition: str = ""  # MIG: a profile of the instance type's GPU; "": whole GPUs


@dataclass
class AppConfig:
    deployment: str
    app: str
    model: str
    revision: str
    template: str  # provenance only (v2): the preset an older init used; nothing reads it for behaviour
    target: TargetName
    region: str | None = None
    instance_type: str | None = None
    idle: str = "on"
    eks: EksConfig | None = None
    wake: str = WAKE_DEFAULT  # "start" or "traffic" (P6 design 3.6)
    warm_s: int | None = WARM_DEFAULT_S  # the warm window; None: no window (traffic wake, or idle = "off")
    wake_set: bool = False  # gpubox.toml names `wake` itself (else the last approved choice is carried, Q4/R5)
    task: str = ""  # the catalog task (or custom) plan serves: init's choice (v 2) or the user's
    invoke: InvokeConfig | None = None
    engine: str = ""  # one of ENGINES; empty: the plan selects by task and goal
    engine_args: dict = field(default_factory=dict)  # structure checked here; the chosen engine's allowlist, later
    goal: str = "balanced"  # one of GOALS
    preset: str = "demo"  # one of PRESETS: warm is idle = "off" (MinCapacity 1, no window)
    scale_min: int = 0  # [scale] min: auto's floor in instances (0 when absent); bounds() has the other presets'
    scale_max: int = (
        1  # [scale] max: auto's and fixed's ceiling in instances (1 when absent); bounds() has the other presets'
    )
    scale_target: float | None = None  # [scale] target: in-flight requests per copy; None: the engine's own
    routing: str = "least-outstanding"  # one of ROUTINGS: a new endpoint config when it changes
    hold_s: int | None = None  # [scale] hold: a timed warm hold (900..86400 s); None: no hold
    idle_after_s: int | None = None  # [scale] idle_after: the idle tail before scale-in (900..86400 s); None: today's
    scale_out_s: int | None = None  # [scale] scale_out_after (EKS): Serve's upscale_delay_s; None: Ray's 30 s
    scale_in_s: int | None = None  # [scale] scale_in_after (EKS): Serve's downscale_delay_s; None: Ray's 600 s
    # `task` is an older init's Hub pipeline_tag (gpubox.toml v 1, before Task 10), read as a tag: never a choice
    # (Task 7 M5). The new init writes v 2, and `task` is its choice. dump_app writes the version it was read as.
    task_hint: bool = False
    v: int = TASK_VERSION  # the file's version; dump_app writes v 3 as it is, v 1 or 2 as task_hint says
    code: CodeConfig | None = None
    cluster: dict | None = None  # a gpubox-made cluster's cluster.json (M4d ruling 50, M4e ruling 62)
    env: dict[str, str] = field(default_factory=dict)
    startup_timeout_s: int | None = None
    model_files: tuple[str, ...] = ()
    network: str = ""  # "" = the version's default
    image: str = ""
    gpu_ami: str = ""
    train: TrainConfig | None = None
    gpus: int | str | None = None  # GPUs one copy of an own image or Ray app reserves: a count, or "all"
    from_run: str = ""  # a serving app's key: the training run whose model it deploys (deploy --from-run)
    rerank_template: str = ""  # the Ray rerank app's one string per pair, from the model card: {query}, {text}
    trust_remote_code: bool = False  # the human's opt-in: a Ray app may run the repo's own code (auto_map)
    weights: dict[str, WeightsConfig] = field(default_factory=dict)  # [weights.<name>]: a custom Ray app's other repos
    models: tuple[ModelSpec, ...] = ()  # [models.<name>] in declared order (part D)
    code_repos: dict[str, str] = field(default_factory=dict)  # [code_repos]: repo -> pinned sha ("": plan refuses)
    log_retention_days: int = LOG_RETENTION_DEFAULT  # [logs] retention_days: the endpoint's and each IC's log group
    detailed_metrics: bool = (
        True  # [metrics] detailed: the endpoint config's enhanced metrics and detailed observability
    )
    partition: str = ""  # MIG (spec 2026-11-09): the person's profile for one copy; "": whole GPUs, as before
    # where the model's files are when they aren't on the Hub (ship.sources): a folder, relative to the app dir or
    # absolute, or s3://<bucket>/<prefix>; "": the Hub repo `model` names
    source: str = ""
    purge: bool = False  # a plan input (never in gpubox.toml)


def code_of(cfg: AppConfig) -> CodeConfig:
    return cfg.code or CodeConfig()


@dataclass
class AwsConfig:
    profile: str | None = None
    region: str | None = None
    stack: str = "gpubox"


@dataclass
class UserConfig:
    aws: AwsConfig = field(default_factory=AwsConfig)
    eks_context: str = ""

    @classmethod
    def path(cls) -> Path:
        return Path.home() / ".gpubox" / "config.toml"

    @classmethod
    def load(cls, path: Path | None = None) -> UserConfig:
        path = path or cls.path()
        if not path.exists():
            return cls()
        data = _read(path)
        _unknown(path, data, {"aws", "eks"}, "config.toml (it never holds keys or tokens)")
        aws, eks = data.get("aws", {}), data.get("eks", {})
        if not isinstance(aws, dict) or not isinstance(eks, dict):
            raise _bad(path, "[aws] and [eks] must be tables")
        _unknown(path, aws, AWS_KEYS, "[aws]")
        _unknown(path, eks, USER_EKS_KEYS, "[eks]")
        return cls(
            aws=AwsConfig(
                profile=_str(path, aws, "profile", required=False),
                region=_str(path, aws, "region", required=False),
                stack=_str(path, aws, "stack", required=False) or "gpubox",
            ),
            eks_context=_str(path, eks, "context", required=False, empty_ok=True) or "",
        )


def _bad(path: Path | str, msg: str) -> GpuboxError:
    """`path` is shown as given: gpubox.toml's callers pass it through escape.shown (a cloned project may have named a
    folder on it), config.toml's don't (it is the person's own)."""
    return GpuboxError("preflight", "bad-config", f"{path}: {msg}", f"edit {path}")


def parse_warm(value: object, path: Path | str, key: str = "warm") -> int | None:
    """`warm = "4h"` (the default), "15m" to "24h", or "none" (traffic wake only): how long one approved deploy or
    start may stay warm before its scheduled scale-in to 0 (P6 design 3.6 item 2, Q5)."""
    if value is None:
        return WARM_DEFAULT_S
    if value == "none":
        return None
    m = _WARM.match(value) if isinstance(value, str) else None
    seconds = int(m[1]) * (60 if m[2] == "m" else 3600) if m else -1
    if not WARM_MIN_S <= seconds <= WARM_MAX_S:
        raise _bad(path, f'`{key}` must be from "15m" to "24h" (like "4h"), or "none"')
    return seconds


def duration_s(value: object) -> int:
    """ "30m" as seconds; -1 when `value` is not a duration (the caller's bounds refuse it)."""
    m = _DURATION.match(value) if isinstance(value, str) else None
    return int(m[1]) * {"s": 1, "m": 60, "h": 3600}[m[2]] if m else -1


def parse_span(value: object, path: Path | str, key: str) -> int:
    """`[scale] hold` or `idle_after`: "15m" to "24h", whole minutes (format_warm shows them exactly)."""
    seconds = duration_s(value)
    if not SPAN_MIN_S <= seconds <= SPAN_MAX_S or seconds % 60:
        raise _bad(path, f'`scale.{key}` must be from "15m" to "24h" (like "3h")')
    return seconds


def parse_duration(value: object, path: str) -> int:
    seconds = duration_s(value)
    if not STARTUP_MIN_S <= seconds <= STARTUP_MAX_S:
        raise _bad(path, '`startup_timeout` must be 1m to 60m (like "30m")')
    return seconds


def format_duration(s: int) -> str:
    return f"{s // 60}m" if s % 60 == 0 else f"{s}s"


def format_warm(s: int | None) -> str:
    """parse_warm's text for a window: whole hours as "4h", else minutes. A window of seconds it can't show exactly
    (parse_warm never gives one) is a bug, never rounded."""
    if s is None:
        return "none"
    if s % 60:
        raise ValueError(f"a warm window is whole minutes, not {s} s")
    return f"{s // 3600}h" if s % 3600 == 0 else f"{s // 60}m"


def _read(path: Path) -> dict:
    """config.toml (gpubox.toml is read through safe_read: load_app_bytes), under the small cap and non-blocking
    (capped.read_small, main's own). A link is followed: the person's own dotfile, which no project can plant."""
    data = read_small(path, follow=True)
    try:
        return tomllib.loads(data.decode("utf-8"))
    except UnicodeDecodeError as e:  # load_app_bytes's cause: a classified error, never an internal one
        raise _bad(path, "is not UTF-8 text") from e
    except tomllib.TOMLDecodeError as e:
        raise _bad(path, f"not valid TOML ({shown(str(e))})") from e


@overload
def _str(path: Path | str, data: dict, key: str, *, required: Literal[True] = True, empty_ok: bool = False) -> str: ...
@overload
def _str(path: Path | str, data: dict, key: str, *, required: bool, empty_ok: bool = False) -> str | None: ...
def _str(path: Path | str, data: dict, key: str, *, required: bool = True, empty_ok: bool = False) -> str | None:
    value = data.get(key)
    if value is None:
        if required:
            raise _bad(path, f"missing `{key}`")
        return None
    if not isinstance(value, str) or (not value and not empty_ok):
        raise _bad(path, f"`{key}` must be a {'string' if empty_ok else 'non-empty string'}")
    return value


def _keys(keys: list[str]) -> str:
    """Up to five key names from the file, each through the escaper, as `['a', 'b']`."""
    return "[" + ", ".join(f"'{shown(k)}'" for k in keys[:5]) + "]"


def _unknown(path: Path | str, data: dict, allowed: set[str], where: str) -> None:
    extra = sorted(set(data) - allowed)
    if extra:  # each key shown escaped: `depl\u{043E}yment`, a Cyrillic o, must not read as `deployment`
        raise _bad(path, f"unknown keys {_keys(extra)} in {where}")


NAMESPACE_RE = re.compile(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?\Z")  # a DNS-1123 label
CONTEXT_RE = re.compile(r"[!-~]{1,253}\Z")
# A PriorityClass name: a DNS-1123 subdomain, at most 253 (checked apart)
SUBDOMAIN_RE = re.compile(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?(?:\.[a-z0-9](?:[-a-z0-9]*[a-z0-9])?)*\Z")


def cpu_cores(q: str) -> float:
    """A CPU quantity CPU_QUANTITY takes, in cores (pure)."""
    return int(q[:-1]) / 1000 if q.endswith("m") else float(q)


def memory_gib(q: str) -> float:
    """A memory quantity MEMORY_QUANTITY takes, in GiB (pure)."""
    return int(q[:-2]) / (1 if q.endswith("Gi") else 1024)


def _eks(path: Path | str, raw, target: TargetName) -> EksConfig | None:
    if target not in EKS_TARGETS:
        if raw is not None:
            raise _bad(path, "[eks] is only for targets eks and eks-training")
        return None
    if not isinstance(raw, dict):
        raise _bad(path, f"target {target} needs an [eks] table with context and namespace")
    _unknown(path, raw, EKS_KEYS, "[eks]")
    ship = raw.get("ship")
    if ship not in (None, "s3", "configmap"):  # noqa: PLR6201  value from gpubox.toml may be a list or table (set membership would raise)
        raise _bad(path, "`eks.ship` must be s3 or configmap")
    selector = raw.get("node_selector", {})
    if not isinstance(selector, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in selector.items()
    ):
        raise _bad(path, "`eks.node_selector` must map strings to strings")
    tolerations = raw.get("tolerations", [])
    if not isinstance(tolerations, list) or not all(isinstance(t, dict) for t in tolerations):
        raise _bad(path, "`eks.tolerations` must be a list of tables")
    # Names, never free text (Task 17 review M-8): the consent card's where line shows both, and gpubox.toml is the
    # project's (a cloned one's too). The namespace as Kubernetes takes it; the context as a kubeconfig name with no space.
    context, namespace = _str(path, raw, "context"), _str(path, raw, "namespace", empty_ok=True)
    if not NAMESPACE_RE.match(namespace):
        raise _bad(path, "`eks.namespace` must be a Kubernetes namespace name (DNS-1123: a-z, 0-9 and -, at most 63)")
    if not CONTEXT_RE.match(context):
        raise _bad(path, "`eks.context` must be printable ASCII with no spaces, at most 253 characters")
    priority = raw.get("priority_class_name")
    if priority is not None and not (
        isinstance(priority, str) and len(priority) <= 253 and SUBDOMAIN_RE.match(priority)
    ):
        raise _bad(
            path, "`eks.priority_class_name` must be a PriorityClass name (DNS-1123: a-z, 0-9, - and ., at most 253)"
        )
    if type(spot := raw.get("spot", False)) is not bool:
        raise _bad(path, "`eks.spot` must be true or false")
    if type(efa := raw.get("efa", False)) is not bool:
        raise _bad(path, "`eks.efa` must be true or false")
    if type(tracing := raw.get("tracing", True)) is not bool:
        raise _bad(path, "`eks.tracing` must be true or false")
    head_cpu, head_memory = raw.get("head_cpu"), raw.get("head_memory")
    if head_cpu is not None and not (
        isinstance(head_cpu, str)
        and CPU_QUANTITY.fullmatch(head_cpu)
        and HEAD_CPU_RANGE[0] <= cpu_cores(head_cpu) <= HEAD_CPU_RANGE[1]
    ):
        raise _bad(path, '`eks.head_cpu` must be a CPU quantity from 0.5 to 64, like "4" or "1500m"')
    if head_memory is not None and not (
        isinstance(head_memory, str)
        and MEMORY_QUANTITY.fullmatch(head_memory)
        and HEAD_GIB_RANGE[0] <= memory_gib(head_memory) <= HEAD_GIB_RANGE[1]
    ):
        raise _bad(path, '`eks.head_memory` must be a memory quantity from 1Gi to 512Gi, like "16Gi" or "1536Mi"')
    partition = raw.get("partition", "")
    if not isinstance(partition, str) or (partition and not MIG_PROFILE.fullmatch(partition)):
        raise _bad(path, '`eks.partition` must be a MIG profile name, like "mig-3g.20gb"')
    if partition and target == TargetName.EKS_TRAINING:
        raise _bad(
            path, "`eks.partition` serves only: a training run spans whole GPUs (MIG has no NCCL between slices)"
        )
    health = raw.get("health_check_s", HEALTH_CHECK_S[0])
    if type(health) is not int or not HEALTH_CHECK_S[0] <= health <= HEALTH_CHECK_S[1]:
        raise _bad(
            path, f"`eks.health_check_s` must be a whole number of seconds, {HEALTH_CHECK_S[0]} to {HEALTH_CHECK_S[1]}"
        )
    ingress = raw.get("ingress_per_copy", 1)
    if type(ingress) not in {int, float} or ingress not in INGRESS_PER_COPY:
        raise _bad(path, "`eks.ingress_per_copy` must be 0.125, 0.25, 0.5, 1, 2 or 4 (ingress replicas per model copy)")
    if ingress != 1 and target == TargetName.EKS_TRAINING:
        raise _bad(path, "`eks.ingress_per_copy` is for an LLM's deploy: a training run has no ingress")
    nodes = raw.get("nodes", 1)
    if type(nodes) is not int or not 1 <= nodes <= EKS_NODES_MAX:
        raise _bad(path, f"`eks.nodes` must be a whole number, 1 to {EKS_NODES_MAX} (the nodes one video job runs on)")
    if nodes > 1 and target == TargetName.EKS_TRAINING:
        raise _bad(path, "`eks.nodes` is for an SGLang video deploy: a training run's nodes are [train] nodes")
    return EksConfig(
        context=context,
        namespace=namespace,
        ship=ship,
        node_selector=selector,
        tolerations=tolerations,
        priority_class_name=priority,
        spot=spot,
        efa=efa,
        tracing=tracing,
        head_cpu=head_cpu,
        head_memory=head_memory,
        partition=partition,
        health_check_s=health,
        ingress_per_copy=ingress,
        nodes=nodes,
    )


def _header(path: Path | str, raw: dict, key: str, *, empty_ok: bool) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or (not value and not empty_ok)
        or len(value) > HEADER_MAX
        or not all(" " <= c <= "~" for c in value)
    ):
        raise _bad(path, f"`invoke.{key}` must be at most {HEADER_MAX} printable ASCII characters")
    return value


def _engine(path: Path | str, data: dict) -> str:
    engine = data.get("engine", "")
    if "engine" in data and not (isinstance(engine, str) and engine in ENGINES):
        raise _bad(path, f"`engine` must be one of {', '.join(ENGINES)}")
    return engine


def _scale_int(path: Path | str, raw: dict, key: str, low: int, high: int) -> int | None:
    if key not in raw:
        return None
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _bad(path, f"`scale.{key}` must be a whole number from {low} to {high}")
    return value


def _scale(path: Path | str, raw, idle: str, v: int, target: TargetName = TargetName.SAGEMAKER) -> dict:
    """`[scale]`: goal, preset, min, max, target and routing. The preset defaults from `idle`: idle = "off" is the warm
    preset. `min` and `max` are instances, each running as many copies as its GPUs hold (render.per_instance), or on
    EKS Serve replicas, one per worker node, up to EKS_MAX_REPLICAS: they belong to auto (`min`..`max`) and fixed (`max`
    instances, always)."""
    default = "warm" if idle == "off" else "demo"
    out: dict[str, Any] = {
        "goal": "balanced",
        "preset": default,
        "min": 0,
        "max": 1,
        "target": None,
        "routing": ROUTINGS[0],
        "hold": None,
        "idle_after": None,
        "scale_out_after": None,
        "scale_in_after": None,
    }
    if raw is None:
        return out
    if not isinstance(raw, dict):
        raise _bad(path, "[scale] must be a table")
    _unknown(path, raw, SCALE_KEYS, "[scale]")
    goal = raw.get("goal", "balanced")
    if not (isinstance(goal, str) and goal in GOALS):
        raise _bad(path, f"`scale.goal` must be one of {', '.join(GOALS)}")
    out["goal"] = goal
    newer = sorted(k for k in raw if k != "goal")
    if newer and v < VERSION:
        raise _bad(path, f"`scale.{newer[0]}` needs v = 3: run gpubox init --upgrade (local only), then plan again")
    shorthand = "min" in raw and "preset" not in raw  # `min` alone means auto
    preset = raw.get("preset", "auto" if shorthand else default)
    if not (isinstance(preset, str) and preset in PRESETS):
        raise _bad(path, f"`scale.preset` must be one of {', '.join(PRESETS)}")
    out["preset"] = preset
    most, unit = (EKS_MAX_REPLICAS, "replicas") if target == TargetName.EKS else (SCALE_MAX, "instances")
    lo, hi = _scale_int(path, raw, "min", 0, most), _scale_int(path, raw, "max", 1, most)
    if shorthand and hi is None:
        hi = max(lo or 0, 1)
    if (lo is not None or hi is not None) and preset not in {"auto", "fixed"}:
        raise _bad(path, f'`scale.min` and `scale.max` go with preset = "auto" or "fixed", not "{preset}"')
    if preset in {"auto", "fixed"} and hi is None:
        raise _bad(path, f'preset = "{preset}" needs `scale.max` (1 to {most} {unit})')
    if preset == "fixed" and lo is not None:
        raise _bad(path, 'preset = "fixed" keeps `scale.max` instances: remove `scale.min`')
    if lo is not None and hi is not None and lo > hi:
        raise _bad(path, "`scale.min` is above `scale.max`")
    out["min"], out["max"] = lo or 0, hi or 1
    if "target" in raw:
        t = raw["target"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 < t <= 1000:
            raise _bad(path, "`scale.target` must be a number above 0 and at most 1000 (in-flight requests per copy)")
        out["target"] = float(t)
    if "routing" in raw:
        if not (isinstance(raw["routing"], str) and raw["routing"] in ROUTINGS):
            raise _bad(path, f"`scale.routing` must be one of {', '.join(ROUTINGS)}")
        out["routing"] = raw["routing"]
    for key in ("hold", "idle_after"):
        if key in raw:
            out[key] = parse_span(raw[key], path, key)
    for key in ("scale_out_after", "scale_in_after"):
        if key in raw:
            if not DELAY_MIN_S <= (seconds := duration_s(raw[key])) <= DELAY_MAX_S:
                raise _bad(path, f'`scale.{key}` must be from "1s" to "1h" (like "30s" or "10m")')
            out[key] = seconds
    if idle == "off" and preset == "demo":
        raise _bad(path, '`idle = "off"` is the warm preset: remove one of them')
    return out


def bounds(cfg: AppConfig | ModelSpec) -> tuple[int, int]:
    """The (min, max) instances the preset asks for (perf design 2.3): demo scales 0..1, warm keeps 1..1, auto is
    min..max, fixed is max..max. The scalable target's capacity is these times the copies an instance runs
    (target.plan_deploy)."""
    if cfg.preset == "warm":
        return 1, 1
    if cfg.preset == "fixed":
        return cfg.scale_max, cfg.scale_max
    if cfg.preset == "auto":
        return cfg.scale_min, cfg.scale_max
    return 0, 1


def _engine_args(path: Path | str, raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise _bad(path, "[engine_args] must be a table")
    bad = [k for k in raw if not ENGINE_ARG_KEY.fullmatch(k)]
    if bad:
        raise _bad(path, f"`engine_args` keys are lower-case words with underscores: {_keys(bad)}")
    if len(json.dumps(raw, sort_keys=True, default=str)) > ENGINE_ARGS_MAX:
        raise _bad(path, f"`engine_args` is over {ENGINE_ARGS_MAX} characters")
    return dict(raw)


def _routes(path: Path | str, raw) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(r, str) for r in raw) or len(raw) > ROUTES_MAX:
        raise _bad(path, f'`invoke.routes` must be a list of at most {ROUTES_MAX} route paths like "/predict"')
    try:
        return tuple(dict.fromkeys(normalize(r) for r in raw))
    except RouteError as e:  # its detail quotes the path through ascii()
        raise _bad(path, f"`invoke.routes`: {e.detail}") from e


def _invoke(path: Path | str, raw) -> InvokeConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _bad(path, "[invoke] must be a table")
    _unknown(path, raw, set(INVOKE_KEYS), "[invoke]")
    example = raw.get("example")
    if example is not None and (
        not isinstance(example, str) or not example or Path(example).is_absolute() or ".." in Path(example).parts
    ):
        raise _bad(path, "`invoke.example` must be a file path under the app directory, like examples/request.json")
    attrs = raw.get("custom_attributes")
    route = route_of(attrs) if isinstance(attrs, str) else None
    if route is not None:
        try:
            normalize(route)
        except RouteError as e:
            raise _bad(path, f"`invoke.custom_attributes`: {e.detail}") from e
    return InvokeConfig(
        content_type=_header(path, raw, "content_type", empty_ok=False),
        accept=_header(path, raw, "accept", empty_ok=False),
        custom_attributes=_header(path, raw, "custom_attributes", empty_ok=True),
        example=example,
        routes=_routes(path, raw.get("routes")),
    )


def _task(path: Path | str, data: dict) -> str:
    task = data.get("task", "")
    if "task" in data and not (isinstance(task, str) and TASK_RE.fullmatch(task)):
        raise _bad(path, "`task` must be a Hub task name like text-generation")
    return task


def parse_app(data: bytes, path: Path) -> tuple[str, dict]:
    """Decode and parse gpubox.toml's bytes: the shown path and the raw TOML table. A parse error names a line and column, never the content: only the position of
    tomllib's message is kept, since the rest can quote the file (`Cannot declare ('<key>',) twice`)."""
    where = shown(str(path))
    try:
        doc = tomllib.loads(data.decode("utf-8"))
    except UnicodeDecodeError as e:
        raise _bad(where, "is not UTF-8 text") from e
    except tomllib.TOMLDecodeError as e:
        at = TOML_AT.search(str(e))
        raise _bad(where, f"not valid TOML ({at.group(1) if at else 'somewhere'})") from e
    except RecursionError as e:  # a project writes it: nesting alone must not crash gpubox
        raise _bad(where, "nests arrays or tables deeper than gpubox reads") from e
    return where, doc


def load_app_bytes(data: bytes, path: Path) -> AppConfig:
    return _app_from(*parse_app(data, path))


def read_app_bytes(path: Path) -> bytes | None:
    """gpubox.toml's bytes, or None when it isn't there. A project (a cloned one too) writes it, so it is read
    through safe_read (R6): from the realpath above its app dir, with no link followed."""
    return safe_read.app_file(path.parent, path.name)


def load_app_if_present(path: Path) -> AppConfig | None:
    data = read_app_bytes(path)
    return None if data is None else load_app_bytes(data, path)


def load_app(path: Path) -> AppConfig:
    cfg = load_app_if_present(path)
    if cfg is None:
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"{shown(str(path))} not found",
            "run gpubox init <model-id>, or pass --dir or -d",
        )
    return cfg


def _code(path: str, raw, *, image: bool) -> CodeConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _bad(path, "[code] must be a table")
    _unknown(path, raw, CODE_KEYS, "[code]")
    if "system_packages" in raw:
        raise _bad(path, "`code.system_packages` is reserved for image builds (v1.1): bring an image with them")
    # Imported here: ship.bundle imports config (APP_FILE).
    from gpubox.ship.bundle import EXCLUDE_DIRS, excluded_by

    d = raw.get("dir", "app")
    if not (isinstance(d, str) and DIR_NAME.match(d)):  # DIR_NAME: never a dot name
        raise _bad(path, "`code.dir` must be one directory name beside gpubox.toml, like app (ruling R14)")
    if d in EXCLUDE_DIRS or excluded_by(d):  # included() checks parts under the root, so the root itself would ship
        raise _bad(
            path,
            f"`code.dir` names {_keys([d])}, a folder the bundle leaves out (or named like a key or "
            "credential file): put your code in another",
        )
    entry, req = raw.get("entrypoint"), raw.get("requirements")
    if image and (entry is not None or req is not None):
        raise _bad(path, "with `image`, your image decides what runs: remove code.entrypoint and code.requirements")
    if entry is not None and not (isinstance(entry, str) and ENTRYPOINT.match(entry)):
        raise _bad(path, "`code.entrypoint` must be a Ray Serve import path, module:attribute (like deployment:app)")
    if req is not None:
        name = Path(req).name if isinstance(req, str) else ""
        if name in {"uv.lock", "pylock.toml"}:
            raise _bad(
                path,
                "gpubox reads requirements.txt or pyproject.toml: run `uv export --format "
                "requirements-txt > requirements.txt` and point code.requirements at it",
            )
        if name not in REQUIREMENT_FILES or Path(req).is_absolute() or ".." in Path(req).parts:
            raise _bad(path, "`code.requirements` must be a requirements.txt or pyproject.toml under the app dir")
    return CodeConfig(dir=d, entrypoint=entry, requirements=req)


def _train(path: str, raw, code_dir: str, target: TargetName = TargetName.SAGEMAKER_TRAINING) -> TrainConfig:
    if not isinstance(raw, dict):
        raise _bad(path, "[train] must be a table")
    _unknown(path, raw, TRAIN_KEYS, "[train]")
    data, test = raw.get("data", "data"), raw.get("test", "test.jsonl")
    if not (isinstance(data, str) and DIR_NAME.match(data)) or data == code_dir:
        raise _bad(path, f"`train.data` must be one directory name beside gpubox.toml, not the code dir ({code_dir})")
    if not (isinstance(test, str) and 0 < len(test) <= 256) or Path(test).is_absolute() or ".." in Path(test).parts:
        raise _bad(path, "`train.test` must be one file under train.data (like test.jsonl): a relative path, no ..")
    spot, cost = raw.get("spot", target == TargetName.SAGEMAKER_TRAINING), raw.get("max_cost_usd", 25.0)
    if type(spot) is not bool:
        raise _bad(path, "`train.spot` must be true or false")
    if spot and target == TargetName.EKS_TRAINING:  # one knob on EKS: [eks] spot places the workers, as a deploy's
        raise GpuboxError(
            "preflight",
            "eks-train-no-spot",
            f"{path}: [train] spot = true, and on EKS [eks] spot places a run's workers",
            f"remove spot from [train] of {path}, and set spot = true in [eks] (a spot reclaim then ends the run)",
        )
    if type(cost) not in {int, float} or not 0 < cost <= 10_000:
        raise _bad(path, "`train.max_cost_usd` must be a number above 0, up to 10000")
    runtime = duration_s(raw.get("max_runtime", "2h"))
    if not TRAIN_RUNTIME_MIN_S <= runtime <= TRAIN_RUNTIME_MAX_S:
        raise _bad(path, '`train.max_runtime` must be from 1m to 10h (like "2h")')
    nodes = raw.get("nodes", 1)
    if type(nodes) is not int or not 1 <= nodes <= TRAIN_NODES_MAX:
        raise _bad(path, f"`train.nodes` must be a whole number from 1 to {TRAIN_NODES_MAX}")
    return TrainConfig(data=data, test=test, spot=spot, max_runtime_s=runtime, max_cost_usd=float(cost), nodes=nodes)


def _env(path: str, raw, *, image: bool) -> dict[str, str]:
    """The [env] table (spec 2.3, 5), refused here with a fix for the user, never later by render.lint (whose fix
    says "a gpubox render bug"): the same secret checks lint runs on every container, and the security settings lint
    refuses (engine_env.forbidden) on every container too. An image is freed only from what spec 2.3 frees it from:
    SAGEMAKER_* and the Ray names (PYTHONPATH and the rest of RESERVED_ENV_NAMES), never TRUST_REMOTE_CODE, vLLM's dev
    switches or the PROCESS_/CUSTOM_ families, so `image =` is no way around what `engine =` refuses (Task 13's lint
    says the same). render.lint stays the backstop for library callers."""
    # Imported here: render imports config (WAKE_DEFAULT), so a module-level import of it would cycle.
    from gpubox.targets.sagemaker.engine_env import forbidden
    from gpubox.targets.sagemaker.render import SECRET_ENV, SECRET_VALUE

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise _bad(path, "[env] must be a table of strings")
    if len(raw) > ENV_MAX_ENTRIES:
        raise _bad(path, f"[env] holds {len(raw)} entries; gpubox allows {ENV_MAX_ENTRIES}")
    total = 0
    for k, val in raw.items():
        if not ENV_KEY.match(k):
            raise _bad(path, f"[env] key {_keys([k])} must match [a-zA-Z_][a-zA-Z0-9_]*")
        if not isinstance(val, str):
            raise _bad(path, f"[env] {shown(k)} must be a string")
        if len(val) > ENV_VALUE_MAX:
            raise _bad(path, f"[env] {shown(k)} is over {ENV_VALUE_MAX} characters")
        if k.startswith(RESERVED_ENV_PREFIXES) or (
            k in IMAGE_ENV_NAMES if image else (k.startswith(ENGINE_ENV_PREFIXES) or k in RESERVED_ENV_NAMES)
        ):
            raise _bad(path, f"[env] {shown(k)} is reserved: gpubox sets it")
        if SECRET_ENV.search(k) or SECRET_VALUE.search(val):  # the value is never echoed
            raise _bad(path, f"[env] {shown(k)} looks like a secret: {ENV_FIX}")
        if forbidden({k: val}) and not (image and k.startswith(ENGINE_ENV_PREFIXES)):  # spec 2.3: SAGEMAKER_* only
            raise _bad(
                path,
                f"[env] {shown(k)} is a security setting or code path, which gpubox never sets on any "
                "container: remove it",
            )
        total += len(k) + len(val)
    if total > ENV_TOTAL_MAX:
        raise _bad(path, "[env] is over 32 KB in all")
    return dict(raw)


def _model_files(path: str, raw, model: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not model:
        raise _bad(path, "`model_files` needs `model`")
    if (
        not isinstance(raw, list)
        or not 0 < len(raw) <= MODEL_FILES_MAX
        or not all(isinstance(g, str) and 0 < len(g) <= 256 and not g.startswith("/") and ".." not in g for g in raw)
    ):
        raise _bad(path, f'`model_files` must be 1 to {MODEL_FILES_MAX} relative globs, like ["*Q4_K_M.gguf"]')
    return tuple(raw)


def _weights(path: str, raw, data: dict) -> dict[str, WeightsConfig]:
    """[weights.<name>] (part C): a custom Ray app's other repos, each with its own revision and model_files."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not 0 < len(raw) <= WEIGHTS_MAX:
        raise _bad(path, f'[weights] must hold 1 to {WEIGHTS_MAX} tables, like [weights.embed] model = "org/name"')
    if (
        data.get("task") != "custom"
        or data.get("target") not in SERVING_TARGETS
        or "image" in data
        or data.get("engine") not in {None, "", "ray"}
    ):
        raise _bad(
            path,
            '[weights] is for your own Ray app on sagemaker or eks: it needs task = "custom", and no '
            "`image` or other engine",
        )
    out: dict[str, WeightsConfig] = {}
    seen = {data.get("model") or None}
    for name, t in raw.items():
        if not TABLE_NAME.fullmatch(name):
            raise _bad(path, f"[weights.{shown(name)}]: a name is 1 to 31 lowercase letters, digits and -")
        where = f"[weights.{name}]"
        if not isinstance(t, dict):
            raise _bad(path, f"{where} must be a table with `model`")
        _unknown(path, t, WEIGHTS_KEYS, where)
        model = _str(path, t, "model")
        if not ids.MODEL_ID_RE.match(model):
            raise _bad(path, f"{where} `model` '{shown(model)}' is not a Hugging Face model ID like org/name")
        if model in seen:  # one staging and one copy per repo: the app loads it once and shares it
            raise _bad(path, f"{where} names {shown(model)}, which this gpubox.toml names already")
        seen.add(model)
        revision = _str(path, t, "revision", required=False) or ""
        if revision and not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise _bad(path, f"{where} `revision` must be a 40-character commit sha")
        out[name] = WeightsConfig(model, revision, _model_files(path, t.get("model_files"), model))
    return out


def _network(path: str, data: dict, target: TargetName) -> str:
    if "network" not in data:
        return ""
    n = data["network"]
    if n not in NETWORKS:
        raise _bad(path, "`network` must be isolated or open")
    if target != TargetName.SAGEMAKER:
        raise _bad(path, "`network` applies only to target sagemaker (gpubox applies no NetworkPolicy on EKS)")
    return n


def _image(path: str, data: dict, target: TargetName) -> str:
    if "image" not in data:
        return ""
    img = data["image"]
    if "engine" in data:
        raise _bad(path, "set engine or image, not both")
    if "engine_args" in data:
        raise _bad(path, "[engine_args] is for gpubox's engines; your image takes [env]")
    if not (isinstance(img, str) and ECR_URI.match(img)):
        raise _bad(
            path,
            "`image` must be an ECR image URI, <account>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag> "
            "or @sha256:<digest> (mirror other registries into a gpubox/ repo first)",
        )
    if target != TargetName.SAGEMAKER:
        raise _bad(path, "`image` applies only to target sagemaker")
    return img


def _gpu_ami(path: str, data: dict, image: str) -> str:
    if "gpu_ami" not in data:
        return ""
    if not image:
        raise _bad(path, "`gpu_ami` needs `image` (engines take their AMI from gpubox's lock)")
    if data["gpu_ami"] not in GPU_AMIS:
        raise _bad(path, f"`gpu_ami` must be one of {', '.join(GPU_AMIS)}")
    return data["gpu_ami"]


def _gpus(where: str, data: dict, target: TargetName) -> int | str | None:
    value = data.get("gpus")
    if value is None:
        return None
    if target not in SERVING_TARGETS:
        raise _bad(where, "`gpus` applies only to targets sagemaker and eks")
    if value != "all" and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise _bad(where, '`gpus` must be a positive whole number or "all"')
    return value


def _rerank_template(where: str, data: dict) -> str:
    value = data.get("rerank_template", "")
    if not isinstance(value, str) or (value and not ("{query}" in value and "{text}" in value)):
        raise _bad(where, "`rerank_template` is a string with {query} and {text}, as the model card joins them")
    return value


def _trust(where: str, data: dict, image: str) -> bool:
    value = data.get("trust_remote_code", False)
    if not isinstance(value, bool):
        raise _bad(where, "`trust_remote_code` must be true or false")
    if value and (
        image or data.get("engine") in {"vllm", "tei", "sglang"}
    ):  # R53: their images run code gpubox can't vet
        raise _bad(
            where,
            "`trust_remote_code` works only with a Ray app (the task's default app or task = "
            '"custom"): remove it, or remove `engine`/`image`',
        )
    return value


def _logs(where: str, data: dict, target: TargetName) -> int:
    """`[logs] retention_days`: the days CloudWatch keeps a SageMaker endpoint's and its ICs' log groups (default 30)."""
    if "logs" not in data:
        return LOG_RETENTION_DEFAULT
    if target != TargetName.SAGEMAKER:
        cause = {
            TargetName.SAGEMAKER_TRAINING: "a training job logs to the account's shared /aws/sagemaker/TrainingJobs group, which is "
            "the account's, not gpubox's: gpubox never sets its retention (down deletes the run's "
            "streams)",
            TargetName.BEDROCK: "Bedrock has no log groups of gpubox's",
        }.get(target, "an EKS app logs to its cluster's log groups")
        fix = f"remove [logs] from {where}" + (
            "; a gpubox-made cluster's retention is set with gpubox cluster create --log-retention-days N"
            if target in EKS_TARGETS
            else ""
        )
        raise GpuboxError("preflight", "bad-config", f"{where}: [logs] is for target sagemaker: {cause}", fix)
    raw = data["logs"]
    if not isinstance(raw, dict):
        raise _bad(where, "[logs] must be a table, like [logs] retention_days = 30")
    _unknown(where, raw, {"retention_days"}, "[logs]")
    days = raw.get("retention_days", LOG_RETENTION_DEFAULT)
    if type(days) is not int or days not in LOG_RETENTION_DAYS:
        raise _bad(
            where,
            f"`logs.retention_days` must be one of CloudWatch's values: {', '.join(map(str, LOG_RETENTION_DAYS))}",
        )
    return days


def _metrics(where: str, data: dict, target: TargetName) -> bool:
    """`[metrics] detailed`: SageMaker's enhanced metrics and detailed observability on the endpoint config (default
    true)."""
    raw = data.get("metrics")
    if raw is None:
        return True
    if target != TargetName.SAGEMAKER:
        raise _bad(
            where, "[metrics] applies only to target sagemaker: it is the endpoint config's MetricsConfig; remove it"
        )
    if not isinstance(raw, dict):
        raise _bad(where, "[metrics] must be a table, like [metrics] detailed = false")
    _unknown(where, raw, {"detailed"}, "[metrics]")
    value = raw.get("detailed", True)
    if not isinstance(value, bool):
        raise _bad(where, "`metrics.detailed` must be true or false")
    return value


def _code_repos(path: str, raw, data: dict) -> dict[str, str]:
    """[code_repos] (spec E2): the repos auto_map names code in (org/repo--module.Class), each "org/repo" = its
    commit sha ("" until pinned: plan refuses it with the sha); only with trust_remote_code = true."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not 0 < len(raw) <= WEIGHTS_MAX:
        raise _bad(path, f'[code_repos] must pin 1 to {WEIGHTS_MAX} repos, like "org/name" = "<commit sha>"')
    if data.get("trust_remote_code") is not True:
        raise _bad(
            path,
            "[code_repos] pins code that runs only with trust_remote_code = true: set it (the human's "
            "call), or remove [code_repos]",
        )
    for repo, sha in raw.items():
        if not ids.MODEL_ID_RE.match(repo):
            raise _bad(path, f"[code_repos] '{shown(repo)}' is not a Hugging Face model ID like org/name")
        if not isinstance(sha, str) or (sha and not re.fullmatch(r"[0-9a-f]{40}", sha)):
            raise _bad(path, f'[code_repos] "{shown(repo)}" must be a 40-character commit sha')
    for name in data.get("weights") or {}:
        if CODE_EXTRA.fullmatch(str(name)):  # plan stages the code repos as code-1, code-2, ...
            raise _bad(path, f"[weights.{shown(str(name))}]: with [code_repos], a name can't be code-<number>")
    return dict(raw)


def _models(where: str, raw, data: dict, target: TargetName) -> tuple[ModelSpec, ...]:
    """[models.<name>]: each an engine model with a pinned revision, on target sagemaker with an instance type."""
    if raw is None:
        return ()
    if target != TargetName.SAGEMAKER:
        raise _bad(where, "[models] applies only to target sagemaker (on EKS, several deployments share one cluster)")
    if not isinstance(raw, dict) or not 0 < len(raw) <= MODELS_MAX:
        raise _bad(where, f"[models] holds 1 to {MODELS_MAX} [models.<name>] tables")
    if "instance_type" not in data:
        raise _bad(where, "[models] needs `instance_type`: the models share that one GPU instance")
    out, repos = [], {data.get("model")}
    for name, t in raw.items():
        at = f"[models.{shown(name)}]"
        if not TABLE_NAME.fullmatch(name):
            raise _bad(where, f"{at}: a name is lowercase letters, digits and -, 1 to 31 characters")
        if not isinstance(t, dict):
            raise _bad(where, f"{at} must be a table")
        _unknown(where, t, MODEL_KEYS, at)
        for key in ("model", "revision", "task"):
            if not (isinstance(t.get(key), str) and t[key]):
                raise _bad(where, f"{at} needs `{key}`")
        if not ids.MODEL_ID_RE.match(t["model"]):
            raise _bad(where, f"{at}: `model` '{shown(t['model'])}' is not a Hugging Face model ID like org/name")
        if t["model"] in repos:
            raise _bad(where, f"{at}: {shown(t['model'])} is served already; each model is named once")
        repos.add(t["model"])
        if "engine" in t and t["engine"] not in MODEL_ENGINES:
            raise _bad(where, f"{at}: `engine` must be one of {', '.join(MODEL_ENGINES)}")
        out.append(
            ModelSpec(
                name=name,
                model=t["model"],
                revision=t["revision"],
                task=_task(where, t),
                engine=t.get("engine", ""),
                engine_args=_engine_args(where, t.get("engine_args")),
                gpus=_gpus(where, t, target),
                model_files=_model_files(where, t.get("model_files"), t["model"]),
                partition=_partition(where, t, data.get("instance_type"), at),
                **_model_scale(f"{where} {at}", t.get("scale")),
            )
        )
    if len({bool(m.partition) for m in out} | {"partition" in data}) > 1:
        raise GpuboxError(
            "preflight",
            "partition-mixed",
            f"{where}: some models set `partition` and some don't; "
            "SageMaker cuts every GPU of the endpoint the same way, so a whole-GPU model has no GPU left",
            f"set `partition` for the main model and every [models.<name>], or for none, in {where}",
        )
    return tuple(out)


def _partition(where: str, data: dict, itype, at: str = "") -> str:
    """`partition` (MIG, spec 2026-11-09): a profile of `itype`'s GPU, the person's choice; "" when unset."""
    p = _str(where, data, "partition", required=False)
    if p is None:
        return ""
    if not isinstance(itype, str) or itype not in instances.load():
        raise _bad(where, f"{at or '`partition`'} needs `instance_type`: a partition is a slice of that type's GPU")
    known = instances.partitions_of(itype)
    if known is None:
        raise GpuboxError(
            "preflight",
            "partition-not-supported",
            f"{where}: {itype} has no GPU partitions (MIG) on SageMaker",
            "use a p4d, p5, g7 or g7e type, or remove `partition`",
        )
    if p not in known[1]:
        raise GpuboxError(
            "preflight",
            "partition-unknown",
            f"{where}: {at + ' ' if at else ''}partition '{shown(p)}' isn't a profile of {itype}'s GPU",
            f"use one of {', '.join(known[1])}",
        )
    return p


def _model_scale(where: str, raw) -> dict:
    """A [models.<name>] table's own `scale` (F2): a preset name, or a table of preset, min and max, read by _scale's
    rules; {} without one (the main model's bounds). idle "on": the deployment's idle state isn't a model's preset."""
    if raw is None:
        return {}
    raw = {"preset": raw} if isinstance(raw, str) else raw
    if isinstance(raw, dict):
        _unknown(where, raw, MODEL_SCALE_KEYS, "scale")
    s = _scale(where, raw, "on", VERSION)
    return {"preset": s["preset"], "scale_min": s["min"], "scale_max": s["max"]}


def _app_from(where: str, data: dict) -> AppConfig:
    """gpubox.toml's checks; `where` is its path, already shown escaped."""
    _unknown(where, data, APP_KEYS, APP_FILE)
    v = data.get("v")
    if type(v) is not int or v not in VERSIONS:
        raise _bad(where, "`v` must be 1, 2 or 3")
    if v < VERSION:
        early = sorted(set(data) & V3_KEYS)
        if early:
            raise _bad(where, f"{_keys(early)} need v = 3: run gpubox init --upgrade (local only), then plan again")
    elif "warm" in data:
        raise _bad(where, 'in v = 3 the warm window is `warm_window` (like warm_window = "4h")')
    dep = _str(where, data, "deployment")
    if not ids.is_id(dep):
        raise _bad(where, f"`deployment` '{shown(dep)}' is not a gpubox ID")
    target = _str(where, data, "target")
    if target not in TARGETS:
        raise _bad(where, f"`target` must be one of {', '.join(TARGETS)}")
    target = TargetName(target)
    if target == TargetName.BEDROCK:  # before the idle and scale checks, whose fixes are an endpoint's
        for key in sorted(set(data) & set(NOT_FOR_BEDROCK)):
            raise _bad(where, f"`{key}` is for endpoints: Bedrock serves the model, so remove it for target bedrock")
        if data.get("task") != "chat":
            raise _bad(where, 'target bedrock serves chat only (task = "chat")')
    idle = data.get("idle", "on")
    if idle not in ("on", "off"):  # noqa: PLR6201  value from gpubox.toml may be a list or table (set membership would raise)
        raise _bad(where, "`idle` must be on or off")
    wake = data.get("wake", WAKE_DEFAULT)
    if wake not in WAKE_CHOICES:
        raise _bad(where, '`wake` must be "start" or "traffic"')
    warm_key = "warm_window" if v == VERSION else "warm"
    warm_s = parse_warm(data.get(warm_key), where, key=warm_key)
    scale = _scale(where, data.get("scale"), idle, v, target)
    goal, preset = scale["goal"], scale["preset"]
    floor = {"warm": 1, "fixed": scale["max"], "auto": scale["min"]}.get(preset, 0)
    # F2: one endpoint has one idle state, the main model's: a model's own floor needs the main one's (its window
    # would drain the floor, and no window would keep the instance with a card that says it scales to zero)
    # else refused below
    models = _models(where, data.get("models"), data, target) if target == TargetName.SAGEMAKER else ()
    warm = [m.name for m in models if m.preset and bounds(m)[0] >= 1]
    if warm and floor == 0:
        raise _bad(
            where,
            f"[models.{shown(warm[0])}] keeps a copy (its scale has a floor) and the main model scales to "
            "zero, and one endpoint has one idle state: give the main model a floor too (idle = "
            '"off", or scale.min = 1 with preset = "auto"), or set that model\'s min to 0',
        )
    if idle == "off" and floor == 0:  # review E-7: a kept copy needs a floor
        raise _bad(where, '`idle = "off"` keeps a copy: set `scale.min = 1` (preset = "auto"), or remove `idle`')
    if floor >= 1:  # an always-on floor has no warm window: its Min 0 / Max 0 would drain a fixed N (review E-7)
        idle = "off"
    if idle == "off":
        warm_s = None  # an always-warm copy the human approved: no window applies (3.6 item 4)
    elif warm_s is None and wake == "start":
        raise _bad(where, NO_WINDOW.format(key=warm_key))
    hold_s, idle_after_s = scale["hold"], scale["idle_after"]
    if "routing" in (data.get("scale") or {}) and target != TargetName.SAGEMAKER:
        raise _bad(where, "`scale.routing` applies only to target sagemaker: it picks the endpoint's router; remove it")
    if hold_s is not None and target != TargetName.SAGEMAKER:
        raise _bad(
            where, "`scale.hold` applies only to target sagemaker: it is a SageMaker keep-warm option; remove it"
        )
    if idle_after_s is not None and target not in SERVING_TARGETS:  # on EKS: Serve's downscale_to_zero_delay_s
        raise _bad(where, "`scale.idle_after` applies only to targets sagemaker and eks; remove it")
    for key in ("scale_out_after", "scale_in_after"):
        if scale[key] is not None and target != TargetName.EKS:
            raise _bad(
                where, f"`scale.{key}` applies only to target eks: it is a Ray Serve autoscaling delay; remove it"
            )
    if hold_s is not None and floor >= 1:
        raise _bad(
            where, "a hold needs scale to zero (min 0): a floor of 1 or more is warm already; remove `scale.hold`"
        )
    if hold_s is not None and warm_s is not None and hold_s > warm_s:
        raise _bad(
            where,
            f"`scale.hold` is longer than warm_window ({format_warm(warm_s)}), whose end scales the copy "
            "in: set warm_window to at least the hold",
        )
    if idle_after_s is not None and floor >= 1:
        raise _bad(
            where,
            "idle_after needs scale to zero (min 0): with a floor it would scale in all at once to the "
            "floor; remove `scale.idle_after`",
        )
    training = target in TRAININGS
    if training:
        for key in sorted(set(data) & set(NOT_FOR_TRAINING)):
            why = (
                "training jobs always run network isolated (IAM requires it): remove `network`"
                if key == "network"
                else f"`{key}` is for deployments: remove it for target {target}"
            )
            raise _bad(where, why)
        if "from_run" in data:
            raise _bad(where, f"`from_run` deploys a training run: it belongs on a target sagemaker app, not {target}")
    if training != ("train" in data):
        raise _bad(
            where,
            f"target {target} needs a [train] table" if training else f"[train] is for targets {', '.join(TRAININGS)}",
        )
    itype = _str(where, data, "instance_type", required=False)
    if itype is not None:
        if target not in SAGEMAKER_TARGETS:
            raise _bad(where, "`instance_type` applies only to target sagemaker")
        if training and itype not in instances.training():
            raise _bad(
                where,
                f"'{shown(itype)}' is not a training instance type ({', '.join(instances.shortlist(instances.training()))}"
                f"{instances.did_you_mean(itype, instances.training(), training=True)})",
            )
        if not training and itype not in instances.load():
            raise _bad(
                where,
                f"instance type '{shown(itype)}' is not in the allowlist ({', '.join(instances.shortlist(instances.picks()))}"
                f"{instances.did_you_mean(itype, instances.load())})",
            )
    model = _str(where, data, "model", empty_ok=True)
    if target == TargetName.BEDROCK and not ids.BEDROCK_MODEL_RE.match(model):
        raise _bad(
            where,
            f"`model` '{shown(model)}' is not a Bedrock model ID like <provider>.<name> or a "
            "geographic profile's <geo>.<provider>.<name> (us., eu., apac., jp., au.)",
        )
    if target != TargetName.BEDROCK and model and not ids.MODEL_ID_RE.match(model):
        raise _bad(where, f"`model` '{shown(model)}' is not a Hugging Face model ID like org/name")
    # Spec 2.3's Bedrock row: M1b wires these keys into the SageMaker render only, so on any other target they would
    # load and do nothing
    local = sorted({"code", "env", "startup_timeout"} & set(data))
    if local and target not in {*SAGEMAKER_TARGETS, TargetName.EKS_TRAINING}:
        raise _bad(where, f"{_keys(local)} apply only to target sagemaker in M1b; remove them for target {target}")
    image = _image(where, data, target)
    code = _code(where, data.get("code"), image=bool(image))
    if training and code and code.entrypoint is not None:
        raise _bad(where, "`code.entrypoint` is for deployments: a training job always runs <code.dir>/train.py")
    from_run = _str(where, data, "from_run", required=False) or ""
    if from_run and not ids.is_id(from_run):
        raise _bad(where, f"`from_run` '{shown(from_run)}' is not a gpubox ID")
    if from_run and target not in SERVING_TARGETS:
        raise _bad(where, "`from_run` applies only to targets sagemaker and eks")
    if "partition" in data and (target != TargetName.SAGEMAKER or image):
        raise _bad(where, "`partition` applies only to an engine model on target sagemaker (vllm or tei); remove it")
    return AppConfig(
        deployment=dep,
        app=_str(where, data, "app"),
        model=model,
        revision=_str(where, data, "revision", empty_ok=True),
        template=_str(where, data, "template", required=False, empty_ok=True) or "",
        target=target,
        region=_str(where, data, "region", required=False),
        instance_type=itype,
        idle=idle,
        eks=_eks(where, data.get("eks"), target),
        wake=wake,
        warm_s=warm_s,
        wake_set="wake" in data,
        task=_task(where, data),
        invoke=_invoke(where, data.get("invoke")),
        engine=_engine(where, data),
        engine_args=_engine_args(where, data.get("engine_args")),
        goal=goal,
        preset=preset,
        scale_min=scale["min"],
        scale_max=scale["max"],
        scale_target=scale["target"],
        routing=scale["routing"],
        hold_s=hold_s,
        idle_after_s=idle_after_s,
        scale_out_s=scale["scale_out_after"],
        scale_in_s=scale["scale_in_after"],
        task_hint=v == HINT_VERSION and "task" in data,
        v=v,
        code=code,
        env=_env(where, data.get("env"), image=bool(image)),
        startup_timeout_s=parse_duration(data["startup_timeout"], where) if "startup_timeout" in data else None,
        model_files=_model_files(where, data.get("model_files"), model),
        network=_network(where, data, target),
        image=image,
        gpu_ami=_gpu_ami(where, data, image),
        train=_train(where, data["train"], (code or CodeConfig()).dir, target) if training else None,
        gpus=_gpus(where, data, target),
        from_run=from_run,
        trust_remote_code=_trust(where, data, image),
        rerank_template=_rerank_template(where, data),
        weights=_weights(where, data.get("weights"), data),
        models=_models(where, data.get("models"), data, target),
        code_repos=_code_repos(where, data.get("code_repos"), data),
        log_retention_days=_logs(where, data, target),
        detailed_metrics=_metrics(where, data, target),
        partition=_partition(where, data, itype),
        source=_source(where, data, model, image),
    )


def _source(where, data: dict, model: str, image: str) -> str:
    """`source` (ship.sources): a folder or s3://<bucket>/<prefix> holding the model's files, for a serving app with a
    model and no own image (NOT_FOR_TRAINING and NOT_FOR_BEDROCK refuse it elsewhere)."""
    from gpubox.ship.sources import S3_URI

    value = _str(where, data, "source", required=False) or ""
    if not value:
        return ""
    if not model or image:
        raise _bad(where, "`source` holds the files of `model`, for an app with a model and no `image`")
    if value.startswith("s3://") and not S3_URI.match(value):
        raise _bad(where, f"`source` '{shown(value)}' is not an S3 URI like s3://<bucket>/<prefix>")
    return value


def dump_app(cfg: AppConfig) -> str:
    d: dict = {
        "v": cfg.v if cfg.v == VERSION else (HINT_VERSION if cfg.task_hint else TASK_VERSION),
        "deployment": cfg.deployment,
        "app": cfg.app,
        "model": cfg.model,
        "revision": cfg.revision,
    }
    if cfg.template:
        d["template"] = cfg.template
    if cfg.task:
        d["task"] = cfg.task
    d["target"] = cfg.target
    if cfg.engine:
        d["engine"] = cfg.engine
    if cfg.region:
        d["region"] = cfg.region
    if cfg.instance_type:
        d["instance_type"] = cfg.instance_type
    if cfg.target not in NO_ENDPOINT:  # no endpoint, so no idle, wake or warm window
        d["idle"] = cfg.idle
        if cfg.wake_set:  # a file that never named `wake` keeps not naming it: the human's last choice is carried
            d["wake"] = cfg.wake
        d["warm_window" if cfg.v == VERSION else "warm"] = format_warm(cfg.warm_s)
    if cfg.v == VERSION:  # TOML puts every top-level key before the first table
        if cfg.startup_timeout_s is not None:
            d["startup_timeout"] = format_duration(cfg.startup_timeout_s)
        if cfg.model_files:
            d["model_files"] = list(cfg.model_files)
        if cfg.partition:
            d["partition"] = cfg.partition
        if cfg.gpus is not None:
            d["gpus"] = cfg.gpus
        for key in ("network", "image", "gpu_ami", "from_run", "trust_remote_code", "rerank_template", "source"):
            if value := getattr(cfg, key):
                d[key] = value
    if cfg.eks:
        eks: dict = {"context": cfg.eks.context, "namespace": cfg.eks.namespace}
        if cfg.eks.ship:
            eks["ship"] = cfg.eks.ship
        eks["node_selector"] = cfg.eks.node_selector
        eks["tolerations"] = cfg.eks.tolerations
        if cfg.eks.priority_class_name:
            eks["priority_class_name"] = cfg.eks.priority_class_name
        if cfg.eks.spot:
            eks["spot"] = True
        if cfg.eks.efa:
            eks["efa"] = True
        if not cfg.eks.tracing:
            eks["tracing"] = False
        for key in ("head_cpu", "head_memory", "partition"):
            if value := getattr(cfg.eks, key):
                eks[key] = value
        if cfg.eks.health_check_s != HEALTH_CHECK_S[0]:
            eks["health_check_s"] = cfg.eks.health_check_s
        if cfg.eks.ingress_per_copy != 1:
            eks["ingress_per_copy"] = cfg.eks.ingress_per_copy
        if cfg.eks.nodes != 1:
            eks["nodes"] = cfg.eks.nodes
        d["eks"] = eks
    if cfg.engine_args:
        d["engine_args"] = dict(cfg.engine_args)
    scale: dict = {}
    if cfg.goal != "balanced":
        scale["goal"] = cfg.goal
    if cfg.preset != "demo" and cfg.v == VERSION:
        scale["preset"] = cfg.preset
    if cfg.v == VERSION:
        if cfg.preset == "auto" and cfg.scale_min:
            scale["min"] = cfg.scale_min
        if cfg.preset in {"auto", "fixed"}:
            scale["max"] = cfg.scale_max
        if cfg.scale_target is not None:
            scale["target"] = cfg.scale_target
        if cfg.routing != ROUTINGS[0]:
            scale["routing"] = cfg.routing
        if cfg.hold_s is not None:
            scale["hold"] = format_warm(cfg.hold_s)
        if cfg.idle_after_s is not None:
            scale["idle_after"] = format_warm(cfg.idle_after_s)
        if cfg.scale_out_s is not None:
            scale["scale_out_after"] = format_duration(cfg.scale_out_s)
        if cfg.scale_in_s is not None:
            scale["scale_in_after"] = format_duration(cfg.scale_in_s)
    if scale:
        d["scale"] = scale
    if cfg.invoke is not None:
        d["invoke"] = {
            k: (list(v) if k == "routes" else v) for k in INVOKE_KEYS if (v := getattr(cfg.invoke, k)) not in {None, ()}
        }
    if cfg.v == VERSION:
        if cfg.code is not None:
            code: dict = {"dir": cfg.code.dir}
            if cfg.code.entrypoint is not None:
                code["entrypoint"] = cfg.code.entrypoint
            if cfg.code.requirements is not None:
                code["requirements"] = cfg.code.requirements
            d["code"] = code
        if cfg.env:
            d["env"] = dict(cfg.env)
        if cfg.train is not None:
            t = cfg.train
            d["train"] = {
                "data": t.data,
                "test": t.test,
                "spot": t.spot,
                "max_runtime": format_duration(t.max_runtime_s),
                "max_cost_usd": t.max_cost_usd,
                **({"nodes": t.nodes} if t.nodes > 1 else {}),
            }
        if cfg.weights:
            d["weights"] = {
                n: {
                    "model": w.model,
                    **({"revision": w.revision} if w.revision else {}),
                    **({"model_files": list(w.model_files)} if w.model_files else {}),
                }
                for n, w in cfg.weights.items()
            }
        if cfg.models:
            d["models"] = {m.name: _model_table(m) for m in cfg.models}
        if cfg.code_repos:
            d["code_repos"] = dict(cfg.code_repos)
        if cfg.log_retention_days != LOG_RETENTION_DEFAULT:
            d["logs"] = {"retention_days": cfg.log_retention_days}
        if not cfg.detailed_metrics:
            d["metrics"] = {"detailed": False}
    return tomli_w.dumps(d)


def _model_table(m: ModelSpec) -> dict:
    """One [models.<name>] table as dump_app writes it: the keys it was read with."""
    t: dict = {"model": m.model, "revision": m.revision, "task": m.task}
    if m.engine:
        t["engine"] = m.engine
    if m.gpus is not None:
        t["gpus"] = m.gpus
    if m.model_files:
        t["model_files"] = list(m.model_files)
    if m.engine_args:
        t["engine_args"] = dict(m.engine_args)
    if m.partition:
        t["partition"] = m.partition
    if m.preset:
        t["scale"] = {
            "preset": m.preset,
            **({"min": m.scale_min} if m.preset == "auto" and m.scale_min else {}),
            **({"max": m.scale_max} if m.preset in {"auto", "fixed"} else {}),
        }
    return t


def upgrade(data: bytes, path: Path) -> tuple[int, AppConfig]:
    """The v 3 file a v1 or v2 gpubox.toml implies (spec 2.7), and the file's version. It works on the raw table, not
    on a loaded v1/v2 config, because load refuses a v1/v2 file that already holds a v 3 key (an agent added [env]
    first) with "run gpubox init --upgrade": that run must then work. So `v` is set to 3, `warm` is renamed
    warm_window, and a v1 file's `task` (the Hub's pipeline_tag, only ever a hint) is dropped, so plan chooses the
    task from the Hub as it does for a file without one; then every v 3 check runs (_app_from). A v 3 file comes back
    as it loads. Pure; cli's init --upgrade writes the result and moves <dir>/code/requirements.txt."""
    where, doc = parse_app(data, path)
    v = doc.get("v")
    if type(v) is int and v in {HINT_VERSION, TASK_VERSION}:  # any other `v` reaches _app_from as written: refused
        doc = dict(doc, v=VERSION)
        if "warm" in doc and "warm_window" not in doc:  # both: _app_from refuses `warm` at v 3, naming warm_window
            doc["warm_window"] = doc.pop("warm")
        if v == HINT_VERSION:
            doc.pop("task", None)
    cfg = _app_from(where, doc)  # refuses a `v` that isn't 1, 2 or 3 before this returns
    return cast("int", v), cfg


def write_app(path: Path, cfg: AppConfig) -> None:
    """A new gpubox.toml at `path`, through fsops.create_new_file (R2): it never writes through a link planted
    there, and one that is already there is file-exists."""
    fsops.create_new_file(path.parent, path.name, dump_app(cfg).encode())


def resolve_region(cli: str | None, app: AppConfig | None, user: UserConfig, profile: str | None = None) -> str | None:
    """gpubox's sources first (--region, the app's region, config.toml's aws.region), then AWS's own: AWS_REGION,
    then botocore's AWS_DEFAULT_REGION and the region of the profile (`profile`, else aws.profile, else AWS_PROFILE's
    or the default one). No AWS call."""
    if region := cli or (app.region if app else None) or user.aws.region or os.environ.get("AWS_REGION"):
        return region
    import botocore.session  # here: the CLI imports without botocore (test_baseline)
    from botocore.exceptions import BotoCoreError

    try:
        return botocore.session.Session(profile=profile or user.aws.profile).get_config_variable("region")
    except BotoCoreError:  # a profile or AWS config botocore can't read: none here, source_session names the error
        return None

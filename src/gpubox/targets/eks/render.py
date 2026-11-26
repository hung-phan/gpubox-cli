"""The EKS target's manifests, pure (M4 plan Task 3): in S3 mode the ServiceAccount `gpubox-<id>` (M4b ruling 36),
the code ConfigMap `gpubox-<id>-code` and the RayService `gpubox-<id>` (rulings 2, 5, 15, 16, 21 and 22), and the
linter that is the privacy guarantee. gpubox renders one fixed shape, so the linter is an allowlist: any key outside
that shape, at any level, is refused (that is how no Service, Ingress, Gateway, NetworkPolicy, host-level setting,
RBAC object or Secret gets in), then the values it pins: the names, the namespace, the labels, NewCluster, the Ray
version, the lock's images, the autoscaler and the scaling (rulings 27 and 28), S3 mode's copies of the one prefix,
and no token anywhere but the autoscaler's own mount."""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import math
import re
import tarfile
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import yaml

from gpubox import config, efa, ids, instances
from gpubox.contracts import engine_args
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.serve_runtime import stamp
from gpubox.ship import model_dir
from gpubox.targets.cluster.spec import (
    CAPACITY,
    CPU_MIXED,
    CPU_POOL,
    GPU_MIXED,
    NODEPOOL,
    POOL,
    PRIORITY_CLASSES,
    pool_toleration,
)
from gpubox.targets.eks.hardware import INSTANCE_LABEL, row_for
from gpubox.targets.eks.kube import ARN_RE, K8sObject
from gpubox.targets.prepare import entrypoint_of
from gpubox.targets.sagemaker.render import (
    CODE_FREE,
    FILES_TAG,
    SECRET_ENV,
    _add_user_env,
    extras_env,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from gpubox.config import AppConfig
    from gpubox.instances import Instance
    from gpubox.ship.bundle import Bundle
    from gpubox.targets.sagemaker.render import Extra

RAY_VERSION = images.engine("ray-cpu").version  # 2.59.0: KubeRay picks HTTP probes from it (2.53 and later)
GPU = "nvidia.com/gpu"
# Ray's autoscaler counts only resource keys ending in "gpu" (kuberay autoscaling_config._get_num_gpus), so a
# worker on one MIG slice says its GPU in num-gpus, or the autoscaler never makes it (the 2026-11-09 k3d run)
MIG_START = {"num-gpus": "1"}
# [eks] partition's resources: NVIDIA's device plugin (mixed strategy) names one slice nvidia.com/mig-<profile>
SLICES = sorted({f"nvidia.com/{p}" for _, profiles in instances.EKS_PARTITIONS.values() for p in profiles})


def slice_resource(part: str) -> str:
    """A MIG profile's extended resource (pure): mig-3g.20gb is nvidia.com/mig-3g.20gb."""
    return f"nvidia.com/{part}"


def accelerator(resources: dict) -> str:
    """The accelerator a container's resources ask (pure): a MIG slice's resource, else GPU (whether asked or not)."""
    return next((k for r in ("requests", "limits") for k in (resources.get(r) or {}) if k in SLICES), GPU)


# [eks] efa: a node's EFA devices; on Auto Mode the node gets its EFA interfaces only for a pod that asks. No hugepages
# request (EKS's page asks one): Auto Mode found no p4d.24xlarge for it, though the node it launches for EFA has them
# (spike 2026-10-30)
EFA = "vpc.amazonaws.com/efa"
# Ruling 34: every GPU node pool taints nvidia.com/gpu (the human's EKS Auto Mode clusters); a GPU worker tolerates it
GPU_TOLERATION = {"key": GPU, "operator": "Exists", "effect": "NoSchedule"}
# The head schedules nothing; its runtime-env agent's port pinned, since Ray 2.59's Ray Client server otherwise waits a
# fixed 30 s for the raylet to publish it and exits 1, which makes Ray kill the head (hyperpod try 4's ray-head churn)
HEAD_START = {"num-cpus": "0", "num-gpus": "0", "runtime-env-agent-port": "52367"}
AMD64 = {"kubernetes.io/arch": "amd64"}  # ruling 2: the pinned DLCs are amd64 only
# An image's node architecture, by its URI: none listed is amd64, as every image the lock pins today is. M4g's arm64
# Ray image goes here, and the node selector follows it (gpubox's pools allow both)
IMAGE_ARCH: dict[str, str] = {}
# On a gpubox-made cluster the head (and the KubeRay operator) is core infrastructure: gpubox-cpu, on-demand only
HEAD_POOL = {NODEPOOL: CPU_POOL, CAPACITY: "on-demand"}
AUTO = {"eks.amazonaws.com/compute-type": "auto"}  # an EKS Auto Mode node (M4e ruling 66)
# M4c ruling 43: on HyperPod both templates go only to Schedulable nodes, Passed deep health preferred (the HyperPod
# CLI's own, command_constants.py:19-23)
HEALTH, DEEP_HEALTH = "sagemaker.amazonaws.com/node-health-status", "sagemaker.amazonaws.com/deep-health-check-status"
HEALTH_AFFINITY = {
    "nodeAffinity": {
        "requiredDuringSchedulingIgnoredDuringExecution": {
            "nodeSelectorTerms": [{"matchExpressions": [{"key": HEALTH, "operator": "In", "values": ["Schedulable"]}]}]
        },
        "preferredDuringSchedulingIgnoredDuringExecution": [
            {
                "weight": 100,
                "preference": {"matchExpressions": [{"key": DEEP_HEALTH, "operator": "In", "values": ["Passed"]}]},
            }
        ],
    }
}


@dataclass(frozen=True)
class Placement:
    """Where HyperPod's pick puts the pods (M4c ruling 42): the head group's `ml.` type, or (M4e ruling 66) none and
    the head on an Auto Mode node."""

    head_type: str | None
    head_auto: bool = False
    # the worker type's Ready nodes' free room, each (whole CPUs, whole GiB, GPUs) (hyperpod try 7); (): unmeasured
    room: tuple[tuple[int, int, int], ...] = ()


def tolerates_gpu(t: dict) -> bool:
    """Whether a toleration tolerates GPU_TOLERATION's taint (pure): its key, or no key with Exists (every taint), on
    NoSchedule or every effect. A CPU worker that does could land on, and hold, a GPU node."""
    key = t.get("key") or None
    return (key == GPU or (key is None and t.get("operator") == "Exists")) and t.get("effect") in {
        None,
        "",
        "NoSchedule",
    }


SERVE_PORT = 8000
HEAD_CPU, HEAD_MEMORY = (
    "2",
    "4Gi",
)  # S6: the head peaked at 1.4 GiB; 2 CPUs: on 1, its agents start too slowly for Ray 2.59's fixed 30 s raylet wait (hyperpod try 5)
# M4g: the head (GCS, the Serve controller, its proxy, the autoscaler's view) grows with the workers the deploy may run,
# (most workers, CPU, memory): today's size, twice it (hyperpod try 11's faster head start), then the 8 CPU / 32 GB
# Ray's large-cluster guide starts a head at
HEAD_STEPS = ((4, HEAD_CPU, HEAD_MEMORY), (16, "4", "8Gi"), (config.EKS_MAX_REPLICAS, "8", "32Gi"))


# An LLM's head runs the 7 GB Ray LLM image: on an 8 GB node the image's page cache and the head's own files evict
# each other (spike 2026-10-29: 110 MB/s of re-reads, IO and memory PSI 90% full, GCS timeouts, the head dead in
# 3 min). 16 GB isn't enough either: a pipeline-parallel copy's head thrashed there (spike 2026-10-30) and so, on
# 2026-11-02, did a one-node LLM's 2 CPU / 11 GiB head (IO PSI 93%, GCS timeouts, killed by KubeRay); an 8 CPU /
# 28 GiB head on the same cluster started in ~4 min and used ~5% CPU under 64 streams, so every LLM head asks a 32 GB
# node's worth (human 2026-11-02: the head needs a good CPU and memory default)
LLM_HEAD_CPU, LLM_HEAD_GIB = 4, 28


def head_size(workers: int, *, llm: bool = False, eks: config.EksConfig | None = None) -> tuple[str, str]:
    """The head container's (CPU, memory) for a deploy of at most `workers` workers (pure; HEAD_STEPS), an LLM's at
    least LLM_HEAD_CPU and LLM_HEAD_GIB; [eks] head_cpu and head_memory, each where set, replace it."""
    if workers > config.EKS_MAX_REPLICAS:
        # audit 2026-11-17: a HyperPod plan sizes the head (worker_ceiling, which sums config.yaml's own max_replicas)
        # before any render refuses the count, and HEAD_STEPS stops at EKS_MAX_REPLICAS
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"the deploy would run {workers} workers, over the {config.EKS_MAX_REPLICAS} an EKS deploy runs",
            f"lower [scale] max, or app/config.yaml's deployments' max_replicas, to {config.EKS_MAX_REPLICAS} "
            "workers or less",
        )
    cpu, mem = next((cpu, mem) for most, cpu, mem in HEAD_STEPS if workers <= most)
    if llm:
        cpu, mem = str(max(int(cpu), LLM_HEAD_CPU)), f"{max(int(mem.removesuffix('Gi')), LLM_HEAD_GIB)}Gi"
    return (eks.head_cpu or cpu, eks.head_memory or mem) if eks else (cpu, mem)


WORKER_CPU, WORKER_MEMORY_GIB = "2", 8  # ruling 16: instances.CPU_AUTO_BYTES is 8 GiB x CPU_USABLE, one rule
# A GPU worker fitted to a HyperPod node's room asks no less (CPUs, GiB): the Ray processes and the engine's own
MIN_GPU_WORKER = (1, 4)
APP_MOUNT, WEIGHTS_MOUNT = "/gpubox/app", "/gpubox/weights"
RAY_TMP = "/tmp/ray"  # noqa: S108  an emptyDir mount path inside the pod, not a host temp file
LLM_HOME = f"{RAY_TMP}/home"  # an LLM pod's HOME, in that emptyDir
# Ruling 32: RAY_LOG_TO_STDERR puts the replicas' prints on the container streams that `gpubox logs` reads (Ray writes
# them to files under RAY_TMP otherwise). Its C++ processes' periodic stats dumps would then flood the streams with
# unprefixed lines, so they print once a day (a large positive interval: -1 would loop the GCS's PeriodicalRunner).
# Both are in the pod template, so they are part of the cluster hash (LOG_ENV in card.py)
LOG_ENV = {"RAY_LOG_TO_STDERR": "1", "RAY_event_stats_print_interval_ms": "86400000"}
RAY_ENV = {"PYTHONPATH": APP_MOUNT, **LOG_ENV}
# The head's dashboard waits 30 s for its 9 module processes, then exits; on a new node, IO-bound reading a freshly pulled
# image, they took longer (HyperPod LLM head, 2026-10-29: the dashboard failed 30.1 s after it spawned them)
HEAD_ENV = {"RAY_DASHBOARD_SUBPROCESS_MODULE_WAIT_READY_TIMEOUT": "300"}
# Every container of a pod with no GPU (the head, a CPU worker, their init containers, KubeRay's autoscaler): the CUDA
# images set NVIDIA_VISIBLE_DEVICES=all, and where a node's containerd runs the NVIDIA runtime by default (HyperPod's
# CPU nodes: M4c try 2, StartError with exit code 128) that start fails without a GPU; `void` makes it act as runc.
NO_GPU_ENV = {"NVIDIA_VISIBLE_DEVICES": "void"}
CONFIGMAP_MAX = 1_000_000
FETCH_MAX_FILES, FETCH_MAX_ARGV = 1000, 64 * 1024
# apply order: the ServiceAccount before the pods that run as it; a deploy's RayService or a training run's RayJob last
KINDS = ("ServiceAccount", "ConfigMap", "RayService", "RayJob", "Service", "StatefulSet")
TOPS = ("RayService", "RayJob", "StatefulSet")  # a StatefulSet: SGLang diffusion, a pod a node (EKS step 1)
API_VERSIONS = {
    "ServiceAccount": "v1",
    "ConfigMap": "v1",
    "RayService": "ray.io/v1",
    "RayJob": "ray.io/v1",
    "Service": "v1",
    "StatefulSet": "apps/v1",
}
FETCHER = "gpubox-weights"  # the worker's init container (rayservice.pod_failure reads its exit)
# Its memory limit: the Hub's xet downloader holds chunks in memory, and a 145 GB fetch OOMKilled at 4Gi (spike
# 2026-10-30, a 72B model on a p4d); it runs before the worker's containers, so a GPU worker's node has the room
FETCH_LIMIT = {True: "32Gi", False: "1Gi"}
# S3 mode (ruling 36): the init containers copy with the image's own aws CLI, as the Pod Identity role, the instance's
# metadata never asked: the worker the weights from where they are staged (human 2026-10-30: no second copy per
# deployment) and the deployment's own prefix's gpubox-deps/, the head that gpubox-deps/ alone
MODEL_MOUNT, DEPS_FETCHER = "/gpubox/model", model_dir.DEPS
S3_WEIGHTS, S3_DEPS = f"{MODEL_MOUNT}/{model_dir.WEIGHTS}", f"{MODEL_MOUNT}/{model_dir.DEPS}"
# A training run's (spec 2026-11-06 B): each worker's copy of the run's dataset, from the deployment's own prefix
DATA_FETCHER, S3_DATA = "gpubox-data", f"{MODEL_MOUNT}/gpubox-data"
# deploy --from-run (plan step 9): each worker's copy of the run's output, from the one prefix's gpubox-run/
RUN_FETCHER, S3_RUN = model_dir.RUN, f"{MODEL_MOUNT}/{model_dir.RUN}"
# [weights.<name>] (part C): each repo in the worker's `extra` emptyDir at EXTRA_MOUNT/<name>, in both modes, fetched
# (or copied) by its own init container, EXTRA_FETCHER<name>
EXTRA_MOUNT, EXTRA_FETCHER = f"/gpubox/{model_dir.EXTRA.removeprefix('gpubox-')}", f"{model_dir.EXTRA}-"
# One `aws s3 cp` per object, n at a time: one CLI process tops out near 430 MB/s whatever its request concurrency;
# 16 processes copied 65 GB to a p4d in 22 s against 151 s (2026-11-02). An empty prefix or a failed list fails. In
# Python, which every Ray image has: the Ray CPU and CUDA images have no xargs (2026-11-07: every S3-mode copy there
# failed "xargs: command not found"). A failed list exits with the CLI's own error, which pod_failure reads
COPY_SCRIPT = r"""import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
n, src, dst = int(sys.argv[2]), sys.argv[3], sys.argv[4]
b, _, p = src.removeprefix("s3://").partition("/")
os.makedirs(dst, exist_ok=True)
r = subprocess.run(["aws", "s3api", "list-objects-v2", "--bucket", b, "--prefix", p, "--query", "Contents[].[Key]",
        "--output", "text"], capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stderr.strip() or f"listing {src} failed")
keys = [k for k in r.stdout.splitlines() if k and k != "None"]
if not keys:
    sys.exit(f"no objects under {src}")
def cp(k):
    to = os.path.join(dst, k[len(p):])
    os.makedirs(os.path.dirname(to), exist_ok=True)
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", "--no-progress", f"s3://{b}/{k}", to], check=True)
with ThreadPoolExecutor(n) as pool:
    list(pool.map(cp, keys))
"""
S3_COMMAND = ("python3", "-c", COPY_SCRIPT, "gpubox-copy")  # then the processes, the source and the target
S3_PROCS = {True: "16", False: "4"}  # a GPU worker's copy (32Gi) and a CPU one's (1Gi): about 130 MB a process
# Each EKS deployment's own copy (Task 9 fix round, I1): its role reads that prefix alone, never the shared
# bundles/models/ of SageMaker's deployments
EKS_PREFIX = "bundles/eks/"
S3_SOURCE = re.compile(r"s3://(?P<bucket>[a-z0-9.-]+)/bundles/eks/(?P<dep>[^/]+)/[0-9a-f]{64}/(?P<rest>.*)\Z")
# one revision's staged weights (sagemaker.render.weights_prefix), the only shared prefix a pod reads
WEIGHTS_SOURCE = re.compile(
    rf"s3://(?P<bucket>[a-z0-9.-]+)/weights/[A-Za-z0-9._-]+--[A-Za-z0-9._-]+/[0-9a-f]{{40}}"
    rf"(?:{re.escape(CODE_FREE)})?(?:{re.escape(FILES_TAG)}[0-9a-f]{{16}})?/\Z"
)


def eks_role(dep: str) -> str:
    """S3 mode's Pod Identity role (bootstrap print --eks), at IAM's 64-character limit."""
    return f"gpubox-eks-{dep}"[:64]


def s3_prefix(dep: str, digest: str) -> str:
    """An EKS deployment's own one prefix in the gpubox bucket: bundles/eks/<id>/<digest>/."""
    return f"{EKS_PREFIX}{dep}/{digest}/"


FETCH_COMMAND = ("hf", "download")  # S1: huggingface_hub's own CLI is on the image's PATH
# The fetch's env, exactly (lint): no token, no telemetry or update check, and HF_HOME in the weights emptyDir, since
# the image's own isn't writable as root with every capability dropped (hf_xet's EACCES on k3d); xet's chunk cache off,
# so the node's disk holds no second copy of the weights
FETCH_ENV = {
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_UPDATE_CHECK": "1",
    "HF_HOME": f"{WEIGHTS_MOUNT}/.cache/hf-home",
    "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
}
# Ruling 5: KubeRay's BasePythonHealthCommand for both URLs in one process (the image has no wget; S4), the raylet's
# URL KubeRay's own Serve worker probe asks (pod.go, RayAgentRayletHealthPath), and then the head's Serve API
# (KubeRay's FQ_RAY_IP, its dashboard port): every deployment of every application has a RUNNING replica, or scales to
# 0, and every replica on this pod's Ray node (node_ip: the pod IP) is RUNNING. The proxy's /-/healthz passes once any
# HTTP backend is up, and an LLM's OpenAiIngress is up minutes before its LLMServer replicas (spike 2026-11-09: ready ~2
# min after a restart, all 40 STARTING); one restarted worker's replica was STARTING ~4 min while the other 39 RUNNING
# made the pod Ready (spike 2026-11-10). A replica has its node_ip once placed (Ray 2.59 deployment_state
# check_started), so a pod with none of its own (an idle worker, or a Ray app with fewer replicas than workers) passes
# only while no replica waits for a node: its proxy sends calls to RUNNING replicas anywhere. STOPPING replicas don't
# count (an ingress scale-in would take its pod out). A head the probe can't reach, or one with no Serve controller yet
# (Ray's empty controller_info), leaves the local checks to decide, so a head restart takes no worker out of service.
PROBE = (
    "import json, os, socket, urllib.request as r\n"
    "ok = all(b'success' in r.urlopen(u, timeout=2).read() for u in "
    f"('http://localhost:52365/api/local_raylet_healthz', 'http://localhost:{SERVE_PORT}/-/healthz'))\n"
    "try: apps = json.load(r.urlopen(f\"http://{os.environ['FQ_RAY_IP']}:8265/api/serve/applications/\", timeout=1))\n"
    "except OSError: apps = None\n"
    "apps = apps if apps and apps.get('controller_info') else None\n"
    "ip = socket.gethostbyname(socket.gethostname())\n"
    "ds = [d for a in apps['applications'].values() for d in a['deployments'].values()] if apps else []\n"
    "xs = [x for d in ds for x in d['replicas'] if x['state'] != 'STOPPING']\n"
    "mine = [x['state'] for x in xs if x.get('node_ip') == ip]\n"
    "up = apps is None or bool(apps['applications']) and all(a['deployments'] for a in apps['applications'].values()) "
    "and all(d['target_num_replicas'] == 0 or any(x['state'] == 'RUNNING' for x in d['replicas']) for d in ds) "
    "and all(s == 'RUNNING' for s in mine) and bool(mine or all(x.get('node_ip') for x in xs))\n"
    "exit(0 if ok and up else 1)"
)
# -I: the probe's Python skips PYTHONPATH, so it never loads the SDK the CloudWatch add-on injects there (about 1-2 s a
# start, measured on both Ray images; the probe's timeout is 5 s)
PROBE_COMMAND = ["python", "-I", "-c", PROBE]
# 5 s: KubeRay's head-probe timeout for a probe of several calls (here 2 + 2 + 1 s of urlopen, where 1 s timed out
# in a head restart: spike 2026-11-10); 3 failures in a row take a worker out, 10-20 s after it stops answering at
# period 5, where KubeRay's 1 took out 27 of 40 workers on slow answers
PROBE_TIMEOUT_S, PROBE_FAILURES = 5, 3
# [eks] tracing (human 2026-10-29: per workload, on by default): the CloudWatch add-on's operator injects its ADOT
# Python SDK into the pod's first container on this annotation, "true" naming its own default Instrumentation
TRACING = ("instrumentation.opentelemetry.io/inject-python", "true")
# With it: one service per deployment (the operator would name each pod), no ServiceEvents (every Ray process would
# log deployment events and wait about 13 s at exit for their export), and no spans for Ray's own gRPC and dashboard
# polling. The add-on sets the exporters, the X-Ray sampler and k8s.* attributes (Environment eks:<cluster>/<namespace>).
# No fastapi: its wrapper can't be pickled, and serve.ingress pickles the app, so Ray Serve LLM's OpenAI app never built
# (spike 2026-10-29: "cannot pickle '_thread._ThreadHandle'"; 2026-10-30: _InstrumentedFastAPI's WeakSet and locks, not
# threading, which stays: it carries the span into the runtime's model thread); gpubox's own server span is the
# runtime's (ingress.py). No jinja2: vLLM's chat template renders made a lone sub-ms trace each (spike 2026-10-30)
TRACING_OFF = "grpc_client,grpc_server,grpc_aio_client,grpc_aio_server,aiohttp-client,fastapi,jinja2"
# Logs that carry the trace (human 2026-10-30: plain text, no JSON): the runtime's replicas print the app's log lines
# with trace_id= and span_id= (serve_runtime.ingress.trace_logs); the logging instrumentation's own OTel handler stays
# off: with the add-on's logs exporter "none" it dropped every app `logging` line (spike 2026-10-30)
LOG_CORRELATION = {"OTEL_PYTHON_LOG_AUTO_INSTRUMENTATION": "false", "GPUBOX_TRACE_LOGS": "1"}
# Ruling 27: one cluster shape with KubeRay's in-tree autoscaler; idle lives in serveConfigV2. Serve's 15 quiet minutes
# (SageMaker's), then the autoscaler's 300 s idle timeout (human 2026-10-29), before the worker goes; PS4's Ray target, the one the skeleton's
# max_ongoing_requests=3 is sized for; the class both of gpubox's templates name, at the import path they bind it to
IDLE_DELAY_S, AUTOSCALER_IDLE_S, RAY_TARGET, SKELETON_DEPLOYMENT = 900, 300, 2, "App"
UPSCALE_DELAY_S, DOWNSCALE_DELAY_S = 30, 600  # Ray Serve's defaults, unless [scale] scale_out_after / scale_in_after
SKELETON_IMPORT = "deployment:app"
# Ruling 28: the autoscaler's kube token, mounted into the autoscaler container only, where the kubelet would put it
TOKEN_VOLUME, SA_PATH = "autoscaler-token", "/var/run/secrets/kubernetes.io/serviceaccount"
AUTOSCALER = {"cpu": "500m", "memory": "512Mi"}
# The autoscaler's start looks for the head node in GCS RAY_NUM_REDIS_GET_RETRIES times, 2 s apart (default 20: 40 s),
# then exits, and with the head's restartPolicy Never the whole head pod goes. An LLM head's raylet registered at about
# 40 s (spike 2026-10-29): 50 tries (human 2026-10-29), 100 s; a head that never registers still fails then. No
# AUTOSCALER_MAX_NUM_FAILURES: only the v1 autoscaler reads it (human 2026-10-29: fail fast, don't retry forever)
AUTOSCALER_ENV = {**NO_GPU_ENV, "RAY_NUM_REDIS_GET_RETRIES": "50"}
# Ruling 35: an LLM is Ray Serve LLM's OpenAI app over the weights the init container fetched, its env exactly LLM_ENV,
# its engine_kwargs on LLM_KWARGS (gpubox's vLLM allowlist and the two it sets), and vLLM's internal port off Serve's
# 8000 (a Kubernetes service link would make VLLM_PORT a URI, which vLLM refuses: Fact L4)
LLM_APP, LLM_IMPORT, VLLM_PORT = "llm", "ray.serve.llm:build_openai_app", "8004"
LLM_ENV = {"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
# An LLM's head and worker: Serve's HAProxy ingress and gRPC between deployments (spike 2026-11-09, 5 x p4d, 40
# copies: +12% tok/s at 1024 concurrent, +28% at 2048, TTFT p95 up to 2.3x lower; 1 node +1.5%). LLM pods only: the
# spike measured gpubox's own LLM app, and a Ray app's handle calls are the person's code, untested over gRPC
LLM_SERVE_ENV = {"RAY_SERVE_ENABLE_HA_PROXY": "1", "RAY_SERVE_USE_GRPC_BY_DEFAULT": "1"}
# OpenAiIngress replicas per LLM replica, [eks] ingress_per_copy's default. Ray Serve LLM 2.58's ingress default is
# autoscaling with max_replicas 1 and target_ongoing_requests 1e9 (ingress.py DEFAULT_INGRESS_OPTIONS, Serve's
# AutoscalingConfig), so one replica takes every call: it capped near 90 req/s at 40 copies (spike 2026-11-09). 1:1
# against 1:8 at 40 copies (spike 2026-11-10, 5 x p4d): +35% tok/s at 2048 concurrent, 2.3x at 4096, lower TTFT/ITL
# from 256 up; Ray's 2:1 was within noise of 1:1
INGRESS_PER_COPY = 1
# Each OpenAiIngress replica's Ray CPUs (Serve's default 1; Ray Serve LLM's builder sets no num_cpus for it), one
# constant so a test can try another and the product can ship the measured one
INGRESS_CPUS = 1
LLM_KWARGS = frozenset(engine_args.VLLM) | {
    "gpu_memory_utilization",
    "tensor_parallel_size",
    "performance_mode",
    "pipeline_parallel_size",
    "otlp_traces_endpoint",
}
# [eks] tracing on an LLM: vLLM's own span per request (gen_ai.* latencies and tokens) to the CloudWatch add-on's agent,
# the endpoint its operator injects (spike 2026-10-30: Ray Serve LLM 2.58 makes no request span and passes no trace
# headers to vLLM, so each is a trace of its own); the linter holds the value to it
LLM_TRACES = "http://cloudwatch-agent.amazon-cloudwatch:4316/v1/traces"
# The most nodes one LLM copy spans by pipeline parallel (human 2026-10-30), one stage a worker
PP_MAX = 8
LLM_KEY = "ray-llm"  # its lock entry: the head's image too (ruling 34)
LLM_CONFIG_KEYS = frozenset({"model_loading_config", "engine_kwargs", "deployment_config", "runtime_env"})
SERVE_ENV_FIX = (
    "remove it: gpubox sets its own GPUBOX_*, PYTHONPATH and HF_HUB_OFFLINE, and the Serve config, which "
    "anyone who can read the RayService reads, holds no secrets"
)

# Ruling 31: the RayService's cluster hash (what a redeploy compares), and the worker's placement hash, which carries
# into KubeRay's own cluster hash the fields that hash mutes (tolerations, the replica bounds)
CLUSTER, PLACEMENT = "gpubox/cluster-sha256", "gpubox/placement-sha256"
# the copies `gpubox idle off` brings back: [scale] min, 1 at least (idle on writes min_replicas 0 over it)
MIN_COPIES = "gpubox/min-copies"
# F1: the replicas `gpubox idle off` brings back for each deployment with its own min_replicas, JSON by "<app>/<name>"
OWN_MIN = "gpubox/own-min-copies"
NODES = "gpubox/nodes"  # an SGLang StatefulSet's [eks] nodes a copy; its running replicas are nodes x copies
COPIES = "gpubox/copies"  # and its [scale] max copies: what start brings back
# Karpenter (EKS Auto Mode consolidates after 5 min) never evicts an always-on serving pod; this value only (lint)
DO_NOT_DISRUPT = ("karpenter.sh/do-not-disrupt", "true")


def rayservice_name(dep: str) -> str:
    return f"gpubox-{dep}"


def code_name(dep: str) -> str:
    return f"gpubox-{dep}-code"


def s3_where(cluster_arn: str) -> tuple[str, str] | None:
    """S3 mode's (bucket, region) for a cluster (pure): the gpubox stack's bucket rule, gpubox-<account>-<region>, in
    the account and region its EKS ARN names; None for a cluster with no ARN (k3d's), which has no S3 mode."""
    m = ARN_RE.match(cluster_arn)
    return (f"gpubox-{m['account']}-{m['region']}", m["region"]) if m else None


def serve_service(dep: str) -> str:
    return f"gpubox-{dep}-serve-svc"  # the ClusterIP Service KubeRay makes for a RayService


def labels_of(cfg: AppConfig) -> dict[str, str]:
    return {
        "app.kubernetes.io/managed-by": "gpubox",
        "gpubox/app": ids.slugify(cfg.app)[:63],
        "gpubox/deployment": cfg.deployment,
    }


def _namespace(cfg: AppConfig) -> str:
    if cfg.eks is None:
        raise ValueError("an EKS render needs gpubox.toml's [eks]")
    return cfg.eks.namespace


def service_account(cfg: AppConfig) -> dict:
    """S3 mode's ServiceAccount `gpubox-<id>` (ruling 36): the identity the Pod Identity association names, with no
    token mounted, and its spec hash (plan.deploy.requests_for compares the live one's)."""
    meta = {"name": rayservice_name(cfg.deployment), "namespace": _namespace(cfg), "labels": labels_of(cfg)}
    meta["annotations"] = {"gpubox/spec-sha256": ids.content_hash({"metadata": meta, "automount": False})}
    return {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": meta, "automountServiceAccountToken": False}


def _too_large(size: int) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "bundle-too-large",
        f"app/ takes at least {size} bytes in a ConfigMap (the cap is {CONFIGMAP_MAX})",
        "the code rides a ConfigMap in both EKS modes, at most 1 MiB of app/: keep "
        "data and weights out of app/ (gpubox stages the weights), or deploy on SageMaker",
    )


def _files(bundle: Bundle) -> list[tuple[str, bytes, bool]]:
    """(path below app/, bytes, executable) for each regular file of the bundle's tar.gz, read in memory; past the
    cap by the tar's own sizes, before any file is read."""
    with tarfile.open(fileobj=io.BytesIO(bundle.data), mode="r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        if (size := sum(m.size for m in members)) > CONFIGMAP_MAX:
            raise _too_large(size)
        return [(m.name, tar.extractfile(m).read(), bool(m.mode & 0o100)) for m in members]  # pyrefly: ignore[missing-attribute]  a regular member always has a file object


def _key(path: str) -> str:
    return f"f-{hashlib.sha256(path.encode()).hexdigest()[:16]}"


def code_items(bundle: Bundle) -> list[dict]:
    """The code volume's items: each key at its path, with mode 0755 only where the tar marks the file executable."""
    return [{"key": _key(p), "path": p, **({"mode": 0o755} if x else {})} for p, _, x in _files(bundle)]


def code_configmap(cfg: AppConfig, bundle: Bundle) -> dict:
    data, binary = {}, {}
    for path, raw, _ in _files(bundle):
        try:
            data[_key(path)] = raw.decode("utf-8")
        except UnicodeDecodeError:
            binary[_key(path)] = base64.b64encode(raw).decode()
    meta = {
        "name": code_name(cfg.deployment),
        "namespace": _namespace(cfg),
        "labels": labels_of(cfg),
        "annotations": {"gpubox/bundle": bundle.sha256},
    }
    cm = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": meta, "data": data}
    if binary:
        cm["binaryData"] = binary
    if (size := len(json.dumps(cm).encode())) > CONFIGMAP_MAX:
        raise _too_large(size)
    return cm


def _walk(node, path: str = "") -> Iterator[tuple[str, object, object]]:
    """(path, key or index, value) for every entry of a parsed document, depth first."""
    entries = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for k, v in entries:
        here = f"{path}.{k}" if isinstance(node, dict) else f"{path}[{k}]"
        yield here, k, v
        yield from _walk(v, here)


def _serve_env_problem(doc, *, everywhere: bool) -> str | None:
    """The first env_vars name in a Serve config, at any level, that looks like a secret, or that would override a
    name gpubox sets (config's reserved names): anywhere in the app's own config.yaml (`everywhere`), and at the
    deployment level of the rendered one, whose application level holds gpubox's own names. Serve merges a
    deployment's env_vars over its application's, and both over the container's, so the deeper one wins."""
    for path, k, v in _walk(doc):
        if k != "env_vars" or not isinstance(v, dict):
            continue
        for name in map(str, v):
            if SECRET_ENV.search(name):
                return f"{path[1:]}.{name} looks like a secret"
            reserved = name.startswith(config.RESERVED_ENV_PREFIXES) or name in config.RESERVED_ENV_NAMES
            # manifests' application level (HF_MODULES_CACHE: trust_remote_code's, which the lint refused before E2)
            gpubox_sets = name.startswith("GPUBOX_") or name in {"HF_HUB_OFFLINE", "HF_MODULES_CACHE"}
            if reserved and (everywhere or ".deployments[" in path or not gpubox_sets):
                return f"{path[1:]}.{name} would override gpubox's own {name}"
    return None


def applications(bundle: Bundle, cfg: AppConfig) -> list[dict]:
    """The Serve applications of the bundle's own config.yaml (review I1): each application's name, route_prefix,
    import_path, deployments and args as they are, and its runtime_env.env_vars. entrypoint_for's rules apply (no
    runtime_env key but env_vars, anywhere), and so does _serve_env_problem everywhere. Without a config.yaml: one application
    `app` at entrypoint_for's import path ([code] entrypoint, else deployment:app)."""
    if cfg.v < config.VERSION:
        raise GpuboxError(
            "preflight",
            "eks-needs-v3",
            f"gpubox.toml is v {cfg.v}; the EKS target needs v {config.VERSION}",
            "run gpubox init --upgrade",
        )
    text = next((raw for p, raw, _ in _files(bundle) if p == "config.yaml"), None)
    entry = entrypoint_of(cfg, text, config.code_of(cfg).dir)  # refuses what entrypoint_for refuses
    if text is None:
        return [{"name": "app", "route_prefix": "/", "import_path": entry}]
    doc = yaml.safe_load(text)  # entrypoint_of has read it
    apps = doc.get("applications") if isinstance(doc, dict) else None
    if not isinstance(apps, list) or not all(isinstance(a, dict) and {"name", "import_path"} <= set(a) for a in apps):
        raise GpuboxError(
            "preflight",
            "config-yaml-invalid",
            "app/config.yaml has no list of applications, each with a name and an import_path",
            "fix it: the Ray image reads it at every start",
        )
    if problem := _serve_env_problem(doc, everywhere=True):
        raise GpuboxError("preflight", "lint", f"app/config.yaml's {problem}", SERVE_ENV_FIX)
    out = []
    for a in apps:
        app = {k: a[k] for k in ("name", "route_prefix", "import_path", "deployments", "args") if k in a}
        rt = a.get("runtime_env") or {}
        env = rt.get("env_vars") if isinstance(rt, dict) else None
        if (
            not isinstance(rt, dict)
            or not isinstance(env or {}, dict)
            or any(isinstance(v, (dict, list)) for v in (env or {}).values())
        ):
            raise GpuboxError(
                "preflight",
                "config-yaml-invalid",
                f"app/config.yaml's application {shown(str(a['name']))}"
                " has a runtime_env.env_vars that isn't a mapping of names to values",
                "fix it: the Ray image reads it at every start",
            )
        if env:
            app["runtime_env"] = {"env_vars": env}
        out.append(app)
    return out


def scaling(
    low: int = 0,
    most: int = 1,
    target: float = RAY_TARGET,
    to_zero: int = IDLE_DELAY_S,
    up: int = UPSCALE_DELAY_S,
    down: int = DOWNSCALE_DELAY_S,
    start: int | None = None,
) -> dict:
    """Ruling 27's autoscaling_config for each Serve deployment gpubox scales (pure): `low` to `most` replicas, one per
    worker (M4g), Serve's target and delays; at zero (`low` 0) after `to_zero` quiet seconds. `start`: the replicas a
    deploy begins with (a filled node's `most`: it bills whole, so its copies serve from the start), else max(low, 1)."""
    return {
        "min_replicas": low,
        "initial_replicas": start or max(low, 1),
        "max_replicas": most,
        "target_ongoing_requests": target,
        "upscale_delay_s": up,
        "downscale_delay_s": down,
        "downscale_to_zero_delay_s": to_zero,
    }


def cfg_scaling(cfg: AppConfig, target: float = RAY_TARGET, start: int | None = None) -> dict:
    """[scale] as scaling() (pure, 2026-10-29): the preset's bounds (config.bounds; idle off keeps one at least),
    `target` (`target`: the Ray app's RAY_TARGET or an LLM's sizer's, as Ray Serve LLM's own default is 1e9: Fact L2),
    idle_after, scale_out_after and scale_in_after, each Serve's default when unset."""
    low, most = config.bounds(cfg)
    return scaling(
        max(low, 1 if cfg.idle == "off" else 0),
        most,
        cfg.scale_target or target,
        cfg.idle_after_s or IDLE_DELAY_S,
        cfg.scale_out_s or UPSCALE_DELAY_S,
        cfg.scale_in_s or DOWNSCALE_DELAY_S,
        start,
    )


def scales_as_rendered(c: object, most: int) -> bool:
    """Whether an autoscaling_config is one scaling() renders for a group of `most` workers, each value in [scale]'s
    range (pure): plan.json is a trust boundary."""
    if not isinstance(c, dict):
        return False
    keys = (
        "min_replicas",
        "target_ongoing_requests",
        "downscale_to_zero_delay_s",
        "upscale_delay_s",
        "downscale_delay_s",
    )
    low, t, zero, up, down = values = tuple(c.get(k) for k in keys)
    if bool in {type(v) for v in values} or not (
        isinstance(low, int)
        and isinstance(t, (int, float))
        and isinstance(zero, int)
        and isinstance(up, int)
        and isinstance(down, int)
    ):
        return False
    ok = (
        0 <= low <= most
        and t > 0
        and config.SPAN_MIN_S <= zero <= config.SPAN_MAX_S
        and all(config.DELAY_MIN_S <= x <= config.DELAY_MAX_S for x in (up, down))
    )
    return ok and any(c == scaling(low, most, t, zero, up, down, s) for s in (None, most))


def llm_application(
    dep: str,
    *,
    kwargs: dict,
    scaling: dict,
    env: dict,
    source: str = WEIGHTS_MOUNT,
    ingress: float = INGRESS_PER_COPY,
) -> dict:
    """Ruling 35's one Serve application for an LLM (pure): build_openai_app at /, its one model served as the
    deployment ID from the local weights at `source` (the mode's weights path; vLLM never calls the Hub), no
    accelerator_type (the pod's GPU request places it)."""
    config = {
        "model_loading_config": {"model_id": dep, "model_source": source},
        "engine_kwargs": kwargs,
        "deployment_config": {"autoscaling_config": scaling},
        "runtime_env": {"env_vars": env},
    }
    args = {"llm_configs": [config], "ingress_deployment_config": ingress_config(scaling, ingress)}
    return {"name": LLM_APP, "route_prefix": "/", "import_path": LLM_IMPORT, "args": args}


def ingress_config(scale: dict, per_copy: float = INGRESS_PER_COPY) -> dict:
    """The LLM app's ingress_deployment_config (pure): Ray Serve LLM's OpenAiIngress scales with the LLM, `per_copy`
    replicas per LLM replica ([eks] ingress_per_copy; 1: the LLM's own max and target), Ray's method: the LLM's max
    times it, rounded up, and its target over it (half the target, twice the replicas), on the LLM's delays. No
    min_replicas: Ray Serve LLM's own (1, or 0 when the LLM's min is 0, so `gpubox idle` needs no change here).
    INGRESS_CPUS each on the workers, as the head runs nothing."""
    target = scale["target_ongoing_requests"]
    return {
        "autoscaling_config": {
            "max_replicas": math.ceil(scale["max_replicas"] * per_copy),
            # times a whole number at or under 1 (config.INGRESS_PER_COPY): an int target stays one, as 1:1 rendered it
            "target_ongoing_requests": target * int(1 / per_copy) if per_copy <= 1 else target / per_copy,
            "upscale_delay_s": scale["upscale_delay_s"],
            "downscale_delay_s": scale["downscale_delay_s"],
        },
        "ray_actor_options": {"num_cpus": INGRESS_CPUS},
    }


def autoscaling_configs(doc: dict) -> list[dict]:
    """Every autoscaling_config gpubox renders in a parsed Serve config, by reference (pure): each application's
    deployments' (ruling 27) and each llm_configs' (ruling 35); none for a shape that isn't one."""
    apps = doc.get("applications") if isinstance(doc, dict) else None
    out = []
    for a in apps if isinstance(apps, list) else []:
        args = a.get("args") if isinstance(a, dict) else None
        llm = args.get("llm_configs") if isinstance(args, dict) else None
        deps = a.get("deployments") if isinstance(a, dict) else None
        for d in [
            *(deps if isinstance(deps, list) else []),
            *(c.get("deployment_config") for c in (llm if isinstance(llm, list) else []) if isinstance(c, dict)),
        ]:
            if isinstance(d, dict) and isinstance(d.get("autoscaling_config"), dict):
                out.append(d["autoscaling_config"])
    return out


def scaled_deployments(app: dict, deployment_py: bytes | None) -> list[str]:
    """The Serve deployments of one application that gpubox scales (pure; ruling 27): those config.yaml lists, else
    the templates' App when the application imports the templates' deployment:app and app/deployment.py defines it
    (Serve refuses settings for a deployment its application doesn't have). A listed one with a fixed num_replicas is
    refused."""
    name, listed = shown(str(app["name"])), app.get("deployments") or []
    if not isinstance(listed, list) or not all(isinstance(d, dict) and isinstance(d.get("name"), str) for d in listed):
        raise GpuboxError(
            "preflight",
            "config-yaml-invalid",
            f"app/config.yaml's application {name} has deployments that aren't a list of mappings, each with a name",
            "fix it: Serve reads it at every start",
        )
    if own := next((d["name"] for d in listed if "num_replicas" in d and not owns(d)), None):
        raise GpuboxError(
            "preflight",
            "eks-own-scaling",
            f"app/config.yaml's deployment {shown(own)} sets num_replicas, a fixed count that never idles",
            "remove it: gpubox scales each listed "
            "deployment with [scale], or give the deployment its own autoscaling_config "
            f"({', '.join(OWN_SCALING)})",
        )
    if listed:
        return [d["name"] for d in listed]
    template = app.get("import_path") == SKELETON_IMPORT
    if template and deployment_py is not None and re.search(rb"^class App\b", deployment_py, re.MULTILINE):
        return [SKELETON_DEPLOYMENT]
    raise GpuboxError(
        "preflight",
        "eks-no-deployment-name",
        f"app/config.yaml's application {name} lists no Serve "
        f"deployments, and isn't the templates' {SKELETON_DEPLOYMENT} at {SKELETON_IMPORT}, so gpubox "
        "can't tell which deployment to scale to zero",
        "list your Serve deployments in app/config.yaml",
    )


OWN_SCALING = ("min_replicas", "max_replicas", "target_ongoing_requests")  # F1: what a deployment may set itself


def owns(d: dict) -> bool:
    """Whether a listed deployment scales on its own (F1): an autoscaling_config, or Serve's num_replicas "auto"."""
    return "autoscaling_config" in d or d.get("num_replicas") == "auto"


def own_scaling(d: dict, scale: dict) -> dict | None:
    """A listed deployment's own autoscaling_config as gpubox renders it (pure; F1, 2026-11-04): `scale` (cfg_scaling's,
    so [scale]'s bounds, delays and idle_after) with the deployment's OWN_SCALING values where it sets them; None
    unless it owns() its scaling. Refused: other keys (gpubox renders the delays), and bounds that aren't whole
    numbers 0 <= min <= max, 1 <= max <= EKS_MAX_REPLICAS, or a target that isn't a number above 0."""
    if not owns(d):
        return None
    own, name = d.get("autoscaling_config", {}), shown(d["name"])
    c = {**scale, **own} if isinstance(own, dict) else {}
    low, most, t = (c.get(k) for k in OWN_SCALING)
    numbers = bool not in {type(v) for v in (low, most, t)} and isinstance(t, (int, float))
    if not (
        isinstance(own, dict)
        and set(own) <= set(OWN_SCALING)
        and numbers
        and isinstance(low, int)
        and isinstance(most, int)
        and 0 <= low <= most
        and 1 <= most <= config.EKS_MAX_REPLICAS
        and t > 0
    ):
        raise GpuboxError(
            "preflight",
            "config-yaml-invalid",
            f"app/config.yaml's deployment {name} has an "
            f"autoscaling_config gpubox can't render: only {', '.join(OWN_SCALING)}, whole numbers with "
            f"0 <= min_replicas <= max_replicas, max_replicas 1 to {config.EKS_MAX_REPLICAS}, and a "
            "target above 0",
            "fix it; the delays and idle_after come from [scale]",
        )
    return scaling(low, most, t, c["downscale_to_zero_delay_s"], c["upscale_delay_s"], c["downscale_delay_s"])


def summed(tops: list, most: int) -> bool:
    """Whether the scaled deployments' max_replicas `tops` are each their own, adding up to the worker group's `most`
    (pure; F1), rather than each [scale]'s `most`: with two or more, both can't hold."""
    return len(tops) > 1 and all(type(m) is int and m >= 1 for m in tops) and sum(tops) == most


def spread(most: int) -> dict:
    """M4g: past one replica, Serve's max_replicas_per_node 1 puts each replica on its own worker, so each new replica
    asks the autoscaler for a worker node (Serve's synthetic per-node resource) rather than packing one worker."""
    return {"max_replicas_per_node": 1} if most > 1 else {}


def per_node(node_selector: dict[str, str], gpus: int) -> tuple[int, int]:
    """(the copies of `gpus` GPUs one node holds, the node's GPUs) for a GPU worker [eks] node_selector pins to one
    instance type (pure; fill the node on EKS, 2026-11-02); (1, 0) when it pins no GPU type gpubox's catalog knows
    (Karpenter then picks the smallest type that fits) or the worker is on CPU."""
    row = row_for(node_selector) if INSTANCE_LABEL in node_selector else None
    count = int((row.gpu or {}).get("count") or 0) if row and gpus else 0
    return (max(count // gpus, 1), count) if count else (1, 0)


def filled(cfg: AppConfig, gpus: int) -> AppConfig:
    """`cfg` with gpubox's own ceiling (demo's and warm's one replica: the person set no [scale] max) raised to the
    per_node copies of a pinned node, which bills whole (pure); [scale] min stays, so Serve adds them under load."""
    k = per_node(cfg.eks.node_selector if cfg.eks else {}, gpus)[0]
    if k == 1 or cfg.preset not in {"demo", "warm"} or part_of(cfg):  # a slice's node: the admin's MIG layout
        return cfg
    low = config.bounds(cfg)[0]  # warm (idle off) keeps every copy: the node it holds bills whole while it runs
    return replace(cfg, preset="auto", scale_min=k if low else 0, scale_max=k)


def part_of(cfg: AppConfig) -> str:
    """[eks] partition (pure): the MIG profile one worker asks, "" for whole GPUs."""
    return cfg.eks.partition if cfg.eks else ""


def _scaled(app: dict, deployment_py: bytes | None, scale: dict) -> dict:
    """The application with `scale` (cfg_scaling), or a deployment's own_scaling, and spread() merged into the entry
    config.yaml has for each scaled deployment."""
    names = scaled_deployments(app, deployment_py)  # first: it refuses deployments that aren't named mappings
    listed = {d["name"]: d for d in app.get("deployments") or []}
    out = []
    for n in names:
        d = {"name": n, **{k: v for k, v in listed.get(n, {}).items() if k != "num_replicas"}}  # "auto": owns() it
        s = own_scaling(listed.get(n, d), scale) or scale
        out.append({**d, **spread(s["max_replicas"]), "autoscaling_config": s})
    return {**app, "deployments": out}


def serve_config(apps: list[dict], env: dict[str, str]) -> str:
    """serveConfigV2: every application with `env` over its own env_vars (gpubox's facts win)."""
    out = [
        {**a, "runtime_env": {"env_vars": {**(a.get("runtime_env") or {}).get("env_vars", {}), **env}}} for a in apps
    ]
    return yaml.safe_dump({"applications": out}, sort_keys=False)


def _hardened(lock: bool = False) -> dict:
    """S4's container security, which Ray and Serve run with; `lock`: plus IPC_LOCK, so libfabric pins EFA's buffers
    past the 8 MiB memlock limit a pod has without it ([eks] nodes > 1: the measured setup, 2026-11-11)."""
    caps: dict = {"drop": ["ALL"], **({"add": ["IPC_LOCK"]} if lock else {})}
    return {"allowPrivilegeEscalation": False, "capabilities": caps}


def _token_volume() -> dict:
    """Ruling 28: what the kubelet would project for the head's ServiceAccount (KubeRay's own, K1): its token, the
    cluster's CA and the namespace. Only autoscalerOptions.volumeMounts mounts it."""
    return {
        "name": TOKEN_VOLUME,
        "projected": {
            "sources": [
                {"serviceAccountToken": {"path": "token", "expirationSeconds": 3607}},
                {"configMap": {"name": "kube-root-ca.crt", "items": [{"key": "ca.crt", "path": "ca.crt"}]}},
                {"downwardAPI": {"items": [{"path": "namespace", "fieldRef": {"fieldPath": "metadata.namespace"}}]}},
            ]
        },
    }


def _autoscaler() -> dict:
    """Ruling 27's autoscalerOptions, exactly (lint compares them whole)."""
    return {
        "version": "v2",
        "idleTimeoutSeconds": AUTOSCALER_IDLE_S,
        "upscalingMode": "Default",
        "resources": {"requests": dict(AUTOSCALER), "limits": {"memory": AUTOSCALER["memory"]}},
        "securityContext": _hardened(),
        "env": [{"name": n, "value": v} for n, v in AUTOSCALER_ENV.items()],
        "volumeMounts": [{"name": TOKEN_VOLUME, "mountPath": SA_PATH, "readOnly": True}],
    }


def _fetcher(repo: str, image: str, fetch: dict, *, gpu: bool, name: str = FETCHER, into: str = WEIGHTS_MOUNT) -> dict:
    """Ruling 15's init container: the plan's exact files at the commit, no token. Options go before `--`, so a repo
    file named like an option stays a file name. `name` and `into`: a [weights.<name>] repo's (part C)."""
    files = list(fetch["files"])
    command = [*FETCH_COMMAND, "--revision", fetch["revision"], "--local-dir", into, "--", repo, *files]
    argv = sum(len(a.encode()) + 1 for a in command)
    if len(files) > FETCH_MAX_FILES or argv > FETCH_MAX_ARGV:
        raise GpuboxError(
            "preflight",
            "configmap-too-many-files",
            f"{shown(repo)}'s {len(files)} files make a {argv}-byte "
            f"fetch command; ConfigMap mode fetches at most {FETCH_MAX_FILES} files in "
            f"{FETCH_MAX_ARGV} bytes",
            'S3 mode stages any number: remove [eks] ship = "configmap"',
        )
    return {
        "name": name,
        "image": image,
        "command": command,
        "env": [{"name": n, "value": v} for n, v in FETCH_ENV.items()],
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": FETCH_LIMIT[gpu]}},
        "securityContext": _hardened(),
        "terminationMessagePolicy": "FallbackToLogsOnError",
        "volumeMounts": [{"name": "weights", "mountPath": WEIGHTS_MOUNT}],
    }


def extra_fetcher(e: Extra, image: str, s3: dict | None, *, gpu: bool) -> dict:
    """A [weights.<name>] repo's init container (part C): its staged prefix copied (S3 mode), else its files fetched
    as the model's are, into EXTRA_MOUNT/<name>. The fetch's HF_HOME is in the weights emptyDir, so it mounts that too."""
    into, name, extra = f"{EXTRA_MOUNT}/{e.name}", EXTRA_FETCHER + e.name, {"name": "extra", "mountPath": EXTRA_MOUNT}
    if s3 is not None:
        c = _s3_copy(name, image, f"s3://{s3['bucket']}/{e.prefix}", into, s3["region"], FETCH_LIMIT[gpu], gpu=gpu)
        return {**c, "volumeMounts": [extra]}
    c = _fetcher(e.repo, image, {"revision": e.sha, "files": [f for f, _ in e.files]}, gpu=gpu, name=name, into=into)
    return {**c, "volumeMounts": [*c["volumeMounts"], extra]}


def s3_env(region: str) -> dict[str, str]:
    """The S3 copy's env, exactly (lint): the bucket's region, and the instance metadata off, so a pod with no Pod
    Identity fails rather than read the node's role."""
    return {"AWS_REGION": region, "AWS_EC2_METADATA_DISABLED": "true"}


def _s3_copy(name: str, image: str, source: str, target: str, region: str, limit: str, *, gpu: bool = False) -> dict:
    return {
        "name": name,
        "image": image,
        "command": [*S3_COMMAND, S3_PROCS[gpu], source, target],
        "env": [{"name": n, "value": v} for n, v in s3_env(region).items()],
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": limit}},
        "securityContext": _hardened(),
        "terminationMessagePolicy": "FallbackToLogsOnError",
        "volumeMounts": [{"name": "model", "mountPath": MODEL_MOUNT}],
    }


def s3_fetcher(image: str, bucket: str, weights: str, region: str, *, gpu: bool = False) -> dict:
    """The worker's weights copy (ruling 36): the staged `weights` prefix into S3_WEIGHTS, limited as the fetch's."""
    return _s3_copy(FETCHER, image, f"s3://{bucket}/{weights}", S3_WEIGHTS, region, FETCH_LIMIT[gpu], gpu=gpu)


def s3_deps_fetcher(image: str, bucket: str, prefix: str, region: str) -> dict:
    """The head's, with vendored deps only (ruling 36): the prefix's gpubox-deps/ alone, which Serve's build imports."""
    return _s3_copy(DEPS_FETCHER, image, f"s3://{bucket}/{prefix}{model_dir.DEPS}/", S3_DEPS, region, "1Gi")


def emptiest(room: tuple[tuple[int, int, int], ...], gpus: int) -> tuple[int, int] | None:
    """The most free (CPUs, GiB) of the `room` nodes with `gpus` GPUs free (pure; Placement.room); None: none."""
    return max(((c, m) for c, m, g in room if g >= gpus), default=None)


def worker_efa(cfg: AppConfig, row: Instance | None, gpus: int) -> int:
    """The EFA devices a worker asks (pure): with [eks] efa on a GPU worker, its type's (the catalog's EC2
    MaximumEfaInterfaces); else 0. A type without EFA is the plan's refusal (efa-not-on-type)."""
    return row.efa if cfg.eks and cfg.eks.efa and gpus and row is not None else 0


def worker_resources(
    row: Instance | None, gpus: int, room: tuple[tuple[int, int, int], ...] = (), efa: int = 0, part: str = ""
) -> dict:
    """The worker's Ray container resources (pure; ruling 34): on CPU (`gpus` 0) ruling 16's 2 CPU and 8 GiB; on GPU,
    `gpus` whole GPUs, and instances.CPU_USABLE of the row's vCPUs and memory (kuberay#3079's headroom) in the share
    of its GPUs the worker asks, so a second worker fits beside it on the node's other GPUs (human 2026-10-29: the
    scheduler puts it there), else 2 CPU and 8 GiB without a row, each at most the emptiest `room` node's free (on
    HyperPod, other pods hold part of the node: hyperpod try 7). The memory limit is the request. `efa`: that many EFA
    devices, requests and limits alike (0: none). `part` ([eks] partition, `gpus` 1): one nvidia.com/<part> slice
    instead of a GPU, with its compute units' share of one GPU's CPU and memory."""
    cpu, mem = int(WORKER_CPU), WORKER_MEMORY_GIB
    if gpus and row is not None:
        share = (
            instances.CPU_USABLE
            * min(gpus, (row.gpu or {}).get("count") or gpus)
            / ((row.gpu or {}).get("count") or gpus)
        )
        if part:
            c, _, cu, _ = instances.partition_units(row.type, part)
            share = share * c / cu
        cpu, mem = max(int(row.vcpu * share), 1), max(int(row.memory_gib * share), 1)
    # the worker's init container asks 250m and 512Mi, under MIN_GPU_WORKER, so the Ray container's alone counts
    if gpus and (free := emptiest(room, gpus)):
        cpu, mem = min(cpu, free[0]), min(mem, free[1])
    out = {"requests": {"cpu": str(cpu), "memory": f"{mem}Gi"}, "limits": {"memory": f"{mem}Gi"}}
    if gpus:
        key = slice_resource(part) if part else GPU
        out["requests"][key] = out["limits"][key] = str(gpus)
    if efa:
        out["requests"][EFA] = out["limits"][EFA] = str(efa)
    return out


def worker_pool(gpu: bool, spot: bool) -> str:
    """A worker's gpubox pool on a gpubox cluster (pure): on-demand gpubox-cpu or gpubox-gpu, or with [eks] spot
    their spot-and-on-demand gpubox-cpu-mixed or gpubox-gpu-mixed."""
    return (GPU_MIXED if spot else POOL) if gpu else (CPU_MIXED if spot else CPU_POOL)


def priority_of(priority_class: str | None, role: str, gpubox_cluster: bool) -> str | None:
    """A pod's priorityClassName (pure): [eks] priority_class_name on both templates (ruling 34), else on a
    gpubox-made cluster its class for the role, else none."""
    return priority_class or (PRIORITY_CLASSES[role][0] if gpubox_cluster else None)


def tracing_env(dep: str) -> dict[str, str]:
    """The Ray container's env with [eks] tracing on (pure): TRACING_OFF's comment."""
    return {
        "OTEL_SERVICE_NAME": dep,
        "OTEL_AWS_SERVICE_EVENTS_ENABLED": "false",
        "OTEL_PYTHON_DISABLED_INSTRUMENTATIONS": TRACING_OFF,
        **LOG_CORRELATION,
    }


def placement(group: dict) -> str:
    """Ruling 31: the hash of a worker group's fields KubeRay's cluster hash mutes (its tolerations and priority class,
    its replica bounds), which the group's template carries as PLACEMENT, so a change to any of them is a NewCluster."""
    pod = (group.get("template") or {}).get("spec") or {}
    return ids.content_hash(
        {
            "tolerations": pod.get("tolerations"),
            "priorityClassName": pod.get("priorityClassName"),
            "minReplicas": group.get("minReplicas"),
            "maxReplicas": group.get("maxReplicas"),
        }
    )


def cluster_hash(rs: dict) -> str:
    """The RayService's rayClusterConfig hash (ruling 31): equal, a redeploy is in place (serveConfigV2 alone)."""
    return ids.content_hash(rs["spec"]["rayClusterConfig"])


def bundle_digest(bundle: Bundle) -> str:
    """GPUBOX_BUNDLE: the digest of the bundle's files, as the replica computes it over its mount (ruling 30)."""
    return stamp.tree_digest(bundle.file_sha256)


def _engines() -> dict[str, str]:
    """Every image the engines lock pins, in every region, to its lock key."""
    return images.uris()


def ray_version(image: str) -> str:
    """The Ray version of the lock entry that pins `image` (ruling 34: every node runs that one Ray); ValueError for an
    image the lock doesn't pin (a render bug: callers pass a lock image)."""
    if (key := _engines().get(image)) is None:
        raise ValueError(f"the engines lock pins no image {image}")
    return images.engine(key).version


SGLANG_KEY = "sglang"  # its lock entry: the pod's image (the SageMaker DLC, run by gpubox's adapter)
SGLANG_COPIER = "ray-cpu"  # the init container's image: the SGLang DLC has no aws CLI and no hf CLI
SGLANG_CODE = "/opt/ml/model"  # engine_env.SGLANG_PLUGIN's PYTHONPATH: the adapter's ConfigMap, as on SageMaker
SGLANG_COMMAND = ["python3", "-m", "gpubox_sglang.adapter"]  # the adapter as PID 1, which stops sglang serve on SIGTERM
SGLANG_TMP = "/tmp"  # noqa: S108  an emptyDir: the adapter's links, SGLang's outputs and caches (HOME)
# The adapter's /ping on the Serve port (its GPUBOX_SGLANG_PORT), so the port-forward is the Ray one's; SGLang loads for
# minutes, so the probe waits and only readiness (no liveness) reads it
SGLANG_PROBE = {
    "httpGet": {"path": "/ping", "port": SERVE_PORT},
    "initialDelaySeconds": 30,
    "timeoutSeconds": 5,
    "periodSeconds": 10,
    "failureThreshold": 3,
}


# [eks] nodes > 1 (human 2026-11-11, measured in docs/spikes/bench/eks-sglang.json): torch.distributed's rendezvous on
# pod 0, and NCCL over EFA. The DLC's aws-ofi-nccl plugin is libnccl-net-ofi.so, which NCCL finds only by its path
# (it looks for libnccl-net.so), else it falls back to TCP sockets, slower than one node; no hugepages (an Auto Mode
# node can't be launched for a hugepages request), and NCCL's INIT and NET lines, which the deploy reads
DIST_PORT = 5000
SGLANG_EFA_ENV = {
    "FI_PROVIDER": "efa",
    "FI_EFA_USE_DEVICE_RDMA": "1",
    "FI_EFA_USE_HUGE_PAGE": "0",
    "NCCL_NET_PLUGIN": "/opt/amazon/ofi-nccl/lib/libnccl-net-ofi.so",
    "NCCL_SOCKET_IFNAME": "eth0",
    "NCCL_DEBUG": "INFO",
    "NCCL_DEBUG_SUBSYS": "INIT,NET",
}


def sglang_target(dep: str, ordinal: int = 0) -> str:
    """What kubectl port-forward names for an SGLang deployment's pod: by default pod 0, copy 0's rank 0. A copy's
    rank 0 alone serves HTTP."""
    return f"pod/{rayservice_name(dep)}-{ordinal}"


def sglang_dist(cfg: AppConfig) -> str:
    """A copy's rank-0 torch.distributed address, by its name in the headless Service (pure): the adapter puts the
    pod ordinal of its copy's rank 0 for {head}."""
    name = rayservice_name(cfg.deployment)
    return f"{name}-{{head}}.{name}.{_namespace(cfg)}.svc.cluster.local:{DIST_PORT}"


def sglang_headless(cfg: AppConfig) -> bool:
    """Whether an SGLang deployment has its headless Service (pure): above one node or one copy."""
    return cfg.eks is not None and (cfg.eks.nodes > 1 or config.bounds(cfg)[1] > 1)


def sglang_service(cfg: AppConfig) -> dict:
    """Above one node or one copy: the headless Service of the StatefulSet's pods (pure). ClusterIP None, so no
    virtual IP and no load balancing: it only names each pod in the cluster's DNS, ready or not, for the ranks'
    rendezvous and for in-cluster callers, which pick a copy themselves."""
    name = rayservice_name(cfg.deployment)
    meta = {"name": name, "namespace": _namespace(cfg), "labels": labels_of(cfg)}
    return {"apiVersion": "v1", "kind": "Service", "metadata": meta, "spec": sglang_service_spec(cfg.deployment)}


def sglang_statefulset(
    cfg: AppConfig,
    *,
    image: str,
    copier: str,
    bundle: Bundle,
    env: dict[str, str],
    row: Instance | None,
    gpus: int,
    fetch: dict,
    s3: dict | None = None,
    replicas: int | None = None,
    port: int = SERVE_PORT,
) -> dict:
    """SGLang diffusion's StatefulSet (EKS step 1, pure): [scale] max copies of [eks] nodes pods (copy k is pods
    k x nodes on), each on every GPU of its node (`gpus`), the
    pinned SGLang image running gpubox's adapter from the code ConfigMap (`bundle`'s items; its digest in the env, so
    a changed adapter changes the spec hash and restarts the pods, as the Ray worker's) with `env` (engine_env.sglang_env's)
    and the weights at GPUBOX_WEIGHTS: copied from the staged prefix (S3 mode, `s3`) or fetched from the Hub (`fetch`)
    by an init container on `copier` (a Ray image). Pod 0 serves HTTP; above one node every pod asks its node's EFA
    devices, and the adapter takes its rank from its name. Parallel and OnDelete, so the pods start together and a
    changed spec replaces them all (the deploy deletes them), never one rank at a time. `replicas` 0 is a stopped
    deployment; the spec hash is always the running one's. Placed as the Ray worker is. `port`: the adapter's
    (sglang_rayservice's JOBS_PORT, beside Ray in one pod)."""
    eks = cfg.eks
    if eks is None:
        raise ValueError("an EKS render needs gpubox.toml's [eks]")
    nodes, copies = eks.nodes, config.bounds(cfg)[1]
    weights = S3_WEIGHTS if s3 else WEIGHTS_MOUNT
    env = {**env, "GPUBOX_WEIGHTS": weights, "GPUBOX_SGLANG_PORT": str(port), "HOME": SGLANG_TMP}
    env[stamp.ENV] = bundle_digest(bundle)
    if nodes > 1:
        env |= {**SGLANG_EFA_ENV, "GPUBOX_SGLANG_NODES": str(nodes), "GPUBOX_SGLANG_DIST": sglang_dist(cfg)}
    volume = "model" if s3 else "weights"
    mounts = [
        {"name": "code", "mountPath": SGLANG_CODE, "readOnly": True},
        {"name": volume, "mountPath": MODEL_MOUNT if s3 else WEIGHTS_MOUNT, "readOnly": True},
        {"name": "tmp", "mountPath": SGLANG_TMP},
        {"name": "dshm", "mountPath": "/dev/shm"},  # noqa: S108  NCCL's and torch's shared memory, in RAM
    ]
    container = {
        "name": "sglang",
        "image": image,
        "command": list(SGLANG_COMMAND),
        "resources": worker_resources(row, gpus, efa=row.efa if nodes > 1 and row is not None else 0),
        "securityContext": _hardened(nodes > 1),
        "env": [{"name": n, "value": v} for n, v in env.items()],
        "volumeMounts": mounts,
        "readinessProbe": {**copy.deepcopy(SGLANG_PROBE), "httpGet": {"path": "/ping", "port": port}},
    }
    init = (
        s3_fetcher(copier, s3["bucket"], s3["weights"], s3["region"], gpu=True)
        if s3
        else _fetcher(cfg.model, copier, fetch, gpu=True)
    )
    pooled = eks.gpubox_cluster
    # Above one node on a gpubox cluster the pods go on this deployment's own EFA node group (efa_pool), not on a
    # Karpenter pool: EFA needs one AZ and an AMI that configures its interface, neither of which Auto Mode takes. The
    # group carries the GPU pool's own taints, so the tolerations below fit it unchanged.
    where = {efa.POOL_LABEL: cfg.deployment} if pooled and nodes > 1 else {}
    spec: dict = {
        "automountServiceAccountToken": False,
        **({"serviceAccountName": rayservice_name(cfg.deployment)} if s3 else {}),
        "nodeSelector": {
            **AMD64,
            **eks.node_selector,
            **(where or ({NODEPOOL: worker_pool(True, eks.spot)} if pooled else {})),
        },
        "tolerations": [GPU_TOLERATION, *([pool_toleration("gpu")] if pooled else []), *eks.tolerations],
        "initContainers": [init],
        "containers": [container],
        "volumes": [
            {"name": "code", "configMap": {"name": code_name(cfg.deployment), "items": code_items(bundle)}},
            {"name": volume, "emptyDir": {}},
            {"name": "tmp", "emptyDir": {}},
            {"name": "dshm", "emptyDir": {"medium": "Memory"}},
        ],
    }
    if priority := priority_of(eks.priority_class_name, "worker", eks.gpubox_cluster):
        spec["priorityClassName"] = priority
    labels = labels_of(cfg)
    body = {
        "replicas": nodes * copies,
        "serviceName": rayservice_name(cfg.deployment),
        "podManagementPolicy": "Parallel",
        "updateStrategy": {"type": "OnDelete"},
        "selector": {"matchLabels": {"gpubox/deployment": cfg.deployment}},
        "template": {"metadata": {"labels": labels, "annotations": dict([DO_NOT_DISRUPT])}, "spec": spec},
    }
    meta = {
        "name": rayservice_name(cfg.deployment),
        "namespace": _namespace(cfg),
        "labels": labels,
        "annotations": {"gpubox/spec-sha256": ids.content_hash(body), NODES: str(nodes), COPIES: str(copies)},
    }
    running = nodes * copies if replicas is None else replicas
    return {"apiVersion": "apps/v1", "kind": "StatefulSet", "metadata": meta, "spec": {**body, "replicas": running}}


# [eks] nodes = 1 on Ray Serve (research 2026-11-13): the StatefulSet's sglang container beside the Ray container in
# the RayService's worker pod, and gpubox's Serve app (serve_runtime/sglang_jobs.py) in front of it
JOBS_APP, JOBS_IMPORT = "gpubox-jobs", "gpubox_serve.sglang_jobs:app"
JOBS_PORT = 8099  # the adapter's, on 127.0.0.1 only: Ray owns RAY_POD_PORTS in that pod
RAY_POD_PORTS = (
    SERVE_PORT,
    8080,
)  # Serve's proxy and Ray's metrics export (sglang serve died "Address already in use")
NODE_RESOURCE, OPS_RESOURCE = "sglang_node", "gpubox_ops"  # one Engine replica a worker pod; Ops on the head
JOBS_TARGET = 1.0  # one job a replica
OPS_ONGOING = 1000  # Ops holds every queued job's call: never a status queued behind them
JOB_GRACE_S = 4 * 3600  # a replica Serve stops finishes its job first (the longest gpubox invoke --job waits)


def ray_resources(name: str) -> str:
    """rayStartParams.resources with one `name`: 1 (pure), in its own pair of quotes: KubeRay pastes it into ray
    start's shell, which takes them off, and Ray's KubeRay autoscaler drops the first and last character and every
    backslash before it parses the JSON (ray/autoscaler/_private/kuberay/autoscaling_config.py); plain JSON there
    crash-loops the autoscaler and the head never becomes ready (spike trap 1)."""
    return '"' + json.dumps({name: 1}).replace('"', '\\"') + '"'


def autoscaler_resources(raw: object) -> dict | None:
    """rayStartParams.resources as the KubeRay autoscaler parses it (pure): None when it can't."""
    try:
        doc = json.loads(str(raw)[1:-1].replace("\\", ""))
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def jobs_prefix(dep: str) -> str:
    """Where an SGLang deployment's jobs land in the gpubox bucket: jobs/<id>/<job id>."""
    return f"jobs/{dep}/"


def jobs_env(dep: str, s3: dict, output: str, digest: str) -> dict[str, str]:
    """The Serve app's env, in serveConfigV2's runtime_env (pure): the controller imports the app on the head, so
    only what every replica's runtime_env carries reaches them; the app reads it in __init__ (spike trap 3)."""
    return {
        "GPUBOX_DEPLOYMENT": dep,
        "GPUBOX_SGLANG_URL": f"http://127.0.0.1:{JOBS_PORT}",
        "GPUBOX_SGLANG_OUTPUT": output,
        "GPUBOX_JOBS_BUCKET": s3["bucket"],
        "GPUBOX_JOBS_PREFIX": jobs_prefix(dep),
        "GPUBOX_JOBS_REGION": s3["region"],
        stamp.ENV: digest,
    }


def jobs_application(dep: str, env: dict[str, str], scale: dict) -> dict:
    """The Serve app (pure): Ops, one replica on the head's OPS_RESOURCE (half of it, so a rolling update fits a
    second), and Engine, scaled by [scale] at one job a replica, one replica a worker pod (NODE_RESOURCE, and
    max_replicas_per_node past one)."""
    return {
        "name": JOBS_APP,
        "route_prefix": "/",
        "import_path": JOBS_IMPORT,
        "runtime_env": {"env_vars": env},
        "deployments": [
            {
                "name": "Ops",
                "num_replicas": 1,
                "max_ongoing_requests": OPS_ONGOING,
                "ray_actor_options": {"num_cpus": 0, "resources": {OPS_RESOURCE: 0.5}},
            },
            {
                "name": "Engine",
                "max_ongoing_requests": 1,
                "graceful_shutdown_timeout_s": JOB_GRACE_S,
                **spread(scale["max_replicas"]),
                "autoscaling_config": scale,
                "ray_actor_options": {"num_cpus": 0, "resources": {NODE_RESOURCE: 1}},
            },
        ],
    }


def sglang_rayservice(cfg: AppConfig, *, image: str, sglang: dict, s3: dict, output: str, bundle: Bundle) -> dict:
    """[eks] nodes = 1's RayService (pure): gpubox's RayService on `image` (the head's and the Ray containers'),
    its worker pod also holding `sglang` (sglang_statefulset at JOBS_PORT, bound to 127.0.0.1): its sglang container,
    weights copy, volumes, placement and ServiceAccount; the head runs as that ServiceAccount too, since Ops reads
    S3. The Serve app is jobs_application, scaled by [scale] (cfg_scaling at JOBS_TARGET)."""
    env = jobs_env(cfg.deployment, s3, output, bundle_digest(bundle))
    app = jobs_application(cfg.deployment, env, cfg_scaling(cfg, JOBS_TARGET))
    sc = yaml.safe_dump({"applications": [app]}, sort_keys=False)
    pod_s3 = {**s3, "weights": None, "deps": False}  # the Ray containers copy nothing; the sglang one's init does
    rs = ManifestRenderer(cfg, PodInputs(image, code_items(bundle), pod_s3)).rayservice(serve_config=sc, fetch=None)
    spec, sg = rs["spec"], sglang["spec"]["template"]["spec"]
    cluster = spec["rayClusterConfig"]
    head, group = cluster["headGroupSpec"], cluster["workerGroupSpecs"][0]
    head["rayStartParams"]["resources"] = ray_resources(OPS_RESOURCE)
    head["template"]["spec"]["serviceAccountName"] = rayservice_name(cfg.deployment)
    group.update(groupName="gpu", rayStartParams={"resources": ray_resources(NODE_RESOURCE)})
    pod = group["template"]["spec"]
    container = {k: v for k, v in sg["containers"][0].items() if k != "readinessProbe"}  # Engine's __init__ waits
    pod["containers"].append(container)
    pod["volumes"] += [v for v in sg["volumes"] if v["name"] != "code"]  # the one code volume, for both
    pod.update({k: sg[k] for k in ("nodeSelector", "tolerations", "initContainers", "serviceAccountName") if k in sg})
    group["template"]["metadata"]["annotations"][PLACEMENT] = placement(group)
    rs["metadata"]["annotations"] |= {"gpubox/spec-sha256": ids.content_hash(spec), CLUSTER: cluster_hash(rs)}
    return rs


def nodes_of(statefulset: dict, key: str = NODES) -> int:
    """An SGLang StatefulSet's nodes a copy (its NODES annotation, [eks] nodes), or its copies (key COPIES); 1 for
    one without (pure)."""
    raw = K8sObject(statefulset).annotations.get(key, "1")
    return int(raw) if str(raw).isdigit() else 1


def replicas_of(statefulset: dict) -> int:
    """The pods an SGLang StatefulSet runs when started: nodes x copies (pure)."""
    return nodes_of(statefulset) * nodes_of(statefulset, COPIES)


def scaled_to(statefulset: dict, replicas: int | None) -> dict:
    """The StatefulSet at `replicas` (stop's 0; start's None: nodes x copies), its spec hash kept (pure)."""
    want = replicas_of(statefulset) if replicas is None else replicas
    return {**statefulset, "spec": {**statefulset["spec"], "replicas": want}}


DRIVER = (
    "gpubox_train.py"  # a training run's entrypoint, beside train.py in its code ConfigMap (gpubox/train_driver.py)
)
SUBMITTER = "ray-job-submitter"  # the container of KubeRay's submitter Job: ray job submit, then the driver's log
OUTPUT_ENV = "GPUBOX_RUN_OUTPUT"  # the run's output prefix in the bucket, set beside GPUBOX_BUCKET
JOB_NAME = re.compile(r"gpubox-(?P<dep>[a-z0-9][a-z0-9-]*)-[0-9a-f]{8}")  # ids.model_name of the RayJob's spec
JOB_FIXED = {
    "entrypoint": f"python {APP_MOUNT}/{DRIVER}",
    "submissionMode": "K8sJobMode",
    "submitterConfig": {"backoffLimit": 0},
    "shutdownAfterJobFinishes": True,
    "ttlSecondsAfterFinished": 0,
    "backoffLimit": 0,
}


@dataclass(frozen=True)
class PodInputs:
    """What a render's head and worker templates share: `image`, the worker's, which the head runs too (ruling 34);
    `items`, the code volume's (code_items; None: an LLM, with no code ConfigMap, ruling 35); `s3`, S3 mode's
    {bucket, prefix, region, deps} (ruling 36; None: ConfigMap mode); `hp`, the HyperPod placement (None: off
    HyperPod)."""

    image: str
    items: list[dict] | None
    s3: dict | None = None
    hp: Placement | None = None


@dataclass(frozen=True)
class ManifestRenderer:
    """The Ray objects of one deployment's `cfg`, their pods from `pod` (pure)."""

    cfg: AppConfig
    pod: PodInputs

    def template(
        self, role: str, resources: dict, *, fetch: dict | None = None, gpus: int = 0, extras: Sequence[Extra] = ()
    ) -> dict:
        """A `role` pod template from `pod`: on HyperPod (`hp`) the head selects its CPU group's type too; an LLM (`items`
        None) gets no code mount and no PYTHONPATH, and the worker VLLM_PORT; in S3 mode (`s3`) the worker, and with
        vendored deps the head, run as the ServiceAccount and copy from the one prefix into the `model` emptyDir, and
        deps go on PYTHONPATH."""
        cfg, image, items, s3, hp = self.cfg, self.pod.image, self.pod.items, self.pod.s3, self.pod.hp
        # No `ports`: KubeRay builds the head Service's ports from them, and its RayService controller needs the default
        # `dashboard` port there (kuberay v1.7.0 common/service.go getServicePorts, utils FetchHeadServiceURL).
        code = items is not None
        mounts = [
            *([{"name": "code", "mountPath": APP_MOUNT, "readOnly": True}] if code else []),
            {"name": "ray-tmp", "mountPath": RAY_TMP},
        ]
        # An LLM pod's HOME is in the ray-tmp emptyDir: the Ray LLM image's HOME is /root, which its containers can't
        # write with every capability dropped, and vLLM, the Hub and Triton cache under ~ (EKS GPU session, 2026-10-25:
        # PermissionError on /root/.cache at the replica's start)
        llm = {**LOG_ENV, **LLM_SERVE_ENV, "HOME": LLM_HOME, **({"VLLM_PORT": VLLM_PORT} if role == "worker" else {})}
        env = RAY_ENV if code else llm
        if code and s3 and s3["deps"]:
            env = {**env, "PYTHONPATH": f"{APP_MOUNT}:{S3_DEPS}"}
        if role == "head":
            env = {**env, **HEAD_ENV}
        gpu_pod = role == "worker" and gpus > 0
        if not gpu_pod:
            env = {**env, **NO_GPU_ENV}
        eks = cfg.eks
        if eks is None:
            raise ValueError("an EKS render needs gpubox.toml's [eks]")
        if eks.tracing:
            env = {**env, **tracing_env(cfg.deployment)}
        ray = {
            "name": f"ray-{role}",
            "image": image,
            "resources": resources,
            "securityContext": _hardened(),
            "lifecycle": {"preStop": {"exec": {"command": ["ray", "stop"]}}},
            "env": [{"name": n, "value": v} for n, v in env.items()],
            "volumeMounts": mounts,
        }
        volumes = [
            *([{"name": "code", "configMap": {"name": code_name(cfg.deployment), "items": items}}] if code else []),
            {"name": "ray-tmp", "emptyDir": {}},
        ]
        arch = {"kubernetes.io/arch": IMAGE_ARCH.get(image, "amd64")}
        spec: dict = {
            "automountServiceAccountToken": False,
            "nodeSelector": arch,
            "containers": [ray],
            "volumes": volumes,
        }
        pooled = eks.gpubox_cluster and (role == "head" or hp is None)  # a HyperPod worker stays on its group
        if priority := priority_of(eks.priority_class_name, role, eks.gpubox_cluster):
            spec["priorityClassName"] = priority
        # both templates (M4c ruling 43), but a head on Auto Mode (M4e ruling 66): its nodes carry no HyperPod health label
        if hp is not None and not (role == "head" and hp.head_auto):
            spec["affinity"] = copy.deepcopy(HEALTH_AFFINITY)
        weights = s3.get("weights") if s3 is not None and role == "worker" else None
        data = s3.get("data") if s3 is not None and role == "worker" else None  # a training run's dataset prefix
        run = bool(s3 and s3.get("run")) and role == "worker"  # deploy --from-run's output
        if s3 is not None and (weights or s3["deps"] or extras or data or run):  # this pod copies from the bucket
            spec["serviceAccountName"] = rayservice_name(cfg.deployment)
            mounts.append({"name": "model", "mountPath": MODEL_MOUNT, "readOnly": True})
            volumes.append({"name": "model", "emptyDir": {}})
            region, limit = s3["region"], FETCH_LIMIT[gpus > 0]

            spec["initContainers"] = [
                *([s3_fetcher(image, s3["bucket"], weights, s3["region"], gpu=bool(gpus))] if weights else []),
                *(extra_fetcher(e, image, s3, gpu=bool(gpus)) for e in extras),
                *([s3_deps_fetcher(image, s3["bucket"], s3["prefix"], s3["region"])] if s3["deps"] else []),
                *(
                    [
                        _s3_copy(
                            DATA_FETCHER, image, f"s3://{s3['bucket']}/{data}", S3_DATA, region, limit, gpu=bool(gpus)
                        )
                    ]
                    if data
                    else []
                ),  # a training run's dataset
                *(
                    [
                        _s3_copy(
                            RUN_FETCHER,
                            image,
                            f"s3://{s3['bucket']}/{s3['prefix']}{model_dir.RUN}/",
                            S3_RUN,
                            region,
                            limit,
                            gpu=bool(gpus),
                        )
                    ]
                    if run
                    else []
                ),  # deploy --from-run's output
            ]
        if extras:
            mounts.append({"name": "extra", "mountPath": EXTRA_MOUNT, "readOnly": True})
            volumes.append({"name": "extra", "emptyDir": {}})
        if role == "worker":
            # KubeRay's own numbers for a RayService worker (utils/constant.go:300-320), but PROBE_TIMEOUT_S and
            # PROBE_FAILURES: a head restart's slow local answers (spike 2026-11-10) no longer take a worker out
            ray["readinessProbe"] = {
                "exec": {"command": PROBE_COMMAND},
                "initialDelaySeconds": 10,
                "timeoutSeconds": PROBE_TIMEOUT_S,
                "periodSeconds": cfg.eks.health_check_s if cfg.eks else 5,
                "successThreshold": 1,
                "failureThreshold": PROBE_FAILURES,
            }
            if s3 is None:
                mounts.append({"name": "weights", "mountPath": WEIGHTS_MOUNT, "readOnly": True})
                volumes.append({"name": "weights", "emptyDir": {}})
            if (fetch is not None or extras) and s3 is None:
                spec["initContainers"] = [
                    *([_fetcher(cfg.model, image, fetch, gpu=bool(gpus))] if fetch else []),
                    *(extra_fetcher(e, image, None, gpu=bool(gpus)) for e in extras),
                ]
            # The worker's alone, CPU or GPU (there is one worker group): the head never gets [eks]'s selector, a taint or
            # a GPU; on a gpubox cluster only gpubox-cpu's (below)
            spec["nodeSelector"] |= eks.node_selector
            own = [pool_toleration("gpu" if gpus else "cpu")] if pooled else []
            if pooled:  # on-demand by default; [eks] spot opts the worker alone into its kind's mixed pool
                spec["nodeSelector"][NODEPOOL] = worker_pool(bool(gpus), eks.spot)
            if tolerations := [*([GPU_TOLERATION] if gpus else []), *own, *eks.tolerations]:
                spec["tolerations"] = tolerations
        else:
            volumes.append(_token_volume())
            if pooled:
                spec["nodeSelector"] |= HEAD_POOL
                spec["tolerations"] = [pool_toleration("cpu")]
            elif hp is not None and hp.head_auto:
                spec["nodeSelector"] |= AUTO
            elif hp is not None and hp.head_type:
                spec["nodeSelector"][INSTANCE_LABEL] = hp.head_type
        if not gpu_pod:
            for c in spec.get("initContainers") or []:
                c["env"] = [*c.get("env", []), *({"name": n, "value": v} for n, v in NO_GPU_ENV.items())]
        # No gpubox/bundle (ruling 30): a code edit then changes only the ConfigMap and serveConfigV2, in place
        # the head too: its Serve proxy takes requests
        notes = dict([DO_NOT_DISRUPT, *([TRACING] if eks.tracing else [])])
        return {"metadata": {"labels": labels_of(cfg), "annotations": notes}, "spec": spec}

    def rayservice(
        self,
        *,
        serve_config: str,
        fetch: dict | None,
        row: Instance | None = None,
        gpus: int = 0,
        nodes: int = 1,
        extras: Sequence[Extra] = (),
        each: list[dict] | None = None,
    ) -> dict:
        """`nodes`: the workers one Serve replica spans (an LLM's pipeline parallel), so the group's
        maxReplicas is [scale] max times it. `each`: every scaled deployment's autoscaling_config once one has its own
        (F1): maxReplicas is their max_replicas summed, and the head leaves the Serve Service only when every one keeps a
        replica. `fetch`: {"revision": <commit sha>, "files": [...]} of cfg.model, fetched into the worker; None: no model.
        `gpus`: the worker's whole GPUs (0: a CPU worker), sized from `row` (worker_resources). The head runs the worker's
        `image` (ruling 34)."""
        cfg, image, hp = self.cfg, self.pod.image, self.pod.hp
        most = sum(c["max_replicas"] for c in each) * nodes if each else config.bounds(cfg)[1] * nodes
        cpu, mem = head_size(most, llm=self.pod.items is None, eks=cfg.eks)
        head_res = {"requests": {"cpu": cpu, "memory": mem}, "limits": {"memory": mem}}
        spec: dict = {
            "upgradeStrategy": {"type": "NewCluster"},
            "serveConfigV2": serve_config,
            "rayClusterConfig": {
                "rayVersion": ray_version(image),
                "enableInTreeAutoscaling": True,
                "autoscalerOptions": _autoscaler(),
                "headGroupSpec": {
                    "rayStartParams": dict(HEAD_START),
                    "template": self.template("head", head_res),
                },
                "workerGroupSpecs": [
                    {
                        "groupName": "gpu" if gpus else "cpu",
                        "replicas": 0,
                        "minReplicas": 0,
                        "maxReplicas": most,
                        "scaleStrategy": {},  # ruling 38: what KubeRay's finalizer Update writes, so it changes no spec
                        "rayStartParams": dict(MIG_START) if part_of(cfg) else {},
                        "template": self.template(
                            "worker",
                            worker_resources(
                                row, gpus, hp.room if hp else (), worker_efa(cfg, row, gpus), part_of(cfg)
                            ),
                            fetch=fetch,
                            gpus=gpus,
                            extras=extras,
                        ),
                    }
                ],
            },
        }
        # A worker always serves (min 1 or more: config sets idle off), so the head takes no traffic; at zero (idle on) its
        # proxy takes the waking call
        if all(c["min_replicas"] >= 1 for c in each) if each else cfg.idle == "off":
            spec["excludeHeadPodFromServeSvc"] = True
        # KubeRay: RAY_REDIS_ADDRESS on the head, its redis-cleanup Job on delete
        if gcs := cfg.eks and cfg.eks.gcs_redis:
            spec["rayClusterConfig"]["gcsFaultToleranceOptions"] = {"redisAddress": gcs}
        for group in spec["rayClusterConfig"]["workerGroupSpecs"]:
            group["template"]["metadata"]["annotations"][PLACEMENT] = placement(group)
        meta = {
            "name": rayservice_name(cfg.deployment),
            "namespace": _namespace(cfg),
            "labels": labels_of(cfg),
            "annotations": {
                "gpubox/spec-sha256": ids.content_hash(spec),
                CLUSTER: cluster_hash({"spec": spec}),
                MIN_COPIES: str(max(config.bounds(cfg)[0], 1)),
            },
        }
        return {"apiVersion": "ray.io/v1", "kind": "RayService", "metadata": meta, "spec": spec}

    def rayjob(self, *, env: dict[str, str], row: Instance | None = None, gpus: int = 0, bundle: str = "") -> dict:
        """A training run's RayJob (spec 2026-11-06 B), pure: a CPU head and one worker group of [train] nodes pods, each
        asking `gpus` whole GPUs (its node's) and, with [eks] efa, its EFA devices; both from template, so they sit
        where a deploy's would, with `env` (the run's) on their Ray containers. K8sJobMode: KubeRay submits once the
        cluster is up (SidecarMode's submitter can end before the workers are, and the RayJob then waits out its
        deadline: k3d, 2026-11-06). Its name hashes its spec, so the same run renders the same name. `s3`: template's,
        with `data`, the run's dataset prefix each worker copies; None: no copies (the k3d tier). `hp`: template's, as
        a deploy's on HyperPod: the worker on its group, the head on its CPU group or on Auto Mode."""
        cfg, image, hp = self.cfg, self.pod.image, self.pod.hp
        t = cfg.train
        if t is None:
            raise ValueError("a training render needs gpubox.toml's [train]")
        # a GPU run's head runs the 7 GB Ray LLM image and the driver: the LLM head's size (the 2026-11-07 2 x p4d run's
        # small head left KubeRay's job status checks failing for 300 s)
        cpu, mem = head_size(t.nodes, llm=gpus > 0, eks=cfg.eks)
        head = self.template("head", {"requests": {"cpu": cpu, "memory": mem}, "limits": {"memory": mem}})
        # no autoscaler here
        head["spec"]["volumes"] = [v for v in head["spec"]["volumes"] if v["name"] != TOKEN_VOLUME]
        worker = self.template(
            "worker", worker_resources(row, gpus, hp.room if hp else (), worker_efa(cfg, row, gpus)), gpus=gpus
        )
        # Serve's: a run's worker serves nothing (KubeRay's own then)
        worker["spec"]["containers"][0].pop("readinessProbe")
        for tpl in (head, worker):
            c = tpl["spec"]["containers"][0]
            # "0": the workers' prints go to the driver, whose submitter pod outlives the cluster (gpubox logs reads it)
            c["env"] = [{**e, "value": "0"} if e["name"] == "RAY_LOG_TO_STDERR" else e for e in c["env"]]
            c["env"] += [{"name": n, "value": v} for n, v in env.items()]
        h = head["spec"]
        submitter = {
            "metadata": {"labels": labels_of(cfg)},
            "spec": {
                "restartPolicy": "Never",
                "automountServiceAccountToken": False,
                "nodeSelector": dict(h["nodeSelector"]),
                **{k: copy.deepcopy(h[k]) for k in ("tolerations", "priorityClassName") if k in h},
                "containers": [
                    {
                        "name": SUBMITTER,
                        "image": image,
                        "securityContext": _hardened(),
                        "resources": {"requests": dict(AUTOSCALER), "limits": {"memory": AUTOSCALER["memory"]}},
                        "env": [{"name": n, "value": v} for n, v in NO_GPU_ENV.items()],
                    }
                ],
            },
        }
        group = {
            "groupName": "gpu" if gpus else "cpu",
            "replicas": t.nodes,
            "minReplicas": t.nodes,
            "maxReplicas": t.nodes,
            "rayStartParams": {},
            "template": worker,
        }
        worker["metadata"]["annotations"][PLACEMENT] = placement(group)
        spec = {
            **copy.deepcopy(JOB_FIXED),
            "submitterPodTemplate": submitter,
            "activeDeadlineSeconds": t.max_runtime_s,
            "rayClusterSpec": {
                "rayVersion": ray_version(image),
                "workerGroupSpecs": [group],
                "headGroupSpec": {"rayStartParams": dict(HEAD_START), "template": head},
            },
        }
        name = ids.model_name(cfg.deployment, {**spec, "bundle": bundle})  # the code rides the ConfigMap: hash it too
        if "GPUBOX_BUCKET" in env:  # the output prefix names the job, so it joins the spec once the name is hashed
            for tpl in (head, worker):
                tpl["spec"]["containers"][0]["env"].append(
                    {"name": OUTPUT_ENV, "value": run_output(cfg.deployment, name)}
                )
        meta = {
            "name": name,
            "namespace": _namespace(cfg),
            "labels": labels_of(cfg),
            "annotations": {"gpubox/spec-sha256": ids.content_hash(spec), "gpubox/bundle": bundle},
        }
        return {"apiVersion": "ray.io/v1", "kind": "RayJob", "metadata": meta, "spec": spec}


def run_output(dep: str, job: str) -> str:
    """Where rank 0 uploads GPUBOX_OUT: SageMaker's layout (sagemaker.train.output_prefix), for the gate and from-run."""
    return f"runs/{dep}/{job}/output/model/"


def unnamed(spec: dict) -> dict:
    """A RayJob's spec as its name hashes it (pure): without the Ray containers' OUTPUT_ENV."""
    out = copy.deepcopy(spec)
    cluster = out.get("rayClusterSpec") or {}
    for g in [cluster.get("headGroupSpec") or {}, *(cluster.get("workerGroupSpecs") or [])]:
        for c in ((g.get("template") or {}).get("spec") or {}).get("containers") or []:
            if isinstance(c.get("env"), list):
                c["env"] = [e for e in c["env"] if e.get("name") != OUTPUT_ENV]
    return out


def manifests(
    cfg: AppConfig,
    *,
    image: str,
    bundle: Bundle,
    env: dict[str, str],
    fetch: dict | None,
    row: Instance | None = None,
    gpus: int = 0,
    s3: dict | None = None,
    hp: Placement | None = None,
    extras: Sequence[Extra] = (),
) -> list[dict]:
    """The deploy's objects in KINDS order. `extras`: [weights.<name>]'s, fetched into the worker (part C). Every application gets gpubox's env, then `env` (the caller's, never
    over gpubox's own names). Each application's scaled deployments idle as cfg.idle says (config sets the warm
    preset's, and any floor's, to off). `row`, `gpus` and `s3`: rayservice's; S3 mode adds the ServiceAccount, and
    the weights are in the one prefix's copy. Off HyperPod (`hp` None), a pinned node fills (filled)."""
    fill = filled(cfg, gpus) if hp is None else cfg
    start, cfg = (fill.scale_max if fill is not cfg else None), fill
    cpus = worker_resources(row, gpus, hp.room if hp else (), part=part_of(cfg))["requests"]["cpu"]
    own = {
        "GPUBOX_DEPLOYMENT": cfg.deployment,
        "GPUBOX_CPUS": cpus,
        **({"GPUBOX_GPUS": str(gpus)} if gpus else {}),
        stamp.ENV: bundle_digest(bundle),
    }
    if s3 and s3.get("run"):  # deploy --from-run: the run's output, as SageMaker's GPUBOX_RUN
        own["GPUBOX_RUN"] = S3_RUN
    if fetch is not None:
        own |= {
            "GPUBOX_WEIGHTS": S3_WEIGHTS if s3 else WEIGHTS_MOUNT,
            "GPUBOX_MODEL_ID": cfg.model,
            "GPUBOX_REVISION": fetch["revision"],
            "HF_HUB_OFFLINE": "1",
        }
    if cfg.trust_remote_code:  # the library writes the repo's modules there: the only writable mount is ray-tmp
        own |= {"GPUBOX_TRUST_REMOTE_CODE": "1", "HF_MODULES_CACHE": f"{RAY_TMP}/gpubox-modules"}
    if cfg.rerank_template:
        own |= {"GPUBOX_RERANK_TEMPLATE": cfg.rerank_template}
    own |= extras_env(extras, EXTRA_MOUNT) | ({"HF_HUB_OFFLINE": "1"} if extras else {})
    _add_user_env(own, env)
    code = next((raw for p, raw, _ in _files(bundle) if p == "deployment.py"), None)
    apps = applications(bundle, cfg)
    scaled = [_scaled(a, code, cfg_scaling(cfg, start=start)) for a in apps]
    # F1: once a deployment has its own bounds, each may need its max at once, so the group's ceiling is their sum
    mine = any(owns(d) for a in apps for d in a.get("deployments") or [])
    each = [d["autoscaling_config"] for a in scaled for d in a["deployments"]] if mine else None
    if each and (most := sum(c["max_replicas"] for c in each)) > config.EKS_MAX_REPLICAS:
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"app/config.yaml's deployments add up to {most} max_replicas, "
            f"over the {config.EKS_MAX_REPLICAS} workers an EKS deploy runs",
            "lower their max_replicas (a deployment without its own autoscaling_config counts [scale] max)",
        )
    rs = ManifestRenderer(cfg, PodInputs(image, code_items(bundle), s3, hp)).rayservice(
        serve_config=serve_config(scaled, own), fetch=fetch, row=row, gpus=gpus, extras=extras, each=each
    )
    if floors := own_floors(apps):
        rs["metadata"]["annotations"][OWN_MIN] = json.dumps(floors, sort_keys=True)
    return [*([service_account(cfg)] if s3 else []), code_configmap(cfg, bundle), rs]


def own_floors(apps: list[dict]) -> dict[str, int]:
    """Each listed deployment's own min_replicas, 1 at least, by "<app>/<name>" (pure; F1): what `gpubox idle off`
    brings back for it ([scale]'s floor for the rest). own_scaling has checked them."""
    return {
        f"{a['name']}/{d['name']}": max(d["autoscaling_config"]["min_replicas"], 1)
        for a in apps
        for d in a.get("deployments") or []
        if isinstance(d.get("autoscaling_config"), dict) and "min_replicas" in d["autoscaling_config"]
    }


def worker_ceiling(cfg: AppConfig, bundle: Bundle) -> int:
    """The worker group's maxReplicas manifests renders for a Ray app on HyperPod (pure; F1): every listed
    deployment's max summed once one has its own bounds, else [scale] max, so the head pick sizes the head the render
    asks for."""
    apps, code = applications(bundle, cfg), next((raw for p, raw, _ in _files(bundle) if p == "deployment.py"), None)
    if not any(owns(d) for a in apps for d in a.get("deployments") or []):
        return config.bounds(cfg)[1]
    scale = cfg_scaling(cfg)
    return sum(d["autoscaling_config"]["max_replicas"] for a in apps for d in _scaled(a, code, scale)["deployments"])


def llm_manifests(
    cfg: AppConfig,
    *,
    image: str,
    kwargs: dict,
    target: int,
    fetch: dict,
    row: Instance | None,
    gpus: int,
    s3: dict | None = None,
    hp: Placement | None = None,
) -> list[dict]:
    """An LLM's objects (ruling 35): the RayService alone (after the ServiceAccount in S3 mode), its one application
    llm_application with `kwargs` (its engine_kwargs) and cfg_scaling(cfg, `target`), bypassing scaled_deployments (no
    deployments, no App). An LLM replica takes its worker's GPUs, or with pipeline_parallel_size that many workers'
    (Ray Serve LLM's placement group packs a stage a node). Off HyperPod, a one-node copy's pinned node fills (filled)."""
    nodes = kwargs.get("pipeline_parallel_size", 1)
    fill = filled(cfg, gpus) if hp is None and nodes == 1 else cfg
    start, cfg = (fill.scale_max if fill is not cfg else None), fill
    app = llm_application(
        cfg.deployment,
        kwargs=kwargs,
        scaling=cfg_scaling(cfg, target, start),
        env=dict(LLM_ENV),
        source=S3_WEIGHTS if s3 else WEIGHTS_MOUNT,
        ingress=cfg.eks.ingress_per_copy if cfg.eks else INGRESS_PER_COPY,
    )
    sc = yaml.safe_dump({"applications": [app]}, sort_keys=False)
    rs = ManifestRenderer(cfg, PodInputs(image, None, s3, hp)).rayservice(
        serve_config=sc, fetch=fetch, row=row, gpus=gpus, nodes=nodes
    )
    return [*([service_account(cfg)] if s3 else []), rs]


def app_names(manifests: list[dict]) -> list[str]:
    rs = next(m for m in manifests if m["kind"] == "RayService")
    return [a["name"] for a in yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"]]


def lint(
    manifests: list[dict],
    dep: str,
    namespace: str,
    priority_class: str | None = None,
    where: tuple[str, str] | None = None,
    *,
    gpubox_cluster: bool = False,
    pooled: bool | None = None,
    top: str = "RayService",
) -> None:
    """Refuse the first manifest that isn't gpubox's own shape or whose pinned values differ (manifest_lint's
    ManifestLinter, with these as its LintPolicy). The cause names the object and the field."""
    from gpubox.targets.eks.manifest_lint import LintPolicy, ManifestLinter  # it reads this module's names

    policy = LintPolicy(dep, namespace, priority_class, where, gpubox_cluster, pooled, top)
    ManifestLinter(policy, manifests).lint()


def sglang_service_spec(dep: str) -> dict:
    """The headless Service's spec sglang_service renders (pure), for the linter."""
    return {
        "clusterIP": "None",
        "publishNotReadyAddresses": True,
        "selector": {"gpubox/deployment": dep},
        "ports": [{"name": "dist", "port": DIST_PORT}],
    }

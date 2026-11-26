"""The EKS manifests' linter (pure): every manifest a plan applies is gpubox's own shape (SHAPES) with its pinned values,
checked before any write and again at apply. render.lint is its entry point."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import yaml

from gpubox import config, ids
from gpubox.contracts import sizing
from gpubox.engines import images
from gpubox.escape import shown
from gpubox.serve_runtime import stamp
from gpubox.ship import model_dir
from gpubox.targets.cluster.spec import pool_toleration
from gpubox.targets.eks.hardware import INSTANCE_LABEL, cpu_amd64
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.render import (
    AMD64,
    API_VERSIONS,
    AUTO,
    CLUSTER,
    COPIES,
    DATA_FETCHER,
    DEPS_FETCHER,
    DIST_PORT,
    DO_NOT_DISRUPT,
    EFA,
    EKS_PREFIX,
    EXTRA_FETCHER,
    EXTRA_MOUNT,
    FETCH_COMMAND,
    FETCH_ENV,
    FETCHER,
    GPU,
    GPU_TOLERATION,
    HEAD_POOL,
    HEAD_START,
    HEALTH_AFFINITY,
    JOB_FIXED,
    JOB_NAME,
    JOBS_IMPORT,
    JOBS_PORT,
    KINDS,
    LLM_APP,
    LLM_CONFIG_KEYS,
    LLM_ENV,
    LLM_IMPORT,
    LLM_KEY,
    LLM_KWARGS,
    LLM_TRACES,
    MIG_START,
    MIN_COPIES,
    NO_GPU_ENV,
    NODE_RESOURCE,
    NODES,
    OPS_RESOURCE,
    OUTPUT_ENV,
    OWN_MIN,
    PLACEMENT,
    PP_MAX,
    PROBE_COMMAND,
    RAY_POD_PORTS,
    RUN_FETCHER,
    S3_COMMAND,
    S3_DATA,
    S3_DEPS,
    S3_PROCS,
    S3_RUN,
    S3_SOURCE,
    S3_WEIGHTS,
    SGLANG_COMMAND,
    SGLANG_COPIER,
    SGLANG_KEY,
    SGLANG_PROBE,
    SLICES,
    SUBMITTER,
    TOKEN_VOLUME,
    TOPS,
    TRACING,
    WEIGHTS_MOUNT,
    WEIGHTS_SOURCE,
    _autoscaler,
    _engines,
    _hardened,
    _serve_env_problem,
    _token_volume,
    _walk,
    accelerator,
    autoscaler_resources,
    autoscaling_configs,
    code_name,
    ingress_config,
    jobs_application,
    jobs_env,
    nodes_of,
    placement,
    priority_of,
    ray_resources,
    rayservice_name,
    replicas_of,
    run_output,
    s3_env,
    scales_as_rendered,
    sglang_service_spec,
    summed,
    tolerates_gpu,
    unnamed,
)
from gpubox.targets.prepare import runtime_env_installs
from gpubox.targets.sagemaker.engine_env import PERFORMANCE_MODE
from gpubox.targets.sagemaker.render import SECRET_ENV, SECRET_VALUE, _lint_error

# The one shape gpubox renders, key by key. SCALAR: any scalar; STRINGS: a mapping of scalars under any keys; [s]: a
# list of s; {}: a mapping of exactly those keys (each optional).
SCALAR, STRINGS = "scalar", "strings"
_LABELS = dict.fromkeys(("app.kubernetes.io/managed-by", "gpubox/app", "gpubox/deployment"), SCALAR)
_ANNOTATIONS = dict.fromkeys(
    ("gpubox/spec-sha256", "gpubox/bundle", CLUSTER, MIN_COPIES, OWN_MIN, NODES, COPIES), SCALAR
)
_META = {"name": SCALAR, "namespace": SCALAR, "labels": _LABELS, "annotations": _ANNOTATIONS}
_EXEC = {"exec": {"command": [SCALAR]}}
_RESOURCES = {
    "requests": {"cpu": SCALAR, "memory": SCALAR, GPU: SCALAR, EFA: SCALAR, **dict.fromkeys(SLICES, SCALAR)},
    "limits": {"memory": SCALAR, GPU: SCALAR, EFA: SCALAR, **dict.fromkeys(SLICES, SCALAR)},
}
_SECURITY = {"allowPrivilegeEscalation": SCALAR, "capabilities": {"drop": [SCALAR]}}
_MOUNTS = [{"name": SCALAR, "mountPath": SCALAR, "readOnly": SCALAR}]
_CONTAINER = {
    "name": SCALAR,
    "image": SCALAR,
    "env": [{"name": SCALAR, "value": SCALAR}],
    "resources": _RESOURCES,
    "securityContext": _SECURITY,
    "volumeMounts": _MOUNTS,
}
_PROBE = {
    **_EXEC,
    **dict.fromkeys(
        ("initialDelaySeconds", "timeoutSeconds", "periodSeconds", "successThreshold", "failureThreshold"), SCALAR
    ),
}
# command: the sglang container beside an SGLang deployment's Ray container (_sglang_problem); a Ray container has none
_RAY = {**_CONTAINER, "lifecycle": {"preStop": _EXEC}, "readinessProbe": _PROBE, "command": [SCALAR]}
_INIT = {**_CONTAINER, "command": [SCALAR], "terminationMessagePolicy": SCALAR}
_ITEMS = [{"key": SCALAR, "path": SCALAR}]
_PROJECTED = {
    "sources": [
        {
            "serviceAccountToken": {"path": SCALAR, "expirationSeconds": SCALAR},
            "configMap": {"name": SCALAR, "items": _ITEMS},
            "downwardAPI": {"items": [{"path": SCALAR, "fieldRef": {"fieldPath": SCALAR}}]},
        }
    ]
}
_VOLUME = {
    "name": SCALAR,
    "emptyDir": {},
    "configMap": {"name": SCALAR, "items": [{**_ITEMS[0], "mode": SCALAR}]},
    "projected": _PROJECTED,
}
_TOLERATION = dict.fromkeys(("key", "operator", "value", "effect", "tolerationSeconds"), SCALAR)
_MATCH = {"matchExpressions": [{"key": SCALAR, "operator": SCALAR, "values": [SCALAR]}]}
_AFFINITY = {
    "nodeAffinity": {
        "requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [_MATCH]},
        "preferredDuringSchedulingIgnoredDuringExecution": [{"weight": SCALAR, "preference": _MATCH}],
    }
}
_POD = {
    "metadata": {"labels": _LABELS, "annotations": dict.fromkeys((DO_NOT_DISRUPT[0], PLACEMENT, TRACING[0]), SCALAR)},
    "spec": {
        "automountServiceAccountToken": SCALAR,
        "serviceAccountName": SCALAR,
        "nodeSelector": STRINGS,
        "priorityClassName": SCALAR,
        "affinity": _AFFINITY,
        "tolerations": [_TOLERATION],
        "containers": [_RAY],
        "initContainers": [_INIT],
        "volumes": [{**_VOLUME, "emptyDir": {"medium": SCALAR}}],  # medium: an SGLang worker's /dev/shm
    },
}
_START = {
    "rayStartParams": {"num-cpus": SCALAR, "num-gpus": SCALAR, "runtime-env-agent-port": SCALAR, "resources": SCALAR},
    "template": _POD,
}
_WORKER = {
    **_START,
    **dict.fromkeys(("groupName", "replicas", "minReplicas", "maxReplicas"), SCALAR),
    "scaleStrategy": {},
}
# autoscalerOptions' image, envFrom, command and args stay out: the shape refuses them; version v2 (human 2026-10-29, as their own
# RayCluster); its env is AUTOSCALER_ENV
# exactly (lint compares autoscalerOptions whole)
_AUTOSCALER = {
    "version": SCALAR,
    "idleTimeoutSeconds": SCALAR,
    "upscalingMode": SCALAR,
    "resources": _RESOURCES,
    "securityContext": _SECURITY,
    "env": [{"name": SCALAR, "value": SCALAR}],
    "volumeMounts": _MOUNTS,
}
SHAPES = {
    "ServiceAccount": {"apiVersion": SCALAR, "kind": SCALAR, "metadata": _META, "automountServiceAccountToken": SCALAR},
    "ConfigMap": {"apiVersion": SCALAR, "kind": SCALAR, "metadata": _META, "data": STRINGS, "binaryData": STRINGS},
    "RayService": {
        "apiVersion": SCALAR,
        "kind": SCALAR,
        "metadata": _META,
        "spec": {
            "upgradeStrategy": {"type": SCALAR},
            "serveConfigV2": SCALAR,
            "excludeHeadPodFromServeSvc": SCALAR,
            "rayClusterConfig": {
                "rayVersion": SCALAR,
                "enableInTreeAutoscaling": SCALAR,
                "autoscalerOptions": _AUTOSCALER,
                "gcsFaultToleranceOptions": {"redisAddress": SCALAR},
                "headGroupSpec": _START,
                "workerGroupSpecs": [_WORKER],
            },
        },
    },
    "RayJob": {
        "apiVersion": SCALAR,
        "kind": SCALAR,
        "metadata": _META,
        "spec": {
            **dict.fromkeys(
                (
                    "entrypoint",
                    "submissionMode",
                    "shutdownAfterJobFinishes",
                    "ttlSecondsAfterFinished",
                    "activeDeadlineSeconds",
                    "backoffLimit",
                ),
                SCALAR,
            ),
            "submitterConfig": {"backoffLimit": SCALAR},
            "submitterPodTemplate": {
                "metadata": {"labels": _LABELS},
                "spec": {
                    **dict.fromkeys(("restartPolicy", "automountServiceAccountToken", "priorityClassName"), SCALAR),
                    "nodeSelector": STRINGS,
                    "tolerations": [_TOLERATION],
                    "containers": [_CONTAINER],
                },
            },
            "rayClusterSpec": {"rayVersion": SCALAR, "headGroupSpec": _START, "workerGroupSpecs": [_WORKER]},
        },
    },
}


# SGLang's pod (EKS step 1): one container, the adapter's /ping as its readiness, /dev/shm in memory
_SGLANG = {
    **_CONTAINER,
    "securityContext": {**_SECURITY, "capabilities": {"drop": [SCALAR], "add": [SCALAR]}},  # add: IPC_LOCK, nodes > 1
    "command": [SCALAR],
    "readinessProbe": {
        "httpGet": {"path": SCALAR, "port": SCALAR},
        **dict.fromkeys(("initialDelaySeconds", "timeoutSeconds", "periodSeconds", "failureThreshold"), SCALAR),
    },
}
_STATEFULSET: dict = {
    "apiVersion": SCALAR,
    "kind": SCALAR,
    "metadata": _META,
    "spec": {
        "replicas": SCALAR,
        "serviceName": SCALAR,
        "podManagementPolicy": SCALAR,
        "updateStrategy": {"type": SCALAR},
        "selector": {"matchLabels": STRINGS},
        "template": {
            "metadata": {"labels": _LABELS, "annotations": dict.fromkeys((DO_NOT_DISRUPT[0],), SCALAR)},
            "spec": {
                **{k: v for k, v in _POD["spec"].items() if k != "affinity"},
                "containers": [_SGLANG],
                "volumes": [{**_VOLUME, "emptyDir": {"medium": SCALAR}}],
            },
        },
    },
}
SHAPES["StatefulSet"] = _STATEFULSET
# [eks] nodes > 1: the headless Service that names each pod in DNS, so the ranks find pod 0's torch.distributed port
_SERVICE: dict = {
    "apiVersion": SCALAR,
    "kind": SCALAR,
    "metadata": _META,
    "spec": {
        "clusterIP": SCALAR,
        "publishNotReadyAddresses": SCALAR,
        "selector": STRINGS,
        "ports": [{"name": SCALAR, "port": SCALAR}],
    },
}
SHAPES["Service"] = _SERVICE
# A gpubox-made cluster's GCS cache (ElastiCache Serverless, TLS only): the one GCS address a RayService may name
GCS_ADDRESS = re.compile(r"rediss://[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?\.cache\.amazonaws\.com:[0-9]{1,5}")


def _off_shape(node, shape, path: str) -> str | None:
    """The path of the first key in `node` that `shape` doesn't hold, or of a value of the wrong kind; None: none."""
    if shape == SCALAR:
        return path if isinstance(node, (dict, list)) else None
    if shape == STRINGS:
        return None if isinstance(node, dict) and not any(isinstance(v, (dict, list)) for v in node.values()) else path
    if isinstance(shape, list):
        if not isinstance(node, list):
            return path
        return next(filter(None, (_off_shape(v, shape[0], f"{path}[{i}]") for i, v in enumerate(node))), None)
    if not isinstance(node, dict):
        return path
    return next(
        filter(
            None, (f"{path}.{k}" if k not in shape else _off_shape(v, shape[k], f"{path}.{k}") for k, v in node.items())
        ),
        None,
    )


def _named(m) -> str:
    """A manifest's name for a refusal, whatever its types."""
    meta = m.get("metadata") if isinstance(m, dict) else None
    return str(meta.get("name")) if isinstance(meta, dict) else "None"


def _labelled(meta: dict, dep: str) -> bool:
    labels = meta.get("labels") or {}
    return bool(
        labels.get("app.kubernetes.io/managed-by") == "gpubox"
        and labels.get("gpubox/deployment") == dep
        and labels.get("gpubox/app")
    )


def _gpu_problem(head: bool, pod: dict, pooled: bool = False) -> str | None:
    """Ruling 34's placement (pure): GPUs on the worker's Ray container only, whole and limited as requested, with
    GPU_TOLERATION first; the head on amd64 alone (on HyperPod, plus an amd64 CPU type: ruling 42), with no
    toleration, or on a gpubox-made cluster (`pooled`) on gpubox-cpu on-demand, tolerating that pool alone; the
    worker on amd64, a CPU one tolerating neither GPU taint."""
    containers, inits = pod.get("containers") or [], pod.get("initContainers") or []
    if any(
        k in ((c.get("resources") or {}).get(r) or {})
        for c in inits
        for r in ("requests", "limits")
        for k in (GPU, *SLICES)
    ):
        return f"an init container asks {GPU}"
    asking = [
        c
        for c in containers
        if any(k in ((c.get("resources") or {}).get(r) or {}) for r in ("requests", "limits") for k in (GPU, *SLICES))
    ]
    res = (asking or containers or [{}])[0].get("resources") or {}  # an SGLang worker's: its sglang container's
    accel = accelerator(res)  # one MIG slice ([eks] partition) places as a GPU does
    want, limit = (res.get(k, {}).get(accel) for k in ("requests", "limits"))
    if (want, limit) != (None, None) and (head or want != limit or not re.fullmatch(r"[1-9][0-9]?", str(want))):
        return f"only the worker asks {accel}, a whole number, its limit the request"
    selector = pod.get("nodeSelector") or {}
    head_type = selector.get(INSTANCE_LABEL)
    heads = (
        [{**AMD64, **HEAD_POOL}]
        if pooled
        else [{**AMD64, **({INSTANCE_LABEL: head_type} if head_type else {})}, {**AMD64, **AUTO}]
    )
    if selector.get("kubernetes.io/arch") != "amd64" or (head and selector not in heads):
        return (
            "the nodeSelector isn't amd64 (the head's is exactly that, that and an amd64 CPU instance type, or that "
            "and an Auto Mode node; on a gpubox cluster that and gpubox-cpu on-demand)"
        )
    if head and head_type is not None and (not isinstance(head_type, str) or cpu_amd64(head_type) is None):
        return f"the head's nodeSelector names {shown(str(head_type))}, which isn't an amd64 CPU type gpubox knows"
    if head and pod.get("tolerations") != ([pool_toleration("cpu")] if pooled else None):
        return "spec.tolerations: only the worker tolerates a taint (on a gpubox cluster the head gpubox-cpu's alone)"
    if want is None and pool_toleration("gpu") in (pod.get("tolerations") or []):
        return "a CPU worker tolerates the gpubox-gpu pool's taint"
    if want is not None and (pod.get("tolerations") or [None])[0] != GPU_TOLERATION:
        return f"the GPU worker's first toleration isn't {GPU}'s (Exists, NoSchedule)"
    if want is None and any(tolerates_gpu(t) for t in pod.get("tolerations") or []):
        return f"a CPU worker tolerates the {GPU} taint (so it could hold a GPU node)"
    return None


def _s3_copy_ok(init: dict, bucket: str, dep: str) -> bool:
    """One S3 mode copy (pure): FETCHER's of one staged weights prefix in `bucket` into S3_WEIGHTS, or DEPS_FETCHER's of
    `dep`'s own prefix's gpubox-deps/ (s3_prefix) into S3_DEPS, by S3_COMMAND."""
    cmd = [str(x) for x in (init.get("command") or [])]
    if len(cmd) != len(S3_COMMAND) + 3 or cmd[:-3] != list(S3_COMMAND) or cmd[-3] not in S3_PROCS.values():
        return False
    if into := S3_WEIGHTS if init.get("name") == FETCHER else _extra_into(init):  # the model's, or a [weights]'s
        m = WEIGHTS_SOURCE.match(cmd[-2])
        return bool(m and m["bucket"] == bucket and cmd[-1] == into)
    m = S3_SOURCE.match(cmd[-2])
    rest, into = {
        DEPS_FETCHER: (f"{model_dir.DEPS}/", S3_DEPS),
        DATA_FETCHER: ("", S3_DATA),
        RUN_FETCHER: (f"{model_dir.RUN}/", S3_RUN),
    }.get(str(init.get("name")), (None, None))  # a training run's dataset is its own prefix whole
    return bool(m and m["bucket"] == bucket and m["dep"] == dep and m["rest"] == rest and cmd[-1] == into)


def _s3_problem(head: bool, inits: list, bucket: str, dep: str) -> str | None:
    """S3 mode's init containers (pure; ruling 36): the head's DEPS_FETCHER alone; the worker's FETCHER, then
    DEPS_FETCHER, either or both, each _s3_copy_ok."""
    names = [i.get("name") for i in inits]
    extra = [n for n in names if isinstance(n, str) and n.startswith(EXTRA_FETCHER)]
    want = (
        [DEPS_FETCHER]
        if head
        else [
            *([FETCHER] if FETCHER in names else []),
            *extra,
            *([DEPS_FETCHER] if DEPS_FETCHER in names else []),
            *([DATA_FETCHER] if DATA_FETCHER in names else []),
            *([RUN_FETCHER] if RUN_FETCHER in names else []),
        ]
    )
    if not names or names != want or not all(_s3_copy_ok(i, bucket, dep) for i in inits):
        return (
            f"the init containers aren't only S3 mode's copies: {FETCHER}'s of the staged weights in s3://{bucket}/"
            f"weights/ into {S3_WEIGHTS} (the worker), {DEPS_FETCHER}'s of s3://{bucket}/{EKS_PREFIX}{dep}/<digest>/"
            f"{model_dir.DEPS}/ into {S3_DEPS}, and a training run's {DATA_FETCHER}'s of its dataset into {S3_DATA}"
        )
    return None


def _pinned_values(
    where: str,
    group: dict,
    pod: dict,
    s3: tuple[str, str] | None = None,
    dep: str = "",
    pooled: bool = False,
    job: bool = False,
    jobs: bool = False,
) -> str | None:
    """The values gpubox renders that the shape alone doesn't pin (pure): the ray start params (KubeRay pastes them
    unquoted into the container's shell), at most one worker that scales to zero, one Ray container, its preStop and
    readiness commands, ruling 34's GPU placement (_gpu_problem), and the init containers: the one weights fetch
    with its fixed command head (options before `--`), or in S3 mode (`s3`: the bucket and region) the copies
    (_s3_problem). `jobs`: an SGLang deployment on Ray Serve's, whose head carries OPS_RESOURCE and whose worker
    NODE_RESOURCE, each as ray_resources quotes it, and whose worker's Ray container has the sglang one beside it."""
    head = where == "headGroupSpec"
    limits = [
        c.get("resources", {}).get("limits", {})
        for c in group.get("template", {}).get("spec", {}).get("containers", [])
    ]
    sliced = any(k.startswith("nvidia.com/mig-") for lim in limits for k in lim)
    start = HEAD_START if head else MIG_START if sliced else {}
    if jobs:
        start = {**start, "resources": ray_resources(OPS_RESOURCE if head else NODE_RESOURCE)}
    if (got := group.get("rayStartParams")) != start:
        if jobs and isinstance(got, dict) and autoscaler_resources(got.get("resources")) is None:
            return (
                f"{where}.rayStartParams.resources isn't in its own pair of quotes, as {ray_resources(NODE_RESOURCE)}: "
                "Ray's KubeRay autoscaler drops the first and last character and the backslashes before it parses "
                "the JSON, and crash-loops on plain JSON, so the head never becomes ready"
            )
        return f"{where}.rayStartParams aren't gpubox's"
    scales = [group.get(k) for k in ("replicas", "minReplicas", "scaleStrategy")]
    most = group.get("maxReplicas")
    if not head and job:  # a training run's: [train] nodes pods, fixed
        if not (type(most) is int and 1 <= most <= config.TRAIN_NODES_MAX and scales == [most, most, None]):
            return f"{where} isn't one worker group of 1 to {config.TRAIN_NODES_MAX} fixed pods (replicas = min = max)"
    elif not head and (scales != [0, 0, {}] or type(most) is not int or not 1 <= most <= config.EKS_MAX_REPLICAS):
        return (
            f"{where} isn't one worker group that scales to zero (replicas 0, minReplicas 0, maxReplicas 1 to "
            f"{config.EKS_MAX_REPLICAS}, scaleStrategy {{}})"
        )
    containers, inits = pod.get("containers") or [], pod.get("initContainers") or []
    if len(containers) != (2 if jobs and not head else 1) or "command" in containers[0]:
        return "the pod doesn't run exactly one Ray container" + (" and, beside it, the sglang one" if jobs else "")
    if jobs and not head and accelerator(r := containers[0].get("resources") or {}) in (r.get("limits") or {}):
        return f"the Ray container asks {GPU}: an SGLang worker's GPUs are its sglang container's"
    if containers[0].get("lifecycle") != {"preStop": {"exec": {"command": ["ray", "stop"]}}}:
        return "the Ray container's preStop isn't ray stop"
    probe = containers[0].get("readinessProbe")
    if probe is not None and (head or probe.get("exec") != {"command": PROBE_COMMAND}):
        return "the Ray container's readiness probe isn't gpubox's"
    if problem := _gpu_problem(head, pod, pooled):
        return problem
    if s3 is not None and (inits or not head):
        return _s3_problem(head, inits or [{}], s3[0], dep)
    if not inits:
        return None
    if head or not all(_fetch_ok(c, i) for i, c in enumerate(inits)):
        return (
            f"the init containers aren't only {FETCHER}'s fetch at a commit sha, then [weights]' {EXTRA_FETCHER}<name>"
        )
    return None


def _extra_into(init: dict) -> str | None:
    """A [weights.<name>] init container's folder (EXTRA_MOUNT/<name>), from its name; None for any other name."""
    name = str(init.get("name"))
    if name.startswith(EXTRA_FETCHER) and config.TABLE_NAME.fullmatch(name.removeprefix(EXTRA_FETCHER)):
        return f"{EXTRA_MOUNT}/{name.removeprefix(EXTRA_FETCHER)}"
    return None


def _fetch_ok(init: dict, i: int) -> bool:
    """One ConfigMap mode fetch (pure): the first may be FETCHER's into WEIGHTS_MOUNT, any a [weights.<name>]'s into
    its folder; each at a commit sha with its fixed head (options before `--`)."""
    into = WEIGHTS_MOUNT if i == 0 and init.get("name") == FETCHER else _extra_into(init)
    cmd = [*(init.get("command") or []), "", "", "", ""]  # padded: a short command fails the comparisons below
    return bool(
        into
        and cmd[:3] == [*FETCH_COMMAND, "--revision"]
        and re.fullmatch(r"[0-9a-f]{40}", str(cmd[3]))
        and cmd[4:7] == ["--local-dir", into, "--"]
    )


def _llm_problem(apps: list, dep: str, source: str = WEIGHTS_MOUNT, most: int = 1) -> str | None:
    """Ruling 35's LLM application, as llm_application renders it (pure): one application, its own keys only, the
    mode's weights path (`source`), engine_kwargs on LLM_KWARGS with sizing.UTILIZATION, scaling as cfg_scaling with
    the group's `most` over pipeline_parallel_size's workers a replica (2 to PP_MAX where set; scales_as_rendered), and
    LLM_ENV exactly. None when it is."""
    a = apps[0] if len(apps) == 1 and isinstance(apps[0], dict) else {}
    configs = (a.get("args") or {}).get("llm_configs") if isinstance(a.get("args"), dict) else None
    args = a.get("args")
    if (
        set(a) != {"name", "route_prefix", "import_path", "args"}
        or not isinstance(args, dict)
        or set(args) != {"llm_configs", "ingress_deployment_config"}
        or not (isinstance(configs, list) and len(configs) == 1 and isinstance(configs[0], dict))
    ):
        return "isn't one application with one llm_configs entry, as gpubox renders it"
    if (a["name"], a["route_prefix"]) != (LLM_APP, "/"):
        return f"isn't application {LLM_APP} at /"
    c = configs[0]
    if set(c) != LLM_CONFIG_KEYS:
        return "llm_configs[0] sets other keys than gpubox renders (accelerator_type, say) or lacks one"
    if c["model_loading_config"] != {"model_id": dep, "model_source": source}:
        return f"model_loading_config isn't {dep} from {source}"
    kw = c["engine_kwargs"] if isinstance(c["engine_kwargs"], dict) else {"": None}
    if bad := sorted(set(kw) - LLM_KWARGS):
        return f"engine_kwargs sets {', '.join(map(shown, bad))}, off gpubox's allowlist"
    if kw.get("performance_mode") not in {None, *PERFORMANCE_MODE.values()}:
        return "engine_kwargs.performance_mode isn't one gpubox.toml's goal sets"
    if kw.get("gpu_memory_utilization") != sizing.UTILIZATION:
        return f"engine_kwargs.gpu_memory_utilization isn't {sizing.UTILIZATION}"
    if kw.get("otlp_traces_endpoint", LLM_TRACES) != LLM_TRACES:
        return f"engine_kwargs.otlp_traces_endpoint isn't the CloudWatch add-on's agent, {LLM_TRACES}"
    pp = kw.get("pipeline_parallel_size", 1)
    if "pipeline_parallel_size" in kw and not (type(pp) is int and 2 <= pp <= PP_MAX and most % pp == 0):
        return f"engine_kwargs.pipeline_parallel_size isn't 2 to {PP_MAX} workers a replica of the worker group's"
    dc = c["deployment_config"] if isinstance(c["deployment_config"], dict) else {}
    scale = dc.get("autoscaling_config") if isinstance(dc.get("autoscaling_config"), dict) else {}
    if set(dc) != {"autoscaling_config"} or not scales_as_rendered(scale, most // int(pp or 1)):
        return "deployment_config isn't gpubox's scaling ([scale] in range, to the worker group's maxReplicas)"
    if not any(args["ingress_deployment_config"] == ingress_config(scale, r) for r in config.INGRESS_PER_COPY):
        return "ingress_deployment_config isn't gpubox's, from the LLM's scaling and an [eks] ingress_per_copy"
    if c["runtime_env"] != {"env_vars": LLM_ENV}:
        return f"runtime_env isn't exactly env_vars {LLM_ENV}"
    return None


def _jobs_problem(apps: list, dep: str, most: int, s3: tuple[str, str]) -> str | None:
    """An SGLang deployment's one Serve application, as jobs_application renders it (pure): Engine's scaling as
    cfg_scaling's (scales_as_rendered), and the app's env exactly jobs_env's, in its runtime_env: the controller
    imports the app on the head, so only what that carries reaches a replica (spike trap 3). None when it is."""
    a = apps[0] if len(apps) == 1 and isinstance(apps[0], dict) else {}
    deps = a.get("deployments") if isinstance(a.get("deployments"), list) else []
    scale = next((d.get("autoscaling_config") for d in deps if isinstance(d, dict) and d.get("name") == "Engine"), None)
    if not scales_as_rendered(scale, most):
        return "isn't one application whose Engine scales as gpubox renders it ([scale] in range, to maxReplicas)"
    env = (a.get("runtime_env") or {}).get("env_vars") if isinstance(a.get("runtime_env"), dict) else None
    env = env if isinstance(env, dict) else {}
    out, digest = env.get("GPUBOX_SGLANG_OUTPUT"), env.get(stamp.ENV)
    if out not in {"video", "image"} or not isinstance(digest, str):
        return f"has no runtime_env env_vars with its output and {stamp.ENV}: the replicas read their env there"
    if env != jobs_env(dep, {"bucket": s3[0], "region": s3[1]}, out, digest):
        return "runtime_env isn't exactly gpubox's: the bucket, the deployment's own jobs/ prefix and the adapter's URL"
    if a != jobs_application(dep, env, scale):  # pyrefly: ignore[bad-argument-type]  scales_as_rendered held it
        return "isn't gpubox's Ops and Engine deployments exactly (Engine one job a replica, one replica a worker)"
    return None


FETCH_PROBLEM = f"the init container isn't {FETCHER}'s fetch at a commit sha"


@dataclass(frozen=True)
class LintPolicy:
    """What the plan pins the manifests to. `priority_class`: [eks] priority_class_name, on both templates (else on a
    `gpubox_cluster` its class per role: priority_of). `where`: the bucket and region of the plan's cluster (s3_where),
    which S3 mode's copies read. `pooled` (default `gpubox_cluster`): the pods sit on gpubox's own pools
    (_gpu_problem). `top`: the one Ray object, a deploy's RayService or a training run's RayJob (with its code
    ConfigMap)."""

    dep: str
    namespace: str
    priority_class: str | None = None
    where: tuple[str, str] | None = None
    gpubox_cluster: bool = False
    pooled: bool | None = None
    top: str = "RayService"


@dataclass(frozen=True)
class ManifestLinter:
    """Refuses the first manifest that isn't gpubox's own shape (any key outside SHAPES, at any level), or whose pinned
    values differ: ruling 21's privacy (nothing exposed), ruling 22 (only S3 mode's own ServiceAccount, with no token),
    no token anywhere, the lock's Ray version and images, the policy's priority class, and in S3 mode (a
    ServiceAccount among them) the copies from the policy's bucket in its region. The cause names the object and the
    field."""

    policy: LintPolicy
    manifests: list

    @cached_property
    def kinds(self) -> list[str]:
        return [str(m.get("kind")) if isinstance(m, dict) else type(m).__name__ for m in self.manifests]

    @cached_property
    def pinned(self) -> dict[str, str]:
        """Each lock image to its key."""
        return _engines()

    @property
    def s3(self) -> tuple[str, str] | None:
        """S3 mode's bucket and region (ruling 36), when a ServiceAccount is among the manifests."""
        return self.policy.where if "ServiceAccount" in self.kinds else None

    @property
    def code(self) -> bool:
        """Whether the manifests hold the code ConfigMap, which a Ray app has and an LLM (ruling 35) never does."""
        return "ConfigMap" in self.kinds

    @property
    def pooled(self) -> bool:
        p = self.policy
        return p.gpubox_cluster if p.pooled is None else p.pooled

    def lint(self) -> None:
        p, kinds, top = self.policy, self.kinds, self.policy.top
        names = {
            "ServiceAccount": rayservice_name(p.dep),
            "ConfigMap": code_name(p.dep),
            "RayService": rayservice_name(p.dep),
            "RayJob": "gpubox-<id>-<hash8>",
            "Service": rayservice_name(p.dep),
            "StatefulSet": rayservice_name(p.dep),
        }
        at = [KINDS.index(k) if k in KINDS else -1 for k in kinds]
        for m, kind, i, before in zip(self.manifests, kinds, at, [-1, *at], strict=False):  # first: KINDS' order
            if i <= before or m.get("apiVersion") != API_VERSIONS[kind] or (kind in TOPS and kind != top):
                raise _lint_error(
                    f"{kind} {_named(m)}: gpubox renders exactly a v1 ServiceAccount (S3 mode only), a v1 "
                    f"ConfigMap (none for an LLM), then a ray.io/v1 {top}"
                )
        if "ServiceAccount" in kinds and p.where is None:
            raise _lint_error(
                f"ServiceAccount {rayservice_name(p.dep)}: S3 mode runs only on an EKS cluster whose ARN names "
                "its AWS account and region"
            )
        for m, kind in zip(self.manifests, kinds, strict=True):
            if path := _off_shape(m, SHAPES[kind], ""):  # first: every read below finds the types the shape holds
                raise _lint_error(f"{kind} {_named(m)} sets {path[1:]}, which gpubox never renders")
            meta = m.get("metadata") or {}
            what = f"{kind} {meta.get('name')}"
            named = JOB_NAME.fullmatch(str(meta.get("name"))) if kind == "RayJob" else None
            if (named["dep"] != p.dep) if named else meta.get("name") != names[kind]:
                raise _lint_error(f"{what}: metadata.name isn't {names[kind]}")
            if meta.get("namespace") != p.namespace:
                raise _lint_error(f"{what}: metadata.namespace isn't the plan's {p.namespace}")
            if not _labelled(meta, p.dep):
                raise _lint_error(f"{what}: metadata.labels lack gpubox's labels")
            for path, k, v in _walk(m):
                if any(isinstance(s, str) and SECRET_VALUE.search(s) for s in (k, v)):
                    raise _lint_error(f"{what}: {path[1:]} holds what looks like a token; manifests never hold one")
            if (rule := RULES.get(kind)) is not None:
                rule(self, m, what)
        if top not in kinds or (top == "RayJob" and "ConfigMap" not in kinds):
            raise _lint_error(f"the manifests lack the {top}{' or its code ConfigMap' if top == 'RayJob' else ''}")
        if top == "RayJob":  # the name hashes the code the RayJob runs: the ConfigMap's own bundle
            bundles_of = [
                (m.get("metadata") or {}).get("annotations", {}).get("gpubox/bundle") for m in self.manifests[-2:]
            ]
            if bundles_of[0] != bundles_of[1]:
                raise _lint_error("RayJob: metadata.annotations.gpubox/bundle isn't its code ConfigMap's bundle")

    def service_account(self, m: dict, what: str) -> None:
        if m.get("automountServiceAccountToken") is not False:
            raise _lint_error(f"{what}: automountServiceAccountToken isn't false")

    def service(self, m: dict, what: str) -> None:
        if m.get("spec") != sglang_service_spec(self.policy.dep):
            raise _lint_error(f"{what}: spec isn't the headless Service of the deployment's pods, port {DIST_PORT}")

    def statefulset(self, m: dict, what: str) -> None:
        if not self.code:
            raise _lint_error(f"{what}: an SGLang StatefulSet runs gpubox's adapter from its code ConfigMap")
        self._statefulset(m, what)
        if ("Service" in self.kinds) != (replicas_of(m) > 1):
            raise _lint_error(f"{what}: above one pod, and only then, its headless Service comes with it")

    def _cluster(
        self, cluster: dict, what: str, *, job: bool = False, field: str = "rayClusterConfig", jobs: bool = False
    ) -> str:
        """The head's and the workers' pinned values (a RayService's rayClusterConfig, or a RayJob's rayClusterSpec, the
        `job`'s): ManifestLinter.rayservice's rules for both; the lock key their one image is of. `jobs`: an SGLang
        deployment on Ray Serve's (_sglang_pod's rules too; its sglang container's image isn't the Ray one)."""
        p = self.policy
        groups = [("headGroupSpec", cluster.get("headGroupSpec") or {})]
        groups += [(f"workerGroupSpecs[{i}]", g) for i, g in enumerate(cluster.get("workerGroupSpecs") or [])]
        used: set[str] = set()  # the lock entries the pods' images are
        for where, group in groups:
            template = group.get("template") or {}
            pod, at = template.get("spec") or {}, f"{what}: {where}.template"
            if pod.get("automountServiceAccountToken") is not False:
                raise _lint_error(f"{at}.spec.automountServiceAccountToken isn't false")
            if not _labelled(template.get("metadata") or {}, p.dep):
                raise _lint_error(f"{at}.metadata.labels lack gpubox's labels")
            notes = (template.get("metadata") or {}).get("annotations") or {}
            for key in (DO_NOT_DISRUPT[0], TRACING[0]):  # TRACING's "true": never another namespace's Instrumentation
                if notes.get(key, "true") != "true":
                    raise _lint_error(f'{at}.metadata.annotations.{key} isn\'t "true"')
            want = priority_of(p.priority_class, "head" if where == "headGroupSpec" else "worker", p.gpubox_cluster)
            if pod.get("priorityClassName") != want:
                raise _lint_error(f"{at}.spec.priorityClassName isn't [eks] priority_class_name's ({want})")
            if pod.get("affinity", HEALTH_AFFINITY) != HEALTH_AFFINITY:  # M4c ruling 43
                raise _lint_error(f"{at}.spec.affinity isn't absent or HyperPod's node-health affinity")
            copies = self.s3 is not None and (where != "headGroupSpec" or bool(pod.get("initContainers")) or jobs)
            if pod.get("serviceAccountName") != (rayservice_name(p.dep) if copies else None):
                raise _lint_error(
                    f"{at}.spec.serviceAccountName: only S3 mode's worker, a head that copies the vendored deps, "
                    f"and an SGLang deployment's head, run as {rayservice_name(p.dep)}, and no pod as any other"
                )
            for v in pod.get("volumes") or []:
                if "configMap" in v and v["configMap"].get("name") != code_name(p.dep):
                    raise _lint_error(f"{at}: volume {v.get('name')} mounts a ConfigMap other than {code_name(p.dep)}")
                if "medium" in (v.get("emptyDir") or {}) and not jobs:  # an SGLang worker's /dev/shm alone
                    raise _lint_error(f"{at}: volume {v.get('name')} sets emptyDir.medium, which gpubox never renders")
                if "projected" in v and (where != "headGroupSpec" or v != _token_volume()):  # ruling 28
                    raise _lint_error(f"{at}: volume {v.get('name')} projects what only the head's {TOKEN_VOLUME} does")
            for c in [*(pod.get("containers") or []), *(pod.get("initContainers") or [])]:
                if any(m.get("name") == TOKEN_VOLUME for m in c.get("volumeMounts") or []):
                    raise _lint_error(
                        f"{at}: container {c.get('name')} mounts {TOKEN_VOLUME}; only the autoscaler does"
                    )
                if c.get("image") not in self.pinned:
                    raise _lint_error(f"{at}: container {c.get('name')}'s image isn't one the engines lock pins")
                if not (jobs and c.get("name") == "sglang" and where != "headGroupSpec"):  # _sglang_pod's image
                    used.add(self.pinned[c["image"]])
                if (c.get("securityContext") or {}).get("allowPrivilegeEscalation") is not False:
                    raise _lint_error(f"{at}: container {c.get('name')}'s allowPrivilegeEscalation isn't false")
                for e in c.get("env") or []:
                    if e.get("name") not in FETCH_ENV and SECRET_ENV.search(str(e.get("name"))):
                        raise _lint_error(
                            f"{at}: container {c.get('name')} sets {e.get('name')}, which looks like a "
                            "secret; pods never get a token"
                        )
            gpu_pod = any(
                accelerator(r := c.get("resources") or {}) in (r.get("limits") or {})
                for c in pod.get("containers") or []
            )
            want = list((s3_env(self.s3[1]) if self.s3 else FETCH_ENV).items()) + (
                [] if gpu_pod else list(NO_GPU_ENV.items())
            )
            for c in pod.get("initContainers") or []:
                if [(e.get("name"), e.get("value")) for e in c.get("env") or []] != want:
                    raise _lint_error(
                        f"{at}: init container {c.get('name')}'s env isn't exactly the "
                        f"{'S3 copy' if self.s3 else 'fetch'}'s{'' if gpu_pod else ' and NO_GPU_ENV'}"
                    )
            if problem := _pinned_values(
                where, group, pod, self.s3, p.dep, self.pooled, job, jobs
            ):  # review M8: what a tampered plan could still change
                raise _lint_error(f"{at}: {problem}")
            if jobs and (problem := self._sglang_pod(pod, where == "headGroupSpec")):
                raise _lint_error(f"{at}: {problem}")
            if notes.get(PLACEMENT) != (None if where == "headGroupSpec" else placement(group)):  # ruling 39
                raise _lint_error(f"{at}.metadata.annotations.{PLACEMENT} isn't the worker group's placement hash")
        # Ruling 34: one Ray on every node: every pod image from one lock entry, and rayVersion that entry's version
        if len(used) != 1:
            raise _lint_error(f"{what}: the pods run images of more than one lock entry ({', '.join(sorted(used))})")
        key = used.pop()
        if cluster.get("rayVersion") != (version := images.engine(key).version):
            raise _lint_error(f"{what}: spec.{field}.rayVersion isn't the lock's {version}")
        return key

    def _sglang_pod(self, pod: dict, head: bool) -> str | None:
        """An SGLang deployment on Ray Serve's pods (research 2026-11-13), on a pod _pinned_values already held: every
        container and init container in the hardened shape exactly; on the worker the sglang container beside the Ray
        one (the lock's SGLang image running gpubox's adapter on JOBS_PORT at 127.0.0.1: Ray owns RAY_POD_PORTS
        there, and sglang serve dies on a port it holds), the one weights copy on the Ray image, and the volumes the
        StatefulSet's pod has beside the Ray ones."""
        for c in [*(pod.get("containers") or []), *(pod.get("initContainers") or [])]:
            if c.get("securityContext") != _hardened():
                return f"container {c.get('name')}'s securityContext isn't gpubox's hardened one"
        if head:
            return None
        ray, c = pod["containers"]
        env = {e.get("name"): e.get("value") for e in c.get("env") or []}
        if (ray.get("name"), c.get("name")) != ("ray-worker", "sglang") or (
            self.pinned.get(str(c.get("image"))) != SGLANG_KEY
            or c.get("command") != SGLANG_COMMAND
            or {"readinessProbe", "lifecycle"} & set(c)
        ):
            return (
                "the second container isn't the sglang container on the lock's SGLang image, running gpubox's adapter"
            )
        port = str(env.get("GPUBOX_SGLANG_PORT"))
        if port in {str(n) for n in RAY_POD_PORTS} or port != str(JOBS_PORT):
            return (
                f"the adapter's GPUBOX_SGLANG_PORT is {shown(port)}, not {JOBS_PORT}: Ray owns "
                f"{' and '.join(map(str, RAY_POD_PORTS))} in the pod, and sglang serve dies on a port it holds"
            )
        if env.get("GPUBOX_SGLANG_BIND") != "127.0.0.1":
            return "the adapter's GPUBOX_SGLANG_BIND isn't 127.0.0.1: only the Ray container beside it calls it"
        inits = pod.get("initContainers") or []
        if len(inits) != 1 or self.pinned.get(str(inits[0].get("image"))) != SGLANG_COPIER:
            return f"the pod's one init container isn't the weights copy on the lock's {SGLANG_COPIER}"
        vols = [(v.get("name"), v.get("emptyDir")) for v in pod.get("volumes") or []]
        if vols != [("code", None), ("ray-tmp", {}), ("model", {}), ("tmp", {}), ("dshm", {"medium": "Memory"})]:
            return "spec.volumes aren't the code ConfigMap, ray-tmp, the weights, /tmp and /dev/shm in memory"
        return None

    def rayjob(self, job: dict, what: str) -> None:
        """A training run's RayJob, as rayjob renders it (spec 2026-11-06 B): JOB_FIXED's fields exactly, a deadline in
        [train] max_runtime's range, its submitter beside the head (gpubox's labels, no token, the head's placement, one
        hardened container on the pods' image, KubeRay's own command), _cluster's rules for the head and the workers,
        and its name and spec hash those of its spec."""
        p = self.policy
        spec = job.get("spec") or {}
        if bad := next((k for k, v in JOB_FIXED.items() if spec.get(k) != v), None):
            raise _lint_error(f"{what}: spec.{bad} isn't {JOB_FIXED[bad]}")
        deadline = spec.get("activeDeadlineSeconds")
        if type(deadline) is not int or not config.TRAIN_RUNTIME_MIN_S <= deadline <= config.TRAIN_RUNTIME_MAX_S:
            raise _lint_error(f"{what}: spec.activeDeadlineSeconds isn't [train] max_runtime (1m to 10h)")
        cluster = spec.get("rayClusterSpec") or {}
        head = ((cluster.get("headGroupSpec") or {}).get("template") or {}).get("spec") or {}
        sub = spec.get("submitterPodTemplate") or {}
        pod, want = (
            sub.get("spec") or {},
            {
                "restartPolicy": "Never",
                "automountServiceAccountToken": False,
                **{k: head[k] for k in ("nodeSelector", "tolerations", "priorityClassName") if k in head},
            },
        )
        c = (pod.get("containers") or [{}])[0]
        if (
            not _labelled(sub.get("metadata") or {}, p.dep)
            or {k: v for k, v in pod.items() if k != "containers"} != want
            or len(pod.get("containers") or []) != 1
            or c.get("name") != SUBMITTER
            or c.get("image") not in self.pinned
            or c.get("securityContext") != _hardened()
            or "volumeMounts" in c
            or c.get("env") != [{"name": n, "value": v} for n, v in NO_GPU_ENV.items()]
        ):
            raise _lint_error(f"{what}: spec.submitterPodTemplate isn't the submitter gpubox renders beside the head")
        key = self._cluster(
            cluster,
            what,
            job=True,
            field="rayClusterSpec",
        )
        if self.pinned[c["image"]] != key:
            raise _lint_error(f"{what}: the submitter's image isn't the pods' ({key})")
        name = job["metadata"]["name"]
        if name != ids.model_name(
            p.dep, {**unnamed(spec), "bundle": (job["metadata"].get("annotations") or {}).get("gpubox/bundle")}
        ) or (job["metadata"].get("annotations") or {}).get("gpubox/spec-sha256") != ids.content_hash(spec):
            raise _lint_error(f"{what}: its name or gpubox/spec-sha256 isn't its spec's hash")
        for g in [cluster["headGroupSpec"], *cluster["workerGroupSpecs"]]:  # _cluster held their shapes
            env = {e.get("name"): e.get("value") for e in g["template"]["spec"]["containers"][0].get("env") or []}
            if env.get("GPUBOX_BUCKET") != (self.s3[0] if self.s3 else None) or env.get(OUTPUT_ENV) != (
                run_output(p.dep, name) if self.s3 else None
            ):
                raise _lint_error(
                    f"{what}: the Ray containers' GPUBOX_BUCKET and {OUTPUT_ENV} aren't the plan's bucket "
                    f"and {run_output(p.dep, name)}"
                )

    def _statefulset(self, d: dict, what: str) -> None:
        """SGLang's StatefulSet (EKS step 1), on a manifest already in SHAPES, as sglang_statefulset renders it: its
        nodes x copies replicas (NODES 1-4, COPIES; 0 when stopped), Parallel and OnDelete, named by its own headless Service and
        selected by the deployment's label, its spec hash that of the running spec; the pod with no
        token, S3 mode's ServiceAccount alone, the worker's priority class and GPU placement (_gpu_problem); one hardened
        sglang container on the lock's SGLang image, running the adapter with its /ping probe; the one weights init
        container on the lock's SGLANG_COPIER image, as the Ray worker's (_s3_problem, _fetch_ok), its env exactly the
        copy's or the fetch's; and the four volumes: the code ConfigMap, the weights, /tmp and /dev/shm in memory."""
        p = self.policy
        spec, nodes, copies = d.get("spec") or {}, nodes_of(d), nodes_of(d, COPIES)
        fixed = {
            "serviceName": rayservice_name(p.dep),
            "podManagementPolicy": "Parallel",
            "updateStrategy": {"type": "OnDelete"},
        }
        if (
            not 1 <= nodes <= config.EKS_NODES_MAX
            or not 1 <= copies <= config.EKS_MAX_REPLICAS
            or spec.get("replicas") not in {0, nodes * copies}
            or any(spec.get(k) != v for k, v in fixed.items())
        ):
            raise _lint_error(
                f"{what}: spec isn't its 1-{config.EKS_NODES_MAX} nodes x 1-{config.EKS_MAX_REPLICAS} copies "
                "(0 when stopped), Parallel and OnDelete"
            )
        if spec.get("selector") != {"matchLabels": {"gpubox/deployment": p.dep}}:
            raise _lint_error(f"{what}: spec.selector isn't the deployment's gpubox/deployment label alone")
        if (d["metadata"].get("annotations") or {}).get("gpubox/spec-sha256") != ids.content_hash(
            {**spec, "replicas": nodes * copies}
        ):
            raise _lint_error(f"{what}: metadata.annotations.gpubox/spec-sha256 isn't its spec's hash")
        template = spec.get("template") or {}
        pod, at = template.get("spec") or {}, f"{what}: spec.template"
        meta = template.get("metadata") or {}
        if not _labelled(meta, p.dep) or (meta.get("annotations") or {}) != dict([DO_NOT_DISRUPT]):
            raise _lint_error(f"{at}.metadata isn't gpubox's labels and do-not-disrupt")
        if pod.get("automountServiceAccountToken") is not False:
            raise _lint_error(f"{at}.spec.automountServiceAccountToken isn't false")
        if pod.get("serviceAccountName") != (rayservice_name(p.dep) if self.s3 else None):
            raise _lint_error(f"{at}.spec.serviceAccountName: only S3 mode's pod runs as {rayservice_name(p.dep)}")
        if pod.get("priorityClassName") != (want := priority_of(p.priority_class, "worker", p.gpubox_cluster)):
            raise _lint_error(f"{at}.spec.priorityClassName isn't [eks] priority_class_name's ({want})")
        containers, inits = pod.get("containers") or [], pod.get("initContainers") or []
        c = containers[0] if len(containers) == 1 else {}
        if (
            self.pinned.get(str(c.get("image"))) != SGLANG_KEY
            or c.get("command") != SGLANG_COMMAND
            or (c.get("readinessProbe") != SGLANG_PROBE)
        ):
            raise _lint_error(
                f"{at}: the pod isn't one sglang container on the lock's SGLang image, running gpubox's adapter with its "
                "/ping readiness probe"
            )
        if len(inits) != 1 or self.pinned.get(str(inits[0].get("image"))) != SGLANG_COPIER:
            raise _lint_error(
                f"{at}: the pod's one init container isn't the weights copy on the lock's {SGLANG_COPIER}"
            )
        for x, lock in ((c, nodes > 1), (inits[0], False)):
            if x.get("securityContext") != _hardened(lock):
                raise _lint_error(f"{at}: container {x.get('name')}'s securityContext isn't gpubox's hardened one")
            for e in x.get("env") or []:
                if e.get("name") not in FETCH_ENV and SECRET_ENV.search(str(e.get("name"))):
                    raise _lint_error(
                        f"{at}: container {x.get('name')} sets {e.get('name')}, which looks like a secret"
                    )
        want_env = list((s3_env(self.s3[1]) if self.s3 else FETCH_ENV).items())
        if [(e.get("name"), e.get("value")) for e in inits[0].get("env") or []] != want_env:
            raise _lint_error(f"{at}: the init container's env isn't exactly the {'S3 copy' if self.s3 else 'fetch'}'s")
        volume = "model" if self.s3 else "weights"
        vols = [{k: v for k, v in x.items() if k != "configMap"} for x in pod.get("volumes") or []]
        maps = [x["configMap"].get("name") for x in pod.get("volumes") or [] if "configMap" in x]
        expected = [{"name": "code"}, {"name": volume, "emptyDir": {}}, {"name": "tmp", "emptyDir": {}}]
        if vols != [*expected, {"name": "dshm", "emptyDir": {"medium": "Memory"}}] or maps != [code_name(p.dep)]:
            raise _lint_error(
                f"{at}.spec.volumes aren't the code ConfigMap {code_name(p.dep)}, the weights, /tmp and /dev/shm"
            )
        if problem := _gpu_problem(False, pod, self.pooled):
            raise _lint_error(f"{at}: {problem}")
        if problem := (
            _s3_problem(False, inits, self.s3[0], p.dep)
            if self.s3
            else None
            if _fetch_ok(inits[0], 0)
            else FETCH_PROBLEM
        ):
            raise _lint_error(f"{at}: {problem}")

    def rayservice(self, rs: dict, what: str) -> None:
        """The RayService's pinned values, on a manifest already in SHAPES. `pinned`: each lock image to its key. `code`:
        the manifests hold the code ConfigMap, which a Ray app has and an LLM (ruling 35) never does. `s3`: S3 mode's
        bucket and region (ruling 36): the worker, and a head that copies the deps, run as gpubox-<id>, no other pod
        does, and the copies' env is exactly s3_env's."""
        p = self.policy
        spec = rs.get("spec") or {}
        if spec.get("upgradeStrategy") != {"type": "NewCluster"}:
            raise _lint_error(f"{what}: spec.upgradeStrategy isn't exactly {{type: NewCluster}}")
        cluster = spec.get("rayClusterConfig") or {}
        if cluster.get("enableInTreeAutoscaling") is not True or cluster.get("autoscalerOptions") != _autoscaler():
            raise _lint_error(
                f"{what}: spec.rayClusterConfig's autoscaler isn't gpubox's (enableInTreeAutoscaling true, "
                "autoscalerOptions exactly as rendered)"
            )
        gcs = (cluster.get("gcsFaultToleranceOptions") or {"redisAddress": None})["redisAddress"]
        if "gcsFaultToleranceOptions" in cluster and not (isinstance(gcs, str) and GCS_ADDRESS.fullmatch(gcs)):
            raise _lint_error(
                f"{what}: spec.rayClusterConfig.gcsFaultToleranceOptions.redisAddress isn't a gpubox "
                "cluster's ElastiCache cache (rediss://<name>.cache.amazonaws.com:<port>)"
            )
        try:
            parsed = yaml.safe_load(spec.get("serveConfigV2") or "")
        except (yaml.YAMLError, RecursionError):
            parsed = None
        apps = parsed.get("applications") if isinstance(parsed, dict) else None
        jobs = isinstance(apps, list) and any(isinstance(a, dict) and a.get("import_path") == JOBS_IMPORT for a in apps)
        key = self._cluster(cluster, what, jobs=jobs)
        if (rs["metadata"].get("annotations") or {}).get(CLUSTER) != ids.content_hash(cluster):  # ruling 31
            raise _lint_error(f"{what}: metadata.annotations.{CLUSTER} isn't the hash of spec.rayClusterConfig")
        text = spec.get("serveConfigV2") or ""
        try:
            doc, installs = yaml.safe_load(text), runtime_env_installs(text)
        except (yaml.YAMLError, ValueError, RecursionError):
            doc, installs = None, []
        if not isinstance(doc, dict) or not isinstance(doc.get("applications"), list):
            raise _lint_error(f"{what}: spec.serveConfigV2 isn't a Serve config")
        if installs:
            raise _lint_error(f"{what}: spec.serveConfigV2 sets runtime_env {', '.join(installs[:5])}; only env_vars")
        if problem := _serve_env_problem(doc, everywhere=False):
            raise _lint_error(f"{what}: spec.serveConfigV2's {problem}")
        llm = any(isinstance(a, dict) and a.get("import_path") == LLM_IMPORT for a in doc["applications"])
        if llm != (key == LLM_KEY) or llm == self.code:
            raise _lint_error(
                f"{what}: an LLM (ruling 35) runs on {LLM_KEY} with no code ConfigMap, and a Ray app on its "
                "Ray image with one"
            )
        most = RayServiceView(rs).max_workers  # _pinned_values held it to a whole number in range
        if llm and (
            problem := _llm_problem(doc["applications"], p.dep, S3_WEIGHTS if self.s3 else WEIGHTS_MOUNT, most)
        ):
            raise _lint_error(f"{what}: spec.serveConfigV2's LLM application {problem}")
        # S3 mode and ray-cpu: _cluster held them (the head's ServiceAccount, the weights copy's image)
        if jobs and (problem := _jobs_problem(doc["applications"], p.dep, most, self.s3 or ("", ""))):
            raise _lint_error(f"{what}: spec.serveConfigV2's SGLang application {problem}")
        deps = (
            []
            if jobs
            else [
                d
                for a in doc["applications"]
                if isinstance(a, dict) and isinstance(a.get("deployments"), list)
                for d in a["deployments"]
            ]
        )
        tops = [
            c.get("max_replicas")
            if isinstance(d, dict) and isinstance(c := d.get("autoscaling_config"), dict)
            else None
            for d in deps
        ]
        each = summed(tops, most)
        for d, top in zip(deps, tops, strict=True):
            own = top if each and isinstance(top, int) else most
            if (
                not isinstance(d, dict)
                or "num_replicas" in d
                or not scales_as_rendered(d.get("autoscaling_config"), own)
                or (own > 1 and d.get("max_replicas_per_node") != 1)
            ):
                named = shown(str(d.get("name") if isinstance(d, dict) else d))
                raise _lint_error(
                    f"{what}: spec.serveConfigV2's deployment {named} doesn't scale as gpubox renders "
                    "it (its autoscaling_config to the worker group's maxReplicas, or every deployment's "
                    "own max_replicas adding up to it, max_replicas_per_node 1 past one, and no "
                    "num_replicas)"
                )
        warm = (scaled := autoscaling_configs(doc)) and all(
            type(n := c.get("min_replicas")) is int and n >= 1 for c in scaled
        )
        if spec.get("excludeHeadPodFromServeSvc") is not (True if warm else None):
            raise _lint_error(
                f"{what}: spec.excludeHeadPodFromServeSvc isn't true exactly when every scaled deployment "
                "keeps a replica (min 1 or more), and absent otherwise"
            )


# The checks of one kind beyond the shape, the name, the namespace, the labels and no token (lint's own)
RULES = {
    "ServiceAccount": ManifestLinter.service_account,
    "RayService": ManifestLinter.rayservice,
    "Service": ManifestLinter.service,
    "StatefulSet": ManifestLinter.statefulset,
    "RayJob": ManifestLinter.rayjob,
}

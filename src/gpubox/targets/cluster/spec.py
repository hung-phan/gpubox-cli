"""A gpubox-made private EKS Auto Mode cluster, HyperPod groups optional, the pure half
(docs/plans/2026-10-27-m4d-hyperpod-create.md, docs/plans/2026-10-27-m4e-cluster-create.md): its names, its template
and the checks on it, its kubeconfig, the post-renderer's image pins and the chart pins. Moved from M4c's test frame
(tests/harness/hyperpod_frame.py), whose real runs measured every value here (docs/spikes/hp/results.md)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox import capped, efa, ids, state
from gpubox.card.rows import TargetCost
from gpubox.config import LOG_RETENTION_DAYS, LOG_RETENTION_DEFAULT, TargetName
from gpubox.errors import GpuboxError, UsageError

if TYPE_CHECKING:
    from gpubox.instances import Instance
    from gpubox.ledger import Resource

TOOLS = ("session-manager-plugin", "aws", "helm", "git", "kubectl")  # what create and tunnel run (ruling 58)
HYPERPOD_ONLY_TOOLS = ("git",)  # only --hyperpod clones the HyperPod chart (M4e ruling 64)
TOOL_LINKS = {
    "session-manager-plugin": "https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html",
    "aws": "https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html",
    "helm": "https://helm.sh/docs/intro/install/",
    "git": "https://git-scm.com/downloads",
    "kubectl": "https://kubernetes.io/docs/tasks/tools/",
}
SPEC_KEYS = {"v", "name", "region", "gpu", "hyperpod", "task_governance"}  # cluster.json v2 (M4e ruling 62)
SPEC_OPTIONAL = {
    "vpc",
    "zones",
    "zones_why",
    "capacity_reservations",
    "log_retention_days",
    "mig",
}  # zones_why: why the plan took fewer than AZS zones, only then; mig: --mig's; --vpc: None (gpubox's own VPC), or
# {"id", "subnets"}; zones: the plan's pick; capacity_reservations: --capacity-reservation's IDs, only when given;
# log_retention_days: --log-retention-days, only when not the default
AZS = 3  # ec2.Vpc's default maxAzs: the stack's VPC takes the first three usable zones, a NAT gateway in each
MIN_FREE_IPS = 32  # a --vpc subnet's floor: the control plane's ENIs, the nodes and their pods' VPC IPs (shortcut: not sized to the deploy)
# Only with --hyperpod (M4e "no networking add-ons on a plain Auto Mode cluster"): Auto Mode runs these itself on its
# own nodes; the HyperPod nodes need them. Created, not waited on.
ADDONS = ("vpc-cni", "kube-proxy", "coredns", "eks-pod-identity-agent")
POOL_TAINT = "gpubox/pool"  # every gpubox pool node carries it, so an add-on's pod has to tolerate it to land there
VPC_CNI_MIN = (1, 18, 3)  # HyperPod's floor ([A1])
# Test-only, undocumented: the cluster tier's add-on ladder (make test-cluster-hyperpod) creates a --hyperpod cluster
# with none of ADDONS, then adds them one at a time itself. The product default stays all four.
ADDONS_SWITCH = "GPUBOX_TEST_HYPERPOD_ADDONS"


# EKS's network-policy controller writes the PolicyEndpoints every node's agent enforces. vpc-cni's add-on writes
# `enable-network-policy-controller: "false"` unless asked, and Auto Mode nodes then fail pod sandboxes in a namespace
# with a NetworkPolicy ("failed to setup network policy", hyperpod tries 3 and 11; no PolicyEndpoints were made)
NETWORK_POLICY = {"enableNetworkPolicy": "true"}
NETWORK_POLICY_CONFIGMAP = {
    "apiVersion": "v1",
    "kind": "ConfigMap",
    "metadata": {"name": "amazon-vpc-cni", "namespace": "kube-system"},
    "data": {"enable-network-policy-controller": "true"},
}


# Measured 2026-11-18 on a gpubox cluster: both CoreDNS replicas sat on the one Auto Mode system node, because the
# add-on's default pod tolerates `CriticalAddonsOnly` only and every gpubox pool node is tainted `gpubox/pool`. Cluster
# DNS was then a single node's job, and its own anti-affinity (preferred) could not move it. So the pod tolerates the
# CPU pool as well (not the GPU pool: a deployment's GPU nodes go away on a stop), and spreads by hostname, which
# `ScheduleAnyway` keeps from making DNS unschedulable on a one-node cluster. The add-on's own PodDisruptionBudget
# (maxUnavailable 1) is left as it is, so one voluntary eviction at a time.
COREDNS = {
    "tolerations": [
        {"key": "CriticalAddonsOnly", "operator": "Exists"},
        {"key": "node-role.kubernetes.io/control-plane", "effect": "NoSchedule"},
        {"key": POOL_TAINT, "operator": "Equal", "value": "cpu", "effect": "NoSchedule"},
    ],
    "topologySpreadConstraints": [
        {
            "maxSkew": 1,
            "topologyKey": "kubernetes.io/hostname",
            "whenUnsatisfiable": "ScheduleAnyway",
            "labelSelector": {"matchLabels": {"k8s-app": "kube-dns"}},
        }
    ],
}
# The same mistake as CoreDNS above, in a place where it cost GPU health rather than DNS. The node monitoring agent
# reads GPU health from DCGM as a client of an `nv-hostengine`, which the add-on runs in a second DaemonSet,
# `dcgm-server`, reached over a host port. That DaemonSet's whole toleration list in the released v1.7.7 chart is one
# entry, `nvidia.com/gpu` -- and a gpubox GPU node also carries `gpubox/pool=gpu`, so the pod cannot land there at all.
# Measured on a live gpubox cluster 2026-11-19: add-on v1.7.7-eksbuild.1 with no configuration values, node group
# tainted both ways, the agent reporting `DCGMError`. Every XID error travels driver -> nv-hostengine -> policy channel
# -> agent -> node condition, so with no host engine the agent sees no GPU fault at all: a dead GPU keeps its pods and
# serves errors for as long as the job runs, and nothing repairs it either, because `DCGMError` has no repair action on
# a managed node group. A long training or video run is where that bites.
# Tolerating everything, like the device plugins in `efa.py` and for the same reason -- a new pool taint must not
# silently switch GPU health off again. The chart's own affinity is what confines the pod: NVIDIA instance types only,
# and never `compute-type` fargate, auto or hybrid, so this cannot put a second host engine on an Auto Mode node, which
# carries the agent and its own engine in its AMI. A nodeSelector here would be narrower than the chart and would
# silence GPU health on a GPU node that isn't gpubox's.
NODE_MONITORING = {"dcgmAgent": {"tolerations": [{"operator": "Exists"}]}}
ADDON_VALUES = {"vpc-cni": NETWORK_POLICY, "coredns": COREDNS, "eks-node-monitoring-agent": NODE_MONITORING}


def addon_request(cluster: str, name: str) -> dict:
    """CreateAddon's request for one of gpubox's add-ons (pure): vpc-cni with network policies on, CoreDNS spread over
    the nodes a gpubox cluster has, the node monitoring agent's DCGM server allowed onto gpubox's own tainted GPU
    nodes. Any other add-on takes its own defaults."""
    values = ADDON_VALUES.get(name)
    extra = {"configurationValues": json.dumps(values)} if values else {}
    return {"clusterName": cluster, "addonName": name, **extra}


def hyperpod_addons() -> tuple[str, ...]:
    """The EKS add-ons a --hyperpod create makes: ADDONS, or none under the ladder's test switch."""
    return () if os.environ.get(ADDONS_SWITCH) == "none" else ADDONS


TASK_GOVERNANCE = "amazon-sagemaker-hyperpod-taskgovernance"  # AWS's EKS add-on (human Q1, 2026-10-25)
# AWS's HyperPod observability add-on (human 2026-10-27), with --hyperpod: metrics to the stack's Prometheus workspace,
# logs to CloudWatch, by Pod Identity on this ServiceAccount (DescribeAddonConfiguration's podIdentityConfiguration)
OBSERVABILITY = "amazon-sagemaker-hyperpod-observability"
OBSERVABILITY_SA = "hyperpod-observability-operator-otel-collector"


def observability_addon(cluster: str, out: dict) -> dict:
    """CreateAddon's request for the observability add-on (pure), from the stack's outputs: its schema's one required
    key, ampWorkspace; the metric levels at their defaults, and no amgWorkspace, since a Grafana workspace's URL is
    internet-reachable (nothing public)."""
    amp = {"arn": out["AmpWorkspaceArn"], "prometheusEndpoint": out["AmpEndpoint"]}
    return {
        "clusterName": cluster,
        "addonName": OBSERVABILITY,
        "configurationValues": json.dumps({"ampWorkspace": amp}),
        "podIdentityAssociations": [{"serviceAccount": OBSERVABILITY_SA, "roleArn": out["ObservabilityRoleArn"]}],
    }


# AWS's CloudWatch add-on on every gpubox cluster (human 2026-10-27, the maintainer's production setup): Container Insights metrics
# and Fluent Bit's container logs, by the stack's Pod Identity association (CloudWatchPodIdentity). Pinned one below
# the default for EKS 1.37, v8.0.1-eksbuild.1, because its dcgm-exporter 4.9.0 exits on any NVSwitch GPU node: it
# builds an NvLink collector, DCGM refuses to watch NvLink fields, and the pod crash-loops, so the node reports no GPU
# metric at all. Measured on one p4d.24xlarge, 2026-11-26: v8.0.1 Error with 3 restarts, v8.0.0 and v7.0.1 Running and
# serving on 9400. The two v8 configuration schemas are identical, so this pin changes the image and nothing else.
# Move back to the default once AWS ships an exporter that survives there.
CLOUDWATCH, CLOUDWATCH_VERSION = "amazon-cloudwatch-observability", "v8.0.0-eksbuild.1"
CLOUDWATCH_VALUES = Path(__file__).resolve().parent / "cloudwatch.yaml"
CW_LOG_KINDS = ("application", "dataplane", "performance", "host")  # the stack's Logs* groups


def cloudwatch_addon(cluster: str, hyperpod: bool = False) -> dict:
    """CreateAddon's request for the CloudWatch add-on (pure but for the asset's read): pinned, OVERWRITE, and
    cloudwatch.yaml as its configurationValues JSON. With HyperPod, the GPU exporter goes, because that add-on runs
    its own: read on a live HyperPod cluster 2026-11-26, `hyperpod-observability` holds `hyp-obs-dcgm-exporter`, so
    two exporters would contend for one GPU's profiling counters. The Neuron exporter stays. That namespace holds no
    Neuron exporter of any kind, and its DCGM one exists at desired 0 even with no GPU node, so the absence is real
    and not created on demand: turning CloudWatch's off would leave a Trainium instance group unmonitored."""
    import yaml

    values = yaml.safe_load(CLOUDWATCH_VALUES.read_text(encoding="utf-8"))
    if hyperpod:
        values |= {"dcgmExporter": {"enabled": False}}
    return {
        "clusterName": cluster,
        "addonName": CLOUDWATCH,
        "addonVersion": CLOUDWATCH_VERSION,
        "resolveConflicts": "OVERWRITE",
        "configurationValues": json.dumps(values),
    }


# StartDiscovery makes it (Application Signals API reference); the plan's read-only check that discovery is on
APP_SIGNALS_ROLE = "AWSServiceRoleForCloudWatchApplicationSignals"


def cw_log_groups(eks: str) -> list[str]:
    """The CloudWatch add-on's log groups for the EKS cluster `eks` (pure)."""
    return [f"/aws/containerinsights/{eks}/{k}" for k in CW_LOG_KINDS]


def stack_parameter(stack: dict, key: str) -> str | None:
    """A described stack's parameter value, or None when it has none (pure)."""
    return next((p["ParameterValue"] for p in stack.get("Parameters") or [] if p["ParameterKey"] == key), None)


INSTANCE_LABEL = "node.kubernetes.io/instance-type"  # HyperPod sets it to the ml. name (Facts H4)
FAMILY_LABEL, CATEGORY_LABEL = "eks.amazonaws.com/instance-family", "eks.amazonaws.com/instance-category"
GPU_RESOURCE = "nvidia.com/gpu"
GPU_PLUGIN_S = 600  # the device plugin's registration after a GPU node is Ready
# The AZ IDs whose subnets an EKS cluster can't use, every region's (EKS user guide, "Subnet requirements for clusters",
# https://docs.aws.amazon.com/eks/latest/userguide/network-reqs.html, read 2026-10-29)
EKS_UNSUPPORTED_ZONES = frozenset({"use1-az3", "usw1-az2", "cac1-az3"})
# The HyperPod chart at the pinned commit (the sagemaker-hyperpod-cli repo, v3.12.0)
HP_CHART = ("https://github.com/aws/sagemaker-hyperpod-cli", "v3.12.0", "c550d824859948a02076c33ec2a402f77c96ec59")
HP_CHART_DIR = "helm_chart/HyperPodHelmChart"
KUBERAY = ("https://ray-project.github.io/kuberay-helm/", "1.7.0")  # the chart repo and version M4c ran
KUBERAY_SHA256 = "1a2a8087da487f9ff5c82f1a2bb227b2aff0acfd8d9a9249514db3daf61d0334"  # its .tgz, pulled 2026-10-27
# The two images the charts at these pins name off ECR, by their index digests (read 2026-10-27): the post-renderer
# pins each to its digest, pulled from its own registry over the NAT, so a moved tag can't change what the cluster runs
OPERATOR, DEVICE_PLUGIN = "quay.io/kuberay/operator:v1.7.0", "nvcr.io/nvidia/k8s-device-plugin:v0.16.1"
NFD = "registry.k8s.io/nfd/node-feature-discovery:v0.19.0"  # --mig: the GPU Operator v26.7.0 chart's NFD
IMAGE_DIGESTS = {
    "nvcr.io/nvidia/k8s-device-plugin:v0.16.1": "sha256:89612c7851300ddeed218b9df0dcb33bbb8495282aa17c554038e52387ce7f1e",
    NFD: "sha256:2fa1c99ad09bdf2c8ad97706a4ad2fd548c84d5ecd70ba32a6152c667b96c4d2",  # its index, read 2026-11-09
    "quay.io/kuberay/operator:v1.7.0": "sha256:4a779237ef1c5262a63840ccf42d0d67f0b74e911158fbcaee4478fb1560bce6",
}
LIFECYCLE_KEY, LIFECYCLE_SCRIPT = "hp/on_create.sh", b"#!/bin/bash\nexit 0\n"  # HyperPod's required OnCreate script
# Its values: Neuron, EFA and MPI off (M4c ruling 46), and everything else gpubox doesn't use off too (training and
# inference operators, deep health checks, job restart, and never the Ray Endpoint Operator). Kept on: the NVIDIA device
# plugin, the health monitoring agent and patching, HyperPod's own. The keys are the chart's Chart.yaml conditions.
HP_VALUES = {
    "cert-manager": {"enabled": False},
    "trainingOperators": {"enabled": False},
    "inferenceOperators": {"enabled": False},
    "mlflow": {"enabled": False},
    "storage": {"enabled": False},
    "neuron-device-plugin": {"devicePlugin": {"enabled": False}},
    "aws-efa-k8s-device-plugin": {"devicePlugin": {"enabled": False}},
    "nvidia-device-plugin": {"devicePlugin": {"enabled": True}},
    "mpi-operator": {"enabled": False},
    "health-monitoring-agent": {"enabled": True},
    "deep-health-check": {"enabled": False},
    "job-auto-restart": {"enabled": False},
    "hyperpod-patching": {"enabled": True},
    "gpu-operator": {"enabled": False},
    "hyperpod-ray-endpoint-operator": {"enabled": False},
    "cluster-role-and-bindings": {"enabled": False},
    "namespaced-role-and-bindings": {"enabled": False},
    "team-role-and-bindings": {"enabled": False},
}
# --mig (AWS's GPU partitioning setup page): the chart's GPU Operator (mixed MIG strategy; its MIG manager cuts each GPU
# as the group's nvidia.com/mig.config label says) in place of the device plugin; the parts gpubox uses none of (and
# that pull from nvcr.io, not AWS's ECR mirror) off: confidential computing and the sandbox device plugins
HP_MIG_VALUES = {
    **HP_VALUES,
    "nvidia-device-plugin": {"devicePlugin": {"enabled": False}},
    "gpu-operator": {
        "enabled": True,
        "gpu-operator": {
            k: {"enabled": False} for k in ("ccManager", "sandboxDevicePlugin", "kataSandboxDevicePlugin")
        },
    },
}
MIG_LABEL = "nvidia.com/mig.config"
HP_MIG_CONFIGS = "charts/gpu-operator/config/default-mig-config.yaml"  # the configs the label may name, in HP_CHART_DIR
MIG_CONFIG = re.compile(r"all-(?P<one>[1-7]g\.[0-9]{1,3}gb)|mixed(?P<mix>(-[1-7]-[1-7]g\.[0-9]{1,3}gb)+)")
IMAGE = re.compile(r"""^(?P<lead>[ \t]*(?:-[ \t]+)?image:[ \t]*)(?P<q>["']?)(?P<ref>[^"'\s]+)(?P=q)[ \t]*$""", re.M)


# an ECR image (AWS's own, in the charts): kept as named
ECR = re.compile(r"\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/")


def names(dep: str) -> dict[str, str]:
    """Every name a gpubox-made cluster's resources take (ruling 51, pure)."""
    n = f"gpubox-{dep}"
    return {"stack": n, "eks": n, "hyperpod": n, "bucket": f"sagemaker-{n}", "node_role": f"{n}-node"}


def kubeconfig(
    *, arn: str, host: str, port: int, ca: str, profile: str | None, region: str, env: dict[str, str] | None = None
) -> dict:
    """The cluster's kubeconfig (pure): one entry named by the EKS ARN (so gpubox's pin and S3 mode read the account
    and region from it), at the SSM forward on 127.0.0.1 with the endpoint's own name for TLS, its token from `aws eks
    get-token` under `profile` (and `env`, e.g. the test AWS files)."""
    name = arn.rsplit("/", 1)[1]
    exec_env = [{"name": "AWS_PROFILE", "value": profile}] if profile else []  # none: the default chain
    exec_env += [{"name": k, "value": v} for k, v in (env or {}).items()]
    return {
        "apiVersion": "v1",
        "kind": "Config",
        "clusters": [
            {
                "name": arn,
                "cluster": {
                    "server": f"https://127.0.0.1:{port}",
                    "tls-server-name": host,
                    "certificate-authority-data": ca,
                },
            }
        ],
        "users": [
            {
                "name": arn,
                "user": {
                    "exec": {
                        "apiVersion": "client.authentication.k8s.io/v1beta1",
                        "command": "aws",
                        "interactiveMode": "Never",
                        "args": ["eks", "get-token", "--cluster-name", name, "--region", region, "--output", "json"],
                        "env": exec_env,
                    }
                },
            }
        ],
        "contexts": [{"name": arn, "context": {"cluster": arn, "user": arn}}],
        "current-context": arn,
    }


def _write_private(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    tmp.replace(path)


def _entries(path: Path) -> dict:
    import yaml

    doc = yaml.safe_load(capped.read_small(path)) if path.exists() else None
    return doc if isinstance(doc, dict) else {"apiVersion": "v1", "kind": "Config"}


def _without(doc: dict, names: set[str]) -> dict:
    for k in ("clusters", "users", "contexts"):
        doc[k] = [e for e in doc.get(k) or [] if e.get("name") not in names]
    doc.pop("current-context", None)  # gpubox's file never picks the person's kubectl context
    return doc


def add_entry(path: Path, entry: dict) -> None:
    """`entry` (kubeconfig()'s one-entry config) into gpubox's kubeconfig at `path`, replacing one of its name, 0600."""
    import yaml

    if path.parent == state.root():
        state.ensure_root()
    # audit 2026-11-17: unlocked, two cluster commands read the same file and the later write loses the other's entry
    with state.dir_lock(path.parent):
        doc = _without(_entries(path), {c["name"] for c in entry["contexts"]})
        for k in ("clusters", "users", "contexts"):
            doc[k] += entry[k]
        _write_private(path, yaml.safe_dump(doc, sort_keys=False))


def drop_entry(path: Path, arn: str) -> None:
    """The entry named `arn` out of gpubox's kubeconfig; nothing when there is no file."""
    import yaml

    if path.exists():
        with state.dir_lock(path.parent):  # as add_entry: a down's rewrite must not drop another command's entry
            _write_private(path, yaml.safe_dump(_without(_entries(path), {arn}), sort_keys=False))


def pin_images(rendered: str) -> str:
    """`helm template` output with each image off ECR pinned to its IMAGE_DIGESTS digest (pure; the Helm
    post-renderer). An image gpubox hasn't pinned is refused (`pinned`): the charts changed. --mig's ClusterPolicy is
    left as it is: its `image` fields are names the GPU Operator joins to `repository`, AWS's ECR mirror (_policy_off_ecr)."""
    docs = re.split(r"(?m)^(?=---)", rendered)
    return "".join(
        _policy_on_ecr(d)
        if CLUSTER_POLICY.search(d)
        else IMAGE.sub(lambda m: m[0] if ECR.match(m["ref"]) else f"{m['lead']}{m['q']}{pinned(m['ref'])}{m['q']}", d)
        for d in docs
    )


SANDBOX_PARTS = ("sandboxDevicePlugin", "kataSandboxDevicePlugin")
CLUSTER_POLICY = re.compile(r"(?m)^kind:[ \t]*ClusterPolicy[ \t]*$")


def _policy_on_ecr(doc: str) -> str:
    """The GPU Operator's ClusterPolicy, unchanged, once every component it runs (not `enabled: false`) pulls from an
    ECR `repository` (pure); else refused as an unpinned image is."""
    import yaml

    spec = (yaml.safe_load(doc) or {}).get("spec") or {}
    # the chart writes `enabled` only when true, and the sandbox plugins run only with sandboxWorkloads on (the
    # 2026-11-09 HyperPod run refused an off sandboxDevicePlugin)
    sandbox = (spec.get("sandboxWorkloads") or {}).get("enabled") is True
    for name, part in spec.items():
        if name in SANDBOX_PARTS and not sandbox:
            continue
        if (
            isinstance(part, dict)
            and "image" in part
            and part.get("enabled") is not False
            and not ECR.match(f"{part.get('repository') or ''}/")
        ):
            raise GpuboxError(
                "preflight",
                "hyperpod-step-failed",
                f"the GPU Operator's {name} pulls from {part.get('repository')}, not AWS's ECR mirror",
                "report this: the pinned charts render an image they didn't before",
            )
    return doc


def usable_zones(zones: dict[str, str], offered: dict[str, set[str]], types: tuple[str, ...]) -> list[str]:
    """The zones EKS can use that offer every one of `types`, by name (pure)."""
    return [
        z
        for z in sorted(zones)
        if zones[z] not in EKS_UNSUPPORTED_ZONES and all(t in offered.get(z, set()) for t in types)
    ]


def zones_why(picked: list[str], usable: list[str], free_ips: int | None, region: str) -> str:
    """Why the plan took fewer than AZS zones (pure), or "" when it took them all: too few zones offer the types, else
    too few Elastic IPs are free for a NAT gateway in each."""
    if len(picked) >= AZS:
        return ""
    if len(usable) < AZS:
        return f"only {len(usable)} zones in {region} can run this cluster's instance types"
    return f"Elastic IPs are short in {region}"


def cluster_zones(
    zones: dict[str, str],
    offered: dict[str, set[str]],
    types: tuple[str, ...],
    free_ips: int | None = None,
    reserved: list[str] | None = None,
) -> list[str]:
    """The zones gpubox's own VPC takes (pure): the region's zones by name, but those EKS can't use and those without
    one of `types`, the first AZS of them, the capacity reservations' zones (`reserved`) always among them. `zones`:
    {name: ID} of the available zones; `offered`: the types each zone offers. Fewer than two is a no-zone refusal that
    suggests --vpc. `free_ips`: the Elastic IPs the region's quota has left, one per zone's NAT: with fewer than AZS
    left, as many zones as fit, never under two (the plan's quota check then says how to raise it)."""
    reserved = reserved or []
    usable = usable_zones(zones, offered, types)
    if len(usable) < 2:
        raise GpuboxError(
            "capacity",
            "no-zone",
            f"the region has {len(usable)} zone(s) EKS can use that offer {', '.join(types)}: a cluster needs two",
            "pick other --hyperpod types, or give --vpc with private subnets in two zones that offer them",
        )
    cap = AZS if free_ips is None else min(AZS, max(2, free_ips))
    picked = sorted([*(z for z in usable if z in reserved), *(z for z in usable if z not in reserved)][:cap])
    if bad := sorted(set(reserved) - set(picked)):
        raise GpuboxError(
            "capacity",
            "no-zone",
            f"the capacity reservation's zone {', '.join(bad)} can't be one of the "
            f"cluster's {cap} zones (EKS can't use it, it offers no {', '.join(types)}, or the "
            "reservations span more zones than fit)",
            "use a reservation in another zone, or give --vpc with a private subnet in its zone",
        )
    return picked


def gpu_ec2_types() -> set[str]:
    """The EC2 names of the catalog's GPU types (`g6.xlarge` for ml.g6.xlarge)."""
    from gpubox import instances

    return {k.removeprefix("ml.") for k, row in instances.load().items() if row.gpu is not None}


def pool_rows() -> dict[str, Instance]:
    """The catalog's GPU rows the GPU pools can launch, by EC2 name: every one (all NVIDIA, as the pools' requirement)."""
    from gpubox import instances

    return {name: row for k, row in instances.load().items() if row.gpu is not None and (name := k.removeprefix("ml."))}


# Spike try 1: CreateCluster accepts an Auto Mode orchestrator, so --hyperpod stays
def hp_group(text: str) -> tuple[str, int]:
    """`--hyperpod`'s TYPE[:COUNT] (pure but for the catalog read): a catalog type, CPU or GPU, 1 or more of it (no cap:
    the account's quotas bound it, human 2026-11-13).
    Refused with a UsageError naming the flag. The plan refuses a type AWS gives no HyperPod rate in the region (_rate)."""
    from gpubox import instances

    itype, _, count = text.rpartition(":") if ":" in text else (text, "", "1")
    if instances.load().get(itype) is None:
        raise UsageError(f"--hyperpod {text}: {itype} isn't in gpubox's instance catalog")
    if not count.isdigit() or int(count) < 1:
        raise UsageError(f"--hyperpod {text}: COUNT must be a whole number, 1 or more")
    return itype, int(count)


def mig_profiles(config: str) -> list[tuple[str, int]]:
    """--mig's config as (profile, slices of it per GPU) (pure; HyperPod's chart's names: all-<profile> is one
    profile, its count the chart's; mixed-<n>-<profile>-... names each); [] for a name of neither form."""
    if (m := MIG_CONFIG.fullmatch(config)) is None:
        return []
    if m["one"]:
        return [(f"mig-{m['one']}", 1)]
    return [(f"mig-{p}", int(n)) for n, p in re.findall(r"-([1-7])-([1-7]g\.[0-9]{1,3}gb)", m["mix"])]


def check_mig(config: str, types: list[str]) -> None:
    """--mig (pure but for the catalog): a config whose profiles every GPU type of `types` has and whose slices fit
    one GPU; a UsageError naming the flag otherwise. Whether HyperPod's chart has the name is the create's check."""
    from gpubox import instances

    gpus, wants = [t for t in types if instances.load()[t].gpu], mig_profiles(config)
    if not gpus or not wants:
        raise UsageError(
            f"--mig {config}: a MIG config of HyperPod's chart (all-<profile> or mixed-<n>-<profile>-..., "
            "like all-3g.20gb) for a --hyperpod GPU group"
        )
    for t in gpus:
        known = (instances.partitions_of(t, eks=True) or ((0, 0), {}))[1]
        if bad := [p for p, _ in wants if p not in known]:
            raise UsageError(
                f"--mig {config}: {t}'s GPU has no {bad[0]} slice; it has {', '.join(known) or 'none (no MIG)'}"
            )
        instances.partition_layout(t, [(p, n * instances.gpu_count(t)) for p, n in wants])


def group_name(itype: str) -> str:
    """A HyperPod group's name: its type with dots as dashes (`ml-g5-xlarge`, M4e ruling 59)."""
    return itype.replace(".", "-")


def doc_of(
    name: str,
    region: str,
    gpu: bool,
    hyperpod: list[tuple[str, int]],
    task_governance: bool,
    vpc: dict | None = None,
    zones: list[str] | None = None,
    capacity_reservations: list[str] | None = None,
    log_retention_days: int = LOG_RETENTION_DEFAULT,
    mig: str = "",
    zones_why: str = "",
) -> dict:
    """cluster.json v2 (M4e ruling 62, pure): the person's inputs, the region refused where AWS offers no EKS
    (aws.check_region; EKS Auto Mode is in every region EKS is, AWS's EKS FAQ). `gpu`: the GPU pools on (no --no-gpu). `vpc`: --vpc's
    {"id", "subnets"} (subnets None until the plan picks them), or None for gpubox's own VPC. `zones`: the plan's
    (None until it picks them), one per --vpc subnet. `capacity_reservations`: --capacity-reservation's IDs, for the
    GPU pools; the key only when given. `log_retention_days`: the Container Insights groups' retention (synth's
    context), the key only when not the default. `mig`: --mig's config for every HyperPod GPU group (check_mig), the
    key only when given. `zones_why`: the plan's reason for fewer than AZS zones, the key only when given."""
    from gpubox.targets.sagemaker.aws import check_region

    check_region(region, "eks")
    if task_governance and not hyperpod:
        raise UsageError("--task-governance works only with --hyperpod: it governs HyperPod instance groups")
    if mig and not hyperpod:
        raise UsageError(
            "--mig works only with --hyperpod: it cuts the GPUs of HyperPod GPU groups (EKS Auto Mode can't run MIG)"
        )
    if mig:
        check_mig(mig, [t for t, _ in hyperpod])
    if len({t for t, _ in hyperpod}) < len(hyperpod):
        raise UsageError("--hyperpod: give each type once (TYPE:COUNT holds its count)")
    subnets = (vpc or {}).get("subnets")
    if vpc and (
        not VPC_ID.fullmatch(vpc["id"])
        or any(not SUBNET_ID.fullmatch(s) for s in subnets or [])
        or (subnets is not None and not 2 <= len(set(subnets)) == len(subnets))
    ):
        raise UsageError(
            "--vpc vpc-<id> and --subnets subnet-<a>,subnet-<b>[,...]: two or more different subnets of that VPC"
        )
    crs = capacity_reservations or []
    if bad := [c for c in crs if not CR_ID.fullmatch(c)]:
        raise UsageError(f"--capacity-reservation {bad[0]}: a reservation ID is cr- and 17 hex digits")
    if crs and not gpu:
        raise UsageError("--capacity-reservation works only with the GPU pools, which launch into it: drop --no-gpu")
    if len(set(crs)) < len(crs):
        raise UsageError("--capacity-reservation: give each reservation once")
    if log_retention_days not in LOG_RETENTION_DAYS:
        raise UsageError(
            f"--log-retention-days {log_retention_days}: CloudWatch keeps logs one of "
            f"{', '.join(map(str, LOG_RETENTION_DAYS))} days"
        )
    return {
        "v": 2,
        "name": name,
        "region": region,
        "gpu": gpu,
        "hyperpod": [list(g) for g in hyperpod],
        "task_governance": task_governance,
        "vpc": vpc,
        "zones": zones,
        **({"zones_why": zones_why} if zones_why else {}),
        **({"capacity_reservations": list(crs)} if crs else {}),
        **({"log_retention_days": log_retention_days} if log_retention_days != LOG_RETENTION_DEFAULT else {}),
        **({"mig": mig} if mig else {}),
    }


VPC_ID, SUBNET_ID = re.compile(r"vpc-[0-9a-f]{8,17}"), re.compile(r"subnet-[0-9a-f]{8,17}")
CR_ID = re.compile(r"cr-[0-9a-f]{17}")
NODECLASS = "gpubox-gpu"  # the GPU pools' NodeClass with capacity reservations: Auto Mode's default plus them


def reservation_facts(ids: list[str], described: list[dict], region: str, zones: list[str] | None = None) -> list[dict]:
    """--capacity-reservation's plan check (pure): each reservation from describe_capacity_reservations in the
    cluster's region, as {id, type, zone, total} (no free count: it is in the hashed plan, and a launch into the
    reservation between plan and approval would refuse the apply). Refused (a UsageError naming every problem) when one isn't
    found there, isn't active, isn't Linux/UNIX, isn't a g or p GPU type, is in a zone EKS can't use, or (`zones`: a
    resumed cluster's) isn't in one of the cluster's zones."""
    by_id = {r["CapacityReservationId"]: r for r in described}
    problems, out = [], []
    for i in ids:
        if (r := by_id.get(i)) is None:
            problems.append(f"{i} isn't a capacity reservation of this account in {region}")
            continue
        itype, zone = r["InstanceType"], r["AvailabilityZone"]
        problems += [
            f"{i} {why}"
            for why in (
                *([f"is {r['State']}, not active"] if r["State"] != "active" else []),
                *([f"is for {r['InstancePlatform']}, not Linux/UNIX"] if r["InstancePlatform"] != "Linux/UNIX" else []),
                *([f"is for {itype}, not a g or p GPU type"] if itype[0] not in "gp" else []),
                *(
                    [f"is in {zone}, a zone EKS can't use"]
                    if r.get("AvailabilityZoneId") in EKS_UNSUPPORTED_ZONES
                    else []
                ),
                *(
                    [f"is in {zone}, not one of the cluster's zones {', '.join(zones)}"]
                    if zones and zone not in zones
                    else []
                ),
            )
        ]
        out.append({"id": i, "type": itype, "zone": zone, "total": r["TotalInstanceCount"]})
    if problems:
        raise UsageError("--capacity-reservation: " + "; ".join(problems))
    return out


def card_reservations(facts: list[dict]) -> str:
    """The card's capacity reservation line (pure)."""
    held = ", ".join(f"{f['id']} ({f['total']} x {f['type']} in {f['zone']})" for f in facts)
    return (
        f"capacity reservations {held}: the GPU pools launch into them first (capacity type reserved), then "
        "on-demand (and spot on the mixed pool); you already pay for a reservation whether or not a node uses it, "
        "and its nodes add Auto Mode's fee; with a reservation named, Auto Mode no longer uses open reservations "
        "on its own for any NodeClass in this cluster"
    )


def vpc_card(vpc: dict) -> str:
    """The --vpc card line (pure): where gpubox builds, and what it never touches."""
    return (
        f"in your VPC {vpc['id']} (subnets {', '.join(vpc['subnets'] or [])}): gpubox adds only its EKS cluster, "
        "security groups, SSM instance, GCS cache, roles and pools, and never changes or deletes your VPC, subnets, NAT "
        "gateways or routes; their NAT carries the egress; the EKS API is public (IAM-authenticated) and private, "
        "and gpubox reaches it through an SSM tunnel on 127.0.0.1"
    )


def vpc_subnets(
    vpc: dict,
    attrs: dict[str, bool],
    subnets: list[dict],
    tables: list[dict],
    zone_ids: dict[str, str],
    offered: dict[str, set[str]],
    types: tuple[str, ...],
    reserved: list[str] | None = None,
) -> dict[str, str]:
    """--vpc's preflight (pure): the subnets the cluster uses, {subnet: its zone}, read from describe_subnets and
    describe_route_tables of the VPC. Each is private (no public IP on launch; its route table, else the VPC's main
    one, sends 0.0.0.0/0 to a NAT gateway), has MIN_FREE_IPS free, and sits in a zone EKS can use that offers every
    one of `types` (the HyperPod groups take them all); together they span two zones or more. --subnets names them;
    else the first that pass in each zone, by zone (the capacity reservations' zones, `reserved`, first), at most AZS
    (as gpubox's own VPC); each `reserved` zone must have one of them. `attrs`: the VPC's
    enableDnsSupport and enableDnsHostnames, which the EKS API's private endpoint needs. A UsageError names every
    problem."""
    main = next((t for t in tables if any(a.get("Main") for a in t.get("Associations") or [])), None)
    table = {a["SubnetId"]: t for t in tables for a in t.get("Associations") or [] if a.get("SubnetId")}
    problems = [f"{vpc['id']}: {k} is off" for k in ("enableDnsSupport", "enableDnsHostnames") if not attrs.get(k)]
    by_id = {s["SubnetId"]: s for s in subnets}
    wanted = vpc.get("subnets")
    problems += [f"{s} isn't a subnet of {vpc['id']}" for s in wanted or [] if s not in by_id]

    def why(s: dict) -> list[str]:
        routes = (table.get(s["SubnetId"]) or main or {}).get("Routes") or []
        out = next((r for r in routes if r.get("DestinationCidrBlock") == "0.0.0.0/0"), {})
        missing = [t for t in types if t not in offered.get(s["AvailabilityZone"], set())]
        return [
            *(["assigns public IPs on launch"] if s.get("MapPublicIpOnLaunch") else []),
            *(
                ["routes 0.0.0.0/0 to an internet gateway (a public subnet)"]
                if str(out.get("GatewayId", "")).startswith("igw-")
                else ["has no default route to a NAT gateway"]
                if not out.get("NatGatewayId")
                else []
            ),
            *(
                [f"has {s['AvailableIpAddressCount']} free IPs, under {MIN_FREE_IPS}"]
                if s.get("AvailableIpAddressCount", 0) < MIN_FREE_IPS
                else []
            ),
            *(["is in a zone EKS can't use"] if zone_ids.get(s["AvailabilityZone"]) in EKS_UNSUPPORTED_ZONES else []),
            *([f"is in a zone that offers no {', '.join(missing)}"] if missing else []),
        ]

    pool = [by_id[s] for s in wanted or [] if s in by_id] or sorted(
        subnets, key=lambda s: (s["AvailabilityZone"], s["SubnetId"])
    )
    good = [s for s in pool if not why(s)]
    if wanted:
        problems += [f"{s['SubnetId']} {', '.join(why(s))}" for s in pool if why(s)]
    first: dict[str, dict] = {}
    for s in good:
        first.setdefault(s["AvailabilityZone"], s)
    reserved = reserved or []
    picked = good if wanted else sorted(first.values(), key=lambda s: s["AvailabilityZone"] not in reserved)[:AZS]
    if not problems and len(first) < 2:
        problems.append(
            f"no private subnets of {vpc['id']} in two zones that offer {', '.join(types)}"
            + "".join(f"; {s['SubnetId']} {', '.join(why(s))}" for s in pool if why(s))
        )
    problems += [
        f"no private subnet picked in {z}, your capacity reservation's zone"
        for z in sorted(set(reserved))
        if z not in {s["AvailabilityZone"] for s in picked}
    ]
    if problems:
        raise UsageError(f"--vpc {vpc['id']}: " + "; ".join(problems))
    return {s["SubnetId"]: s["AvailabilityZone"] for s in picked}


def _next(dep: str) -> Path:
    return state.cluster_spec_path(dep).with_name("cluster.next.json")


def save(dep: str, doc: dict, *, approved: bool = False) -> None:
    """cluster.json (0600), or, once one exists and until the plan is approved, its successor beside it (review item
    7): a declined resume card leaves the spec the cluster runs as it was."""
    path = state.cluster_spec_path(dep)
    if approved or not path.exists():
        state.atomic_write_json(path, doc)
        _next(dep).unlink(missing_ok=True)
    else:
        state.atomic_write_json(_next(dep), doc)


def load(dep: str, command: str | None = None) -> dict:
    """The deployment's cluster.json, refused bad-config when it is missing or isn't doc_of's shape. A `deploy` plan
    reads the successor save left, if any; a `down` takes M4d's v1 file too (its delete is the ledger's)."""
    path = _next(dep) if command == "deploy" and _next(dep).exists() else state.cluster_spec_path(dep)
    try:
        doc = json.loads(capped.read_small(path))
    except (FileNotFoundError, ValueError) as e:
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"{dep}'s cluster.json can't be read: {e}",
            f"gpubox cluster create -d {dep} writes it again",
        ) from e
    if command == "down" and isinstance(doc, dict) and doc.get("v") == 1 and {"name", "region"} <= set(doc):
        # shortcut: no HyperPod groups priced (the down card's rate is a floor), since v1 types may lack a rate now
        return {
            "v": 2,
            "name": doc["name"],
            "region": doc["region"],
            "gpu": False,
            "hyperpod": [],
            "task_governance": False,
            "vpc": None,
        }
    if not isinstance(doc, dict) or doc.get("v") != 2 or not SPEC_KEYS <= set(doc) <= SPEC_KEYS | SPEC_OPTIONAL:
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"{dep}'s cluster.json isn't version 2 of {sorted(SPEC_KEYS)}",
            f"gpubox cluster delete -d {dep}, then gpubox cluster create again",
        )
    # a file from before --vpc or zones; gpu: an older file's {"max": N} or {"types", "max"} is simply on (no cap now)
    return {**doc, "gpu": bool(doc["gpu"]), "vpc": doc.get("vpc"), "zones": doc.get("zones")}


# --- the plan and its card (Task 3) -------------------------------------------------------------------------------

RATES_AS_OF = "2026-10-26"  # read from aws.amazon.com/eks/pricing and /ec2/instance-types/t3
FIXED_RATES = {
    "eks": (0.10, RATES_AS_OF),
    "t3.nano": (0.0052, RATES_AS_OF),
    # shortcut: an estimate (an amd64 C/M/R large, gen 5+, plus the fee); Karpenter picks the type. Record
    # the real one in the run and adjust
    "operator-node": (0.10, RATES_AS_OF),
    # aws.amazon.com/vpc/pricing (NAT: $0.045/h and $0.045/GB processed; a public IPv4 address $0.005/h)
    "nat": (0.045, "2026-10-27"),
    "eip": (0.005, "2026-10-27"),
    # aws.amazon.com/elasticache/pricing (Serverless Valkey, us-east-1: $0.084/GB-hour, $0.0023 per million
    # ECPUs): the GCS cache's reserved floor, 1 GB ($0.084/h) and 1,000 ECPU/s (3.6M/h, $0.0083/h)
    "cache": (0.0923, "2026-10-28"),
    "nat-gb": (0.045, "2026-10-27"),
    "ecpu": (0.0023, "2026-10-28"),
}
# [A8] example 4: the fee is 12% of the On-Demand rate for each of its four types; shortcut: one factor for every
# type, read the per-type fee from the Pricing API (AmazonEKS) if a bill differs
AUTO_MODE_FEE = 0.12
POOL = "gpubox-gpu"  # the on-demand GPU NodePool's name (M4e ruling 59): GPU workers by default
POOL_TYPES = "any g or p type"  # what the card says the pools take
CPU_POOL = "gpubox-cpu"  # the on-demand CPU NodePool: the Ray heads, the KubeRay operator, CPU workers by default
# The spot-and-on-demand pools (human 2026-10-28): only workers of a deployment with [eks] spot = true
CPU_MIXED, GPU_MIXED = "gpubox-cpu-mixed", "gpubox-gpu-mixed"
GPU_POOLS = (POOL, GPU_MIXED)
# Each pool's taint (value cpu or gpu, a mixed pool its kind's): only gpubox's own pods tolerate it, and the pod's
# karpenter.sh/nodepool selector picks which of the kind's two pools
NODEPOOL, CAPACITY = "karpenter.sh/nodepool", "karpenter.sh/capacity-type"
GRACE = "1h"  # a node's terminationGracePeriod, the value the maintainer's production pools use
# The Ray pods' PriorityClasses by role, (name, value): the head above its workers, and neither preempts anything
PRIORITY_CLASSES = {"head": ("gpubox-head", 200000), "worker": ("gpubox-worker", 50000)}
TOTAL_QUOTA = "Total number of instances allowed across SageMaker HyperPod clusters"
STACK_FAILED = frozenset(
    {
        "CREATE_FAILED",
        "ROLLBACK_IN_PROGRESS",
        "ROLLBACK_FAILED",
        "ROLLBACK_COMPLETE",
        "DELETE_IN_PROGRESS",
        "DELETE_FAILED",
    }
)
STACK_DONE = frozenset({"CREATE_COMPLETE", "UPDATE_COMPLETE"})
CLUSTER_FAILED = frozenset({"Failed", "RollingBack", "Deleting"})
CARD_PRIVATE = (
    "no node reachable from outside: nodes in private subnets, out to the internet through one NAT gateway "
    "per AZ (each alone with its Elastic IP in a NAT-only subnet), no public IP on any node, no inbound "
    "rule from outside the VPC; the EKS API is EKS's default, public (IAM-authenticated) and private, and "
    "gpubox reaches it through an SSM tunnel on 127.0.0.1"
)


def card_nat_data(fixed: dict) -> str:
    """The card's NAT data line at a region's fixed_rates."""
    return (
        f"NAT data: ${fixed['nat-gb'][0]}/GB through each NAT gateway (image pulls, Hub downloads); ECR's image "
        "layers come through the free S3 gateway endpoint instead"
    )


def card_cache(fixed: dict) -> str:
    """The card's GCS cache line at a region's fixed_rates."""
    return (
        f"GCS cache (ElastiCache Serverless Valkey, private, TLS) so a Ray head restart keeps serving: "
        f"${fixed['cache'][0]}/h for its reserved floor (1 GB, 1,000 ECPU/s), ${fixed['ecpu'][0]} per million "
        "ECPUs above it (about one per KB read or written), up to 5000 GB and 15,000,000 ECPU/s"
    )


CARD_NAT_DATA = card_nat_data(FIXED_RATES)  # us-east-1's
CARD_POOLS = (
    f"nodes: gpubox's own tainted pools {CPU_POOL} (c/m/r, amd64 and arm64), {POOL}, {CPU_MIXED} and {GPU_MIXED}; Auto Mode's "
    "built-in general-purpose and system pools stay as EKS has them; Ray heads and the KubeRay operator on on-demand, "
    "workers on on-demand, or with [eks] spot = true on spot or on-demand (a spot worker bills up to the on-demand rate)"
)
CARD_CACHE = card_cache(FIXED_RATES)  # us-east-1's
CARD_GPU_POOLS = (
    f"GPU pools {POOL} and {GPU_MIXED} ({POOL_TYPES}): $0 until a GPU worker runs, then each node "
    "launched bills its EC2 rate plus Auto Mode's fee; no cap: your account's EC2 quotas bound them"
)
CARD_SESSION = "runs as your own AWS session ([aws] profile); gpubox's deploy role is not changed"
CARD_FETCH_AUTO = "the nodes pull the KubeRay operator image from quay.io, pinned by digest"
CARD_FETCH = (
    f"the nodes pull the KubeRay operator (quay.io) and NVIDIA device plugin (nvcr.io) images, pinned by "
    f"digest; this machine clones {HP_CHART[0].removeprefix('https://')} at {HP_CHART[2][:7]}"
)
CARD_TIME, CARD_TIME_HYPERPOD = "takes about 20 minutes", "takes about 25 minutes"  # Task 12 sets both from the run
CARD_FEE = "Auto Mode adds 12% to each node's EC2 rate, billed per second while the node runs"
CARD_OBSERVABILITY = (
    "HyperPod observability, no hourly fee: Amazon Managed Prometheus bills per sample ingested, "
    "stored and queried, CloudWatch Logs per GB; no Grafana (its URL is internet-reachable)"
)
CARD_MIG = (
    "MIG {mig} on every HyperPod GPU group (its nvidia.com/mig.config label), no fee: HyperPod's GPU Operator "
    "replaces the device plugin and cuts each GPU at the nodes' start, so pods ask nvidia.com/mig-<profile> "
    "([eks] partition) and no whole GPU is left; a group bills whole, as before"
)
CARD_CLOUDWATCH = (
    "CloudWatch add-on (Container Insights, Fluent Bit logs), no hourly fee: CloudWatch bills its metrics "
    "(per observation or per metric) and Logs per GB ingested and stored (its four log groups kept "
    "{days} days: --log-retention-days)"
)
CARD_APP_SIGNALS = (
    "turns on CloudWatch Application Signals in this account and region, once (StartDiscovery: its "
    "service-linked role and a CloudTrail service channel), so [eks] tracing's services show up; no "
    "fee of its own; gpubox cluster delete never turns it off (it is account-wide)"
)
TRACING_BILLS = (
    "Application Signals bills $1.50 per million requests in and calls out for the first 100 million a "
    "month, $0.75 after; X-Ray $5 per million traces kept (its default keeps 1 request a second and 5% of "
    "the rest; 100,000 a month free)"
)
CARD_TRACING = (
    "[eks] tracing, on by default for apps on this cluster: the CloudWatch add-on injects AWS's "
    f"OpenTelemetry SDK into the Ray pods; {TRACING_BILLS}"
)
CARD_DELETE = {  # each delete step as the down card says it, in ruling 55's order (steps.delete_steps)
    "quotas": "the cluster's task-governance policies and allocations (on a gpubox-made cluster they are yours; AWS "
    "needs them gone first)",
    "cluster": "the HyperPod cluster",
    "bucket": "the lifecycle bucket's objects",
    "stack": "the stack (gpubox's VPC with its NAT gateways, Elastic IPs and S3 endpoint unless you gave --vpc, the "
    "EKS Auto Mode cluster with its nodes, node pools and add-ons, roles, SSM instance, CloudWatch log groups, GCS "
    "cache, with --hyperpod the Prometheus workspace)",
    "logs": "the log groups left after the stack (HyperPod's, any CloudWatch one written again)",
}
CARD_INSIDE = (  # trial 16: what the delete takes without a kubectl call of its own
    "it takes what is inside the cluster with the stack, and runs no kubectl delete: the KubeRay operator (helm release "
    "kuberay-operator in kuberay-system), the PriorityClasses, the node pools and every namespace with everything in "
    "it, a namespace gpubox made for a deploy included (down never deletes one)"
)
CARD_KEEPS = (
    "only what this machine's ledger names with this deployment's tags; keeps the Pod Identity roles you "
    "made, and GuardDuty's agent and endpoint if your account's GuardDuty added them"
)


def groups_of(doc: dict) -> list[tuple[str, str, int]]:
    """The HyperPod groups (name, type, count) of a v2 spec, in its order."""
    return [(group_name(t), t, n) for t, n in doc["hyperpod"]]


def version_at_least(version: str, floor: tuple[int, ...]) -> bool:
    """An add-on version (`v1.19.0-eksbuild.1`) at least `floor` (pure)."""
    return tuple(int(x) for x in re.findall(r"\d+", version.split("-", 1)[0])[:3]) >= floor


def gpu_groups(doc: dict) -> list[tuple[str, int]]:
    """The HyperPod groups (type, count) whose type has GPUs: create waits for each node's GPU to be allocatable."""
    from gpubox import instances

    return [(t, n) for t, n in doc["hyperpod"] if instances.load()[t].gpu is not None]


def _rate(itype: str, region: str) -> dict:
    from gpubox import instances

    if (r := instances.cluster_rate(itype, region)) is not None:
        return r
    if not any(instances.cluster_rate(t, region) for t in instances.load()):
        raise GpuboxError(
            "preflight",
            "hyperpod-not-in-region",
            f"AWS doesn't offer SageMaker HyperPod in {region}: its Price List has no HyperPod rate there",
            "create the cluster without --hyperpod, or in a "
            "region HyperPod is in: https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod.html",
        )
    raise GpuboxError(
        "preflight",
        "bad-config",
        f"AWS's Price List has no HyperPod rate for {itype} in {region}",
        "gpubox cluster create -d <id> with --hyperpod types HyperPod offers there",
    )


def fixed_rates(region: str) -> dict[str, tuple[float, str]]:
    """FIXED_RATES' parts in `region`, (rate, as_of) by key: the shipped us-east-1 ones, else the AWS Price List read
    the plan made (allowlist.ensure_rates), with operator-node's estimate. A part AWS doesn't list there is refused."""
    from gpubox import instances

    if region == instances.HINT_REGION:
        return FIXED_RATES
    got = {k: (v["usd"], v["as_of"]) for k, v in instances.cached(region).get("fixed", {}).items()}
    if missing := [k for k in FIXED_RATES if k not in got and k != "operator-node"]:
        raise GpuboxError(
            "preflight",
            "rates-unknown",
            f"gpubox has no {', '.join(missing)} rate for {region} on this "
            "machine (AWS's Price List lists none, or no plan read it here)",
            "plan again: gpubox cluster create reads the region's rates",
        )
    return got | {"operator-node": FIXED_RATES["operator-node"]}


def rate_lines(doc: dict) -> tuple[list[dict], float]:
    """Every billed part of the cluster with its $/h, and the sum (pure but for the catalog and rate reads). In the
    person's VPC (--vpc) gpubox makes no NAT gateway: theirs carries the traffic."""
    fixed = fixed_rates(doc["region"])
    nats = len(doc.get("zones") or ()) or AZS  # the plan's zones; AZS before it picks them
    why = f", only {nats} zones: {doc['zones_why']}" if doc.get("zones_why") else ""
    lines = [
        {"what": f"HyperPod group {g}: {n} x {t}", "count": n, "usd_per_hour": n * _rate(t, doc["region"])["usd"]}
        for g, t, n in groups_of(doc)
    ]
    lines += [
        {"what": "EKS control plane", "count": 1, "usd_per_hour": fixed["eks"][0]},
        *(
            [
                {
                    "what": f"{nats} NAT gateways (1 per AZ{why}), each with its Elastic IP",
                    "count": nats,
                    "usd_per_hour": nats * (fixed["nat"][0] + fixed["eip"][0]),
                }
            ]
            if not doc.get("vpc")
            else []
        ),
        {"what": "SSM instance t3.nano", "count": 1, "usd_per_hour": fixed["t3.nano"][0]},
        {
            "what": "GCS cache (ElastiCache Serverless Valkey), its reserved floor",
            "count": 1,
            "usd_per_hour": fixed["cache"][0],
        },
        {
            "what": f"an on-demand {CPU_POOL} node for the KubeRay operator (Auto Mode picks it)",
            "count": 1,
            "usd_per_hour": fixed["operator-node"][0],
        },
    ]
    return lines, sum(x["usd_per_hour"] for x in lines)


def price_of(doc: dict) -> dict:
    """The plan's price_per_hour: every part of the cluster, dated by its oldest rate."""

    from gpubox import instances

    dates = [_rate(t, doc["region"])["as_of"] for _, t, _ in groups_of(doc)]
    dates += [d for _, d in fixed_rates(doc["region"]).values()]
    word = "static" if doc["region"] == instances.HINT_REGION else "AWS Price List"
    lines, total = rate_lines(doc)
    return {
        "usd": round(total, 4),
        "source": f"{word} {doc['region']} rates, every part of the cluster",
        "as_of": min(dates),
        # trial 15: the plan's own lines show what makes up the rate (the card lists each part)
        "parts": "; ".join(f"{x['what']} ${usd(x['usd_per_hour'])}" for x in lines),
    }


def usd(x: float) -> str:
    """A rate as the card prints it: at least two decimals, at most four."""
    s = f"{x:.4f}".rstrip("0")
    return s + "0" * (2 - len(s.partition(".")[2]))


def gcs_address(outputs: dict) -> str | None:
    """The GCS cache's address for RayServices, from the cluster stack's outputs (pure): rediss:// (Serverless is TLS
    only); None for a stack from before the cache (M4g)."""
    host, port = outputs.get("CacheAddress"), outputs.get("CachePort")
    return f"rediss://{host}:{port}" if host and port else None


def made_by_gpubox(tags: dict, name: str) -> bool:
    """Whether an EKS cluster is one gpubox cluster create made, by its own tags (pure): the stack's gpubox:app and
    gpubox:deployment, propagated, and its name exactly gpubox-<that deployment>. Any machine's plan reads it."""
    return bool(tags.get("gpubox:app")) and name == f"gpubox-{tags.get('gpubox:deployment')}"


def owned(described_tags: dict, dep: str, app: str) -> bool:
    """Whether a resource of gpubox's name is this deployment's: both tags match (ruling 55)."""
    return described_tags.get("gpubox:deployment") == dep and described_tags.get("gpubox:app") == app


def _action(
    kind: str, name: str, found: dict | None, dep: str, app: str, *, done: frozenset, failed: frozenset, status_key: str
) -> str:
    """`none` for our healthy resource, `create` for a missing one or one still being made (the apply waits on it);
    another's is not-owned and a failed one cluster-failed."""
    if found is None:
        return "create"
    if not owned(found.get("Tags") or {}, dep, app):
        raise GpuboxError(
            "preflight",
            "not-owned",
            f"a {kind} named {name} exists without this deployment's tags",
            "it isn't gpubox's to use: delete or rename it, or create with another --name",
        )
    status = found.get(status_key)
    if status in failed:
        raise GpuboxError(
            "preflight",
            "cluster-failed",
            f"the {kind} {name} is {status}; gpubox cluster delete -d {dep} clears it",
            f"gpubox cluster delete -d {dep}, then gpubox cluster create again",
        )
    return "none" if status in done else "create"


def check_identity(header: dict | None, account: str, region: str) -> None:
    """A cluster lives in the account and region its ledger header records (review item 1; SageMaker's
    LedgerView.check_identity): once the header exists, a plan, apply or tunnel from another is refused, so no create goes
    to the wrong account and no delete marks the right account's resources gone (pure)."""
    if header is None or (header.get("account"), header.get("region")) == (account, region):
        return
    raise GpuboxError(
        "preflight",
        "identity-mismatch",
        "the account in your profile (or its region) isn't the account this HyperPod cluster lives in",
        "run `gpubox config set aws.profile <profile>` (and aws.region) "
        "to switch back to the account it lives in, then run the command again",
    )


def groups_live(cluster: dict) -> list[tuple[str, str, int]]:
    """The live cluster's groups, as DescribeCluster's InstanceGroups give them (pure)."""
    return [
        (g["InstanceGroupName"], g["InstanceType"], int(g.get("TargetCount", g.get("CurrentCount", 0))))
        for g in cluster.get("InstanceGroups") or []
    ]


def resumed(
    saved: dict,
    *,
    no_gpu: bool,
    hyperpod: list[tuple[str, int]],
    task_governance: bool | None,
    region: str | None,
    capacity_reservations: list[str] | None = None,
    log_retention_days: int | None = None,
    mig: str = "",
) -> dict:
    """A resumed create's spec (review item 2): the saved cluster.json, with only the flags given explicitly over it;
    `--hyperpod` given replaces the saved groups (so a resume can add groups to a cluster made without them). The GPU
    pools follow --no-gpu as a create's do: on without it, so a resume turns them on for a cluster made with it.
    `--capacity-reservation`, `--log-retention-days` and `--mig` given replace the saved ones."""
    return {
        **saved,
        "gpu": not no_gpu,
        **({"mig": mig} if mig else {}),
        **({"log_retention_days": log_retention_days} if log_retention_days is not None else {}),
        **({"capacity_reservations": list(capacity_reservations)} if capacity_reservations else {}),
        **({"hyperpod": [list(g) for g in hyperpod]} if hyperpod else {}),
        **({"task_governance": task_governance} if task_governance is not None else {}),
        **({"region": region} if region else {}),
    }


def requests_for(
    dep: str,
    doc: dict,
    found: dict,
    *,
    body: str,
    bucket: str | None = None,
    pool_live: bool = False,
    reservations: list[dict] | None = None,
) -> list[dict]:
    """The create plan's requests in create order (ruling 53), each `create` or `none` from what `found` holds (each
    kind's describe with its Tags as a dict, or None). The cluster spec itself goes last, `none`, so it is hashed.
    `body`: the stack's template (synth.body), hashed.
    `bucket`: the gpubox stack's, the S3 gateway's allowed bucket. `pool_live`: the ledger has the GPU NodePools live,
    so a spec without a GPU pool deletes both. `reservations`: reservation_facts' (--capacity-reservation), named by
    the GPU pools' own NodeClass."""
    n, app = names(dep), doc["name"]
    held = bool(reservations) and doc["gpu"]

    def req(kind: str, name: str, request: dict, action: str = "create") -> dict:
        return {"kind": kind, "name": name, "action": action, "request": request}

    stack = _action(
        "stack",
        n["stack"],
        found.get("stack"),
        dep,
        app,
        done=STACK_DONE,
        failed=STACK_FAILED,
        status_key="StackStatus",
    )
    cluster = _action(
        "hyperpod-cluster",
        n["hyperpod"],
        found.get("hyperpod-cluster"),
        dep,
        app,
        done=frozenset({"InService"}),
        failed=CLUSTER_FAILED,
        status_key="ClusterStatus",
    )
    live = found.get("hyperpod-cluster")
    if live and live.get("InstanceGroups") and sorted(groups_live(live)) != sorted(map(tuple, groups_of(doc))):
        raise GpuboxError(
            "preflight",
            "hyperpod-groups-changed",
            f"the cluster {n['hyperpod']} runs other instance groups than this create asks for",
            f"gpubox cluster delete -d {dep}, then create again "
            "with the groups you want; or resume with the same --hyperpod flags",
        )
    hp = bool(doc["hyperpod"])
    if hp and stack == "none" and stack_parameter(found["stack"], "Observability") != "true":
        stack = "update"  # a resume that adds --hyperpod: the stack gains the observability add-on's parts
    return [
        req(
            "stack",
            n["stack"],
            {
                "Parameters": {
                    "Id": dep,
                    "Bucket": bucket,
                    "Observability": str(hp).lower(),
                },
                "TemplateSha256": hashlib.sha256(body.encode()).hexdigest(),
                "Tags": ids.aws_tags(app, dep),
            },
            stack,
        ),
        *(
            [
                req(
                    "lifecycle-script",
                    n["bucket"],
                    {"Key": LIFECYCLE_KEY, "Sha256": hashlib.sha256(LIFECYCLE_SCRIPT).hexdigest()},
                ),
                *(req("eks-addon", a, addon_request(n["eks"], a)) for a in hyperpod_addons()),
                req(
                    "helm-release",
                    "hyperpod-dependencies",
                    {
                        "chart": list(HP_CHART),
                        "dir": HP_CHART_DIR,
                        "values": HP_MIG_VALUES if doc.get("mig") else HP_VALUES,
                        "namespace": "kube-system",
                        "images": [pinned(NFD if doc.get("mig") else DEVICE_PLUGIN)],
                    },
                ),
                req(
                    "hyperpod-cluster",
                    n["hyperpod"],
                    {
                        "InstanceGroups": [
                            {"InstanceGroupName": g, "InstanceType": t, "InstanceCount": c, **mig_config(doc, t)}
                            for g, t, c in groups_of(doc)
                        ]
                    },
                    cluster,
                ),
                *(  # after the Pod Identity agent and the nodes; not under the ladder's switch (the tier adds it)
                    [
                        req(
                            "eks-addon",
                            OBSERVABILITY,
                            {"clusterName": n["eks"], "addonName": OBSERVABILITY, "podIdentity": OBSERVABILITY_SA},
                        )
                    ]
                    if hyperpod_addons()
                    else []
                ),
            ]
            if hp
            else []
        ),
        # the classes and pools first: the operator's pod names gpubox-head and lands on gpubox-cpu
        *([] if hp else [req("configmap", "amazon-vpc-cni", NETWORK_POLICY_CONFIGMAP)]),  # HyperPod: vpc-cni's config
        *(req("priority-class", pc["metadata"]["name"], pc) for pc in priority_classes(dep)),
        # the EFA device plugins: they advertise vpc.amazonaws.com/efa and nvidia.com/gpu on the node group a
        # multi-node deployment makes ([eks] nodes > 1), and land nowhere else (efa.EFA_LABEL). Neither is a managed
        # add-on, so gpubox carries them; they cost nothing until such a node exists, as every DaemonSet whose
        # selector matches no node does.
        *(req("daemonset", d["metadata"]["name"], d) for d in ([] if hp else efa.device_plugins(doc["region"]))),
        req("nodepool", CPU_POOL, cpu_nodepool(dep)),
        req("nodepool", CPU_MIXED, cpu_nodepool(dep, mixed=True)),
        *(
            [
                *(
                    [
                        req(
                            "nodeclass",
                            NODECLASS,
                            {
                                "copies": "default",
                                "capacityReservationSelectorTerms": [{"id": r["id"]} for r in reservations or []],
                                "reservations": reservations,
                            },
                        )
                    ]
                    if held
                    else []
                ),
                req("nodepool", POOL, gpu_nodepool(dep, reserved=held)),
                req("nodepool", GPU_MIXED, gpu_nodepool(dep, mixed=True, reserved=held)),
            ]
            if doc["gpu"]
            else [req("nodepool", name, {}, "delete") for name in GPU_POOLS]
            if pool_live
            else []
        ),
        req(
            "helm-release",
            "kuberay-operator",
            {"repo": KUBERAY[0], "version": KUBERAY[1], "values": KUBERAY_VALUES, "images": [pinned(OPERATOR)]},
        ),
        *(  # after the pools and the operator's gpubox-cpu node; not under the ladder's switch, as observability
            [req("eks-addon", CLOUDWATCH, cloudwatch_addon(n["eks"], hp))] if hyperpod_addons() else []
        ),
        # Application Signals for [eks] tracing, when the plan read finds it off: account-wide, so never ledgered
        *(
            [req("app-signals", doc["region"], {"api": "application-signals:StartDiscovery"})]
            if found.get("app-signals") is False
            else []
        ),
        *(
            [req("eks-addon", TASK_GOVERNANCE, {"clusterName": n["eks"], "addonName": TASK_GOVERNANCE})]
            if hp and doc["task_governance"]
            else []
        ),
        req("kubeconfig-entry", n["eks"], {"file": "~/.gpubox/kubeconfig"}),
        req("cluster-spec", dep, doc, "none"),
    ]


def pool_live(live: list[Resource]) -> bool:
    """Whether the ledger has a GPU NodePool live (an intent or created; pure)."""
    return any(r.resource_kind == "nodepool" and r.name in GPU_POOLS for r in live)


def priority_classes(dep: str) -> list[dict]:
    """The Ray pods' two PriorityClasses (pure): non-preempting, never the cluster's default."""
    return [
        {
            "apiVersion": "scheduling.k8s.io/v1",
            "kind": "PriorityClass",
            "metadata": {"name": name, "labels": {"app.kubernetes.io/managed-by": "gpubox", "gpubox/deployment": dep}},
            "value": value,
            "globalDefault": False,
            "preemptionPolicy": "Never",
            "description": f"gpubox's Ray {role} pods",
        }
        for role, (name, value) in PRIORITY_CLASSES.items()
    ]


def pool_toleration(kind: str) -> dict:
    """The toleration of a gpubox pool's taint, `cpu` or `gpu` (pure): only gpubox's own pods carry it."""
    return {"key": POOL_TAINT, "operator": "Equal", "value": kind, "effect": "NoSchedule"}


# The GPU NodePools take the g and p categories and have no cap (human 2026-10-28: "don't do gpu cap. it is up to the
# account to do that"): the account's EC2 vCPU quotas bound them
def _nodepool(
    dep: str,
    name: str,
    requirements: list[dict],
    taints: list[dict],
    limits: dict | None,
    disruption: dict,
    *,
    mixed: bool,
    reserved: bool = False,
) -> dict:
    """A gpubox Karpenter NodePool on Auto Mode's default NodeClass (pure): on-demand only, or `mixed` spot and
    on-demand (Karpenter takes the cheaper offer), amd64 or arm64 (the pod's image decides), a node drained for at
    most GRACE. No expireAfter: Auto Mode's own 21-day maximum applies. `reserved`: on NODECLASS instead, with
    reserved capacity too, which Karpenter prefers over on-demand and spot."""
    return {
        "apiVersion": "karpenter.sh/v1",
        "kind": "NodePool",
        "metadata": {"name": name, "labels": {"app.kubernetes.io/managed-by": "gpubox", "gpubox/deployment": dep}},
        "spec": {
            "template": {
                "spec": {
                    "nodeClassRef": {
                        "group": "eks.amazonaws.com",
                        "kind": "NodeClass",
                        "name": NODECLASS if reserved else "default",
                    },
                    "requirements": [
                        {
                            "key": CAPACITY,
                            "operator": "In",
                            "values": [*(["reserved"] if reserved else []), "on-demand", *(["spot"] if mixed else [])],
                        },
                        {"key": "kubernetes.io/arch", "operator": "In", "values": ["amd64", "arm64"]},
                        *requirements,
                    ],
                    "taints": taints,
                    "terminationGracePeriod": GRACE,
                }
            },
            **({"limits": limits} if limits else {}),
            "disruption": disruption,
        },
    }


def cpu_nodepool(dep: str, *, mixed: bool = False) -> dict:
    """`gpubox-cpu`, or `mixed` `gpubox-cpu-mixed` (pure; the maintainer's production CPU pools): c, m or r of generation 5 on,
    tainted gpubox/pool=cpu, and consolidated when empty or underutilized after 5 min, safe since every Ray pod is
    do-not-disrupt."""
    return _nodepool(
        dep,
        CPU_MIXED if mixed else CPU_POOL,
        [
            {"key": "eks.amazonaws.com/instance-category", "operator": "In", "values": ["c", "m", "r"]},
            {"key": "eks.amazonaws.com/instance-generation", "operator": "Gt", "values": ["4"]},
        ],
        [{"key": POOL_TAINT, "value": "cpu", "effect": "NoSchedule"}],
        None,
        {"consolidationPolicy": "WhenEmptyOrUnderutilized", "consolidateAfter": "5m"},
        mixed=mixed,
    )


def gpu_nodepool(dep: str, *, mixed: bool = False, reserved: bool = False) -> dict:
    """`gpubox-gpu`, or `mixed` `gpubox-gpu-mixed` (human 2026-10-28/29): the g and p categories, no family excluded
    (human 2026-10-29: "we should not worry about that") (the app's [eks] node_selector, or its pod's requests, pick the node), the default NodeClass (a
    Bottlerocket AMI with the NVIDIA driver and device plugin), tainted nvidia.com/gpu (M4b ruling 34's toleration
    matches it) and gpubox/pool=gpu, and a node gone 5 min after its last pod. No limits: the account's EC2 quotas
    bound them (human 2026-10-28). `reserved`: on NODECLASS, its capacity reservations first."""
    return _nodepool(
        dep,
        GPU_MIXED if mixed else POOL,
        [
            {"key": CATEGORY_LABEL, "operator": "In", "values": ["g", "p"]}
        ],  # as the maintainer's production GPU pool (human 2026-10-29)
        [{"key": GPU_RESOURCE, "effect": "NoSchedule"}, {"key": POOL_TAINT, "value": "gpu", "effect": "NoSchedule"}],
        None,
        {"consolidationPolicy": "WhenEmpty", "consolidateAfter": "5m"},
        mixed=mixed,
        reserved=reserved,
    )


def gpu_nodeclass(dep: str, default: dict, ids: list[str]) -> dict:
    """NODECLASS (pure): Auto Mode's built-in `default` NodeClass's whole spec as read from the cluster (its role,
    subnets, security groups, storage and network settings), plus the capacity reservations by ID (EKS user guide,
    auto-odcr)."""
    return {
        "apiVersion": "eks.amazonaws.com/v1",
        "kind": "NodeClass",
        "metadata": {"name": NODECLASS, "labels": {"app.kubernetes.io/managed-by": "gpubox", "gpubox/deployment": dep}},
        "spec": {**default["spec"], "capacityReservationSelectorTerms": [{"id": i} for i in ids]},
    }


# The KubeRay operator's chart values on a gpubox cluster: core infrastructure beside the Ray heads, so gpubox-cpu,
# on-demand, gpubox-head's class and do-not-disrupt; amd64, the platform its runs tested
KUBERAY_VALUES = {
    "nodeSelector": {NODEPOOL: CPU_POOL, CAPACITY: "on-demand", "kubernetes.io/arch": "amd64"},
    "tolerations": [pool_toleration("cpu")],
    "priorityClassName": PRIORITY_CLASSES["head"][0],
    "annotations": {"karpenter.sh/do-not-disrupt": "true"},
}


# EC2's On-Demand vCPU quotas by a GPU family's first letter (Service Quotas, service code ec2)
EC2_QUOTAS = {"g": "Running On-Demand G and VT instances", "p": "Running On-Demand P instances"}
EIP_QUOTA = "EC2-VPC Elastic IPs"  # one per NAT gateway; 5 a region by default (test-stack 2026-10-28 hit it)


def _pool_vcpus(doc: dict) -> dict[str, int]:
    """Each EC2 quota the pools bill against (EC2_QUOTAS by the first letter of the pool_rows families), and the vCPUs
    of its smallest node there: what one GPU worker on it needs. A letter EC2_QUOTAS doesn't name isn't checked.
    shortcut: the smallest node's need only; the quota itself is the pools' one bound (no cap), so it stays a warning."""
    if not doc["gpu"]:
        return {}
    need: dict[str, int] = {}
    for name, row in pool_rows().items():
        if q := EC2_QUOTAS.get(name[0]):
            need[q] = min(need.get(q, row.vcpu), row.vcpu)
    return {q: need[q] for q in EC2_QUOTAS.values() if q in need}


def quota_names(doc: dict) -> list[str]:
    """The Service Quotas the cluster needs, by name: the pool's EC2 vCPU quotas, then each HyperPod group type's
    cluster usage and the total."""
    hp = [*(f"{t} for cluster usage" for _, t, _ in groups_of(doc)), TOTAL_QUOTA] if doc["hyperpod"] else []
    return [*_pool_vcpus(doc), *hp]


def quota_checks(
    doc: dict, quotas: dict[str, tuple[str, float]], region: str, eips_used: int | None = None
) -> list[dict]:
    """The plan's quota checks (pure): `quotas` is {name: (code, value)} as read; one not read is left out.
    `eips_used`: the region's Elastic IPs in use, when the stack (a NAT gateway and its IP per zone) is still to make.
    shortcut: HyperPod instances already running elsewhere aren't counted against the quota; count them if it bites."""
    from gpubox.targets.sagemaker.preflight import quota_check

    ec2 = _pool_vcpus(doc)
    need = {f"{t} for cluster usage": c for _, t, c in groups_of(doc)}
    need |= {TOTAL_QUOTA: sum(need.values())} if need else {}
    if eips_used is not None and not doc.get("vpc"):
        ec2 = {**ec2, EIP_QUOTA: len(doc["zones"])}
    out = [
        {
            **quota_check(
                "", region, quotas[q][1], (eips_used or 0) if q == EIP_QUOTA else 0, c, code=quotas[q][0], name=q
            ),
            "request_url": f"https://{region}.console.aws.amazon.com/servicequotas/home/services/ec2/quotas/{quotas[q][0]}",
        }
        for q, c in ec2.items()
        if q in quotas
    ]
    return out + [
        quota_check("", region, quotas[q][1], 0, need[q], code=quotas[q][0], name=q) for q in need if q in quotas
    ]


def down_requests(live: list[Resource], eks: str | None = None) -> list[dict]:
    """A down plan's requests: every resource the ledger has live, `delete`, newest first, then (`eks`, the EKS
    cluster's name when it was made) its ~/.gpubox/kubeconfig entry, which the delete drops last (trial 22)."""
    entry = [{"kind": "kubeconfig-entry", "name": eks, "action": "delete", "request": {"file": "~/.gpubox/kubeconfig"}}]
    return [
        *(
            {"kind": r.resource_kind, "name": r.name, "action": "delete", "request": dict(r.ref)}
            for r in reversed(live)
        ),
        *(entry if eks else []),
    ]


def card_lines(p: dict) -> list[str]:
    """The hyperpod card's own lines, in place of the copies and window lines (pure)."""
    if p.get("command") == "down":
        from gpubox.targets.cluster.steps import delete_steps

        parts = [
            CARD_DELETE[s]
            for s in delete_steps((r["kind"], r["name"]) for r in p.get("requests") or [])
            if s in CARD_DELETE
        ]
        return [
            f"deletes {', then '.join(parts)}, and its ~/.gpubox/kubeconfig entry",
            CARD_INSIDE,
            CARD_KEEPS,
        ]
    doc = next(r["request"] for r in p["requests"] if r["kind"] == "cluster-spec")
    lines, total = rate_lines(doc)
    bills = f"bills until gpubox cluster delete -d {p['deployment']}, whether or not anything runs on it: about "
    bills += f"${total:.2f}/h"
    out = [bills, *(f"{x['what']}: ${usd(x['usd_per_hour'])}/h" for x in lines)]
    out += [CARD_GPU_POOLS] if doc["gpu"] else []
    out += [card_reservations(r["request"]["reservations"]) for r in p["requests"] if r["kind"] == "nodeclass"]
    hp, vpc = bool(doc["hyperpod"]), doc.get("vpc")
    fixed = fixed_rates(doc["region"])
    where = [vpc_card(vpc)] if vpc else [card_nat_data(fixed), CARD_PRIVATE]
    discovery = [CARD_APP_SIGNALS] if any(r["kind"] == "app-signals" for r in p["requests"]) else []
    return [
        *out,
        CARD_FEE,
        CARD_POOLS,
        card_cache(fixed),
        CARD_CLOUDWATCH.format(days=doc.get("log_retention_days", LOG_RETENTION_DEFAULT)),
        CARD_TRACING,
        *discovery,
        *([CARD_OBSERVABILITY] if hp else []),
        *([CARD_MIG.format(mig=doc["mig"])] if doc.get("mig") else []),
        *where,
        CARD_SESSION,
        CARD_FETCH if hp else CARD_FETCH_AUTO,
        CARD_TIME_HYPERPOD if hp else CARD_TIME,
    ]


# --- the create apply (Task 6) ------------------------------------------------------------------------------------


def create_cluster_request(dep: str, doc: dict, out: dict) -> dict:
    """CreateCluster (pure; M4c ruling 46): every group in all the private subnets and FrameSg, the lifecycle script from the
    cluster's own sagemaker- bucket, continuous provisioning, automatic node recovery, no deep health checks, tagged."""
    n = names(dep)
    groups = [
        {
            "InstanceGroupName": g,
            "InstanceType": t,
            "InstanceCount": c,
            "LifeCycleConfig": {
                "SourceS3Uri": f"s3://{n['bucket']}/{LIFECYCLE_KEY.rsplit('/', 1)[0]}/",
                "OnCreate": LIFECYCLE_KEY.rsplit("/", 1)[1],
            },
            "ExecutionRole": out["NodeRoleArn"],
            **mig_config(doc, t),
        }
        for g, t, c in groups_of(doc)
    ]
    return {
        "ClusterName": n["hyperpod"],
        "InstanceGroups": groups,
        "VpcConfig": {
            "SecurityGroupIds": [out["FrameSg"], out["ClusterSg"]],
            "Subnets": out["PrivateSubnets"].split(","),
        },
        "Orchestrator": {"Eks": {"ClusterArn": out["EksArn"]}},
        "NodeRecovery": "Automatic",
        "NodeProvisioningMode": "Continuous",
        "Tags": ids.aws_tags(doc["name"], dep),
    }


def mig_config(doc: dict, itype: str) -> dict:
    """A HyperPod group's KubernetesConfig with --mig (pure): its GPU group's MIG_LABEL; {} without --mig or on CPU."""
    from gpubox import instances

    if not doc.get("mig") or instances.load()[itype].gpu is None:
        return {}
    return {"KubernetesConfig": {"Labels": {MIG_LABEL: doc["mig"]}}}


def zone_types(doc: dict) -> tuple[str, ...]:
    """The EC2 types every zone of the cluster must offer: every group's (ml. dropped) and the SSM instance's. The GPU
    pools narrow no zone: they take any NVIDIA type, and Karpenter picks a zone that offers the worker's."""
    return (*(t.removeprefix("ml.") for _, t, _ in groups_of(doc)), "t3.nano")


def ready_nodes(nodes: list[dict], itype: str) -> list[dict]:
    """The Ready nodes of `itype` (HyperPod's ml. name on INSTANCE_LABEL), from `kubectl get nodes -o json` (pure)."""
    return [
        n
        for n in nodes
        if (n["metadata"].get("labels") or {}).get(INSTANCE_LABEL) == itype
        and any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"].get("conditions") or [])
    ]


def gpus_ready(nodes: list[dict], itype: str, count: int, *, mig: bool = False) -> bool:
    """Whether `count` Ready nodes of `itype` each show an allocatable GPU (the device plugin registered it); `mig`
    (--mig): a MIG slice instead (the MIG manager cut the GPUs; whole GPUs show before it has)."""

    def shows(alloc: dict) -> bool:
        keys = [k for k in alloc if k.startswith("nvidia.com/mig-")] if mig else [GPU_RESOURCE]
        return any(int(alloc.get(k, "0")) >= 1 for k in keys)

    return len([n for n in ready_nodes(nodes, itype) if shows(n["status"].get("allocatable", {}))]) >= count


def post_render_script(python: str) -> str:
    """Helm's post-renderer (pure): helm runs it with no arguments; it pins stdin's images to stdout (pin_images)."""
    import shlex

    return f"#!/bin/sh\nexec {shlex.quote(python)} -m gpubox.targets.cluster.pin\n"


# --- the delete (Task 7) ------------------------------------------------------------------------------------------

GONE = frozenset(
    {"ResourceNotFoundException", "InvalidNetworkInterfaceID.NotFound", "InvalidGroup.NotFound"}
)  # already gone: nothing to do
# Auto Mode's instances carry no gpubox tag; EKS tags them with the cluster's name (M4e ruling 65; spike try 2's
# instance_tags: eks:eks-cluster-name and aws:eks:cluster-name)
AUTO_TAG = "eks:eks-cluster-name"
LIVE_STATES = frozenset({"pending", "running", "stopping", "stopped"})


def instance_pages(ec2, **query) -> list[dict]:
    """Every DescribeInstances page for `query`, EKS Auto Mode's managed instances too: EC2 hides them from listings
    without IncludeManagedResources (since 2026-04-22), so a cleanup or status check would read 0 nodes."""
    return list(ec2.get_paginator("describe_instances").paginate(IncludeManagedResources=True, **query))


def auto_nodes_left(reservations: list[dict]) -> list[str]:
    """Each Auto Mode instance still alive in describe_instances' Reservations, as `left` names it (pure, no ID)."""
    return [
        f"ec2 instance (Auto Mode) {i['InstanceType']}"
        for r in reservations
        for i in r["Instances"]
        if i["State"]["Name"] in LIVE_STATES
    ]


def not_instances(tagged: list[dict]) -> list[dict]:
    """Tagging-API hits but EC2 instances, which auto_nodes_left counts already, and Auto Mode's fleet and launch
    template records, which bill nothing and outlive the cluster (pure; cluster try 6: nine `ec2 fleet` hits), and
    a spot node's request record (main try 1: its instance is what bills, and auto_nodes_left counts that)."""
    free = {("ec2", "instance"), ("ec2", "fleet"), ("ec2", "launch-template"), ("ec2", "spot-instances-request")}
    return [r for r in tagged if describe_of(r["ResourceARN"])[:2] not in free]


def no_spot_requests(tagged: list[dict]) -> list[dict]:
    """Tagging-API hits but spot request records (pure): a gpubox-pool spot node's request carries the pool's tags
    and outlives it (main try 1); its instance, the part that bills, is counted by auto_nodes_left."""
    return [r for r in tagged if describe_of(r["ResourceARN"])[:2] != ("ec2", "spot-instances-request")]


def guardduty_kept(endpoints: list[dict]) -> list[str]:
    """The VPC endpoints GuardDuty made in the cluster's VPC (tag GuardDutyManaged=true): the account owner's, never
    deleted or counted as left over (research 2026-10-27 section 5), named in the receipt's `kept` (pure)."""
    return [
        f"vpc-endpoint {e['ServiceName']} (GuardDuty's: left alone)"
        for e in endpoints
        if {"Key": "GuardDutyManaged", "Value": "true"} in (e.get("Tags") or [])
    ]


def in_use(index: dict, eks_arn: str, headers: dict[str, dict]) -> list[str]:
    """The EKS deployments still on this cluster (pure): their ledger header's cluster_arn is it, and their last
    command isn't down."""
    return [
        d
        for d, e in (index.get("deployments") or {}).items()
        if e.get("target") == TargetName.EKS
        and (h := headers.get(d) or {}).get("cluster_arn") == eks_arn
        and h.get("last_command") != "down"
    ]


def keep_or_delete(name: str, tags: dict, dep: str, app: str, recorded: str) -> bool:
    """Whether delete may delete a resource (ruling 55): its name is exactly the ledger's and both tags are ours."""
    return name == recorded and owned(tags, dep, app)


def left_over(tagged: list[dict]) -> list[str]:
    """What the tagging API still lists for the deployment, as `<service> <type>`, no ID or account (pure)."""
    out = []
    for r in tagged:
        parts = r["ResourceARN"].split(":", 5)
        kind = parts[5].split("/", 1)[0].split(":", 1)[0]
        out.append(f"{parts[2]} {'bucket' if parts[2] == 's3' else kind}")
    return out


# What a Describe answers for a resource on its way out (real try 1: the tagging API lists deleted resources for
# minutes): the field that says so, and its values that mean gone or going
GOING = {
    ("ec2", "vpc-endpoint"): (("State",), {"deleting", "deleted", "rejected", "failed"}),
    ("ec2", "natgateway"): (("State",), {"deleting", "deleted", "failed"}),  # a deleted one stays listed an hour
    ("ec2", "instance"): (("State", "Name"), {"shutting-down", "terminated"}),
    ("ec2", "volume"): (("State",), {"deleting", "deleted"}),
    ("sagemaker", "cluster"): (("ClusterStatus",), {"Deleting"}),
    ("eks", "cluster"): (("status",), {"DELETING"}),
    ("cloudformation", "stack"): (("StackStatus",), {"DELETE_IN_PROGRESS", "DELETE_COMPLETE"}),
    ("aps", "workspace"): (("status", "statusCode"), {"DELETING"}),
    ("elasticache", "serverlesscache"): (("Status",), {"deleting"}),  # minutes, after the stack's delete began
}


def describe_of(arn: str) -> tuple[str, str, str]:
    """(service, type, id) of a tagging-API ARN (pure): S3's bucket has no type in its ARN."""
    parts = arn.split(":", 5)
    if parts[2] == "s3":
        return "s3", "bucket", parts[5]
    kind, _, ident = parts[5].replace(":", "/", 1).partition("/")
    return parts[2], kind, ident


def still_there(arn: str, answer: dict | None) -> bool:
    """Whether a tagging-API hit is left over (pure): its Describe found it (`answer`, the resource's own record; None
    when the Describe says not found), and it isn't deleting or deleted."""
    if answer is None:
        return False
    if (rule := GOING.get(describe_of(arn)[:2])) is None:
        return True  # found, and its kind has no going state
    path, going = rule
    value = answer
    for k in path:
        value = (value or {}).get(k) if isinstance(value, dict) else None
    return value not in going


def available_enis(enis: list[dict]) -> list[str]:
    """The VPC's network interfaces the pre-step deletes: the `available` ones, which hold a DeleteStack in
    DELETE_FAILED on the subnets and the security group; an in-use one is its owner's to release (pure)."""
    return [e["NetworkInterfaceId"] for e in enis if e.get("Status") == "available"]


def own_associations(found: list[dict]) -> list[str]:
    """The Pod Identity associations the pre-step deletes (pure): not an add-on's (`ownerArn`), which go with it."""
    return [a["associationId"] for a in found if not a.get("ownerArn")]


def stack_prestep(resources: list[dict], associations, enis, delete, groups) -> list[str]:
    """Before DeleteStack (its describe_stack_resources entries): the EKS cluster's Pod Identity associations, then
    the VPC's `available` network interfaces (`enis(filters)`: describe_network_interfaces'), or in the person's VPC
    (--vpc: the stack has no VPC) only those in the stack's own security group; then, in the stack's own VPC, the
    security group EKS made for the cluster (`groups(filters)`: describe_security_groups'), which EKS can leave
    behind after the cluster goes, holding the VPC in DELETE_FAILED (in use while the cluster lives: skipped). Best effort: each list and delete is
    tried on its own, and one that fails is returned, never raised, so the next still goes and DeleteStack is still
    sent."""
    from botocore.exceptions import ClientError

    physical = {r["ResourceType"]: r.get("PhysicalResourceId") for r in resources}
    errors: list[str] = []

    def attempt(what: str, step, default=None, skip=frozenset()):
        try:
            return step()
        except ClientError as e:
            if (code := e.response["Error"]["Code"]) not in GONE | skip:
                errors.append(f"pre-step {what}: {code}: {e.response['Error'].get('Message', '')[:200]}")
            return default

    if cluster := physical.get("AWS::EKS::Cluster"):
        for a in attempt("list the Pod Identity associations", lambda: associations(cluster), []):
            attempt(f"Pod Identity association {a}", lambda a=a: delete("pod-identity-association", cluster, a))
    if where := physical.get("AWS::EC2::VPC") or physical.get("AWS::EC2::SecurityGroup"):
        by = [{"Name": "vpc-id" if physical.get("AWS::EC2::VPC") else "group-id", "Values": [where]}]
        for eni in available_enis(attempt("list the network interfaces", lambda: enis(by), [])):
            attempt(f"network interface {eni}", lambda eni=eni: delete("network-interface", where, eni))
    if cluster and (vpc := physical.get("AWS::EC2::VPC")):
        by = [{"Name": "vpc-id", "Values": [vpc]}, {"Name": "tag:aws:eks:cluster-name", "Values": [cluster]}]
        for g in attempt("list the cluster's security groups", lambda: groups(by), []):
            attempt(
                f"security group {g['GroupId']}",
                lambda g=g: delete("security-group", vpc, g["GroupId"]),
                skip={"DependencyViolation"},
            )
    return errors


def missing_tools(which=None, *, hyperpod: bool = True) -> list[str]:
    """The TOOLS not on PATH; without `hyperpod`, those only --hyperpod runs aren't needed."""
    import shutil

    need = [t for t in TOOLS if hyperpod or t not in HYPERPOD_ONLY_TOOLS]
    return [t for t in need if (which or shutil.which)(t) is None]


def install_hint(missing: list[str]) -> str:
    return "install " + "; ".join(f"{t} ({TOOL_LINKS[t]})" for t in missing)


# --- doctor (Task 9) ----------------------------------------------------------------------------------------------

LOOPBACK_SERVER = re.compile(r"https://127\.0\.0\.1:(\d+)(?:\Z|[ /])")


def tunnel_port_of(server: str) -> int | None:
    """The port of a kube server at https://127.0.0.1:<port> (cluster_of's cluster_server), else None (pure)."""
    return int(m[1]) if (m := LOOPBACK_SERVER.match(server)) else None


def clusters() -> dict[str, int | None]:
    """Each gpubox-made cluster in the index that isn't deleted, with its recorded tunnel port (or None)."""
    from gpubox.ledger import Ledger

    deps = [
        d
        for d, e in state.load_index()["deployments"].items()
        if e.get("target") == TargetName.CLUSTER and e.get("state") != "deleted"
    ]
    return {d: Ledger(state.ledger_path(d)).replay().settings.get("tunnel_port") for d in deps}


def pinned(image: str) -> str:
    """`image` with its pinned digest (pure); an image the pins don't name is refused: the charts changed."""
    if image not in IMAGE_DIGESTS:
        raise GpuboxError(
            "preflight",
            "hyperpod-step-failed",
            f"the charts name {image}, which gpubox hasn't pinned",
            "report this: the pinned charts render an image they didn't before",
        )
    return f"{image}@{IMAGE_DIGESTS[image]}"


# --- EKS plans on a gpubox-made cluster (M4e Task 9) --------------------------------------------------------------


def pool_excludes(doc: dict, node_selector: dict, gpus: int, *, dep: str = "<id>", spot: bool = False) -> dict | None:
    """The `gpu-pool-excludes` warning (M4e ruling 67, pure): a GPU worker that the cluster's `gpubox-gpu` pool
    (`spot`: `gpubox-gpu-mixed`, the same types) can't hold (no pool at all) would
    stay Pending, since Karpenter makes no node for it; None when it fits or asks no GPU. A worker whose node_selector
    names no type fits: Karpenter picks the cheapest pool type that holds its requests."""
    if not gpus or node_selector.get(INSTANCE_LABEL, "").startswith("ml."):
        return None  # no GPU, or placed on a HyperPod group (eks place() narrowed it there), never the pool
    if not doc["gpu"]:
        return {
            "code": "gpu-pool-excludes",
            "message": f"the worker asks {gpus} GPU(s), but this gpubox cluster has "
            f"no GPU pool, so Karpenter would leave it Pending; re-run gpubox cluster create -d {dep} without "
            "--no-gpu",
        }
    return None


def cluster_of_context(index: dict, context_arn: str) -> str | None:
    """The gpubox-made cluster deployment (not deleted) whose ledger records `context_arn` as its EKS cluster."""
    from gpubox.ledger import Ledger

    return next(
        (
            d
            for d, e in sorted((index.get("deployments") or {}).items())
            if e.get("target") == TargetName.CLUSTER
            and e.get("state") != "deleted"
            and Ledger(state.ledger_path(d)).replay().settings.get("eks_arn") == context_arn
        ),
        None,
    )


class ClusterRows:
    """A gpubox-made cluster's card rows (card.rows.CardRows): its rate lines (card_lines) in place of the copies and
    the window, and no notes of its own. It runs no engine, so the card never reads a reply cap or an idle window."""

    reply_cap_s = 0
    idle_minutes = 0

    def cost(self, p: dict, reqs: list) -> TargetCost:
        return TargetCost(lines=tuple(card_lines(p)))

    def extra_lines(self, p: dict) -> list[str]:
        return []


ROWS = ClusterRows()

"""EFA on Kubernetes: the labels an EFA node carries, and the two device plugins that advertise its hardware.

Shared by the cluster target (which installs the plugins once per cluster) and the EKS target (which makes the node
group that carries the labels), so neither has to import the other.

Both plugins are needed and neither is a managed add-on, which was measured rather than assumed (2026-11-18:
`describe-addon-versions` lists none for NVIDIA or EFA). So gpubox vendors them: the EKS-optimized AL2023 NVIDIA AMI
ships the driver, the container toolkit and the EFA kernel module, but no device plugin, and without the plugins a
pod cannot ask for `nvidia.com/gpu` or `vpc.amazonaws.com/efa` at all. Pinned by tag and confined by `nodeSelector`
to gpubox's own EFA nodes, so they never schedule on an Auto Mode node (which has its own, built in).

shortcut: pinned by tag, not digest, upgrade: pin digests when the engine images do. NVIDIA device plugin upgrades
interact with the kubelet's static CPU-manager policy, so a bump is a change to test, not to take blindly.
"""

from __future__ import annotations

POOL_LABEL = "gpubox.io/efa-pool"  # the deployment whose workers a node runs; karpenter.sh/nodepool is Karpenter's
EFA_LABEL = "gpubox.io/efa"  # on every EFA node, whatever the deployment: what the device plugins select
EFA_RESOURCE = "vpc.amazonaws.com/efa"
GPU_RESOURCE = "nvidia.com/gpu"
DEVICE_PLUGIN_DIR = "/var/lib/kubelet/device-plugins"
EFA_PLUGIN = "eks/aws-efa-k8s-device-plugin:v0.5.20"  # AWS's, from the EKS registry: <account>.dkr.ecr.<region>...
EFA_PLUGIN_ACCOUNT = "602401143452"  # the EKS image registry account (the same one the Ray and engine images use)
NVIDIA_PLUGIN = "nvcr.io/nvidia/k8s-device-plugin:v0.17.3"  # the version EKS's own GPU documentation names


def efa_plugin_image(region: str) -> str:
    return f"{EFA_PLUGIN_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/{EFA_PLUGIN}"


def _daemonset(name: str, labels: dict[str, str], container: dict, volumes: list[dict]) -> dict:
    """One device plugin, on gpubox's EFA nodes only (EFA_LABEL), tolerating whatever taints they carry."""
    return {
        "apiVersion": "apps/v1",
        "kind": "DaemonSet",
        "metadata": {"name": name, "namespace": "kube-system", "labels": labels},
        "spec": {
            "selector": {"matchLabels": labels},
            "updateStrategy": {"type": "RollingUpdate"},
            "template": {
                "metadata": {"labels": labels},
                "spec": {
                    "nodeSelector": {EFA_LABEL: "true"},
                    "priorityClassName": "system-node-critical",
                    "automountServiceAccountToken": False,
                    "tolerations": [{"operator": "Exists"}],
                    "containers": [container],
                    "volumes": volumes,
                },
            },
        },
    }


def efa_device_plugin(region: str) -> dict:
    """AWS's EFA device plugin: it advertises `vpc.amazonaws.com/efa`. Privileged and on the host network, as AWS's
    own manifest has it -- it reads the EFA devices through /dev/infiniband."""
    doc = _daemonset(
        "aws-efa-k8s-device-plugin",
        {"app": "aws-efa-k8s-device-plugin"},
        {
            "name": "aws-efa-k8s-device-plugin",
            "image": efa_plugin_image(region),
            "securityContext": {
                "privileged": True,
                "allowPrivilegeEscalation": True,
                "runAsUser": 0,
                "runAsNonRoot": False,
            },
            "resources": {"requests": {"cpu": "10m", "memory": "20Mi"}},
            "volumeMounts": [
                {"name": "device-plugin", "mountPath": DEVICE_PLUGIN_DIR},
                {"name": "infiniband", "mountPath": "/dev/infiniband"},
            ],
        },
        [
            {"name": "device-plugin", "hostPath": {"path": DEVICE_PLUGIN_DIR}},
            {"name": "infiniband", "hostPath": {"path": "/dev/infiniband"}},
        ],
    )
    doc["spec"]["template"]["spec"]["hostNetwork"] = True
    return doc


def nvidia_device_plugin() -> dict:
    """NVIDIA's device plugin: it advertises `nvidia.com/gpu`. Unprivileged -- the driver and the container toolkit
    are in the AMI, so it only needs the kubelet's device-plugin socket. FAIL_ON_INIT_ERROR false so a node whose
    GPUs are not ready yet does not crash-loop the pod."""
    return _daemonset(
        "nvidia-device-plugin",
        {"app": "nvidia-device-plugin"},
        {
            "name": "nvidia-device-plugin",
            "image": NVIDIA_PLUGIN,
            "env": [{"name": "FAIL_ON_INIT_ERROR", "value": "false"}],
            "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
            "resources": {"requests": {"cpu": "10m", "memory": "40Mi"}},
            "volumeMounts": [{"name": "device-plugin", "mountPath": DEVICE_PLUGIN_DIR}],
        },
        [{"name": "device-plugin", "hostPath": {"path": DEVICE_PLUGIN_DIR}}],
    )


def device_plugins(region: str) -> list[dict]:
    """Both plugins, in the order a cluster create applies them."""
    return [efa_device_plugin(region), nvidia_device_plugin()]

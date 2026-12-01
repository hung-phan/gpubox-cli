"""The EKS worker's catalog row from its node selector (M4b ruling 34), on the real instance catalog."""

import dataclasses
from pathlib import Path

import pytest

from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.contracts import select as selecting
from gpubox.detect.configs import RepoFiles
from gpubox.errors import GpuboxError
from gpubox.targets.eks import hardware, preflight
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.prepare import DeployPrepared


@pytest.mark.parametrize(
    ("selector", "row"),
    [
        ({"node.kubernetes.io/instance-type": "g6.xlarge"}, "ml.g6.xlarge"),
        ({"node.kubernetes.io/instance-type": "ml.g5.xlarge"}, "ml.g5.xlarge"),  # HyperPod's label (ruling 42)
        ({"eks.amazonaws.com/instance-gpu-name": "l4"}, "ml.g6.xlarge"),
        ({"karpenter.k8s.aws/instance-gpu-name": "A10G"}, "ml.g5.xlarge"),
        ({"karpenter.sh/nodepool": "gpu"}, None),
        ({"node.kubernetes.io/instance-type": "x9.huge"}, None),  # not a catalog type
        ({"eks.amazonaws.com/instance-gpu-name": "no-such-gpu"}, None),
        ({}, None),
    ],
)
def test_the_row_comes_from_the_selector(selector, row):
    found = hardware.row_for(selector)
    assert (found.type if found else None) == row


def test_cpu_amd64_reads_hosting_then_training_rows():
    assert hardware.cpu_amd64("ml.m5.xlarge") == (4, 16)
    assert hardware.cpu_amd64("ml.t3.large") == (2, 8)  # a training row only
    assert hardware.cpu_amd64("ml.g5.xlarge") is None  # a GPU type
    assert hardware.cpu_amd64("ml.c7g.xlarge") is None  # arm64
    assert hardware.cpu_amd64("ml.x9.huge") is None


def test_the_instance_type_wins_over_a_gpu_name():
    both = {"node.kubernetes.io/instance-type": "g5.xlarge", "karpenter.k8s.aws/instance-gpu-name": "l4"}
    assert hardware.row_for(both).type == "ml.g5.xlarge"  # pyrefly: ignore[missing-attribute]


# ---- deploy_plan.gpu_worker: the plan's worker hardware (pure) ----------------------------------------------------------


RAY = selecting.Selection("custom", "ray", "cpu", "own code", "no model")
G6 = {"node.kubernetes.io/instance-type": "g6.xlarge"}


def plan_of(selector=None, gpus=None, accelerator="cpu", size=0):
    cfg = AppConfig(
        "app-a1b2c3",
        "app",
        "",
        "",
        "custom",
        TargetName.EKS,
        gpus=gpus,
        v=3,
        eks=EksConfig("ctx", "ns", node_selector=dict(selector or {})),
    )
    p = DeployPrepared(dataclasses.replace(RAY, accelerator=accelerator), RepoFiles.EMPTY, Path(), {}, None, [], size)
    return cfg, p


def worker(**kw):
    row, gpus, lines = deploy_plan.gpu_worker(*plan_of(**kw))
    return (row.type if row else None), gpus, [w["code"] for w in lines]


def refused(**kw) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        deploy_plan.gpu_worker(*plan_of(**kw))
    assert e.value.cls == "preflight"
    return e.value


def test_a_cpu_selection_with_no_gpu_hint_is_a_cpu_worker():
    assert worker() == (None, 0, [])
    assert worker(selector={"karpenter.sh/nodepool": "cpu"}) == (None, 0, [])
    assert worker(selector={"node.kubernetes.io/instance-type": "c6i.xlarge"}) == (None, 0, [])  # a CPU row


def test_a_gpu_comes_from_the_selection_gpus_or_a_gpu_selector():
    assert worker(accelerator="gpu") == (None, 1, ["eks-gpu", "gpu-fit-unchecked"])
    assert worker(gpus=2) == (None, 2, ["eks-gpu", "gpu-fit-unchecked"])
    assert worker(selector=G6) == ("ml.g6.xlarge", 1, ["eks-gpu"])
    assert worker(selector={"node.kubernetes.io/instance-type": "g6.12xlarge"}, gpus="all") == (
        "ml.g6.12xlarge",
        4,
        ["eks-gpu"],
    )


def test_the_card_names_the_pool_the_gpus_karpenter_and_the_heads_cuda_pull():
    _, _, (line,) = deploy_plan.gpu_worker(*plan_of(selector=G6))
    for words in (
        "asks 1 nvidia.com/gpu (3 CPU, 12Gi)",
        "Karpenter picks the node, not gpubox; price unknown",
        "the head's CPU node pulls the Ray CUDA image too",
        "nvidia.com/gpu:NoSchedule",
    ):
        assert words in line["message"], line["message"]


@pytest.mark.parametrize(
    ("kw", "code", "words"),
    [
        ({"gpus": "all"}, "gpu-unknown", "set gpus to a number"),
        ({"selector": {"kubernetes.io/arch": "arm64"}}, "arch-not-amd64", "amd64 only"),
        ({"selector": {"node.kubernetes.io/instance-type": "c6i.xlarge"}, "gpus": 1}, "gpus-on-cpu", "a CPU type"),
        ({"selector": G6, "gpus": 2}, "too-many-gpus", "g6.xlarge has 1 GPUs"),
        ({"selector": G6, "size": 20 * 10**9}, "gpu-too-small", "1 L4 hold 24.0 GB"),
    ],
)
def test_what_the_worker_hardware_refuses(kw, code, words):
    e = refused(**kw)
    assert e.code == code and words in f"{e.cause} {e.fix}", e


def test_a_cpu_worker_that_tolerates_the_gpu_taint_is_refused():
    for t in ({"key": "nvidia.com/gpu", "operator": "Exists"}, {"operator": "Exists"}):
        cfg, p = plan_of()
        cfg.eks.tolerations = [t]  # pyrefly: ignore[missing-attribute]
        with pytest.raises(GpuboxError) as e:
            deploy_plan.gpu_worker(cfg, p)
        assert e.value.code == "cpu-tolerates-gpu" and "hold, a GPU node" in e.value.fix, e.value
    cfg, p = plan_of(gpus=1)
    cfg.eks.tolerations = [{"operator": "Exists"}]  # pyrefly: ignore[missing-attribute]
    assert deploy_plan.gpu_worker(cfg, p)[1] == 1  # a GPU worker may: it tolerates the taint anyway


def test_an_instance_type_the_catalog_lacks_warns():
    odd = {"node.kubernetes.io/instance-type": "g4ad.xlarge"}
    assert worker(selector=odd) == (None, 0, ["instance-type-unknown"])
    assert worker(selector=odd, gpus=1) == (None, 1, ["eks-gpu", "instance-type-unknown", "gpu-fit-unchecked"])
    assert worker(selector={"node.kubernetes.io/instance-type": "c6i.xlarge"})[2] == []  # in the catalog: no warning


def test_weights_that_fit_the_gpus_pass():
    assert worker(selector={"node.kubernetes.io/instance-type": "g6.12xlarge"}, gpus="all", size=20 * 10**9)[1] == 4


def test_a_gpu_ray_selection_passes_the_eks_refusals():
    cfg, p = plan_of(accelerator="gpu")
    preflight.refusals(cfg, p, False)  # M4b ruling 34: gpu-on-eks is gone for Ray

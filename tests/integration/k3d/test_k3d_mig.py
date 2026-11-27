"""[eks] partition on the real scheduler and KubeRay (spec 2026-11-09), for $0 and with no GPU: for this module the
k3d node advertises a fake MIG slice, nvidia.com/mig-1g.5gb, in its status capacity (as a device plugin would; the
kubelet copies it to allocatable), and it is removed after. The echo app with `partition = "mig-1g.5gb"` plans (the
node read passes and the card counts the slices), deploys and serves, its worker asking the slice; a profile no node
offers is refused partition-not-offered at plan."""

from __future__ import annotations

import dataclasses
import time

import pytest

from gpubox import config
from gpubox.config import APP_FILE
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.eks import render
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import check_smoke, deploy, full_plan, get
from tests.integration.k3d.test_k3d_down import down, nothing_left

pytestmark = pytest.mark.network

FAKE = "nvidia.com/mig-1g.5gb"


@pytest.fixture(scope="module", autouse=True)
def mig_node(k3d_cluster):
    """The session's k3d node offering 2 x FAKE, until the module ends."""
    kh.node_capacity(k3d_cluster, kh.K3D_NODE, {FAKE: 2})
    try:
        end = time.monotonic() + 60
        while ((kh.node(k3d_cluster, kh.K3D_NODE) or {}).get("status", {}).get("allocatable") or {}).get(FAKE) != "2":
            assert time.monotonic() < end, f"the kubelet didn't copy {FAKE} to allocatable within 60 s"
            time.sleep(1)
        yield
    finally:
        kh.node_capacity(k3d_cluster, kh.K3D_NODE, {FAKE: None})


def partitioned(d, part: str) -> None:
    cfg = config.load_app(d / APP_FILE)
    assert cfg.eks is not None
    (d / APP_FILE).write_text(
        config.dump_app(dataclasses.replace(cfg, eks=dataclasses.replace(cfg.eks, partition=part)))
    )


def test_a_worker_asking_the_slice_schedules_and_serves(echo, approve_plan):
    cluster, _home, d, dep = echo
    partitioned(d, "mig-1g.5gb")
    doc = full_plan(d)
    rs = next(r["request"] for r in doc["requests"] if r["kind"] == "rayservice")
    worker = rs["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]
    assert worker["containers"][0]["resources"]["limits"][FAKE] == "1"
    assert render.GPU not in worker["containers"][0]["resources"]["limits"]
    line = next(w["message"] for w in doc["warnings"] if w["code"] == "eks-partition")
    assert "2 on the cluster's schedulable nodes" in line, line
    kh.k3d_pull(images.engine("ray-cuda").uri)  # the head's and the worker's image, before pods-scheduled's wait
    deploy(doc, approve_plan)
    check_smoke(dep)
    pods = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=worker")["items"]
    assert [p["spec"]["containers"][0]["resources"]["requests"][FAKE] for p in pods] == ["1"]
    assert pods[0]["status"]["phase"] == "Running" and pods[0]["spec"]["nodeName"] == kh.K3D_NODE
    down(dep, approve_plan)
    nothing_left(cluster, dep)


def test_a_profile_no_node_offers_is_refused_at_plan(echo):
    _cluster, _home, d, _dep = echo
    partitioned(d, "mig-2g.10gb")
    with pytest.raises(GpuboxError) as e:
        full_plan(d)
    assert e.value.code == "partition-not-offered", e.value
    assert f"the nodes offer {FAKE}" in e.value.cause and "the NVIDIA GPU Operator" in e.value.fix

"""The EKS render on the real KubeRay CRD (M4 plan Task 3, Step 5): a server-side dry run, through the product's
runner (KUBECONFIG set to the harness's kubeconfig for these calls only), validates every field of a blank app's and
a model app's manifests, and creates nothing. No image is pulled."""

from __future__ import annotations

import pytest

from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.ship import bundle as bundles
from gpubox.targets.eks import kube, render
from gpubox.targets.sagemaker.render import Extra
from gpubox.templates.render import render_app
from tests.harness import kube_harness as kh

pytestmark = pytest.mark.network

DEP = "echo-a1b2c3"
TINY = ("hf-internal-testing/tiny-random-bert", "f171d7baecaf37b5da5a3616d8833b9969753535")  # a test fixture model


@pytest.fixture
def k(k3d_ns, monkeypatch):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    return kube.Kube(cluster.admin_context, kh.NAMESPACE)


# [weights.<name>] (part C): a repo fetched by its own init container into the `extra` emptyDir
EXTRA = Extra("bert", TINY[0], TINY[1], (("config.json", 1), ("vocab.txt", 1)), ())


@pytest.mark.parametrize(
    ("model", "extras"), [("", ()), (TINY[0], ()), ("", (EXTRA,))], ids=["blank", "model", "weights"]
)
def test_the_real_crd_accepts_the_render_and_the_dry_run_creates_nothing(k, tmp_path, model, extras):
    cfg = AppConfig(DEP, "echo", model, "", "custom", TargetName.EKS, eks=EksConfig(k.context, k.namespace), v=3)
    render_app(tmp_path)
    fetch = {"revision": TINY[1], "files": ["config.json", "vocab.txt"]} if model else None
    m = render.manifests(
        cfg,
        image=images.engine("ray-cpu").uri,
        bundle=bundles.build(tmp_path / "app"),
        env={},
        fetch=fetch,
        extras=extras,
    )
    render.lint(m, DEP, k.namespace)
    k.apply(m, dry_run=True)  # server-side, strict field validation: an unknown or mistyped field fails here
    for kind in ("configmap", "rayservice"):
        assert k.items(kind, f"gpubox/deployment={DEP}") == []
    m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]["containers"][0]["bogus"] = 1
    with pytest.raises(GpuboxError) as e:  # the same dry run does check the fields
        k.apply(m, dry_run=True)
    assert e.value.code == "kubectl-failed" and "ValidationError(RayService.spec" in e.value.cause

"""gpubox expose against a real RayService (k3d, KubeRay): the printed internal-NLB Service passes the API server's own
validation (`kubectl apply --dry-run=server`, so nothing is made and nothing here ever reaches AWS), its selector picks
the deployment's real Serve pods, and the ALB's backend is the real Serve Service on the port it serves."""

from __future__ import annotations

import json

import pytest
import yaml

from gpubox.targets.eks import expose, render
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import NS, deploy, full_plan, get

pytestmark = pytest.mark.network


def test_the_internal_nlb_manifest_is_accepted_and_selects_the_serve_pods(echo, approve_plan):
    cluster, _home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    out = expose.for_deployment(dep, expose.Kind.NLB, False)
    assert (out.namespace, out.context) == (NS, cluster.admin_context)
    (svc,) = [x for x in yaml.safe_load_all(out.text()) if x]
    svc["spec"]["loadBalancerSourceRanges"] = ["10.0.0.0/8"]  # what the person fills in; the API server checks its form
    r = kh.kubectl(cluster, "apply", "--dry-run=server", "--filename=-", namespace=NS, input=json.dumps(svc).encode())
    assert b"(server dry run)" in r.stdout, r.stdout
    assert (
        get(cluster, "service", f"--field-selector=metadata.name={svc['metadata']['name']}")["items"] == []
    )  # none made
    selector = ",".join(f"{k}={v}" for k, v in svc["spec"]["selector"].items())
    pods = get(cluster, "pod", f"--selector={selector}")["items"]
    real = get(cluster, "service", render.serve_service(dep))["spec"]["selector"]
    assert pods and all(p["status"]["phase"] == "Running" for p in pods), selector
    assert real["ray.io/serve"] == svc["spec"]["selector"]["ray.io/serve"]  # the label KubeRay's own Service selects by
    port = {p["port"] for p in get(cluster, "service", render.serve_service(dep))["spec"]["ports"]}  # the real Service
    assert svc["spec"]["ports"][0]["targetPort"] in port and render.SERVE_PORT in port


def test_an_unfilled_source_range_is_refused_by_the_api_server(echo, approve_plan):
    cluster, _home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    (svc,) = [x for x in yaml.safe_load_all(expose.for_deployment(dep, expose.Kind.NLB, False).text()) if x]
    r = kh.kubectl(
        cluster,
        "apply",
        "--dry-run=server",
        "--filename=-",
        namespace=NS,
        input=json.dumps(svc).encode(),
        check=False,
    )
    assert r.returncode != 0 and b"must be a valid CIDR" in r.stderr, r.stderr

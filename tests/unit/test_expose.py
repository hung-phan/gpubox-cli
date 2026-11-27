"""gpubox expose: the printed manifests (parsed, not matched as text), the refusals, and that nothing is applied."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.ledger import Ledger
from gpubox.targets.eks import expose, render
from tests.unit.test_eks_preflight import FIELDS

DEP = "echo-a1b2c3"
NS = FIELDS["namespace"]
LB = expose.LB
ALB = expose.ALB


def docs(kind=expose.Kind.NLB, internet_facing=False) -> list[dict]:
    text = expose.Exposure(DEP, NS, "ctx", kind, internet_facing).text()
    return [d for d in yaml.safe_load_all(text) if d]


def text(kind=expose.Kind.NLB, internet_facing=False) -> str:
    return expose.Exposure(DEP, NS, "ctx", kind, internet_facing).text()


def test_the_default_is_an_internal_nlb_with_tls_health_and_the_serve_pods():
    (svc,) = docs()
    assert svc["kind"] == "Service" and svc["spec"]["type"] == "LoadBalancer"
    assert svc["metadata"]["namespace"] == NS
    ann = svc["metadata"]["annotations"]
    assert ann[f"{LB}scheme"] == "internal"
    assert ann[f"{LB}ssl-ports"] == "443" and svc["spec"]["ports"][0]["port"] == 443
    assert svc["spec"]["ports"][0]["targetPort"] == render.SERVE_PORT
    assert ann[f"{LB}healthcheck-path"] == "/-/healthz"
    assert svc["spec"]["loadBalancerSourceRanges"] == [expose.CIDR]
    assert svc["spec"]["selector"] == {"gpubox/deployment": DEP, "ray.io/serve": "true"}
    assert svc["metadata"]["labels"]["gpubox/deployment"] == DEP
    assert "0.0.0.0/0" not in text() and "internet-facing" not in docs()[0]["metadata"]["annotations"].values()


def test_an_alb_is_internal_by_default_https_only_and_fronts_the_real_serve_service():
    cls_params, cls, ing = docs(expose.Kind.ALB)
    assert cls_params["spec"]["scheme"] == "internal"
    assert ing["spec"]["ingressClassName"] == cls["metadata"]["name"]
    ann = ing["metadata"]["annotations"]
    assert ann[f"{ALB}scheme"] == "internal"
    assert json.loads(ann[f"{ALB}listen-ports"]) == [{"HTTPS": 443}]
    assert ann[f"{ALB}healthcheck-path"] == "/-/healthz"
    assert ann[f"{ALB}inbound-cidrs"] == expose.CIDR and f"{ALB}auth-type" not in ann
    backend = ing["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]
    assert backend == {"name": render.serve_service(DEP), "port": {"number": render.SERVE_PORT}}
    assert "0.0.0.0/0" not in text(expose.Kind.ALB)


def test_internet_facing_alb_needs_auth_redirects_to_https_and_warns():
    *_, ing = docs(expose.Kind.ALB, True)
    ann = ing["metadata"]["annotations"]
    assert ann[f"{ALB}scheme"] == "internet-facing"
    assert json.loads(ann[f"{ALB}listen-ports"]) == [{"HTTP": 80}, {"HTTPS": 443}]
    assert ann[f"{ALB}ssl-redirect"] == "443"
    assert ann[f"{ALB}auth-type"].startswith("<")  # unfilled, the controller refuses it: closed, not open
    assert ann[f"{ALB}wafv2-acl-arn"] == expose.WAF
    out = text(expose.Kind.ALB, True)
    assert f"# {ALB}auth-idp-oidc:" in out and f"# {ALB}auth-idp-cognito:" in out and "0.0.0.0/0" not in out
    assert "# WARNING: INTERNET-FACING. Anyone on the internet" in out


def test_internet_facing_nlb_warns_that_it_cannot_authenticate():
    out = text(expose.Kind.NLB, True)
    (svc,) = docs(expose.Kind.NLB, True)
    assert svc["metadata"]["annotations"][f"{LB}scheme"] == "internet-facing"
    assert "WARNING: INTERNET-FACING" in out and "An NLB cannot authenticate" in out
    assert svc["spec"]["loadBalancerSourceRanges"] == [expose.CIDR]


@pytest.mark.parametrize("kind", list(expose.Kind))
@pytest.mark.parametrize("facing", [False, True])
def test_every_variant_says_what_it_needs_bills_removes_and_that_the_api_has_no_auth(kind, facing):
    head = text(kind, facing).split("\n---\n")[0]
    assert all(line.startswith("#") for line in head.splitlines())
    for need in (
        "did not apply it",
        "AWS Load Balancer Controller",
        "EKS Auto Mode",
        "Bills:",
        "kubectl --context ctx apply -f expose.yaml",
        "kubectl --context ctx delete -f expose.yaml",
        "`gpubox down` does NOT delete",
        "NO authentication of its own",
        "<...>",
    ):
        assert need in head, need


def ledger(dep: str, target: str = "eks") -> None:
    state.put_deployment(dep, {"target": target, "state": "serving"})
    Ledger(state.ledger_path(dep)).append(
        "header", deployment=dep, target="eks", plan_hash="0" * 64, command="deploy", **FIELDS
    )


def run(home, *args):
    return CliRunner().invoke(app, ["expose", *args], env={"HOME": str(home), "COLUMNS": "400"})


def test_the_command_prints_the_manifest_and_json_wraps_it(gpubox_home):
    ledger(DEP)
    r = run(gpubox_home, "-d", DEP, "--alb")
    assert r.exit_code == 0, r.stderr
    assert [d["kind"] for d in yaml.safe_load_all(r.stdout) if d] == ["IngressClassParams", "IngressClass", "Ingress"]
    j = json.loads(run(gpubox_home, "-d", DEP, "--json").stdout)
    assert j["command"] == "expose" and j["manifest"] == text()


def test_both_kinds_at_once_is_a_usage_error(gpubox_home):
    ledger(DEP)
    assert run(gpubox_home, "-d", DEP, "--nlb", "--alb").exit_code == 2


@pytest.mark.parametrize("target", ["sagemaker", "bedrock", "eks-training"])
def test_other_targets_are_refused_with_the_reason(gpubox_home, target):
    state.put_deployment(DEP, {"target": target, "state": "serving"})
    r = run(gpubox_home, "-d", DEP, "--json")
    assert r.exit_code != 0
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "not-for-target" and "EKS" in err["cause"]
    if target == "sagemaker":
        assert "InvokeEndpoint" in err["cause"]


def test_a_deployment_never_deployed_is_refused(gpubox_home):
    state.put_deployment(DEP, {"target": "eks", "state": "initialized"})
    assert json.loads(run(gpubox_home, "-d", DEP, "--json").stdout)["error"]["code"] == "not-deployed"


def test_an_sglang_deployment_is_refused(gpubox_home):
    ledger(DEP)
    led = Ledger(state.ledger_path(DEP))
    for step in ("intent", "created"):
        led.append(step, resource_kind="statefulset", name=render.rayservice_name(DEP))
    assert json.loads(run(gpubox_home, "-d", DEP, "--json").stdout)["error"]["code"] == "expose-sglang"

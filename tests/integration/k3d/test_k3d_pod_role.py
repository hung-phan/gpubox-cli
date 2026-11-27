"""pod_role's kube parts on the session's k3d cluster (no image is pulled: the probe stays gated): ready, as
apply_objects calls it after the ServiceAccount's apply, makes the plan's probe pod, binds a token to it and trades it
at eks-auth, which refuses a token no EKS cluster issued (InvalidTokenException, at once), and deletes the probe after;
down's sweep of a killed apply's probe takes only that deployment's. The eks-auth call is the admin test profile's (the
read-only one may not call it); it writes nothing. The cluster tier proves the trade that works and the apply_objects
hook (test_first_deploy.py)."""

from __future__ import annotations

import secrets
import time
from pathlib import Path

import boto3
import pytest

from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.eks import kube as eks_kube, pod_role, ship as eks_ship, workload
from tests.harness import kube_harness as kh, testenv
from tests.spike import sm
from tests.unit.test_eks_s3 import CFG, DEP, SA

pytestmark = pytest.mark.network
OTHER = "other-a1b2c3"


@pytest.fixture
def k(k3d_ns, gpubox_home, monkeypatch):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    return eks_kube.Kube(cluster.admin_context, kh.NAMESPACE)


def account(name: str) -> dict:
    return {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": name}}


def gone(k, name: str, wait_s: float = 60) -> bool:
    end = time.monotonic() + wait_s
    while k.get("pod", name) is not None:
        if time.monotonic() > end:
            return False
        time.sleep(1)
    return True


def test_ready_makes_the_plan_s_probe_trades_its_token_and_deletes_it(k, tmp_path, monkeypatch):
    if reason := testenv.missing(("GPUBOX_AWS_PROFILE",), sm.AWS_CONFIG, sm.AWS_CREDENTIALS):
        pytest.skip(reason)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(sm.AWS_CONFIG))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(sm.AWS_CREDENTIALS))
    role = pod_role.PodRole.of(
        CFG, account="000000000000", region=sm.REGION, bucket="b", cluster="gpubox-none", namespace=kh.NAMESPACE
    )
    roles = role.requests(pod_role.Live())
    sa = {"kind": "serviceaccount", "name": SA, "action": "create", "api": "kubectl:apply", "request": account(SA)}
    plan = {"deployment": DEP, "cluster_arn": f"arn:aws:eks:{sm.REGION}:000000000000:cluster/gpubox-none"}
    plan |= {"namespace": kh.NAMESPACE, "account": "000000000000", "requests": [sa, *roles]}
    pod_role.lint(plan)
    probe = pod_role.probe_of(plan)
    assert probe is not None
    k.apply([account(SA)])
    session = boto3.Session(profile_name=sm.ADMIN_PROFILE, region_name=sm.REGION)
    try:
        with pytest.raises(GpuboxError) as e:
            pod_role.PodRoles(plan, Ledger(tmp_path / "l.ndjson"), session=session).ready(k)
        assert e.value.code == "pod-identity-not-ready" and "InvalidToken" in e.value.cause, e.value
        assert gone(k, probe["name"])  # ready's finally
    finally:
        k.delete("serviceaccount", SA)


def test_down_s_sweep_deletes_a_left_probe_of_this_deployment_only(k):
    mine, theirs = pod_role.probe_pod(DEP, SA), pod_role.probe_pod(OTHER, f"gpubox-{OTHER}")
    k.apply([account(SA), account(f"gpubox-{OTHER}")])
    k.apply([mine, theirs])
    try:
        pod_role.drop_probes(k, DEP)
        assert gone(k, mine["metadata"]["name"])
        assert k.get("pod", theirs["metadata"]["name"]) is not None
        pod_role.drop_probes(k, DEP)  # none left: nothing to do
    finally:
        k.delete("pod", theirs["metadata"]["name"])
        k.delete("serviceaccount", SA)
        k.delete("serviceaccount", f"gpubox-{OTHER}")


def test_down_s_delete_of_a_role_already_gone_names_no_stranger(tmp_path, monkeypatch):
    """IAM's answer for a role that isn't there (a down after a manual cleanup), read with the read-only profile:
    the policy and the role count as deleted, and neither is a stranger."""
    if reason := testenv.missing(("GPUBOX_AWS_RO_PROFILE",), sm.AWS_CONFIG, sm.AWS_CREDENTIALS):
        pytest.skip(reason)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(sm.AWS_CONFIG))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(sm.AWS_CREDENTIALS))
    dep = f"gone-{secrets.token_hex(3)}"
    plan = {"deployment": dep, "cluster_arn": f"arn:aws:eks:{sm.REGION}:000000000000:cluster/gpubox-none"}
    plan |= {"command": "down", "plan_hash": "0" * 64, "context": "c", "cluster_server": "s", "cluster_ca_sha256": "0"}
    plan["namespace"] = kh.NAMESPACE
    ledger = Ledger(tmp_path / "l.ndjson")
    workload.record(ledger, plan)
    roles = pod_role.PodRoles(plan, ledger, session=boto3.Session(profile_name=sm.RO_PROFILE, region_name=sm.REGION))
    names = pod_role.names(dep)
    for kind in (pod_role.POLICY, pod_role.ROLE):  # what a killed apply recorded
        ledger.append("intent", resource_kind=kind, name=names[kind])
    for kind in (pod_role.POLICY, pod_role.ROLE):
        assert roles.delete({"kind": kind, "name": names[kind]}) is None
    assert [(r["kind"], r["resource_kind"]) for r in ledger.records()[3:]] == [
        ("deleted", pod_role.POLICY),
        ("deleted", pod_role.ROLE),
    ]


def test_the_guards_that_need_no_call(monkeypatch):
    """plan_of before any read without the account and stack; a PodRoles whose session went missing."""
    if reason := testenv.missing(("GPUBOX_AWS_RO_PROFILE",), sm.AWS_CONFIG, sm.AWS_CREDENTIALS):
        pytest.skip(reason)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(sm.AWS_CONFIG))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(sm.AWS_CREDENTIALS))
    session = boto3.Session(profile_name=sm.RO_PROFILE, region_name=sm.REGION)  # no client is made
    with pytest.raises(ValueError, match="account and stack"):
        pod_role.plan_of(CFG, eks_ship.PodIdentity(None, None, None), session, sm.REGION, "arn")
    roles = pod_role.PodRoles({"deployment": DEP, "cluster_arn": "arn"}, Ledger(Path("unused")), session=session)
    roles.session = None
    with pytest.raises(ValueError, match="has a session"):
        roles.client("iam")

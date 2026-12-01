"""T2 ($0, IAM only): pod_role.PodRoles' resumed and refused writes against real IAM answers, under the admin test
profile, on a cluster that isn't there (no EKS cluster is needed: its association calls fail as a real ClientError).
In order: a first apply makes the role and its policy, then the association's create fails (the apply's AWS error);
PodRole.read of the role with its policy gone; a resumed apply finds the role made (EntityAlreadyExists), puts its trust
back and fails at the association again; once the role lacks gpubox's deployment tag, the apply refuses it
(pod-role-foreign) and down's delete leaves it; down's association delete fails on the missing cluster. The role is
tagged with the run (gpubox:app=test-<run>) and the reaper's Pod Identity marker, and deleted at the end (else the
reaper's)."""

import contextlib
import json
import secrets

import pytest

from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.eks import pod_role
from tests.integration.aws import t2 as harness
from tests.reaper import reap

NS = "gpubox-test"
OTHER_TRUST = {  # a trust that isn't the plan's (no sts:TagSession): the resumed apply puts the plan's back
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "pods.eks.amazonaws.com"}, "Action": "sts:AssumeRole"}],
}


@pytest.mark.aws
def test_pod_roles_resume_refuse_a_foreign_role_and_name_the_aws_failures(t2, tmp_path):
    run = harness.run_id("test")
    dep, cluster = f"{run}-{secrets.token_hex(3)}", f"gpubox-none-{secrets.token_hex(3)}"
    cfg = AppConfig(dep, run, "org/m", "0" * 40, "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3)
    role = pod_role.PodRole.of(
        cfg, account=t2.account, region=harness.REGION, bucket="b", cluster=cluster, namespace=NS
    )
    plan = {
        "deployment": dep,
        "cluster_arn": f"arn:aws:eks:{harness.REGION}:{t2.account}:cluster/{cluster}",
        "namespace": NS,
        "account": t2.account,
        "requests": role.requests(pod_role.Live()),
    }
    ledger = Ledger(tmp_path / "l.ndjson")
    pins = {"context": "ctx", "cluster_server": "https://127.0.0.1:1", "cluster_ca_sha256": "0" * 64, "namespace": NS}
    ledger.append(
        "header",
        deployment=dep,
        target="eks",
        plan_hash="0" * 64,
        command="deploy",
        cluster_arn=plan["cluster_arn"],
        **pins,
    )
    roles = pod_role.PodRoles(plan, ledger, session=t2.admin)
    iam, n = t2.admin.client("iam"), pod_role.names(dep)
    name = n[pod_role.ROLE]
    try:
        with pytest.raises(GpuboxError) as e:
            roles.apply()
        assert "write the Pod Identity pod-identity-association" in e.value.cause, e.value
        iam.tag_role(RoleName=name, Tags=[{"Key": reap.TEST_ROLE[0], "Value": reap.TEST_ROLE[1]}])
        assert iam.get_role_policy(RoleName=name, PolicyName=pod_role.POLICY_NAME)["PolicyDocument"]

        iam.delete_role_policy(RoleName=name, PolicyName=pod_role.POLICY_NAME)
        live = role.read(t2.admin, None)
        assert live.role is not None and live.policy is None

        iam.update_assume_role_policy(RoleName=name, PolicyDocument=json.dumps(OTHER_TRUST))
        with pytest.raises(GpuboxError) as e:
            roles.apply()  # the role's create finds it made: reused, its trust put back, then the association again
        assert "pod-identity-association" in e.value.cause, e.value
        assert iam.get_role(RoleName=name)["Role"]["AssumeRolePolicyDocument"] == role.doc["trust_policy"]

        iam.untag_role(RoleName=name, TagKeys=["gpubox:deployment"])
        with pytest.raises(GpuboxError) as e:
            roles.apply()
        assert e.value.code == "pod-role-foreign", e.value
        assert roles.delete({"kind": pod_role.ROLE, "name": name}) == {"kind": pod_role.ROLE, "name": name}
        assert iam.get_role(RoleName=name)["Role"]  # left as it is

        with pytest.raises(GpuboxError) as e:
            roles.delete({"kind": pod_role.ASSOCIATION, "name": n[pod_role.ASSOCIATION]})
        assert "delete the Pod Identity pod-identity-association" in e.value.cause, e.value
    finally:
        with contextlib.suppress(iam.exceptions.NoSuchEntityException):
            iam.delete_role_policy(RoleName=name, PolicyName=pod_role.POLICY_NAME)
        with contextlib.suppress(iam.exceptions.NoSuchEntityException):
            iam.delete_role(RoleName=name)

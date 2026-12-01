"""tests/harness/foreign_eks.py's pure parts: the team profile block, the kubeconfigs and the admin's objects."""

from pathlib import Path

from gpubox.targets.eks import preflight
from tests.harness import foreign_eks as fe, kube_harness as kh

ARN = "arn:aws:eks:us-east-1:123456789012:cluster/foreign-eks-0a1b2c3d"


def test_the_profile_block_is_added_once_and_removed_whole():
    mine = "[profile a]\ncredential_process = x\n"
    once = fe.with_profile(mine, "arn:aws:iam::123456789012:role/r", "a")
    assert once.startswith(mine) and once.count(fe.BEGIN) == 1
    assert "[profile foreign-eks-team]\nrole_arn = arn:aws:iam::123456789012:role/r\nsource_profile = a\n" in once
    again = fe.with_profile(once, "arn:aws:iam::123456789012:role/s", "a")
    assert again.count(fe.BEGIN) == 1 and "role/s" in again and "role/r" not in again
    assert fe.without_profile(again) == mine
    assert fe.with_profile("[profile a]", "r", "a").startswith("[profile a]\n" + fe.BEGIN)


def test_the_kubeconfig_names_the_cluster_by_its_arn_on_the_loopback_forward():
    doc = fe.kubeconfig(ARN, "abc.gr7.us-east-1.eks.amazonaws.com", "Q0E=", 4321, "p", Path("/c"), "gpubox-test")
    (cluster,) = doc["clusters"]
    assert cluster["name"] == ARN == doc["current-context"] == doc["contexts"][0]["name"]
    assert cluster["cluster"]["server"] == "https://127.0.0.1:4321"
    assert cluster["cluster"]["tls-server-name"] == "abc.gr7.us-east-1.eks.amazonaws.com"
    assert doc["contexts"][0]["context"]["namespace"] == "gpubox-test"
    exec_ = doc["users"][0]["user"]["exec"]
    assert "foreign-eks-0a1b2c3d" in exec_["args"]
    assert {"name": "AWS_CONFIG_FILE", "value": "/c"} in exec_["env"]
    assert {"name": "AWS_PROFILE", "value": "p"} in exec_["env"]
    assert "namespace" not in fe.kubeconfig(ARN, "h", "c", 1, "p", Path("/c"), None)["contexts"][0]["context"]


def test_the_team_role_holds_exactly_the_rights_eks_md_lists_and_the_quota_is_private_only():
    ns, quota, role, binding = fe.objects("0a1b2c3d")
    assert ns["metadata"]["name"] == kh.NAMESPACE
    assert quota["spec"]["hard"] == {"services.loadbalancers": "0", "services.nodeports": "0"}
    granted = {
        (v, r + ("." + g if g else "") if "/" not in r else r)
        for rule in role["rules"]
        for g in rule["apiGroups"]
        for r in rule["resources"]
        for v in rule["verbs"]
    }
    assert granted == {*preflight.RIGHTS, *preflight.RIGHTS_S3}
    assert binding["subjects"] == [{"kind": "Group", "name": fe.TEAM_GROUP, "apiGroup": "rbac.authorization.k8s.io"}]
    assert binding["roleRef"]["name"] == role["metadata"]["name"]
    assert {o["metadata"].get("namespace", kh.NAMESPACE) for o in (quota, role, binding)} == {kh.NAMESPACE}


def test_delete_takes_only_the_pod_identity_roles_that_trust_this_cluster():
    def role(name, arn):
        cond = {"StringEquals": {"aws:RequestTag/eks-cluster-arn": arn}}
        return {"RoleName": name, "AssumeRolePolicyDocument": {"Statement": [{"Condition": cond}]}}

    roles = [role("gpubox-eks-app-1", ARN), role("gpubox-eks-app-2", ARN + "x"), role("other", ARN)]
    assert fe.pod_roles(roles, ARN) == ["gpubox-eks-app-1"]
    assert fe.pod_roles(roles, None) == []

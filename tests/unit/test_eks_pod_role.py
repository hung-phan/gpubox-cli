"""S3 mode's own Pod Identity on a gpubox-made cluster (pod_role; human 2026-11-15, trial 15 A1 option 1): the ship
mode lets a missing association through there, the plan's three requests against what IAM holds and the probe pod a
write adds, their refusals and lint, the card line, a training run's scope, down's order and lint, the lifecycle plans that carry none, and the reaper's rule for the roles a
test deploy made. Pure, or on real files in a temp HOME; the cluster tier makes them for real
(tests/integration/hyperpod/test_first_deploy.py). Every account here is the twelve-zero placeholder."""

import dataclasses

import boto3
import pytest

from gpubox import ids, state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.eks import pod_role, ship as eks_ship, teardown
from gpubox.targets.eks.plan import lifecycle as deployed_plan
from gpubox.targets.sagemaker import bootstrap
from tests.reaper import reap
from tests.unit.test_eks_s3 import ACCOUNT, ARN, BUCKET, CFG, DEP, NS, REGION, SA, SHA, STACK, s3_deployed

ROLE = f"gpubox-eks-{DEP}"


def role_of(cfg=CFG) -> pod_role.PodRole:
    return pod_role.PodRole.of(cfg, account=ACCOUNT, region=REGION, bucket=BUCKET, cluster="c", namespace=NS)


def live_role(r: pod_role.PodRole, *, dep: str = DEP, trust: dict | None = None) -> dict:
    tags = ids.aws_tags("app", dep) if dep else []
    return {"RoleName": ROLE, "Arn": r.arn, "AssumeRolePolicyDocument": trust or r.doc["trust_policy"], "Tags": tags}


def actions(reqs: list[dict]) -> list[tuple[str, str, str]]:
    return [(x["kind"], x["action"], x["api"]) for x in reqs]


def test_on_a_gpubox_made_cluster_no_association_yet_is_no_refusal():
    """`creates`: the deploy makes it, so neither pod-identity-missing nor the unread warning; another role's is
    still refused: gpubox never takes over an association it didn't make."""
    assert eks_ship.PodIdentity(ACCOUNT, STACK, False).mode("s3", ARN, creates=True) == ("s3", None)
    assert eks_ship.PodIdentity(ACCOUNT, STACK, None).mode(None, ARN, creates=True) == ("s3", None)
    with pytest.raises(GpuboxError) as e:
        eks_ship.PodIdentity(ACCOUNT, STACK, False).mode("s3", ARN)
    assert e.value.code == "pod-identity-missing"
    with pytest.raises(GpuboxError) as e:
        eks_ship.PodIdentity(ACCOUNT, STACK, "theirs").mode("s3", ARN, creates=True)
    assert e.value.code == "pod-identity-missing" and "theirs" in e.value.cause


def test_the_role_is_exactly_what_bootstrap_print_eks_prints():
    r = role_of()
    weights, extras = bootstrap.eks_reads(CFG)
    assert weights == f"weights/org--m/{SHA}" and extras == []
    assert r.doc == bootstrap.eks_print(ACCOUNT, REGION, BUCKET, "c", NS, DEP, weights, extras)
    assert r.arn == f"arn:aws:iam::{ACCOUNT}:role/{ROLE}"


def test_a_first_deploy_plans_the_three_creates_tagged_as_gpubox_s():
    r = role_of()
    reqs = r.requests(pod_role.Live())
    assert actions(reqs) == [
        ("iam-role", "create", "iam:CreateRole"),
        ("iam-role-policy", "create", "iam:PutRolePolicy"),
        ("pod-identity-association", "create", "eks:CreatePodIdentityAssociation"),
        ("pod", "create", pod_role.PROBE_API),  # made and deleted within the apply: the plan shows it
    ]
    assert [x["name"] for x in reqs] == [ROLE, f"{ROLE}/gpubox-model-read", SA, f"{SA}-identity-probe"]
    role, policy, assoc, probe = (x["request"] for x in reqs)
    assert probe == pod_role.probe_pod(DEP, SA) and probe["spec"]["schedulingGates"]
    assert role["AssumeRolePolicyDocument"] == r.doc["trust_policy"] and role["Tags"] == ids.aws_tags("app", DEP)
    assert policy["PolicyDocument"] == r.doc["permissions_policy"]
    assert assoc == {
        "clusterName": "c",
        "namespace": NS,
        "serviceAccount": SA,
        "roleArn": r.arn,
        "tags": pod_role.tag_map(ids.aws_tags("app", DEP)),
    }
    pod_role.lint({"deployment": DEP, "cluster_arn": ARN, "namespace": NS, "account": ACCOUNT, "requests": reqs})
    note = r.note(True)
    assert note["code"] == "pod-identity-role" and f"bundles/eks/{DEP}/*, weights/org--m/{SHA}*" in note["message"]
    assert f"writes only jobs/{DEP}/;" in r.note(False)["message"] and "probe" not in r.note(False)["message"]
    assert f"{SA}-identity-probe" in note["message"] and "never runs" in note["message"] and "bills" in note["message"]
    assert "down deletes" in note["message"]


def test_a_training_run_s_role_writes_its_runs_prefix_as_bootstrap_print_says():
    """eks-training (human 2026-11-16, Option 1 for runs): bootstrap print --eks's train scope, runs/<id>/."""
    cfg = dataclasses.replace(CFG, target=TargetName.EKS_TRAINING)
    r = role_of(cfg)
    weights, extras = bootstrap.eks_reads(cfg)
    assert r.doc == bootstrap.eks_print(ACCOUNT, REGION, BUCKET, "c", NS, DEP, weights, extras, train=True)
    assert f"writes only runs/{DEP}/;" in r.note(False)["message"]


def test_a_redeploy_keeps_what_matches_and_updates_what_moved():
    """A new pinned revision updates the policy (human 2026-11-15: no admin re-run); a changed trust updates it."""
    r = role_of()
    same = pod_role.Live(live_role(r), r.doc["permissions_policy"], True)
    assert [a for _, a, _ in actions(r.requests(same))] == ["none", "none", "none"]
    moved = role_of(dataclasses.replace(CFG, revision="a" * 40))
    assert actions(moved.requests(same))[1] == ("iam-role-policy", "update", "iam:PutRolePolicy")
    trust = pod_role.Live(live_role(r, trust={"Version": "2012-10-17", "Statement": []}), None, True)
    assert [a for _, a, _ in actions(r.requests(trust))] == ["update", "create", "none", "create"]  # and its probe


def test_a_same_named_role_gpubox_didnt_make_is_refused_unless_an_admin_bound_it():
    r = role_of()
    with pytest.raises(GpuboxError) as e:
        r.requests(pod_role.Live(live_role(r, dep="")))
    assert e.value.code == "pod-role-foreign" and ROLE in e.value.cause
    with pytest.raises(GpuboxError):
        r.requests(pod_role.Live(live_role(r, dep="other-a1b2c3"), association=False))
    assert r.requests(pod_role.Live(live_role(r, dep=""), association=True)) == []  # bootstrap print's, kept


@pytest.mark.parametrize(
    "tamper",
    [
        {"name": "gpubox-eks-other"},
        {"request": {"RoleName": "admin"}},
        {"request": {"clusterName": "c", "namespace": NS, "serviceAccount": SA, "roleArn": "arn:aws:iam::1:role/x"}},
        {"kind": "pod", "request": pod_role.probe_pod("other-a1b2c3", "gpubox-other-a1b2c3")},
        {"kind": "pod", "name": "gpubox-other-identity-probe"},
    ],
)
def test_lint_refuses_a_plan_naming_another_role_or_association(tamper):
    reqs = role_of().requests(pod_role.Live())
    i = 2 if "clusterName" in tamper.get("request", {}) else 3 if tamper.get("kind") == "pod" else 0
    reqs[i] = {**reqs[i], **tamper}
    with pytest.raises(GpuboxError) as e:
        pod_role.lint({"deployment": DEP, "cluster_arn": ARN, "namespace": NS, "account": ACCOUNT, "requests": reqs})
    assert e.value.code == "lint"


def test_lint_refuses_a_write_without_its_probe_and_a_probe_without_a_write():
    reqs = role_of().requests(pod_role.Live())
    base = {"deployment": DEP, "cluster_arn": ARN, "namespace": NS, "account": ACCOUNT}
    for bad in (reqs[:3], [{**x, "action": "none"} for x in reqs[:3]] + reqs[3:]):
        with pytest.raises(GpuboxError) as e:
            pod_role.lint({**base, "requests": bad})
        assert e.value.code == "lint" and "probe" in e.value.cause


def test_ready_waits_for_nothing_when_the_plan_wrote_nothing(tmp_path):
    r = role_of()
    reqs = r.requests(pod_role.Live(live_role(r), r.doc["permissions_policy"], True))
    assert [x["kind"] for x in reqs] == list(pod_role.names(DEP))  # nothing written: no probe
    plan = {"deployment": DEP, "cluster_arn": ARN, "namespace": NS, "account": ACCOUNT, "requests": reqs}
    pod_role.lint(plan)
    roles = pod_role.PodRoles(plan, Ledger(tmp_path / "l.ndjson"), session=boto3.Session(region_name=REGION))
    assert roles.ready(kube=None) is None  # pyrefly: ignore[bad-argument-type]  no kubectl call is made


def test_down_deletes_the_association_then_the_policy_then_the_role_last(gpubox_home, tmp_path):
    plan = s3_deployed(tmp_path)
    led = Ledger(state.ledger_path(DEP))
    for kind, name in pod_role.names(DEP).items():
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    reqs = teardown.down_requests(led.replay(), DEP)
    assert [(r["kind"], r["api"]) for r in reqs] == [
        ("serviceaccount", "kubectl:delete"),
        ("configmap", "kubectl:delete"),
        ("pod-identity-association", "eks:DeletePodIdentityAssociation"),
        ("iam-role-policy", "iam:DeleteRolePolicy"),
        ("iam-role", "iam:DeleteRole"),
    ]
    teardown.lint(reqs, DEP)
    with pytest.raises(GpuboxError):
        teardown.lint([{**reqs[-1], "name": "gpubox"}], DEP)  # never another role
    with pytest.raises(GpuboxError):
        teardown.lint([{**reqs[-1], "api": "kubectl:delete"}], DEP)
    # a lifecycle plan carries none of them: stop and idle touch only the cluster
    last = {**plan, "requests": [*plan["requests"], *role_of().requests(pod_role.Live())]}
    kept = {"requests": deployed_plan.records(last, DEP)}
    assert not pod_role.planned(kept) and pod_role.probe_of(kept) is None


def test_the_reaper_takes_a_role_a_marked_test_deploy_made_and_no_other():
    arn = "arn:aws:iam::123456789012:role/"
    names = ("gpubox-eks-first-0a1b2c", "gpubox-eks-prod-a1b2c3", "gpubox-eks-copy-3d4e5f")
    roles = [{"RoleName": n, "Arn": arn + n} for n in names]
    tags = {
        names[0]: {"gpubox:app": "first", "gpubox:deployment": "first-0a1b2c"},
        names[1]: {"gpubox:app": "prod", "gpubox:deployment": "prod-a1b2c3"},  # not a test's: unmarked
        names[2]: {"gpubox:app": "copy", "gpubox:deployment": "first-0a1b2c"},  # the tag on another name: never
    }
    marked = {"first-0a1b2c", "copy-3d4e5f"}
    assert [i["name"] for i in reap.test_roles(roles, tags, set(), None, marked)[0]] == [names[0]]
    assert reap.test_roles(roles, tags, set(), "r1", marked) == ([], [])  # a run's own sweep: only its tagged ones

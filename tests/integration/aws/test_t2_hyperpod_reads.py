"""T2, $0: the lookup's real read-only calls in the test account (M4c ruling 40): every page of ListClusters and each
DescribeCluster, then EKS DescribeCluster, with no HyperPod cluster orchestrating a made-up EKS ARN; nothing is
written. The DescribeCluster calls reach every HyperPod cluster in the account (other teams' too): read-only, and the
test asserts, prints and records nothing about them (review M18)."""

import pytest

from gpubox.targets import aws_session
from gpubox.targets.eks import hyperpod
from gpubox.targets.sagemaker import aws as sm_aws
from tests.harness import testenv
from tests.integration.aws import t2 as harness

pytestmark = [pytest.mark.aws, pytest.mark.aws_instances(0)]


def test_reads_find_nothing_for_an_unknown_eks_arn(t2):
    if reason := harness.missing(("GPUBOX_AWS_RO_PROFILE",)):
        pytest.skip(reason)
    profile = testenv.get("GPUBOX_AWS_RO_PROFILE")  # AWS_CONFIG_FILE: the copy (t2.setup)
    got = sm_aws.caller(aws_session.source_session(profile, harness.REGION), harness.REGION)["Account"]
    assert got == harness.ACCOUNT, "identity pin failed: the read-only profile isn't in the test account"
    arn = f"arn:aws:eks:{harness.REGION}:{harness.ACCOUNT}:cluster/gpubox-no-such-cluster"
    hp, notes = hyperpod.lookup(arn, profile)
    assert hp is None and notes == []  # EKS DescribeCluster's ResourceNotFound is an optional read: no note


def test_pin_refuses_a_hyperpod_cluster_that_is_gone_and_files_the_consent_failure(t2):
    """M4c final review I2: a plan whose hyperpod_arn names no cluster in the test account (DescribeCluster's
    ResourceNotFound, read-only) is refused identity-mismatch before any write, and the approval's consent phase fails
    with it in the events (target.pin_consent, as KubeConsent.pinned runs it)."""
    from gpubox import state
    from gpubox.errors import GpuboxError
    from gpubox.events import Emitter, read_events
    from gpubox.targets.eks import target

    got = t2.admin.client("sts").get_caller_identity()["Account"]
    assert got == harness.ACCOUNT, "identity pin failed"
    dep = "pin-t2-gone-0a1b2c"
    plan = {
        "deployment": dep,
        "plan_hash": "1" * 64,
        "command": "deploy",
        "cluster_arn": f"arn:aws:eks:{harness.REGION}:{harness.ACCOUNT}:cluster/gpubox-no-such-cluster",
        "hyperpod_arn": f"arn:aws:sagemaker:{harness.REGION}:{harness.ACCOUNT}:cluster/zz0000000000",
    }
    state.dep_dir(dep).mkdir(parents=True, exist_ok=True)
    emit = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        target.pin_consent(plan, emit)
    assert (e.value.cls, e.value.code) == ("preflight", "identity-mismatch") and "is gone" in e.value.cause, e.value
    assert e.value.emitted
    (ev,) = [x for x in read_events(state.events_path(dep)) if x["phase"] == "consent"]
    assert ev["status"] == "failed" and ev["error"]["code"] == "identity-mismatch", ev

"""T2: the operator role's Application Auto Scaling writes are tag-scoped (spec 9.7: an untagged foreign scalable
target is denied), and since 0.7-draft its reads of a container's Environment and of log events are scoped to
gpubox-* names (final review item 7: a foreign Model and a foreign log group are denied). IAM's policy simulator runs against the role's real attached policy, with the context keys each
request carries, on a made-up scalable-target ARN: nothing is created, and no foreign resource is touched. A
registration that sends gpubox:app is allowed on any SageMaker target, and the test pins that recorded residual
(RESIDUAL). A standalone TagResource is refused, in the simulator and for real (on the made-up ARN, where nothing
exists to tag). The real calls on gpubox's own tagged target, arm_scaling's tagged registration included, run as the
operator in test_t2_deploy.py. Cost: $0."""

import pytest
from botocore.exceptions import ClientError

from gpubox.targets.sagemaker.aws import read_stack
from tests.integration.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"
FOREIGN = (
    f"arn:aws:application-autoscaling:{harness.REGION}:{harness.ACCOUNT}:scalable-target/"
    "0000000000000000000000000000000000ff"
)  # made up, shaped like a real ID: nothing exists there
CHANGES = (
    "application-autoscaling:RegisterScalableTarget",
    "application-autoscaling:DeregisterScalableTarget",
    "application-autoscaling:PutScalingPolicy",
    "application-autoscaling:DeleteScalingPolicy",
    "application-autoscaling:PutScheduledAction",
    "application-autoscaling:DeleteScheduledAction",
)
TAG = "application-autoscaling:TagResource"
# The recorded residual, allowed on purpose on ANY SageMaker target when the request sends gpubox:app: arm_scaling's
# tagged RegisterScalableTarget. IAM can't tell a new target from a foreign one (no resource-ID condition key), so a
# tagged registration can set a foreign target's bounds (spec 9.7's third documented exception, interfaces 7
# "Scaling writes").
RESIDUAL = ("application-autoscaling:RegisterScalableTarget",)
# TagResource has no application-autoscaling:service-namespace key (Service Authorization Reference), so
# ScalingCreateTagged never matches a standalone one, even with gpubox:app: Task 8 Step 24's run (2026-10-11) saw the
# simulator and a real call refuse it. So a foreign target can't be tagged into scope. The TagResource check of
# arm_scaling's tagged registration passes (test_t2_deploy.py).
TAG_ALONE = {TAG: "implicitDeny"}
# The actions Task 8 Step 24's real run showed AWS can't authorize by tag, kept on "*" in ScalingUntaggedBroadening
# next to AutoScalingCallerCheck (a documented broadening, spec 9.7). Empty: that run needed none.
BROADENED: tuple[str, ...] = ()


def _ctx(**keys: str) -> list[dict]:
    base = {"application-autoscaling:service-namespace": "sagemaker", "application-autoscaling:scalable-dimension": DIM}
    return [
        {"ContextKeyName": k, "ContextKeyValues": [v], "ContextKeyType": "string"} for k, v in {**base, **keys}.items()
    ]


def _decisions(t2, actions: tuple[str, ...], context: list[dict], resource: str = FOREIGN) -> dict[str, str]:
    role = read_stack(t2.admin, "gpubox", harness.REGION).role_arn
    out = t2.admin.client("iam", config=harness.SIMULATOR).simulate_principal_policy(
        PolicySourceArn=role, ActionNames=list(actions), ResourceArns=[resource], ContextEntries=context
    )
    return {r["EvalActionName"]: r["EvalDecision"] for r in out["EvaluationResults"]}


SM = f"arn:aws:sagemaker:{harness.REGION}:{harness.ACCOUNT}"
LOGS = f"arn:aws:logs:{harness.REGION}:{harness.ACCOUNT}:log-group"
# Made up, shaped like real ARNs: another team's Model and IC (DescribeModel returns its Environment, where tokens
# usually sit) and another service's log group. Nothing is created or read: the simulator only decides.
SCOPED_READS = {
    ("sagemaker:DescribeModel",): (f"{SM}:model/gpubox-t2-iam-000000-0a1b2c3d", f"{SM}:model/ds-team-ft-7"),
    ("sagemaker:DescribeInferenceComponent",): (
        f"{SM}:inference-component/gpubox-t2-iam-000000",
        f"{SM}:inference-component/ds-team-ic",
    ),
    ("logs:FilterLogEvents", "logs:DescribeLogStreams"): (
        f"{LOGS}:/aws/sagemaker/InferenceComponents/gpubox-t2-iam-000000:*",
        f"{LOGS}:/aws/lambda/payments:*",
    ),
}
# GetLogEvents is authorized on the log-stream ARN, and IAM's simulator can't evaluate that ARN when the group name has
# a "/" in it: it answers implicitDeny even for logs:* on "*" (seen 2026-10-12, with a custom policy). So the test
# makes the real call as the operator, on made-up groups that don't exist: an allowed call gets
# ResourceNotFoundException, a denied one AccessDeniedException, and nothing is read either way.
GET_LOG_EVENTS = (
    ("/aws/sagemaker/Endpoints/gpubox-t2-iam-000000", "ResourceNotFoundException"),
    ("/aws/sagemaker/InferenceComponents/gpubox-t2-iam-000000", "ResourceNotFoundException"),
    ("/aws/lambda/gpubox-t2-iam-foreign-000000", "AccessDeniedException"),
)
# Each on a foreign resource of its own type: the simulator denies an ARN of another type even under "*".
# DescribeLogGroups takes no resource ARN, so it's asked on "*".
ACCOUNT_WIDE = {
    "sagemaker:DescribeEndpoint": f"{SM}:endpoint/ds-team-endpoint",
    "sagemaker:DescribeEndpointConfig": f"{SM}:endpoint-config/ds-team-config",
    "logs:DescribeLogGroups": "*",
}


@pytest.mark.aws
@pytest.mark.xdist_group("iam-sim")  # one worker for the simulator-heavy tests (t2.SIMULATOR)
def test_reads_of_environments_and_log_events_are_scoped_to_gpubox_names(t2):
    """Final review item 7, with IAM's policy simulator on the operator role's real policy (Cost: $0)."""
    for actions, (ours, foreign) in SCOPED_READS.items():
        assert set(_decisions(t2, actions, [], ours).values()) == {"allowed"}, (actions, ours)
        assert set(_decisions(t2, actions, [], foreign).values()) == {"implicitDeny"}, (actions, foreign)
    op = harness.operator("t2-iam-000000")
    for group, code in GET_LOG_EVENTS:
        with pytest.raises(ClientError) as raised:
            op.client("logs").get_log_events(logGroupName=group, logStreamName="AllTraffic/i-0", limit=1)
        assert raised.value.response["Error"]["Code"] == code, (group, raised.value.response["Error"])
    # The quota count reads every endpoint and its config, and the log group listing is account-wide.
    for action, resource in ACCOUNT_WIDE.items():
        assert _decisions(t2, (action,), [], resource) == {action: "allowed"}, (action, resource)
    # The stack is read with the human's source profile: the operator role has no DescribeStacks at all.
    stack = f"arn:aws:cloudformation:{harness.REGION}:{harness.ACCOUNT}:stack/gpubox/x"
    assert _decisions(t2, ("cloudformation:DescribeStacks",), [], stack) == {
        "cloudformation:DescribeStacks": "implicitDeny"
    }


@pytest.mark.aws
@pytest.mark.xdist_group("iam-sim")  # one worker for the simulator-heavy tests (t2.SIMULATOR)
def test_scaling_writes_are_tag_scoped(t2):
    # (a) gpubox's own: changes to a target tagged gpubox:app.
    ours = _decisions(t2, CHANGES, _ctx(**{"aws:ResourceTag/gpubox:app": "test-x"}))
    assert set(ours.values()) == {"allowed"}, ours
    # (b) an untagged foreign scalable target: no change goes through (a mistyped stop or down can't reach it), and no
    # tag but gpubox:app can be put on it.
    foreign = _decisions(t2, CHANGES, _ctx())
    foreign.update(_decisions(t2, (TAG,), _ctx(**{"aws:RequestTag/team": "x"})))
    assert {a for a, d in foreign.items() if d == "allowed"} == set(BROADENED), foreign
    # (c) the recorded residual: a registration that sends gpubox:app, i.e. arm_scaling's. The simulator can't tell
    # this made-up ARN from a new target, so it's allowed by deliberate request. Denied here would mean arm_scaling
    # breaks. A standalone TagResource that sends gpubox:app stays refused (TAG_ALONE).
    tagged = _decisions(t2, (*RESIDUAL, TAG), _ctx(**{"aws:RequestTag/gpubox:app": "test-x"}))
    assert tagged == {**dict.fromkeys(RESIDUAL, "allowed"), **TAG_ALONE}, tagged
    # (d) the same standalone TagResource for real, as the operator: refused by IAM before any lookup. The ARN is made
    # up, so even an allowed call would find nothing to tag.
    op = harness.operator("t2-iam-000000")
    with pytest.raises(ClientError) as refused:
        op.client("application-autoscaling").tag_resource(ResourceARN=FOREIGN, Tags={"gpubox:app": "test-x"})
    assert refused.value.response["Error"]["Code"] == "AccessDeniedException", refused.value.response["Error"]

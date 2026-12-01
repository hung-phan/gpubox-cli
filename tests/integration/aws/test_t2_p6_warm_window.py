"""Test 10.2-3 (spike S4 again, on gpubox's own code): 1 x ml.c6i.xlarge, about 45 min, about $0.17. A deploy with
warm = "15m", approved with `gpubox approve` on a TTY: the shortest window gpubox allows, with no test-only knob (C9,
D4; Task 23 amends the spec's 10 min, since a scheduled action lands 1-20 s late, PS9, and S4's 32 s). A reader (the
operator role by name, as gpubox invoke calls) invokes every 30 s;
copies still reach 0 by the window's end + 5 min, the scalable target's MaxCapacity is 0 and a scaling activity's
cause names the window, the instance goes within 20 min after, and a later invoke gets 400. The apply ran under the
session policy (C9, M-7): it is on, the ledger records the digest of the policy the apply's own operator session was
assumed with, that is the policy built for this deployment, and a session under it is refused a write on a sibling
deployment's name that the role alone allows. down deletes both window actions itself, once the IC is gone (M-11),
and the hold's end the deploy put (human, 2026-10-17: min copies 1 until done plus the 15 min idle tail, which is this
window's own 15 min, so the deploy puts the window again from done when its end would come first)."""

import calendar
import json
import threading
import time

import pytest
from botocore.exceptions import ClientError

from gpubox import state
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.consent import Approval
from gpubox.invoke.sagemaker import RUNTIME
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import aws, render, session_policy
from tests.integration.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"
DENIED = {"AccessDeniedException", "AccessDenied"}


def _sibling_ic(op, dep: str) -> str:
    """CreateInferenceComponent on a sibling's name (<dep>-x-d4e5f6) and a missing endpoint: the role alone allows it
    (a not-found answer, nothing made); the session policy names this deployment only, so it refuses it."""
    name = f"gpubox-{dep}-x-d4e5f6"
    try:
        op.client("sagemaker").create_inference_component(
            InferenceComponentName=name,
            EndpointName=name,
            VariantName="AllTraffic",
            Specification={
                "ModelName": f"{name}-00000000",
                "ComputeResourceRequirements": {"MinMemoryRequiredInMb": 1024},
            },
            RuntimeConfig={"CopyCount": 1},
        )
    except ClientError as e:
        return e.response["Error"]["Code"]
    return "allowed"


def _assert_session_policy_in_force(dep: str) -> None:
    """C9, M-7: the apply's own operator session (the deploy's, in another process) was assumed with this
    deployment's session policy: the ledger's header records its digest (LedgeredWriter.record_plan, from what operator_assume
    sent STS), and it is the digest of the policy built for this deployment, never "off". A session under that policy
    (connect_operator for the approved plan, plan.json) is refused a sibling's write that the role alone allows."""
    assert session_policy.ENABLED, "the session policy is off: S8's committed evidence says it ships on"
    approved = state.last_plan(dep) or {}
    approval = Approval(dep, approved["plan_hash"], via="approve", at="2026-10-15T10:00:00.000Z")
    op = aws.connect_operator(UserConfig.load(), approved, approval)
    # with the pin: the approved plan's instance type
    built = session_policy.build(
        dep,
        bucket=op.stack.bucket,
        account=harness.ACCOUNT,
        region=harness.REGION,
        instance_type=approved.get("instance_type"),
    )
    header = Ledger(state.ledger_path(dep)).replay().header or {}
    assert (header.get("command"), header.get("session_policy")) == ("deploy", aws.policy_digest(built)), header
    assert op.session_policy == aws.policy_digest(built)
    assert _sibling_ic(op, dep) in DENIED


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "the CLI files the deploy and down plans and gpubox approve renders each again: the shared hero weights' and "
        "bundle's create or reuse actions are hashed, which another test's stage or down changes between the two "
        "renders (plan-changed)"
    ),
)
def test_the_window_ends_a_deployment_under_traffic(t2):
    if not render.WINDOW_ENABLED:
        pytest.skip("S4's pass isn't committed: the window ships off (fail-safe, Task 0's table)")
    dep, app_dir = t2.init_hero("warm")
    cfg = load_app(app_dir / APP_FILE)
    cfg.warm_s = 900  # warm = "15m" in gpubox.toml, as a user writes it
    harness.rewrite_app(app_dir, cfg)  # create-only write_app (R2): the edit replaces init's file
    stop = threading.Event()
    traffic_thread: threading.Thread | None = None
    try:
        doc = harness.plan("deploy", app_dir)
        assert (doc["warm_s"], doc["wake"]) == (900, "start")
        assert not [r for r in doc["requests"] if r["kind"] == "alarm"]  # no wake path (design 3.6)
        rc, out = t2.pty("deploy", "--dir", str(app_dir), timeout=2400)  # filed; the human types yes in gpubox approve
        assert rc == 0, out
        ready = harness.wait_event(dep, "scaling-armed", "succeeded", 60)
        warm_until = ready["detail"]["warm_until"]
        _assert_session_policy_in_force(dep)
        caller = harness.reader(dep).client("sagemaker-runtime", config=RUNTIME)  # one attempt per call (R66)
        codes: list[int] = []

        def traffic() -> None:
            while not stop.is_set():
                try:
                    caller.invoke_endpoint(
                        EndpointName=f"gpubox-{dep}",
                        InferenceComponentName=f"gpubox-{dep}",
                        ContentType="application/json",
                        CustomAttributes="route=/predict",
                        Body=json.dumps(harness.HERO_BODY),
                    )
                    codes.append(200)
                except ClientError as e:
                    codes.append(e.response["ResponseMetadata"]["HTTPStatusCode"])
                stop.wait(30)

        traffic_thread = threading.Thread(target=traffic, daemon=True)
        traffic_thread.start()
        end = calendar.timegm(time.strptime(warm_until[:19], "%Y-%m-%dT%H:%M:%S"))
        sm = t2.admin.client("sagemaker")
        while time.time() < end + 300:  # the window's end plus 5 min: well past the 60 s slack (S4: 32 s late)
            time.sleep(30)
        # Target tracking alone could idle a lightly used IC to 0 in about 15 min (M0 (b)), inside this bound. Only
        # the scheduled action sets MaxCapacity 0, and its activity's cause names it: those two prove the window did it.
        rid, aas = f"inference-component/gpubox-{dep}", t2.admin.client("application-autoscaling")
        target = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=DIM)[
            "ScalableTargets"
        ][0]
        assert target["MaxCapacity"] == 0, target
        acts = aas.describe_scaling_activities(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
        causes = [x.get("Cause", "") for x in acts["ScalingActivities"]]
        assert any(f"gpubox-{dep}-warm-until" in c for c in causes), causes
        ic = sm.describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert ic["RuntimeConfig"]["CurrentCopyCount"] == 0, ic["RuntimeConfig"]
        deadline = time.time() + 1200
        while time.time() < deadline:
            ep = sm.describe_endpoint(EndpointName=f"gpubox-{dep}")
            if (ep["ProductionVariants"] or [{}])[0].get("CurrentInstanceCount", 0) == 0:
                break
            time.sleep(30)
        else:
            raise AssertionError("the instance outlived the window by 20 min")
        stop.set()
        traffic_thread.join(120)
        assert 200 in codes  # traffic flowed during the window
        with pytest.raises(ClientError) as e:
            caller.invoke_endpoint(
                EndpointName=f"gpubox-{dep}",
                InferenceComponentName=f"gpubox-{dep}",
                ContentType="application/json",
                CustomAttributes="route=/predict",
                Body=json.dumps(harness.HERO_BODY),
            )
        assert e.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400  # Max 0 holds
        # The one-time actions persist after they fire (M-8, S8). down deletes them itself, by name, once the IC is
        # gone (M-11): the receipt lists each (delete() found it before its call, which a DeregisterScalableTarget
        # dropping them would not show), and each `deleted` comes after the IC's.
        rc, out = t2.pty("down", "--dir", str(app_dir), timeout=1800)
        assert rc == 0, out
        window = [f"gpubox-{dep}-warm-until", f"gpubox-{dep}-warm-until-2"]
        rec = json.loads(state.receipt_path(dep).read_text())
        mine = sorted(d["name"] for d in rec["deleted"] if d["kind"] == "scheduled-action")
        assert mine == [f"gpubox-{dep}-idle-from", *window], rec["deleted"]  # and the hold's end (2026-10-17)
        deleted = [
            (r["resource_kind"], r["name"]) for r in Ledger(state.ledger_path(dep)).records() if r["kind"] == "deleted"
        ]
        ic_at = deleted.index(("inference-component", f"gpubox-{dep}"))
        assert all(deleted.index(("scheduled-action", name)) > ic_at for name in window), deleted
        left = aas.describe_scheduled_actions(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
        assert left["ScheduledActions"] == [], left["ScheduledActions"]
    finally:
        stop.set()
        if traffic_thread is not None:
            traffic_thread.join(120)
        assert t2.reap(dep) == []

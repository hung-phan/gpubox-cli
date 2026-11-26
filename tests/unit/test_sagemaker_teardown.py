import dataclasses
import json
from datetime import datetime, timezone

import boto3
import pytest
from botocore.exceptions import ClientError

from gpubox import state, targets
from gpubox.config import APP_FILE, AppConfig, TargetName, UserConfig, write_app
from gpubox.consent import Approval
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ledger import Ledger
from gpubox.phases import FIX
from gpubox.ship.weights import MANIFEST
from gpubox.targets.blobs import blob_batches, blob_request, named_refs, split_blobs
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.apply import IC_DEADLINE_S
from gpubox.targets.sagemaker.aws import Aws, OperatorAws, Stack
from gpubox.targets.sagemaker.receipt import compute, endpoint_windows, instances_of, settle, update_hours
from gpubox.targets.sagemaker.render import validate
from gpubox.targets.sagemaker.target import SageMakerTarget, deployed_config
from gpubox.targets.sagemaker.teardown import (
    ENDPOINT_FIRST,
    SETTLE_FIRST,
    down,
    down_requests,
    ic_step,
    is_lineage,
    left_billing,
    lineage_warning,
    same_deployment,
    settle_bound_s,
    unaccounted,
    with_billing,
)
from gpubox.targets.sagemaker.writer import STUCK_IC, sends_delete, settling
from tests.harness.helpers import NO_AWS
from tests.unit.test_smoke_arming import session

DEP = "gliner2-base-v1-3fa9c2"
BUCKET = "gpubox-123456789012-us-east-1"
W = f"weights/fastino--gliner2-base-v1/{'f' * 40}/"
B = f"bundles/{'a' * 64}.tar.gz"
PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}


def deployed(tmp_path, path=None) -> Ledger:
    """A real ledger file, written the way apply writes it (a full deploy, scaling armed)."""
    led = Ledger(path or tmp_path / "ledger.ndjson")
    led.append(
        "header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    led.append("blob", bucket=BUCKET, prefix=W, content_hash="f" * 40, role="weights")
    led.append("blob", bucket=BUCKET, prefix=B, content_hash="a" * 64, role="bundle")
    for kind, name in [
        ("model", f"gpubox-{DEP}-0a1b2c3d"),
        ("endpoint-config", f"gpubox-{DEP}-1b2c3d4e"),
        ("endpoint", f"gpubox-{DEP}"),
        ("inference-component", f"gpubox-{DEP}"),
        ("scalable-target", f"inference-component/gpubox-{DEP}"),
        ("scaling-policy", f"gpubox-{DEP}-tt"),
        ("scaling-policy", f"gpubox-{DEP}-wake"),
        ("alarm", f"gpubox-{DEP}-wake-alarm"),
    ]:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    led.append("blob", bucket=BUCKET, prefix=W, content_hash="f" * 40, role="weights")  # a redeploy re-records it
    return led


def test_down_plan_is_the_ledger_in_teardown_order(tmp_path):
    reqs = down_requests(deployed(tmp_path).replay(), DEP)
    # The wake path goes first; target tracking and the scalable target stay until the IC and endpoint are gone, so
    # an idle copy still scales to zero if down stops early.
    assert [r["kind"] for r in reqs] == [
        "alarm",
        "scaling-policy",
        "inference-component",
        "endpoint",
        "scaling-policy",
        "scalable-target",
        "endpoint-config",
        "model",
        "log-group",
        "log-group",
        "bundle",
        "weights",
    ]
    assert reqs[1]["name"] == f"gpubox-{DEP}-wake" and reqs[4]["name"] == f"gpubox-{DEP}-tt"
    assert {r["action"] for r in reqs} == {"delete"}
    validate(reqs)
    assert reqs[8]["request"] == {"logGroupName": f"/aws/sagemaker/Endpoints/gpubox-{DEP}"}
    assert reqs[5]["request"]["ResourceId"] == f"inference-component/gpubox-{DEP}"


def test_down_plan_skips_what_the_ledger_says_is_gone(tmp_path):
    led = deployed(tmp_path)
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("endpoint", f"gpubox-{DEP}")]:
        led.append("deleted", resource_kind=kind, name=name)
    kinds = [r["kind"] for r in down_requests(led.replay(), DEP)]
    assert "alarm" not in kinds and "endpoint" not in kinds and kinds.count("log-group") == 2


def test_down_deletes_a_log_group_gpubox_made_once(tmp_path):
    """[logs]: apply records the groups it makes; down deletes each once, as the one SageMaker made."""
    led = deployed(tmp_path)
    group = f"/aws/sagemaker/Endpoints/gpubox-{DEP}"
    led.append("intent", resource_kind="log-group", name=group)
    led.append("created", resource_kind="log-group", name=group)
    names = [r["name"] for r in down_requests(led.replay(), DEP) if r["kind"] == "log-group"]
    assert sorted(names) == sorted(render.ResourceNames.of(DEP).log_groups)


def test_down_deletes_every_model_a_redeploy_left(tmp_path):
    """A redeploy keeps the old Model until down (Task 3): down deletes every Model and bundle the ledger recorded."""
    led = deployed(tmp_path)
    new_model, new_bundle = f"gpubox-{DEP}-9f8e7d6c", f"bundles/{'b' * 64}.tar.gz"
    led.append("blob", bucket=BUCKET, prefix=new_bundle, content_hash="b" * 64, role="bundle")
    led.append("intent", resource_kind="model", name=new_model)
    led.append("created", resource_kind="model", name=new_model)
    reqs = down_requests(led.replay(), DEP)
    assert [r["name"] for r in reqs if r["kind"] == "model"] == [f"gpubox-{DEP}-0a1b2c3d", new_model]
    assert [r["request"]["Prefix"] for r in reqs if r["kind"] == "bundle"] == [B, new_bundle]


def test_a_failed_down_says_what_still_bills(tmp_path):
    led = deployed(tmp_path)
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("scaling-policy", f"gpubox-{DEP}-wake")]:
        led.append("deleted", resource_kind=kind, name=name)  # down-stop-billing ran, then it stopped
    note = left_billing(led.replay(), PRICE)
    assert "$0.204/h" in note and "scale to zero is still armed" in note
    for kind, name in [
        ("scaling-policy", f"gpubox-{DEP}-tt"),
        ("scalable-target", f"inference-component/gpubox-{DEP}"),
    ]:
        led.append("deleted", resource_kind=kind, name=name)
    note = left_billing(led.replay(), PRICE)
    assert "$0.204/h" in note and "isn't armed" in note
    for kind, name in [("inference-component", f"gpubox-{DEP}"), ("endpoint", f"gpubox-{DEP}")]:
        led.append("deleted", resource_kind=kind, name=name)
    assert left_billing(led.replay(), PRICE) == ""


def test_a_failed_down_over_a_floor_of_1_or_more_says_it_bills_around_the_clock(tmp_path):
    """Final review lifecycle.0: `gpubox idle off`, warm, fixed N and auto with min 1 or more keep min copies at their
    floor, which nothing lowers before down's deletes: a down that stops early leaves the copy billing around the
    clock, never "released (about 27 min)", even with target tracking still armed."""
    led = deployed(tmp_path)
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("scaling-policy", f"gpubox-{DEP}-wake")]:
        led.append("deleted", resource_kind=kind, name=name)  # down-stop-billing ran, then it stopped
    for key, value in (("idle", "off"), ("min_copies", 2), ("scale_hold", "released")):
        led.append("setting", key=key, value=value)
    note = left_billing(led.replay(), PRICE)
    assert "$0.204/h" in note and "min copies 2" in note and "around the clock" in note, note
    assert "still armed" not in note and "27 min" not in note, note
    led.append("setting", key="min_copies", value=0)
    assert "scale to zero is still armed" in left_billing(led.replay(), PRICE)


def test_a_failed_down_of_a_stopped_warm_deployment_has_no_floor_billing(tmp_path):
    """Final re-review: a stop caps the target at 0 (Min 0 / Max 0), so a stopped warm deployment's recorded floor of 1
    keeps no copy up: a down that stops early never says it bills around the clock."""
    led = deployed(tmp_path)
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("scaling-policy", f"gpubox-{DEP}-wake")]:
        led.append("deleted", resource_kind=kind, name=name)
    for key, value in (("idle", "off"), ("min_copies", 1)):
        led.append("setting", key=key, value=value)
    led.append("plan", plan_hash="1" * 64, command="stop")
    note = left_billing(led.replay(), PRICE)
    assert "$0.204/h" in note and "around the clock" not in note and "min copies 1" not in note, note


def test_a_failed_down_carries_the_billing_note_in_its_cause_once(tmp_path):
    led = deployed(tmp_path)
    err = GpuboxError("teardown", "delete-timeout", "the endpoint was still there after 900 s", FIX["teardown"])
    once = with_billing(err, led, PRICE).cause
    assert once.startswith("the endpoint was still there after 900 s") and "scale to zero is still armed" in once
    assert with_billing(err, led, PRICE).cause == once  # a phase failure and the terminal path both pass through it
    assert err.fix == FIX["teardown"]  # the fix already says run gpubox down again
    assert "gpubox-" not in once and "123456789012" not in once  # events never carry names or account IDs


def test_only_a_creating_ic_goes_with_its_endpoint_and_an_updating_one_settles_first():
    """M0 (f): a Creating IC refuses DeleteInferenceComponent, and DeleteEndpoint is accepted and takes it along. An
    Updating one isn't taken along: SageMaker refused DeleteEndpoint with it associated ("Cannot delete endpoint with
    inference component associated", T2 2026-10-17: a down right after an auto scale-in to 0 copies, and one right
    after an update in place), so down waits for it to settle and deletes it before its endpoint."""
    steps = {s: ic_step(s) for s in ("Creating", "Updating", "InService", "Failed", "Deleting", None)}
    assert steps == {
        "Creating": "endpoint-first",
        "Updating": "settle",
        "InService": "delete",
        "Failed": "delete",
        "Deleting": "delete",  # delete() waits for "not found" and sends nothing while it is Deleting
        None: "delete",
    }
    assert set(STUCK_IC) == set(ENDPOINT_FIRST) | set(SETTLE_FIRST)  # the re-check's rule still covers both


def test_down_waits_for_an_updating_ic_as_long_as_its_update_may_run():
    """Audit render.1: an update in place runs the surge instance's launch, then the new copy's whole start (both
    startup timeouts, ruling R6), so down's settle bound is apply's own update wait read from the IC's Describe: a GPU
    vLLM copy's 3600 + 1200 + 1200 + 300 s, not one Ray startup timeout (2100 s). A Describe without its
    Specification gets the CPU launch and the default timeouts; the stuck-IC wait counts both default timeouts."""
    gpu = {
        "InferenceComponentStatus": "Updating",
        "Specification": {
            "StartupParameters": {
                "ModelDataDownloadTimeoutInSeconds": 1200,
                "ContainerStartupHealthCheckTimeoutInSeconds": 1200,
            },
            "ComputeResourceRequirements": {"NumberOfCpuCoresRequired": 1, "NumberOfAcceleratorDevicesRequired": 1},
        },
    }
    assert settle_bound_s(gpu) == 3600 + 1200 + 1200 + render.IC_MARGIN_S
    assert settle_bound_s({"InferenceComponentStatus": "Updating"}) == 600 + 2 * render.STARTUP_S + render.IC_MARGIN_S
    assert IC_DEADLINE_S == 2 * render.STARTUP_S + render.IC_MARGIN_S


def test_a_stuck_ic_is_deleted_only_once_it_settles_after_its_endpoint():
    """T2 (2026-10-12), twice: after DeleteEndpoint the stuck IC can outlive its endpoint. It went InService 2 min after
    the endpoint was gone, with its tags, and a DeleteInferenceComponent from the operator was then accepted; an
    earlier run's Delete, sent in that window, was refused AccessDenied. So the re-check sends no Delete while the IC
    is still Creating or Updating, sends one once it has settled, and tolerates a refusal until its deadline."""
    assert sends_delete({"InferenceComponentStatus": "Creating"}, rechecking=False)  # the usual path: Delete, then wait
    assert not sends_delete({"InferenceComponentStatus": "Creating"}, rechecking=True)  # the look again after a call
    assert not sends_delete({"InferenceComponentStatus": "Deleting"}, rechecking=False)
    for status in STUCK_IC:
        assert not sends_delete({"InferenceComponentStatus": status}, rechecking=False, endpoint_gone=True), status
    for status in ("InService", "Failed"):
        assert sends_delete({"InferenceComponentStatus": status}, rechecking=False, endpoint_gone=True), status
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}}, "Delete")
    busy_ = ClientError({"Error": {"Code": "ValidationException", "Message": "CREATE_IN_PROGRESS"}}, "Delete")
    invalid = ClientError({"Error": {"Code": "ValidationException", "Message": "bad name"}}, "Delete")
    assert settling(denied) and settling(busy_) and not settling(invalid)


def test_blobs_are_kept_while_another_model_references_them():
    """Review Focus 4 (the pure rule; the leases half is in test_leases.py, the wiring in the T2 deploy test)."""
    blobs = [blob_request("weights", BUCKET, W, DEP), blob_request("bundle", BUCKET, B, DEP)]
    now, other = datetime(2026, 10, 12, tzinfo=timezone.utc), "gpubox-other-dep-0a0a0a-1"
    drop, keep, _ = split_blobs(blobs, {other: {f"s3://{BUCKET}/{W}", "s3://other-bucket/x"}}, {}, DEP, now)
    assert [b["kind"] for b in drop] == ["bundle"] and [b["kind"] for b in keep] == ["weights"]
    drop, keep, _ = split_blobs(blobs, {}, {}, DEP, now)
    assert len(drop) == 2 and keep == []
    # An S3Prefix source names a prefix: one that covers this blob reads its objects too, so the blob stays.
    drop, keep, _ = split_blobs(blobs, {other: {f"s3://{BUCKET}/weights/fastino--gliner2-base-v1/"}}, {}, DEP, now)
    assert [b["kind"] for b in keep] == ["weights"] and [b["kind"] for b in drop] == ["bundle"]


def test_a_weights_prefix_loses_its_manifest_first():
    weights = blob_request("weights", BUCKET, W)
    files = [f"{W}config.json", f"{W}{MANIFEST}", f"{W}model.safetensors"]
    assert blob_batches(weights, files) == [[f"{W}{MANIFEST}"], [f"{W}config.json", f"{W}model.safetensors"]]
    many = [f"{W}shard-{i:05}.safetensors" for i in range(2500)]
    assert [len(b) for b in blob_batches(weights, [*many, f"{W}{MANIFEST}"])] == [1, 1000, 1000, 500]  # S3's cap
    bundle = blob_request("bundle", BUCKET, B)
    assert blob_batches(bundle, [B, f"{B}.partial"]) == [[B]]  # a bundle is its own key, never a sibling
    assert blob_batches(weights, []) == []


def test_the_sweep_reports_only_what_the_ledger_cannot_account_for():
    arn = "arn:aws:sagemaker:us-east-1:123456789012"
    target_arn = "arn:aws:application-autoscaling:us-east-1:123456789012:scalable-target/0ec1a2b3c4d5e6f7"
    mappings = [
        {"ResourceARN": f"{arn}:endpoint/gpubox-{DEP}"},  # a ledger resource the tag index still lists
        {"ResourceARN": target_arn},  # its ARN names no resource, but the ledger recorded it
        {"ResourceARN": f"{arn}:model/gpubox-{DEP}-77777777"},  # not in this down's requests
        {"ResourceARN": f"arn:aws:cloudwatch:us-east-1:123456789012:alarm:gpubox-{DEP}-wake-alarm"},
        {"ResourceARN": f"{arn}:notebook-instance/gpubox-{DEP}"},  # a kind gpubox never makes
        # audit 2026-11-17: every deploy makes these two, CreateLogGroup returns no ARN so the ledger holds no ARN
        # for them, and unread they were reported as foreign whenever the tag index still listed them after the down
        {"ResourceARN": f"arn:aws:logs:us-east-1:123456789012:log-group:/aws/sagemaker/Endpoints/gpubox-{DEP}:*"},
        {"ResourceARN": "arn:aws:logs:us-east-1:123456789012:log-group:/aws/sagemaker/Endpoints/gpubox-other"},
    ]
    known = {
        ("endpoint", f"gpubox-{DEP}"),
        ("alarm", f"gpubox-{DEP}-wake-alarm"),
        ("log-group", f"/aws/sagemaker/Endpoints/gpubox-{DEP}"),
    }
    assert unaccounted(mappings, known, {target_arn}) == [
        ("model", f"gpubox-{DEP}-77777777", f"{arn}:model/gpubox-{DEP}-77777777"),
        (None, f"gpubox-{DEP}", f"{arn}:notebook-instance/gpubox-{DEP}"),  # reported by ARN, never described
        # another deployment's group is read as a log group, so the sweep asks Describe instead of reporting it blind
        (
            "log-group",
            "/aws/sagemaker/Endpoints/gpubox-other",
            "arn:aws:logs:us-east-1:123456789012:log-group:/aws/sagemaker/Endpoints/gpubox-other",
        ),
    ]
    # SageMaker's lineage entities carry the endpoint's and IC's tags (the shapes Task 9's T2 run found). They're
    # summed up in one warning with no names or ARNs: free AWS metadata, not something foreign.
    lineage = [
        f"{arn}:context/gpubox-{DEP}-1791767496-aws-endpoint",
        f"{arn}:action/gpubox-{DEP}-1791767642-aws-inference-component",
    ]
    assert all(is_lineage(a) for a in lineage)
    assert not any(is_lineage(a) for a in (f"{arn}:training-job/gpubox-{DEP}", target_arn, f"{arn}:model/gpubox-x"))
    note = lineage_warning(6)
    assert (note["code"], note["count"]) == ("sagemaker-lineage", 6) and "not billed" in note["message"]
    assert "gpubox-" not in note["message"] and "arn:" not in note["message"]
    assert same_deployment(DEP, f"gpubox-{DEP}") and same_deployment(DEP, f"gpubox-{DEP}-0a1b2c3d")
    assert not same_deployment(DEP, f"gpubox-{DEP}0") and not same_deployment(DEP, "gpubox-gliner2-base-v1")


def _hero_model() -> dict:
    """The CreateModel request gpubox renders for the hero; DescribeModel echoes its PrimaryContainer back."""
    inp = render.Inputs(
        deployment="other-dep-0a0a0a",
        app="other",
        model="fastino/gliner2-base-v1",
        revision="f" * 40,
        instance_type="ml.c6i.xlarge",
        engine=images.for_instance("ml.c6i.xlarge"),
        bucket=BUCKET,
        runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
        weights_files=("model.safetensors",),
        bundle_sha256="a" * 64,
    )
    return next(r["request"] for r in render.deploy_requests(inp) if r["kind"] == "model")


def test_other_models_references_fail_closed():
    model = _hero_model()
    refs = {model["ModelName"]: {f"s3://{BUCKET}/{B}", f"s3://{BUCKET}/{W}"}}
    assert named_refs([model]) == refs
    gone = ClientError(
        {"Error": {"Code": "ValidationException", "Message": 'Could not find model "gpubox-other-dep-0a0a0a-1".'}},
        "DescribeModel",
    )
    assert named_refs([gone, model]) == refs  # removed while we listed
    for code in ("AccessDeniedException", "ThrottlingException"):
        denied = ClientError({"Error": {"Code": code, "Message": "not authorized"}}, "DescribeModel")
        # A Model gpubox couldn't read may still use the weights: down stops rather than delete them.
        with pytest.raises(ClientError) as raised:
            named_refs([model, denied])
        assert raised.value is denied


def test_receipt_prices_the_endpoint_window():
    recs = [
        {"kind": "created", "resource_kind": "endpoint", "ts": "2026-10-11T09:00:00.000Z"},
        {"kind": "created", "resource_kind": "model", "ts": "2026-10-11T09:00:05.000Z"},
        {"kind": "deleted", "resource_kind": "endpoint", "ts": "2026-10-11T09:30:00.000Z"},
    ]
    r = compute(DEP, recs, PRICE, instance_type="ml.c6i.xlarge")
    assert (r["endpoint_hours"], r["usd_upper_bound"]) == (0.5, 0.102)
    assert r["windows"] == [
        {"from": "2026-10-11T09:00:00.000Z", "to": "2026-10-11T09:30:00.000Z", "price_per_hour": PRICE}
    ]
    assert compute(DEP, recs, "unknown", instance_type=None)["usd_upper_bound"] is None


def test_each_endpoint_window_is_priced_at_the_rate_of_the_deploy_before_it(gpubox_home):
    """Audit 2026-10-22 finding 1: since d1 a deploy on another instance type replaces the endpoint inside the same
    ledger, so the old type's hours are priced at the old type's rate (record_plan's `price` on each deploy's record),
    never the newest plan's. A ledger from before deploys recorded a price prices every window at the passed rate."""
    from gpubox.targets.sagemaker.writer import LedgeredWriter

    g6 = {"usd": 1.1267, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    deploy = {
        "command": "deploy",
        "deployment": DEP,
        "target": "sagemaker",
        "account": "1" * 12,
        "region": "us-east-1",
        "plan_hash": "0" * 64,
        "price_per_hour": g6,
    }
    led = Ledger(state.ledger_path(DEP))
    LedgeredWriter(None, led).record_plan(deploy)
    led.append("intent", resource_kind="endpoint", name=f"gpubox-{DEP}")  # standing: the next deploy is no new ledger
    # a stop keeps the type: no price
    LedgeredWriter(None, led).record_plan({**deploy, "command": "stop", "plan_hash": "1" * 64})
    # the replace onto ml.c6i.xlarge
    LedgeredWriter(None, led).record_plan({**deploy, "plan_hash": "2" * 64, "price_per_hour": PRICE})
    header, intent, stop, replace = led.records()
    assert [r.get("price") for r in (header, stop, replace)] == [g6, None, PRICE]
    ep = {"resource_kind": "endpoint"}
    recs = [
        header,
        {**intent, "ts": "2026-10-11T00:00:00.000Z"},
        stop,  # no price: the g6 rate goes on through it
        replace,  # applied while the g6 endpoint stood; its delete and the new create follow (render._reconcile)
        {**ep, "kind": "deleted", "ts": "2026-10-11T10:00:00.000Z"},
        {**ep, "kind": "intent", "ts": "2026-10-11T10:00:00.000Z"},
        {**ep, "kind": "deleted", "ts": "2026-10-11T11:00:00.000Z"},
    ]
    r = compute(DEP, recs, PRICE, instance_type="ml.c6i.xlarge")
    assert (r["endpoint_hours"], r["usd_upper_bound"]) == (11.0, 11.471)  # 10 x 1.1267 + 1 x 0.204
    assert [w["price_per_hour"] for w in r["windows"]] == [g6, PRICE]
    old = [{k: v for k, v in x.items() if k != "price"} for x in recs]
    assert compute(DEP, old, PRICE, instance_type="ml.c6i.xlarge")["usd_upper_bound"] == 2.244  # 11 x 0.204, as before
    unpriced = [*recs[:3], {**replace, "price": "unknown"}, *recs[4:]]  # the new type has no rate: no bound
    assert compute(DEP, unpriced, PRICE, instance_type="ml.c6i.xlarge")["usd_upper_bound"] is None


def test_receipt_windows_open_at_the_endpoints_first_intent():
    """A kill or a botocore failure after AWS accepted CreateEndpoint leaves only `intent`; a resume adopts the
    endpoint and writes `created` later; down writes `deleted` either way. The bound covers all of it."""
    ep = {"resource_kind": "endpoint"}
    intent_only = [
        {**ep, "kind": "intent", "ts": "2026-10-01T09:00:00.000Z"},
        {**ep, "kind": "deleted", "ts": "2026-10-03T09:00:00.000Z"},
    ]
    r = compute(DEP, intent_only, PRICE, instance_type="ml.c6i.xlarge")
    assert (r["endpoint_hours"], r["usd_upper_bound"]) == (48.0, 9.792)
    created = [
        {**ep, "kind": "intent", "ts": "2026-10-01T09:00:00.000Z"},
        {**ep, "kind": "created", "ts": "2026-10-01T09:00:01.000Z"},
        {**ep, "kind": "deleted", "ts": "2026-10-01T10:00:00.000Z"},
    ]
    assert endpoint_windows(created, PRICE) == [
        {"from": "2026-10-01T09:00:00.000Z", "to": "2026-10-01T10:00:00.000Z", "price_per_hour": PRICE}
    ]
    adopted = [
        {**ep, "kind": "intent", "ts": "2026-10-01T09:00:00.000Z"},  # killed here; the resume adopts it
        {**ep, "kind": "created", "ts": "2026-10-01T09:30:00.000Z"},
        {**ep, "kind": "deleted", "ts": "2026-10-01T11:00:00.000Z"},
    ]
    assert endpoint_windows(adopted, PRICE) == [
        {"from": "2026-10-01T09:00:00.000Z", "to": "2026-10-01T11:00:00.000Z", "price_per_hour": PRICE}
    ]
    twice = [
        *created,
        {**ep, "kind": "intent", "ts": "2026-10-02T09:00:00.000Z"},
        {**ep, "kind": "created", "ts": "2026-10-02T09:00:01.000Z"},
    ]
    now = datetime(2026, 10, 2, 9, 30, tzinfo=timezone.utc)
    assert endpoint_windows(twice, PRICE, now) == [
        {"from": "2026-10-01T09:00:00.000Z", "to": "2026-10-01T10:00:00.000Z", "price_per_hour": PRICE},
        {"from": "2026-10-02T09:00:00.000Z", "to": "2026-10-02T09:30:00.000Z", "price_per_hour": PRICE},  # until now
    ]
    assert compute(DEP, twice, PRICE, instance_type="ml.c6i.xlarge", now=now)["endpoint_hours"] == 1.5


def test_receipt_rounds_up_so_it_stays_a_bound():
    ep = {"resource_kind": "endpoint"}
    brief = [
        {**ep, "kind": "created", "ts": "2026-10-01T09:00:00.000Z"},
        {**ep, "kind": "deleted", "ts": "2026-10-01T09:00:00.400Z"},
    ]
    r = compute(DEP, brief, PRICE, instance_type="ml.c6i.xlarge")
    assert (r["endpoint_hours"], r["usd_upper_bound"]) == (0.0002, 0.0001)  # 0.000111 h, $0.0000227: up, not to 0
    assert compute(DEP, [], PRICE, instance_type=None)["usd_upper_bound"] == 0.0  # no window, nothing billed
    assert "latest" in r["basis"] and "rate" in r["basis"]


def test_the_receipt_prices_a_ledger_that_cannot_split_its_ceiling_at_the_whole_ceiling():
    """A ledger from before `instance_base` can't tell the extra instance from the max instances, so the larger count
    runs all the time, as it always did (arm_scaling records the config's MaxInstanceCount as instance_ceiling)."""
    ep = {"resource_kind": "endpoint"}
    hour = [
        {**ep, "kind": "created", "ts": "2026-10-01T09:00:00.000Z"},
        {**ep, "kind": "deleted", "ts": "2026-10-01T10:00:00.000Z"},
    ]
    one = compute(DEP, hour, PRICE, instance_type="ml.c6i.xlarge")
    assert (one["instances"], one["usd_upper_bound"]) == (1, 0.204)  # no ceiling recorded: one instance, as before
    ceiling = [{"kind": "setting", "key": "instance_ceiling", "value": v} for v in (2, 3, 2)]
    old = compute(DEP, [*hour[:1], *ceiling, hour[1]], PRICE, instance_type="ml.c6i.xlarge")
    got = (old["endpoint_hours"], old["instances"], old["update_instances"], old["usd_upper_bound"])
    assert got == (1.0, 3, 0, 0.612)
    held = [{"kind": "setting", "key": "scale_hold", "value": "held-update", "ts": "2026-10-01T09:10:00.000Z"}]
    mixed = [*hour[:1], *held, *ceiling[:1], {"kind": "setting", "key": "instance_base", "value": 1}, *ceiling[1:]]
    assert instances_of(mixed) == (3, 0)  # one base for three ceilings: not provable
    assert instances_of([{"kind": "setting", "key": "instance_ceiling", "value": True}]) == (1, 0)  # not a count
    assert "latest" in old["basis"] and "rate" in old["basis"] and "can't tell" in old["basis"]


def setting(key, value, ts):
    return {"kind": "setting", "key": key, "value": value, "ts": ts}


def armed(ts, ceiling=2, base=1):
    return [setting("instance_ceiling", ceiling, ts), setting("instance_base", base, ts)]


EP = {"resource_kind": "endpoint"}


def window(ledger_between, minutes):
    """A one-instance CPU deploy (ceiling 2 = max 1 + the extra one), `minutes` long, with the records between."""
    return [
        {**EP, "kind": "intent", "ts": "2026-10-01T09:00:00.000Z"},
        *armed("2026-10-01T09:00:05.000Z"),
        *ledger_between,
        {**EP, "kind": "deleted", "ts": f"2026-10-01T{9 + minutes // 60:02d}:{minutes % 60:02d}:00.000Z"},
    ]


def test_trial_18s_deploy_never_updated_is_priced_at_its_one_instance():
    """First-user trial 18 (2026-11-16): one CPU deploy, max 1 copy, never updated, read '$0.0691 ... priced at most 2
    instances'. No update ran, so no extra instance could bill: one instance, over the window."""
    r = compute(DEP, window([], 10), PRICE, instance_type="ml.c6i.xlarge")
    assert (r["instances"], r["update_instances"], r["update_hours"]) == (1, 1, 0.0)
    assert (r["endpoint_hours"], r["usd_upper_bound"]) == (0.1667, 0.034)  # 10 min at $0.204/h, once, not twice
    assert instances_of(armed("2026-10-01T09:00:00.000Z", ceiling=1, base=1)) == (1, 0)  # no surge granted: no extra


def test_an_update_in_place_prices_the_extra_instance_over_its_span_and_an_hour_after():
    """The hold's `held-update` record opens the span, the next change of the hold closes it, an hour's tail follows
    (SageMaker frees the extra instance a while after), and the span stops at the window's end."""
    held = setting("scale_hold", "held-update", "2026-10-01T09:30:00.000Z")
    done = setting("scale_hold", "released", "2026-10-01T09:40:00.000Z")
    r = compute(DEP, window([held, done], 600), PRICE, instance_type="ml.c6i.xlarge")  # 10 h; the span 09:30-10:40
    assert (r["instances"], r["update_instances"], r["update_hours"]) == (1, 1, 1.1667)
    assert (r["endpoint_hours"], r["usd_upper_bound"]) == (10.0, 2.278)  # (1 x 10 h + 1 x 1h10) x $0.204
    cut = window([held, done], 70)  # the window ends at 10:10, before the tail does
    assert update_hours(cut, {"from": "2026-10-01T09:00:00.000Z", "to": "2026-10-01T10:10:00.000Z"}) == pytest.approx(
        2 / 3
    )
    again = window([held, done, setting("scale_hold", "held-update", "2026-10-01T09:45:00.000Z")], 600)
    whole = {"from": "2026-10-01T09:00:00.000Z", "to": "2026-10-01T19:00:00.000Z"}
    assert update_hours(again, whole) == 9.5  # two overlapping spans count once
    early = [setting("scale_hold", "held-update", "2026-10-01T08:00:00.000Z"), *window([], 60)]
    assert update_hours(early, whole) == 0  # a hold from before the window is another window's


def test_an_update_that_never_finished_runs_its_extra_instance_to_the_windows_end():
    held = setting("scale_hold", "held-update", "2026-10-01T09:30:00.000Z")
    r = compute(DEP, window([held], 120), PRICE, instance_type="ml.c6i.xlarge")  # deleted at 11:00
    assert (r["update_instances"], r["update_hours"]) == (1, 1.5)
    assert r["usd_upper_bound"] == 0.714  # (1 x 2 h + 1 x 1.5 h) x $0.204


def test_a_down_that_deleted_nothing_keeps_the_receipt_of_the_one_that_did():
    first = compute(
        DEP, [], PRICE, instance_type="ml.c6i.xlarge", deleted=[{"kind": "endpoint", "name": f"gpubox-{DEP}"}]
    )
    again = compute(DEP, [], PRICE, instance_type="ml.c6i.xlarge")
    kept, write = settle(again, first)
    assert not write and kept["deleted"] == first["deleted"]
    assert [w["code"] for w in kept["warnings"]] == ["already-down"] and first["warnings"] == []
    assert settle(first, None) == (first, True) and settle(again, None) == (again, True)
    assert settle(first, again) == (first, True)  # this down deleted something: its own receipt
    left = compute(DEP, [], PRICE, instance_type=None, leftovers=[{"kind": "log-group", "name": "/aws/x"}])
    assert settle(left, first) == (left, True)  # something is still there: say so


def test_a_down_that_deleted_nothing_reports_the_holders_s3_has_now():
    """T2 test_t2_vendored (2026-10-19): the first down kept the model prefix for two holders; one's lease went, and a
    second down kept it for the other alone, deleting nothing. Its receipt is the first down's, but `kept` is this
    down's own S3 reading, never the earlier holders, and receipt.json gets it; an unchanged `kept` writes nothing."""
    blob = {"kind": "model-dir", "name": "s3://b/bundles/models/x/"}
    both = [{**blob, "reason": "gpubox deployment a holds a lease on it; gpubox deployment b holds a lease on it"}]
    one = [{**blob, "reason": "gpubox deployment a holds a lease on it"}]
    first = compute(
        DEP, [], PRICE, instance_type="ml.c6i.xlarge", deleted=[{"kind": "endpoint", "name": "e"}], kept=both
    )
    rec, write = settle(compute(DEP, [], PRICE, instance_type="ml.c6i.xlarge", kept=one), first)
    assert write and rec["kept"] == one and rec["deleted"] == first["deleted"]
    again, write = settle(compute(DEP, [], PRICE, instance_type="ml.c6i.xlarge", kept=one), rec)
    assert not write and [w["code"] for w in again["warnings"]] == ["already-down"]  # once, however many downs


def test_an_endpoint_still_standing_runs_until_now():
    recs = [{"kind": "created", "resource_kind": "endpoint", "ts": "2026-10-11T09:00:00.000Z"}]
    now = datetime(2026, 10, 11, 10, 0, tzinfo=timezone.utc)
    assert endpoint_windows(recs, PRICE, now) == [
        {"from": "2026-10-11T09:00:00.000Z", "to": "2026-10-11T10:00:00.000Z", "price_per_hour": PRICE}
    ]
    assert compute(DEP, recs, PRICE, instance_type="ml.c6i.xlarge", now=now)["usd_upper_bound"] == 0.204


@pytest.fixture
def offline(gpubox_home, tmp_path, monkeypatch):
    """A deployed hero in a private HOME with no AWS credentials or config: any AWS call would fail."""
    for k in NO_AWS:  # container and web-identity credentials too (tests/conftest.py's offline_tier also clears them)
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    app = tmp_path / "hero"
    app.mkdir()
    cfg = AppConfig(
        deployment=DEP,
        app="hero",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="gliner2",
        target=TargetName.SAGEMAKER,
    )
    write_app(app / APP_FILE, cfg)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app)})
    deployed(tmp_path, state.ledger_path(DEP))
    last = {
        "command": "deploy",
        "model": cfg.model,
        "revision": "f" * 40,
        "template": cfg.template,
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": PRICE,
    }
    state.atomic_write_json(state.plan_path(DEP), last)
    return app, cfg


def test_down_plan_needs_no_aws_call_and_survives_a_deleted_app_dir(offline):
    app, cfg = offline
    doc = targets.make_plan("down", cfg, UserConfig.load(), region="us-east-1")
    assert (doc["account"], doc["region"], doc["instance_type"]) == ("123456789012", "us-east-1", "ml.c6i.xlarge")
    assert doc["price_per_hour"] == PRICE and doc["revision"] == "f" * 40
    assert [r["kind"] for r in doc["resources"]][:3] == ["alarm", "scaling-policy", "inference-component"]
    # spec 8.3: teardown always works from the ledger
    assert SageMakerTarget().config_for("down", DEP) == deployed_config(DEP)
    (app / APP_FILE).unlink()
    fallback = SageMakerTarget().config_for("down", DEP)
    assert fallback == deployed_config(DEP) and (fallback.model, fallback.template) == (cfg.model, cfg.template)
    again = targets.make_plan("down", fallback, UserConfig.load(), region="us-east-1")
    assert again["plan_hash"] == doc["plan_hash"]  # the UI's re-render and the CLI agree without gpubox.toml


def test_a_down_plan_after_a_finished_down_says_nothing_bills(offline):
    """First-user trial 21: `down --plan` on a deleted deployment said "stops $0.204/h". With no live endpoint or
    inference component it prices nothing, and says why the log groups (SageMaker may make them again) are listed."""
    _, cfg = offline
    led = Ledger(state.ledger_path(DEP))
    for r in led.replay().live():
        led.append("deleted", resource_kind=r.resource_kind, name=r.name)
    doc = targets.make_plan("down", cfg, UserConfig.load(), region="us-east-1")
    assert (doc["instance_type"], doc["price_per_hour"]) == (None, "unknown")
    assert [w["code"] for w in doc["warnings"]] == ["nothing-bills"]
    assert {r["kind"] for r in doc["resources"]} >= {"log-group"}
    from tests.unit.test_card_view import _view

    text = "\n".join([*_view(doc).summary_lines(), _view(doc).recap()])
    assert "stops" not in text and "nothing bills" in text


def test_down_without_a_ledger_has_nothing_to_delete(gpubox_home):
    with pytest.raises(GpuboxError) as raised:
        deployed_config("never-deployed-0b0b0b")
    assert (raised.value.cls, raised.value.code) == ("preflight", "not-deployed")


def _down_events() -> list[dict]:
    return [e for e in read_events(state.events_path(DEP)) if e["phase"] == "consent" and e["status"] == "failed"]


def test_a_down_approved_before_the_ledger_moved_is_refused(offline, approve_plan):
    """Review Focus 2 for down: the re-render runs from the ledger, so a ledger that moved after approval (another
    down removed the alarm) changes the hash, and nothing is written."""
    _, cfg = offline
    doc = targets.make_plan("down", cfg, UserConfig.load(), region="us-east-1")
    approval = approve_plan(doc)
    Ledger(state.ledger_path(DEP)).append("deleted", resource_kind="alarm", name=f"gpubox-{DEP}-wake-alarm")
    before = Ledger(state.ledger_path(DEP)).records()
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().teardown(doc, approval, Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    assert (raised.value.code, raised.value.exit_code, raised.value.emitted) == ("plan-changed", 10, True)
    assert _down_events()[-1]["error"]["code"] == "plan-changed"
    assert Ledger(state.ledger_path(DEP)).records() == before  # no plan record, no delete


def test_a_matching_down_goes_on_to_the_role_step(offline, approve_plan):
    """The re-render matches (from gpubox.toml or, with it gone, the ledger); the next step assumes the operator
    role, which fails here without credentials, as a consent failure before any write."""
    app, _ = offline
    (app / APP_FILE).unlink()
    doc = targets.make_plan("down", deployed_config(DEP), UserConfig.load(), region="us-east-1")
    before = Ledger(state.ledger_path(DEP)).records()
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().teardown(
            doc, approve_plan(doc), Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
        )
    assert (raised.value.cls, raised.value.code) == ("preflight", "no-credentials")
    assert _down_events()[-1]["error"]["code"] == "no-credentials"
    assert Ledger(state.ledger_path(DEP)).records() == before


def test_a_down_approved_in_gpubox_ui_goes_on_to_the_role_step(offline, approve_plan, gpubox_home):
    """One role and no second factor (R9): an apply approved in gpubox ui runs as one approved in a terminal does,
    with no session budget to refuse; offline it goes on to the role step, which has no credentials."""
    _, cfg = offline
    doc = targets.make_plan("down", cfg, UserConfig.load(), region="us-east-1")
    ui = dataclasses.replace(approve_plan(doc), via="ui")
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().teardown(doc, ui, Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    assert raised.value.code == "no-credentials"


@pytest.mark.parametrize("toml", ["malformed", "re-inited"])
def test_a_down_works_from_the_ledger_whatever_gpubox_toml_says(offline, approve_plan, toml):
    """Spec 8.3: teardown always works from the ledger, so a broken or re-inited gpubox.toml can't block a down's
    re-render; it goes on to the role step (no credentials here)."""
    app, cfg = offline
    doc = targets.make_plan("down", deployed_config(DEP), UserConfig.load(), region="us-east-1")
    if toml == "malformed":
        (app / APP_FILE).write_text("deployment = [not toml\n")
    else:
        (app / APP_FILE).unlink()  # write_app is create-only (R2): a re-init writes a new file
        write_app(app / APP_FILE, dataclasses.replace(cfg, deployment="other-dep-0c0c0c"))
    with pytest.raises(GpuboxError) as raised:
        SageMakerTarget().teardown(
            doc, approve_plan(doc), Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
        )
    assert raised.value.code == "no-credentials"


def test_down_refuses_a_plan_that_is_not_a_down(offline):
    doc = targets.make_plan("down", deployed_config(DEP), UserConfig.load(), region="us-east-1")
    emit = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    before = Ledger(state.ledger_path(DEP)).records()
    deploy_plan = {**doc, "command": "deploy"}
    creates = {**doc, "requests": [{**doc["requests"][0], "action": "create"}, *doc["requests"][1:]]}
    for bad in (deploy_plan, creates):
        approval = Approval(DEP, str(doc["plan_hash"]), "fixture", "2026-10-12T00:00:00.000Z")
        with pytest.raises(GpuboxError) as by_target:
            SageMakerTarget().teardown(bad, approval, emit)
        with pytest.raises(GpuboxError) as by_down:
            down(bad, emit, aws=session())  # refused before it touches AWS, the ledger or plan.json
        for raised in (by_target, by_down):
            assert (raised.value.cls, raised.value.code) == ("preflight", "wrong-plan")
    assert Ledger(state.ledger_path(DEP)).records() == before and not state.events_path(DEP).exists()
    assert (state.last_plan(DEP) or {}).get("command") == "deploy"


def test_a_down_that_fails_partway_says_so_in_the_index(offline):
    """A real boto3 session with no credentials: the first delete's Describe fails (no stub, no network)."""
    doc = targets.make_plan("down", deployed_config(DEP), UserConfig.load(), region="us-east-1")
    stack = Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        BUCKET,
        "0.7-draft",
    )
    aws = OperatorAws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)
    with pytest.raises(GpuboxError) as raised:
        down(doc, Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False), aws=aws)
    assert (raised.value.cls, raised.value.code) == ("teardown", "aws-unreachable")
    assert "scale to zero is still armed" in raised.value.cause  # nothing was deleted, so it all still bills
    assert (state.get_deployment(DEP) or {}).get("state") == "down-incomplete"  # not "serving" any more
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [e["phase"] for e in failed] == ["down-stop-billing"]


def test_log_groups_are_looked_at_again_until_they_stay_gone(gpubox_home):
    """T2 (2026-10-13): late log delivery made the IC's log group again after down deleted it. The re-check ends once
    nothing came back for the quiet time, or at its deadline; the sweep after it reports what's still there. A real
    session with no credentials: its first look fails at signing, as it would with the session gone."""
    from botocore.exceptions import NoCredentialsError

    from gpubox.targets.sagemaker.teardown import LOG_QUIET_S, LOG_RECHECK_S, quiet, recheck_log_groups

    assert not quiet(100.0, 0.0, 50.0, quiet_s=LOG_QUIET_S, deadline_s=LOG_RECHECK_S)
    assert quiet(150.0, 0.0, 50.0, quiet_s=LOG_QUIET_S - 10, deadline_s=LOG_RECHECK_S)  # quiet long enough
    assert quiet(LOG_RECHECK_S, 0.0, LOG_RECHECK_S - 1, quiet_s=LOG_QUIET_S, deadline_s=LOG_RECHECK_S)  # deadline
    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.7-draft")
    aws = Aws(boto3.Session(region_name="us-east-1"), "1" * 12, "us-east-1", stack, as_operator=True)
    ledger = Ledger(state.ledger_path("gliner2-base-v1-3fa9c2"))
    groups = [
        render.delete_request("log-group", g) for g in render.ResourceNames.of("gliner2-base-v1-3fa9c2").log_groups
    ]
    assert recheck_log_groups(aws, ledger, []) == 0  # no log group: nothing to wait for
    assert recheck_log_groups(aws, ledger, groups, quiet_s=0) == 0  # quiet already: no call
    with pytest.raises(NoCredentialsError):
        recheck_log_groups(aws, ledger, groups, poll_s=0)  # it looks again


def test_a_down_that_stops_early_after_a_killed_start_says_the_hold_keeps_the_copy(tmp_path):
    """R1: a start killed between its hold and its release leaves min copies 1, so target tracking can't release the
    copy. A down that stops early says so, and that it bills until down finishes, never that scale to zero releases
    it. Once down has deregistered the target, the hold went with it."""
    led = deployed(tmp_path)
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("scaling-policy", f"gpubox-{DEP}-wake")]:
        led.append("deleted", resource_kind=kind, name=name)  # down-stop-billing ran, then it stopped
    for value in ("held", "release-failed"):
        led.append("setting", key="scale_hold", value=value)
        note = left_billing(led.replay(), PRICE)
        assert "$0.204/h" in note and "may keep its copy (min copies 1)" in note, value  # the ledger's word, not AWS's
        assert "may bill around the clock until gpubox down finishes" in note and "still armed" not in note, value
    for kind, name in [
        ("scaling-policy", f"gpubox-{DEP}-tt"),
        ("scalable-target", f"inference-component/gpubox-{DEP}"),
    ]:
        led.append("deleted", resource_kind=kind, name=name)
    note = left_billing(led.replay(), PRICE)
    assert "isn't armed" in note and "min copies 1" not in note  # the hold went with its target


def test_a_dataset_loses_its_root_manifest_first_and_it_is_deleted_beside_the_model_dir():
    from gpubox.targets.sagemaker.teardown import ORDER

    d = f"datasets/{'a' * 64}/"
    keys = [f"{d}train.jsonl", f"{d}sub/{MANIFEST}", f"{d}{MANIFEST}"]
    assert blob_batches(blob_request("dataset", BUCKET, d), keys) == [[f"{d}{MANIFEST}"], keys[:2]]
    assert ORDER.index("dataset") == ORDER.index("model-dir") + 1 and ORDER.index("dataset") < ORDER.index("weights")


def test_a_failed_down_names_a_packed_instances_hold(tmp_path):
    led = deployed(tmp_path)
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("scaling-policy", f"gpubox-{DEP}-wake")]:
        led.append("deleted", resource_kind=kind, name=name)
    led.append("setting", key="scale_hold", value="held")
    assert "keep its copy (min copies 1)" in left_billing(led.replay(), PRICE)
    led.append("setting", key="per_instance", value=8)
    note = left_billing(led.replay(), PRICE)
    assert "keep its copies (min copies 8)" in note, note
    led.append("setting", key="idle_from", value="2999-01-01T00:00:00Z")
    led.append("setting", key="scale_hold", value="held-until")
    assert "keeps its copies (min copies 8) until" in left_billing(led.replay(), PRICE)


def test_a_ledger_header_with_no_gpubox_target_is_refused(gpubox_home):
    path = state.ledger_path(DEP)
    path.parent.mkdir(parents=True, exist_ok=True)
    Ledger(path).append(
        "header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    header = json.loads(path.read_text())
    path.write_text(json.dumps({**header, "target": "sagemaker-v9"}) + "\n")  # a hand-edited ledger
    with pytest.raises(GpuboxError) as raised:
        deployed_config(DEP)
    assert (raised.value.cls, raised.value.code) == ("preflight", "damaged-ledger")
    assert "'sagemaker-v9'" in raised.value.cause and "ledger.ndjson" in raised.value.fix

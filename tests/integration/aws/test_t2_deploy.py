"""T2, library level: deploy the hero through SageMakerTarget with the approve_plan fixture (spec 9.1), serve a real
request, then `down` while another holder has its blobs (final review item 1: a second Model and another
deployment's lease keep them), then `down` again once they're gone, and a third time (spec 9.3 fault case 3). Cost:
one ml.c6i.xlarge ($0.204/h) for about 15 minutes, about $0.05 (the second Model and the leases are free); $0 for the
refusal."""

import json

import pytest
from botocore.exceptions import ClientError

from gpubox import state, targets
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.errors import GpuboxError
from gpubox.events import FLOWS, read_events
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.ledger import Ledger
from gpubox.ship import leases, model_dir
from gpubox.ship.weights import MANIFEST
from gpubox.targets.sagemaker import render, writer as sm_writer
from gpubox.targets.sagemaker.writer import LedgeredWriter
from tests.integration.aws import t2 as harness


def _as_operator(what: str, fn, *args):
    """A write as the operator role on this test's own resources. An AccessDenied names the action that Task 8
    Step 20 (the IC delete) or Step 24 (the scaling writes) decides about."""
    hint = f"the operator role was denied {what} on its own tagged resource; see Task 8 Steps 20 and 24"
    try:
        return fn(*args)
    except ClientError as e:
        assert not e.response["Error"]["Code"].startswith("AccessDenied"), f"{hint}: {e}"
        raise
    except GpuboxError as e:  # down's phases turn the ClientError into a GpuboxError with AWS's code
        assert not e.code.startswith("AccessDenied"), f"{hint}: {e.cause}"
        raise


def _detail(dep: str, phase: str) -> dict:
    done = [e for e in read_events(state.events_path(dep)) if e["phase"] == phase and e["status"] == "succeeded"]
    return done[-1]["detail"]


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "asserts that no other holder has the shared hero weights and bundle, then its second down deletes them, "
        "while other tests' hero deploys hold and reuse them"
    ),
)
def test_deploy_serves_then_down_leaves_nothing(t2, approve_plan):
    dep, app_dir = t2.init_hero()
    sm, prefixes = targets.get("sagemaker"), ()
    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        result = sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        assert (result["deployment"], result["instance_type"]) == (dep, "ml.c6i.xlarge")
        done = [
            e["phase"]
            for e in read_events(state.events_path(dep))
            if e["status"] == "succeeded" and e["phase"] != "state"
        ]
        assert done == FLOWS["sagemaker-deploy"][2:]  # stage-weights ... ready, in order
        # The default wake = "start" (P6 design 3.6): no wake policy or alarm, the warm window's two actions, and the
        # hold's end at done plus the idle tail (human, 2026-10-17)
        live = sorted(r.resource_kind for r in Ledger(state.ledger_path(dep)).replay().live())
        assert live == [
            "endpoint",
            "endpoint-config",
            "inference-component",
            "log-group",  # the endpoint's and the IC's ([logs] retention_days)
            "log-group",
            "model",
            "scalable-target",
            "scaling-policy",
            "scheduled-action",
            "scheduled-action",
            "scheduled-action",
        ]
        spec = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        # the one prefix is the Model's only data source (perf 8.1), and no IC caches (spike K2)
        assert not (spec["Specification"].get("DataCacheConfig") or {}).get("EnableCaching"), spec
        reply = SageMakerCaller.connect(
            dep, user=UserConfig.load(), region=harness.REGION, account=harness.ACCOUNT
        ).call(InvokeRequest(json.dumps(harness.HERO_BODY).encode(), route="/predict"))
        entities = json.loads(reply.body)["entities"]
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in entities), entities
        # held: min 1 until its end (Min 0 at done + the idle tail, human, 2026-10-17), max 1, target tracking, the
        # window; no wake alarm
        harness.assert_scaling_armed(t2.admin, dep)
        # A scaling write gpubox makes later, as the operator on its own tagged target (bootstrap 0.6-draft tag-scopes
        # them, Task 8 Step 23): a bounds update with no tags (stop and start). down makes the deletes below.
        op = harness.operator(dep)
        target = {
            "ServiceNamespace": "sagemaker",
            "ResourceId": f"inference-component/gpubox-{dep}",
            "ScalableDimension": render.DIM,
        }
        _as_operator(
            "RegisterScalableTarget (an update)",
            sm_writer.call,
            op,
            {
                "api": "application-autoscaling:RegisterScalableTarget",
                "request": {**target, "MinCapacity": 0, "MaxCapacity": 1},
            },
        )
        # Item 1: another holder has both blobs at down time. As admin, a second Model (CreateModel is free) uses the
        # same model prefix (its one data source: the weights/ staging is not read by any Model any more), and a
        # made-up deployment holds a lease on the model prefix and on the weights, as one that staged or reused them
        # but has no Model yet would.
        bucket, s3, smc = (
            f"gpubox-{harness.ACCOUNT}-{harness.REGION}",
            t2.admin.client("s3"),
            t2.admin.client("sagemaker"),
        )
        made = harness.model_request(doc)
        ref, other = f"gpubox-{dep}-ref", f"test-{dep}-other"
        smc.create_model(
            ModelName=ref,
            PrimaryContainer=made["PrimaryContainer"],
            ExecutionRoleArn=made["ExecutionRoleArn"],
            Tags=[{"Key": "gpubox:app", "Value": f"test-{dep}"}],
        )
        for key in prefixes:
            leases.LeaseStore(s3, bucket).put(leases.lease_key(key, other), other, "0" * 64)
            assert s3.head_object(Bucket=bucket, Key=leases.lease_key(key, dep))  # the deploy leased each blob
        down = harness.plan("down", app_dir)
        assert [r["kind"] for r in down["resources"]] == [
            "inference-component",
            "endpoint",
            "scheduled-action",
            "scheduled-action",
            "scheduled-action",  # the hold's end
            "scaling-policy",
            "scalable-target",
            "endpoint-config",
            "model",
            "log-group",
            "log-group",
            "model-dir",
            "weights",
        ]
        held = t2.held_by_others(dep, prefixes)  # what other holders reference at down time, read as admin
        assert held == {f"s3://{bucket}/{key}" for key in prefixes}, held
        # down runs as the operator: DeleteInferenceComponent under ChangeOnlyOwnNamedTagged's aws:ResourceTag
        # condition with the scalable target still registered (M0 (h) tore down as admin), then the scaling deletes.
        rec = _as_operator("down's deletes", sm.teardown, down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [] and rec["usd_upper_bound"] > 0, rec
        assert {d["kind"] for d in rec["deleted"]} >= {"endpoint", "inference-component", "model"}
        assert {k["name"] for k in rec["kept"]} == held, rec["kept"]
        for k in rec["kept"]:  # the reason names the holders, never an ARN or account ID
            assert other in k["reason"] and harness.ACCOUNT not in k["reason"], k
            # the second Model reads only the model prefix (one data source), so only that entry names it
            assert (ref in k["reason"]) == (k["kind"] == "model-dir"), k
        assert s3.head_object(
            Bucket=bucket, Key=next(p for p in prefixes if p.startswith(model_dir.PREFIX)) + model_dir.MANIFEST
        )
        assert s3.head_object(Bucket=bucket, Key=next(p for p in prefixes if p.startswith("weights/")) + MANIFEST)
        for key in prefixes:  # down deleted its own lease first, and left the other deployment's
            assert not s3.list_objects_v2(Bucket=bucket, Prefix=leases.lease_key(key, dep)).get("Contents")
            assert s3.list_objects_v2(Bucket=bucket, Prefix=leases.lease_key(key, other)).get("Contents")
        # The second Model is named like this deployment's but isn't in its ledger: the sweep reports it, never deletes it.
        foreign = [w["message"] for w in rec["warnings"] if w["code"] == "foreign-match"]
        assert foreign == [f"model {ref}"], rec["warnings"]
        assert {w["code"] for w in rec["warnings"]} <= {"sagemaker-lineage", "foreign-match"}, rec
        # Each phase counts its own deletes: none in down-stop-billing (a default deploy has no wake path), then
        # everything else.
        assert _detail(dep, "down-stop-billing")["deleted"] == 0
        assert _detail(dep, "down-delete")["deleted"] == len(rec["deleted"])
        assert _detail(dep, "down-delete")["stuck_ic"] is False
        assert _detail(dep, "down-delete")["kept"] == 2
        # The teardown order ran as planned in AWS (M0's reaper only ever removed the target first): the IC and
        # endpoint, then the warm window (M-11: it ends a copy traffic keeps warm until the IC is gone) and the hold's
        # end, then target tracking and the scalable target.
        deleted = [
            (r["resource_kind"], r["name"]) for r in Ledger(state.ledger_path(dep)).records() if r["kind"] == "deleted"
        ]
        assert deleted[:7] == [
            ("inference-component", f"gpubox-{dep}"),
            ("endpoint", f"gpubox-{dep}"),
            ("scheduled-action", f"gpubox-{dep}-warm-until"),
            ("scheduled-action", f"gpubox-{dep}-warm-until-2"),
            ("scheduled-action", f"gpubox-{dep}-idle-from"),
            ("scaling-policy", f"gpubox-{dep}-tt"),
            ("scalable-target", f"inference-component/gpubox-{dep}"),
        ], deleted
        assert json.loads(state.receipt_path(dep).read_text()) == rec
        assert (state.get_deployment(dep) or {}).get("state") == "deleted"
        # The other holders go: the second Model, and the made-up deployment's leases. Only these two are checked:
        # another T2 deploying the same model in parallel holds the same content-addressed blobs (chunked run,
        # 2026-10-31), so the blobs themselves may stay held.
        smc.delete_model(ModelName=ref)
        for key in prefixes:
            s3.delete_object(Bucket=bucket, Key=leases.lease_key(key, other))
        assert not [
            m
            for p in smc.get_paginator("list_models").paginate(NameContains=ref)
            for m in p["Models"]
            if m["ModelName"] == ref
        ]
        assert not [
            k for k in prefixes if s3.list_objects_v2(Bucket=bucket, Prefix=leases.lease_key(k, other)).get("KeyCount")
        ]
        # Down again (spec 9.3 case 3): the ledger says it's all gone, so only the log groups and blobs are checked,
        # and now nothing else holds the blobs, so they go.
        again = harness.plan("down", app_dir)
        assert [r["kind"] for r in again["resources"]] == ["log-group", "log-group", "model-dir", "weights"]
        rec2 = sm.teardown(again, approve_plan(again), harness.emitter(dep))["receipt"]
        assert rec2["kept"] == [] and {d["kind"] for d in rec2["deleted"]} == {"model-dir", "weights"}, rec2
        assert _detail(dep, "down-delete")["deleted"] == 2
        assert t2.standing(dep, prefixes) == []  # the blobs, their leases and every resource are gone
        # A third down finds nothing left: it keeps the receipt of the down that removed the last of it, and says so.
        third = harness.plan("down", app_dir)
        rec3 = sm.teardown(third, approve_plan(third), harness.emitter(dep))["receipt"]
        assert _detail(dep, "down-delete")["deleted"] == 0
        assert {**rec3, "warnings": rec3["warnings"][:-1]} == rec2 and rec3["warnings"][-1]["code"] == "already-down"
        assert json.loads(state.receipt_path(dep).read_text()) == rec2
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "compares the shared weights/ and bundles/ prefixes before and after the refusal, which another test's stage "
        "or down changes"
    ),
)
def test_apply_refuses_a_changed_plan(t2, approve_plan):
    dep, app_dir = t2.init_hero()
    doc = harness.plan("deploy", app_dir)
    prefixes = harness.blob_prefixes(doc)
    before = t2.leftovers(dep, prefixes)  # an earlier test's failure may have left the shared weights/ prefix
    try:
        approval = approve_plan(doc)
        code = app_dir / "app" / "deployment.py"
        code.write_text(code.read_text() + "\n# edited after approval\n")  # the bundle hash moves
        with pytest.raises(GpuboxError) as e:
            targets.get("sagemaker").apply(doc, approval, harness.emitter(dep))
        assert (e.value.code, e.value.exit_code) == ("plan-changed", 10)
        assert not state.ledger_path(dep).exists()  # nothing was written, so nothing to delete
        assert t2.leftovers(dep, prefixes) == before  # nothing created, nothing uploaded
        assert read_events(state.events_path(dep))[-1]["error"]["code"] == "plan-changed"
        assert load_app(app_dir / APP_FILE).deployment == dep
    finally:
        assert t2.reap(dep) == []  # a regression that deploys anyway can't leave an endpoint billing


@pytest.mark.aws
def test_a_create_refused_at_once_leaves_no_intent(t2):
    """Final review item 2(a): a CreateInferenceComponent that AWS refuses synchronously (here it names an endpoint that
    doesn't exist, so nothing is created and nothing bills) records `deleted` for its intent once Describe says "not
    found", so status never reads it as a create on its way. Cost: $0 (the refused call and a few reads)."""
    dep, app_dir = t2.init_hero("refused")
    try:
        doc = harness.plan("deploy", app_dir)
        ic = next(r for r in doc["requests"] if r["kind"] == "inference-component")
        assert ic["request"]["EndpointName"] == f"gpubox-{dep}"  # this test's endpoint, never created
        ledger = Ledger(state.ledger_path(dep))
        LedgeredWriter(None, ledger).record_plan(doc)
        op = harness.operator(dep)
        with pytest.raises(ClientError) as refused:
            _as_operator("CreateInferenceComponent", LedgeredWriter(op, ledger).create, ic)
        assert sm_writer.refused(refused.value), refused.value.response
        assert [r["kind"] for r in ledger.records() if r.get("name") == ic["name"]] == ["intent", "deleted"]
        assert ledger.replay().live() == []
    finally:
        assert t2.reap(dep) == []

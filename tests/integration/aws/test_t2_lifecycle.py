"""T2: stop, then invoke must be refused without waking anything, even with scale to zero armed; a raw call at zero
copies wakes the deployment through the wake alarm (the spec 9.3 wake step, on the Ray CPU family: this deployment
opts into wake = "traffic", since the default "start" has no wake alarm, P6 design 3.6); then start serves again
(spec section 4, Idle), from what is deployed whatever gpubox.toml says, and only while scale to zero is still armed.
Cost: one ml.c6i.xlarge for about 35 minutes, about $0.12."""

import dataclasses
import json
import time
from datetime import datetime, timezone

import pytest
from botocore.exceptions import ClientError

from gpubox import state, targets
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.errors import GpuboxError
from gpubox.events import read_events
from gpubox.invoke.errors import NO_CAPACITY
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from gpubox.targets.sagemaker.logs import lines
from tests.integration.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"


def _invoke(dep: str) -> dict:
    reply = SageMakerCaller.connect(dep, user=UserConfig.load(), region=harness.REGION, account=harness.ACCOUNT).call(
        InvokeRequest(json.dumps(harness.HERO_BODY).encode(), route="/predict")
    )
    return json.loads(reply.body)


def _copies(t2, ic: str) -> dict:
    rc = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=ic)["RuntimeConfig"]
    return {"current": rc.get("CurrentCopyCount", 0), "desired": rc.get("DesiredCopyCount", 0)}


def _raw(t2, dep: str) -> dict:
    """A user's own boto3 snippet: InvokeEndpoint with no zero-copy check, so at 0 copies it fires the wake alarm."""
    return t2.admin.client("sagemaker-runtime").invoke_endpoint(
        EndpointName=f"gpubox-{dep}",
        InferenceComponentName=f"gpubox-{dep}",
        ContentType="application/json",
        CustomAttributes="route=/predict",
        Body=json.dumps(harness.HERO_BODY).encode(),
    )


def _states(dep: str) -> list[str]:
    return [e["detail"]["state"] for e in read_events(state.events_path(dep)) if e["phase"] == "state"]


@pytest.mark.aws
def test_stop_refuses_invoke_without_waking_then_start_serves(t2, approve_plan):
    dep, app_dir = t2.init_hero("life")
    ic, alarm = f"gpubox-{dep}", f"gpubox-{dep}-wake-alarm"
    sm, prefixes, timings = targets.get("sagemaker"), (), {}
    # Traffic wake (gpubox.toml names it), so the wake step below has its alarm; the warm window stays the default.
    harness.rewrite_app(app_dir, dataclasses.replace(load_app(app_dir / APP_FILE), wake="traffic", wake_set=True))
    try:
        doc = harness.plan("deploy", app_dir)
        assert (doc["wake"], doc["warm_s"]) == ("traffic", 14400)
        prefixes = harness.blob_prefixes(doc)
        t_deploy_ms = int(time.time() * 1000)
        sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        assert sm.status(dep)["state"] == "serving"
        # logs.lines reads both groups as gpubox logs does: the container's start-up lines are there, oldest first.
        reader = harness.reader(dep)
        got = list(lines(reader, dep, t_deploy_ms, follow=False))
        assert got and all(set(x) == {"ms", "source", "message"} for x in got), got[:3]
        assert any(x["source"] == "ic" for x in got) and [x["ms"] for x in got] == sorted(x["ms"] for x in got)
        following = lines(reader, dep, t_deploy_ms, follow=True, poll_s=1)
        assert set(next(following)) == {"ms", "source", "message"}
        following.close()

        stop = harness.plan("stop", app_dir)
        assert [(r["kind"], r["action"]) for r in stop["resources"]] == [
            ("scalable-target", "update"),
            ("inference-component", "update"),
            ("scheduled-action", "delete"),  # the deploy's warm window, by its exact names
            ("scheduled-action", "delete"),
            ("scheduled-action", "delete"),  # and its hold's end (human, 2026-10-17), which would set min copies 0
        ]
        assert stop["idle_tail"] == IDLE_TAIL_CPU
        first = sm.apply(stop, approve_plan(stop), harness.emitter(dep))
        # when the instance and its billing go: the product's own release leg, never a number typed here
        release_s = IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"]
        assert first["copies"] == 0 and first["instance_release_s"] == release_s
        timings["stop_s"] = first["seconds"]
        assert sm.status(dep)["state"] == "scaled-to-zero"
        # Task 3's routing: a deploy with nothing to change can't serve at 0 copies, so its plan points to start.
        with pytest.raises(GpuboxError) as e:
            harness.plan("deploy", app_dir)
        assert (e.value.code, e.value.exit_code) == ("stopped", 10) and "gpubox start" in e.value.fix
        with pytest.raises(GpuboxError) as e:
            _invoke(dep)
        assert (e.value.code, e.value.exit_code) == ("zero-copies", 15) and "gpubox start" in e.value.fix

        # Review Focus 3. `stop` capped the target at max 0, where no wake can happen at all, so re-arm the idle
        # state (min 0, max 1, as after an idle scale-in) on this test's own resource. Here a stray InvokeEndpoint
        # would wake the deployment (M0 (b)); gpubox's refused invoke must send none.
        t2.admin.client("application-autoscaling").register_scalable_target(
            ServiceNamespace="sagemaker",
            ResourceId=f"inference-component/{ic}",
            ScalableDimension=DIM,
            MinCapacity=0,
            MaxCapacity=1,
        )
        t_inv = datetime.now(timezone.utc)
        with pytest.raises(GpuboxError) as e:
            _invoke(dep)
        assert e.value.code == "zero-copies"
        time.sleep(300)  # the alarm is Sum >= 1 over one 60 s period: a sent call would have fired it
        assert _copies(t2, ic)["desired"] == 0
        cw = t2.admin.client("cloudwatch")
        history = cw.describe_alarm_history(AlarmName=alarm, HistoryItemType="StateUpdate", StartDate=t_inv)[
            "AlarmHistoryItems"
        ]
        assert not any("to ALARM" in h["HistorySummary"] for h in history), history
        points = cw.get_metric_statistics(
            Namespace="AWS/SageMaker",
            MetricName="NoCapacityInvocationFailures",
            Dimensions=[{"Name": "InferenceComponentName", "Value": ic}],
            StartTime=t_inv,
            EndTime=datetime.now(timezone.utc),
            Period=60,
            Statistics=["Sum"],
        )["Datapoints"]
        assert all(p["Sum"] == 0 for p in points), points

        # The wake step (spec 9.3), once for the Ray CPU family: a raw InvokeEndpoint at 0 copies gets 400 "has no
        # capacity", and the wake alarm gpubox armed brings a copy back.
        with pytest.raises(ClientError) as raw:
            _raw(t2, dep)
        assert raw.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400
        assert NO_CAPACITY in raw.value.response["Error"]["Message"]
        t_wake = time.time()
        while _copies(t2, ic)["current"] < 1 and time.time() - t_wake < 1800:
            time.sleep(20)
        assert _copies(t2, ic)["current"] == 1, "the wake alarm didn't bring a copy back within 30 min"
        timings["wake_to_copy_s"] = round(time.time() - t_wake, 1)
        entities = None
        for _ in range(10):  # a fresh copy can answer 424 loading for a moment (M0 (d))
            try:
                entities = json.loads(_raw(t2, dep)["Body"].read())["entities"]
                break
            except ClientError as err:
                message = err.response["Error"]["Message"]
                if "loading" not in message and NO_CAPACITY not in message:
                    raise
                time.sleep(20)
        else:
            pytest.fail("the woken copy didn't serve within 200 s")
        timings["wake_to_served_s"] = round(time.time() - t_wake, 1)
        assert any(x["label"] == "person" for x in entities or []), entities

        # Fix round 1, item 1: an edit to gpubox.toml that isn't deployed (another model, and other [invoke] defaults)
        # reaches neither the stop and start plans nor start's smoke, which would send another body to the GLiNER2 app:
        # both carry the deploy's smoke request.
        deployed_smoke = doc["smoke"]
        assert deployed_smoke["custom_attributes"] == "route=/predict"
        cfg = load_app(app_dir / APP_FILE)
        assert cfg.invoke is not None
        edited = dataclasses.replace(cfg, model="BAAI/bge-small-en-v1.5", template="embeddings")
        edited.invoke = dataclasses.replace(cfg.invoke, custom_attributes="route=/embed")
        harness.rewrite_app(app_dir, edited)  # create-only write_app (R2): the edit replaces the deployed one's
        stop = harness.plan("stop", app_dir)  # back to 0 copies, so `start` runs from zero
        assert (stop["model"], stop["template"], stop["smoke"]) == (harness.HERO, "", deployed_smoke)
        second = sm.apply(stop, approve_plan(stop), harness.emitter(dep))
        assert second["copies"] == 0
        timings["stop_again_s"] = second["seconds"]
        start = harness.plan("start", app_dir)
        # The warm window's two actions first (M-3: before the cap lifts), the cap lifted to 1, one copy, then the hold
        # for the smoke (min 1), its release if the smoke fails (min 0, N5), and its end at the idle tail after a smoke
        # that passed (human, 2026-10-17).
        assert [
            (r.get("step"), r["request"].get("MinCapacity"), r["request"].get("MaxCapacity")) for r in start["requests"]
        ] == [
            (None, None, None),
            (None, None, None),
            (None, 0, 1),
            (None, None, None),
            ("hold", 1, None),
            ("release", 0, None),
            ("release-at", None, None),  # a scheduled action: Min 0 at done + the idle tail
        ]  # max stays (R2)
        assert [r["kind"] for r in start["requests"][:2]] == ["scheduled-action", "scheduled-action"]
        assert (start["model"], start["template"], start["smoke"]) == (harness.HERO, "", deployed_smoke)
        # Item 5: start reads that target tracking still exists before it adds a copy. Removed by hand (as admin, on
        # this test's own resource), start refuses before any write: the cap stays at 0 and no copy is asked for.
        aas = t2.admin.client("application-autoscaling")
        tt = next(r for r in doc["requests"] if r["kind"] == "scaling-policy" and r["name"].endswith("-tt"))
        aas.delete_scaling_policy(
            PolicyName=tt["name"],
            ServiceNamespace="sagemaker",
            ResourceId=f"inference-component/{ic}",
            ScalableDimension=DIM,
        )
        with pytest.raises(GpuboxError) as e:
            sm.apply(start, approve_plan(start), harness.emitter(dep))
        assert (e.value.code, e.value.exit_code) == ("scaling-not-armed", 10)
        assert _copies(t2, ic)["desired"] == 0
        target = aas.describe_scalable_targets(
            ServiceNamespace="sagemaker", ResourceIds=[f"inference-component/{ic}"], ScalableDimension=DIM
        )["ScalableTargets"]
        assert [t["MaxCapacity"] for t in target] == [0]
        aas.put_scaling_policy(**tt["request"])  # put it back as deployed, and start again
        start = harness.plan("start", app_dir)
        started = sm.apply(start, approve_plan(start), harness.emitter(dep))
        assert started["copies"] == 1 and started["idle_tail"] == IDLE_TAIL_CPU
        timings["start_s"] = started["seconds"]
        assert sm.status(dep)["state"] == "serving"
        assert any(x["label"] == "person" for x in _invoke(dep)["entities"])
        # start left min 1 until 15 min after it is done (its end, Min 0 then), max 1 and a fresh window: scale to
        # zero is armed again from then, with the wake path traffic chose
        harness.assert_scaling_armed(t2.admin, dep, wake="traffic")
        holds = [r["value"] for r in Ledger(state.ledger_path(dep)).records() if r.get("key") == "scale_hold"]
        # the deploy's hold, released by the stop's cap; the refused start never held (it stopped at its armed check)
        assert holds == ["held-until", "released", "held-until"], holds
        assert _states(dep) == ["serving", "scaled-to-zero", "serving"]  # each change once, status adds none
        smoke = [e for e in read_events(state.events_path(dep)) if e["phase"] == "smoke" and e["status"] == "succeeded"]
        assert len(smoke) == 2  # the deploy's and the start's

        down = harness.plan("down", app_dir)
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
        # After down, plan.json is the down plan: status and stop go by the index and the ledger ($0, no AWS write).
        assert sm.status(dep)["state"] == "deleted"
        with pytest.raises(GpuboxError) as e:
            harness.plan("stop", app_dir)
        assert e.value.code == "not-deployed"
        print(f"\nTIMINGS {json.dumps(timings)}")
    finally:
        assert t2.reap(dep) == []

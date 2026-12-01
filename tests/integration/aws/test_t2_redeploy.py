"""T2, library level: a deploy whose app can't load, then a redeploy, then a deploy with nothing to change, then `down`.

1. The app's load raises, so the IC goes InService (the Ray app answers its health check) and the smoke request gets
   500 `load-failed`. The deploy fails with that error and the container's log tail, and still arms scale to zero,
   since the copy bills (interfaces 4). While its endpoint is Creating, a read-only wait whose deadline has passed
   says timeout (a second thread; it only reads).
2. The fixed code is a new bundle and Model, so the serving IC (the failed smoke left its copy up) is updated in place
   (Task 17A): nothing is deleted, the scaling stays, and the fixed copy starts on the surge instance and takes the
   calls.
3. Once step 2's deploy is done (its state serving), its copy is still up, idle, past the surge instance's release
   (about 10 min): step 2 holds min copies 1 until 15 min after it is done (human, 2026-10-17: the idle tail starts
   when the deployment is done), though the IC's first copy, and with it the scale-in alarm's idle clock, came up
   before step 2 began; in the rerun of 2026-10-17, before that hold, it was at 0 copies by then. Then a deploy with
   nothing changed reuses every resource, the IC's phases included, holds the copy again, and serves.
4. `down` leaves nothing.

Cost: one ml.c6i.xlarge ($0.204/h) for about 40 minutes (with step 3's wait of about 10 min for the surge instance's
release), and the surge instance for about 16 more during the update: about $0.19."""

import json
import threading
import time

import pytest

from gpubox import state, targets
from gpubox.config import UserConfig
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, now_ts, parse_ts, read_events
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.ledger import Ledger
from gpubox.phases import BILLING_NOTE, Phases, hourly
from gpubox.ship import leases
from gpubox.targets.sagemaker import apply as sm_apply
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from tests.harness.helpers import write_function
from tests.integration.aws import t2 as harness

WHY = "t2 load fails on purpose"
SCALING = ("scalable-target", "scaling-policy", "alarm")
# Step 3 reads the copy at least this long before step 2's hold ends (fix 6 review M5): its status read, its plan
# (the reads and the bundle's hash) and the unchanged deploy's phases before its hold (each a reuse check, with the
# bundle rebuilt in memory and hashed) all come before that hold, and once step 2's end fires the copy scales in at
# once (its scale-in alarm has been in ALARM since step 1). The surge instance's release comes about 600 s after the
# update, and the end IDLE_TAIL_CPU["to_zero_copies_s"] (900 s) after it is done, so about 300 s are left there; the
# check after the deploy says whether its hold landed in time.
CHECK_MARGIN_S = 180


def broken_load(code: str) -> str:
    """The hero fixture with a load() that raises WHY (pure), so the smoke fails load-failed. Its whole body is
    replaced (tests.harness.helpers.write_function), so an edit to the fixture's own load can't leave it working
    (test_t2_expectations holds it to the fixture offline)."""
    out = write_function(code, "load", f'    raise RuntimeError("{WHY}")')
    assert out != code
    return out


def _statuses(dep: str, kind: str, name: str) -> list[str]:
    return [
        r["kind"]
        for r in Ledger(state.ledger_path(dep)).records()
        if (r.get("resource_kind"), r.get("name")) == (kind, name)
    ]


def _watch_creating(dep: str, reader, seen: dict, stop: threading.Event) -> None:
    """Runs beside the first deploy. Once the ledger has the endpoint `created` (CreateEndpoint returned, so it is
    Creating for minutes), wait_endpoint with a deadline that has already passed raises timeout. Read-only. `stop`
    (set by the test's finally) ends it if the deploy never gets that far, so it never outlives the test."""
    name = f"gpubox-{dep}"
    try:
        deadline = time.time() + 2400
        while "created" not in _statuses(dep, "endpoint", name):
            if stop.is_set():
                return
            if time.time() > deadline:
                raise TimeoutError("the deploy never recorded its endpoint created")
            stop.wait(2)
        quiet = Phases(Emitter(dep, path=None, json_out=False, echo=False))
        seen["returned"] = sm_apply.wait_endpoint(reader, name, quiet, deadline_s=-1)
    except Exception as e:  # handed to the test's thread, which asserts on it
        seen["error"] = e


def _new_events(dep: str, since: int) -> list[dict]:
    return read_events(state.events_path(dep))[since:]


def _serves(dep: str) -> None:
    reply = SageMakerCaller.connect(dep, user=UserConfig.load(), region=harness.REGION, account=harness.ACCOUNT).call(
        InvokeRequest(json.dumps(harness.HERO_BODY).encode(), route="/predict")
    )
    entities = json.loads(reply.body)["entities"]
    assert any(e["label"] == "person" and "Ada" in e["text"] for e in entities), entities


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # Task 17A: the update in place holds the surge instance beside the serving one
def test_a_failed_smoke_arms_scale_to_zero_then_a_redeploy_and_an_unchanged_deploy_serve(t2, approve_plan):
    dep, app_dir = t2.init_hero("smoke")
    name, sm = f"gpubox-{dep}", targets.get("sagemaker")
    code = app_dir / "app" / "deployment.py"
    original = code.read_text()
    code.write_text(broken_load(original))
    seen: dict = {}
    stop = threading.Event()
    try:
        # 1. The broken app: the smoke fails with load-failed, and scale to zero is armed anyway.
        doc = harness.plan("deploy", app_dir)
        broken = next(r["request"]["Prefix"] for r in doc["requests"] if r["kind"] == "model-dir")
        reader = harness.reader(dep)
        watcher = threading.Thread(target=_watch_creating, args=(dep, reader, seen, stop), daemon=True)
        watcher.start()
        with pytest.raises(GpuboxError) as failed:
            sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        err = failed.value
        assert (err.cls, err.code, err.exit_code) == ("model-load", "load-failed", 14), err  # before the watcher's
        watcher.join(120)
        assert not watcher.is_alive() and "returned" not in seen, seen
        late = seen.get("error")
        assert isinstance(late, GpuboxError), seen
        assert (late.cls, late.code) == ("capacity", "timeout") and "wasn't InService after -1 s" in late.cause
        assert WHY in err.cause and err.cause.startswith("the model failed to load: ")
        assert BILLING_NOTE in err.fix and hourly(doc["price_per_hour"]) in err.fix and "gpubox down" in err.fix
        assert err.logs_tail and "gpubox-" not in err.logs_tail and harness.ACCOUNT not in err.logs_tail
        evs = read_events(state.events_path(dep))
        smoke = [e for e in evs if e["phase"] == "smoke"]
        assert [e["status"] for e in smoke] == ["started", "failed"]
        assert smoke[-1]["error"]["code"] == "load-failed" and smoke[-1]["error"]["logs_tail"] == err.logs_tail
        # N1: scale to zero is armed before the smoke's failure goes out, so that one failed event says it's armed.
        between = evs[evs.index(smoke[0]) + 1 : evs.index(smoke[-1])]
        assert [(e["phase"], e["status"]) for e in between] == [
            ("scaling-armed", "started"),
            ("scaling-armed", "succeeded"),
        ]
        armed = between[-1]["detail"]
        assert set(armed) == {"reused", "warm_until"} and armed["reused"] is False, armed  # the window is set too
        assert evs[-1] == smoke[-1] and "Scale to zero is armed" in err.fix and "isn't armed" not in err.fix
        # min 0 (a failed deploy holds nothing past its smoke), max 1, target tracking and the window; no wake alarm
        harness.assert_scaling_armed(t2.admin, dep, held=False)
        assert (state.get_deployment(dep) or {}).get("state") == "deploying"  # never `serving`

        # 2. The fixed code: a new bundle and Model, so the serving IC is updated in place (Task 17A), its scaling kept.
        code.write_text(original)
        again = harness.plan("deploy", app_dir)
        # The default wake = "start" has no wake path to delete; the scaling stays (`none`), and the window is put by
        # update-ic first and by scaling-armed again.
        deletes = [
            r["kind"] for r in again["requests"] if r["action"] == "delete" and r.get("step") != "release-prefix"
        ]
        assert deletes == []
        ic = [(r["action"], r.get("step")) for r in again["requests"] if r["kind"] == "inference-component"]
        assert ic == [("update", None), ("update", "rollback")], ic
        steps = {r.get("step") for r in again["requests"] if r["kind"] == "scalable-target"}
        assert {"hold", "release"} <= steps, steps
        assert {r["action"] for r in again["requests"] if r["kind"] in SCALING and not r.get("step")} == {"none"}
        # Task 15: the broken code's model prefix is a rendered, approved release request, run after ready
        released = [r for r in again["requests"] if r.get("step") == "release-prefix"]
        assert [(r["kind"], r["name"].split("/", 3)[3]) for r in released] == [("model-dir", broken)]
        assert "release-prefix" in {w["code"] for w in again["warnings"]}
        codes = {w["code"] for w in again["warnings"]}
        assert "update-rolling" in codes and "update-downtime" not in codes, codes  # R11's outage is gone (Task 17A)
        scaling_before = {
            k: v.status
            for k, v in Ledger(state.ledger_path(dep)).replay().resources.items()
            if k[0] in {*SCALING, "scheduled-action"}
        }
        since = len(read_events(state.events_path(dep)))
        result = sm.apply(again, approve_plan(again), harness.emitter(dep))
        assert (result["deployment"], result["inference_component"]) == (dep, name)
        new = _new_events(dep, since)
        done = {e["phase"]: e["detail"] for e in new if e["status"] == "succeeded"}
        assert "create-ic" not in done and done["update-ic"]["instances"] == 2, done
        # an update writes no IC record (writer.call never touches the ledger)
        assert _statuses(dep, "inference-component", name) == ["intent", "created"]
        # the target, the policy and the window are kept: put_window adds no record over a window already `created`;
        # the hold's end is new (human, 2026-10-17: the idle tail starts when the deploy is done)
        end = f"gpubox-{dep}-idle-from"
        scaling_after = {
            k: v.status
            for k, v in Ledger(state.ledger_path(dep)).replay().resources.items()
            if k[0] in {*SCALING, "scheduled-action"}
        }
        assert scaling_after.pop(("scheduled-action", end)) == "created", scaling_after
        assert scaling_after == scaling_before, (scaling_before, scaling_after)
        serving_at = parse_ts(
            next(e for e in new if e["phase"] == "state" and e["detail"].get("state") == "serving")["ts"]
        )
        idle_from = parse_ts(done["scaling-armed"]["idle_from"])
        assert abs((idle_from - serving_at).total_seconds() - IDLE_TAIL_CPU["to_zero_copies_s"]) < 30, (
            serving_at,
            idle_from,
        )  # done plus the card's 15 min
        assert sm.status(dep)["state"] == "serving"
        _serves(dep)
        harness.assert_scaling_armed(t2.admin, dep)  # held: min 1 until the end, Min 0 at idle_from
        # Task 15: the redeploy released the broken code's model prefix (a full copy of the weights) and this
        # deployment's lease on it: the prefix itself is gone (the broken code's digest is this test's alone, so no
        # other deployment can hold it; a kept prefix would stay superseded and fail step 3's all-none check)
        s3, bucket = t2.admin.client("s3"), f"gpubox-{harness.ACCOUNT}-{harness.REGION}"
        assert not s3.list_objects_v2(Bucket=bucket, Prefix=leases.lease_key(broken, dep)).get("Contents")
        assert t2.model_dir_left(dep, (broken,)) == []  # no prefix left without a lease
        assert "release-left" not in {w["code"] for w in result.get("warnings", [])}, (
            result
        )  # a kept one names its holder

        # 3. First the surge instance's release, about 600 s after the update: a plan while the endpoint is Updating is
        # busy (R2-11). Then the human's rule (2026-10-17: "we should wait for the deployment to be done before doing
        # anything. we can just simply check the state"): step 2 is done, its state serving, and its copy is still up,
        # idle, under the tail it holds for. In the rerun of 2026-10-17, without that hold, it was at 0 copies by now.
        harness.wait_in_service(t2.admin, dep)
        now = sm.status(dep)
        left = (idle_from - parse_ts(now_ts())).total_seconds()
        assert left > CHECK_MARGIN_S, f"the surge instance's release ran past the hold ({left:.0f} s left): rerun"
        assert (now["state"], now["copies"]) == ("serving", {"current": 1, "desired": 1}), now
        assert now.get("idle_from") == done["scaling-armed"]["idle_from"] and "fix" not in now, now  # no stuck hold
        # Nothing changed: every resource is reused, the IC's own phases too, and it still serves. The warm window and
        # the hold's end are put again (upserts: each consented deploy sets fresh ones), over the ledger's records of
        # them, and the hold (min 1) is sent from before the smoke.
        same = harness.plan("deploy", app_dir)
        assert {r["action"] for r in same["requests"] if not r.get("step") and r["kind"] != "scheduled-action"} == {
            "none"
        }, same["resources"]
        assert [(r["step"], r["action"]) for r in same["requests"] if r.get("step")] == [
            ("hold", "update"),
            ("release", "update"),
            ("release-at", "update"),
        ], same["resources"]
        before = Ledger(state.ledger_path(dep)).replay().resources
        since = len(read_events(state.events_path(dep)))
        sm.apply(same, approve_plan(same), harness.emitter(dep))
        third = _new_events(dep, since)
        done = {e["phase"]: e["detail"] for e in third if e["status"] == "succeeded"}
        held_at = parse_ts(next(e for e in third if e["phase"] == "smoke" and e["status"] == "started")["ts"])
        assert held_at < idle_from, (held_at, idle_from)  # its hold (before its smoke) came before step 2's end
        for phase in ("container-start", "model-load", "ic-in-service"):
            assert done[phase] == {"reused": True}, phase
        assert done["create-ic"] == {"recreated": False, "reused": True}
        assert set(done["scaling-armed"]) == {"reused", "warm_until", "idle_from"} and done["scaling-armed"]["reused"]
        assert Ledger(state.ledger_path(dep)).replay().resources == before  # nothing created or deleted
        _serves(dep)

        # 4. down: both Models (the broken one the redeploy kept, and the fixed one) and everything else go.
        down = harness.plan("down", app_dir)
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        assert len([d for d in rec["deleted"] if d["kind"] == "model"]) == 2, rec["deleted"]
        assert t2.standing(dep, harness.gone_prefixes(harness.ledger_prefixes(dep), rec)) == []
    finally:
        stop.set()
        assert t2.reap(dep) == []

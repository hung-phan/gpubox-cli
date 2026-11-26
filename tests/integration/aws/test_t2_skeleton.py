"""T2: the generic skeleton itself, the app custom code gets (I3), on gpubox's contract runtime (Task 15), deployed on
the Ray CPU image with load() and predict() written the way an agent writes them: load() lists the staged files after
a slow start, predict() echoes.

Unedited, plan refuses it before any AWS call (I1). Written, the deploy's smoke waits while the model still loads
(I2: the copy's constructor runs load(), Serve holds requests meanwhile, and past RAYSERVE_BACKEND_TIMEOUT=58 the Ray
adapter answers its 504 Request timeout, which reaches gpubox as SageMaker's ModelError and reads as still loading),
then passes. `gpubox invoke` reaches predict() with a JSON body and with a binary `--file` body, and refuses an unknown
route itself (unknown-route, before any AWS call). Cost: one ml.c6i.xlarge ($0.204/h) for about 15 minutes, about $0.05; the tiny
model stages a few hundred KB."""

import dataclasses
import json
import os
import time

import pytest

from gpubox import state, targets
from gpubox.config import APP_FILE, load_app
from gpubox.errors import GpuboxError
from gpubox.events import parse_ts, read_events, validate_doc
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from tests.integration.aws import t2 as harness

TINY = "hf-internal-testing/tiny-random-bert"  # no pipeline_tag: task custom, CPU
LOAD = """    raise NotImplementedError(
        "load() isn't written yet: edit app/deployment.py and requirements.txt (beside gpubox.toml)"
    )"""
PREDICT = """    raise NotImplementedError("predict() isn't written yet: edit app/deployment.py")"""
LOAD_S = 180  # past the adapter's 58 s, and usually longer than gpubox's IC wait takes to see InService
# RAYSERVE_BACKEND_TIMEOUT (render.RAY_ENV, read from it: T-8): the first try's answer while load() still runs
ADAPTER_TIMEOUT_S = int(render.RAY_ENV["RAYSERVE_BACKEND_TIMEOUT"])
# load() says when it finished (epoch seconds), and predict() returns it: the test asserts the smoke's retry only
# when gpubox saw the IC InService before the load ended (N3).
WRITTEN_LOAD = f"""    import time

    time.sleep({LOAD_S})
    return {{"files": sorted(os.listdir(weights)), "loaded_at": time.time()}}"""
WRITTEN_PREDICT = """    return {
        "model_id": MODEL_ID,
        "files": model["files"],
        "loaded_at": model["loaded_at"],
        "payload": call.doc if call.doc is not None else len(call.body),
    }"""


def check_route_refused(code: int, err: dict, route: str, routes: str) -> None:
    """What `gpubox invoke --route <route> --json` answers for a route the deployed contract lacks: unknown-route,
    exit 15, with the deployed routes, before any AWS call (interfaces doc, Calls; DeployedRecord.route), so the
    runtime's own 404 (unit-tested in test_serve_runtime) is never reached through gpubox. This test's check, and its
    offline twin's (test_t2_expectations), which runs it on a deployed custom contract with no AWS call."""
    assert code == 15, err
    assert err["code"] == "unknown-route", err
    assert err["cause"] == f"{route} isn't a route of what is deployed; its routes: {routes}", err


@pytest.mark.aws
def test_the_generic_skeleton_written_deploys_waits_for_its_load_and_serves_json_and_bytes(t2, approve_plan):
    dep, app_dir = t2.init_hero("skeleton", model=TINY, fixture=False)
    d, sm = str(app_dir), targets.get("sagemaker")
    try:
        cfg = load_app(app_dir / APP_FILE)
        # pinned at init (I7); no Hub tag: init writes task custom, your own code serves it (final review T-1)
        assert len(cfg.revision) == 40 and cfg.task == "custom" and not cfg.task_hint
        with pytest.raises(GpuboxError) as e:  # I1: the unedited skeleton, before any AWS call
            harness.plan("deploy", app_dir)
        assert e.value.code == "app-not-written"
        assert t2.leftovers(dep) == []
        code = app_dir / "app" / "deployment.py"
        text = code.read_text()
        assert LOAD in text and PREDICT in text
        code.write_text(text.replace(LOAD, WRITTEN_LOAD).replace(PREDICT, WRITTEN_PREDICT))

        doc = harness.plan("deploy", app_dir)
        assert doc["instance_type"] == "ml.c6i.xlarge" and doc["revision"] == cfg.revision
        assert doc["smoke"]["custom_attributes"] == "route=/predict"  # init's generic [invoke] defaults
        result = sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        assert result["deployment"] == dep
        evs = read_events(state.events_path(dep))
        smoke = [e for e in evs if e["phase"] == "smoke" and e["status"] == "succeeded"]
        assert len(smoke) == 1 and smoke[0]["detail"]["http_status"] == 200, smoke
        in_service = next(e for e in evs if e["phase"] == "ic-in-service" and e["status"] == "succeeded")

        inv = t2.cli("invoke", "--dir", d, "--data", '{"inputs": "Hello, world"}', "--json")
        assert inv.returncode == 0, inv.stderr.decode()
        body = json.loads(inv.stdout)
        validate_doc("invoke", body)
        reply = body["body"]
        assert reply["model_id"] == TINY and reply["payload"] == {"inputs": "Hello, world"}, reply
        # I2 for real, N3: when gpubox saw the IC InService before load() ended, the smoke's first try waited in
        # Serve's queue until the adapter's 504 (58 s), read as still loading, and the smoke waited it out (the old
        # 40 s budget of three tries would have failed here). Otherwise the IC wait outlasted LOAD_S and the first
        # try passed, which the 200 above already shows. (The smoke's progress lines go to a TTY only, never to the
        # events file: its attempts and seconds are what the event records.)
        if parse_ts(in_service["ts"]).timestamp() < reply["loaded_at"]:
            detail = smoke[0]["detail"]
            assert detail["attempt"] >= 2 and detail["seconds"] >= ADAPTER_TIMEOUT_S, (detail, in_service["ts"])
        assert "config.json" in reply["files"] and any(f.endswith(".safetensors") for f in reply["files"]), reply

        cfg = load_app(app_dir / APP_FILE)  # [invoke] has no cloud effect: the next call sends bytes
        assert cfg.invoke is not None
        cfg.invoke = dataclasses.replace(cfg.invoke, content_type="application/octet-stream")
        harness.rewrite_app(app_dir, cfg)  # create-only write_app (R2): the edit replaces init's file
        blob = t2.tmp / "body.bin"
        blob.write_bytes(bytes(range(256)) * 4)
        inv = t2.cli("invoke", "--dir", d, "--file", str(blob), "--json")
        assert inv.returncode == 0, inv.stderr.decode()
        assert json.loads(inv.stdout)["body"]["payload"] == 1024  # the bytes reached predict() as bytes

        nope = t2.cli("invoke", "--dir", d, "--data", "{}", "--route", "/nope", "--json")
        check_route_refused(nope.returncode, json.loads(nope.stdout)["error"], "/nope", "/predict")

        _interrupted_deploys_release_a_killed_starts_hold(t2, dep, app_dir)

        down = harness.plan("down", app_dir)
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
    finally:
        assert t2.reap(dep) == []


def _interrupted_deploys_release_a_killed_starts_hold(t2, dep: str, app_dir) -> None:
    """R1 on real AWS (follow-ups after re-review 4): a deploy that carries the release of a killed start's hold, and
    is interrupted, gets one release try with the apply's own session, and that try works. The hold is made as a
    killed start leaves it: min copies 1 (as admin, on this test's own target) and the ledger's `held`. Three times,
    each a no-op deploy of the running app (about 20 s each, no new resource): a Ctrl-C at the smoke's InvokeEndpoint,
    one at the deploy's own hold before it (RegisterScalableTarget: since 2026-10-17 a serving copy is held from
    before the smoke), and one at the window's put in `scaling-armed`. The interrupt is botocore's before-call hook
    on the operator session raising KeyboardInterrupt, as Ctrl-C does, before that call is sent; every AWS call is
    real. Each ends with the target at the deploy's bounds, no hold in the ledger, and an interrupted event that
    doesn't say the hold stays."""
    from gpubox.ledger import HOLD_KEY, Ledger
    from gpubox.targets.sagemaker import apply as sm_apply, render

    aas, rid = t2.admin.client("application-autoscaling"), f"inference-component/gpubox-{dep}"

    def bounds() -> list[tuple[int, int]]:
        found = aas.describe_scalable_targets(
            ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=render.DIM
        )
        return [(t["MinCapacity"], t["MaxCapacity"]) for t in found["ScalableTargets"]]

    for call, skip, phase in (
        ("sagemaker-runtime.InvokeEndpoint", 0, "smoke"),
        # since 2026-10-17 the deploy holds its serving copy before the smoke: the hold's end (a PutScheduledAction),
        # then the hold (RegisterScalableTarget); scaling-armed's first own call is the window's put, the second Put
        ("application-autoscaling.RegisterScalableTarget", 0, "smoke"),
        ("application-autoscaling.PutScheduledAction", 1, "scaling-armed"),
    ):
        # What a start killed mid-smoke leaves: min copies 1 on its target, and `held` in the ledger.
        aas.register_scalable_target(
            ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=render.DIM, MinCapacity=1
        )
        ledger = Ledger(state.ledger_path(dep))
        ledger.append("setting", key=HOLD_KEY, value="held")
        doc = harness.plan("deploy", app_dir)
        assert render.step_of(doc["requests"], render.RELEASE) is not None, call
        # Everything reused, but the warm window: each consented deploy puts it again (an upsert, the default warm).
        actions = {(r["kind"] == "scheduled-action", r["action"]) for r in doc["requests"] if r.get("step") is None}
        assert actions == {(False, "none"), (True, "update")}, call
        op = harness.operator(dep)  # P6: the operator role outside a plan is the harness's (test_operator_paths)
        fired: list[str] = []

        seen: list[str] = []

        def ctrl_c(fired: list[str] = fired, seen: list[str] = seen, skip: int = skip, **kw) -> None:
            seen.append(kw["model"].name)
            if not fired and len(seen) > skip:  # once: the release's try after it goes through
                fired.append(kw["model"].name)
                raise KeyboardInterrupt

        op.session.events.register(f"before-call.{call}", ctrl_c)
        with pytest.raises(KeyboardInterrupt):
            sm_apply.deploy(doc, harness.emitter(dep), aws=op, app_dir=app_dir)
        assert fired, call
        assert bounds() == [(render.MIN_COPIES, render.MAX_COPIES)], call
        assert not ledger.replay().holds() and ledger.replay().settings[HOLD_KEY] == "released", call
        last = read_events(state.events_path(dep))[-1]
        assert (last["phase"], last["status"], last["error"]["code"]) == (phase, "failed", "interrupted"), last
        assert "may still be in place" not in last["error"]["fix"], last


# 23 min: the start's smoke then waits well past the copy's scale-in window (IDLE_TAIL_CPU 900 s on CPU; O3 measured the
# smoke's wait at about the load less 2 s), and ends well inside its 30 min.
SLOW_LOAD_S = 1380


@pytest.mark.aws
@pytest.mark.skipif(
    not os.environ.get("GPUBOX_T2_SCALE_IN"),
    reason="N5's check holds an ml.c6i.xlarge for about 60 min (about $0.21): set GPUBOX_T2_SCALE_IN=1 to run it",
)
def test_a_start_whose_load_outlasts_the_scale_in_window_holds_its_copy_then_releases_it(t2, approve_plan):
    """N5. start holds the copy it woke (min copies 1) while its smoke waits, so a load longer than the scale-in
    window (23 min against 15) can't lose its copy to target tracking: the smoke passes, and after it the scalable
    target is back at min 0, max 1 (scale to zero armed exactly as before). The ledger has the hold and its release.
    It writes what it measured to <.integration>/o3-scale-in.json and prints it."""
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.render import DIM
    from tests.harness import testenv

    dep, app_dir = t2.init_hero("scale-in", model=TINY, fixture=False)
    sm, found = targets.get("sagemaker"), {}
    try:
        code = app_dir / "app" / "deployment.py"
        slow = WRITTEN_LOAD.replace(f"time.sleep({LOAD_S})", f"time.sleep({SLOW_LOAD_S})")
        code.write_text(code.read_text().replace(LOAD, slow).replace(PREDICT, WRITTEN_PREDICT))
        doc = harness.plan("deploy", app_dir)
        sm.apply(doc, approve_plan(doc), harness.emitter(dep))  # its smoke waits the 23 min out, before arming
        stop = harness.plan("stop", app_dir)
        sm.apply(stop, approve_plan(stop), harness.emitter(dep))
        start = harness.plan("start", app_dir)
        assert [r.get("step") for r in start["requests"] if r["kind"] == "scalable-target"] == [None, "hold", "release"]
        assert render.step_of(start["requests"], render.RELEASE_AT) is not None  # its end at the idle tail (2026-10-17)
        t0 = time.monotonic()
        out = sm.apply(start, approve_plan(start), harness.emitter(dep))  # the hold keeps the copy through the load
        found["start_s"] = round(time.monotonic() - t0, 1)
        smoke = [e for e in read_events(state.events_path(dep)) if e["phase"] == "smoke" and e["status"] == "succeeded"]
        found["start_smoke"] = smoke[-1]["detail"]
        assert out["copies"] == 1 and smoke[-1]["detail"]["held"] is True, found
        # it outlasted the window it would have lost the copy in: the product's own tail, not a number typed here
        assert smoke[-1]["detail"]["seconds"] > IDLE_TAIL_CPU["to_zero_copies_s"], found
        aas = t2.admin.client("application-autoscaling")
        target = aas.describe_scalable_targets(
            ServiceNamespace="sagemaker", ResourceIds=[f"inference-component/gpubox-{dep}"], ScalableDimension=DIM
        )["ScalableTargets"]
        found["after"] = [(t["MinCapacity"], t["MaxCapacity"]) for t in target]
        # held until 15 min after the start is done, then released by its scheduled end (human, 2026-10-17)
        assert found["after"] == [(1, 1)], found
        harness.assert_scaling_armed(t2.admin, dep)
        holds = [r["value"] for r in Ledger(state.ledger_path(dep)).records() if r.get("key") == "scale_hold"]
        assert holds[-1] == "held-until" and "release-failed" not in holds, holds
        down = harness.plan("down", app_dir)
        assert sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]["leftovers"] == []
    finally:
        if found:
            out_file = testenv.local_dir() / "o3-scale-in.json"
            out_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            out_file.write_text(json.dumps(found, indent=2) + "\n")
            print(f"\nN5: {json.dumps(found)}")
        assert t2.reap(dep) == []

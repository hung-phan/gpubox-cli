"""T2 (Task 17A, run in Task 20): zero-downtime updates of a serving IC on ml.c6i.xlarge, through one surge instance
(spike K: docs/spikes/2026-10-16-m1b-spikes-results.md, record docs/spikes/m1b/rolling.json), at library level as
test_t2_ray_tasks.py deploys, so a failed deploy is the GpuboxError itself.

Part A, own code on Ray CPU: the blank app (init --blank), its load and predict reading [env] VERSION.
1. v1 deploys with the surge instance in its endpoint config (MaxInstanceCount 2) and plans `rolling`.
2. Two v2 deploys stop before SageMaker accepts the update (review I3, Minor 7): SageMaker's own refusal of
   UpdateInferenceComponent (botocore's before-call hook names a Model that doesn't exist in the request it sends),
   then a Ctrl-C at it (the hook raising KeyboardInterrupt, as test_t2_skeleton.py's). Each puts the hold back to
   the min the plan read, records the hold released, and leaves v1's Model serving; after the refusal the record is
   v1's again (a Ctrl-C may land after SageMaker accepted, so it keeps the record). The refused one goes over a
   leftover hold seeded as test_t2_skeleton.py does, with warm's floor (1) for that plan only: its min goes back to
   the floor the ledger records as applied (0), neither the hold's 1 nor the plan's (review N1, N2).
   Then v2 updates in place while a caller every 2 s sees only 200s, v1 then v2 in one step (or Ray's
   still-starting 424 right at the switch, R67), and the endpoint never past two instances.
3. v3, whose load raises after Ray has passed /ping, passes SageMaker's health check and fails gpubox's smoke: gpubox
   rolls back to v2 (rollback-ic), arms and releases as before, and puts back the record of what is deployed.
Part B, an own image (spike C's stdlib server; skipped without Docker, after Part A): it deploys warm (min 1), then a
new version that listens where SageMaker never pings, back on demo (min 0), never starts, so SageMaker keeps the old
copy serving throughout (spike K's Q3), and the deploy fails rolled-back with the hold released to the min the plan
read (warm's 1, not demo's 0) and the record put back.

Two ml.c6i.xlarge at most at once (aws_instances(2)), for about 75 min: Part A about 50 min (the surge instance's
release about 10 min after the v2 update is waited out before v3's plan), with the surge instance up for about 40 of
them, Part B about 25 with it up for about 12. About 125 instance-minutes at $0.204/h, about $0.42: with margin,
about $0.45."""

from __future__ import annotations

import json
import threading
import time
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import state, targets
from gpubox.config import APP_FILE, load_app
from gpubox.errors import GpuboxError
from gpubox.events import FLOWS, parse_ts, read_events
from gpubox.invoke.errors import STILL_STARTING
from gpubox.invoke.sagemaker import RUNTIME
from gpubox.ledger import HOLD_KEY, Ledger
from gpubox.serve_runtime.contract import Contract
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import apply, render
from tests.harness.helpers import write_function
from tests.integration.aws import t2 as harness
from tests.spike.ds import ds

if TYPE_CHECKING:
    from pathlib import Path

CPU = "ml.c6i.xlarge"  # the test account's quota for it is 8 (docs/spikes/2026-10-11-m0-results.md, Quotas)
VERSION_LOAD = (
    '    import os\n\n    if os.environ["VERSION"] == "3":\n'
    '        raise RuntimeError("version 3 can\'t load")  # its /ping passes first (R67)\n'
    '    return {"ready": True}'
)
VERSION_PREDICT = '    import os\n\n    return {"version": os.environ["VERSION"]}'
BODY = b'{"x": 1}'
NO_200_MAX_S = 240  # R67's 85 s plus one call's 60 s wait, with margin
WATCH_S = 5  # Watch's reads, as spike K's (`states`, every 5 s)
EVIDENCE = harness.REPO / ".integration/evidence/rolling.json"
NOT_COUNTED = {"plan", "consent", "state", "result"}  # not the apply's own phases


class Caller(threading.Thread):
    """InvokeEndpoint once every 2 s on the deployment's IC with BODY, one attempt in all (invoke.sagemaker.RUNTIME:
    botocore's max_attempts counts retries, R66). Each call's start (monotonic and wall clock), its status (200, or the
    ClientError's code with a ModelError's OriginalStatusCode) and its reply."""

    def __init__(self, admin, dep: str):
        super().__init__(daemon=True)
        n = render.ResourceNames.of(dep)
        self.endpoint, self.ic = n.endpoint, n.ic
        self.client = admin.client("sagemaker-runtime", config=RUNTIME)
        self.calls: list[dict] = []
        self.done = threading.Event()

    def run(self) -> None:
        while not self.done.is_set():
            t, wall = time.monotonic(), time.time()
            call: dict = {"t": t, "wall": wall}
            try:
                r = self.client.invoke_endpoint(
                    EndpointName=self.endpoint,
                    InferenceComponentName=self.ic,
                    ContentType="application/json",
                    Body=BODY,
                )
                call |= {"status": 200, "reply": parsed(r["Body"].read())}
            except ClientError as e:
                err = e.response.get("Error", {})
                call |= {
                    "status": err.get("Code", "ClientError"),
                    "original": e.response.get("OriginalStatusCode"),
                    "http": e.response.get("ResponseMetadata", {}).get("HTTPStatusCode"),
                    "reply": str(err.get("Message", ""))[:300],
                }
            except BotoCoreError as e:  # a read timeout or a dropped connection: no answer at all
                call |= {"status": type(e).__name__, "reply": str(e)[:300]}
            self.calls.append(call)
            self.done.wait(max(0.0, 2 - (time.monotonic() - t)))

    def stop(self) -> None:
        self.done.set()
        self.join(timeout=90)

    def between(self, t0: float, t1: float) -> list[dict]:
        return [c for c in list(self.calls) if t0 <= c["t"] <= t1]

    def since_wall(self, wall: float) -> list[dict]:
        return [c for c in list(self.calls) if c["wall"] >= wall]


class Watch(threading.Thread):
    """DescribeEndpoint and DescribeInferenceComponent every WATCH_S: the most CurrentInstanceCount it saw, and each
    read as a state (spike K's `states`): when, the endpoint's status and instances (current, desired), the IC's
    status, copies (current, desired) and Model. The update's outage of 2026-10-17 opened about 40 s after the call
    and the run kept no state, so the next one says what SageMaker was doing then."""

    def __init__(self, admin, dep: str):
        super().__init__(daemon=True)
        n = render.ResourceNames.of(dep)
        self.sm, self.name, self.ic = admin.client("sagemaker"), n.endpoint, n.ic
        self.most, self.errors, self.states, self.done = 0, [], [], threading.Event()

    def run(self) -> None:
        while not self.done.is_set():
            t, wall = time.monotonic(), time.time()
            try:
                d = self.sm.describe_endpoint(EndpointName=self.name)
                variant = next(iter(d.get("ProductionVariants") or []), {})
                self.most = max(self.most, variant.get("CurrentInstanceCount") or 0)
                ic = self.sm.describe_inference_component(InferenceComponentName=self.ic)
                rc = ic.get("RuntimeConfig") or {}
                self.states.append(
                    {
                        "t": t,
                        "wall": wall,
                        "endpoint": d["EndpointStatus"],
                        "instances": (variant.get("CurrentInstanceCount"), variant.get("DesiredInstanceCount")),
                        "ic": ic["InferenceComponentStatus"],
                        "copies": (rc.get("CurrentCopyCount"), rc.get("DesiredCopyCount")),
                        "model": (ic.get("Specification") or {}).get("ModelName"),
                    }
                )
            except (ClientError, BotoCoreError) as e:  # read-only: one failed read never stops the watch
                self.errors.append(type(e).__name__)
            self.done.wait(WATCH_S)

    def stop(self) -> None:
        self.done.set()
        self.join(timeout=60)


def parsed(body: bytes):
    try:
        return json.loads(body)
    except ValueError:
        return body[:300].decode("utf-8", errors="replace")


def version_of(call: dict) -> str | None:
    reply = call.get("reply")
    return reply.get("version") if call.get("status") == 200 and isinstance(reply, dict) else None


def outage(calls: list[dict], start: float) -> list[tuple]:
    """The calls that got neither a version nor a still-starting answer (pure), oldest first, each as (seconds from
    `start`, its status, HTTP code, original status): when the update's gap opened, and what each call met. The run of
    2026-10-17 had 30 of them (ReadTimeoutError, InternalFailure), and pytest cut its message to two."""
    return [
        (round(c["t"] - start, 1), c.get("status"), c.get("http"), c.get("original"))
        for c in calls
        if version_of(c) not in {"1", "2"} and not still_starting(c)
    ]


def still_starting(call: dict) -> bool:
    """R67's still-starting answer: InvokeEndpoint's 424 ModelError, for SageMaker's container timeout or the Ray
    adapter's 504 Request timeout (invoke.errors.STILL_STARTING), or the runtime's 503 loading."""
    if call.get("status") != "ModelError" or call.get("http") != 424:
        return False
    return bool(STILL_STARTING.search(str(call.get("reply")))) or call.get("original") in {503, 504}


def longest_without_200(calls: list[dict], t0: float, t1: float) -> float:
    """The longest stretch from `t0` to `t1` with no 200 answer (pure): between the starts of two 200 calls in turn,
    and from the window's ends to its first and last."""
    marks = [t0, *(c["t"] for c in calls if c.get("status") == 200), t1]
    return max(b - a for a, b in pairwise(marks))


def update_record(calls: list[dict], states: list[dict], start: float, wall: float, streams: list[dict]) -> dict:
    """The update's record (pure), in seconds from its start (`start` monotonic, `wall` the same instant's clock):
    every call (its status, HTTP code, original status and version, or its reply's start), every Watch state, and the
    IC's log streams (t2.ic_streams, already relative). The outage's when and how beside what SageMaker did then."""
    return {
        "calls": [
            {
                "t": round(c["t"] - start, 1),
                "status": c.get("status"),
                "http": c.get("http"),
                "original": c.get("original"),
                "version": version_of(c),
                "reply": None if version_of(c) else str(c.get("reply"))[:160],
            }
            for c in calls
        ],
        "states": [
            {**{k: v for k, v in st.items() if k not in {"t", "wall"}}, "t": round(st["t"] - start, 1)} for st in states
        ],
        "streams": streams,
        "start_wall": wall,
    }


def set_env(app_dir: Path, **env: str) -> None:
    """[env] in gpubox.toml, as a user editing it would (harness.rewrite_app)."""
    cfg = load_app(app_dir / APP_FILE)
    cfg.env = {**cfg.env, **env}
    harness.rewrite_app(app_dir, cfg)


def events_of(dep: str) -> list[dict]:
    return read_events(state.events_path(dep))


def applied(dep: str, since: int) -> list[tuple[str, str]]:
    """The apply's own phase events after the first `since`, as (phase, status)."""
    return [(e["phase"], e["status"]) for e in events_of(dep)[since:] if e["phase"] not in NOT_COUNTED]


def max_instances(doc: dict) -> int:
    config = next(r for r in doc["requests"] if r["kind"] == "endpoint-config")["request"]
    return config["ProductionVariants"][0]["ManagedInstanceScaling"]["MaxInstanceCount"]


def model_of(doc: dict) -> str:
    return next(r for r in doc["requests"] if r["kind"] == "inference-component" and not r.get("step"))["request"][
        "Specification"
    ]["ModelName"]


def described(admin, dep: str) -> dict:
    return admin.client("sagemaker").describe_inference_component(
        InferenceComponentName=render.ResourceNames.of(dep).ic
    )


def call_once(admin, dep: str) -> dict:
    n = render.ResourceNames.of(dep)
    r = admin.client("sagemaker-runtime", config=RUNTIME).invoke_endpoint(
        EndpointName=n.endpoint, InferenceComponentName=n.ic, ContentType="application/json", Body=BODY
    )
    return parsed(r["Body"].read())


def min_capacity(admin, dep: str) -> int:
    found = admin.client("application-autoscaling").describe_scalable_targets(
        ServiceNamespace="sagemaker",
        ResourceIds=[render.ResourceNames.of(dep).resource_id],
        ScalableDimension=render.DIM,
    )["ScalableTargets"]
    assert len(found) == 1, found
    return found[0]["MinCapacity"]


def down(t2, approve_plan, app_dir: Path, dep: str) -> None:
    """test_t2_tei.py's down: no leftovers, and nothing of this deployment's standing."""
    doc = harness.plan("down", app_dir)
    rec = targets.get("sagemaker").teardown(doc, approve_plan(doc), harness.emitter(dep))["receipt"]
    assert rec["leftovers"] == [], rec
    assert t2.standing(dep, harness.gone_prefixes(harness.ledger_prefixes(dep), rec)) == []


def stopped_before_acceptance(t2, dep: str, d: Path, v1: dict, *, refuse: bool) -> dict:
    """Review I3: a v2 deploy whose UpdateInferenceComponent never takes. `refuse` False: a Ctrl-C at that call, from
    botocore's before-call hook on the operator session (test_t2_skeleton.py's way: raised before the call is sent).
    True: SageMaker's own refusal of the real call, the hook naming a Model that doesn't exist in the request it
    sends (a ValidationException). Either way the hold goes back to the min the plan read (kept_release), the ledger
    records it released, and v1's Model still serves. Returns the plan."""
    doc = harness.plan("deploy", d)
    hold = render.step_of(doc["requests"], render.HOLD)
    assert hold is not None, doc["resources"]
    op = harness.operator(dep)  # the operator role outside a plan is the harness's (test_operator_paths)
    fired: list[str] = []

    def at_the_update(params: dict, **kw) -> None:
        fired.append(kw["model"].name)
        if not refuse:
            raise KeyboardInterrupt
        body = json.loads(params["body"])
        body["Specification"]["ModelName"] = f"gpubox-{dep}-00000000"  # no such Model: SageMaker refuses the call
        params["body"] = json.dumps(body).encode()

    op.session.events.register("before-call.sagemaker.UpdateInferenceComponent", at_the_update)
    since = len(events_of(dep))
    with pytest.raises(GpuboxError if refuse else KeyboardInterrupt) as stopped:
        apply.deploy(doc, harness.emitter(dep), aws=op, app_dir=d)
    assert fired == ["UpdateInferenceComponent"], fired
    # review N3: SageMaker's own refusal (from_client_error keeps AWS's code), never an update it took and then kept
    # the old version over: roll_wait emits no event of its own, and its verdicts are rolled-back, rollback-failed,
    # update-failed or timeout. update-ic ends at the call (its one failed event, a Ctrl-C's too), and nothing after
    if refuse:
        err = stopped.value
        assert isinstance(err, GpuboxError) and err.code == "ValidationException", err
        assert err.cause.startswith("update-ic: "), err.cause
    seen = applied(dep, since)
    assert [s for p, s in seen if p == "update-ic"] == ["started", "failed"], seen
    assert seen[-1] == ("update-ic", "failed") and not {"smoke", "rollback-ic"} & {p for p, _ in seen}, seen
    assert min_capacity(t2.admin, dep) == hold["kept_min"]  # the min the plan read, not the hold's
    assert Ledger(state.ledger_path(dep)).replay().settings[HOLD_KEY] == "released"
    assert described(t2.admin, dep)["Specification"]["ModelName"] == model_of(v1)  # nothing changed in SageMaker
    return doc


def part_a(t2, approve_plan, dep: str, d: Path, threads: list) -> None:
    code = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", VERSION_LOAD), "predict", VERSION_PREDICT)
    )
    cfg = load_app(d / APP_FILE)
    cfg.instance_type = CPU
    harness.rewrite_app(d, cfg)
    network = harness.network_switch(d)  # the A/B's one variable (Task 20 fix 7); unset: isolated, as always

    # 1. v1: a first deploy, with the surge instance, plans what a later update does while it has a copy
    set_env(d, VERSION="1")
    v1 = harness.plan("deploy", d)
    assert ("network-open" in {w["code"] for w in v1["warnings"]}) == (network == "open"), v1["warnings"]
    assert v1["engine"]["availability"]["update"] == "rolling", v1["engine"]["availability"]
    assert max_instances(v1) == 2
    harness.deploy(v1, approve_plan)
    assert call_once(t2.admin, dep) == {"version": "1"}
    caller, watch = Caller(t2.admin, dep), Watch(t2.admin, dep)
    threads += [caller, watch]
    caller.start()
    watch.start()

    # 2. v2, first stopped before SageMaker accepted it (review I3), then updated in place: serving throughout, one
    # step, two instances at most
    set_env(d, VERSION="2")
    # review N1, N2: the refused one goes over a leftover hold (what a start killed mid-smoke leaves, as
    # test_t2_skeleton.py seeds it: min copies 1 on the target, `held` in the ledger), with another floor than the live
    # one (warm's 1, for that plan only). Its kept_min is the floor the ledger records as applied (demo's 0), not the
    # live MinCapacity (the hold's 1, LedgerView.applied_floor) nor the plan's min (1), and the refusal puts back exactly
    # that (kept_release, not the plan's release). No extra instance time: the one copy already serves
    aas = t2.admin.client("application-autoscaling")
    aas.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=render.ResourceNames.of(dep).resource_id,
        ScalableDimension=render.DIM,
        MinCapacity=1,
    )
    Ledger(state.ledger_path(dep)).append("setting", key=HOLD_KEY, value="held")
    assert min_capacity(t2.admin, dep) == 1
    cfg = load_app(d / APP_FILE)
    demo = (cfg.preset, cfg.idle, cfg.warm_s)
    cfg.preset, cfg.idle, cfg.warm_s = "warm", "off", None
    harness.rewrite_app(d, cfg)
    refused = stopped_before_acceptance(t2, dep, d, v1, refuse=True)
    hold, own = render.step_of(refused["requests"], render.HOLD), render.step_of(refused["requests"], render.RELEASE)
    assert hold is not None and own is not None, refused["resources"]
    assert (hold["kept_min"], own["request"]["MinCapacity"]) == (0, 1), (hold, own)
    assert min_capacity(t2.admin, dep) == 0  # the applied floor: the leftover hold is gone with the update's own
    cfg = load_app(d / APP_FILE)
    cfg.preset, cfg.idle, cfg.warm_s = demo
    harness.rewrite_app(d, cfg)
    # review Minor 7: refused before SageMaker changed anything, so the record is v1's again
    assert (state.last_plan(dep) or {}).get("plan_hash") == (state.last_deploy(dep) or {}).get("plan_hash")
    assert (state.last_plan(dep) or {}).get("plan_hash") == v1["plan_hash"] != refused["plan_hash"]
    # a Ctrl-C there may come after SageMaker accepted the update, so the record stays the new plan's (the next plan
    # reads the live IC); it comes second, as Previous lives in memory only (review Minor 8, a follow-up)
    interrupted = stopped_before_acceptance(t2, dep, d, v1, refuse=False)
    assert (state.last_plan(dep) or {}).get("plan_hash") == interrupted["plan_hash"]
    v2 = harness.plan("deploy", d)
    codes = {w["code"] for w in v2["warnings"]}
    assert "update-rolling" in codes and "update-downtime" not in codes, codes
    assert [r for r in v2["resources"] if r["action"] == "delete"] == []  # [env] isn't in the model prefix: no release
    ic = [(r["action"], r.get("step")) for r in v2["resources"] if r["kind"] == "inference-component"]
    assert ic == [("update", None), ("update", "rollback")], ic
    assert {"hold", "release"} <= {r.get("step") for r in v2["resources"] if r["kind"] == "scalable-target"}
    cli = t2.cli("plan", "--dir", str(d), "--json")  # review R2-1: gpubox plan validates the document
    assert cli.returncode == 0, cli.stderr.decode()[-2000:]
    assert "rollback" in [r.get("step") for r in json.loads(cli.stdout)["resources"]]
    v2_hash, since = v2["plan_hash"], len(events_of(dep))
    t0, wall0 = time.monotonic(), time.time()
    harness.deploy(v2, approve_plan)
    t1 = time.monotonic()
    new = events_of(dep)[since:]
    done = [e["phase"] for e in new if e["status"] == "succeeded" and e["phase"] not in NOT_COUNTED]
    assert done == [p for p in FLOWS["sagemaker-update"][2:] if p != "rollback-ic"], done
    detail = next(e["detail"] for e in new if e["phase"] == "update-ic" and e["status"] == "succeeded")
    assert (detail["instances"], detail["rolling"]) == (2, False), detail
    calls = caller.between(t0, t1)
    assert calls, "the caller made no call during the update"
    bad = outage(calls, t0)
    first_v2 = next((round(c["t"] - t0, 1) for c in calls if version_of(c) == "2"), None)
    if bad:  # what SageMaker and the old copy did while calls failed (the outage of 2026-10-17 kept no state)
        streams = t2.ic_streams(dep, int(wall0 * 1000), lines=40)
        record = update_record(calls, [st for st in watch.states if t0 <= st["t"] <= t1], t0, wall0, streams)
        record |= t2.platform_record(dep, wall0)  # Task 20 fix 7: what the old copy's own log can't say
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE.write_text(
            json.dumps({"failed": bad, "first_v2_s": first_v2, "network": network, **record}, indent=2) + "\n"
        )
    assert bad == [], {
        "failed": len(bad),
        "first": bad[:3],
        "last": bad[-3:],
        "first_v2_s": first_v2,
        "calls": len(calls),
        "most_instances": watch.most,
        "evidence": str(EVIDENCE),
    }
    versions = [(i, version_of(c)) for i, c in enumerate(calls) if version_of(c)]
    ones, twos = [i for i, v in versions if v == "1"], [i for i, v in versions if v == "2"]
    assert twos, "no version 2 answer during the update"
    assert not ones or max(ones) < min(twos), versions  # one step: no v1 after the first v2
    starting = [i for i, c in enumerate(calls) if still_starting(c)]
    assert all((max(ones) if ones else -1) < i < min(twos) for i in starting), (starting, versions)
    gap = longest_without_200(calls, t0, t1)
    assert gap <= NO_200_MAX_S, gap
    assert watch.most == 2, watch.most  # the surge instance, and never a third
    # review Minor 2: from the accepted update call, when roll_wait's clock starts (its `seconds` run to done)
    called = parse_ts(next(e for e in new if e["phase"] == "update-ic" and e["status"] == "succeeded")["ts"])
    switch = calls[min(twos)]["wall"] - (called.timestamp() - detail["seconds"])
    print(
        f"\nMEASURED rolling: the switch to v2 {switch:.1f} s after the update call, {len(starting)} "
        f"still-starting answer(s), longest stretch without a 200 {gap:.1f} s"
    )

    # 3. v3 can't load: its /ping passes, gpubox's smoke fails, and gpubox rolls back to v2
    harness.wait_in_service(t2.admin, dep)  # review R2-11: the surge instance's release, else the plan is busy
    set_env(d, VERSION="3")
    v3 = harness.plan("deploy", d)
    assert "update-rolling" in {w["code"] for w in v3["warnings"]}, v3["warnings"]
    since = len(events_of(dep))
    with pytest.raises(GpuboxError) as failed:
        harness.deploy(v3, approve_plan)
    assert failed.value.code == "load-failed" and apply.ROLLED_BACK in failed.value.fix, failed.value
    seen = applied(dep, since)
    assert ("update-ic", "succeeded") in seen and ("smoke", "failed") in seen, seen
    assert ("rollback-ic", "started") in seen and ("rollback-ic", "succeeded") in seen, seen
    ic_now = described(t2.admin, dep)
    assert ic_now["InferenceComponentStatus"] == "InService", ic_now["InferenceComponentStatus"]
    assert ic_now["Specification"]["ModelName"] == model_of(v2), ic_now["Specification"]
    assert call_once(t2.admin, dep) == {"version": "2"}
    back = next(e for e in events_of(dep)[since:] if e["phase"] == "rollback-ic" and e["status"] == "succeeded")
    deadline = time.monotonic() + 60
    while len(caller.since_wall(parse_ts(back["ts"]).timestamp())) < 3 and time.monotonic() < deadline:
        time.sleep(2)  # a few calls since the rollback, whatever arming and the release took
    after = caller.since_wall(parse_ts(back["ts"]).timestamp())
    assert after and all(version_of(c) == "2" for c in after), after[:5]
    harness.assert_scaling_armed(t2.admin, dep, held=False)  # a failed deploy releases at once (2026-10-17)
    assert min_capacity(t2.admin, dep) == 0  # the hold released
    # review R1-3, R2-5: the record is the version that serves
    assert (state.last_plan(dep) or {}).get("plan_hash") == (state.last_deploy(dep) or {}).get("plan_hash") == v2_hash
    assert DeployedRecord(dep).contract().to_dict() == Contract.from_dict(v2["contract"]).to_dict()
    caller.stop()
    watch.stop()


def part_b(t2, approve_plan, dep: str, d: Path, threads: list) -> None:
    # 5. v1 of the own image serves, warm (min 1): review I3, so kept_min (1) differs from the next plan's min (demo's 0)
    cfg = load_app(d / APP_FILE)
    demo_warm_s = cfg.warm_s
    cfg.preset, cfg.idle, cfg.warm_s = "warm", "off", None
    harness.rewrite_app(d, cfg)
    v1 = harness.plan("deploy", d)
    assert v1["engine"]["availability"]["update"] == "rolling", v1["engine"]["availability"]
    harness.deploy(v1, approve_plan)
    assert isinstance(call_once(t2.admin, dep), dict)
    v1_hash, v1_model = v1["plan_hash"], model_of(v1)
    caller = Caller(t2.admin, dep)
    threads.append(caller)
    caller.start()

    # 6. a version that listens where SageMaker never pings (8080), back on demo: it never starts, SageMaker keeps v1
    cfg = load_app(d / APP_FILE)
    cfg.env = {**cfg.env, "PORT": "8081"}
    cfg.preset, cfg.idle, cfg.warm_s = "demo", "on", demo_warm_s
    harness.rewrite_app(d, cfg)
    v2 = harness.plan("deploy", d)
    assert "update-rolling" in {w["code"] for w in v2["warnings"]}, v2["warnings"]
    hold = render.step_of(v2["requests"], render.HOLD)
    assert hold is not None and (hold["kept_min"], hold["request"]["MinCapacity"]) == (1, 1), hold
    t0 = time.monotonic()
    with pytest.raises(GpuboxError) as failed:
        harness.deploy(v2, approve_plan)
    t1 = time.monotonic()
    err = failed.value
    assert (err.code, err.cls) == ("rolled-back", "health"), err
    assert "SageMaker kept the previous version" in err.cause and "ping health check" in err.cause, err.cause
    ic_now = described(t2.admin, dep)
    assert ic_now["InferenceComponentStatus"] == "InService" and ic_now.get("FailureReason"), ic_now
    assert ic_now["Specification"]["ModelName"] == v1_model, ic_now["Specification"]
    calls = caller.between(t0, t1)
    assert calls and all(c["status"] == 200 for c in calls), [c for c in calls if c["status"] != 200][:5]
    assert min_capacity(t2.admin, dep) == 1  # released before the error, to the min the plan read: warm's 1, not 0
    assert (state.last_plan(dep) or {}).get("plan_hash") == (state.last_deploy(dep) or {}).get("plan_hash") == v1_hash
    caller.stop()


@pytest.mark.aws
@pytest.mark.aws_instances(2)
def test_updates_keep_serving_roll_back_a_failed_smoke_and_keep_the_old_version_on_a_failed_start(t2, approve_plan):
    threads: list = []
    deps: list[str] = []
    try:
        dep, d = t2.init_blank("rolling")
        deps.append(dep)
        part_a(t2, approve_plan, dep, d, threads)
        down(t2, approve_plan, d, dep)  # 4.
        if not ds.docker_ok():  # review Minor 1: only Part B needs Docker (its image); Part A has run
            pytest.skip("docker is needed to build Part B's own image (Part A passed)")
        image = t2.byoc_image()
        dep_b, d_b = t2.init_image("rolling-image", image, instance_type=CPU, startup_timeout_s=300)
        deps.append(dep_b)
        part_b(t2, approve_plan, dep_b, d_b, threads)
        down(t2, approve_plan, d_b, dep_b)  # 7.
        t2.drop_repos()  # the harness deletes the repo; gpubox never deletes an image
    finally:
        for thread in threads:
            thread.stop()
        t2.drop_repos()
        assert [x for dep in deps for x in t2.reap(dep)] == []

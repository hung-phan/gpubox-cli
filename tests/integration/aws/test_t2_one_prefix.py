"""T2: a v 3 Ray app ships one S3 prefix (Task 15, perf design 8.1). Deploy the hero, `stop`, then `start` at
once, while the instance is still kept, and time the start against the measured one. `stop` takes the copy at once but
the instance goes about 780 s later (IDLE_TAIL_CPU 1680 s less the copies' 900 s; review E-19), so a start that finds
the instance gone has nothing to time and the test skips. Cost: one ml.c6i.xlarge for about 20 minutes, about $0.10.

The bound is the measured start on this path, not PS1 (d)'s: every M1b start on a kept instance took 200-205 s
(MEASURED_START_S, 6 runs on 2026-10-17, network isolated and open alike: the A/B of Task 20 fix 7), against PS1
(d)'s warm wakes at 62.7 and 64.7 s on the same image and layout. Those runs had the IC's data cache, which gpubox
renders no more (spike K2), and it bought nothing measured: a first deploy's copy took 222 s. Why M1b's start pays
about 150 s more before its container's first line is an open question (the plan's Task 20 list); this T2 catches a
start that gets slower."""

import json

import pytest

from gpubox import state, targets
from gpubox.events import parse_ts, read_events
from gpubox.ship import model_dir
from tests.integration.aws import t2 as harness

# Each M1b start on a kept instance, s (2026-10-17): test_t2_lifecycle and a killed start's resume (run 0), e2e_cli and
# this T2 (rerun 1), this T2 isolated (rerun 2) and open (the network A/B, one-prefix-open-ab.json)
MEASURED_START_S = (205.1, 200.0, 204.6, 204.7, 205.0, 204.7)
START_BOUND_S = 240  # the slowest measured start plus about 17%: placement and the image's start vary run to run
EVIDENCE = harness.REPO / ".integration/evidence/one-prefix.json"


def instances(admin, dep: str) -> tuple[int, int]:
    """The endpoint's current and desired instances (DescribeEndpoint, read as admin)."""
    v = admin.client("sagemaker").describe_endpoint(EndpointName=f"gpubox-{dep}")["ProductionVariants"][0]
    return v.get("CurrentInstanceCount", 0), v.get("DesiredInstanceCount", 0)


@pytest.mark.aws
def test_a_start_on_the_kept_instance_serves_within_its_measured_start_time(t2, approve_plan):
    dep, app_dir = t2.init_hero("onepfx")
    network = harness.network_switch(app_dir)  # the A/B's one variable (Task 20 fix 7); unset: isolated, as always
    sm, prefixes = targets.get("sagemaker"), ()
    try:
        doc = harness.plan("deploy", app_dir)
        assert ("network-open" in {w["code"] for w in doc["warnings"]}) == (network == "open"), doc["warnings"]
        prefixes = harness.blob_prefixes(doc)
        mkey = next(r["request"]["Prefix"] for r in doc["requests"] if r["kind"] == "model-dir")
        assert mkey.startswith(model_dir.PREFIX) and mkey in prefixes, prefixes
        sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        stop = harness.plan("stop", app_dir)
        sm.apply(stop, approve_plan(stop), harness.emitter(dep))
        before = instances(t2.admin, dep)
        if before[0] < 1:
            pytest.skip("the instance went before the start: nothing to time")
        start = harness.plan("start", app_dir)
        since = len(read_events(state.events_path(dep)))  # the file holds the deploy's events too: count before
        sm.apply(start, approve_plan(start), harness.emitter(dep))
        # the start's own `start` phase (a start has no ic-in-service phase): the wait for the copy, not the smoke
        evs = read_events(state.events_path(dep))
        waited = harness.phase_seconds(evs, since=since, phase="start")
        began = next(e for e in evs[since:] if (e["phase"], e["status"]) == ("start", "started"))
        since_ms = int(parse_ts(began["ts"]).timestamp() * 1000)
        # each 2026-10-17 start took about as long as a first deploy's copy (221.8 s): this says where its time went
        evidence = {
            "start_s": waited,
            "bound_s": START_BOUND_S,
            "network": network,
            "instances_before": before,
            "instances_after": instances(t2.admin, dep),
            # a warm copy's first line comes about 30 s in (PS1 (d): container start under 1 s, then a 30-33 s load);
            # a cold one's after the image pull, as the first deploy's did (its container-start phase)
            "streams": t2.ic_streams(dep, since_ms),
            # Task 20 fix 7: every start in the runs of 2026-10-17 took 200-205 s, as long as a first deploy's
            # container start; the instance's disk over the start says whether the image was pulled again
            **t2.platform_record(dep, since_ms / 1000),
        }
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n")
        assert waited <= START_BOUND_S, evidence
        down = harness.plan("down", app_dir)
        sm.teardown(down, approve_plan(down), harness.emitter(dep))
    finally:
        assert t2.model_dir_left(dep, prefixes) == []  # review E-14: gone, or another live lease holds it
        assert t2.reap(dep) == []

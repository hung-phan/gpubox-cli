"""T2 (Task 18, ruling R15 revised): the explicit wake on 1 x ml.c6i.xlarge, about 40 min, about $0.14 (40 min at
$0.204/h). A blank app with wake = "traffic" scales to 0 copies (the 15 min tail); a call through a local gpubox
ui's /r/ then answers 503 `waking` with Retry-After 30 and has set DesiredCopyCount 1 (Minor 7: the route passes
Wake.of's answer into the call), and a `gpubox invoke` retry serves within 5 min (300 s; it keeps waiting to 540 s only
to record the time; PS1: 233.5 s explicit against 437.1 s alarm-driven). After `gpubox stop`, `gpubox invoke` answers
`zero-copies` naming `gpubox start` and, 60 s later, DesiredCopyCount is still 0 (review E-1: no wake past a stop).
The endpoint config's MetricsConfig has detailed observability on (spec 2026-11-09) and the wake alarm's Period is 60. A second
stop at 0 copies, with a wake sent a few seconds after its cap lands, ends at 0 copies, says it undid the wake
(lifecycle.undo_late_wake) and records it: its `late-wake` events and the result's line."""

import threading
import time

import httpx
import pytest

from gpubox import state
from gpubox.config import APP_FILE, load_app
from gpubox.events import read_events
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU, LATE_WAKE_UNDONE
from gpubox.targets.sagemaker.render import METRICS_CONFIG
from gpubox.ui.proxy_key import ProxyKey
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"
BODY = '{"x": 1}'
TAIL_S = IDLE_TAIL_CPU["to_zero_copies_s"]  # the product's own CPU tail (15 min), never a number typed here
SERVE_WITHIN_S = 5 * 60
SLOW_BOUND_S = 540  # keeps waiting past the bound only to record the number
# R2: the late wake goes out this long after MaxCapacity reads 0, well inside the 18 s wake span: by then the second
# stop's copies step and its final settle, at 0 copies, have returned, so its span re-check is what meets the wake
LATE_WAKE_AFTER_S = 4


def _target_max(aas, rid: str) -> int:
    found = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=DIM)
    return found["ScalableTargets"][0]["MaxCapacity"]


def _runtime(sm, ic: str) -> dict:
    return sm.describe_inference_component(InferenceComponentName=ic)["RuntimeConfig"]


@pytest.mark.aws
def test_a_traffic_wake_deployment_wakes_from_invoke_and_a_stopped_one_stays_down(t2):
    dep, d = t2.init_blank("explicit-wake")
    ic = f"gpubox-{dep}"
    try:
        code = (d / "app" / "deployment.py").read_text()
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
        (d / "app" / "deployment.py").write_text(code)
        cfg = load_app(d / APP_FILE)
        cfg.wake, cfg.wake_set = "traffic", True
        harness.rewrite_app(d, cfg)
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        sm, cw = t2.admin.client("sagemaker"), t2.admin.client("cloudwatch")

        # the endpoint metrics on (spec 2026-11-09), and today's 60 s alarm
        endpoint = sm.describe_endpoint(EndpointName=ic)
        config = sm.describe_endpoint_config(EndpointConfigName=endpoint["EndpointConfigName"])
        metrics = config.get("MetricsConfig")
        print(f"explicit-wake T2: endpoint config MetricsConfig = {metrics}, rendered = {METRICS_CONFIG}")
        assert (metrics or {}).get("EnableDetailedObservability") is True, metrics
        alarms = cw.describe_alarms(AlarmNamePrefix=f"gpubox-{dep}")["MetricAlarms"]
        assert [a["Period"] for a in alarms if "NoCapacity" in a.get("MetricName", "")] == [60], alarms

        # from the deploy's done: its hold ends at done + 15 min (human, 2026-10-17), then the scheduled action, the
        # scale-in alarm's next action and the IC's own update
        deadline = time.time() + TAIL_S + 600
        while time.time() < deadline:  # zero copies, and the IC settled (not still Updating from the scale-in)
            status = sm.describe_inference_component(InferenceComponentName=ic)["InferenceComponentStatus"]
            if _runtime(sm, ic).get("CurrentCopyCount", 0) == 0 and status == "InService":
                break
            time.sleep(30)
        assert _runtime(sm, ic).get("DesiredCopyCount", 0) == 0, "the deployment didn't scale to zero"

        # The call wakes it, through /r/ (the route builds its call with Wake.of's answer): 503 `waking` with
        # Retry-After 30, DesiredCopyCount 1, and a `gpubox invoke` retry within 5 min serves.
        t0 = time.time()
        with harness.proxy() as srv:
            first = httpx.post(
                f"http://127.0.0.1:{srv.launch.port}/r/{dep}/predict",
                content=BODY,
                timeout=120,
                trust_env=False,
                headers={"authorization": f"Bearer {ProxyKey.home().get()}", "content-type": "application/json"},
            )
        assert (first.status_code, first.headers.get("retry-after")) == (503, "30"), first.text[:500]
        assert first.json()["error_type"] == "waking", first.text[:500]
        for _ in range(6):  # the wake lands within seconds; allow a few polls
            if _runtime(sm, ic).get("DesiredCopyCount") == 1:
                break
            time.sleep(5)
        assert _runtime(sm, ic).get("DesiredCopyCount") == 1
        served = None
        while time.time() - t0 < SLOW_BOUND_S:  # PS1 measured 233.5 s to the first 200
            served = t2.cli("invoke", "--dir", str(d), "--data", BODY, "--json")
            if served.returncode == 0:
                break
            time.sleep(20)
        assert served is not None
        assert served.returncode == 0, (served.stdout, served.stderr)
        measured = time.time() - t0
        print(f"explicit-wake T2: first 200 after {measured:.1f} s (PS1: 233.5 s explicit, 437.1 s alarm-driven)")
        assert measured <= SERVE_WITHIN_S, f"the explicit wake served after {measured:.1f} s, over the 300 s bound"

        # A stopped deployment (MaxCapacity 0) is never woken, though its file still says traffic (review E-1).
        rc, out = t2.pty("stop", "--dir", str(d))
        assert rc == 0, out[-2000:]
        refused = t2.cli("invoke", "--dir", str(d), "--data", BODY, "--json")
        text = (refused.stdout + refused.stderr).decode(errors="replace")
        assert refused.returncode != 0 and "zero-copies" in text and "gpubox start" in text, text
        time.sleep(60)
        assert _runtime(sm, ic).get("DesiredCopyCount", 0) == 0

        # lifecycle.undo_late_wake, on purpose (the same instance, still up from the first stop): lift the cap as the
        # idle state has it (min 0, max 1), run a second stop at 0 copies in a thread, and LATE_WAKE_AFTER_S after
        # MaxCapacity reads 0, wake the IC as admin, as a call that read the cap just before would. Stop waits out
        # WAKE_SPAN_S, sees the copy asked for, sets it back to 0 and says so, on the TTY and in its events.
        aas = t2.admin.client("application-autoscaling")
        rid = f"inference-component/{ic}"
        aas.register_scalable_target(
            ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM, MinCapacity=0, MaxCapacity=1
        )
        assert _target_max(aas, rid) == 1
        second = {}
        stopper = threading.Thread(target=lambda: second.update(r=t2.pty("stop", "--dir", str(d))))
        stopper.start()
        try:
            end = time.time() + 300
            while _target_max(aas, rid) != 0 and time.time() < end:
                time.sleep(1)
            assert _target_max(aas, rid) == 0, "the second stop never capped the target"
            time.sleep(LATE_WAKE_AFTER_S)
            sm.update_inference_component_runtime_config(
                InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1}
            )  # the late wake
        finally:
            stopper.join(timeout=2400)
        assert second["r"][0] == 0, second["r"][1][-2000:]
        assert "setting its copy back to 0" in second["r"][1], second["r"][1][-2000:]
        assert LATE_WAKE_UNDONE in second["r"][1], second["r"][1][-2000:]  # approve's result, on the TTY
        seen = [(e["phase"], e["status"]) for e in read_events(state.events_path(dep)) if e["phase"] != "state"]
        assert seen[-3:] == [("late-wake", "started"), ("late-wake", "succeeded"), ("stop", "succeeded")], seen[-8:]
        assert _runtime(sm, ic).get("DesiredCopyCount", 0) == 0

        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
    finally:
        assert t2.reap(dep) == []

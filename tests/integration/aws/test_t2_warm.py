"""T2 (scope map B1): the warm preset on 1 x ml.c6i.xlarge, about 20-25 min, about $0.10-0.20. A blank app deployed
with `[scale] preset = "warm"` keeps its copy: the scalable target reads MinCapacity 1 and MaxCapacity 1, no wake alarm
and no scheduled action exist, and one copy is still there 16 min later, past the 15 min idle tail that would have
released a demo deployment's. `gpubox idle on` (approved on a TTY) then puts the two warm-until actions, keeps
MinCapacity 1 until 15 min after it is done and puts the action that sets it to 0 then (human, 2026-10-17: the idle
tail starts when the apply is done; this copy had been idle for 16 min, past the scale-in alarm's 15), and the copy is
still up a minute later; the ledger's settings read idle = on, min_copies = 0."""

import time

import pytest

from gpubox import state
from gpubox.config import APP_FILE, load_app
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"
PAST_THE_IDLE_TAIL_S = IDLE_TAIL_CPU["to_zero_copies_s"] + 60  # a minute past the product's own CPU tail (15 min)


def _target(aas, rid: str) -> dict:
    found = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=DIM)
    return found["ScalableTargets"][0]


@pytest.mark.aws
def test_warm_keeps_its_copy_past_the_idle_tail_then_idle_on_releases_it(t2):
    dep, d = t2.init_blank("warm")
    try:
        code = (d / "app" / "deployment.py").read_text()
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
        (d / "app" / "deployment.py").write_text(code)
        cfg = load_app(d / APP_FILE)
        cfg.preset, cfg.idle, cfg.warm_s = "warm", "off", None
        harness.rewrite_app(d, cfg)  # create-only write_app (R2): the edit replaces init's file
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        rid = f"inference-component/gpubox-{dep}"
        aas, sm = t2.admin.client("application-autoscaling"), t2.admin.client("sagemaker")
        target = _target(aas, rid)
        assert (target["MinCapacity"], target["MaxCapacity"]) == (1, 1), target
        found = aas.describe_scheduled_actions(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
        assert found["ScheduledActions"] == []  # no warm window
        alarms = t2.admin.client("cloudwatch").describe_alarms(AlarmNamePrefix=f"gpubox-{dep}")["MetricAlarms"]
        assert not [a for a in alarms if "NoCapacity" in a.get("MetricName", "")]  # no wake alarm
        settings = Ledger(state.ledger_path(dep)).replay().settings
        assert (settings["idle"], settings["min_copies"]) == ("off", 1)
        time.sleep(PAST_THE_IDLE_TAIL_S)
        ic = sm.describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert ic["RuntimeConfig"]["CurrentCopyCount"] == 1, ic["RuntimeConfig"]
        rc, out = t2.pty("idle", "on", "--dir", str(d), timeout=900)
        assert rc == 0, out[-2000:]
        target = _target(aas, rid)
        assert (target["MinCapacity"], target["MaxCapacity"]) == (1, 1), target  # held until the idle tail's end
        found = aas.describe_scheduled_actions(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
        actions = {a["ScheduledActionName"]: a for a in found["ScheduledActions"]}
        assert sorted(actions) == [f"gpubox-{dep}-idle-from", f"gpubox-{dep}-warm-until", f"gpubox-{dep}-warm-until-2"]
        assert actions[f"gpubox-{dep}-idle-from"]["ScalableTargetAction"] == {"MinCapacity": 0}
        time.sleep(60)  # the 2026-10-17 run saw this idle copy scale in within seconds of min copies 0
        ic = sm.describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert (ic["RuntimeConfig"]["CurrentCopyCount"], ic["RuntimeConfig"]["DesiredCopyCount"]) == (1, 1), ic
        settings = Ledger(state.ledger_path(dep)).replay().settings
        assert (settings["idle"], settings["min_copies"], settings["scale_hold"]) == ("on", 0, "held-until")
        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
    finally:
        assert t2.reap(dep) == []

"""T2: init --blank, written load/predict, plan, consent, deploy, invoke, down, on ml.c6i.xlarge (scope map A2). No
model: no weights staged, no data cache. The down is filed with --json and approved with `gpubox approve`, as a person
approves an agent's down. About 15 min, about $0.05."""

import json

import pytest

from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.aws import t2 as harness


@pytest.mark.aws
def test_a_blank_app_deploys_serves_and_downs_with_no_model(t2):
    dep, d = t2.init_blank()
    try:
        code = (d / "app" / "deployment.py").read_text()
        # the code the Task 3 T1 served offline: its load returns no "files" or "loaded_at" for predict to read
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
        (d / "app" / "deployment.py").write_text(code)
        plan = harness.plan("deploy", d)
        assert [r for r in plan["resources"] if r["kind"] == "weights"] == []
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        r = t2.cli("invoke", "--dir", str(d), "--data", '{"x": 1}', "--json")
        assert r.returncode == 0, r.stderr.decode()
        assert json.loads(r.stdout)["body"] == {"payload": {"x": 1}}  # invoke's document holds the reply in `body`
        # down as an agent files it and a person approves it (trial 20: approving a down crashed in approved_types)
        downed = t2.cli("down", "-d", dep, "--json")
        assert downed.returncode == 3, downed.stdout.decode()[-2000:]
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "down", timeout=900)
        assert rc == 0, out[-2000:]
        assert t2.standing(dep) == []
    finally:
        assert t2.reap(dep) == []

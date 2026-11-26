"""gpubox status and gpubox invoke of an EKS deployment on the real KubeRay operator (M4 plan Task 6, Step 6): after
one deploy of the blank echo app, status reads the RayService, invoke calls it through a loopback port-forward, an
unknown route gets the runtime's own 404, a body over the cap is refused before any forward starts, and no listener
that gpubox opened outlives a call."""

from __future__ import annotations

import json
import subprocess
import time

import pytest

from gpubox.invoke import MAX_BODY
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import NS, deploy, full_plan

pytestmark = pytest.mark.network


def listeners() -> set[str]:
    """The local addresses of every listening TCP socket (ss -ltn). A check compares with <=: other processes on a
    shared host may close theirs, and only a listener gpubox left behind fails it."""
    out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, check=True).stdout  # noqa: S607
    return {line.split()[3] for line in out.splitlines()[1:]}


@pytest.fixture
def deployed(echo, approve_plan):
    _cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    return home, d, dep  # no wait: deploy's ready waits for the ready worker (fix round 2)


def test_status_says_serving_with_its_workers(deployed):
    home, d, dep = deployed
    for _ in range(30):  # the worker's own readiness probe can pass a few seconds after deploy returns
        r = run(home, "status", "--dir", str(d))
        if "1 of 1 ready" in r.stdout:
            break
        time.sleep(2)
    assert r.exit_code == 0, r.stderr
    assert r.stdout.strip() == f"{dep}: serving, workers 1 of 1 ready in {NS}"
    doc = json.loads(run(home, "status", "--dir", str(d), "--json").stdout)
    assert (doc["state"], doc["namespace"], doc["workers"]) == ("serving", NS, {"ready": 1, "desired": 1})


def test_invoke_calls_the_app_and_leaves_no_listener(deployed):
    home, d, _dep = deployed
    before = listeners()
    r = run(home, "invoke", "--data", '{"x": 1}', "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr + r.stdout
    assert json.loads(r.stdout)["body"] == {"payload": {"x": 1}}
    assert listeners() <= before
    plain = run(home, "invoke", "--data", '{"x": 1}', "--dir", str(d))
    assert plain.exit_code == 0 and json.loads(plain.stdout) == {"payload": {"x": 1}}, plain.stderr
    assert listeners() <= before


def test_an_unknown_route_gets_the_runtimes_404_and_a_big_body_never_starts_a_forward(deployed):
    home, d, _dep = deployed
    before = listeners()
    r = run(home, "invoke", "--data", "{}", "--route", "/nope", "--dir", str(d), "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code != 0 and "/predict" in (err["cause"] + err["fix"]), r.stdout
    assert listeners() <= before
    big = d / "big.json"
    big.write_text('{"x": "' + "a" * MAX_BODY + '"}')
    r = run(home, "invoke", "--file", str(big), "--dir", str(d), "--json")
    assert json.loads(r.stdout)["error"]["code"] == "body-too-large"
    assert listeners() <= before

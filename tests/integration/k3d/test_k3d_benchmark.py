"""`gpubox recommend --benchmark` of an EKS deployment on the real KubeRay operator (plan 2026-11-01 Task 2): after one
deploy of the blank echo app, the CLI files the plan (exit 3), the person's approval runs it as `gpubox approve` does,
its calls run from the plan's short-lived client pod inside the namespace to the Serve service (2026-11-02: no
port-forward), the pod is gone after, and plain recommend then shows the run. The echo app isn't an LLM, so this is
the whole-request sweep; the streamed one is tests/unit/test_bench.py's, the same client against a real OpenAI-shaped
stream on loopback, and the evidence run's on a GPU (plan Task 4)."""

from __future__ import annotations

import json
import time

import pytest

from gpubox import bench, consent
from gpubox.card import lines as card_text
from gpubox.events import validate_doc
from tests.harness import kube_harness as kh
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import deploy, full_plan
from tests.integration.k3d.test_k3d_lifecycle import claimed, ran, serving

pytestmark = pytest.mark.network


def left(cluster, dep: str) -> list[dict]:
    """The benchmark's pods still in the namespace (a deleted pod may take a few seconds to go)."""
    for _ in range(30):
        got = kh.kubectl(
            cluster, "get", "pods", f"--selector=gpubox/benchmark={dep}", "--output=json", namespace=kh.NAMESPACE
        )
        if not (items := json.loads(got.stdout)["items"]):
            return []
        time.sleep(2)
    return items


def test_a_benchmark_measures_the_serving_deployment_from_a_pod_in_its_namespace(echo, approve_plan):
    cluster, home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    serving(home, d)
    r = run(home, "recommend", "--dir", str(d), "--benchmark", "--json")
    assert r.exit_code == 3, r.stdout + r.stderr
    doc = [p for p in consent.list_pending() if p["deployment"] == dep][-1]["plan"]
    assert (doc["command"], doc["benchmark"]["llm_route"]) == ("benchmark", None)
    assert doc["resources"] == [{"kind": "pod", "name": f"gpubox-{dep}-bench", "action": "create"}]
    assert "one short-lived pod in the namespace" in (card_text.bench_line(doc) or "")
    result = claimed(doc)
    assert ran(dep) == ["plan", "consent", "benchmark"]
    steps = result["steps"]
    # the skeleton's replica takes 3 ongoing and 3 queued; Serve's 503 past them (seen at 4 and at 8 in flight on k3d)
    # ends the sweep, as a failed call should: every step but the last is clean
    assert steps[0]["concurrency"] == 1 and steps[0]["ok"] == steps[0]["calls"] > 0, steps
    assert all(s["failed"] == {} for s in steps[:-1]), steps
    assert steps[-1]["failed"] in ({}, {"ModelError": steps[-1]["calls"] - steps[-1]["ok"]}), steps
    assert "in a pod in the deployment's namespace" in result["basis"]
    assert left(cluster, dep) == []  # deleted at the end
    got = json.loads(run(home, "recommend", "--dir", str(d), "--json").stdout)
    validate_doc("recommend", got)
    assert got["rows"] == [] and got["benchmark"]["steps"] == steps and bench.last_run(dep) is not None

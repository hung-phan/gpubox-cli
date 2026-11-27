"""F1 on the real KubeRay operator (spec 2026-11-04 F1): a two-deployment pipeline app, its ingress App on [scale]'s
bounds and its Slow deployment on its own autoscaling_config. Under load Serve adds a second Slow replica, the in-tree
autoscaler adds the worker it asks for (Slow's max_replicas_per_node 1), and App stays at one replica."""

from __future__ import annotations

import json
import threading

import httpx
import pytest

from gpubox.targets.eks import portforward, render
from gpubox.targets.eks.kube import Kube
from gpubox.targets.eks.rayservice_view import RayServiceView
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import NS, deploy, full_plan, get
from tests.integration.k3d.test_k3d_idle import until, workers

pytestmark = pytest.mark.network

CODE = """import asyncio
from pathlib import Path

from gpubox_serve.ingress import Runtime
from ray import serve

APP = Path(__file__).parent


@serve.deployment(ray_actor_options={"num_cpus": 0.5})
class Slow:
    async def __call__(self, doc):
        await asyncio.sleep(2)  # holds a call in flight, so Serve sees load above Slow's target
        return {"payload": doc}


@serve.deployment(max_ongoing_requests=16, ray_actor_options={"num_cpus": 0.5})
class App:
    def __init__(self, slow):
        self.slow = slow
        self.runtime = Runtime.from_app(APP, load=lambda _: {"ready": True}, handlers={"/predict": self.call})

    async def call(self, _model, call):
        return await self.slow.remote(call.doc)

    async def __call__(self, request):
        return await self.runtime.handle(request)

    def check_health(self):
        self.runtime.check_health()


app = App.bind(Slow.bind())
"""
CONFIG = """applications:
  - name: app
    route_prefix: /
    import_path: deployment:app
    deployments:
      - name: App
      - name: Slow
        autoscaling_config: {min_replicas: 0, max_replicas: 2, target_ongoing_requests: 1}
"""
LOAD_S, SCALED_S = 240, 600


def running(cluster, dep: str) -> dict[str, int]:
    """Each Serve deployment's RUNNING replicas, from the Serve REST API on the head."""
    pods = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=head")["items"]
    head = next((p["metadata"]["name"] for p in pods if p["status"].get("phase") == "Running"), None)
    if head is None:
        return {}
    r = kh.kubectl(
        cluster,
        "exec",
        head,
        "--container=ray-head",
        "--",
        "curl",
        "-s",
        "--max-time",
        "5",
        "http://localhost:8265/api/serve/applications/",
        namespace=NS,
        check=False,
    )
    try:
        deps = json.loads(r.stdout)["applications"]["app"]["deployments"]
    except (ValueError, KeyError, TypeError):
        return {}
    return {n: sum(x["state"] == "RUNNING" for x in d.get("replicas") or []) for n, d in deps.items()}


def test_one_deployment_scales_on_its_own_bounds_while_the_other_stays(echo, approve_plan):
    cluster, _home, d, dep = echo
    (d / "app" / "deployment.py").write_text(CODE)
    (d / "app" / "config.yaml").write_text(CONFIG)
    doc = full_plan(d)
    (rs,) = [r["request"] for r in doc["requests"] if r["kind"] == "rayservice"]
    assert RayServiceView(rs).max_workers == 3  # App's [scale] max 1 plus Slow's own 2
    deploy(doc, approve_plan)
    assert until(lambda: running(cluster, dep), lambda r: r == {"App": 1, "Slow": 1}, 300)[0]
    stop, answers = threading.Event(), []

    def caller(port: int) -> None:
        with httpx.Client(trust_env=False, timeout=60) as client:
            while not stop.is_set():
                answers.append(client.post(f"http://127.0.0.1:{port}/predict", json={"x": 1}).status_code)

    with portforward.forward(Kube(cluster.admin_context, NS), render.serve_service(dep)) as port:
        threads = [threading.Thread(target=caller, args=(port,), daemon=True) for _ in range(8)]
        for t in threads:
            t.start()
        try:
            seen, took = until(lambda: running(cluster, dep), lambda r: r.get("Slow") == 2, SCALED_S)
        finally:
            stop.set()
            for t in threads:
                t.join(timeout=LOAD_S)
    print(
        "F1-SCALED",
        json.dumps({"seconds": took, "replicas": seen, "workers": len(workers(cluster, dep)), "answers": len(answers)}),
    )
    assert seen == {"App": 1, "Slow": 2}  # App kept its one replica while Slow scaled
    assert len(workers(cluster, dep)) == 2  # Slow's second replica asked the autoscaler for a worker of its own
    assert answers and set(answers) == {200}

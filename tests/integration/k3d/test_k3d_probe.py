"""The worker readiness probe on the real KubeRay operator and Ray (spike 2026-11-10's first gap): after one of two
workers is deleted, its new pod stays not Ready while its own replica starts, though the other worker's replica of the
same deployment is RUNNING, and turns Ready once its replica runs."""

from __future__ import annotations

import json
import time

import pytest

from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import NS, deploy, full_plan, get
from tests.integration.k3d.test_k3d_idle import until, workers

pytestmark = pytest.mark.network

START_S = 60  # each Late replica's start: longer than the new pod's raylet and proxy take, so the probe must wait
CODE = f"""import time
from pathlib import Path

from gpubox_serve.ingress import Runtime
from ray import serve

APP = Path(__file__).parent


@serve.deployment(ray_actor_options={{"num_cpus": 0.5}})
class Late:
    def __init__(self):
        time.sleep({START_S})  # a slow model load

    async def __call__(self, doc):
        return {{"payload": doc}}


@serve.deployment(ray_actor_options={{"num_cpus": 0.5}})
class App:
    def __init__(self, late):
        self.late = late
        self.runtime = Runtime.from_app(APP, load=lambda _: {{"ready": True}}, handlers={{"/predict": self.call}})

    async def call(self, _model, call):
        return await self.late.remote(call.doc)

    async def __call__(self, request):
        return await self.runtime.handle(request)

    def check_health(self):
        self.runtime.check_health()


app = App.bind(Late.bind())
"""
CONFIG = """applications:
  - name: app
    route_prefix: /
    import_path: deployment:app
    deployments:
      - name: App
      - name: Late
        autoscaling_config: {min_replicas: 2, max_replicas: 2}
"""


def replicas(cluster, dep: str) -> list[dict]:
    """Every replica of the app, from the Serve REST API on the head ([] while it doesn't answer)."""
    pods = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=head")["items"]
    head = next((p["metadata"]["name"] for p in pods if p["status"].get("phase") == "Running"), None)
    if head is None:
        return []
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
        return []
    return [{"deployment": n, **x} for n, d in deps.items() for x in d.get("replicas") or []]


def ready(pod: dict) -> bool:
    return any(c["type"] == "Ready" and c["status"] == "True" for c in pod["status"].get("conditions") or [])


def test_a_restarted_worker_stays_not_ready_until_its_own_replica_runs(echo, approve_plan):
    cluster, _home, d, dep = echo
    (d / "app" / "deployment.py").write_text(CODE)
    (d / "app" / "config.yaml").write_text(CONFIG)
    deploy(full_plan(d), approve_plan)
    xs, _ = until(lambda: replicas(cluster, dep), lambda xs: [x["state"] for x in xs] == ["RUNNING"] * 3, 600)
    pods = workers(cluster, dep)
    assert len(pods) == 2 and all(ready(p) for p in pods)
    app_ip = next(x["node_ip"] for x in xs if x["deployment"] == "App")
    (gone,) = [p for p in pods if p["status"]["podIP"] != app_ip]  # the worker with one Late replica and no App
    kh.kubectl(cluster, "delete", "pod", gone["metadata"]["name"], "--wait=false", namespace=NS)
    start, seen = time.monotonic(), []
    while time.monotonic() - start < 900:
        new = [p for p in workers(cluster, dep) if p["metadata"]["name"] != gone["metadata"]["name"]]
        new = [p for p in new if p["status"].get("podIP") and p["status"]["podIP"] != app_ip]
        if new:
            ip, xs = new[0]["status"]["podIP"], replicas(cluster, dep)
            mine = [x["state"] for x in xs if x.get("node_ip") == ip]
            others = [x["state"] for x in xs if x["deployment"] == "Late" and x.get("node_ip") not in {None, ip}]
            seen.append((round(time.monotonic() - start), ready(new[0]), mine, others))
            if ready(new[0]) and mine == ["RUNNING"]:
                break
        time.sleep(2)
    print("PROBE-RESTART", json.dumps(seen))
    starting = [s for s in seen if s[2] and s[2] != ["RUNNING"] and "RUNNING" in s[3]]
    assert starting, seen  # the window the old probe passed in: its own replica starting, the other Late RUNNING
    assert not any(s[1] for s in starting), seen  # never Ready in it
    assert seen and seen[-1][1] and seen[-1][2] == ["RUNNING"], seen  # Ready once its replica runs

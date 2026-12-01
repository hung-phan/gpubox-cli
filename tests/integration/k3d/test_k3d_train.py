"""A training run on EKS on the real KubeRay operator (spec 2026-11-06 B, $0): gpubox's own RayJob render, two CPU
nodes with gloo, through the product's apply (eks.train.run), status, logs, stop and down. No AWS call and no bucket:
the render takes no S3 mode, so the driver uploads nothing, and the test file rides the code ConfigMap. One stand-in:
an init container pip-installs the pyarrow S3 mode's gpubox-deps copy carries in the product (k3d has no bucket).

What it answered (2026-11-06, KubeRay 1.7.0, the pinned ray-cpu image): Q1, `import ray.train` needs pyarrow, which
the image lacks; Q3, SidecarMode runs (its container is ray-job-submitter, in the head pod), but a driver that ends
before the workers are up leaves the RayJob Initializing until its deadline, so gpubox uses K8sJobMode; Q4, Ray Train
v2 runs the loop off the main thread, where signal.signal raises (the driver's shim); Q5, its default storage path
~/ray_results isn't writable, and a local path per node works when nothing reports checkpoints."""

from __future__ import annotations

import copy
import json
import time
from typing import TYPE_CHECKING

import pytest

from gpubox import state, targets
from gpubox.config import PYARROW, TRAIN_PYARROW, AppConfig, EksConfig, TargetName, TrainConfig, UserConfig
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.ship import bundle as bundles
from gpubox.targets.eks import kube, logs, render, train
from gpubox.templates.render import render_train
from tests.harness import kube_harness as kh
from tests.harness.helpers import write_function
from tests.integration.k3d.test_k3d_deploy import MANAGED, NS, get

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.network

DEP = "tune-a1b2c3"
IMAGE = images.engine("ray-cpu").uri
RUN_S = 600
DEPS = "/gpubox/deps"
# test code, not product code: a fit that all-reduces across the ranks and saves on rank 0, and a score of one unit
FIT = """    import torch
    import torch.distributed as dist

    t = torch.ones(1)
    dist.all_reduce(t)
    print(f"step=1 loss=0.5 rank={RANK} world={WORLD_SIZE} nodes={os.environ['GPUBOX_NODES']} sum={t.item():g}", flush=True)
    if RANK == 0:
        (out / "model.txt").write_text("tuned")
    return "tuned"
"""
SCORE = '    return [{"id": "u1", "score": 1.0 if model == "tuned" else 0.0}]\n'
LOAD = '    return "base"\n'
TEST_HERE = '\nTEST = Path(__file__).with_name("test.jsonl")  # k3d: no dataset copy, the test file rides train/\n'


def with_pyarrow(job: dict) -> dict:
    """The stand-in for S3 mode's gpubox-deps copy: pip puts the pinned pyarrow in an emptyDir on PYTHONPATH."""
    job = copy.deepcopy(job)
    for g in [job["spec"]["rayClusterSpec"]["headGroupSpec"], *job["spec"]["rayClusterSpec"]["workerGroupSpecs"]]:
        pod = g["template"]["spec"]
        c = pod["containers"][0]
        c["env"] = [{**e, "value": f"{e['value']}:{DEPS}"} if e["name"] == "PYTHONPATH" else e for e in c["env"]]
        c["volumeMounts"].append({"name": "deps", "mountPath": DEPS, "readOnly": True})
        pod["volumes"].append({"name": "deps", "emptyDir": {}})
        pod["initContainers"] = [
            {
                "name": "pip",
                "image": IMAGE,
                "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                "volumeMounts": [{"name": "deps", "mountPath": DEPS}],
                "command": [
                    "python",
                    "-m",
                    "pip",
                    "install",
                    "--no-cache-dir",
                    "--no-deps",
                    "--target",
                    DEPS,
                    f"{PYARROW}=={TRAIN_PYARROW}",
                ],
            }
        ]
    return job


def plan_of(k: kube.Kube, d: Path) -> dict:
    """The approved run's plan document as plan_train renders its requests, less S3 mode."""
    cfg = AppConfig(
        DEP,
        "tune",
        "",
        "",
        "",
        TargetName.EKS_TRAINING,
        eks=EksConfig(k.context, k.namespace),
        train=TrainConfig(nodes=2, spot=False, max_runtime_s=900),
        v=3,
    )
    b = bundles.build(d / "train", extra={render.DRIVER: train.DRIVER.read_bytes()})
    env = train.run_env(cfg, revision="", cpus=2, gpus=0, bucket=None, region="us-east-1")
    m = [
        render.code_configmap(cfg, b),
        render.ManifestRenderer(cfg, render.PodInputs(IMAGE, render.code_items(b))).rayjob(env=env, bundle=b.sha256),
    ]
    render.lint(m, DEP, k.namespace, top="RayJob")
    job = with_pyarrow(m[1])
    fields = {"context": k.context, **kube.cluster_of(k.context), "namespace": NS}
    reqs = [
        train.k8s_request(m[0], None),
        {
            "kind": "rayjob",
            "name": job["metadata"]["name"],
            "action": "create",
            "api": "kubectl:apply",
            "request": job,
            "flow": train.FLOW,
        },
    ]
    return {
        "deployment": DEP,
        "command": "train",
        "target": TargetName.EKS_TRAINING,
        "plan_hash": "1" * 64,
        **fields,
        "instance_type": "k3d-node",
        "price_per_hour": "unknown",
        "model": "",
        "revision": "",
        "requests": reqs,
    }


def write_run(d: Path, marker: str = "") -> None:
    render_train(d)
    code = (d / "train" / "train.py").read_text()
    for name, body in (("load_base", LOAD), ("fit", FIT), ("score", SCORE)):
        code = write_function(code, name, body)
    (d / "train" / "train.py").write_text(code + TEST_HERE + marker)
    (d / "train" / "test.jsonl").write_text('{"id": "u1"}\n')


def started(k: kube.Kube, d: Path) -> dict:
    plan = plan_of(k, d)
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.update_deployment(DEP, target=TargetName.EKS_TRAINING, app_dir=str(d), state="initialized")
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    result = train.run(plan, em, kube=k, aws=None, app_dir=d)
    assert (result["command"], result["target"], result["job"]) == (
        "train",
        TargetName.EKS_TRAINING,
        plan["requests"][1]["name"],
    )
    return plan


def until(read, done, seconds: float, what: str):
    end = time.monotonic() + seconds
    while not done(got := read()):
        assert time.monotonic() < end, f"{what} within {seconds:.0f} s: {str(got)[-1500:]}"
        time.sleep(5)
    return got


@pytest.fixture
def k(k3d_ns, gpubox_home, monkeypatch):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    kh.k3d_pull(IMAGE)
    return cluster, kube.Kube(cluster.admin_context, kh.NAMESPACE)


def test_a_run_trains_on_two_nodes_then_stop_and_down_leave_nothing(k, approve_plan, tmp_path):
    cluster, kb = k
    d = tmp_path / "tune"
    write_run(d)
    started(kb, d)
    made = [r["resource_kind"] for r in Ledger(state.ledger_path(DEP)).records() if r["kind"] == "created"]
    assert made == ["configmap", "rayjob"]
    doc = until(lambda: train.status(DEP), lambda x: x["state"] in train.ENDED, RUN_S, "the run ends")
    assert doc["state"] == "trained", doc
    assert doc["job"]["status"] == "SUCCEEDED" and "gate" not in doc  # no bucket: no eval.json read
    st = Ledger(state.ledger_path(DEP)).replay()
    assert st.settings[f"job:{doc['job']['name']}"]["status"] == "SUCCEEDED"
    lines = [e for e in logs.entries(kb, DEP, 0, follow=False) if e["source"] == "driver"]
    steps = [e["message"] for e in lines if "step=1 loss=0.5" in e["message"]]
    assert any("rank=0 world=2 nodes=2 sum=2" in m for m in steps) and any("rank=1" in m for m in steps), steps[-5:]
    # shutdownAfterJobFinishes with ttl 0: the RayCluster and its pods go; the RayJob and its submitter stay
    until(lambda: get(cluster, "raycluster", MANAGED)["items"], lambda x: x == [], 120, "the RayCluster goes")

    # a second run (new code, so a new name) stopped while it runs: the RayJob and every pod go
    write_run(d, "# second\n")
    second = started(kb, d)["requests"][1]["name"]
    until(lambda: train.status(DEP)["state"], lambda s: s == "training", 60, "the second run trains")
    stop = targets.make_plan("stop", targets.config_for("stop", DEP), UserConfig.load(), region=None)
    assert [r["name"] for r in stop["requests"]] == [second]
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    assert targets.get(TargetName.EKS_TRAINING).apply(stop, approve_plan(stop), em)["job"] == second
    assert (state.get_deployment(DEP) or {})["state"] == "stopped"
    after = train.status(DEP)  # the RayJob is gone: what the run keeps, not "failed"
    assert after["state"] == "stopped" and f"runs/{DEP}/{second}/output/model/" in after["kept"], after
    assert get(cluster, "pod", f"--selector=ray.io/originated-from-cr-name={second}")["items"] == []

    # down: the first RayJob, its submitter Job and pods, and the code ConfigMap
    down = targets.make_plan("down", targets.config_for("down", DEP), UserConfig.load(), region=None)
    assert [r["kind"] for r in down["requests"]] == ["rayjob", "configmap"]
    result = targets.get(TargetName.EKS_TRAINING).teardown(down, approve_plan(down), em)
    assert result["receipt"]["leftovers"] == []
    for kind in ("rayjob", "raycluster", "configmap"):
        assert get(cluster, kind, MANAGED)["items"] == [], kind
    assert get(cluster, "pod", f"--selector=gpubox/deployment={DEP}")["items"] == []
    assert json.loads(state.receipt_path(DEP).read_text())["leftovers"] == []


def test_a_run_refuses_a_foreign_object_what_the_server_refuses_and_a_live_job(k, approve_plan, tmp_path):
    """train.run's apply check before any write: the code ConfigMap made by hand (foreign-object, and the index says
    failed), a RayJob the server's dry run refuses (dry-run-refused), then, after a run that starts, the same plan
    again (plan-changed: its RayJob is there since the plan). Down removes the run."""
    cluster, kb = k
    d = tmp_path / "tune"
    write_run(d, "# refusals\n")
    plan = plan_of(kb, d)
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.update_deployment(DEP, target=TargetName.EKS_TRAINING, app_dir=str(d), state="initialized")
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)

    def refused(p: dict) -> str:
        with pytest.raises(GpuboxError) as e:
            train.run(p, em, kube=kb, aws=None, app_dir=d)
        return e.value.code

    cm = plan["requests"][0]["request"]
    kb.run("apply", "--filename=-", input=json.dumps(cm).encode())
    assert refused(plan) == "foreign-object" and (state.get_deployment(DEP) or {})["state"] == "failed"
    kb.run("delete", "configmap", cm["metadata"]["name"])
    bad = copy.deepcopy(plan)
    bad["requests"][1]["request"]["spec"]["shutdownAfterJobFinishes"] = "not a boolean"
    assert refused(bad) == "dry-run-refused"
    started(kb, d)
    assert refused(plan) == "plan-changed"
    down = targets.make_plan("down", targets.config_for("down", DEP), UserConfig.load(), region=None)
    assert targets.get(TargetName.EKS_TRAINING).teardown(down, approve_plan(down), em)["receipt"]["leftovers"] == []
    assert get(cluster, "pod", f"--selector=gpubox/deployment={DEP}")["items"] == []

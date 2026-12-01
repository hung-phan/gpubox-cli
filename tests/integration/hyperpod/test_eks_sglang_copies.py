"""SGLang video on EKS through Ray Serve (research 2026-11-13: [eks] nodes = 1 is a RayService, its replicas the
copies), on p4d nodes of the session's plain Auto Mode cluster from GPUBOX_TEST_CAPACITY_RESERVATION, with
MiniMax-H3's FL2VA as test_eks_sglang.py runs it (a test fixture only), [scale] min 1, max 2, scale_in_after 2m:
1. plan and deploy: a ServiceAccount, the code ConfigMap and the RayService; one replica serves.
2. a backlog of jobs at once through `gpubox invoke --job` on one replica: Serve and the KubeRay autoscaler add the
   second worker pod (its time to created and to serving).
3. 4 jobs at once on the 2 replicas: each takes 2 (SGLang's denoise lines in each pod), and jobs/h.
4. a pod in the cluster POSTs one named job to the one Service address; status and fetch come from S3 through Ops
   (gpubox invoke --job --data '{"id": ...}' resumes it), whichever replica ran it.
5. no traffic: Serve drops a replica (scale_in_after), then KubeRay deletes the idle worker pod; then down, with the
   deployment's jobs/ prefix empty.
test_stop_and_start_on_ray_serve, its own deployment at [scale] min = max = 1: a done job left in S3 by an in-cluster
caller, a job in flight, stop (the RayService and its pods gone, the ConfigMap and ServiceAccount kept, the GPU node's
time to go), status stopped, invoke refused, start (timed back to serving), status serving, the done job fetched from
S3, the killed job's status failed, one new job, down. Run alone:

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_TEST_HYPERPOD_GPU=1 GPUBOX_AWS_REGION=us-east-1 \\
        AWS_REGION=us-east-1 uv run --group dev --group spike pytest -n 0 -m hyperpod \\
        tests/integration/hyperpod/test_eks_sglang_copies.py --cov --cov-fail-under=0

Evidence goes to docs/spikes/bench/eks-sglang.json under eks_sglang_serve (the spike's ray_serve_video beside it)."""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from gpubox.targets.cluster import spec
from gpubox.targets.eks import render
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import _deploy, _down, _plan
from tests.integration.hyperpod.test_eks_sglang import BENCH, DENOISE, FILES, JOB, MODEL, ON_GPU
from tests.integration.hyperpod.test_hp_cpu import (
    RULES,
    codes,
    drop_association,
    init,
    namespace,
    pod_identity,
    refresh,
)
from tests.integration.k3d.test_k3d_deploy import get

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]

NS = kh.NAMESPACE
BODY = {**JOB, "num_inference_steps": 10}
BACKLOG = 5  # jobs on one replica: enough to outlast the second replica's start (spike: 6.6 to 14 min)
JOBS = 4


@pytest.fixture(scope="module")
def app(auto_frame, tmp_path_factory):
    if not auto_frame.gpu:
        pytest.skip("SGLang on EKS needs a GPU node: GPUBOX_TEST_HYPERPOD_GPU=1")
    gen = namespace(auto_frame, tmp_path_factory.mktemp("eks-sglang-serve"), 16, RULES)  # two p4d at once
    a = next(gen)
    try:
        yield a
    finally:
        record("eks_sglang_serve", a.found, BENCH)
        gen.close()


FRESH = {"at": 0.0}


def fresh(app) -> None:
    """A new runner token every 20 min (it lasts an hour; the run is longer), never more often: the jobs' gpubox
    processes read the same kubeconfig file."""
    if time.monotonic() - FRESH["at"] > 1200:
        refresh(app)
        FRESH["at"] = time.monotonic()


def pods(app, dep: str, kind: str) -> list[dict]:
    """The deployment's Ray `kind` pods (head or worker), not being deleted."""
    fresh(app)
    found = get(app.cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type={kind}")["items"]
    return [p for p in found if not p["metadata"].get("deletionTimestamp")]


def on_head(app, dep: str, *cmd: str, timeout: int = 60) -> bytes:
    (head,) = [p["metadata"]["name"] for p in pods(app, dep, "head") if p["status"].get("phase") == "Running"]
    r = kh.kubectl(app.cluster, "exec", head, "--container=ray-head", "--", *cmd, namespace=NS, timeout=timeout)
    return r.stdout


def engines(app, dep: str) -> list[str]:
    """Engine's RUNNING replicas, from the Serve REST API on the head."""
    try:
        doc = json.loads(
            on_head(app, dep, "curl", "-s", "--max-time", "5", "http://localhost:8265/api/serve/applications/")
        )
        reps = doc["applications"]["gpubox-jobs"]["deployments"]["Engine"]["replicas"]
    except (ValueError, KeyError, TypeError, AssertionError):
        return []
    return [r["replica_id"] for r in reps if r.get("state") == "RUNNING"]


def denoised(app, pod: str) -> int:
    fresh(app)
    log = kh.kubectl(app.cluster, "logs", pod, "--container=sglang", "--tail=20000", namespace=NS).stdout
    return len(DENOISE.findall(log.decode(errors="replace")))


def job(app, d, name: str, body: dict) -> dict:
    out = app.g.tmp / f"{name}-{time.monotonic_ns()}.mp4"
    r = app.g.cli(
        "invoke", "--dir", str(d), "--job", "--output", str(out), "--data", json.dumps(body), "--json", timeout=5400
    )
    assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
    result = json.loads(r.stdout)["job"]
    assert out.stat().st_size == result["bytes"] > 0
    return {"job_s": result["job_s"], "bytes": result["bytes"]}  # no id: gpubox's are hex, and record refuses 12 digits


def jobs_left(app, dep: str) -> list[str]:
    """The deployment's keys under jobs/<id>/ in the gpubox bucket, without the prefix."""
    bucket = f"gpubox-{testenv.get('GPUBOX_AWS_ACCOUNT')}-{hf.REGION}"
    got = app.frame.s.client("s3").list_objects_v2(Bucket=bucket, Prefix=f"jobs/{dep}/")
    return sorted(o["Key"].removeprefix(f"jobs/{dep}/") for o in got.get("Contents", []))


def in_cluster(app, dep: str, body: dict) -> dict:
    """One job POSTed from the head pod to the Serve Service address, held to its end: its JSON answer."""
    url = f"http://{'gpubox-' + dep}-serve-svc.{NS}.svc.cluster.local:8000/"
    raw = on_head(app, dep, "curl", "-s", "--max-time", "3000", "-d", json.dumps(body), url, timeout=3600)
    return json.loads(raw)


def until(read, done, deadline_s: float, every_s: float = 10):
    start = time.monotonic()
    while not done(got := read()):
        assert time.monotonic() - start < deadline_s, got
        time.sleep(every_s)
    return got, round(time.monotonic() - start, 1)


def test_jobs_queue_route_and_autoscale_through_ray_serve(app):
    refresh(app)
    top = {"model_files": FILES, "engine_args": {"model_variant": "FL2VA"}, "preset": "auto", "scale_min": 1}
    top |= {"scale_max": 2, "scale_in_s": 120}
    d, dep = init(app, "h3s", MODEL, "--instance-type", hf.AUTO_GPU, top=top, node_selector=ON_GPU)
    pod_identity(app, d)
    found, deployed, rec = app.found, False, {"leftovers": []}
    try:
        # 1. plan and deploy
        doc = _plan(app, d)
        assert {"eks-sglang-serve", "eks-sglang-layout"} <= set(codes(doc)), codes(doc)
        kinds = [r["kind"] for r in doc["requests"] if r["api"] == "kubectl:apply"]
        assert kinds == ["serviceaccount", "configmap", "rayservice"], kinds
        found["serve_line"] = next(w["message"] for w in doc["warnings"] if w["code"] == "eks-sglang-serve")
        t0, deployed = time.monotonic(), True
        evs = _deploy(app, d, dep)
        found["deploy_s"] = round(time.monotonic() - t0, 1)
        found["phases_s"] = {
            e["phase"]: e["detail"].get("seconds") for e in evs if e["status"] == "succeeded" and e["detail"]
        }
        refresh(app)
        st = json.loads(app.g.cli("status", "--dir", str(d), "--json").stdout)
        assert st["state"] == "serving", st
        assert len(engines(app, dep)) == 1

        # 2. a backlog on one replica: the second worker pod, then its replica
        assert len(pods(app, dep, "worker")) == 1
        refresh(app)
        FRESH["at"] = time.monotonic()
        t0 = time.monotonic()
        with ThreadPoolExecutor(BACKLOG) as pool:
            backlog = [pool.submit(job, app, d, f"b{i}", BODY) for i in range(BACKLOG)]
            _, created = until(lambda: len(pods(app, dep, "worker")), lambda n: n == 2, 900, 5)
            until(lambda: len(engines(app, dep)), lambda n: n == 2, 3600, 10)
            serving = round(time.monotonic() - t0, 1)
            done = [f.result() for f in backlog]
        found["scale_up"] = {
            "backlog_jobs": BACKLOG,
            "second_pod_created_s": created,
            "second_replica_serving_s": serving,
            "pod_to_serving_min": round((serving - created) / 60, 1),
            "backlog_wall_s": round(time.monotonic() - t0, 1),
            "jobs": done,
            "spike": {"pod_created_s": 55, "pod_to_serving_min_warm_node": 6.6, "cold_node_min": "10-14"},
        }

        # 3. 4 jobs at once on 2 replicas, within scale_in_after of the backlog's end
        names = [p["metadata"]["name"] for p in pods(app, dep, "worker")]
        before = {p: denoised(app, p) for p in names}
        refresh(app)
        FRESH["at"] = time.monotonic()
        t0 = time.monotonic()
        with ThreadPoolExecutor(JOBS) as pool:
            four = list(pool.map(lambda i: job(app, d, f"q{i}", BODY), range(JOBS)))
        wall, quiet = time.monotonic() - t0, time.monotonic()  # from here one call at most: Serve keeps one replica
        per_replica = {p: denoised(app, p) - n for p, n in before.items()}
        found["four_at_once"] = {
            "jobs": four,
            "wall_s": round(wall, 1),
            "jobs_per_h": round(JOBS * 3600 / wall, 1),
            "per_replica": sorted(per_replica.values()),
            "spike": {"jobs_per_h": 34.5, "statefulset_jobs_per_h": 34.7},
        }
        assert sorted(per_replica.values()) == [2, 2], per_replica

        # 4. one named job from a pod in the cluster, to the one Service address; then status and fetch from S3
        jid = f"incluster-{uuid.uuid4().hex[:8]}"
        url = f"http://{'gpubox-' + dep}-serve-svc.{NS}.svc.cluster.local:8000/"
        t0 = time.monotonic()
        said = in_cluster(app, dep, {**BODY, "op": "submit", "id": jid})
        assert said["status"] == "done" and said["id"] == jid, said
        refresh(app)
        FRESH["at"] = time.monotonic()
        fetched = job(app, d, "resumed", {"id": jid})  # gpubox invoke --job's resume: status and fetch from S3
        assert fetched["bytes"] == said["bytes"]
        found["in_cluster"] = {
            "job_s": round(time.monotonic() - t0, 1),
            "bytes": said["bytes"],
            "address": url.replace(dep, "<id>"),
        }

        # 5. one call at most since the four ended: Serve drops a replica, then KubeRay the idle pod (timed from then)
        until(lambda: len(engines(app, dep)), lambda n: n == 1, 1800, 10)
        dropped = round(time.monotonic() - quiet, 1)
        until(lambda: len(pods(app, dep, "worker")), lambda n: n == 1, 1800, 10)
        found["scale_down"] = {
            "serve_drops_a_replica_s": dropped,
            "kuberay_deletes_the_pod_s": round(time.monotonic() - quiet, 1),
            "spike": {"serve_drops_s": 120, "kuberay_after_s": 300},
        }
    except BaseException:
        found["failed"] = why(app, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        if deployed:
            rec = _down(app, d, dep)
            found["down"] = {"leftovers": rec["leftovers"], "deleted": sorted(x["kind"] for x in rec["deleted"])}
            found["jobs_prefix_left"] = len(jobs_left(app, dep))
        drop_association(app, dep)
    assert rec["leftovers"] == [], rec
    assert found.get("jobs_prefix_left") == 0, found


def test_stop_and_start_on_ray_serve(app):
    """[eks] nodes = 1 on Ray Serve: stop deletes the RayService alone (its head, its worker and so its GPU node), the
    jobs in S3 stay; a job in flight dies with its replica and says failed once its heartbeat is stale; start makes
    the RayService again from plan.json and waits until a job goes through."""
    refresh(app)
    top = {"model_files": FILES, "engine_args": {"model_variant": "FL2VA"}, "preset": "auto", "scale_min": 1}
    top |= {"scale_max": 1}
    d, dep = init(app, "h3ss", MODEL, "--instance-type", hf.AUTO_GPU, top=top, node_selector=ON_GPU)
    pod_identity(app, d)
    found, deployed, rec = app.found.setdefault("stop_start", {}), False, {"leftovers": []}
    sel, killed = f"--selector=gpubox/deployment={dep}", f"killed-{uuid.uuid4().hex[:8]}"
    try:
        t0, deployed = time.monotonic(), True
        _deploy(app, d, dep)
        found["deploy_s"] = round(time.monotonic() - t0, 1)

        # a done job an in-cluster caller left in S3 (gpubox invoke --job deletes what it fetched), then one in flight
        kept = f"kept-{uuid.uuid4().hex[:8]}"
        assert in_cluster(app, dep, {**BODY, "op": "submit", "id": kept})["status"] == "done"
        refresh(app)
        FRESH["at"] = time.monotonic()
        with ThreadPoolExecutor(1) as pool:
            flight = pool.submit(
                app.g.cli, "invoke", "--dir", str(d), "--job", "--output", str(app.g.tmp / "killed.mp4"),
                "--data", json.dumps({**BODY, "id": killed}), "--json", timeout=1800,
            )  # fmt: skip
            until(lambda: jobs_left(app, dep), lambda keys: f"{killed}.running" in keys, 600, 5)
            time.sleep(30)  # Ops handed it to the idle replica: SGLang runs it
            refresh(app)
            t0 = time.monotonic()
            code, out = app.g.pty("stop", "--dir", str(d), timeout=1800)
            assert code == 0, out[-3000:]
            found["stop_s"] = round(time.monotonic() - t0, 1)
            try:
                cut = flight.result(timeout=900)
                found["held_call"] = {"exit": cut.returncode, "said": cut.stderr.decode(errors="replace")[-300:]}
            except Exception as e:  # recorded: the held call's end is what a person sees
                found["held_call"] = {"error": type(e).__name__}
        fresh(app)
        assert get(app.cluster, "rayservice", sel)["items"] == [] and get(app.cluster, "pod", sel)["items"] == []
        assert [i["metadata"]["name"] for i in get(app.cluster, "configmap", sel)["items"]] == [render.code_name(dep)]
        found["s3_while_stopped"] = [k.replace(kept, "<kept>").replace(killed, "<killed>") for k in jobs_left(app, dep)]
        assert kept in jobs_left(app, dep)
        st = json.loads(app.g.cli("status", "--dir", str(d), "--json").stdout)
        assert st["state"] == "stopped", st
        out = str(app.g.tmp / "refused.mp4")
        refused = app.g.cli("invoke", "--dir", str(d), "--job", "--output", out, "--data", json.dumps({"id": kept}))
        assert refused.returncode != 0 and b"is stopped" in refused.stdout + refused.stderr, refused
        # WhenEmpty, 5m; recorded, not asserted, and it makes start's a cold node. The Node object outlives the instance:
        # run 1 (2026-11-14) listed it all 15 min, while CloudTrail shows EKS terminating the p4d within ~5 min of the stop
        t0 = time.monotonic()
        while time.monotonic() - t0 < 900 and any(
            n["metadata"]["labels"].get("karpenter.sh/nodepool") == spec.POOL
            for n in app.frame._kubectl("get", "nodes")["items"]
        ):
            time.sleep(15)
        found["gpu_node_gone_after_stop_s"] = round(time.monotonic() - t0 + found["stop_s"], 1)

        refresh(app)
        t0 = time.monotonic()
        code, out = app.g.pty("start", "--dir", str(d), timeout=3600)
        assert code == 0, out[-3000:]
        found["start_to_serving_s"] = round(time.monotonic() - t0, 1)
        refresh(app)
        FRESH["at"] = time.monotonic()
        st = json.loads(app.g.cli("status", "--dir", str(d), "--json").stdout)
        assert st["state"] == "serving", st
        assert len(engines(app, dep)) == 1
        found["kept_fetched"] = job(app, d, "kept", {"id": kept})  # S3's result, through the new Ops
        out = str(app.g.tmp / "lost.mp4")
        lost = app.g.cli("invoke", "--dir", str(d), "--job", "--output", out, "--data", json.dumps({"id": killed}))
        said = (lost.stdout + lost.stderr).decode(errors="replace")
        assert lost.returncode != 0 and f"job {killed} failed" in said, said[-3000:]
        found["killed_says"] = said[said.index("failed") :][:300].replace(killed, "<killed>")
        found["job_after_start"] = job(app, d, "after", BODY)
    except BaseException:
        found["failed"] = why(app, sel)
        raise
    finally:
        if deployed:
            rec = _down(app, d, dep)
            found["down"] = {"leftovers": rec["leftovers"], "deleted": sorted(x["kind"] for x in rec["deleted"])}
            found["jobs_left_after_down"] = [k.replace(killed, "<killed>") for k in jobs_left(app, dep)]
        drop_association(app, dep)
    assert rec["leftovers"] == [], rec
    assert found.get("jobs_left_after_down") == ["<killed>.failed"], found  # down leaves results (the reaper takes it)

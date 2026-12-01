"""SGLang diffusion on Ray Serve ([eks] nodes = 1, research 2026-11-13): the RayService whose worker pod holds the
StatefulSet's sglang container, its linter (the spike's three silent traps: the autoscaler's resources quoting, the
adapter's port beside Ray's, the app's env in runtime_env), the view's reads, the Serve app's pure half and the held
job of gpubox invoke --job. Pure; the k3d tier applies the render (test_k3d_sglang.py), the cluster tier runs it
(tests/integration/hyperpod/test_eks_sglang_serve.py)."""

import asyncio
import base64
import copy
import dataclasses

import pytest
import yaml

from gpubox.config import EksConfig
from gpubox.errors import GpuboxError
from gpubox.invoke.output import open_output
from gpubox.invoke.sagemaker import run_job
from gpubox.serve_runtime import sglang_jobs, stamp
from gpubox.ship import bundle as bundles
from gpubox.targets.eks import hardware, render, sglang
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.templates.render import runtime_tree
from tests.harness.helpers import wan22_render
from tests.unit.test_eks_sglang import BUCKET, CFG, COPIER, DEP, NAME, NS, P4D, REGION, S3, SGLANG


def manifests(cfg=CFG, *, port: int = render.JOBS_PORT) -> list[dict]:
    b = bundles.adapter_bundle(jobs=True)
    env = {**wan22_render().env, "GPUBOX_SGLANG_BIND": "127.0.0.1"}
    row = hardware.row_for(P4D)
    sts = render.sglang_statefulset(
        cfg, image=SGLANG, copier=COPIER, bundle=b, env=env, row=row, gpus=8, fetch={}, s3=S3, port=port
    )
    rs = render.sglang_rayservice(cfg, image=COPIER, sglang=sts, s3=S3, output="video", bundle=b)
    return [render.service_account(cfg), render.code_configmap(cfg, b), rs]


def lint(m: list[dict], *, gpubox_cluster: bool = False) -> None:
    render.lint(m, DEP, NS, None, (BUCKET, REGION), gpubox_cluster=gpubox_cluster)


def cluster(m: list[dict]) -> dict:
    return m[-1]["spec"]["rayClusterConfig"]


def worker(m: list[dict]) -> dict:
    return cluster(m)["workerGroupSpecs"][0]


def app(m: list[dict]) -> dict:
    return yaml.safe_load(m[-1]["spec"]["serveConfigV2"])["applications"][0]


def refused(m: list[dict], match: str) -> None:
    with pytest.raises(GpuboxError, match=match):
        lint(m)


def rehash(m: list[dict]) -> list[dict]:
    """The RayService's hashes again after an edit, as a render that made the edit itself would have them."""
    rs = m[-1]
    worker(m)["template"]["metadata"]["annotations"][render.PLACEMENT] = render.placement(worker(m))
    rs["metadata"]["annotations"] |= {"gpubox/spec-sha256": "x", render.CLUSTER: render.cluster_hash(rs)}
    return m


def test_the_worker_pod_holds_ray_and_the_sglang_container_on_the_nodes_gpus():
    m = manifests()
    lint(m)
    assert [x["kind"] for x in m] == ["ServiceAccount", "ConfigMap", "RayService"]
    pod = worker(m)["template"]["spec"]
    ray, sg = pod["containers"]
    assert (ray["name"], ray["image"], sg["name"], sg["image"]) == ("ray-worker", COPIER, "sglang", SGLANG)
    assert render.GPU not in ray["resources"]["limits"] and sg["resources"]["limits"][render.GPU] == "8"
    assert {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"} in ray["env"] and "readinessProbe" not in sg
    env = {e["name"]: e["value"] for e in sg["env"]}
    assert (env["GPUBOX_SGLANG_PORT"], env["GPUBOX_SGLANG_BIND"]) == ("8099", "127.0.0.1")
    assert [v["name"] for v in pod["volumes"]] == ["code", "ray-tmp", "model", "tmp", "dshm"]
    assert [i["name"] for i in pod["initContainers"]] == [render.FETCHER] and pod["serviceAccountName"] == NAME
    assert pod["tolerations"][0] == render.GPU_TOLERATION and pod["nodeSelector"] == {**render.AMD64, **P4D}
    head = cluster(m)["headGroupSpec"]
    assert head["template"]["spec"]["serviceAccountName"] == NAME  # Ops reads S3 from the head
    assert head["rayStartParams"] == {**render.HEAD_START, "resources": render.ray_resources(render.OPS_RESOURCE)}
    view = RayServiceView(m[-1])
    assert view.jobs and view.worker_gpus == 8 and not RayServiceView(None).jobs
    # the Serve app's two deployments: Ops on the head, Engine one job a replica, one replica a worker pod
    a = app(m)
    ops, engine = a["deployments"]
    assert (a["import_path"], a["route_prefix"]) == (render.JOBS_IMPORT, "/")
    assert ops["ray_actor_options"] == {"num_cpus": 0, "resources": {render.OPS_RESOURCE: 0.5}}
    assert engine["max_ongoing_requests"] == 1 and engine["ray_actor_options"]["resources"] == {"sglang_node": 1}
    assert engine["autoscaling_config"]["target_ongoing_requests"] == 1.0
    assert a["runtime_env"]["env_vars"]["GPUBOX_JOBS_PREFIX"] == f"jobs/{DEP}/"


def test_down_deletes_the_job_results_left_in_s3(gpubox_home):
    """Audit 2026-11-17: a job that ends normally deletes its own result, but a failed, timed-out or interrupted one
    left it in jobs/<id>/ and nothing ever removed it, so `gpubox down` reported the deployment gone while its
    results kept billing as storage. The down now plans that prefix, and only for a deployment that serves jobs."""
    from gpubox import state
    from gpubox.config import UserConfig
    from gpubox.ledger import Ledger
    from gpubox.targets.base import PlanContext
    from gpubox.targets.eks import teardown, workload
    from gpubox.targets.eks.plan.lifecycle import DeployedPlanner
    from tests.unit.test_eks_preflight import FIELDS

    plan = {  # a deploy of this file's Ray Serve manifests, as the approving process writes it
        "deployment": DEP,
        "command": "deploy",
        "plan_hash": "1" * 64,
        **FIELDS,
        "idle": "on",
        "wake": "start",
        "warm_s": None,
        "requests": sglang.requests_for(manifests(), {}),
        "smoke": None,
        "contract": None,
    }
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.atomic_write_json(state.plan_path(DEP), plan)
    workload.record(Ledger(state.ledger_path(DEP)), plan)
    assert sglang.serves_jobs(DEP)  # its RayService view has jobs
    ctx = PlanContext(command="down", app=CFG, user=UserConfig(), region=None, detection=None)
    reqs = DeployedPlanner(ctx).down().requests
    jobs = [r for r in reqs if r["kind"] == "jobs"]
    assert [r["name"] for r in jobs] == [f"s3://gpubox-000000000000-us-west-2/jobs/{DEP}/"]
    assert jobs[0]["api"] == "s3:DeleteObjects" and jobs[0]["request"]["Prefix"] == f"jobs/{DEP}/"
    assert teardown.runs_requests(reqs) == jobs  # the down applies it with the run outputs' prefix delete
    # a wider or another deployment's prefix is refused, as a run's outputs are
    for bad in (f"s3://gpubox-000000000000-us-west-2/jobs/{DEP}", "s3://gpubox-000000000000-us-west-2/jobs/"):
        with pytest.raises(GpuboxError, match="foreign-resource"):
            teardown.lint([{**jobs[0], "name": bad}], DEP, account="000000000000", region="us-west-2")


def test_scale_maps_onto_serve_autoscaling_and_scale_to_zero_works():
    cfg = dataclasses.replace(CFG, preset="auto", scale_min=0, scale_max=3, idle_after_s=1800)
    m = manifests(cfg)
    lint(m)
    engine = app(m)["deployments"][1]
    c = engine["autoscaling_config"]
    assert (c["min_replicas"], c["max_replicas"], c["downscale_to_zero_delay_s"]) == (0, 3, 1800)
    assert engine["max_replicas_per_node"] == 1 and worker(m)["maxReplicas"] == 3
    assert "excludeHeadPodFromServeSvc" not in m[-1]["spec"]  # at zero the head's proxy takes the waking call


def test_a_gpubox_cluster_puts_the_worker_on_the_gpu_pool():
    cfg = dataclasses.replace(CFG, eks=EksConfig("ctx", NS, node_selector=P4D, gpubox_cluster=True))
    m = manifests(cfg)
    lint(m, gpubox_cluster=True)
    assert worker(m)["template"]["spec"]["nodeSelector"][render.NODEPOOL] == render.POOL


def test_the_autoscalers_resources_need_their_own_quotes():
    """Spike trap 1: KubeRay's autoscaler drops the first and last character and the backslashes, then parses."""
    raw = render.ray_resources("sglang_node")
    assert raw == '"{\\"sglang_node\\": 1}"' and render.autoscaler_resources(raw) == {"sglang_node": 1}
    assert render.autoscaler_resources('{"sglang_node": 1}') is None  # "Extra data": the autoscaler crash-loops
    assert render.autoscaler_resources('"[1]"') is None
    m = manifests()
    worker(m)["rayStartParams"]["resources"] = '{"sglang_node": 1}'
    refused(rehash(m), "own pair of quotes")
    m = manifests()
    worker(m)["rayStartParams"]["resources"] = render.ray_resources("other")
    refused(rehash(m), "rayStartParams aren't gpubox's")


@pytest.mark.parametrize("port", [8000, 8080])
def test_the_adapters_port_avoids_rays(port):
    """Spike trap 2: Ray's Serve proxy and metrics export own 8000 and 8080 in the pod."""
    refused(manifests(port=port), f"GPUBOX_SGLANG_PORT is {port}.*Ray owns 8000 and 8080")
    m = manifests()
    sg = worker(m)["template"]["spec"]["containers"][1]
    sg["env"] = [e for e in sg["env"] if e["name"] != "GPUBOX_SGLANG_BIND"]
    refused(rehash(m), "127.0.0.1")


def test_the_apps_env_rides_its_runtime_env():
    """Spike trap 3: the controller imports the app on the head, so a replica sees only its runtime_env's env."""
    for edit in (
        lambda e: e.pop("GPUBOX_JOBS_BUCKET"),
        lambda e: e.update(GPUBOX_JOBS_PREFIX="jobs/"),
        lambda e: e.update(GPUBOX_SGLANG_URL="http://127.0.0.1:8000"),
    ):
        m = manifests()
        doc = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])
        edit(doc["applications"][0]["runtime_env"]["env_vars"])
        m[-1]["spec"]["serveConfigV2"] = yaml.safe_dump(doc)
        refused(m, "runtime_env")


def test_the_serve_app_reads_its_env_when_a_replica_starts(monkeypatch):
    """Spike trap 3, in the app: imported long before (as the controller does), it reads the env at construction."""
    monkeypatch.setenv("GPUBOX_JOBS_BUCKET", "b-late")
    monkeypatch.setenv("GPUBOX_JOBS_PREFIX", "jobs/d/")
    monkeypatch.setenv("GPUBOX_JOBS_REGION", "us-east-1")
    monkeypatch.setenv("GPUBOX_SGLANG_OUTPUT", "video")
    ops = sglang_jobs.Ops()
    assert (ops.store.bucket, ops.store.prefix, ops.output) == ("b-late", "jobs/d/", "video")


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda p: p["containers"][1]["securityContext"].update(privileged=True), "privileged"),
        (
            lambda p: p["containers"][1].update(
                securityContext={"allowPrivilegeEscalation": False, "capabilities": {"drop": []}}
            ),
            "hardened",
        ),
        (lambda p: p["initContainers"][0].update(securityContext={"allowPrivilegeEscalation": False}), "hardened"),
        (lambda p: p["containers"][1].update(image=COPIER), "second container"),
        (lambda p: p["containers"][1].update(command=["sh"]), "second container"),
        (lambda p: p["containers"][1].update(readinessProbe={"exec": {"command": ["x"]}}), "second container"),
        (lambda p: p["containers"].pop(), "exactly"),
        (lambda p: p["containers"][0].update(command=["sh"]), "exactly one Ray container"),
        (lambda p: p["containers"][0]["resources"]["limits"].update({render.GPU: "1"}), "Ray container asks"),
        (lambda p: p["initContainers"].append(copy.deepcopy(p["initContainers"][0])), "init container"),
        (lambda p: p["volumes"].pop(), "volumes"),
        (lambda p: p.pop("serviceAccountName"), "serviceAccountName"),
    ],
)
def test_the_linter_holds_the_sglang_worker_pod(edit, match):
    m = manifests()
    edit(worker(m)["template"]["spec"])
    refused(rehash(m), match)


def test_the_ray_container_never_holds_the_gpus():
    m = manifests()
    ray, sg = worker(m)["template"]["spec"]["containers"]
    ray["resources"], sg["resources"] = sg["resources"], ray["resources"]
    refused(rehash(m), "an SGLang worker's GPUs are its sglang container's")


def test_the_linter_holds_the_serve_app_and_its_mode():
    m = manifests()
    doc = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])
    doc["applications"][0]["deployments"][1]["max_ongoing_requests"] = 4
    m[-1]["spec"]["serveConfigV2"] = yaml.safe_dump(doc)
    refused(m, "Ops and Engine deployments exactly")
    m = manifests()
    doc = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])
    doc["applications"][0]["deployments"][1]["autoscaling_config"]["max_replicas"] = 99
    m[-1]["spec"]["serveConfigV2"] = yaml.safe_dump(doc)
    refused(m, "Engine scales")
    m = manifests()
    doc = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])
    doc["applications"][0]["runtime_env"]["env_vars"].pop(stamp.ENV)
    m[-1]["spec"]["serveConfigV2"] = yaml.safe_dump(doc)
    refused(m, "replicas read their env there")
    with pytest.raises(GpuboxError, match="serviceAccountName"):  # ConfigMap mode: no ServiceAccount
        render.lint(manifests()[1:], DEP, NS, None, (BUCKET, REGION))
    m = manifests()
    worker(m)["template"]["spec"]["volumes"][0]["emptyDir"] = {"medium": "Memory"}
    with pytest.raises(GpuboxError):
        lint(rehash(m))


def test_a_configmap_plan_is_refused_on_ray_serve():
    with pytest.raises(GpuboxError) as e:
        sglang.jobs_render(None, None, reader=None, region=REGION, s3=None)  # pyrefly: ignore[bad-argument-type]
    assert e.value.code == "eks-sglang-needs-s3" and 'ship = "configmap"' in e.value.fix


def test_the_serve_app_ships_in_sglangs_bundle_and_never_in_a_ray_apps():
    files = set(bundles.adapter_bundle(jobs=True).files) - set(bundles.adapter_bundle().files)
    assert files == {"gpubox_serve/__init__.py", "gpubox_serve/sglang_jobs.py"}
    assert "sglang_jobs.py" not in runtime_tree()


def test_the_serve_app_answers_ping_and_refuses_bad_calls_before_s3():
    ops = sglang_jobs.Ops(store=sglang_jobs.Store(None, "b", "jobs/d/"))
    ops.output = "video"
    say = lambda raw: asyncio.run(ops.answer(raw))  # noqa: E731
    assert say(b"") == (200, {"ok": True, "output": "video"}) == say(b'{"op": "ping"}')
    assert say(b"{")[0] == 400 and say(b"[]")[0] == 400 and say(b'{"op": ["x"]}')[0] == 400
    assert asyncio.run(ops.held(b'{"op": "ping"}')) == (200, {"ok": True, "output": "video"})  # quick: not held
    bad_id = say(b'{"op": "status", "id": "a/b"}')
    assert bad_id[0] == 400 and "id must be" in bad_id[1]["message"] and say(b'{"op": "fetch"}') == bad_id
    assert say(b'{"op": "submit", "id": 3}')[0] == 400
    assert len(sglang_jobs.job_id({}, new=True)) == 32 and sglang_jobs.job_id({"id": "q4-0"}) == "q4-0"
    with pytest.raises(AttributeError):  # the module builds only `app`, and only inside Ray
        sglang_jobs.Engines  # noqa: B018


def test_a_held_job_says_its_id_before_the_one_call_then_fetches_from_s3(tmp_path):
    calls, said = [], []
    data = b"\x00\x00\x00\x18ftypmp42" + b"v" * 10

    def send(op: dict) -> dict:
        calls.append(op)
        if op["op"] == "submit":
            assert said == [op["id"]]  # the caller knew the key before the call returned
            return {"id": op["id"], "status": "done", "parts": 1, "bytes": len(data), "media_type": "video/mp4"}
        if op["op"] == "fetch":
            return {"b64": base64.b64encode(data).decode()}
        return {"id": op["id"], "deleted": True}

    out = open_output(tmp_path / "v.mp4", force=False)
    r = run_job(send, {"prompt": "p", "id": "mine"}, out, submitted=said.append, held=True)
    assert [c["op"] for c in calls] == ["submit", "fetch", "delete"] and r["id"] == "mine"
    assert (tmp_path / "v.mp4").read_bytes() == data
    calls.clear()
    said.clear()
    run_job(send, {"prompt": "p"}, open_output(tmp_path / "w.mp4", force=False), submitted=said.append, held=True)
    assert len(calls[0]["id"]) == 32 and said[-1] == calls[0]["id"]  # gpubox named it


def test_the_cards_idle_lines_read_engines_scaling_alone():
    from gpubox.targets.eks import card

    m = manifests(dataclasses.replace(CFG, preset="auto", scale_min=0, scale_max=2))
    assert card.idle_card("on", m[-1])["code"] == "eks-idle" and card.idle_tail(m[-1])["to_zero_copies_s"] > 0


def test_a_cancelled_job_call_holds_its_replica_until_the_job_ends():
    """Review fix 2: Serve counts the replica busy while the call runs, so a cancel waits for the job's thread."""
    import time

    async def go() -> float:
        t0 = time.monotonic()
        call = asyncio.ensure_future(sglang_jobs.to_the_end(time.sleep, 0.5))
        await asyncio.sleep(0.05)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return time.monotonic() - t0

    assert asyncio.run(go()) >= 0.5
    assert asyncio.run(sglang_jobs.to_the_end(sum, [1, 2])) == 3


def test_idle_rewrites_engines_floor_alone_and_still_lints():
    """gpubox idle on/off on this RayService: only Engine's min (Ops keeps its one replica), linted as deployed."""
    from gpubox.targets.eks.plan import lifecycle

    m = manifests(dataclasses.replace(CFG, preset="auto", scale_min=1, scale_max=2))
    for idle, low in (("on", 0), ("off", 1)):
        rs = lifecycle.idle_request(m[-1], idle)
        lint([*m[:-1], rs])
        ops, engine = yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]["deployments"]
        assert engine["autoscaling_config"]["min_replicas"] == low and ops["num_replicas"] == 1

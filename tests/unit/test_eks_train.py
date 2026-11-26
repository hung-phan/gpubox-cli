"""A training run on EKS (spec 2026-11-06 B), pure parts: the RayJob render and its lint, the driver's helpers, the
run's state from KubeRay's statuses, the plan's refusals that need no cluster, the target's config, the Pod Identity
role's PutObject, the card's view of a RayJob, the dataset's own prefix and the down's names."""

import copy
import dataclasses
import json
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from gpubox import ids, state, train_driver
from gpubox.card import cost as card_cost
from gpubox.config import (
    PYARROW,
    TRAIN_PYARROW,
    AppConfig,
    CodeConfig,
    EksConfig,
    TargetName,
    TrainConfig,
    UserConfig,
    dump_app,
    load_app_bytes,
)
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.instances import load as catalog
from gpubox.ledger import Ledger
from gpubox.ship import bundle as bundles, dataset, deps, vendor
from gpubox.ship.dataset import Dataset
from gpubox.targets import blobs
from gpubox.targets.eks import hyperpod, logs, preflight, render, ship as eks_ship, teardown, train
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.sagemaker import bootstrap, names_lint, train as sm_train
from gpubox.templates.render import render_train

DEP, NS = "tune-a1b2c3", "team-a"
BUCKET, REGION = f"gpubox-{'0' * 12}-us-east-1", "us-east-1"
IMAGE, GPU_IMAGE = images.engine("ray-cpu").uri, images.engine("ray-cuda").uri
P4D = {"node.kubernetes.io/instance-type": "p4d.24xlarge"}
EKS = EksConfig("ctx", NS, ship="s3", node_selector=P4D)
BASE = AppConfig(
    DEP,
    "tune",
    "",
    "",
    "",
    TargetName.EKS_TRAINING,
    eks=EKS,
    train=TrainConfig(spot=False),
    code=CodeConfig(dir="train"),
    v=3,
)
S3 = {
    "bucket": BUCKET,
    "prefix": f"bundles/eks/{DEP}/{'1' * 64}/",
    "region": REGION,
    "deps": True,
    "weights": None,
    "data": f"bundles/eks/{DEP}/{'2' * 64}/",
}


def cfg(nodes: int = 1, **eks) -> AppConfig:
    e = dataclasses.replace(EKS, **eks)
    return dataclasses.replace(BASE, eks=e, train=TrainConfig(spot=False, nodes=nodes))


@pytest.fixture
def code(tmp_path):
    render_train(tmp_path)
    return bundles.build(tmp_path / "train", extra={render.DRIVER: train.DRIVER.read_bytes()})


def job_of(c: AppConfig, b, *, gpus: int = 8, s3: dict | None = S3) -> list[dict]:
    row = catalog()["ml.p4d.24xlarge"]
    env = train.run_env(c, revision="", cpus=80, gpus=gpus, bucket=BUCKET if s3 else None, region=REGION)
    out = [
        render.code_configmap(c, b),
        render.ManifestRenderer(c, render.PodInputs(GPU_IMAGE if gpus else IMAGE, render.code_items(b), s3)).rayjob(
            env=env, bundle=b.sha256, row=row if gpus else None, gpus=gpus
        ),
    ]
    return [render.service_account(c), *out] if s3 else out


def lint(m: list[dict]) -> None:
    render.lint(m, DEP, NS, None, (BUCKET, REGION) if m[0]["kind"] == "ServiceAccount" else None, top="RayJob")


def groups(job: dict) -> tuple[dict, dict]:
    spec = job["spec"]["rayClusterSpec"]
    return spec["headGroupSpec"], spec["workerGroupSpecs"][0]


def env_of(group: dict) -> dict:
    return {e["name"]: e["value"] for e in group["template"]["spec"]["containers"][0]["env"]}


def test_the_rayjob_runs_n_gpu_workers_and_a_gpu_free_head(code):
    m = job_of(cfg(nodes=2, efa=True), code)
    lint(m)
    job = m[-1]
    head, worker = groups(job)
    assert (worker["replicas"], worker["minReplicas"], worker["maxReplicas"], worker["groupName"]) == (2, 2, 2, "gpu")
    res = worker["template"]["spec"]["containers"][0]["resources"]
    assert res["requests"][render.GPU] == res["limits"][render.GPU] == "8" and res["requests"][render.EFA] == "4"
    assert head["rayStartParams"]["num-gpus"] == "0" and env_of(head)["NVIDIA_VISIBLE_DEVICES"] == "void"
    # the 2026-11-07 run: a GPU run's head runs the Ray LLM image and the driver, so it gets the LLM head's size
    assert head["template"]["spec"]["containers"][0]["resources"]["requests"] == {
        "cpu": str(render.LLM_HEAD_CPU),
        "memory": f"{render.LLM_HEAD_GIB}Gi",
    }
    assert "readinessProbe" not in worker["template"]["spec"]["containers"][0]  # Serve's: a run serves nothing
    assert all(v["name"] != render.TOKEN_VOLUME for v in head["template"]["spec"]["volumes"])
    for k, v in render.JOB_FIXED.items():
        assert job["spec"][k] == v
    assert job["spec"]["activeDeadlineSeconds"] == 7200
    assert job["metadata"]["name"] == ids.model_name(DEP, {**render.unnamed(job["spec"]), "bundle": code.sha256})
    assert (
        render.ManifestRenderer(cfg(nodes=2, efa=True), render.PodInputs(GPU_IMAGE, [])).rayjob(env={}, bundle="other")[
            "metadata"
        ]["name"]
        != job["metadata"]["name"]
    )
    assert job["metadata"]["labels"]["gpubox/deployment"] == DEP
    assert worker["template"]["metadata"]["annotations"][render.DO_NOT_DISRUPT[0]] == "true"
    for g in (head, worker):
        e = env_of(g)
        assert (e["GPUBOX_BUCKET"], e[render.OUTPUT_ENV]) == (
            BUCKET,
            f"runs/{DEP}/{job['metadata']['name']}/output/model/",
        )
        assert (e["GPUBOX_NODES"], e["GPUBOX_GPUS"], e["GPUBOX_DATA"], e["GPUBOX_OUT"]) == (
            "2",
            "8",
            render.S3_DATA,
            train.OUT,
        )
        assert e["AWS_EC2_METADATA_DISABLED"] == "true" and e["PYTHONPATH"].endswith(render.S3_DEPS)
        assert e["RAY_LOG_TO_STDERR"] == "0"  # the workers' prints reach the driver
    inits = [c["name"] for c in worker["template"]["spec"]["initContainers"]]
    assert inits == [render.DEPS_FETCHER, render.DATA_FETCHER]
    sub = job["spec"]["submitterPodTemplate"]["spec"]
    assert (
        sub["containers"][0]["name"] == render.SUBMITTER
        and sub["nodeSelector"] == head["template"]["spec"]["nodeSelector"]
    )
    assert m[1]["data"]  # the code ConfigMap carries train/ and the driver
    # without [eks] efa, no EFA device; the same spec renders the same name
    plain = job_of(cfg(), code)[-1]
    assert render.EFA not in groups(plain)[1]["template"]["spec"]["containers"][0]["resources"]["requests"]
    assert job_of(cfg(), code)[-1]["metadata"]["name"] == plain["metadata"]["name"]


def test_the_lint_refuses_what_a_tampered_plan_could_change(code):
    m = job_of(cfg(nodes=2, efa=True), code)
    cpu = job_of(cfg(), code, gpus=0, s3=None)
    lint(cpu)
    assert "initContainers" not in groups(cpu[-1])[1]["template"]["spec"]  # no S3 mode: no copies

    def refused(edit, manifests=m, top: str = "RayJob") -> str:
        bad = copy.deepcopy(manifests)
        edit(bad)
        with pytest.raises(GpuboxError) as e:
            render.lint(bad, DEP, NS, None, (BUCKET, REGION) if bad[0]["kind"] == "ServiceAccount" else None, top=top)
        return e.value.cause

    job = lambda b: b[-1]  # noqa: E731
    assert "submissionMode" in refused(lambda b: job(b)["spec"].update(submissionMode="SidecarMode"))
    assert "activeDeadlineSeconds" in refused(lambda b: job(b)["spec"].update(activeDeadlineSeconds=10))
    assert "submitterPodTemplate" in refused(
        lambda b: job(b)["spec"]["submitterPodTemplate"]["spec"].update(nodeSelector={"kubernetes.io/arch": "arm64"})
    )
    assert "submitterPodTemplate" in refused(
        lambda b: job(b)["spec"]["submitterPodTemplate"]["spec"]["containers"][0].update(command=["sh"])
    )
    assert "fixed pods" in refused(lambda b: groups(job(b))[1].update(replicas=1))
    assert "spec's hash" in refused(lambda b: job(b)["metadata"].update(name=f"gpubox-{DEP}-00000000"))
    assert "metadata.name" in refused(lambda b: job(b)["metadata"].update(name="gpubox-other-a1b2c3-00000000"))
    c = cfg()
    elsewhere = render.ManifestRenderer(c, render.PodInputs(IMAGE, render.code_items(code), S3)).rayjob(
        bundle=code.sha256, env=train.run_env(c, revision="", cpus=2, gpus=0, bucket="gpubox-x", region=REGION)
    )
    assert "GPUBOX_BUCKET" in refused(lambda b: b.__setitem__(-1, elsewhere))  # hashed whole, in another bucket
    assert "lack the RayJob" in refused(lambda b: b.pop())
    assert "ray.io/v1 RayService" in refused(lambda _b: None, top="RayService")
    assert "init containers" in refused(
        lambda b: groups(job(b))[1]["template"]["spec"]["initContainers"][-1]["command"].__setitem__(
            -2, f"s3://{BUCKET}/bundles/eks/other-a1b2c3/{'2' * 64}/"
        )
    )  # another deployment's dataset
    assert "code ConfigMap" in refused(lambda b: b.pop(0), manifests=cpu)
    assert "bundle" in refused(lambda b: b[1]["metadata"]["annotations"].update({"gpubox/bundle": "x"}))


def test_the_driver_helpers(tmp_path):
    assert train_driver.scaling(2, 8, 96) == {"num_workers": 16, "use_gpu": True, "resources_per_worker": {"GPU": 1}}
    assert train_driver.scaling(2, 0, 2) == {"num_workers": 2, "use_gpu": False, "resources_per_worker": {"CPU": 2}}
    env = train_driver.rank_env(3, 1, 16, 2)
    assert (env["RANK"], env["LOCAL_RANK"], env["WORLD_SIZE"]) == ("3", "1", "16")
    assert (env["GPUBOX_RANK"], env["GPUBOX_WORLD_SIZE"], env["GPUBOX_NODES"]) == ("3", "16", "2")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "w.bin").write_bytes(b"x")
    (tmp_path / "eval.json").write_text("{}")
    assert [k for _, k in train_driver.output_keys(tmp_path, "runs/d/j/output/model/")] == [
        "runs/d/j/output/model/a/w.bin",
        "runs/d/j/output/model/eval.json",
    ]
    import signal

    seen: dict = {}
    assert train_driver.changed(tmp_path / "none-yet", "p/", seen) == []  # no GPUBOX_OUT yet: nothing to sync
    todo = train_driver.changed(tmp_path, "p/", seen)
    assert len(todo) == 2 and train_driver.changed(tmp_path, "p/", seen) == todo  # not uploaded yet: still to do
    seen.update({k: m for _, k, m in todo})  # both uploaded
    assert train_driver.changed(tmp_path, "p/", seen) == []  # nothing changed since
    (tmp_path / "eval.json").write_text('{"v": 1}')
    assert [k for _, k, _ in train_driver.changed(tmp_path, "p/", seen)] == ["p/eval.json"]
    calls: list[int] = []

    def sync() -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("throttled")  # a periodic sync's failure doesn't stop the next

    finish = train_driver.sync_every(0.01, sync)
    while len(calls) < 3:
        threading.Event().wait(0.01)
    finish()
    n = len(calls)
    threading.Event().wait(0.05)
    assert len(calls) == n  # stopped, after its last sync

    real = signal.signal
    try:
        train_driver.quiet_signals()
        got: list = []
        t = threading.Thread(target=lambda: got.append(signal.signal(signal.SIGUSR1, lambda *_a: None)))
        t.start()
        t.join()
        assert got == [signal.getsignal(signal.SIGUSR1)]  # off the main thread: kept, no ValueError
        assert signal.signal(signal.SIGUSR1, signal.SIG_DFL) is not None  # the main thread's still sets it
    finally:
        signal.signal = real


@pytest.mark.parametrize(
    ("status", "want"),
    [
        ({}, ("training", None)),
        ({"jobDeploymentStatus": "Running", "jobStatus": "RUNNING"}, ("training", None)),
        ({"jobDeploymentStatus": "Complete", "jobStatus": "SUCCEEDED"}, ("trained", None)),
        ({"jobDeploymentStatus": "Complete", "jobStatus": "STOPPED"}, ("stopped", None)),
    ],
)
def test_job_state_from_kuberays_statuses(status, want):
    assert train.job_state({"status": status}) == want


def test_a_failed_run_says_why():
    state_, fix = train.job_state({"status": {"jobDeploymentStatus": "Failed", "reason": "DeadlineExceeded"}})
    assert state_ == "failed" and fix and fix.startswith("max runtime reached")
    state_, fix = train.job_state(
        {
            "status": {
                "jobDeploymentStatus": "Failed",
                "jobStatus": "FAILED",
                "message": "Job entrypoint command failed with exit code 1",
            }
        }
    )
    assert state_ == "failed" and fix and "exit code 1" in fix and "gpubox logs" in fix
    assert train.job_doc({"metadata": {"name": "j"}, "status": {"jobStatus": "FAILED", "startTime": "t"}}) == {
        "name": "j",
        "status": "FAILED",
        "deployment_status": None,
        "start": "t",
        "end": None,
    }


def test_the_plan_refusals_that_need_no_cluster():
    row, gpus = train.hardware_of(cfg())
    assert (row.type, gpus) == ("ml.p4d.24xlarge", 8)
    assert train.hardware_of(cfg(nodes=2, efa=True))[1] == 8
    assert train.hardware_of(cfg(spot=True))[1] == 8  # [eks] spot places the workers (spot_line)
    for c, code in (
        (cfg(node_selector={}), "eks-train-needs-type"),
        (cfg(nodes=2), "train-nodes-need-efa"),
        (cfg(node_selector={"node.kubernetes.io/instance-type": "c5.xlarge"}, efa=True), "efa-not-on-type"),
    ):
        with pytest.raises(GpuboxError) as e:
            train.hardware_of(c)
        assert e.value.code == code
    with pytest.raises(ValueError, match=r"\[eks\]"):
        train.hardware_of(dataclasses.replace(BASE, eks=None))


def prepared(*names: str) -> sm_train.TrainPrepared:
    lock = vendor.Lock(
        "requirements.txt",
        "0" * 64,
        "ray-cpu",
        "d",
        "s",
        "3.13",
        "x86_64",
        tuple(vendor.Pin(n, "1", "") for n in names),
        (),
    )
    v = vendor.Vendored(
        vendor.Input("requirements.txt", b"", "requirements.txt"), lock, deps.Packed("0" * 64, 1, 1, Path("x"))
    )
    ds = Dataset("0" * 64, (), "test.jsonl", "0" * 64)
    return sm_train.TrainPrepared(
        "p4d.24xlarge", images.engine("ray-cpu"), None, [], ds, bundles.build_files([]), v if names else None, []
    )


def test_a_run_vendors_pyarrow():
    cpu = images.engine("ray-cpu")
    train.check_pyarrow(prepared(PYARROW), cpu)
    train.check_pyarrow(prepared(), images.engine("ray-llm"))  # a GPU run's image has it
    for p in (prepared(), prepared("numpy")):
        with pytest.raises(GpuboxError) as e:
            train.check_pyarrow(p, cpu)
        assert e.value.code == "eks-train-needs-pyarrow" and f"{PYARROW}=={TRAIN_PYARROW}" in e.value.fix


def test_the_last_run_and_this_one(gpubox_home):
    st = Ledger(state.ledger_path(DEP)).replay()
    train.refuse(st, None, "gpubox-x", None)
    train.refuse(st, None, "gpubox-x", {"metadata": {"name": "old"}, "status": {"jobDeploymentStatus": "Complete"}})
    with pytest.raises(GpuboxError) as e:
        train.refuse(st, None, "gpubox-x", {"metadata": {"name": "old"}, "status": {"jobDeploymentStatus": "Running"}})
    assert e.value.code == "train-running"
    with pytest.raises(GpuboxError) as e:
        train.refuse(st, {"metadata": {}}, "gpubox-x", None)
    assert e.value.code == "run-exists"
    assert train.last_job(st) is None


def test_the_objects_requests():
    sa = render.service_account(BASE)
    assert train.k8s_request(sa, None)["action"] == "create"
    assert train.k8s_request(sa, sa)["action"] == "none"
    other = copy.deepcopy(sa)
    other["metadata"]["annotations"]["gpubox/spec-sha256"] = "x"
    assert train.k8s_request(sa, other)["action"] == "update"


def test_config_for_an_eks_training_run():
    head = 'v = 3\ndeployment = "tune-a1b2c3"\napp = "tune"\nmodel = ""\nrevision = ""\ntarget = "eks-training"\n'
    eks = '[eks]\ncontext = "ctx"\nnamespace = "team-a"\nship = "s3"\n'
    c = load_app_bytes((head + eks + "[train]\n").encode(), Path("gpubox.toml"))
    assert c.train and c.train.spot is False and c.eks and c.eks.ship == "s3"
    assert load_app_bytes(dump_app(c).encode(), Path("gpubox.toml")).train == c.train
    with pytest.raises(GpuboxError) as e:
        load_app_bytes((head + eks + "[train]\nspot = true\n").encode(), Path("gpubox.toml"))
    assert e.value.code == "eks-train-no-spot"
    for text, word in ((head + "[train]\n", "needs an [eks] table"), (head + eks, "needs a [train] table")):
        with pytest.raises(GpuboxError) as e:
            load_app_bytes(text.encode(), Path("gpubox.toml"))
        assert word in e.value.cause


def test_the_pod_identity_role_writes_the_runs_outputs_only_for_a_run():
    serving = bootstrap.eks_print("0" * 12, REGION, BUCKET, "c", NS, DEP)
    run = bootstrap.eks_print("0" * 12, REGION, BUCKET, "c", NS, DEP, train=True)
    assert all("runs/" not in json.dumps(s) for s in serving["permissions_policy"]["Statement"])
    assert all("jobs/" not in json.dumps(s) for s in run["permissions_policy"]["Statement"])  # a run serves no job
    put = run["permissions_policy"]["Statement"][-1]
    assert (put["Action"], put["Resource"]) == ("s3:PutObject", f"arn:aws:s3:::{BUCKET}/runs/{DEP}/*")


def test_the_card_reads_a_rayjob(code):
    m = job_of(cfg(), code)
    reqs = [
        {"kind": "rayjob", "name": m[-1]["metadata"]["name"], "action": "create", "request": m[-1]},
        {
            "kind": "dataset",
            "name": "d",
            "action": "create",
            "request": {"Files": ["a", "test.jsonl"], "Sizes": {"a": 3, "test.jsonl": 2}, "Test": "test.jsonl"},
        },
    ]
    view = card_cost.training_of(reqs)
    assert view
    assert (view["max_runtime_s"], view["spot"], view["image"], view["network"]) == (7200, False, GPU_IMAGE, "open")
    assert (view["files"], view["bytes"]) == (2, 5) and view["output"].startswith(f"s3://{BUCKET}/runs/{DEP}/")
    assert card_cost.training_of([reqs[1]]) is None


def test_the_dataset_rides_the_deployments_own_prefix(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test.jsonl").write_text("{}\n")
    scanned, _files = dataset.scan(tmp_path / "data", "test.jsonl")
    ds = dataclasses.replace(scanned, root=f"bundles/eks/{DEP}/")
    assert ds.prefix == f"bundles/eks/{DEP}/{ds.digest}/"
    entry = sm_train.dataset_entry(BASE, ds, bucket=BUCKET)
    down = blobs.blob_request("dataset", BUCKET, ds.prefix, DEP)
    names_lint.check([down], DEP, account="0" * 12, region=REGION)
    with pytest.raises(GpuboxError):
        names_lint.check(
            [blobs.blob_request("dataset", BUCKET, ds.prefix, "other-a1b2c3")],
            "other-a1b2c3",
            account="0" * 12,
            region=REGION,
        )
    assert entry["name"] == f"s3://{BUCKET}/{ds.prefix}"
    again, _ = sm_train.check_dataset(entry["request"], tmp_path)  # the apply's scan keeps the plan's prefix
    assert again.prefix == ds.prefix


def test_the_down_deletes_this_deployments_rayjobs_first():
    name = f"gpubox-{DEP}-0123abcd"
    reqs = [
        {"kind": k, "name": n, "action": "delete", "api": teardown.API, "request": {"kind": k, "name": n}}
        for k, n in (("rayjob", name), ("configmap", render.code_name(DEP)))
    ]
    teardown.lint(reqs, DEP)
    assert teardown.ORDER[0] == "rayjob" and "rayjob" in teardown.BILLABLE
    other = [
        {
            **reqs[0],
            "name": "gpubox-other-a1b2c3-0123abcd",
            "request": {"kind": "rayjob", "name": "gpubox-other-a1b2c3-0123abcd"},
        }
    ]
    with pytest.raises(GpuboxError):
        teardown.lint(other, DEP)
    assert teardown.sweep_selectors(DEP, jobs=True)[0] == ("rayjob", f"gpubox/deployment={DEP}")


def test_the_quota_need_and_rights_of_a_run(code):
    need = preflight.need(job_of(cfg(nodes=2, efa=True), code)[-1])
    assert need["requests.nvidia.com/gpu"] == 16 and need["pods"] == 3
    assert ("create", "rayjobs.ray.io") in preflight.TRAIN_RIGHTS
    assert not any("rayservices" in r or "portforward" in r for _, r in preflight.TRAIN_RIGHTS)


def test_logs_read_the_submitter_and_a_failed_data_copy():
    pod = {
        "status": {
            "containerStatuses": [{"name": render.SUBMITTER, "state": {"running": {}}}],
            "initContainerStatuses": [{"name": render.DATA_FETCHER, "state": {"terminated": {"exitCode": 1}}}],
        }
    }
    assert logs.reads(pod) == [(render.SUBMITTER, False), (render.DATA_FETCHER, False)]
    assert logs.SOURCES[render.SUBMITTER] == "driver"


def test_the_run_env_on_the_pods():
    c = dataclasses.replace(BASE, model="org/m", env={"MINE": "1"})
    env = train.run_env(c, revision="a" * 40, cpus=4, gpus=0, bucket=None, region=REGION)
    assert env["GPUBOX_WEIGHTS"] == render.S3_WEIGHTS and env["MINE"] == "1" and "GPUBOX_BUCKET" not in env
    assert "GPUBOX_GPUS" not in env and env["GPUBOX_NODES"] == "1" and "NCCL_DEBUG" not in env
    gpu = train.run_env(
        dataclasses.replace(BASE, env={"NCCL_DEBUG": "WARN"}), revision="", cpus=4, gpus=8, bucket=None, region=REGION
    )
    assert (gpu["NCCL_DEBUG"], gpu["NCCL_DEBUG_SUBSYS"]) == ("WARN", "INIT,NET")  # [env] wins over gpubox's


def ledgered(dep: str = DEP) -> str:
    """A run's ledger as run() leaves it: the header at an EKS-shaped cluster, its ConfigMap and RayJob created."""
    name = f"gpubox-{dep}-0123abcd"
    led = Ledger(state.ledger_path(dep))
    state.dep_dir(dep).mkdir(parents=True, exist_ok=True)
    led.append(
        "header",
        deployment=dep,
        target=TargetName.EKS_TRAINING,
        plan_hash="1" * 64,
        command="train",
        context="ctx",
        cluster_arn=f"arn:aws:eks:{REGION}:{'0' * 12}:cluster/c",
        cluster_server="https://x",
        cluster_ca_sha256="0" * 64,
        namespace=NS,
    )
    for kind, n in (("configmap", render.code_name(dep)), ("rayjob", name)):
        led.append("intent", resource_kind=kind, name=n)
        led.append("created", resource_kind=kind, name=n, uid="u")
    state.update_deployment(dep, target=TargetName.EKS_TRAINING, state="training")
    return name


def test_stop_and_down_plan_from_the_ledger(gpubox_home):
    from gpubox.targets.base import PlanContext

    name = ledgered()
    c = train.EksTrainingTarget().config_for("stop", DEP)
    assert (c.target, c.eks, c.train) == (TargetName.EKS_TRAINING, EksConfig("ctx", NS), TrainConfig(spot=False))
    ctx = PlanContext(command="stop", app=c, user=UserConfig.load(), region=None, detection=None)
    stop = train.plan_stop(ctx)
    assert [(r["kind"], r["name"], r["action"]) for r in stop.requests] == [("rayjob", name, "delete")]
    assert stop.warnings == [train.STOP]
    down = train.plan_down(dataclasses.replace(ctx, command="down"))
    assert [r["kind"] for r in down.requests] == ["rayjob", "configmap"]
    purged = train.plan_down(dataclasses.replace(ctx, command="down", app=dataclasses.replace(c, purge=True)))
    assert purged.requests[-1]["name"] == f"s3://{BUCKET}/runs/{DEP}/" and purged.target_fields["account"] == "0" * 12
    assert train.EksTrainingTarget().config_for("down", DEP).target == TargetName.EKS_TRAINING
    state.update_deployment(DEP, state="trained")
    with pytest.raises(GpuboxError) as e:
        train.EksTrainingTarget().plan(ctx)
    assert e.value.code == "not-running"
    for bad in (
        lambda: train.EksTrainingTarget().config_for("deploy", DEP),
        lambda: train.EksTrainingTarget().plan(dataclasses.replace(ctx, command="idle")),
        lambda: train.EksTrainingTarget().apply({"command": "deploy"}, None, None),
    ):
        with pytest.raises(GpuboxError) as e:
            bad()
        assert e.value.code == "not-for-training"


def test_status_needs_no_cluster_before_a_run_and_after_a_down(gpubox_home):
    state.update_deployment(DEP, target=TargetName.EKS_TRAINING, state="initialized")
    assert train.EksTrainingTarget().status(DEP)["state"] == "initialized"  # no ledger: no cluster call
    state.update_deployment(DEP, state="deleted")
    assert train.status(DEP) == {"v": 1, "deployment": DEP, "target": TargetName.EKS_TRAINING, "state": "deleted"}


def test_status_after_a_stop_reports_the_stopped_run_not_an_earlier_live_one(gpubox_home):
    first = ledgered()
    led, second = Ledger(state.ledger_path(DEP)), f"gpubox-{DEP}-4567cdef"
    led.append("intent", resource_kind="rayjob", name=second)
    led.append("created", resource_kind="rayjob", name=second, uid="u2")
    led.append("deleted", resource_kind="rayjob", name=second)  # what stop's teardown leaves
    assert train.last_job(led.replay()) == first  # the first run's RayJob stays until down
    state.update_deployment(DEP, state="stopped")
    doc = train.status(DEP)  # no cluster call: it reports the stopped run from the ledger
    assert doc["state"] == "stopped" and render.run_output(DEP, second) in doc["kept"], doc
    assert doc["price_per_hour"] == "unknown"  # no approved plan on disk
    price = {"usd": 2.4, "source": "static us-east-1 EC2 On-Demand rate, x 2 instances", "as_of": "2026-11-01"}
    state.atomic_write_json(state.plan_path(DEP), {"price_per_hour": price})
    assert train.status(DEP)["price_per_hour"] == price  # the plan's estimate, which the dashboard's rate reads


# --- deploy --from-run on EKS (plan step 9)
APP = "app-a1b2c3"
RUN = sm_train.RunSource(
    prefix=f"runs/{DEP}/gpubox-{DEP}-0123abcd/output/model/",
    files=(("eval.json", '"e1"'), ("model.txt", '"e2"')),
    gate={"verdict": "passed"},
    warnings=(),
)


def app_manifests(tmp_path, run: bool) -> list[dict]:
    from gpubox.templates.render import render_app

    render_app(tmp_path)
    c = AppConfig(APP, "app", "", "", "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3)
    s3 = {
        "bucket": BUCKET,
        "prefix": f"bundles/eks/{APP}/{'d' * 64}/",
        "weights": None,
        "region": REGION,
        "deps": False,
        **({"run": True} if run else {}),
    }
    return render.manifests(c, image=IMAGE, bundle=bundles.build(tmp_path / "app"), env={}, fetch=None, s3=s3)


def test_a_from_run_worker_copies_the_runs_output_from_its_own_prefix(tmp_path):
    m = app_manifests(tmp_path, run=True)
    render.lint(m, APP, NS, None, (BUCKET, REGION))
    worker = m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]
    (init,) = worker["initContainers"]
    assert (init["name"], init["command"][-2:]) == (
        render.RUN_FETCHER,
        [f"s3://{BUCKET}/bundles/eks/{APP}/{'d' * 64}/gpubox-run/", render.S3_RUN],
    )
    assert f"GPUBOX_RUN: {render.S3_RUN}" in m[-1]["spec"]["serveConfigV2"]
    head = m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    assert "initContainers" not in head  # the head serves no model: only the workers read the run
    assert "GPUBOX_RUN" not in app_manifests(tmp_path / "plain", run=False)[-1]["spec"]["serveConfigV2"]
    bad = copy.deepcopy(m)
    bad[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["initContainers"][0]["command"][
        -2
    ] = f"s3://{BUCKET}/runs/{DEP}/"
    with pytest.raises(GpuboxError) as e:
        render.lint(bad, APP, NS, None, (BUCKET, REGION))
    assert "init containers" in e.value.cause


def test_s3_of_carries_the_run_into_the_prefix_and_its_name():
    p = prepared()
    p = dataclasses.replace(p, deps=None)
    c = AppConfig(APP, "app", "", "", "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3)
    plain, _ = eks_ship.s3_of(c, p, None, BUCKET, REGION)
    s3, reqs = eks_ship.s3_of(c, p, None, BUCKET, REGION, RUN)
    q = reqs[-1]["request"]
    assert (q["Run"], q["RunFiles"]) == (RUN.prefix, [["eval.json", '"e1"'], ["model.txt", '"e2"']])
    assert s3["run"] is True and "run" not in plain and s3["prefix"] != plain["prefix"]  # the run moves the digest


def test_a_run_serves_on_the_target_it_ran_on(gpubox_home):
    sm_train.check_target(DEP, TargetName.EKS_TRAINING, TargetName.EKS_TRAINING)
    sm_train.check_target(DEP, "sagemaker-training", "sagemaker-training")
    for ran, on, code in (
        (TargetName.EKS_TRAINING, "sagemaker-training", "from-run-other-target"),
        ("sagemaker-training", TargetName.EKS_TRAINING, "from-run-other-target"),
        ("eks", TargetName.EKS_TRAINING, "run-not-found"),
        (None, TargetName.EKS_TRAINING, "run-not-found"),
    ):
        with pytest.raises(GpuboxError) as e:
            sm_train.check_target(DEP, ran, on)
        assert e.value.code == code
    st = Ledger(state.ledger_path(DEP)).replay()
    assert sm_train.eks_last_run(st) == (None, None)
    name = ledgered()
    led = Ledger(state.ledger_path(DEP))
    assert sm_train.eks_last_run(led.replay()) == (name, None)  # not ended, as status saw it
    led.append("setting", key=f"job:{name}", value={"status": "SUCCEEDED"})
    assert sm_train.eks_last_run(led.replay()) == (name, "Completed")
    head = 'v = 3\ndeployment = "app-a1b2c3"\napp = "app"\nmodel = ""\nrevision = ""\n'
    eks = '[eks]\ncontext = "ctx"\nnamespace = "team-a"\n'
    assert load_app_bytes((head + f'from_run = "{DEP}"\ntarget = "eks"\n' + eks).encode(), Path("x")).from_run == DEP


def test_from_run_on_eks_needs_s3_mode():
    from gpubox.targets.base import PlanContext

    c = AppConfig(APP, "app", "", "", "custom", TargetName.EKS, eks=EksConfig("ctx", NS), from_run=DEP, v=3)
    ctx = PlanContext(command="deploy", app=c, user=UserConfig.load(), region=None, detection=None)
    p: Any = prepared()  # the refusal reads no prepare
    no_run = dataclasses.replace(ctx, app=dataclasses.replace(c, from_run=""))
    assert deploy_plan.DeployPlanner.of(no_run).from_run(p, "configmap", REGION, image_key="ray-cpu") is None
    with pytest.raises(GpuboxError) as e:
        deploy_plan.DeployPlanner.of(ctx).from_run(p, "configmap", REGION, image_key="ray-cpu")
    assert e.value.code == "from-run-needs-s3"


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_plan_train_refuses_before_any_cluster_or_aws_call(gpubox_home, tmp_path, monkeypatch):
    """A kubeconfig file of its own (kubectl config view reads it; nothing calls a server): the refusals plan_train
    makes from gpubox.toml and the kubeconfig alone."""
    from gpubox.targets.base import PlanContext

    arn = f"arn:aws:eks:{REGION}:{'0' * 12}:cluster/c"
    kc = tmp_path / "kubeconfig"
    kc.write_text(
        json.dumps(
            {
                "apiVersion": "v1",
                "kind": "Config",
                "users": [{"name": "u", "user": {}}],
                "clusters": [{"name": arn, "cluster": {"server": "https://127.0.0.1:1"}}],
                "contexts": [{"name": "ctx", "context": {"cluster": arn, "user": "u"}}],
            }
        )
    )
    monkeypatch.setenv("KUBECONFIG", str(kc))
    ctx = PlanContext(command="train", app=cfg(), user=UserConfig.load(), region=None, detection=None)
    cases = (
        (dataclasses.replace(ctx, app=cfg(ship="configmap")), "eks-train-needs-s3"),
        (dataclasses.replace(ctx, app=cfg(nodes=2)), "train-nodes-need-efa"),
        (dataclasses.replace(ctx, namespace="other"), "context-differs"),
    )
    for c, code in cases:
        with pytest.raises(GpuboxError) as e:
            train.EksTrainingTarget().plan(c)
        assert e.value.code == code


def test_a_spot_run_places_its_workers_as_a_spot_deploy(code):
    pooled = cfg(spot=True, gpubox_cluster=True)
    for gpus in (8, 0):
        m = job_of(pooled, code, gpus=gpus)
        render.lint(m, DEP, NS, None, (BUCKET, REGION), gpubox_cluster=True, top="RayJob")
        head, worker = groups(m[-1])
        assert worker["template"]["spec"]["nodeSelector"][render.NODEPOOL] == render.worker_pool(bool(gpus), True)
        assert head["template"]["spec"]["nodeSelector"][render.NODEPOOL] == render.HEAD_POOL[render.NODEPOOL]
        assert train.spot_of(m[-1])
    assert not train.spot_of(job_of(cfg(gpubox_cluster=True), code)[-1])  # on-demand by default
    line = train.spot_line(8, True)
    assert line["code"] == "eks-train-spot" and "ends the run" in line["message"] and "last synced" in line["message"]
    assert train.spot_line(8, False)["code"] == "spot-unused"  # another cluster's pools decide


HP = hyperpod.HyperPod(
    "arn:aws:sagemaker:us-east-1:000000000000:cluster/abcdefghijkl",
    "hp",
    "InService",
    False,
    (
        hyperpod.Group("cpu", ("ml.m5.4xlarge",), {"ml.m5.4xlarge": 1}, ()),
        hyperpod.Group("gpu", ("ml.p4d.24xlarge",), {"ml.p4d.24xlarge": 2}, ()),
    ),
)


def test_a_run_on_hyperpod_sits_where_a_deploy_would(code):
    c, placement, picks = train.hp_place(cfg(nodes=2, efa=True), HP, catalog()["ml.p4d.24xlarge"], 8, REGION)
    assert (picks["worker"], picks["worker_running"], picks["head"]) == ("ml.p4d.24xlarge", 2, "ml.m5.4xlarge")
    assert c.eks and c.eks.node_selector[render.INSTANCE_LABEL] == "ml.p4d.24xlarge"
    room = dataclasses.replace(placement, room=((60, 1000, 8),))
    env = train.run_env(c, revision="", cpus=80, gpus=8, bucket=BUCKET, region=REGION)
    m = [
        render.service_account(c),
        render.code_configmap(c, code),
        render.ManifestRenderer(c, render.PodInputs(GPU_IMAGE, render.code_items(code), S3, room)).rayjob(
            env=env, bundle=code.sha256, row=catalog()["ml.p4d.24xlarge"], gpus=8
        ),
    ]
    render.lint(m, DEP, NS, None, (BUCKET, REGION), top="RayJob")
    head, worker = groups(m[-1])
    w, h = worker["template"]["spec"], head["template"]["spec"]
    assert w["affinity"] == render.HEALTH_AFFINITY and h["affinity"] == render.HEALTH_AFFINITY
    assert w["nodeSelector"][render.INSTANCE_LABEL] == "ml.p4d.24xlarge"
    assert h["nodeSelector"][render.INSTANCE_LABEL] == "ml.m5.4xlarge"
    assert w["containers"][0]["resources"]["requests"]["cpu"] == "60"  # the node's free room, under its usable share
    auto = train.hp_place(cfg(), dataclasses.replace(HP, auto_head=True), catalog()["ml.p4d.24xlarge"], 8, REGION)
    assert auto[2]["head"] is None and auto[1].head_auto
    for bad, row, code_ in (
        (cfg(node_selector={**P4D, "team": "a"}), "ml.p4d.24xlarge", "hyperpod-node-selector"),
        (cfg(), "ml.g5.xlarge", "hyperpod-no-group"),
    ):
        with pytest.raises(GpuboxError) as e:
            train.hp_place(bad, HP, catalog()[row], 1, REGION)
        assert e.value.code == code_
    with pytest.raises(ValueError, match=r"needs gpubox.toml's \[eks\]"):
        train.hp_place(dataclasses.replace(cfg(), eks=None), HP, catalog()["ml.p4d.24xlarge"], 8, REGION)


def test_multi_node_on_hyperpod_needs_nodes_that_advertise_efa():
    def node(efa: str | None, ready: str = "True") -> dict:
        alloc = {"cpu": "96", **({render.EFA: efa} if efa is not None else {})}
        return {
            "metadata": {"name": "n", "labels": {render.HEALTH: "Schedulable"}},
            "status": {"allocatable": alloc, "conditions": [{"type": "Ready", "status": ready}]},
        }

    assert train.advertises_efa([node("4"), node("4")])
    assert train.advertises_efa([node("4"), node(None, ready="False")])  # only the schedulable ones count
    assert not train.advertises_efa([node("4"), node(None)])
    assert not train.advertises_efa([node("0")]) and not train.advertises_efa([])

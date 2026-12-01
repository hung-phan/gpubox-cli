"""A training run on EKS for real (spec 2026-11-06 B): 2 x p4d.24xlarge with [eks] efa on the session's gpubox-made
Auto Mode cluster, then deploy --from-run of it on the same cluster. Runs only on purpose, alone, with the GPU switch
and the plain Auto Mode frame:

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_TEST_HYPERPOD_GPU=1 GPUBOX_AWS_REGION=us-east-1 \
        AWS_REGION=us-east-1 uv run --group dev --group spike pytest -n 0 -m hyperpod \
        tests/integration/hyperpod/test_train_eks.py

(a) A no-model train.py whose fit times NCCL all-reduces from 8 KB to 1 GB and 30 DDP steps on all 16 ranks (the
SageMaker test's DIST_FIT): trained, world=16, NCCL's NET/OFI lines (EFA) in gpubox logs, the gate passed, and
rank 0's file under runs/<id>/<job>/output/model/. (b) A blank S3-mode app deployed --from-run that run, reading the
run's file at GPUBOX_RUN. Then both downs (the run's with --purge), drop_association for both, nothing left.

Cost (an estimate: on-demand EC2, the cluster's own nodes): 2 x p4d.24xlarge at about $32.77/h each, about $1.10 a
minute together, for the nodes' launch, the image pulls and the run (max runtime 40 min): about $30-50; plus the
serving app's one p4d-free CPU worker and the frame's own cluster. Then python -m tests.reaper.reap --verify."""

from __future__ import annotations

import dataclasses
import json
import time
from types import SimpleNamespace

import pytest

from gpubox import config
from gpubox.config import APP_FILE
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.harness.helpers import echo_data, echo_train, write_function
from tests.integration.aws import t2
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import APPLY_S, _deploy, _down, _left, _lines
from tests.integration.hyperpod.test_hp_cpu import RULES, drop_association, init, namespace, pod_identity, refresh
from tests.integration.k3d.test_k3d_deploy import get

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]

NS, CTX = kh.NAMESPACE, kh.CONFINED_CONTEXT
NODES, GPUS = 2, 8  # p4d.24xlarge: 8 A100s and 4 EFA devices each
MAX_RUNTIME_S = 2400
RUN_S = MAX_RUNTIME_S + 1800  # the nodes' launch and the CUDA image's pull come first
ON_P4D = {INSTANCE_LABEL: hf.AUTO_GPU, "topology.kubernetes.io/zone": hf.AUTO_GPU_ZONE}  # Karpenter makes them
# the runner's Role for a run: the RayJobs too (preflight.TRAIN_RIGHTS)
TRAIN_RULES = [*RULES, {"apiGroups": ["ray.io"], "resources": ["rayjobs"], "verbs": kh._WRITE}]
READ_RUN = (
    "    import json\n    import os\n    from pathlib import Path\n\n"
    '    return json.loads((Path(os.environ["GPUBOX_RUN"]) / "model.json").read_text())'
)
SERVE_RUN = "    return {**model, **call.doc}"
# tests/integration/aws/test_t2_train_nodes.py's fit: on every rank, NCCL all-reduces from 8 KB to 1 GB, then 30 DDP
# steps; rank 0 prints the numbers and saves model.json
DIST_FIT = (
    "    import os\n    import time\n\n    import torch\n    import torch.distributed as dist\n\n"
    "    rank, world = dist.get_rank(), dist.get_world_size()\n"
    '    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))\n'
    "    for size in (8 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20, 1 << 30):\n"
    "        x = torch.ones(size // 4, device=dev)\n"
    "        for _ in range(5):\n            dist.all_reduce(x)\n"
    "        torch.cuda.synchronize()\n        t0 = time.perf_counter()\n"
    "        for _ in range(20):\n            dist.all_reduce(x)\n"
    "        torch.cuda.synchronize()\n        dt = (time.perf_counter() - t0) / 20\n"
    "        if rank == 0:\n"
    '            print(f"allreduce bytes={size} ms={dt * 1e3:.3f} busbw_GBps={2 * (world - 1) / world * size / dt / 1e9:.2f} world={world}", flush=True)\n'
    "    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(8192, 8192).to(dev), device_ids=[dev.index])\n"
    "    opt = torch.optim.SGD(model.parameters(), lr=1e-3)\n"
    "    batch = torch.randn(64, 8192, device=dev)\n"
    "    for step in range(30):\n"
    "        if step == 10:\n            torch.cuda.synchronize()\n            t0 = time.perf_counter()\n"
    "        opt.zero_grad()\n        model(batch).square().mean().backward()\n        opt.step()\n"
    "    torch.cuda.synchronize()\n"
    "    if rank == 0:\n"
    '        print(f"ddp step_ms={(time.perf_counter() - t0) / 20 * 1e3:.2f} world={world}", flush=True)\n'
    '        (out / "model.json").write_text(json.dumps({"tuned": True, "world": world}))\n'
    '    return {"tuned": True}'
)


@pytest.fixture(scope="module")
def app(auto_frame, tmp_path_factory):
    if not auto_frame.gpu:
        pytest.skip("the EKS training run runs only with GPUBOX_TEST_HYPERPOD_GPU=1 (2 x p4d.24xlarge)")
    gen = namespace(auto_frame, tmp_path_factory.mktemp("train-eks"), NODES * GPUS, TRAIN_RULES)
    a = next(gen)
    try:
        yield a
    finally:
        record("train_eks", a.found)
        gen.close()


def wait_run(a, dep: str) -> dict:
    """`gpubox status` until the run ends (it reads the RayJob, and once trained its eval.json)."""
    end = time.monotonic() + RUN_S
    while True:
        refresh(a)
        r = a.g.cli("status", "-d", dep, "--json", timeout=300)
        assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
        doc = json.loads(r.stdout)
        if doc["state"] in {"trained", "stopped", "failed"}:
            return doc
        assert time.monotonic() < end, f"the run is {doc['state']} after {RUN_S} s: {doc}"
        time.sleep(60)


def outputs(a, prefix: str) -> list[str]:
    """The keys under `prefix` in the test account's gpubox bucket, read as the admin."""
    bucket = f"gpubox-{testenv.get('GPUBOX_AWS_ACCOUNT')}-{hf.REGION}"
    pages = a.frame.s.client("s3").get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return [o["Key"][len(prefix) :] for p in pages for o in p.get("Contents", [])]


def test_a_run_on_two_p4d_trains_over_efa_then_serves_from_run(app):
    r = app.g.cli(
        "train",
        "init",
        "--on",
        "eks",
        "--context",
        CTX,
        "-n",
        NS,
        "--instance-type",
        hf.AUTO_GPU,
        "--dir",
        str(app.g.tmp / "tune"),
        "--json",
        timeout=300,
    )
    assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
    run = SimpleNamespace(d=app.g.tmp / "tune", dep=_lines(r)[-1]["deployment"])
    cfg = config.load_app(run.d / APP_FILE)
    assert cfg.eks and cfg.train
    t2.rewrite_app(
        run.d,
        dataclasses.replace(
            cfg,
            eks=dataclasses.replace(cfg.eks, efa=True, node_selector=ON_P4D),
            train=dataclasses.replace(cfg.train, nodes=NODES, max_runtime_s=MAX_RUNTIME_S, max_cost_usd=100.0),
        ),
    )
    script = run.d / "train" / "train.py"
    script.write_text(write_function(echo_train(script.read_text(encoding="utf-8")), "fit", DIST_FIT))
    echo_data(run.d / "data")
    serve = None
    try:
        pod_identity(app, run.d)  # the admin's role for the run: its prefix, and PutObject on runs/<id>/
        filed = app.g.cli("train", "run", "--dir", str(run.d), "--json", timeout=900)
        assert filed.returncode == 3, filed.stdout.decode()[-3000:] + filed.stderr.decode()[-3000:]
        refresh(app)
        rc, out = app.g.on_pty("approve", "-d", run.dep, "--command", "train", timeout=APPLY_S)
        assert rc == 0 and "training job started" in " ".join(out.split()), out[-3000:]
        st = wait_run(app, run.dep)
        app.found["run"] = {k: st.get(k) for k in ("state", "job", "fix")}
        if st["state"] != "trained":  # the pods' own account of it, before the frame's teardown takes them
            pods = get(app.cluster, "pod", f"--selector=gpubox/deployment={run.dep}")["items"]
            app.found["run_pods"] = [
                {
                    "name": p["metadata"]["name"],
                    "phase": p["status"].get("phase"),
                    "containers": [
                        {
                            "name": c["name"],
                            "restarts": c.get("restartCount"),
                            "state": c.get("state"),
                            "last": c.get("lastState"),
                        }
                        for c in p["status"].get("containerStatuses", [])
                    ],
                }
                for p in pods
            ]
        assert st["state"] == "trained" and st["gate"]["verdict"] == "passed", json.dumps(st)  # whole: its fix says why
        refresh(app)
        logs = app.g.cli("logs", "-d", run.dep, "--since", "3h", timeout=600).stdout.decode(errors="replace")
        lines = [x for x in logs.splitlines() if "allreduce bytes=" in x or "ddp step_ms=" in x]
        net = sorted({x.split("NET/", 1)[1].split()[0] for x in logs.splitlines() if "NET/" in x})
        app.found.update(nccl=lines, net=net)
        assert len(lines) == 7 and all("world=16" in x for x in lines), lines
        assert any(n.startswith("OFI") for n in net), net  # NCCL ran on the aws-ofi-nccl plugin (EFA)
        job = st["job"]["name"]
        assert {"model.json", "eval.json"} <= set(outputs(app, f"runs/{run.dep}/{job}/output/model/"))

        # (b) a blank S3-mode app on the CPU pool serves the run's file from GPUBOX_RUN
        d, dep = init(app, "serve", "--blank", edit={"load": READ_RUN, "predict": SERVE_RUN}, top={"from_run": run.dep})
        serve = SimpleNamespace(d=d, dep=dep)
        pod_identity(app, d)
        plan = app.g.cli("plan", "--dir", str(d), "--json", timeout=600)
        assert plan.returncode == 0, plan.stdout.decode()[-3000:] + plan.stderr.decode()[-3000:]
        assert json.loads(plan.stdout)["gate"]["verdict"] == "passed"
        evs = _deploy(app, d, dep)
        assert [e for e in evs if e["status"] == "failed"] == []
        inv = app.g.cli("invoke", "--data", '{"x": 1}', "--dir", str(d), "--json", timeout=600)
        assert inv.returncode == 0 and json.loads(inv.stdout)["body"] == {"tuned": True, "world": 16, "x": 1}, (
            inv.stdout.decode()[-3000:]
        )
    except BaseException:
        app.found["failed"] = why(app, f"--selector=gpubox/deployment={run.dep}")
        raise
    finally:
        if serve is not None:
            rec = _down(app, serve.d, serve.dep)
            assert rec["leftovers"] == [] and _left(app.cluster, serve.dep) == [], rec
            drop_association(app, serve.dep)
        refresh(app)
        rc, out = app.g.pty("down", "--purge", "--dir", str(run.d), timeout=1800)
        assert rc == 0, out[-3000:]
        drop_association(app, run.dep)
        assert (
            _left(app.cluster, run.dep) == []
            and get(app.cluster, "rayjob", f"--selector=gpubox/deployment={run.dep}")["items"] == []
        )
        assert outputs(app, f"runs/{run.dep}/") == [] and outputs(app, f"bundles/eks/{run.dep}/") == []

"""T2: a training run on 2 ml.p4d.24xlarge instances (spec 2026-11-06 A, distributed training). The echo run with a
fit that, on all 16 ranks, times NCCL all-reduces from 8 KB to 1 GB and 30 steps of a small DDP model, printing
rank 0's numbers. Trained, the gate passes on rank 0's eval.json, the logs show gpubox's torchrun launcher and NCCL
on EFA (the aws-ofi-nccl plugin's NET/OFI lines), the output holds rank 0's file, then `down --purge` leaves nothing.
On demand (the account has no p4d spot training quota); max runtime 40 min. Cost: 2 x ml.p4d.24xlarge training, about
$1.04 a minute together, about $15-25 for its billed minutes (at most about $42, its max runtime)."""

import json

import pytest

from gpubox import state
from tests.harness.helpers import echo_data, echo_train, write_function
from tests.integration.aws import t2 as harness

INSTANCE = "ml.p4d.24xlarge"
NODES = 2
MAX_RUNTIME_S = 2400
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
pytestmark = [
    pytest.mark.aws,
    pytest.mark.aws_gpu(reason=f"{NODES} {INSTANCE} training instances; the GPU quotas are small"),
    pytest.mark.aws_instances(NODES),
]


def test_a_run_on_two_p4d_trains_over_efa_and_rank_0_writes_the_output(t2):
    dep, d = t2.init_train(
        "nodes", instance_type=INSTANCE, spot=False, max_runtime_s=MAX_RUNTIME_S, nodes=NODES, max_cost_usd=100.0
    )
    try:
        script = d / "train" / "train.py"
        script.write_text(write_function(echo_train(script.read_text(encoding="utf-8")), "fit", DIST_FIT))
        echo_data(d / "data")
        assert t2.cli("train", "run", "--dir", str(d), timeout=600).returncode == 3  # filed for approval
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "train")
        assert rc == 0 and "training job started" in " ".join(out.split()), out[-2000:]
        st = t2.wait_run(dep, timeout_s=MAX_RUNTIME_S + 1800)
        assert st["state"] == "trained" and st["gate"]["verdict"] == "passed", st
        harness.measured("train-nodes-run", **t2.job_times(st["job"]["name"]))
        r = t2.cli("logs", "-d", dep, "--since", "3h", timeout=600)
        logs = r.stdout.decode(errors="replace")
        assert r.returncode == 0 and "gpubox-launch: torchrun --nnodes=2" in logs, logs[-3000:]
        lines = [x for x in logs.splitlines() if "allreduce bytes=" in x or "ddp step_ms=" in x]
        net = sorted({x.split("NET/", 1)[1].split()[0] for x in logs.splitlines() if "NET/" in x})
        harness.measured("train-nodes-nccl", lines=lines, net=net)
        assert len(lines) == 7 and all("world=16" in x for x in lines), lines
        assert any(n.startswith("OFI") for n in net), net  # NCCL ran on the aws-ofi-nccl plugin (EFA)
        rc, out = t2.pty("down", "--purge", "--dir", str(d))
        assert rc == 0, out[-2000:]
        rec = json.loads(state.receipt_path(dep).read_text(encoding="utf-8"))
        assert rec["leftovers"] == [] and len(rec["training_jobs"]) == 1, rec
        assert t2.standing(dep, harness.gone_prefixes((*harness.ledger_prefixes(dep), f"runs/{dep}/"), rec)) == []
    finally:
        assert t2.reap(dep, (f"runs/{dep}/",)) == []

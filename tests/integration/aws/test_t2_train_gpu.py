"""T2: a training run on ml.p4d.24xlarge sees its GPU (S4's open question: the Ray CUDA image on a training host). The
echo run (tests/harness/helpers.py) with a fit that does one matmul on the device and prints `cuda=<torch.cuda.is_available()>`;
on-demand (`spot = false`: the account has no p4d spot training quota, test_t2_train_nodes.py), max runtime capped
at 30 min. Trained, its logs say cuda=True, then `down --purge` and nothing standing. It holds gpu.lock and one
instance slot, and never retries on another type. Every GPU test on p4d (human 2026-11-17: the account has no
ml.g6.xlarge). Cost: one ml.p4d.24xlarge training job ($25.2513/h, instances.json 2026-10-31) for about 10-15 billed
minutes, about $4-6.50 (at most $12.63, its max runtime)."""

import json

import pytest

from gpubox import state
from tests.harness.helpers import echo_data, echo_train, write_function
from tests.integration.aws import t2 as harness

INSTANCE = "ml.p4d.24xlarge"
MAX_RUNTIME_S = 1800  # the bound of a run that hangs: the default 2 h would be $50.50 on demand
GPU_FIT = (
    "    import torch\n\n"
    '    dev = "cuda" if torch.cuda.is_available() else "cpu"\n'
    "    x = torch.ones(256, 256, device=dev)\n"
    '    print(f"cuda={torch.cuda.is_available()} sum={float((x @ x).sum())}", flush=True)\n'
    '    (out / "model.json").write_text(json.dumps({"tuned": True}))\n    return {"tuned": True}'
)
pytestmark = [
    pytest.mark.aws,
    pytest.mark.aws_gpu(reason=f"one {INSTANCE} training job; the GPU quotas are small"),
    pytest.mark.aws_instances(1),
]


def test_a_gpu_run_sees_cuda_on_the_ray_cuda_image_then_down_purge_leaves_nothing(t2):
    dep, d = t2.init_train("gpu", instance_type=INSTANCE, spot=False, max_runtime_s=MAX_RUNTIME_S)
    try:
        script = d / "train" / "train.py"
        script.write_text(write_function(echo_train(script.read_text(encoding="utf-8")), "fit", GPU_FIT))
        echo_data(d / "data")
        assert t2.cli("train", "run", "--dir", str(d), timeout=600).returncode == 3  # filed for approval
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "train")
        assert rc == 0 and f"training job started on {INSTANCE}; it bills" in " ".join(out.split()), out[-2000:]
        st = t2.wait_run(dep, timeout_s=MAX_RUNTIME_S + 1800)  # its max runtime and the wait for it to start
        assert st["state"] == "trained" and st["gate"]["verdict"] == "passed", st  # a capacity failure names its cause
        harness.measured("train-gpu-run", **t2.job_times(st["job"]["name"]))
        r = t2.cli("logs", "-d", dep, "--since", "3h", timeout=600)
        assert r.returncode == 0 and b"cuda=True" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
        rc, out = t2.pty("down", "--purge", "--dir", str(d))
        assert rc == 0, out[-2000:]
        rec = json.loads(state.receipt_path(dep).read_text(encoding="utf-8"))
        assert rec["leftovers"] == [] and len(rec["training_jobs"]) == 1, rec
        harness.measured("train-gpu-down", **harness.down_record(dep, rec))
        assert t2.standing(dep, harness.gone_prefixes((*harness.ledger_prefixes(dep), f"runs/{dep}/"), rec)) == []
    finally:
        assert t2.reap(dep, (f"runs/{dep}/",)) == []

"""gpubox's launcher for a SageMaker training job on more than one instance (spec 2026-11-06 A), shipped beside
train.py in the code channel as gpubox_launch.py: the standard library only. It reads SageMaker's resourceconfig.json
(`current_host`, `hosts`), and runs torchrun on every host: one process per GPU, host 0 the rendezvous. NCCL logs
its network choice at start (NCCL_DEBUG=INFO, the INIT and NET lines only), so the job's logs say whether it uses EFA
("NET/OFI" lines) or TCP ("NET/Socket"). A value the person set in [env] wins."""

import json
import os
import sys
from pathlib import Path

CONFIG = Path("/opt/ml/input/config/resourceconfig.json")
PORT = "29500"
NCCL_ENV = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET"}


def torchrun_argv(cfg: dict, script: str) -> list[str]:
    """torchrun's command line for this host (pure): every host, its rank in `hosts`, host 0's address, all GPUs."""
    hosts = list(cfg["hosts"])
    return [
        "torchrun",
        f"--nnodes={len(hosts)}",
        f"--node-rank={hosts.index(cfg['current_host'])}",
        f"--master-addr={hosts[0]}",
        f"--master-port={PORT}",
        "--nproc-per-node=gpu",
        script,
    ]


def main() -> None:
    argv = torchrun_argv(json.loads(CONFIG.read_text(encoding="utf-8")), str(Path(__file__).with_name("train.py")))
    for k, v in NCCL_ENV.items():
        os.environ.setdefault(k, v)
    print("gpubox-launch:", " ".join(argv), flush=True)
    os.execvp(argv[0], argv)  # noqa: S606  # a fixed torchrun line; SIGTERM reaches torchrun, then every rank


if __name__ == "__main__":
    sys.exit(main())

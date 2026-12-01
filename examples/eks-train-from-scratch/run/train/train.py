"""A training script for a SageMaker training job, written by `gpubox train init`. Edit it to train your model.

gpubox runs it as the job's entrypoint (`python train.py`: the container's main process) on the image your
deployment serves on, network isolated, with these set:
- GPUBOX_WEIGHTS: the base model's staged files (read-only; unset when gpubox.toml names no model);
- GPUBOX_DATA: your data/ folder; GPUBOX_TEST: the held-out test file ([train] test), which fit() never gets;
- GPUBOX_OUT: where you save what your serving app loads; `gpubox deploy --from-run` mounts it at GPUBOX_RUN;
- GPUBOX_GPUS: the instance's GPUs (unset on a CPU type); GPUBOX_CPUS: its vCPUs.

Write load_base, fit and score (each marked EDIT), and list in requirements.txt (beside gpubox.toml) only what they
import that the image lacks; gpubox vendors it. The rest is gpubox's contract: score() runs on the test file before
and after fit(), and main() writes GPUBOX_OUT/eval.json, which the deploy gate reads: one score per independent unit
(a document, a user, a template; never two rows of one), the mean of those scores being the metric you decide on.
`gpubox stop` and the max runtime send SIGTERM: main() then writes an incomplete eval.json and keeps whatever fit()
saved in GPUBOX_OUT so far (the job has 120 s). A spot interruption restarts this script from the start. Print plain
`step=<n> loss=<x>` lines, not progress bars: `gpubox logs` shows them.

With [train] nodes above 1, or several GPUs: one process per GPU runs this file (torchrun on SageMaker, Ray Train
on EKS). RANK, LOCAL_RANK and WORLD_SIZE are set, and main() starts the NCCL process group before load_base. Every
process runs load_base and fit; only RANK 0 scores and writes GPUBOX_OUT and eval.json. So in fit(), save on RANK 0
only, and return a model that score() can use on RANK 0 alone (for example, load the saved model back).

Put your training files in data/ (beside gpubox.toml). The held-out test file is test.jsonl there unless
gpubox.toml's [train] test names another; fit() never gets it.
"""

import hashlib
import json
import os
import signal
import sys
from pathlib import Path

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
DATA = Path(os.environ.get("GPUBOX_DATA", "data"))
TEST = Path(os.environ.get("GPUBOX_TEST", "data/test.jsonl"))
OUT = Path(os.environ.get("GPUBOX_OUT", "out"))
# what fit() trains on: every data file but the held-out test file and gpubox's manifest (the leakage guard)
TRAIN_FILES = [p for p in sorted(DATA.rglob("*")) if p.is_file() and p not in {TEST, DATA / "gpubox-manifest.json"}]
RANK, WORLD_SIZE = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
METRIC = "accuracy"  # one test flower is one unit: 1.0 when the predicted species is right, else 0.0
HIGHER_IS_BETTER = True
EPOCHS, LR, HIDDEN = 300, 0.01, 16


class Stopped(BaseException):  # a BaseException, so a library's `except Exception` can't swallow the stop
    pass


def on_sigterm(signum, frame):
    raise Stopped


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_rows() -> list[dict]:
    return [r for f in TRAIN_FILES if f.suffix == ".jsonl" for r in rows(f)]


def load_base(weights: str):
    """No base model (`weights` is ""): a new, untrained network, 4 features -> HIDDEN -> one logit per species,
    with the feature scaling taken from the training rows. Its score before fit() is about chance."""
    import torch

    torch.manual_seed(0)
    train = train_rows()
    species = sorted({r["label"] for r in train})
    x = torch.tensor([r["features"] for r in train])
    net = torch.nn.Sequential(torch.nn.Linear(4, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, len(species)))
    return {"net": net, "species": species, "mean": x.mean(0).tolist(), "std": x.std(0).tolist()}


def features(model, batch: list[dict]):
    import torch

    x = torch.tensor([r["features"] for r in batch])
    return (x - torch.tensor(model["mean"])) / torch.tensor(model["std"])


def fit(base, files: list[Path], out: Path):
    """Full-batch Adam for a fixed number of epochs (no checkpoint is picked, so no validation split), then save the
    weights and the scaling to out/: model.pt and model.json, which the serving app loads from GPUBOX_RUN."""
    import torch

    train = [r for f in files if f.suffix == ".jsonl" for r in rows(f)]
    net, index = base["net"], {s: i for i, s in enumerate(base["species"])}
    x, y = features(base, train), torch.tensor([index[r["label"]] for r in train])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    net.train()
    for step in range(1, EPOCHS + 1):
        loss = torch.nn.functional.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 50 == 0:
            print(f"step={step} loss={loss.item():.4f}", flush=True)
    net.eval()
    if RANK == 0:
        out.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), out / "model.pt")
        meta = {"hidden": HIDDEN, "species": base["species"], "mean": base["mean"], "std": base["std"]}
        (out / "model.json").write_text(json.dumps(meta), encoding="utf-8")
    return base


def score(model, test: Path) -> list[dict]:
    """One {"id", "score"} per test flower: 1.0 when the top species is the row's label."""
    import torch

    test_rows = rows(test)
    with torch.no_grad():
        top = model["net"](features(model, test_rows)).argmax(-1).tolist()
    return [
        {"id": r["id"], "score": float(model["species"][k] == r["label"])} for r, k in zip(test_rows, top, strict=True)
    ]


def write_eval(base: list[dict] | None, tuned: list[dict] | None, *, complete: bool) -> None:
    # float(): numpy and torch scalars don't json.dumps; str(): the gate wants string ids
    b = [(str(u["id"]), float(u["score"])) for u in base or []]
    t = [(str(u["id"]), float(u["score"])) for u in tuned or []]
    first_b, first_t = {}, {}
    for pairs, first in ((b, first_b), (t, first_t)):
        for i, x in pairs:
            first.setdefault(i, x)
    if complete and (len(first_b) != len(b) or len(first_t) != len(t) or first_b.keys() != first_t.keys()):
        print("base and tuned scored different or repeated units: eval.json is marked incomplete", flush=True)
        complete = False
    units = [{"id": i, "base": x, "tuned": first_t[i]} for i, x in first_b.items() if i in first_t]
    doc = {
        "v": 1,
        "metric": METRIC,
        "higher_is_better": HIGHER_IS_BETTER,
        "complete": complete,
        "test_sha256": hashlib.sha256(TEST.read_bytes()).hexdigest(),
        "units": units,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.json.tmp").write_text(json.dumps(doc), encoding="utf-8")
    (OUT / "eval.json.tmp").replace(OUT / "eval.json")  # never a half-written eval.json


def start_process_group() -> None:
    """With more than one process, the NCCL process group fit() uses: torchrun leaves it to the script, Ray Train
    has started it already."""
    if WORLD_SIZE > 1:
        import torch
        import torch.distributed as dist

        if not dist.is_initialized():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
            dist.init_process_group("nccl")


def main() -> int:
    signal.signal(signal.SIGTERM, on_sigterm)
    OUT.mkdir(parents=True, exist_ok=True)
    base_scores = tuned_scores = None
    try:
        start_process_group()
        base = load_base(WEIGHTS)
        if RANK == 0:
            base_scores = score(base, TEST)
        tuned = fit(base, TRAIN_FILES, OUT)
        if RANK == 0:
            tuned_scores = score(tuned, TEST)
    except Stopped:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if RANK == 0:
            write_eval(base_scores, tuned_scores, complete=False)
            print("stopped: eval.json is marked incomplete", flush=True)
        return 0
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a late SIGTERM can't cut the final write
    if RANK == 0:
        write_eval(base_scores, tuned_scores, complete=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

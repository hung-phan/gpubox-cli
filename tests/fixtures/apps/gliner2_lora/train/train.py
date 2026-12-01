"""A test fixture, not a product file: the skeleton's train.py with its three EDIT functions written for a LoRA
adapter on a small entity-extraction model, the way an agent writes them (recipe: tests/spike/ft/jobs/s3). Everything
else is the skeleton, byte for byte (tests/unit/test_skeleton.py checks it). Needs data/train.jsonl and data/val.jsonl
(rows: text, entities {label: [text]}, spans [{label, start, end}], doc_id) and the held-out test file; it tunes the
threshold and early-stops on val, never on test."""

import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
from collections import Counter
from pathlib import Path

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
DATA = Path(os.environ.get("GPUBOX_DATA", "data"))
TEST = Path(os.environ.get("GPUBOX_TEST", "data/test.jsonl"))
OUT = Path(os.environ.get("GPUBOX_OUT", "out"))
# what fit() trains on: every data file but the held-out test file and gpubox's manifest (the leakage guard)
TRAIN_FILES = [p for p in sorted(DATA.rglob("*")) if p.is_file() and p not in {TEST, DATA / "gpubox-manifest.json"}]
RANK, WORLD_SIZE = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
METRIC = "entity-f1"
HIGHER_IS_BETTER = True  # EDIT: False for a loss or an error rate


class Stopped(BaseException):  # a BaseException, so a library's `except Exception` can't swallow the stop
    pass


def on_sigterm(signum, frame):
    raise Stopped


def load_base(weights: str):
    """The base model with the threshold picked on val: (model, threshold)."""
    from gliner2 import GLiNER2

    model = GLiNER2.from_pretrained(weights)
    return model, pick_threshold(model, rows(DATA / "val.jsonl"))


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def labels_of(rs: list[dict]) -> list[str]:
    return sorted({k for r in rs for k in r["entities"]})


def predict(model, rs: list[dict], threshold: float) -> list[list[dict]]:
    out = model.batch_extract_entities(
        [r["text"] for r in rs],
        labels_of(rs),
        batch_size=8,
        threshold=threshold,
        include_confidence=True,
        include_spans=True,
    )
    return [
        [
            {"label": lab, "text": e["text"], "start": e["start"], "end": e["end"], "score": e["confidence"]}
            for lab, items in o["entities"].items()
            for e in items
        ]
        for o in out
    ]


def counts(row: dict, pred: list[dict]) -> tuple[int, int, int]:
    """Strict counts: label plus exact span; repeated mentions count."""
    g = Counter((s["label"], s["start"], s["end"]) for s in row["spans"])
    p = Counter((e["label"], e["start"], e["end"]) for e in pred)
    return sum((g & p).values()), sum((p - g).values()), sum((g - p).values())


def f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0  # nothing to find, nothing found: right


def pick_threshold(model, val: list[dict]) -> float:
    def val_f1(t: float) -> float:
        return f1(
            *map(sum, zip(*(counts(r, p) for r, p in zip(val, predict(model, val, t), strict=True)), strict=True))
        )

    return max((0.3, 0.4, 0.5, 0.6, 0.7), key=lambda t: (val_f1(t), -abs(t - 0.5)))


def fit(base, files: list[Path], out: Path):
    """LoRA r=4 on a fresh copy, early stopping on val micro-F1; the best adapter is saved to out/adapter and loaded
    onto the base the way the server loads it. Returns (tuned model, threshold picked on val)."""
    import gliner2.training.trainer as gt
    from gliner2 import GLiNER2
    from gliner2.training.data import InputExample
    from gliner2.training.trainer import ExtractorTrainer, TrainingConfig

    model, base_t = base  # load_base's (model, threshold)
    train, val = (rows(next(f for f in files if f.name == n)) for n in ("train.jsonl", "val.jsonl"))
    golden_base = predict(model, val[:20], base_t)  # before load_adapter: the model is the base now
    work = Path(tempfile.mkdtemp())  # the trainer's output_dir, apart from out/
    config = TrainingConfig(
        output_dir=str(work),
        num_epochs=int(os.environ.get("EPOCHS", "10")),
        batch_size=8,
        task_lr=5e-4,
        use_lora=True,
        lora_r=4,
        lora_alpha=8.0,
        save_adapter_only=True,
        eval_strategy="epoch",
        save_best=True,
        metric_for_best="val_micro_f1",
        greater_is_better=True,
        early_stopping=True,
        early_stopping_patience=3,
        save_total_limit=1,
        logging_steps=5,
        num_workers=0,
        pin_memory=False,
        fp16=False,
        bf16=False,
        seed=42,
    )

    def compute_metrics(m, eval_dataset):
        f = f1(*map(sum, zip(*(counts(r, p) for r, p in zip(val, predict(m, val, 0.5), strict=True)), strict=True)))
        print(f"val_micro_f1={f:.5f}", flush=True)
        return {"val_micro_f1": f}

    class Trainer(ExtractorTrainer):
        def _log_metrics(self, metrics, prefix=""):
            super()._log_metrics(metrics, prefix)
            m = metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)
            if prefix == "train":
                print(f"step={m['step']} loss={m['loss']:.5f}", flush=True)

    bar = gt.tqdm  # the trainer passes disable= itself, which beats TQDM_DISABLE: force the bars off
    gt.tqdm = lambda *a, **k: bar(*a, **{**k, "disable": True})
    ex = lambda rs: [InputExample(text=r["text"], entities=r["entities"]) for r in rs]  # noqa: E731
    Trainer(model=GLiNER2.from_pretrained(WEIGHTS), config=config, compute_metrics=compute_metrics).train(
        train_data=ex(train), eval_data=ex(val)
    )
    shutil.copytree(work / "best", out / "adapter", dirs_exist_ok=True)
    model.load_adapter(str(out / "adapter"))  # the base was scored already; this is the server's load path
    threshold = pick_threshold(model, val)
    (out / "threshold.json").write_text(json.dumps({"threshold": threshold}), encoding="utf-8")
    tuned = predict(model, val[:20], threshold)
    golden = [  # the served reply of both handles for 20 val rows (never test), for the replay check
        {
            "id": r["id"],
            "text": r["text"],
            "labels": labels_of(val),
            "base": {"threshold": base_t, "entities": gb},
            "tuned": {"threshold": threshold, "entities": gt_},
        }
        for r, gb, gt_ in zip(val[:20], golden_base, tuned, strict=True)
    ]
    (out / "golden.jsonl").write_text("".join(json.dumps(g) + "\n" for g in golden), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return model, threshold


def score(model, test: Path) -> list[dict]:
    """One unit per template group (doc_id): entity F1 over its rows, so the units are independent."""
    gliner, threshold = model
    rs = rows(test)
    per_doc: dict[str, list[int]] = {}
    for r, p in zip(rs, predict(gliner, rs, threshold), strict=True):
        per_doc[r["doc_id"]] = [a + b for a, b in zip(per_doc.get(r["doc_id"], [0, 0, 0]), counts(r, p), strict=True)]
    return [{"id": d, "score": f1(*c)} for d, c in sorted(per_doc.items())]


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

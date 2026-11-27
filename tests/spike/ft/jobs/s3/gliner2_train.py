# ruff: noqa: INP001  a job script copied into the training container, not a package
"""S3 job: GLiNER2 LoRA on the PyTorch 2.14 AL2023 CPU training DLC, network-isolated, run as PID 1.

Channels: `code` (this file), `deps` (vendored cp312 wheels + lock.txt, installed with pip --no-index), `model`
(the base weights from the shared weights/ cache, with gpubox-manifest.json), `data` (train/val/test jsonl,
labels.json, manifest.json from the host-side split).

The recipe follows the ML review (options doc section 9, findings 1-12, and the S3 review in the spike report):
- train / val / test from a grouped split done before upload; the job re-checks every file's sha256 and the overlap;
- LoRA r=4, alpha=8, 10 epochs (GLiNER2's < 1K-examples row); under use_lora GLiNER2 2.1.0 trains every LoRA
  parameter at task_lr (encoder_lr is unused); the best epoch is chosen by val micro-F1 over the new types, with
  early stopping, and reloaded from disk (the trainer's in-memory model is the last epoch);
- each model's threshold is chosen on val; test is scored once, for the best zero-shot setup and for the tuned
  adapter loaded the way the server loads it (a fresh base + load_adapter);
- the gate: strict entity-level micro-F1, a paired bootstrap over test docs, a size floor, a base-types slice and a
  precision floor; provenance=synthetic means the result is never evidence of skill;
- plain `step=.. loss=.. lr=..` and `val_micro_f1=..` lines (tqdm off); SIGTERM saves the best adapter and an
  incomplete eval.json; a durable best-adapter copy under /opt/ml/checkpoints; no resume (fixed seeds).
"""

import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

for _k, _v in {
    "TQDM_DISABLE": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TRANSFORMERS_VERBOSITY": "warning",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ.setdefault(_k, _v)

T0 = time.time()
DATA_DIR = Path("/opt/ml/input/data")
MODEL_DIR, CKPT_DIR = Path("/opt/ml/model"), Path("/opt/ml/checkpoints")
WORK = Path(tempfile.mkdtemp(prefix="gliner2-"))  # the trainer's output_dir: never /opt/ml/checkpoints (finding 10)
LOCKED = [
    "gliner2",
    "peft",
    "transformers",
    "torch",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    "numpy",
    "accelerate",
]
STATE: dict = {"phase": "start", "best_dir": None, "timing": {}}


class Interrupted(BaseException):  # a BaseException, so the trainer's `except Exception` can't swallow it
    pass


def on_sigterm(signum, frame):
    STATE["sigterm_at"] = round(time.time() - T0, 1)
    raise Interrupted(f"SIGTERM during {STATE['phase']}")


def log(msg: str) -> None:
    print(f"[s3 +{time.time() - T0:7.1f}s] {msg}", flush=True)


def phase(name: str) -> None:
    now = time.time()
    if "phase_t" in STATE:
        STATE["timing"][STATE["phase"]] = round(now - STATE["phase_t"], 1)
    STATE["phase"], STATE["phase_t"] = name, now
    log(f"phase {name}")


def hyperparameters() -> dict:
    raw = json.loads(Path("/opt/ml/input/config/hyperparameters.json").read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def install(deps: Path) -> dict:
    """The vendored lock into the DLC's venv, from the channel only (no index). torch 2.10.0+cpu replaces the image's
    2.14.0 so train and serve run the same versions; the image's torchvision/torchaudio (built for 2.14) go first."""
    t = time.time()
    rm = subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchvision", "torchaudio"], capture_output=True, text=True
    )
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--find-links",
        str(deps),
        "-r",
        str(deps / "lock.txt"),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"vendored install failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return {"seconds": round(time.time() - t, 1), "uninstalled": rm.returncode == 0, "tail": r.stdout.strip()[-400:]}


def versions() -> dict:
    from importlib.metadata import version

    return {"python": sys.version.split()[0], **{m: version(m) for m in LOCKED}}


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- scoring ------------------------------------------------------------------------------------------------------


def predict(model, rows: list[dict], labels, threshold: float) -> list[list[dict]]:
    """Spans and scores, exactly as the server returns them (same call, same flags)."""
    if not rows:
        return []
    out = model.batch_extract_entities(
        [r["text"] for r in rows],
        labels,
        batch_size=8,
        threshold=threshold,
        include_confidence=True,
        include_spans=True,
    )
    preds = []
    for res in out:
        ents = [
            {"label": lab, "text": e["text"], "start": e["start"], "end": e["end"], "score": float(e["confidence"])}
            for lab, items in res["entities"].items()
            for e in items
        ]
        preds.append(sorted(ents, key=lambda e: (e["start"], e["end"], e["label"])))
    return preds


def counts(gold: list[dict], pred: list[dict], types: list[str]) -> tuple[int, int, int]:
    """Strict entity-level counts: label + exact character span; repeated mentions count."""
    g = Counter((s["label"], s["start"], s["end"]) for s in gold if s["label"] in types)
    p = Counter((e["label"], e["start"], e["end"]) for e in pred if e["label"] in types)
    return sum((g & p).values()), sum((p - g).values()), sum((g - p).values())


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def score(rows: list[dict], preds: list[list[dict]], types: list[str], key: str = "spans") -> dict:
    tot = [0, 0, 0]
    per_type = {}
    for t in types:
        c = [0, 0, 0]
        for row, pred in zip(rows, preds, strict=True):
            for i, v in enumerate(counts(row[key], pred, [t])):
                c[i] += v
        per_type[t] = prf(*c)
        tot = [a + b for a, b in zip(tot, c, strict=True)]
    return {**prf(*tot), "per_type": per_type}


def choose_threshold(model, rows: list[dict], labels, grid: list[float], types: list[str]) -> dict:
    sweep = {str(t): score(rows, predict(model, rows, labels, t), types)["f1"] for t in grid}
    best = max(grid, key=lambda t: (sweep[str(t)], -abs(t - 0.5)))
    return {"threshold": best, "val_f1": sweep[str(best)], "sweep": sweep}


def bootstrap(rows: list[dict], base: list[list[dict]], tuned: list[list[dict]], types: list[str], n: int, seed: int):
    """Paired bootstrap over test documents (doc_id): the tuned - base micro-F1 delta and its 95% interval."""
    docs: dict[str, list[tuple]] = {}
    for row, pb, pt in zip(rows, base, tuned, strict=True):
        docs.setdefault(row["doc_id"], []).append((counts(row["spans"], pb, types), counts(row["spans"], pt, types)))
    ids, r, deltas = sorted(docs), random.Random(seed), []
    for _ in range(n):
        cb, ct = [0, 0, 0], [0, 0, 0]
        for d in (r.choice(ids) for _ in ids):
            for b, t in docs[d]:
                cb = [x + y for x, y in zip(cb, b, strict=True)]
                ct = [x + y for x, y in zip(ct, t, strict=True)]
        deltas.append(prf(*ct)["f1"] - prf(*cb)["f1"])
    deltas.sort()
    return {"n": n, "docs": len(ids), "low": deltas[int(0.025 * n)], "high": deltas[int(0.975 * n) - 1]}


# --- training -----------------------------------------------------------------------------------------------------


def quiet_progress() -> None:
    """GLiNER2's trainer calls tqdm(..., disable=not main_process) itself, which beats TQDM_DISABLE: force it off so
    the logs carry only the plain step lines (finding 11)."""
    import gliner2.training.trainer as gt

    bar = gt.tqdm

    def no_bar(*args, **kwargs):
        kwargs["disable"] = True
        return bar(*args, **kwargs)

    gt.tqdm = no_bar


def make_trainer(model, config, val_rows: list[dict], new_types: list[str]):
    from gliner2.training.trainer import ExtractorTrainer

    quiet_progress()

    def compute_metrics(m, eval_dataset):  # the model is the PeftModel being trained; the trainer set eval mode
        return {"val_micro_f1": score(val_rows, predict(m, val_rows, new_types, 0.5), new_types)["f1"]}

    class Trainer(ExtractorTrainer):
        def _log_metrics(self, metrics, prefix=""):
            super()._log_metrics(metrics, prefix)
            m = metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)
            if prefix == "train":
                print(
                    f"step={m['step']} loss={m['loss']:.5f} lr={m['learning_rate']:.3e} epoch={m['epoch']:.2f}",
                    flush=True,
                )
            elif prefix == "eval":
                f1 = m.get("val_micro_f1", float("nan"))
                print(f"epoch={m['epoch'] + 1} eval_loss={m['eval_loss']:.5f} val_micro_f1={f1:.5f}", flush=True)

        def _evaluate(self, eval_dataset):  # timed, so the smoke run can size the full run's MaxRuntime
            t = time.time()
            out = super()._evaluate(eval_dataset)
            STATE.setdefault("eval_s", []).append(round(time.time() - t, 2))
            return out

        def _save_checkpoint(self, name):
            super()._save_checkpoint(name)
            if name == "best":  # a durable copy, synced to S3 while the job runs (finding 9)
                STATE["best_dir"] = Path(self.config.output_dir) / "best"
                dest = CKPT_DIR / "best-adapter"
                dest.mkdir(parents=True, exist_ok=True)
                for f in STATE["best_dir"].iterdir():
                    if f.is_file():
                        shutil.copy2(f, dest / f.name)

    return Trainer(model=model, config=config, compute_metrics=compute_metrics)


def save_adapter(src: Path) -> dict:
    dest = MODEL_DIR / "adapter"
    dest.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)
    files = {f.name: sha256(f) for f in sorted(dest.iterdir()) if f.is_file()}
    return {"files": files, "bytes": sum((dest / n).stat().st_size for n in files)}


def run(hp: dict) -> dict:
    smoke = bool(hp.get("smoke"))
    phase("install")
    STATE["install"] = install(DATA_DIR / "deps")
    STATE["versions"] = versions()
    want = hp.get("lock_versions", {})
    skew = {m: (v, want[m]) for m, v in STATE["versions"].items() if m in want and v != want[m]}
    if skew:
        raise RuntimeError(f"installed versions differ from the lock: {skew}")
    log(f"versions {json.dumps(STATE['versions'])}")

    phase("verify-inputs")
    base_dir = DATA_DIR / "model"
    base_manifest = json.loads((base_dir / "gpubox-manifest.json").read_text(encoding="utf-8"))
    if base_manifest["sha"] != hp["base_sha"] or base_manifest["repo"] != hp["base_repo"]:
        raise RuntimeError(
            f"base mismatch: {base_manifest['repo']}@{base_manifest['sha']} != {hp['base_repo']}@{hp['base_sha']}"
        )
    data = DATA_DIR / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    actual = {name: sha256(data / name) for name in manifest["files"]}
    if actual != manifest["files"] or manifest["dataset_sha256"] != hp["dataset_sha256"]:
        raise RuntimeError(f"dataset changed: {actual} vs {manifest['files']}")
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    new_types, base_types = labels["new_types"], labels["base_types"]
    described = {t: labels["descriptions"][t] for t in new_types}
    train, val, test = (load_rows(data / f"{s}.jsonl") for s in ("train", "val", "test"))
    leak = {
        "texts": len({r["text"] for r in train} & {r["text"] for r in test}),
        "doc_ids": len({r["doc_id"] for r in train} & {r["doc_id"] for r in test}),
    }
    if any(leak.values()):
        raise RuntimeError(f"train/test overlap: {leak}")
    if smoke:
        train, val, test = train[:32], val[:16], test[:24]

    import torch
    from gliner2 import GLiNER2
    from gliner2.training.data import InputExample, TrainingDataset
    from gliner2.training.trainer import TrainingConfig

    torch.manual_seed(int(hp.get("seed", 42)))
    examples = [InputExample(text=r["text"], entities=r["entities"]) for r in train]
    TrainingDataset(examples).validate(raise_on_error=True)

    phase("baseline")
    grid = [float(t) for t in hp.get("thresholds", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8])]
    base = GLiNER2.from_pretrained(str(base_dir))
    base.eval()
    setups = {"raw": new_types, "described": described}
    zero = {name: choose_threshold(base, val, labs, grid, new_types) for name, labs in setups.items()}
    base_setup = max(zero, key=lambda s: zero[s]["val_f1"])
    log(f"zero-shot on val: {json.dumps({s: z['val_f1'] for s, z in zero.items()})} -> {base_setup}")

    phase("train")
    epochs = 1 if smoke else int(hp.get("epochs", 10))
    config = TrainingConfig(
        output_dir=str(WORK / "out"),
        experiment_name="gpubox-s3",
        num_epochs=epochs,
        batch_size=int(hp.get("batch_size", 8)),
        eval_batch_size=8,
        task_lr=float(hp.get("task_lr", 5e-4)),
        use_lora=True,
        lora_r=int(hp.get("lora_r", 4)),
        lora_alpha=float(hp.get("lora_alpha", 8.0)),
        lora_dropout=0.0,
        save_adapter_only=True,
        eval_strategy="epoch",
        save_best=True,
        metric_for_best="val_micro_f1",
        greater_is_better=True,
        early_stopping=True,
        early_stopping_patience=3,
        save_total_limit=1,
        logging_steps=1 if smoke else 5,
        num_workers=0,
        pin_memory=False,
        fp16=False,
        bf16=False,
        seed=int(hp.get("seed", 42)),
    )
    trained = GLiNER2.from_pretrained(str(base_dir))
    trainer = make_trainer(trained, config, val, new_types)
    t_train = time.time()
    summary = trainer.train(
        train_data=examples, eval_data=[InputExample(text=r["text"], entities=r["entities"]) for r in val]
    )
    train_s = time.time() - t_train
    history = [
        {"epoch": m["epoch"] + 1, "val_micro_f1": m.get("val_micro_f1"), "eval_loss": m["eval_loss"]}
        for m in summary["eval_metrics_history"]
    ]
    eval_total = sum(STATE.get("eval_s", []))
    STATE["train"] = {
        "steps": summary["total_steps"],
        "epochs_run": summary["total_epochs"],
        "seconds": round(train_s, 1),
        "eval_s": STATE.get("eval_s", []),
        "step_s": round((train_s - eval_total) / max(summary["total_steps"], 1), 3),
        "best_val_micro_f1": summary["best_metric"],
        "history": history,
    }
    del trained, trainer

    phase("select")
    best_dir = STATE["best_dir"]
    if best_dir is None:
        raise RuntimeError("no best checkpoint was saved")
    tuned = GLiNER2.from_pretrained(str(base_dir))
    tuned.load_adapter(str(best_dir))  # the same load path as the server
    tuned.eval()
    tuned_sel = choose_threshold(tuned, val, new_types, grid, new_types)

    phase("test")  # scored once, with the setups and thresholds picked on val
    tb, tt = zero[base_setup]["threshold"], tuned_sel["threshold"]
    base_pred = predict(base, test, setups[base_setup], tb)
    tuned_pred = predict(tuned, test, new_types, tt)
    base_test, tuned_test = score(test, base_pred, new_types), score(test, tuned_pred, new_types)
    slice_rows = [r for r in test if r["base_spans"]]
    slice_base = score(slice_rows, predict(base, slice_rows, base_types, 0.5), base_types, key="base_spans")
    slice_tuned = score(slice_rows, predict(tuned, slice_rows, base_types, 0.5), base_types, key="base_spans")
    boot = bootstrap(test, base_pred, tuned_pred, new_types, int(hp.get("bootstrap_n", 1000)), int(hp.get("seed", 42)))

    phase("gate")
    mentions = {t: sum(s["label"] == t for r in test for s in r["spans"]) for t in new_types}
    docs = len({r["doc_id"] for r in test})
    checks = {
        "size_floor": all(v >= 30 for v in mentions.values()) or docs >= 50,
        "bootstrap_lower_bound_above_min_delta": boot["low"] > float(hp.get("min_delta", 0.0)),
        "base_types_regression_within_2_f1": slice_base["f1"] - slice_tuned["f1"] <= 0.02,
        "precision_floor": tuned_test["precision"] >= float(hp.get("precision_floor", 0.5)),
    }
    decision = "insufficient-evidence" if not checks["size_floor"] else ("pass" if all(checks.values()) else "fail")
    provenance = manifest.get("provenance", "unknown")
    gate = {
        "decision": decision,
        "checks": checks,
        "test_mentions": mentions,
        "test_docs": docs,
        "provenance": provenance,
        "evidence_of_skill": provenance == "human",  # finding 3: synthetic test data can't show skill
        "deployable_without_override": decision == "pass" and provenance == "human",
    }

    phase("golden")
    picks = sorted(
        random.Random(int(hp.get("seed", 42))).sample(range(len(test)), min(int(hp.get("golden_n", 20)), len(test)))
    )
    golden = [
        {
            "id": test[i]["id"],
            "text": test[i]["text"],
            "base": {"labels": setups[base_setup], "threshold": tb, "entities": base_pred[i]},
            "tuned": {"labels": new_types, "threshold": tt, "entities": tuned_pred[i]},
        }
        for i in picks
    ]
    (MODEL_DIR / "golden.jsonl").write_text("".join(json.dumps(g) + "\n" for g in golden), encoding="utf-8")

    phase("write")
    adapter = save_adapter(best_dir)
    recipe = {k: v for k, v in vars(config).items() if not k.startswith("_") and k != "output_dir"}
    eval_json = {
        "status": "complete",
        "smoke": smoke,
        "base_zero_shot_val": zero,
        "base_setup": base_setup,
        "tuned_val": tuned_sel,
        "test": {
            "base": base_test,
            "tuned": tuned_test,
            "base_types_slice": {"base": slice_base, "tuned": slice_tuned, "rows": len(slice_rows)},
        },
        "bootstrap": boot,
        "gate": gate,
        "train": STATE["train"],
    }
    (MODEL_DIR / "eval.json").write_text(json.dumps(eval_json, indent=2), encoding="utf-8")
    run_json = {
        "base": {"repo": base_manifest["repo"], "sha": base_manifest["sha"]},
        "dataset": {
            k: manifest[k] for k in ("dataset_sha256", "files", "seed", "provenance", "dedup", "splits", "overlap")
        },
        "labels": {"schema": new_types, "descriptions": labels["descriptions"], "base_types": base_types},
        "recipe": recipe,
        "recipe_sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest(),
        "versions": STATE["versions"],
        "image": hp.get("image"),
        "adapter": adapter,
        "thresholds": {"base": tb, "tuned": tt, "base_setup": base_setup},
        "gate": gate,
    }
    (MODEL_DIR / "gpubox-run.json").write_text(json.dumps(run_json, indent=2, default=str), encoding="utf-8")
    phase("done")
    return {
        "smoke": smoke,
        "train": STATE["train"],
        "zero_shot_val": {s: z["val_f1"] for s, z in zero.items()},
        "tuned_val_f1": tuned_sel["val_f1"],
        "test_f1": {"base": base_test["f1"], "tuned": tuned_test["f1"]},
        "bootstrap": boot,
        "gate": gate,
        "adapter_bytes": adapter["bytes"],
        "timing": STATE["timing"],
        "install": STATE["install"],
        "versions": STATE["versions"],
        "golden_rows": len(golden),
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
    }


def main() -> int:
    signal.signal(signal.SIGTERM, on_sigterm)
    hp = hyperparameters()
    log(f"pid={os.getpid()} hyperparameters={json.dumps(hp)}")
    try:
        out = run(hp)
    except Interrupted as e:  # stopped (StopTrainingJob or MaxRuntime): keep the best adapter so far, say incomplete
        saved = save_adapter(STATE["best_dir"]) if STATE.get("best_dir") else None
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        info = {"status": "incomplete", "reason": str(e), "sigterm_at_s": STATE.get("sigterm_at"), "adapter": saved}
        (MODEL_DIR / "eval.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        log(f"interrupted: {json.dumps(info)}")
        return 0
    print("S3-SUMMARY " + json.dumps(out, default=str), flush=True)
    log(f"total {time.time() - T0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

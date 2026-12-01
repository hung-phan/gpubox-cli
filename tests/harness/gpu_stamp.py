"""The SGLang GPU run's coverage data (build/aws-sglang-gpu.coverage, `make test-sglang-gpu`) holds the line numbers of
the adapter that ran in the job. It joins `make coverage-finish` only while src/gpubox/sglang_adapter is still those
bytes: an edited file would count its lines against other code (Task 3 fix round 2). The GPU test writes the stamp,
each file's sha256, beside the data; `python -m tests.harness.gpu_stamp` (coverage-finish's first step) refuses a mismatch."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src/gpubox/sglang_adapter"
DATA = REPO / "build/aws-sglang-gpu.coverage"  # the Makefile's COV_SGLANG_GPU
STAMP = REPO / "build/aws-sglang-gpu.sha256.json"


def sources(package: Path = PACKAGE) -> dict[str, str]:
    """The sha256 of each of the adapter package's files, by name."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))}


def refusal(now: dict[str, str], data: Path = DATA, stamp: Path = STAMP) -> str | None:
    """Why the GPU data can't join (`now`: sources() of the current files), or None: no data, or data stamped with
    exactly these files."""
    if not data.exists():
        return None
    recorded = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
    changed = sorted(n for n in set(recorded) | set(now) if recorded.get(n) != now.get(n))
    if not changed:
        return None
    return (
        f"{data.name} measured another {', '.join(changed)} than src/gpubox/sglang_adapter has now: run make "
        f"test-sglang-gpu again (one ml.p4d.24xlarge training job), or delete {data.name} and {stamp.name} to "
        "combine without the GPU run"
    )


if __name__ == "__main__":
    why = refusal(sources())
    if why:
        print(f"coverage-finish: {why}", file=sys.stderr)
        raise SystemExit(1)

"""Scrub account IDs from files the perf spikes wrote (human rule, 2026-10-12: no account information in any file).

`python -m tests.spike.perf.redact PATH...` rewrites each file in place: JSON files structurally (strings only, so they
stay valid JSON), anything else as text. AWS-owned public image registry accounts stay. Directories are walked.
Prints each file it changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests.spike.perf.common import redact, redact_text


def scrub(path: Path) -> bool:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".json":
        try:
            new = json.dumps(redact(json.loads(text)), indent=None if "\n" not in text.strip() else 2) + "\n"
        except json.JSONDecodeError:
            new = redact_text(text)
    else:
        new = redact_text(text)
    if new != text and redact_text(text) != text:
        path.write_text(new, encoding="utf-8")
        return True
    return False


def main(argv: list[str]) -> int:
    changed = 0
    for arg in argv:
        root = Path(arg)
        files = [p for p in root.rglob("*") if p.is_file()] if root.is_dir() else [root]
        for p in files:
            if p.suffix in {".pyc", ".gz", ".lock"}:
                continue
            if scrub(p):
                changed += 1
                print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

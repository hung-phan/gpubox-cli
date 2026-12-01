"""The coverage gate (docs/verification.md, Coverage): every file's line coverage, the total line coverage and the total
function coverage must reach the floor. Reads `coverage json` output; a function counts as covered when any of its
lines ran. Usage: python -m tests.harness.covgate build/coverage.json [--floor 95].

With --summary LABEL it gates nothing: it prints one line of the same numbers for one suite (unit, integration, or
both combined) plus coverage's own total (lines and branches, what `fail_under` gates), and exits 0."""

import argparse
import json
import sys
from pathlib import Path


def pct(covered: int, total: int) -> float:
    return 100.0 if total == 0 else 100.0 * covered / total


def measure(report: dict) -> tuple[dict[str, tuple[float, int, int]], float, float, int, int]:
    """Per file: (line %, uncovered functions, functions). Totals: line %, function %, functions, uncovered."""
    files: dict[str, tuple[float, int, int]] = {}
    fn_total = fn_missed = 0
    for name, entry in report["files"].items():
        s = entry["summary"]
        named = {k: v for k, v in entry.get("functions", {}).items() if k}  # "" is the module-level code
        missed = sum(1 for v in named.values() if v["summary"]["num_statements"] and not v["summary"]["covered_lines"])
        files[name] = (pct(s["covered_lines"], s["num_statements"]), missed, len(named))
        fn_total += len(named)
        fn_missed += missed
    t = report["totals"]
    return files, pct(t["covered_lines"], t["num_statements"]), pct(fn_total - fn_missed, fn_total), fn_total, fn_missed


def summary(label: str, report: dict, floor: float) -> str:
    """One line for one suite: line, function and file coverage against the floor, and coverage's total."""
    files, line, func, fn_total, fn_missed = measure(report)
    low = sum(1 for v in files.values() if v[0] < floor)
    return (
        f"{label:<18} line {line:6.2f}%  function {func:6.2f}% ({fn_missed} of {fn_total} uncovered)  "
        f"files below {floor:g}%: {low}/{len(files)}  total {report['totals']['percent_covered']:.2f}%"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--floor", type=float, default=95.0)
    ap.add_argument("--summary", metavar="LABEL", help="print one summary line for LABEL and gate nothing")
    args = ap.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.summary:
        print(summary(args.summary, report, args.floor))
        return 0
    files, line, func, fn_total, fn_missed = measure(report)
    low = sorted((v[0], k, v[1], v[2]) for k, v in files.items() if v[0] < args.floor)
    for p, name, missed, total in low:
        print(f"{p:6.1f}%  functions missed {missed}/{total}  {name}")
    print(f"files below {args.floor:g}%: {len(low)}/{len(files)}")
    print(f"line {line:.2f}%  function {func:.2f}% ({fn_missed} of {fn_total} uncovered)")
    ok = not low and line >= args.floor and func >= args.floor
    print("coverage gate:", "pass" if ok else f"FAIL (floor {args.floor:g}%)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

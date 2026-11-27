"""Which T2s a change needs (docs/verification.md, Where the detail lives):

    python -m tests.harness.t2_select --base <commit> [--data build/aws-contexts.coverage]

prints the aws node ids to run, one per line, and why each runs on stderr. The data is an aws run's coverage with
per-test contexts (the Makefile's aws runs record them), and `<data minus .coverage>.commit` holds the commit it ran
at. A changed path selects the tests its rules (RULES) name and the tests that ran its changed lines; a path in
neither selects every test, so the selector fails safe."""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from coverage import CoverageData

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

REPO = Path(__file__).resolve().parents[2]
DATA = "build/aws-contexts.coverage"
# The canonical data, in the main checkout, beside its .commit: what each reseed replaces (docs/verification.md)
ARCHIVED = ".scratch/archive/t2-selection/aws-contexts.coverage"
T2_FILE = "tests/integration/aws/test_t2_*.py"
BUNDLE = "src/gpubox/ship/bundle.py"


class Gap(NamedTuple):
    """An insertion after old line `after` whose first line is indented `indent` columns."""

    after: int
    indent: int


# The paths coverage can't see (fnmatch patterns: a * crosses /). A path takes every rule it matches, plus the tests
# that ran its changed lines if the data measured it.
RULES: dict[str, tuple[str, ...]] = {
    "all": (
        "src/gpubox/cfn/bootstrap.yaml",  # a change updates the shared stack every T2 runs on
        "tests/integration/aws/t2.py",  # the harness
        "tests/integration/aws/conftest.py",
        "tests/reaper/**",  # the verify sweep and the last-one-out reap
        "tests/spike/conftest.py",  # the session stack and the locks
        "tests/harness/ui_client.py",  # the UI client of t2.page and the end-to-end T2
        "pyproject.toml",
        "uv.lock",
        "Makefile",
    ),
    # every test whose contexts ran bundle.build, which packs every app gpubox deploys: what only a bundle carries
    "deploys": (
        "src/gpubox/serve_runtime/**",  # runs in the endpoint's image, where nothing measures it
        "src/gpubox/templates/**",
        "tests/fixtures/**",
    ),
    # every aws_gpu test: what only the GPU chain runs, which the CPU-only seeding run never records
    "gpu": (
        "src/gpubox/engines/**",  # vLLM's and TEI's capabilities, the Ray CUDA freeze
        "src/gpubox/engines.lock.json",  # the CUDA, TEI GPU and vLLM images
        "src/gpubox/contracts/engine_args.py",  # vLLM's and TEI's container args
        "src/gpubox/targets/sagemaker/engine_env.py",  # the engine containers' env
        "src/gpubox/invoke/sse.py",  # the stream reader: only vLLM streams
    ),
    "none": (
        "docs/**",
        "skills/**",
        "tests/unit/**",
        "tests/integration/local/**",
        "tests/integration/hub/**",
        "tests/integration/containers/**",
        "scripts/**",
        "infra/**",  # the CDK source: its outputs, src/gpubox/cfn/*.yaml, are what select
        "README.md",
        ".ruff.toml",
        ".gitignore",
    ),
}
# Files a module or a T2 reads, which coverage can't see: a change selects what a change to all of the reader would,
# plus, for a source reader, every aws_gpu test with no context (as deploys does).
READERS: dict[str, tuple[str, ...]] = {
    "src/gpubox/engines.lock.json": (  # the image locks
        "src/gpubox/engines/images.py",
        "tests/integration/aws/test_t2_regions.py",
    ),
    "src/gpubox/engines/*.json": ("src/gpubox/engines/__init__.py",),  # vLLM's and TEI's capabilities
    "src/gpubox/engines/freeze/*": ("src/gpubox/ship/vendor.py",),  # the Ray images' pip freezes, vendoring's
    # the instance types; the test stack's AllowedInstanceTypes too (tests/spike/conftest.py), which the cap T2 checks
    "src/gpubox/instances.json": (
        "src/gpubox/instances.py",
        "tests/integration/aws/test_t2_p6_instance_cap.py",
        "tests/integration/aws/test_t2_regions.py",
    ),
    "scripts/sagemaker_rates.py": ("tests/integration/aws/test_t2_regions.py",),  # the rates it checks against AWS
    "docs/spikes/p6/**": ("tests/integration/aws/test_t2_p6_session_policy.py",),  # its record must equal s8-rerun.json
}


def _node(context: str) -> str:
    """The node id a context names, "" for none (outside every test): pytest-cov's `<node id>|<phase>` or
    coverage_context's `<node id>`, either with the `@<group>` that xdist's loadgroup adds."""
    return re.sub(r"(@[^@\]]*)?(\|(setup|run|teardown))?\Z", "", context)


def _on(by_line: dict[int, list[str]], lines: Iterable[int]) -> set[str] | None:
    """The tests whose contexts ran any of `lines`, or None if those that ran did so only outside every test (at import
    in a test process), where any test may need them."""
    ran = [c for n in lines for c in by_line.get(n, ())]
    tests = {_node(c) for c in ran} - {""}
    return None if ran and not tests else tests


def _tree(source: str | None) -> ast.Module:
    """`source` parsed, or an empty module without one or for one that doesn't parse: every line then counts as
    module level."""
    try:
        return ast.parse(source or "")
    except SyntaxError:
        return ast.Module(body=[], type_ignores=[])


def _body(f: ast.FunctionDef | ast.AsyncFunctionDef) -> range:
    return range(f.body[0].lineno, (f.end_lineno or f.lineno) + 1)


def _affected(
    data: CoverageData, file: str, lines: Collection[int | Gap] | None, source: str | None
) -> set[str] | None:
    """The tests a change to `lines` of `file` (the whole file when None) can affect, from the data's contexts and the
    file's functions at the data's commit (`source`), or None for every test. A body line that ran: the tests that
    ran it. A body line with no data (an else:, a closing bracket, a blank line) or a header line (def, decorator):
    the tests that ran any line of that function's body; a nested header also counts as a line of its parent's
    body. An indented insertion (a Gap) inside a function indented less than it: that function's body; any other
    insertion counts the lines either side. A line outside every function (module or class level), or any line
    without a source: the tests that ran any line of the file."""
    by_line = data.contexts_by_lineno(file)
    if lines is None:
        return _on(by_line, by_line)
    funcs = [f for f in ast.walk(_tree(source)) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
    parts: list[set[str] | None] = []
    plain = {n for n in lines if not isinstance(n, Gap)}
    for gap in (n for n in lines if isinstance(n, Gap)):
        outer = [f for f in funcs if f.lineno <= gap.after < _body(f).stop and f.col_offset < gap.indent]
        if outer:
            parts.append(_on(by_line, _body(max(outer, key=lambda f: f.lineno))))  # the innermost
        else:
            plain |= {gap.after, gap.after + 1}
    for n in plain:
        head = [f for f in funcs if min(d.lineno for d in [f, *f.decorator_list]) <= n < f.body[0].lineno]
        inside = [f for f in funcs if n in _body(f)]
        parts += [_on(by_line, _body(f)) for f in head]
        if inside:
            f = max(inside, key=lambda f: f.body[0].lineno)  # the innermost
            parts.append(_on(by_line, [n] if n in by_line else _body(f)))
        elif not head:
            parts.append(_on(by_line, by_line))
    got: set[str] = set()
    for part in parts:
        if part is None:
            return None
        got |= part
    return got


def select(
    changed: Mapping[str, Collection[int | Gap] | None],
    data: CoverageData,
    tests: dict[str, set[str]],
    sources: dict[str, str],
) -> dict[str, list[str]]:
    """Each selected node id with its reasons. `changed` maps each changed path to its changed lines in the data's
    numbering (an insertion may be a Gap), or None for the whole file; `tests` maps each collected aws node id to its
    marks; `sources` holds the measured files' text at the data's commit (sources_at). A test the data has no context
    for is selected wherever contexts decide, except an aws_gpu one, which the gpu and deploys rules decide."""
    src = {"src/gpubox/" + f.rsplit("/src/gpubox/", 1)[1]: f for f in data.measured_files() if "/src/gpubox/" in f}
    seen = {_node(c) for c in data.measured_contexts()}
    unknown = {t for t, marks in tests.items() if t not in seen and "aws_gpu" not in marks}
    every = set(tests)
    gpu = {t for t, marks in tests.items() if "aws_gpu" in marks}
    # build's body only: bundle.py's module lines run in every child that imports it (targets.get, config._code)
    build = [f for f in _tree(sources.get(BUNDLE)).body if isinstance(f, ast.FunctionDef) and f.name == "build"]
    deploys = _on(data.contexts_by_lineno(src[BUNDLE]), _body(build[0])) if build and BUNDLE in src else None
    by_rule = {
        "all": every,
        "deploys": every if deploys is None else deploys | (gpu - seen),  # a GPU test may deploy (ruling, 2026-10-19)
        "gpu": gpu,
        "none": set(),
    }
    picked: dict[str, list[str]] = {}

    def pick(ids: set[str], why: str) -> None:
        for t in sorted(ids & every):
            picked.setdefault(t, []).append(why)

    def own(path: str) -> set[str]:
        return {t for t in tests if t.startswith(f"{path}::")}

    decided = False  # by contexts, for some path: a test the data has no context for may need that path too
    for path, lines in sorted(changed.items()):
        rules = [rule for rule, globs in RULES.items() if any(fnmatch.fnmatchcase(path, g) for g in globs)]
        readers = [reader for glob, rs in READERS.items() if fnmatch.fnmatchcase(path, glob) for reader in rs]
        if fnmatch.fnmatchcase(path, T2_FILE):
            pick(own(path), f"{path}: its own")
        elif path in src:
            ran = _affected(data, src[path], lines, sources.get(path))
            if ran is None:
                pick(every, f"{path}: a changed line ran outside every test")
            else:
                pick(ran, f"{path}: by contexts")
            decided = True
        elif not rules and not readers:
            pick(every, f"{path}: in neither the data nor the rules")
        for rule in rules:
            pick(by_rule[rule], f"{path}: {rule}")
        for reader in readers:
            if fnmatch.fnmatchcase(reader, T2_FILE):
                pick(own(reader), f"{path}: read by {reader}")
                continue
            ran = _affected(data, src[reader], None, None) if reader in src else None
            pick(every if ran is None else ran | (gpu - seen), f"{path}: read by {reader}")
            decided = True
        decided = decided or "deploys" in rules
    if decided:
        pick(unknown, "no context in the data")
    return dict(sorted(picked.items()))


def _git(repo: Path, *args: str) -> list[str]:
    run = subprocess.run(["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE, text=True)  # noqa: S607
    return run.stdout.splitlines()


def changed_lines(base: str, data_commit: str, repo: Path = REPO) -> dict[str, set[int | Gap] | None]:
    """The paths that base...HEAD and the working tree change, plus the source and T2 files changed since the data's
    commit (stale data widens the selection until a reseed), each with its changed old-side lines from the data's
    commit to the working tree (the data's numbering), or None for a whole file: new, deleted, binary, or unchanged
    since the data's commit. A pure insertion whose lines are all indented is a Gap after the line before it, at its
    least indent, which _affected maps to its function; any other counts the lines either side."""
    paths = set(_git(repo, "diff", "--name-only", "--no-renames", f"{base}...HEAD"))
    paths |= set(_git(repo, "diff", "--name-only", "--no-renames", "HEAD"))
    paths |= set(_git(repo, "ls-files", "--others", "--exclude-standard"))
    since = _git(repo, "diff", "--name-only", "--no-renames", data_commit)
    paths |= {p for p in since if p.startswith("src/") or fnmatch.fnmatchcase(p, T2_FILE)}
    hunks: dict[str, set[int | Gap]] = {}
    whole: set[str] = set()
    inserts: list[tuple[str, int, list[int]]] = []  # each pure insertion's path, line before it and lines' indents
    path, insert = "", None
    for line in _git(repo, "diff", "-U0", "--no-renames", "--no-color", data_commit):
        if line.startswith("diff --git a/"):
            path, insert = line.removeprefix("diff --git a/").split(" b/", 1)[0], None
        elif line.startswith(("--- /dev/null", "+++ /dev/null", "Binary files ")):
            whole.add(path)
        elif line.startswith("@@ -"):
            start, _, count = line.split()[1][1:].partition(",")
            s, n = int(start), int(count or "1")
            hunks.setdefault(path, set()).update(range(s, s + n))
            insert = None if n else (path, s, [])
            inserts += [insert] if insert else []
        elif insert is not None and line.startswith("+") and line[1:].strip():
            insert[2].append(len(line[1:]) - len(line[1:].lstrip()))
    for p, s, indents in inserts:
        hunks[p].update([Gap(s, min(indents))] if indents and min(indents) else (s, s + 1))
    return {p: None if p in whole or p not in hunks else hunks[p] for p in sorted(paths)}


def sources_at(commit: str, paths: Iterable[str], repo: Path = REPO) -> dict[str, str]:
    """The text at `commit` of each of `paths` that is a Python file there."""
    out = {}
    for path in paths:
        r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo, capture_output=True, text=True)  # noqa: S607
        if path.endswith(".py") and r.returncode == 0:
            out[path] = r.stdout
    return out


def pytest_collection_finish(session) -> None:
    """The plugin hook of collected()'s collection (-p tests.harness.t2_select): each aws test's node id and marks."""
    for item in session.items:
        print("MARKS " + json.dumps([item.nodeid, sorted({m.name for m in item.iter_markers()})]))


def collected(repo: Path = REPO) -> dict[str, set[str]]:
    """Every aws test's node id and marks, from a real collection: nothing runs."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUBOX_T2", "GPUBOX_SPIKE", "COV", "PYTEST_"))}
    args = [
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
        "-p",
        "tests.harness.t2_select",
        "-m",
        "aws",
        "tests/integration/aws",
    ]
    r = subprocess.run([sys.executable, "-m", "pytest", *args], cwd=repo, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"t2_select: the aws collection failed:\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
    marks = (json.loads(line.removeprefix("MARKS ")) for line in r.stdout.splitlines() if line.startswith("MARKS "))
    return {nodeid: set(names) for nodeid, names in marks}


def data_file(repo: Path = REPO) -> Path:
    """build/aws-contexts.coverage, else the main checkout's archive (a fresh worktree's build/ is empty), else the
    former, which main reports missing."""
    common = Path(_git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")[0])
    return next((p for p in (repo / DATA, common.parent / ARCHIVED) if p.is_file()), repo / DATA)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tests.harness.t2_select", description="The T2 node ids a change needs."
    )
    parser.add_argument("--base", required=True, help="the commit the change starts from (git diff BASE...HEAD)")
    parser.add_argument(
        "--data",
        type=Path,
        help=f"the contexts data (default {DATA}, else the main checkout's {ARCHIVED})",
    )
    args = parser.parse_args(argv)
    args.data = args.data or data_file()
    commit = args.data.with_suffix(".commit")
    if not (args.data.is_file() and commit.is_file()):
        print(
            f"t2_select: no contexts data ({args.data} and {commit}): seed it (docs/verification.md, Where the detail "
            "lives)",
            file=sys.stderr,
        )
        return 2
    data = CoverageData(basename=str(args.data))
    data.read()
    at = commit.read_text(encoding="utf-8").strip()
    changed = changed_lines(args.base, at)
    picked = select(changed, data, collected(), sources_at(at, [*changed, BUNDLE]))
    for t, why in picked.items():
        print(f"{t}: {'; '.join(why)}", file=sys.stderr)
        print(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())

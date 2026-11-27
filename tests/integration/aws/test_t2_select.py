"""Offline self-tests of the T2 selection (docs/verification.md, Where the detail lives): the per-test coverage contexts an
aws run records, and tests/harness/t2_select.py, which reads them. Real pytest, coverage and git; nothing reaches AWS."""

import ast
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from coverage import CoverageData

from gpubox import ids
from tests.harness import t2_select

REPO = Path(__file__).resolve().parents[3]
# Two tests that each run one gpubox function in process and in a child, as a T2 runs gpubox in process and as t2.cli.
PROBE = """import subprocess
import sys

from gpubox.ids import slugify

CHILD = "from gpubox.ids import slugify; slugify('child')"


def test_one():
    slugify("one")
    subprocess.run([sys.executable, "-c", CHILD], check=True)


def test_two():
    slugify("two")
    subprocess.run([sys.executable, "-c", CHILD], check=True)
"""


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["serial", "xdist"])
def test_an_aws_run_with_coverage_labels_each_line_with_every_test_that_ran_it_and_its_children(tmp_path, workers):
    """The aws runs' coverage flags (the Makefile's) with the aws conftest: both tests' node ids are on slugify's lines,
    from the test process (--cov-context=test, `<node id>|run`; the C tracer records the second test's repeat hit) and
    from its children (coverage_context, `<node id>`), serially and under xdist, whose workers' data pytest-cov
    combines."""
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    # By the target's name, not its whole line: a target may take prerequisites (`coverage` takes the directory
    # TMPDIR points at, as an order-only one) without changing the recipe this pins.
    for target in ("coverage", "coverage-rerun", "t2-related"):
        head = re.search(rf"^{target}:.*$", makefile, re.MULTILINE)
        assert head, target
        recipe = makefile[head.end() :].split("\n\n", 1)[0]
        assert "COVERAGE_CORE=ctrace" in recipe and "--cov-context=test" in recipe, recipe
        # TMPDIR too (2026-11-22): a staging test refused 14.7 GB because pytest's HOME was under a tmpfs /tmp, and
        # it refused before any AWS call. `coverage` carries TMPDIR inside $(AWS); the other two spell out their own
        # pytest line, and both had omitted it. Either shape is fine, a recipe with neither is not.
        assert "TMPDIR=" in recipe or "$(AWS)" in recipe, recipe
    probe, data_file = tmp_path / "probe", tmp_path / "probe.coverage"
    probe.mkdir()
    (probe / "test_probe.py").write_text(PROBE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUBOX_", "PYTEST_", "COV"))}
    env.update({"PYTHONPATH": str(REPO), "COVERAGE_FILE": str(data_file), "COVERAGE_CORE": "ctrace"})
    cov = [
        f"--cov-config={REPO / 'pyproject.toml'}",
        "--cov",
        "--cov-fail-under=0",
        "--cov-context=test",
        "--cov-report=",
    ]
    args = ["-p", "no:cacheprovider", "-p", "tests.integration.aws.conftest", *cov, *workers, "test_probe.py"]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", *args], cwd=probe, env=env, capture_output=True, text=True, timeout=300
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    data = CoverageData(basename=str(data_file))
    data.read()
    measured = next(f for f in data.measured_files() if f.endswith("/src/gpubox/ids.py"))
    by_line = data.contexts_by_lineno(measured)
    source, first = inspect.getsourcelines(ids.slugify)
    want = {f"test_probe.py::{name}{suffix}" for name in ("test_one", "test_two") for suffix in ("", "|run")}
    for n in range(first + 1, first + len(source)):  # the body
        assert want <= set(by_line.get(n, ())), (n, by_line.get(n))


A = "tests/integration/aws/test_t2_a.py::test_a"
B = "tests/integration/aws/test_t2_b.py::test_b"
GPU = "tests/integration/aws/test_t2_gpu.py::test_gpu"
NEW = "tests/integration/aws/test_t2_b.py::test_new"
P6 = "tests/integration/aws/test_t2_p6_session_policy.py::test_p6"
TESTS = {A: {"aws"}, B: {"aws", "xdist_group"}, GPU: {"aws", "aws_gpu", "xdist_group"}}


def _source(lines: dict[int, str]) -> str:
    return "".join(f"{lines.get(n, '')}\n" for n in range(1, max(lines) + 1))


# The measured files at the data's commit: a module constant (line 1), functions run by tests (f, g), one no test runs
# (h), and one run at import (at_import); bundle.py's build.
SOURCES = {
    "src/gpubox/cli.py": _source(
        {
            1: "X = 1",
            9: "def f():",
            10: "    a = 1",
            11: "    b = 2",
            12: "    return a + b",
            19: "def g():",
            20: "    return 2",
            29: "def h():",
            30: "    return 3",
            35: "def at_import():",
            36: "    return 4",
        }
    ),
    t2_select.BUNDLE: _source({1: "import os", 4: "def build(root):", 5: "    return root"}),
}


@pytest.fixture
def data(tmp_path) -> CoverageData:
    """A real data file with contexts as an aws run writes them, for SOURCES. Outside every test, the test process
    imported both files and called at_import; A ran f's lines 10-11 in process, and its child imported both files and
    ran build; B ran g's line 20 on its xdist group's worker, and its child imported bundle.py only, then read the
    image lock through images.py (as a TEI or own-image deploy does, with no bundle). only_import.py ran only outside
    every test. No context names GPU or NEW."""
    src = tmp_path / "checkout" / "src" / "gpubox"
    imports = {"cli.py": [1, 9, 19, 29, 35], "ship/bundle.py": [1, 4]}
    cov = CoverageData(basename=str(tmp_path / "aws-contexts.coverage"))
    for context, lines in (
        ("", {**imports, "cli.py": [*imports["cli.py"], 36], "only_import.py": [1]}),
        (f"{A}|run", {"cli.py": [10, 11]}),
        (A, {**imports, "ship/bundle.py": [1, 4, 5]}),
        (f"{B}@iam-sim|setup", {"cli.py": [20]}),
        (f"{B}@iam-sim", {"ship/bundle.py": [1, 4], "engines/images.py": [1, 3]}),
    ):
        cov.set_context(context)
        cov.add_lines({str(src / name): got for name, got in lines.items()})
    cov.write()
    return cov


def pick(changed: dict[str, set[int] | None], data: CoverageData, tests=TESTS) -> dict[str, list[str]]:
    return t2_select.select(changed, data, tests, SOURCES)


def test_a_changed_measured_line_selects_only_the_tests_that_ran_it_or_its_function_or_its_file(data):
    assert pick({"src/gpubox/cli.py": {11, 12}}, data) == {A: ["src/gpubox/cli.py: by contexts"]}  # 12: f's body
    assert list(pick({"src/gpubox/cli.py": {20}}, data)) == [B]  # less its group and phase
    assert list(pick({"src/gpubox/cli.py": {9}}, data)) == [A]  # f's def line: f's body, not its importers
    assert list(pick({"src/gpubox/cli.py": {1}}, data)) == [A, B]  # module level: the file's tests
    assert list(pick({"src/gpubox/cli.py": None}, data)) == [A, B]  # deleted: any line of it
    assert pick({"src/gpubox/cli.py": {30}}, data) == {}  # h: no T2 runs it
    # a body line that ran only at import, outside every test, or a file that did: any test may need it
    assert list(pick({"src/gpubox/cli.py": {36}}, data)) == [A, B, GPU]
    assert list(pick({"src/gpubox/only_import.py": None}, data)) == [A, B, GPU]
    assert list(t2_select.select({"src/gpubox/cli.py": {11}}, data, TESTS, {})) == [A, B]  # no source: the file's


def test_a_path_in_neither_the_data_nor_the_rules_selects_every_test(data):
    for path in ("src/gpubox/new.py", "tests/harness/helpers.py", ".env.example"):
        got = pick({path: None}, data)
        assert got == {t: [f"{path}: in neither the data nor the rules"] for t in (A, B, GPU)}, path
    for path in ("Makefile", "tests/harness/ui_client.py"):  # the all rule
        assert list(pick({path: {3}}, data)) == [A, B, GPU], path


def test_docs_and_the_offline_suites_select_none(data):
    changed: dict[str, set[int] | None] = {"docs/verification.md": {1}, "tests/unit/test_cli.py": None}
    for path in (
        "tests/integration/local/test_ui.py",
        "docs/spikes/te/r.json",
        "README.md",
        ".ruff.toml",
        ".gitignore",
    ):
        changed[path] = None
    assert pick(changed, data, {**TESTS, NEW: {"aws"}, P6: {"aws"}}) == {}


def test_no_t2_side_module_imports_from_a_directory_the_none_rule_skips():
    """The none rule holds only while no T2, nor its harness, imports from those directories (the UI client moved to
    tests/harness/ui_client.py for that): an AST scan of every module under tests/integration/aws."""
    skipped = ("tests.unit", "tests.integration.local", "tests.integration.hub", "tests.integration.containers")
    found = []
    for path in sorted((REPO / "tests" / "integration" / "aws").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            names += [a.name for a in node.names] if isinstance(node, ast.Import) else []
            found += [f"{path.name}: {n}" for n in names if n.startswith(skipped)]
    # its two offline tests (no aws mark) hold the template's role actions: no T2 outcome depends on test_template
    offline = ["test_t2_p6_session_policy.py: tests.unit.test_template"] * 2
    assert found == offline, found


def test_a_data_file_selects_every_test_that_ran_its_reader(data):
    """The image lock, the engines' data, the freezes and instances.json are read outside bundle.build (a TEI or
    own-image deploy, a plan): every test that ran any line of the reader, every aws_gpu test with no context, and
    every test with no context; every test if the data doesn't measure the reader. A tracked record a T2 asserts:
    that T2's tests."""
    lock = "src/gpubox/engines.lock.json"
    images = f"{lock}: read by src/gpubox/engines/images.py"
    got = pick({lock: {2}}, data, {**TESTS, NEW: {"aws"}})
    assert got == {B: [images], NEW: ["no context in the data"], GPU: [f"{lock}: gpu", images]}  # not A: no lock
    assert list(pick({"src/gpubox/instances.json": None}, data)) == [A, B, GPU]  # unmeasured
    cap = "tests/integration/aws/test_t2_p6_instance_cap.py::test_the_cap_refuses_only_the_type"
    inst = "src/gpubox/instances.json"
    got = pick({inst: None}, data, {cap: {"aws"}})  # the cap T2 checks the stack's types, set from it at setup
    assert f"{inst}: read by tests/integration/aws/test_t2_p6_instance_cap.py" in got[cap], got
    record = "docs/spikes/p6/s8-rerun.json"
    got = pick({record: None}, data, {**TESTS, P6: {"aws"}})
    assert got == {P6: [f"{record}: read by tests/integration/aws/test_t2_p6_session_policy.py"]}


def test_serve_runtime_selects_the_tests_that_ran_build_or_every_test_without_it(data, tmp_path):
    """build's body, not bundle.py's module lines (B's child imported it, and deploys nothing), and every aws_gpu test
    without a context; every test without build in the data or the source."""
    changed: dict[str, set[int] | None] = {"src/gpubox/serve_runtime/ingress.py": {7}}
    assert pick(changed, data) == {t: ["src/gpubox/serve_runtime/ingress.py: deploys"] for t in (A, GPU)}
    assert list(t2_select.select(changed, data, TESTS, {})) == [A, B, GPU]
    empty = CoverageData(basename=str(tmp_path / "empty.coverage"))
    assert list(pick(changed, empty)) == [A, B, GPU]


def test_an_aws_gpu_test_without_a_context_is_selected_only_by_the_gpu_deploys_and_reader_rules(data):
    assert GPU not in pick({"src/gpubox/cli.py": {10}}, data)
    assert pick({"src/gpubox/templates/x.tmpl": None}, data) == {
        t: ["src/gpubox/templates/x.tmpl: deploys"] for t in (A, GPU)
    }
    assert list(pick({"src/gpubox/engines/__init__.py": {3}}, data)) == [GPU]  # the gpu rule


def test_a_t2_file_selects_its_own_tests(data):
    tests = {**TESTS, NEW: {"aws"}}
    got = pick({"tests/integration/aws/test_t2_b.py": {4}}, data, tests)
    assert got == {t: ["tests/integration/aws/test_t2_b.py: its own"] for t in (B, NEW)}
    assert pick({"tests/integration/aws/test_t2_select.py": None}, data, tests) == {}  # holds no aws test


def test_a_test_without_a_context_is_selected_wherever_contexts_decide(data):
    tests = {**TESTS, NEW: {"aws"}}
    got = pick({"src/gpubox/cli.py": {20}}, data, tests)
    assert got == {B: ["src/gpubox/cli.py: by contexts"], NEW: ["no context in the data"]}
    assert list(pick({"src/gpubox/templates/x.tmpl": None}, data, tests)) == [A, NEW, GPU]
    assert list(pick({"src/gpubox/engines/__init__.py": {3}}, data, tests)) == [GPU]  # the gpu rule only


def _git(cwd: Path, *args: str) -> None:
    """git in a temp repo, with none of this machine's config (no signing or hooks), as tests/unit's checkouts do."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    ident = ("-c", "user.name=gpubox test", "-c", "user.email=test@example.invalid", "-c", "init.defaultBranch=main")
    cmd = ["git", *ident, "-C", str(cwd), *args]
    subprocess.run(cmd, check=True, capture_output=True, env=env, timeout=60)


def test_changed_lines_reads_the_branch_and_the_working_tree_in_the_datas_numbering(tmp_path, monkeypatch):
    """A real repo: the data's commit, then the branch's base, then a commit and uncommitted work. Each changed path's
    lines are the old side of its diff from the data's commit (a pure insertion: the lines either side); a new,
    deleted or binary file, or one the data's commit already has as it is, is whole (None)."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    a, gone, blob = repo / "src" / "a.py", repo / "src" / "gone.py", repo / "src" / "blob.bin"
    a.write_text("".join(f"line{n}\n" for n in range(1, 11)), encoding="utf-8")
    gone.write_text("x = 1\n", encoding="utf-8")
    blob.write_bytes(b"\0\1")
    (repo / "same.py").write_text("y = 1\n", encoding="utf-8")
    t2 = repo / "tests" / "integration" / "aws" / "test_t2_x.py"
    t2.parent.mkdir(parents=True)
    for since in (repo / "src" / "old.py", t2, repo / "other.txt"):
        since.write_text("v = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "data")
    (repo / "same.py").write_text("y = 2\n", encoding="utf-8")
    for since in (repo / "src" / "old.py", t2, repo / "other.txt"):  # changed since the data, before the base
        since.write_text("v = 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "base")  # the data's commit is older than the base
    _git(repo, "tag", "base")
    lines = a.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[1] = "changed2\n"  # line 2
    lines.insert(6, "inserted\n")  # after line 6
    a.write_text("".join(lines), encoding="utf-8")
    gone.unlink()
    blob.write_bytes(b"\0\2")
    (repo / "same.py").write_text("y = 1\n", encoding="utf-8")  # back to the data's version
    _git(repo, "commit", "-q", "-am", "change")
    lines[8] = "uncommitted\n"  # old line 8
    a.write_text("".join(lines), encoding="utf-8")
    (repo / "src" / "new.py").write_text("z = 1\n", encoding="utf-8")
    got = t2_select.changed_lines("base", "base~1", repo)
    # src/old.py and the T2 file changed only between the data's commit and the base: stale data, so they count
    # (other.txt does not: only source and T2 files do)
    assert got == {
        "same.py": None,
        "src/a.py": {2, 6, 7, 8},
        "src/blob.bin": None,
        "src/gone.py": None,
        "src/new.py": None,
        "src/old.py": {1},
        "tests/integration/aws/test_t2_x.py": {1},
    }


def test_the_data_is_build_s_else_the_main_checkouts_archive(tmp_path, monkeypatch):
    """main's default --data, in a real worktree: its build/ file, else the archive in the main checkout (the common git
    dir's parent), else build/'s path, which main reports missing."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q")
    _git(main, "commit", "-q", "--allow-empty", "-m", "init")
    tree = main / ".worktrees" / "side"
    _git(main, "worktree", "add", "-q", "-b", "side", str(tree))
    (tree / "build").mkdir()
    assert t2_select.data_file(tree) == tree / t2_select.DATA  # an empty build/ and no archive
    archived = main / t2_select.ARCHIVED
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"")
    assert t2_select.data_file(tree).resolve() == archived.resolve()
    (tree / t2_select.DATA).write_bytes(b"")
    assert t2_select.data_file(tree) == tree / t2_select.DATA


MOD = """LIMIT = 3


def show(xs):
    for x in xs:
        print(x)


def size(n):
    if n > LIMIT:
        return "big"
    else:
        return "small"
"""
NAMES = ("empty", "one", "big", "small", "import")
EMPTY, ONE, BIG, SMALL, IMPORT = (f"tests/integration/aws/test_t2_m.py::test_{n}" for n in NAMES)
# The arcs a real run (branch = true) records for MOD: the test process's import, outside every test; EMPTY's child,
# which imported it and called show([]); IMPORT's child, which only imported it; and ONE, BIG and SMALL in process.
ARCS = {
    "": [(-1, 1), (1, 4), (4, 9), (9, -1)],
    EMPTY: [(-1, 1), (1, 4), (4, 9), (9, -1), (-4, 5), (5, -4)],
    IMPORT: [(-1, 1), (1, 4), (4, 9), (9, -1)],
    f"{ONE}|run": [(-4, 5), (5, 6), (6, 5), (5, -4)],
    f"{BIG}|run": [(-9, 10), (10, 11), (11, -9)],
    f"{SMALL}|run": [(-9, 10), (10, 13), (13, -9)],
}


@pytest.mark.parametrize(
    ("line", "text", "insert", "want"),
    [
        (11, '        return "large"', False, {BIG}),  # a body line that ran: only the tests that ran it
        (9, "def size(n, limit=LIMIT):", False, {BIG, SMALL}),  # the def line: the tests that ran size's body
        (12, "    elif n <= LIMIT:", False, {BIG, SMALL}),  # else: has no data: size's body
        (1, "LIMIT = 4", False, {EMPTY, ONE, BIG, SMALL, IMPORT}),  # module level: every test that ran the file
        # appended at show's end, after its loop body (EMPTY never ran that): show's callers, not its importer
        (6, '    print("done")', True, {EMPTY, ONE}),
        (13, "def extra():", True, {EMPTY, ONE, BIG, SMALL, IMPORT}),  # a new top-level function: the file's tests
        # one hunk: appended at show's end, then a module-level line (its least indent, 0): the file's tests (fix 3)
        (6, '    print("done")\natexit.register(show)', True, {EMPTY, ONE, BIG, SMALL, IMPORT}),
    ],
    ids=[
        "body-line",
        "def-line",
        "else-to-elif",
        "module-constant",
        "appended-at-a-functions-end",
        "new-function",
        "appended-then-module-level",
    ],
)
def test_a_line_its_contexts_cant_tell_selects_its_functions_or_its_files_tests(
    tmp_path, monkeypatch, line, text, insert, want
):
    """Fix round 1 (the review's probe): a def line or a module constant carries the import, not the callers; else:
    has no data; a statement after a loop body runs where the body may not. A real repo (the data's commit, then the
    change) and real arc data: changed_lines, sources_at and select as main runs them."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    repo = tmp_path / "repo"
    mod = repo / "src" / "gpubox" / "mod.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(MOD, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "data")
    lines = list[str](MOD.splitlines(keepends=True))
    if insert:
        lines.insert(line, f"{text}\n")
    else:
        lines[line - 1] = f"{text}\n"
    mod.write_text("".join(lines), encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "change")
    data = CoverageData(basename=str(tmp_path / "aws-contexts.coverage"))
    for context, arcs in ARCS.items():
        data.set_context(context)
        data.add_arcs({str(mod): arcs})
    data.write()
    changed = t2_select.changed_lines("HEAD~1", "HEAD~1", repo)
    tests = {t: {"aws"} for t in (EMPTY, ONE, BIG, SMALL, IMPORT)}
    assert set(t2_select.select(changed, data, tests, t2_select.sources_at("HEAD~1", changed, repo))) == want


def test_an_insertion_counts_as_its_functions_only_when_indented_deeper_than_its_def(tmp_path):
    """After a method's last line: at the method's body indent, the method's callers; at the class's (a new method),
    the lines either side, the file's tests once past the method's end."""
    caller, importer = (f"tests/integration/aws/test_t2_c.py::test_{n}" for n in ("caller", "importer"))
    cov = CoverageData(basename=str(tmp_path / "c.coverage"))
    measured = str(tmp_path / "src" / "gpubox" / "c.py")
    for context, lines in ((f"{caller}|run", [3]), (importer, [1, 2])):
        cov.set_context(context)
        cov.add_lines({measured: lines})
    cov.write()
    sources = {"src/gpubox/c.py": "class C:\n    def m(self):\n        return 1\n"}
    tests = {caller: {"aws"}, importer: {"aws"}}
    for gap, want in ((t2_select.Gap(3, 8), [caller]), (t2_select.Gap(3, 4), [caller, importer])):
        assert list(t2_select.select({"src/gpubox/c.py": {gap}}, cov, tests, sources)) == want, gap


def test_collected_lists_every_aws_test_with_its_marks():
    """The real collection (nothing runs): only aws tests, each with its marks, and the conftest's xdist group on the
    aws_gpu ones."""
    got = t2_select.collected()
    assert len(got) >= 80 and all("aws" in marks for marks in got.values()), len(got)
    gpu = {t for t, marks in got.items() if "aws_gpu" in marks}
    assert "tests/integration/aws/test_t2_vllm.py::test_vllm_serves_every_llm_route_then_down_leaves_nothing" in gpu
    assert all("xdist_group" in got[t] for t in gpu)
    assert not [t for t in got if t.startswith("tests/integration/aws/test_t2_select.py")]


def test_t2_related_runs_only_the_selected_tests_as_the_aws_target_does_then_the_verify_sweep():
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    head = re.search(r"^t2-related:.*$", text, re.MULTILINE)  # by name: the target takes a prerequisite
    assert head, "t2-related"
    recipe = text[head.end() :].split("\n\n", 1)[0]
    assert 'test -n "$(BASE)"' in recipe and 'python -m tests.harness.t2_select --base "$(BASE)") || exit' in recipe
    assert 'echo "no T2 is related"; exit 0' in recipe  # an empty list never runs the whole suite
    assert "$(call verified,COVERAGE_FILE=$(COV_AWS) " in recipe and "--cov-append" in recipe
    assert "-n $(GPUBOX_AWS_WORKERS) --dist loadgroup --no-loadscope-reorder --max-worker-restart 0" in recipe
    assert recipe.rstrip().endswith("$$ids)") and "tests/integration/aws" not in recipe.split("pytest", 1)[1]

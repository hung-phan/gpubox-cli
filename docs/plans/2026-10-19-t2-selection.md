# Run only the T2s a change touches: Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `make t2-related BASE=<commit>` picks the real-AWS tests (T2) that a change can affect and runs only those, with the verify sweep after. Today the main session picks them by hand. The human asked for this on 2026-10-18: "why don't you only run test for related file". The full suite is about 13 hours of test time and about $55 a run, most of it the GPU chain on p4d.

**Survey (2026-10-19, read-only, 83 aws tests in 41 files):**
- 52 tests create no endpoint, 2 run training jobs only, and 29 deploy.
- The GPU chain is about 2.2 h one after another, and most of the money: p4d was $47.24 of the M1b end run's $55.40.
- The long CPU tests are about 4.7 h of measured time.
- Only 28 of the 83 have an archived duration, because pyproject keeps `--durations=5`.

**Decided (main session's ruling, 2026-10-19): no shared read-only deployment.**
- Only 9 tests just read what they deploy, and only `test_t2_vendored` runs on the hero unchanged. A shared hero therefore saves about one CPU deploy (15 min, $0.05).
- Making it work needs:
  - an xdist group or cross-process locks.
  - the hero's HOME copied into each reader.
  - the warm preset against the 14.7 min idle tail.
  - the hero holding `t2.lock` and an instance slot for its whole life.
  - the hero being down before `test_deploy_serves_then_down_leaves_nothing`, whose second `down` needs no other holder of the hero's blobs.
- That costs more than it saves.
- Cost if wrong: about 15 min and $0.05 per full run.

**Architecture:**
1. **Per-test coverage contexts on aws runs.** Each T2 run with coverage records which source lines each test ran, in its own process and in the gpubox processes it starts (`t2.cli`, `t2.pty`, `on_pty`, `deploy_child.py`).
   - On Python 3.14 coverage's default sysmon core drops a repeat hit in a later test, so aws runs use `COVERAGE_CORE=ctrace`.
   - pytest-cov's `--cov-context=test` labels the test process.
   - An autouse fixture in `tests/integration/aws/conftest.py` puts the test's node id into the subprocess config (`COVERAGE_PROCESS_CONFIG`'s `[run] context`), so the children label their lines too.
   - aws runs also pass `--durations=0`, so every test's time is in the log.
2. **A selector, `tests/t2_select.py`** (`python -m tests.t2_select --base <commit> [--data <file>]`). It reads `git diff --name-only <base>...HEAD`, plus the working tree, and prints the T2 node ids to run, one per line, with its reasons on stderr. For each changed file:
   - **A measured source file** (`src/gpubox/**/*.py` in the data): the tests whose contexts ran a changed line. Changed lines are the old-side lines of each diff hunk from the data's commit to HEAD. A pure insertion counts the line before it.
   - **A static rule** (one small table in the selector), for paths coverage can't see:
     - `all`: `src/gpubox/bootstrap/gpubox.yaml` (a change updates the shared stack), `tests/integration/aws/t2.py` and `conftest.py`, `tests/reaper/**`, `tests/spike/conftest.py`, `pyproject.toml`, `uv.lock`, `Makefile`.
     - `deploys` (every test whose contexts ran `src/gpubox/ship/bundle.py`, which packs every app it deploys): `src/gpubox/serve_runtime/**`, `src/gpubox/templates/**`, `tests/fixtures/**`, `src/gpubox/engines/*.json`, `src/gpubox/targets/sagemaker/instances.json`, and the image locks.
     - `gpu` (every `aws_gpu` test): `src/gpubox/engines/**` and the GPU and image paths the GPU chain alone exercises, named in the table.
     - `none`: `docs/**`, `skills/**`, `tests/unit/**`, `tests/integration/{local,hub,containers}/**`, `scripts/**`.
   - **A T2 test file:** its own tests.
   - **Any other path:** `all`. The selector fails safe.
   - **A test with no context in the data** (new, or never run with contexts) is selected, except an `aws_gpu` test, which follows the `gpu` rule. A full GPU run costs about $47 and its paths are few and known.
3. **Seeding the data.** One CPU-only run of every non-GPU T2 with contexts (about 4 h at `-n 6`, about $5) writes `build/aws-contexts.coverage` and its commit to `build/aws-contexts.commit`. After that, each merge's archive keeps the latest contexts file and its commit, as `aws-m1c.coverage` is kept now.
4. **`make t2-related BASE=<commit>`** runs the selected tests the way `make coverage-rerun` runs one file: with contexts, appending to the aws data, then the verify sweep. If nothing is selected it says so and runs nothing.

**Tasks and size:** four tasks, about 250 lines of tooling and 200 of tests. Tasks 1 to 3 are offline. Task 4 is the seeding run.

**Global constraints** (the repo's `docs/working-rules.md` applies):
- Real tests only. No mocks of AWS, git or coverage. The selector's tests build a real git repo in tmp and a real `CoverageData` with contexts.
- Smallest-change mode: the smallest complete change. No config file for the rules (one dict in the selector), no plugin, no new dependency.
- No account info in git. Agents never run AWS tests. The main session runs Task 4, detached, with the verify sweep after and a read-only check.

---

### Task 1: Per-test contexts on aws runs

**Files:** `Makefile`, `tests/integration/aws/conftest.py`, a tooling test under `tests/integration/aws/` (offline, `not aws`).

- [ ] In the Makefile, the aws runs that collect coverage (`make coverage`'s aws step, `coverage-rerun`, and the new `t2-related` in Task 3) add `COVERAGE_CORE=ctrace` and `--cov-context=test`. Every aws run adds `--durations=0`. Leave pyproject's `dynamic_context` unset: under xdist, pytest-cov raises `DistCovError` with it.
- [ ] Add an autouse fixture in `tests/integration/aws/conftest.py`. When `COVERAGE_PROCESS_CONFIG` is set, it sets that serialized config's `[run] context` to the test's node id for the test's duration (monkeypatch the env). `t2.env` then hands it to every child. When the variable is unset, it does nothing.
- [ ] Add an offline tooling test. It runs a tiny pytest session in a subprocess under `COVERAGE_CORE=ctrace`, with `--cov-context=test` and this fixture. The session has two tests. Each one starts a `python -c` child that imports one gpubox module function and calls it. Read the data with `CoverageData.contexts_by_lineno` and assert that both tests' node ids are on that function's lines.
- [ ] Run `make lint` and the tooling suite.

### Task 2: The selector

**Files:** `tests/t2_select.py`, `tests/integration/aws/test_t2_select.py` (offline tooling test).

- [ ] `select(changed: dict[str, set[int] | None], data: CoverageData, tests: dict[str, set[str]]) -> dict[str, list[str]]` is pure and maps each selected node id to its reasons. `changed` maps each path to its changed old-side lines, or None for a whole file (new, deleted or binary). `tests` maps each collected aws node id to its marks.
- [ ] Glue around it:
  - `changed_lines(base, data_commit)` uses `git diff -U0` from the data's commit to HEAD for measured files, and `git diff --name-only base...HEAD` plus the working tree for the set of paths.
  - `collected()` runs `pytest --collect-only -q -m aws tests/integration/aws` and reads each test's marks through a small `--collect-only` plugin hook, or the existing AST guard helpers if they already list the marks.
  - `main()` prints the node ids.
- [ ] The rules table is the one in this plan's Architecture 2. The GPU paths are the ones the `aws_gpu` tests' own files and their engines import. Name them in the table with a one-line why.
- [ ] Tests, against a real tmp git repo and a real `CoverageData` written with `add_lines` per context:
  - a changed measured line selects only its tests.
  - an unmeasured src path selects all.
  - `docs/` selects none.
  - `serve_runtime/` selects the tests that ran `bundle.py`.
  - an `aws_gpu` test with no context is selected only by the `gpu` rule.
  - a T2 file selects its own tests.
  - a test with no context is selected.
- [ ] Run `make lint` and the tooling suite.

### Task 3: `make t2-related` and the docs

**Files:** `Makefile`, `docs/verification.md`, `docs/working-rules.md` (one line, if it names how to pick T2s).

- [ ] `make t2-related BASE=<commit>` runs `python -m tests.t2_select --base $(BASE)`. If the list is empty it prints "no T2 is related" and exits 0. Otherwise it runs `$(call verified,COVERAGE_FILE=$(COV_AWS) COVERAGE_CORE=ctrace GPUBOX_T2=1 uv run ... pytest -n $(GPUBOX_AWS_WORKERS) --dist loadgroup -m aws --cov-context=test $(COV) --cov-append --cov-report= <ids>)`.
- [ ] In `docs/verification.md`, a short "Which T2s a change needs" section covers:
  - the contexts.
  - the rules table.
  - fail safe.
  - the seeding and the archive (`aws-contexts.coverage` and its commit).
  - the no-shared-deployment ruling, with its numbers.
- [ ] Run `make lint` and `make test`.

### Task 4: Seed the contexts (main session, real AWS)

- [ ] Run every non-GPU T2 with contexts, detached:
  - `COVERAGE_FILE=build/aws-contexts.coverage COVERAGE_CORE=ctrace GPUBOX_T2=1 ... pytest -n 6 --dist loadgroup -m "aws and not aws_gpu" --cov-context=test --durations=0 -rP tests/integration/aws`, with a 6 h hard deadline.
  - then `reap --verify` and the read-only check.
  - Record HEAD in `build/aws-contexts.commit`.
- [ ] Check the data:
  - every non-GPU test that passed has a context.
  - a CLI-driven test such as `test_cli_end_to_end_hero` has lines in `cli.py` under its own context, which proves the children are labelled.
- [ ] `python -m tests.t2_select --base HEAD~1` on a docs-only commit prints nothing. On a `targets/sagemaker/teardown.py` change it prints the deploying tests and not the 52 that deploy nothing.
- [ ] Archive the data and its commit to `.scratch/archive/t2-selection/`, and record the run's time, cost and every test's duration in `docs/verification.md` and `docs/progress.md`.

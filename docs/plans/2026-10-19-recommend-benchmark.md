# `gpubox recommend --benchmark` Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** an opt-in, consent-gated `gpubox recommend --benchmark`. It measures the user's own deployment as
deployed, with gpubox's own short client-side load, once the person approves it. It reports measured throughput and
latency labelled `measured`. The free in-code recommender stays the default.

**Architecture:** one new module, `src/gpubox/bench.py`, and a sixth consent-gated command, `benchmark`. The new
command takes exactly the path `stop`, `start`, `idle` and `down` take (R1).
- The load loop is the T2s' `REF_IPS` method, moved here from `tests/engines_local.py`. It is a closed loop:
  `workers` calls in flight, round after round. `tests/engines_local.py` then calls it. Its statistics and the
  sweep's shape are the perf prototype's rules (`tests/spike/perf/load.py`). A short concurrency sweep (1, 2, 4, 8)
  runs under hard caps on time and calls. The steps share one deadline.
- `gpubox recommend --benchmark` checks two things first (R7). `gpubox status`'s read must say `serving`, and the
  warm window must not end inside the run. Then it files a `benchmark` plan made from local files only. The plan has
  no request. It creates, changes and deletes no AWS resource. Its card shows what it runs on, the caps and what it
  can cost. The plan hash binds all of it. The command exits 3 (needs-approval), as every gated command does.
- The approving process (`gpubox approve`, `gpubox ui`) runs the load as the plan's apply. It checks serving again
  with the apply's own session. Then it sends every call through `gpubox invoke`'s buffered path
  (`invoke.sagemaker.invoke_with`) with `wake = "start"`, so nothing wakes. A call's latency is the reply's own `ms`.
  It writes the run to `deployments/<id>/benchmark.json`.
- `gpubox recommend` gets a top-level `benchmark` block. The block holds what a benchmark can cost (from local
  files, no AWS call). It also holds the last run, while what it ran on is still what is deployed.
- The skill says when to file one. It also says how to relay the bound and the measured steps.

**Tasks and size:** six tasks. Tasks 1 to 5 run offline and merge on unit and local tests plus review. Task 6 is
the real-AWS T2 at the end of the branch. About 450 lines of product code, docstrings included (about 320 of them
in `bench.py`), and about 500 lines of tests.

**Tech stack:** Python 3.12 (floor 3.10), typer, botocore through gpubox's invoke clients, `concurrent.futures` and
jsonschema (Draft 2020-12). The tests use pytest with real loopback HTTP servers and real local state files. The
real-AWS legs use the T2 harness.

**Spec and inputs:**
- `docs/product-decisions.md`, "AWS Inference Recommender as an opt-in benchmark (human, 2026-10-16)". The human:
  "i really like inference recommender functionality", then "Spike it, then add opt-in". The record: the benchmark
  "runs only when asked, its cost is shown at consent, and it never runs by default". The worker's ruling (line
  ~187): gpubox's own client-side load against the user's own deployment, with the method the T2s use for
  `REF_IPS`. That ruling also labels measured rows as such, bills only the deployment's time, and shows the cost at
  consent.
- The controller's rulings of 2026-10-19 (R1, R4, R5 below): `--benchmark` is consent-gated, the loop is closed
  only, and the 15 s step cap stays.
- `docs/spikes/2026-10-16-benchmark-spike-results.md`: IR is a no-go, and `CreateAIBenchmarkJob` is unproven.
- `docs/research/2026-10-12-performance-and-scaling.md` section 6 (`gpubox bench`): the warm-up, the doubling steps,
  the sample sizes and the closed-loop label. Also the cache caveat, and the open-loop and nonce defaults the human
  accepted as 12.3 Q3 (R5).
- `tests/spike/perf/load.py`, the perf spikes' `gpubox bench` prototype (tested in `tests/spike/perf/test_offline.py`):
  `pct`, `summarize`'s sample sizes and failure counts, `sweep`'s warm-up (R3). Read it before Task 1.
- The gated-command path this plan reuses. Read it before Tasks 2 and 3, in slices, because `consent.py`
  and `cli.py` are large. From `consent.py`: `COMMANDS`, `check_record`, `gate`, `run_claimed`, `card_lines`,
  `idle_line` and `DONE_WORDS`. From `cli.py`: `_gated`, `_make_plan`, `_config`, `_no_profile`, `_approve`, `_done`
  and `Planned`. From `targets/__init__.py`: `FROM_DEPLOYED`, `make_plan` and `rerender`. From `targets/base.py`:
  `TargetPlan`. From `plan.py`: `HASHED`, `build_plan`, `_cost`, `_notes` and `recap`. From
  `targets/sagemaker/target.py`: `SageMakerTarget.plan`, `apply`, `_approved`, `fresh_check`, `_ledger_state`,
  `deployed_facts`, `deployed_bounds`, `deployed_smoke`, `deployed_contract` and `idle_tail_for`. Also
  `targets/sagemaker/idle.py`, the closest gated command in size. From `events.py`: `FLOWS`, `TERMINAL_PHASE`,
  `DETAIL_SCHEMAS` and `RECOMMEND_DOC_SCHEMA`. From `state.py`: `receipt_path` and `atomic_write_json`. From
  `ui/server.py`: the apply thread and `APPLIES`.
- The rest this plan touches: `src/gpubox/recommend.py` (the docstring), `cli.py` (`recommend_cmd`,
  `_recommend_lines`) and `tests/engines_local.py` (`inputs_per_second`). It reads, and doesn't change,
  `targets/sagemaker/status.py` (`status`, `state_of`, `window_end`, `busy_state`). It also reads these without
  changing them: `src/gpubox/invoke/sagemaker.py`
  (`invoke_with`, `Clients`, `Endpoint`, `Reply.ms`, `copy_counts`, `at_zero`, `smoke`, `RUNTIME`, `CONTROL`).

**Skipped (one line each):**
- A multi-type sweep with temporary deployments (R2).
- The open-loop Poisson step and nonce-salted prompts (R5).
- From the perf prototype: `open_loop`, `Bodies`, `knee`, `raw`, `measured` and the 10% discard (the warm-up stands
  in for it).
- A step that runs on until it has the design's 200 calls (R4).
- `--file`, `--steps`, `--slo`, `--max-errors`, `--route` and `--stream` options (R10).
- A `stale` label on a past run: a run of what is no longer deployed is dropped (R9).
- Benchmark-specific words for an approval killed outright (`terminal.abandoned`'s generic fix stands).
- Server-side CloudWatch metrics.
- A new `gpubox ui` page: the benchmark's card is the consent page's (`plan.card`).
- A README line.
- `CreateAIBenchmarkJob`.

## Rulings

- **R1. Consent (controller's ruling, 2026-10-19, which reverses the worker's).** Ruling: `--benchmark` is
  consent-gated. It is a sixth command in `consent.COMMANDS` (`"benchmark"`), on exactly the path `stop`, `start`,
  `idle` and `down` take. `gpubox recommend --benchmark` checks that the deployment is serving (R7: it never wakes a
  copy). Then it files a pending `benchmark` plan through `cli._gated` and exits 3 needs-approval. That holds at a
  human's TTY too, since a gated command never prompts (`consent.gate`). The card shows the cost bound (R8's
  `usd_up_to`, labelled estimate) and the sweep caps (R4). It also shows the deployment, its instance type, engine
  and copies as deployed. It also shows that the command changes no AWS resource. The plan hash binds all of it (a
  `benchmark` block in `plan.HASHED`). The approving process (`gpubox approve`, `gpubox ui`) runs the load as the
  plan's apply (`consent.run_claimed`, then `SageMakerTarget.apply`, then `bench.run`). The apply checks serving
  again first. It emits the usual `benchmark` started/succeeded/failed events. It writes the run to
  `deployments/<id>/benchmark.json` with `state.atomic_write_json`, which plain `recommend` then shows (R9). Why:
  the decision record says the benchmark "runs only when asked, its cost is shown at consent". Under P6 a yes in
  chat is not consent: only the person's own `gpubox approve` or `gpubox ui` applies a plan. Cost if wrong: back to
  an invoke-class command. That means dropping `"benchmark"` from `COMMANDS`, `FROM_DEPLOYED`, `FLOWS` and
  `Planned`. `--benchmark` would then run `bench.run`'s load in the agent's own process with `connect(write=True)`,
  as `gpubox invoke` does (about 30 lines fewer).
- **R2. As deployed only.** Ruling: the benchmark measures the deployment as it is deployed: its instance type,
  engine and copies. To compare types, the agent redeploys on another type and benchmarks again. The skill says so.
  - Why: the human asked for the smallest version. A temporary deployment per type would need a consent and a
    teardown per type.
  - Cost if wrong: a later `--types` that plans, deploys and benchmarks each type under its own consent.
- **R3. Lift the T2 loop and take the prototype's rules.** Ruling: `bench.load` is
  `tests/engines_local.inputs_per_second`'s loop (rounds of `workers` calls through a `ThreadPoolExecutor`, for
  `seconds`). It adds a hard call cap and a stop rule, and it returns each call's result. `inputs_per_second` now
  calls it, so there is one load generator. `tests/spike/perf/load.py` gives `bench.py` its rules, not its code.
  The first rule is `pct`'s nearest rank (`bench.pct`, with an integer rank). The second is `summarize`'s failures
  counted by kind, with its `MIN_P50 = 100` and `MIN_P95 = 200` (R4). The third is `sweep`'s 20 warm-up calls at
  concurrency 1 before the doubling steps.
  - Why: the controller asked for reuse, and `REF_IPS` is pinned to numbers the T2 loop measured. The prototype's
    `closed_loop` has no call cap (its count is a floor) and its `Sample`s carry open-loop schedule times. `load.py`
    stays stdlib and boto3 only, as the spikes that recorded with it ran.
  - Cost if wrong: the T1/T2 rate helper gets its own 10-line loop back. Or `load.py` imports `bench.pct` and the
    two minimums (about 8 lines out of it).
- **R4. The sweep's shape.** Ruling:
  - Up to `WARMUP = 20` warm-up calls, one at a time, for at most `STEP_S` (not counted): `load` at 1 in flight,
    whose first failure raises.
  - Then `STEPS = (1, 2, 4, 8)` calls in flight, each step for `STEP_S = 15` s or `MAX_CALLS = 300` calls, whichever
    comes first. The steps share one deadline (`len(STEPS) x STEP_S` from the first), so a slow round shortens the
    steps after it rather than stretching the run.
  - The sweep ends after the first round that has a failed call.
  - A step's p50 needs 100 answered calls and its p95 200 (perf design 6.2, `load.py`'s `MIN_P50`/`MIN_P95`). Below
    that it is null ("n/a"), and `basis` says so.
  - `MAX_S = (len(STEPS) + 1) x STEP_S + 2 x CALL_MAX_S = 435` s bounds the run. The warm-up and the sweep each
    start calls for their time, then finish the calls in flight. `CALL_MAX_S = 180` is one call's worst case. It
    covers `ready`'s copy-count read and, after a no-capacity answer, `recount`'s read (`CONTROL`: 3 tries of
    5 + 10 s). It also covers InvokeEndpoint (`RUNTIME`: 10 + 70 s) and retry backoff's few seconds.
  - Why: the perf design's warm-up, doubling steps and sample sizes, capped hard. The hard caps keep the benchmark
    short (typically about 62 s) and keep the bound on the card true. Past the first failure, more concurrency only
    adds failures. A `zero-copies` answer must end it at once.
  - Cost if wrong: these are constants, and the shared deadline is 3 lines of `sweep`.
  - **The step cap (controller's ruling, 2026-10-19).** Ruling: keep the 15 s per-step cap. A step's p50 and p95
    stay null below their minimum answered calls (as above). Why: a bounded cost wins over a fuller step. The perf
    design's "whichever comes later" would make a slow endpoint's step (a generation of seconds) minutes long and
    billed. `MAX_S` and the bound would grow with it. Cost if wrong: a step that runs until it has 200 answered
    calls is `sweep` passing a call floor instead of `step_s`. It also needs a `MAX_S` and a bound computed from the
    slowest call (about 10 lines and a longer, costlier run).
- **R5. Closed loop only, labelled (controller's ruling, 2026-10-19).** Ruling: the numbers are closed-loop. The
  `basis` says "closed loop", as section 6.2 requires for closed-loop numbers. It also says that every call sends
  the same request, so a cache may flatter it. The open-loop Poisson step and the nonce-salted prompts (12.3 Q3,
  which the human accepted for the `gpubox bench` design) are not built. Why: the decision record's worker ruling
  (product-decisions line ~187) names the T2s' closed-loop method for this command. An open-loop step would also
  need a rate-choice rule (the scaling target's rps) that `recommend` can't read. Prefix-cache nonces concern only
  vLLM's OpenAI bodies. Cost if wrong: about 30 lines in `bench.py` (`open_loop`, `salted`) and 2 tests, plus
  5 to 10 more instance-minutes a run.
- **R6. The call path.** Ruling: calls go straight to InvokeEndpoint through `invoke_with`, with `Endpoint(wake=
  "start")` and one `Clients.of(aws)` of the approved apply's own session. That session is
  `SageMakerTarget._approved`'s `connect_operator`: the operator role named, tagged and scoped by the session policy
  for this plan, and pinned to its account and region. That is how an apply's smoke builds its clients
  (`invoke.sagemaker.smoke`). The calls never go through `gpubox ui`'s `/r/`. A call's latency is its reply's `ms`
  (InvokeEndpoint and its read, as `gpubox invoke` reports it, without `ready`'s copy-count read), taken on the
  approving machine. The `basis` says client-side.
  - Why: it is the session the person's approval made, and the one an apply's smoke already invokes with. It adds no
    `connect` call site, so `tests/unit/test_operator_paths.py` stays as it is. Invoke's and the stream's code stay
    untouched.
  - Cost if wrong: a proxy path is a different `send` closure.
- **R7. The serving check, twice.** Ruling:
  - At filing, in `recommend_cmd`, `targets.config_for("invoke", dep)` runs first, as `gpubox invoke` does. A
    deployment never deployed or taken down is then `preflight`/`not-deployed`, with no AWS call. Then the target's
    `status(dep)` reads the state with the read-only describes `gpubox status` makes. Like `gpubox status`, it
    records a changed state. `bench.refusal` then refuses any state but `serving` with one code,
    `preflight`/`not-serving` (exit 10), and files nothing. Its fix is `bench.FIXES`'s fix for that state
    (scaled-to-zero: `gpubox start`), else status's own (`failed`), else "wait until serving". A serving deployment
    whose warm window ends within `MAX_S` (status's `warm_until`) is refused the same way, with the fix
    `gpubox start` for a fresh window. The window's end takes the copy whatever the traffic, so the run would end in
    `zero-copies` failures that read like overload.
  - The filing's read runs before `_gated` takes the apply lock. `status` reads a held lock as
    `deploying` or `updating` (`busy_state`). An apply already holding it reads that way, and is refused "wait until
    serving".
  - At apply, in `bench.run`, the same `refusal` runs before any call, on a state read again with the apply's own
    session. That read is DescribeEndpoint, DescribeInferenceComponent and the window's DescribeScheduledActions,
    judged by status's own pure `state_of`, `copy_counts` and `window_end`. `status()` itself would read the apply's
    own lock as `updating`.
  - All of the filing's checks run after plain `recommend`'s own checks (gpubox.toml, the Hub, the EKS
    and gated-repo refusals). So none of them can refuse after a paid run. The skill says `--benchmark` needs what
    plain `recommend` needs.
  - Why: reuse covers every state, including a running apply. The approval can arrive up to 30 minutes after the
    filing, and a warm window can end in between.
  - Cost if wrong: per-state codes are a dict away. A `status()` that knows the lock is its own is a keyword through
    `window_doc` (about 4 lines) in place of `run`'s 6 describe lines.
- **R8. The cost bound.** Ruling: `usd_up_to = ceil_cents($/h x ((MAX_S + idle tail) + (max copies - 1) x (start
  + MAX_S + idle tail)) / 3600)`, rounded up with `receipt._up`'s float guard.
  - The idle tail is `idle_tail_for(type)["to_zero_instances_s"]`, since billing stops with the instance.
  - The start is `plan.WAKE_S` for the accelerator.
  - It is labelled `estimate`, with `cost_basis`. It counts instance time only. The basis says that SageMaker's
    per-GB data processing is not in it. It reads the ledger and `plan.json` only, so plain `recommend` and the
    plan stay free of AWS calls. It is shown at consent, on the card, and before that in plain `recommend`.
  - Why: it counts the time the load can add to a copy that would otherwise scale to zero. It also counts the
    copies target tracking can add under the load. It errs high (an always-warm copy adds nothing).
  - Cost if wrong: the formula is one line.
- **R9. Where the measured numbers go.** Ruling: they go in a top-level `benchmark` block of the `recommend`
  document, not in the deployed type's row. This deviates from the controller's guidance. The approved run writes
  them to `deployments/<id>/benchmark.json` (`bench.save`), with what it ran on. That is the plan's instance type,
  engine and copies' bounds (`bench.as_deployed`, which the plan hashed). Plain `recommend` adds that run to the block
  (`bench.last_run`). It adds `at` (when it ran), `engine`, `copies` (serving when it ran), `evidence`
  (`measured`), `basis` and `steps`. A run whose type, engine or copies' bounds aren't what is deployed now is
  dropped, not shown stale. Dropping it is the smaller of the two, since a stale label needs a key and a text
  suffix.
  - Why: rows carry no throughput or latency to replace. Their one measured-or-estimate time, `first_200_s`, is a
    cold start, which benchmarking a serving copy doesn't time. vLLM and own-image deployments have no rows at all,
    yet they benchmark the same way. `Row` and `ROW_SCHEMA` (shared with plan's `recommendation`) stay untouched.
    The run happens in the approving process, whose output the agent doesn't read (`gpubox ui` runs it in a
    thread). So the result goes to a file, one small JSON beside `receipt.json`, written as `receipt.json` is.
  - Cost if wrong: a `benchmark` field on `recommend.Row` and `ROW_SCHEMA`, plus a text suffix (about 10 lines).
    Showing a run with a `stale: true` key and a text suffix, instead of dropping it, is about 6 lines.
- **R10. The body.** Ruling: every call sends the deployed smoke request (`deployed_smoke`: the deploy's `[invoke]`
  example and headers). The plan carries that request (hashed) and the card's smoke line summarizes it. There is no
  `--file` and no `--route`. Why: under the gate the approving process sends the body, and its fresh render reads
  only what is deployed (`targets.rerender`). A `--file` body would therefore be a new untrusted input taken from
  the pending record. The deploy's smoke request is also what the deployment was smoke-tested with, on `[invoke]`'s
  route. Cost if wrong: about 15 lines. `targets.rerender` takes a benchmark plan's smoke from the record, as it
  takes `idle`'s verb. That smoke is checked with `check_headers` and `check_body`, and capped at invoke's body cap.
  The card's smoke line already shows its size and digest.
- **R11. The end-of-branch run.** Ruling: the real-AWS run at the end adds the benchmark's legs to the existing
  `test_tei_on_cpu_rate_and_overload_on_the_ic` (a TEI CPU IC on ml.c6i.xlarge), before its `down`. Then comes the
  verify sweep. The CLI files the plan. The T2 approves it the way its `stop` and `down` legs are approved: the
  `approve_plan` fixture, then `targets.get("sagemaker").apply`.
  - `bench.py`'s per-file coverage is checked from unit, local and that T2.
  - The whole-repo 95% gate waits for the milestone's full T2 run (M1c and the benchmark in parallel, product
    decisions, 2026-10-18).
  - Why: the human's "e2e at the end". That T2 already deploys the same model on the same type with the same
    helpers, and after Task 1 it already runs `bench.load` on AWS. A new T2 would add a 10-minute deploy, a `LONG`
    entry and a table row.
  - Cost if wrong: its rerun (`-k rate_and_overload`) gets about 5 minutes longer, and the two concerns share one
    findings list. A separate T2 is about 45 lines.

## Global constraints

- **SMALLEST-CHANGE MODE** (human, 2026-10-18: "Use the smallest-change rule"): each task is the smallest complete change. Grep first
  and reuse what exists. Add no options, abstractions or config nobody asked for. Deletion beats addition. Name what
  you skip in one line. Every task brief below says "make the smallest complete change".
- **No model-specific code** (human, 2026-10-13/15): nothing in `src/`, `skills/` or the product docs
  names or branches on a model or model library. Fixtures stay in `tests/`. `tests/unit/test_no_model_specific_code.py`
  enforces it.
- **Real tests, no mocks** (2026-10-11): no moto, Stubber or unittest.mock.
  - The unit tests use a real `http.server.ThreadingHTTPServer` bound to `127.0.0.1` only (never `0.0.0.0`). They
    also use plain callables, and real local state files under the `gpubox_home` fixture.
  - The offline tier has no credentials, so an AWS call stops at `no-credentials` before the network.
- **Merge on unit and local tests plus review.** `make lint` and `make test` must pass. The real-AWS T2 (Task 6)
  runs only at the end of the branch.
- **Coverage**: each file, the total lines and the total functions at 95% or more (combined tiers). `bench.py` must
  reach it from unit, local and Task 6's T2. Use `# pragma: no cover` only for unreachable lines, with a reason.
- **AWS safety:**
  - Nothing public.
  - The T2 uses the shared test account from `.env` only, and touches nothing it didn't create.
  - After the T2: tear down, run the reaper, and verify the sweep.
  - CPU instances are bounded by the ml.c6i.xlarge quota (8). The GPU cap of 2 to 4 is not used.
  - No account IDs, ARNs or profile names go into git.
  - Never write `~/.aws`.
- **Filter command output** with `rg`, `tail` or `head`. Never
  read whole logs. Read big files in slices (`sed -n`, `rg -n`). Any probe that could use a lot of memory runs under
  `ulimit -v`.
- **Scratch**: an implementer's scratch goes in
  `<repo>/.scratch/<your-name>/`, never `/tmp`, and you delete it
  when the task is done.
- **Commits**: the main session commits. Implementers don't commit, branch or create worktrees, and they edit only
  their task's files.
- **Lint**: test-file imports go at the top of the file, also when a later task adds them (ruff E402). Narrow an
  Optional before you use it (`assert x is not None`), since pyrefly checks the tests too.

## Review focus

Each line is an input this plan's tests must pin, with the task that owns the test:

1. A copy that disappears mid-run (the warm window's end): the sweep ends after that round, and nothing wakes. A
   `stop` cannot happen in between. The run holds the deployment's apply lock, so a `gpubox stop` filed or approved
   meanwhile is refused `applying`. Calls already in flight inside invoke's 5 s copy-count cache (`COPIES_TTL_S`)
   can still reach InvokeEndpoint. The window's end sets the scalable target's MaxCapacity to 0, and wake =
   "start" renders no wake alarm. Task 1 checks that `load` and `sweep` stop at the first failed round. Task 2
   checks that a window ending within `MAX_S` is refused. Task 6 checks that a stopped deployment is refused at
   filing with `DesiredCopyCount` still 0.
2. A fast endpoint: a step's call cap holds exactly, even mid-round. Task 1 (`max_calls=10` with 4 workers makes
   exactly 10 calls).
3. A slow endpoint, with one call longer than a step. The step runs one round, finishes the calls in flight,
   and stops. The steps after it get only what is left of the shared deadline. Task 1.
4. What the card shows is what runs. The plan hash binds the deployment, the type, the engine, the copies' bounds,
   the caps and the bound. So another max copies between filing and approval is another plan (`plan-changed`).
   A fresh render of the same files is the same plan. Task 2.
5. The approval runs the benchmark only through the one apply path. `gpubox approve` and `gpubox ui` both reach
   `run_claimed`. With no credentials, its apply stops at the operator role before any describe or call, and the
   plan is spent. Task 3. Its re-check of serving uses its own describes, never `status()`, which would
   read the apply's own lock as `updating`. Task 6 runs it under the session policy.
6. An `auto` deployment with a max above 1, or a deployment with no recorded rate. The bound counts the copies the
   load may add, or says `unknown`. Task 2.
7. Too few answered calls for a percentile: null and shown "n/a", never the slowest call labelled p95. Task 1
   (`summary`) and Task 3 (the text).
8. A past run of what is no longer deployed (another type, engine or copies' bounds) is never shown as this
   deployment's. Tasks 3 (`last_run`) and 4 (the document).
9. `--benchmark` reads the state before it files anything, and refuses `--profile` and a guessed deployment, as
   every gated command does. Task 4.

## File structure

| File | Change | Responsibility |
|---|---|---|
| `src/gpubox/bench.py` | create | the load loop, sweep and summary (Task 1). The cost bound, the serving refusal, `as_deployed` and the plan (Task 2). The approved run, `save` and `last_run` (Task 3) |
| `src/gpubox/consent.py` | modify | `"benchmark"` in `COMMANDS` and `check_record`'s words, `DONE_WORDS`, `bench_line` (Task 2) |
| `src/gpubox/plan.py` | modify | `"benchmark"` in `HASHED`, `build_plan`, `_cost`'s `bench_usd`, `_notes`, `recap` (Task 2) |
| `src/gpubox/targets/__init__.py`, `src/gpubox/targets/base.py` | modify | `"benchmark"` in `FROM_DEPLOYED`. `TargetPlan.benchmark` (Task 2) |
| `src/gpubox/targets/sagemaker/target.py` | modify | `SageMakerTarget.plan` (Task 2) and `apply` (Task 3) for `benchmark` |
| `src/gpubox/state.py` | modify | `benchmark_path` (Task 3) |
| `src/gpubox/events.py` | modify | the `benchmark` flow, terminal phase and phase detail (Task 3). `BENCH_STEP_SCHEMA`, `BENCH_SCHEMA` and `RECOMMEND_DOC_SCHEMA["properties"]["benchmark"]` (Task 4) |
| `src/gpubox/cli.py` | modify | `Planned.benchmark`, `_bench_lines`, `_done` (Task 3). `recommend --benchmark`, `_bench_cost_line`, `_recommend_lines` (Task 4) |
| `src/gpubox/recommend.py` | modify | the module docstring's "later work" line (Task 4) |
| `tests/engines_local.py` | modify | `inputs_per_second` calls `bench.load` (Task 1) |
| `tests/unit/test_bench.py` | create | Tasks 1 to 4 |
| `tests/unit/test_consent_records.py` | modify | `check_record`'s words for an unknown command (Task 2) |
| `tests/integration/local/test_approve.py`, `tests/integration/local/test_ui.py` | modify | the benchmark's card and its approval, on both surfaces (Task 3) |
| `tests/integration/local/test_recommend_cli.py`, `tests/integration/local/test_cli_scaffold.py` | modify | Task 4 |
| `tests/unit/test_skill.py` | modify | Task 5 |
| `skills/gpubox-deploy/SKILL.md` | modify | the Benchmark section (Task 5) |
| `docs/specs/2026-10-11-gpubox-interfaces.md`, `docs/product-decisions.md` | modify | Task 5 |
| `tests/integration/aws/test_t2_tei.py`, `docs/verification.md` | modify | Task 6 |

---

### Task 1: The load loop, lifted from the T2s, and the sweep

Brief: make the smallest complete change. Lift `tests/engines_local.inputs_per_second`'s loop into
`src/gpubox/bench.py` with a call cap and a stop rule. Add the pure sweep and summary around it with the perf
prototype's rules. Read `tests/spike/perf/load.py`'s `pct`, `summarize` and `sweep` first (R3). Then make
`engines_local` call it. This task has no AWS code and no CLI.

**Files:**
- Create: `src/gpubox/bench.py`
- Modify: `tests/engines_local.py:222-234` (`inputs_per_second`) and its imports. `ThreadPoolExecutor` at `:18` goes,
  because nothing uses it then. `timed`, `TypeVar` and `T` stay, since the T1 and T2 tests call `engines_local.timed`
- Test: `tests/unit/test_bench.py` (create)

**Interfaces:**
- Consumes: `gpubox.errors.GpuboxError` and `invoke.sagemaker.Reply` (its `ms`, for typing only in `bench.py`).
- Produces (later tasks rely on these exact names):
  - The constants `bench.OK = "ok"`, `STEPS = (1, 2, 4, 8)`, `STEP_S = 15.0`, `MAX_CALLS = 300`, `WARMUP = 20`,
    `MIN_P50 = 100`, `MIN_P95 = 200`, `CALL_MAX_S = 180` and `MAX_S = 435` (int).
  - `bench.load(call: Callable[[], T], *, workers: int, seconds: float, max_calls: int, stop: Callable[[T], bool] |
    None = None) -> tuple[list[T], float]`.
  - `bench.pct(ordered: list[int], q: int) -> int`.
  - `bench.summary(concurrency: int, results: Sequence[tuple[str, int | None]], took: float) -> dict`, with the keys
    `concurrency, calls, ok, failed, seconds, rps, p50_ms, p95_ms`.
  - `bench.sweep(call: Callable[[], tuple[str, int | None]], *, steps=STEPS, step_s=STEP_S, max_calls=MAX_CALLS) ->
    list[dict]`.
  - `bench.outcome(send: Callable[[], Reply]) -> tuple[str, int | None]`.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_bench.py`:

```python
"""gpubox.bench (recommend --benchmark): the load loop the T2s measure REF_IPS with, lifted into product code, and
the sweep around it with the perf prototype's rules (tests/spike/perf/load.py), against a real HTTP server on
loopback (no AWS, no stub). The cost bound, the serving refusal and the plan are Task 2's, below."""

import http.server
import threading
import time
from typing import ClassVar

import httpx
import pytest

from gpubox import bench
from gpubox.errors import GpuboxError
from gpubox.invoke.sagemaker import CONTROL, RUNTIME, Reply


class _Served(http.server.BaseHTTPRequestHandler):
    """Each POST waits `delay`, counts the calls in flight (the most at once is `peak`) and answers 200, or 503 from
    the `fail_from`th call on. A fresh subclass per test (the `server` fixture) holds the counters."""

    lock: ClassVar[threading.Lock]
    calls = inflight = peak = 0
    delay, fail_from = 0.02, 10**9

    def do_POST(self):
        cls = type(self)
        with cls.lock:
            cls.calls += 1
            n = cls.calls
            cls.inflight += 1
            cls.peak = max(cls.peak, cls.inflight)
        time.sleep(cls.delay)
        with cls.lock:
            cls.inflight -= 1
        self.send_response(503 if n >= cls.fail_from else 200)
        self.send_header("content-length", "0")
        self.end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002  BaseHTTPRequestHandler's own parameter name
        pass


@pytest.fixture
def server():
    handler = type("Handler", (_Served,), {"lock": threading.Lock()})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)  # loopback only (working rules)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with httpx.Client(trust_env=False, timeout=30) as c:
            url = f"http://127.0.0.1:{srv.server_address[1]}/"
            yield handler, lambda: c.post(url).status_code
    finally:
        srv.shutdown()
        srv.server_close()


def _answered(post):
    """A sweep call on the server: OK with a reply's 10 ms, or a ModelError."""
    return lambda: (bench.OK, 10) if post() == 200 else ("ModelError", None)


def test_load_keeps_its_workers_in_flight_and_stops_at_its_call_cap(server):
    """Review focus 2: rounds of 4, 4, then the 2 the cap leaves; never more in flight than workers."""
    h, post = server
    h.delay = 0.2
    results, took = bench.load(post, workers=4, seconds=30, max_calls=10)
    assert results == [200] * 10 and h.calls == 10 and 1 < h.peak <= 4
    assert 0.6 <= took < 30  # three rounds


def test_load_finishes_the_round_it_started_past_its_time(server):
    """Review focus 3: a call longer than the step: one round, finished after the deadline, then no more."""
    h, post = server
    h.delay = 0.3
    results, took = bench.load(post, workers=2, seconds=0.1, max_calls=100)
    assert len(results) == h.calls == 2 and took >= 0.3


def test_load_ends_after_the_round_with_a_stopping_call(server):
    """Review focus 1: calls 5 and 6 (round 3) answer 503, so round 3 is the last."""
    h, post = server
    h.fail_from = 5
    results, _ = bench.load(post, workers=2, seconds=30, max_calls=100, stop=lambda r: r != 200)
    assert h.calls == 6 and sorted(results) == [200] * 4 + [503] * 2


def test_a_call_that_raises_ends_load_with_its_error():
    """bench.run's warm-up is load at 1 in flight: its first failure raises, as gpubox invoke would."""

    def refused():
        raise GpuboxError("invoke", "zero-copies", "the deployment is scaled to zero copies", "run `gpubox start`")

    with pytest.raises(GpuboxError) as e:
        bench.load(refused, workers=1, seconds=30, max_calls=bench.WARMUP)
    assert e.value.code == "zero-copies"


def test_summary_counts_failures_by_code_and_reports_a_percentile_only_from_enough_calls():
    """load.pct's nearest rank and load.summarize's sample sizes: a p50 from 100 answered calls, a p95 from 200."""
    ok = [(bench.OK, ms) for ms in range(1, 201)]  # 200 answered calls of 1 to 200 ms
    failed = [("ModelError", None), ("timeout", None), ("ModelError", None)]
    assert bench.summary(4, ok + failed, 2.0) == {
        "concurrency": 4, "calls": 203, "ok": 200, "failed": {"ModelError": 2, "timeout": 1}, "seconds": 2.0,
        "rps": 100.0, "p50_ms": 100, "p95_ms": 190,
    }  # fmt: skip
    few = bench.summary(1, ok[:199], 1.0)
    assert (few["p50_ms"], few["p95_ms"]) == (100, None)  # 199 answered: no p95
    assert bench.summary(1, ok[:99], 1.0)["p50_ms"] is None  # 99: no p50 either
    none = bench.summary(1, [("zero-copies", None)], 0.1)
    assert (none["ok"], none["p50_ms"], none["p95_ms"], none["rps"]) == (0, None, None, 0.0)
    assert bench.pct([250], 95) == 250


def test_the_sweep_doubles_its_calls_in_flight_and_ends_at_its_first_failed_call(server):
    """1 then 2 make 10 calls each (calls 1-20); at 4 the first round (21-24) answers and the second (25-28) fails,
    so the sweep ends there and 8 in flight never runs."""
    h, post = server
    h.delay, h.fail_from = 0.01, 25
    steps = bench.sweep(_answered(post), step_s=30, max_calls=10)
    assert [s["concurrency"] for s in steps] == [1, 2, 4] and h.calls == 28
    assert [(s["calls"], s["ok"], s["failed"]) for s in steps] == [
        (10, 10, {}),
        (10, 10, {}),
        (8, 4, {"ModelError": 4}),
    ]
    assert all(s["rps"] > 0 and s["p50_ms"] is None for s in steps)  # under 100 answered calls each


def test_the_steps_share_one_deadline_so_a_slow_round_shortens_the_next(server):
    """Review focus 3: three steps of 0.1 s share 0.3 s. A 0.2 s call runs step 1 to 0.2 s; step 2 gets the 0.1 s
    left (one round of 2, to 0.4 s); step 4 never starts. Without the shared deadline it would (7 calls)."""
    h, post = server
    h.delay = 0.2
    steps = bench.sweep(_answered(post), steps=(1, 2, 4), step_s=0.1, max_calls=100)
    assert [s["concurrency"] for s in steps] == [1, 2] and h.calls == 3


def _raises(exc: BaseException):
    def send():
        raise exc

    return send


def test_a_calls_outcome_is_its_replys_ms_or_its_gpubox_code():
    assert bench.outcome(lambda: Reply(200, b"[]", "application/json", ms=37)) == (bench.OK, 37)
    assert bench.outcome(_raises(GpuboxError("invoke", "timeout", "c", "f"))) == ("timeout", None)
    with pytest.raises(ValueError):  # a bug is not a measurement
        bench.outcome(_raises(ValueError("a bug")))


def test_the_longest_run_is_its_starting_time_and_two_of_the_longest_call():
    """MAX_S: the warm-up and the sweep each start calls for their time, then finish the calls in flight."""
    read = CONTROL.retries["total_max_attempts"] * (CONTROL.connect_timeout + CONTROL.read_timeout)  # 3 x 15 s
    call = 2 * read + RUNTIME.connect_timeout + RUNTIME.read_timeout  # ready's read, InvokeEndpoint, recount's read
    assert call <= bench.CALL_MAX_S <= call + 10  # with retry backoff's few seconds
    longest = (len(bench.STEPS) + 1) * bench.STEP_S + 2 * bench.CALL_MAX_S
    assert longest == bench.MAX_S == 435
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --group dev pytest tests/unit/test_bench.py -q 2>&1 | tail -5`
Expected: collection error, `ImportError: cannot import name 'bench' from 'gpubox'`.

- [ ] **Step 3: Write `src/gpubox/bench.py`**

```python
"""`gpubox recommend --benchmark` (product-decisions, "AWS Inference Recommender as an opt-in benchmark"; plan
2026-10-19-recommend-benchmark): gpubox's own client-side load against the user's deployment as deployed. The load
is the closed-loop method the T2s measure engine_env.REF_IPS with (tests/engines_local.inputs_per_second runs
`load`): `workers` calls in flight, round after round, each round waiting for its slowest call. The statistics are
the perf spikes' prototype's (tests/spike/perf/load.py: pct, summarize's sample sizes, sweep's warm-up)."""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, TypeVar

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from gpubox.invoke.sagemaker import Reply

T = TypeVar("T")
OK = "ok"  # a call's outcome when it answered; otherwise its gpubox error code (outcome)
STEPS = (1, 2, 4, 8)  # the sweep's calls in flight, doubling (perf design 6.2)
STEP_S = 15.0  # how long each step, and the warm-up, starts calls; the steps share len(STEPS) x STEP_S (sweep)
MAX_CALLS = 300  # the most calls one step makes
WARMUP = 20  # calls one at a time before the sweep, not counted (perf design 6.2), for at most STEP_S
MIN_P50, MIN_P95 = 100, 200  # the answered calls a step's p50 and p95 need (perf design 6.2; load.py's)
# One call's worst case: ready's copy-count read and, after a no-capacity answer, recount's (invoke.sagemaker.CONTROL:
# 3 tries of 5 + 10 s), InvokeEndpoint (RUNTIME: 10 + 70 s), and retry backoff's few seconds
CALL_MAX_S = 180
# The longest a benchmark runs: the warm-up and the sweep each start calls for their time, then finish those in flight
MAX_S = int((len(STEPS) + 1) * STEP_S + 2 * CALL_MAX_S)


def load(
    call: Callable[[], T],
    *,
    workers: int,
    seconds: float,
    max_calls: int,
    stop: Callable[[T], bool] | None = None,
) -> tuple[list[T], float]:
    """`workers` calls in flight, round after round, until `seconds` have passed or `max_calls` calls were made (the
    last round is cut to the cap; a round that started finishes): each call's result, and the time it all took. A
    round with a result `stop` takes is the last; a call that raises ends it with that error."""
    out: list[T] = []
    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        while time.monotonic() - start < seconds and len(out) < max_calls:
            batch = list(pool.map(lambda _: call(), range(min(workers, max_calls - len(out)))))
            out.extend(batch)
            if stop is not None and any(stop(r) for r in batch):
                break
    return out, time.monotonic() - start


def pct(ordered: list[int], q: int) -> int:
    """load.pct's nearest rank of a sorted, non-empty list, with an integer rank (no float ceil)."""
    return ordered[-(-q * len(ordered) // 100) - 1]


def summary(concurrency: int, results: Sequence[tuple[str, int | None]], took: float) -> dict:
    """One step: the calls, the answered ones' rate and p50/p95 (each only from enough answered calls, else None),
    and the failed ones by gpubox code."""
    ms = sorted(m for code, m in results if code == OK and m is not None)
    return {
        "concurrency": concurrency,
        "calls": len(results),
        "ok": len(ms),
        "failed": dict(Counter(code for code, _ in results if code != OK)),
        "seconds": round(took, 1),
        "rps": round(len(ms) / took, 2) if took > 0 else 0.0,
        "p50_ms": pct(ms, 50) if len(ms) >= MIN_P50 else None,
        "p95_ms": pct(ms, 95) if len(ms) >= MIN_P95 else None,
    }


def sweep(
    call: Callable[[], tuple[str, int | None]],
    *,
    steps: tuple[int, ...] = STEPS,
    step_s: float = STEP_S,
    max_calls: int = MAX_CALLS,
) -> list[dict]:
    """The closed-loop sweep: each step's calls in flight in turn, for `step_s` each, all inside one deadline (so a
    slow round shortens the steps after it, and MAX_S holds). It ends after the first round with a failed call: that
    step is past what the deployment serves without errors, and a zero-copies answer must end it at once (it never
    wakes). `call` returns outcome's pair."""
    end = time.monotonic() + len(steps) * step_s
    out: list[dict] = []
    for c in steps:
        left = min(step_s, end - time.monotonic())
        if left <= 0:
            break
        results, took = load(call, workers=c, seconds=left, max_calls=max_calls, stop=lambda r: r[0] != OK)
        out.append(summary(c, results, took))
        if out[-1]["failed"]:
            break
    return out


def outcome(send: Callable[[], Reply]) -> tuple[str, int | None]:
    """One call for the sweep: OK and the reply's ms (InvokeEndpoint and its read, as gpubox invoke reports it, not
    ready's copy-count read), else its gpubox error's code. invoke_with turns every botocore failure into one (call,
    ready); anything else is a bug and raises."""
    try:
        return OK, send().ms
    except GpuboxError as e:
        return e.code, None
```

- [ ] **Step 4: Make `tests/engines_local.py` call it.** Replace `inputs_per_second` (`:222-234`) with the lines
below. Add `import sys` and `from gpubox.bench import load` (in the `gpubox` import block). Drop
`from concurrent.futures import ThreadPoolExecutor` and keep `timed`, `TypeVar` and `T`. Ruff names anything left
unused.

```python
def inputs_per_second(call: Callable[[], int], inputs: int, *, seconds: float, workers: int) -> tuple[float, list[int]]:
    """Inputs per second with `workers` calls of `inputs` inputs each in flight, for about `seconds`, and the statuses
    of the calls that failed. `call` returns its HTTP status; only a 200 counts its inputs, and a failed call's time
    still counts, so a caller checks the failures before it uses the rate (Task 13 review M4). The loop is gpubox's
    own (bench.load, which recommend --benchmark runs)."""
    results, took = load(call, workers=workers, seconds=seconds, max_calls=sys.maxsize)
    return sum(inputs for s in results if s == 200) / took, [s for s in results if s != 200]
```

- [ ] **Step 5: Run the tests and the gate**

Run: `uv run --group dev pytest tests/unit/test_bench.py -q 2>&1 | tail -5`
Expected: 9 passed.
Run: `make lint 2>&1 | tail -8` and then `make test 2>&1 | rg -n "passed|failed|error" | tail -8`
Expected: lint clean, and no failures.
Optional, $0: `uv run --group dev --group models pytest -m container
tests/integration/containers/test_t1_tei_container.py -k a_first_rate -q 2>&1 | tail -5`. It needs Docker and the
pinned TEI CPU image, and it skips without them. It makes one read-only ECR token call with the RO profile.
Expected: 1 passed, which shows the lifted loop still gives the T1 rate.

- [ ] **Step 6: Hand back.** List the files you changed and delete your scratch folder. The main session commits
(`feat(bench): the T2 rate loop, lifted, and the closed-loop sweep`).

---

### Task 2: The cost bound, the serving refusal and the `benchmark` plan

Brief: make the smallest complete change. Add `bench.usd_up_to` and `bench.cost_of` (local files, no AWS
call), `bench.refusal` (pure), `bench.as_deployed` and `bench.plan_benchmark` (local files, no AWS call). Make
`benchmark` a sixth gated command the way `idle` was added. That means `consent.COMMANDS`, `targets.FROM_DEPLOYED`, a
`SageMakerTarget.plan` branch, a hashed `benchmark` block on the plan, and one card note. This task has no AWS
code. The plan is made from the ledger and `plan.json`, as a stop's is (R1, R8). Read `consent.py`, `plan.py` and
`target.py` in slices (`rg -n`, `sed -n`).

**Files:**
- Modify: `src/gpubox/bench.py` (append)
- Modify: `src/gpubox/consent.py` (`COMMANDS` `:62`, `check_record`'s words `:210`, `DONE_WORDS` `:840`,
  and `bench_line` right after `idle_line`)
- Modify: `src/gpubox/plan.py` (`HASHED` `:32-51`, `build_plan` `:151-182`, `_cost` `:338-366`, `_notes`
  `:376-383`, `recap` `:661-668`)
- Modify: `src/gpubox/targets/__init__.py` (`FROM_DEPLOYED` `:18-23`), `src/gpubox/targets/base.py` (`TargetPlan`
  `:33-55`), `src/gpubox/targets/sagemaker/target.py` (`SageMakerTarget.plan` `:2069-2088`)
- Modify: `tests/unit/test_consent_records.py:339` (the unknown command's words)
- Test: `tests/unit/test_bench.py` (append, with the new imports at its top)

**Interfaces:**
- Consumes (Task 1): `bench.MAX_S`, `STEPS`, `STEP_S`, `MAX_CALLS` and `WARMUP`. Existing code: `config.load_user`
  and `events.parse_ts`. From state: `state.ledger_path`, `get_deployment`, `plan_path`, `last_plan`, `last_deploy`
  and `atomic_write_json`. From the ledger, the plan and the allowlist: `ledger.Ledger`, `plan.WAKE_S` and
  `allowlist.load()[t].gpu`. From the target: `target._ledger_state`, `deployed_facts`, `deployed_bounds`,
  `deployed_smoke`, `deployed_contract` and `idle_tail_for`. From targets: `targets.make_plan`, `rerender` and
  `config_for`. From consent: `consent.write_pending`, `check_record`, `pending_path` and `card_lines`. Also
  status's document (the keys `deployment`, `state`, `warm_until` and `fix` (failed only)).
- Produces:
  - `bench.usd_up_to(usd: float, max_copies: int, tail_s: int, start_s: int) -> float`.
  - `bench.cost_of(dep: str) -> dict | None`, with the keys `instance_type, max_s, usd_up_to, cost_evidence,
    cost_basis`. It is None only when nothing is deployed (no ledger header, or `down` took it).
  - `bench.refusal(seen: dict, now: datetime) -> GpuboxError | None`, plus the constants `bench.WAIT_FIX`,
    `WINDOW_FIX` and `FIXES`.
  - `bench.as_deployed(dep: str) -> dict`, with the keys `instance_type, engine, copies` (`copies`: `[min, max]`).
  - `bench.plan_benchmark(ctx: PlanContext, *, st: LedgerState) -> TargetPlan`. Its plan (through
    `targets.make_plan("benchmark", ...)`) has `requests == []` and a `benchmark` block: `cost_of`'s keys,
    `as_deployed`'s, and `warmup, steps, step_s, max_calls`.
  - `"benchmark"` in `consent.COMMANDS`, `targets.FROM_DEPLOYED` and `plan.HASHED`. Then
    `TargetPlan.benchmark: dict | None = None`, `consent.bench_line(doc: dict) -> str | None` and
    `consent.DONE_WORDS["benchmark"]`. Then `_cost`'s `bench_usd` key, which `recap` shows.

- [ ] **Step 1: Write the failing tests.** Add these imports at the top of `tests/unit/test_bench.py`, with the
others, then append the tests:

```python
from datetime import datetime, timedelta, timezone

from gpubox import consent, state, targets
from gpubox.config import load_user
from gpubox.events import now_ts
from gpubox.ledger import Ledger
from gpubox.plan import HASHED, plan_hash
from tests.helpers import DEP, deployed
```

```python
NOW = datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc)


def test_the_bound_counts_the_idle_tail_and_each_copy_the_load_may_add():
    """R8: $0.204/h (ml.c6i.xlarge) x (435 s + 1644 s) = $0.1178, rounded up to the cent; with max 3 copies, two
    more each with their 364 s start; ml.p4d.24xlarge's GPU tail (1523 s)."""
    assert bench.usd_up_to(0.204, 1, 1644, 364) == 0.12
    assert bench.usd_up_to(0.204, 3, 1644, 364) == 0.40
    assert bench.usd_up_to(25.2513, 1, 1523, 882) == 13.74


def test_cost_of_reads_what_is_deployed_from_this_machine_only(gpubox_home):
    """No AWS call (the offline tier has no credentials): the ledger, plan.json and the index. Review focus 6."""
    assert bench.cost_of(DEP) is None  # nothing deployed
    deployed(DEP)  # tests.helpers: ml.c6i.xlarge at $0.204/h, 0..1 copies
    assert bench.cost_of(DEP) == {
        "instance_type": "ml.c6i.xlarge", "max_s": 435, "usd_up_to": 0.12, "cost_evidence": "estimate",
        "cost_basis": "$0.204/h x (at most 435 s of load + the 1644 s idle tail its calls restart); instance time "
        "only, not SageMaker's per-GB data processing",
    }  # fmt: skip
    Ledger(state.ledger_path(DEP)).append("setting", key="max_copies", value=3)  # an auto deployment, max 3
    auto = bench.cost_of(DEP)
    assert auto is not None and auto["usd_up_to"] == 0.40
    assert "plus 2 more copies target tracking may add" in auto["cost_basis"]
    state.atomic_write_json(state.plan_path(DEP), {**(state.last_plan(DEP) or {}), "price_per_hour": "unknown"})
    unknown = bench.cost_of(DEP)
    assert unknown is not None and (unknown["usd_up_to"], unknown["cost_evidence"]) == (None, "unknown")
    state.update_deployment(DEP, state="deleted")  # gpubox down took it
    assert bench.cost_of(DEP) is None


@pytest.mark.parametrize(
    ("seen", "fix"),
    [
        ({"state": "scaled-to-zero"}, "a benchmark never wakes it: run gpubox start"),
        ({"state": "waking"}, bench.WAIT_FIX),
        ({"state": "deploying"}, bench.WAIT_FIX),  # an apply holds the lock (status.busy_state)
        ({"state": "updating"}, bench.WAIT_FIX),
        ({"state": "not-deployed"}, "deploy it (gpubox deploy)"),
        ({"state": "down-incomplete"}, "gpubox down"),
        ({"state": "failed", "fix": "gpubox logs shows why; run gpubox down, then gpubox deploy"}, "gpubox logs"),
    ],
)
def test_a_deployment_that_isnt_serving_is_refused_with_its_fix(seen, fix):
    e = bench.refusal({"deployment": DEP, **seen}, NOW)
    assert e is not None and (e.cls, e.code, e.exit_code) == ("preflight", "not-serving", 10)
    assert seen["state"] in e.cause and "never wakes" in e.cause and fix in e.fix


def test_a_serving_deployment_is_measured_unless_its_window_ends_inside_the_run():
    """Review focus 1: the warm window's end takes the copy whatever the traffic (MinCapacity and MaxCapacity 0)."""
    serving = {"deployment": DEP, "state": "serving"}
    assert bench.refusal({**serving, "warm_until": None}, NOW) is None  # no window (wake = "traffic", idle off)
    assert bench.refusal({**serving, "warm_until": now_ts(NOW + timedelta(seconds=bench.MAX_S + 60))}, NOW) is None
    e = bench.refusal({**serving, "warm_until": now_ts(NOW + timedelta(seconds=bench.MAX_S - 60))}, NOW)
    assert e is not None and (e.code, e.fix) == ("not-serving", bench.WINDOW_FIX) and "warm window" in e.cause


def _plan(home) -> dict:
    """A benchmark plan of what tests.helpers.deployed left, made as the CLI's gate makes it (targets.make_plan from
    what is deployed, no AWS call), with the [aws] config load_user reads."""
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\nstack = "gpubox"\n')
    return targets.make_plan("benchmark", targets.config_for("benchmark", DEP), load_user(), region="us-east-1")


def test_a_benchmark_plan_changes_nothing_and_its_hash_binds_what_its_card_shows(gpubox_home):
    """R1, review focus 4: no request; the hashed block holds what it runs on, the caps and the bound. A fresh render
    of the same files is the same plan (targets.rerender, as gpubox approve, gpubox ui and _approved render it), a
    sixth gated command's record passes check_record, and another max copies is another plan (plan-changed)."""
    deployed(DEP)
    doc = _plan(gpubox_home)
    assert (doc["command"], doc["requests"], doc["resources"]) == ("benchmark", [], [])
    caps = {"warmup": 20, "steps": [1, 2, 4, 8], "step_s": 15.0, "max_calls": 300}
    assert doc["benchmark"] == {**bench.cost_of(DEP), "engine": "ray", "copies": [0, 1], **caps}  # no contract: ray
    assert "benchmark" in HASHED
    assert plan_hash({**doc, "benchmark": {**doc["benchmark"], "max_calls": 301}}) != doc["plan_hash"]
    rec = consent.write_pending(doc)
    assert consent.check_record(consent.pending_path(DEP, doc["plan_hash"]), rec) is None
    assert targets.rerender(rec)["plan_hash"] == doc["plan_hash"]
    Ledger(state.ledger_path(DEP)).append("setting", key="max_copies", value=3)
    assert _plan(gpubox_home)["plan_hash"] != doc["plan_hash"]


def test_a_benchmarks_card_shows_what_it_runs_on_its_caps_and_its_bound(gpubox_home):
    """The card both approving surfaces print (consent.card_lines, plan.card): the benchmark note, the idle tail
    counted from the benchmark's end, the smoke request every call sends, no wake line, and the bound again in the
    recap right above the prompt."""
    deployed(DEP)
    doc = _plan(gpubox_home)
    lines, recap = consent.card_lines(doc, state.last_plan(DEP), state.last_deploy(DEP))
    note = consent.bench_line(doc)
    assert note is not None and any(note in x for x in lines), lines
    assert note.startswith(
        "benchmark: ray on ml.c6i.xlarge as deployed (0..1 copies), only while it serves; up to 20 warm-up calls, "
        "then 1, 2, 4, 8 calls in flight, 15 s or 300 calls each, at most 435 s of load; it creates, changes and "
        "deletes no AWS resource and never wakes a copy; it can cost up to about $0.12 [estimate: $0.204/h x"
    )
    text = "\n".join(lines)
    assert f"gpubox benchmark {DEP}" in text and "after the benchmark is done" in text
    assert "smoke request:" in text and "wake:" not in text
    want = f"ml.c6i.xlarge at $0.204/h, up to about $0.12 (estimate); 0 deletes; plan {doc['plan_hash'][:12]}"
    assert recap.endswith(want), recap
    assert consent.bench_line({**doc, "command": "stop"}) is None
```

In `tests/unit/test_consent_records.py:339`, "its command isn't deploy, stop, start, idle or down" becomes "its
command isn't deploy, stop, start, idle, down or benchmark".

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --group dev pytest tests/unit/test_bench.py tests/unit/test_consent_records.py -q 2>&1 | tail -8`
Expected: `AttributeError: module 'gpubox.bench' has no attribute 'usd_up_to'` (and the others), the plan tests'
errors (nothing plans a `benchmark` from what is deployed yet), and the records test's words.

- [ ] **Step 3: Append to `src/gpubox/bench.py`.** Add `import math`
and `from datetime import datetime, timedelta, timezone` to its imports. Add `from gpubox.events import parse_ts`
and `from gpubox.targets.base import TargetPlan` beside `GpuboxError`. In its `TYPE_CHECKING` block, add
`from gpubox.ledger import LedgerState` and `from gpubox.targets.base import PlanContext`.

```python
WAIT_FIX = "wait until gpubox status says serving, then benchmark again"
WINDOW_FIX = "run gpubox start for a fresh warm window (it files a plan for approval), then benchmark"
FIXES = {  # not-serving's fix for a state status reports without a fix of its own (status gives `failed` its own)
    "scaled-to-zero": "a benchmark never wakes it: run gpubox start (it files a plan for approval), then benchmark",
    "not-deployed": "deploy it (gpubox deploy), then benchmark",
    "down-incomplete": "finish the teardown with gpubox down; there is nothing to benchmark",
}


def usd_up_to(usd: float, max_copies: int, tail_s: int, start_s: int) -> float:
    """The most a benchmark adds to the bill, in dollars rounded up to the cent (an estimate from measured times, R8):
    the copy it finds serving, for MAX_S plus the idle tail its calls restart (`tail_s`, to zero instances: billing
    stops with the instance), and each copy target tracking may add under the load (`max_copies` - 1), for its start
    (`start_s`) too. It errs high: an always-warm copy adds nothing."""
    run = MAX_S + tail_s
    # $ x s / 3600, in cents; the inner round drops float noise, so a bound stays a bound (receipt._up)
    return math.ceil(round(usd * (run + (max_copies - 1) * (start_s + run)) / 36, 6)) / 100


def cost_of(dep: str) -> dict | None:
    """What a benchmark can cost for what is deployed. No AWS call: the ledger (max copies), plan.json's carried
    fields (the type and its rate) and the measured idle tail and start. None when nothing is deployed (no ledger,
    or `down` took it: what targets.config_for("invoke") refuses)."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.plan import WAKE_S
    from gpubox.targets.sagemaker import allowlist
    from gpubox.targets.sagemaker.target import deployed_bounds, deployed_facts, idle_tail_for

    st, facts = Ledger(state.ledger_path(dep)).replay(), deployed_facts(dep)
    if st.header is None or (state.get_deployment(dep) or {}).get("state") == "deleted":
        return None
    itype = facts.get("instance_type") or "unknown"  # a plan.json without it: idle_tail_for says unknown too
    price, tail = facts.get("price_per_hour"), idle_tail_for(itype)
    usd = price.get("usd") if isinstance(price, dict) else None
    out = {"instance_type": itype, "max_s": MAX_S}
    if not isinstance(usd, (int, float)) or not isinstance(tail, dict):
        return {**out, "usd_up_to": None, "cost_evidence": "unknown",
                "cost_basis": f"no recorded rate or idle tail for {itype}"}  # fmt: skip
    copies, idle = max(1, deployed_bounds(st)[1]), tail["to_zero_instances_s"]
    start = WAKE_S["cpu" if allowlist.load()[itype].gpu is None else "gpu"]
    more = (
        f", plus {copies - 1} more {'copy' if copies == 2 else 'copies'} target tracking may add under the load, "
        f"each with its ~{start} s start"
        if copies > 1
        else ""
    )
    return {
        **out,
        "usd_up_to": usd_up_to(float(usd), copies, idle, start),
        "cost_evidence": "estimate",
        "cost_basis": f"${usd}/h x (at most {MAX_S} s of load + the {idle} s idle tail its calls restart){more}; "
        "instance time only, not SageMaker's per-GB data processing",
    }


def refusal(seen: dict, now: datetime) -> GpuboxError | None:
    """Why a benchmark doesn't run on the state read (pure; `seen`: status's document at filing, bench.run's own read
    at apply), or None: gpubox measures a copy that is serving, never one scaled to zero, waking, being deployed or
    changing (R7), nor one whose warm window ends inside the run (its end takes the copy whatever the traffic: the
    run would end in zero-copies)."""
    dep, st, until = seen["deployment"], seen["state"], seen.get("warm_until")
    if st == "serving" and until and parse_ts(until) < now + timedelta(seconds=MAX_S):
        return GpuboxError(
            "preflight",
            "not-serving",
            f"{dep}'s warm window ends at {until}, inside the {MAX_S} s a benchmark can take, and its end takes the copy",
            WINDOW_FIX,
        )
    if st == "serving":
        return None
    return GpuboxError(
        "preflight",
        "not-serving",
        f"{dep} is {st}, not serving: a benchmark measures a deployment while it serves and never wakes one",
        FIXES.get(st) or seen.get("fix") or WAIT_FIX,  # FIXES first: scaled to zero always says gpubox start
    )


def as_deployed(dep: str) -> dict:
    """What a benchmark runs on, from this machine's files only: the instance type and the copies' bounds as deployed
    (plan.json's carried fields, the ledger's settings) and the deployed contract's engine, as gpubox invoke reads it.
    The plan hashes it and its card shows it (plan_benchmark); a past run of anything else isn't shown (last_run)."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.target import deployed_bounds, deployed_contract, deployed_facts

    return {
        "instance_type": deployed_facts(dep).get("instance_type") or "unknown",
        "engine": deployed_contract(dep).engine,
        "copies": list(deployed_bounds(Ledger(state.ledger_path(dep)).replay())),
    }


def plan_benchmark(ctx: PlanContext, *, st: LedgerState) -> TargetPlan:
    """A benchmark's plan (SageMakerTarget.plan), from the ledger and plan.json alone, like a stop's: no AWS call. It
    has no request: it creates, changes and deletes no AWS resource. Its hashed `benchmark` block is what the card
    shows (consent.bench_line): what it runs on (as_deployed), its caps, and the most it can cost (cost_of). Every
    call sends the deployed smoke request, which the plan carries (hashed) and the card's smoke line sums up (R10).
    `st`: the ledger (target._ledger_state, which refuses not-deployed without one)."""
    from gpubox.targets.sagemaker.target import deployed_facts, deployed_smoke, idle_tail_for

    dep = ctx.app.deployment
    cost = cost_of(dep)
    if cost is None:  # gpubox down took it
        raise GpuboxError(
            "preflight", "not-deployed", f"{dep} was taken down (gpubox down)", "deploy it again (gpubox deploy)"
        )
    assert st.header is not None  # _ledger_state refused a ledger without one
    facts = deployed_facts(dep)
    caps = {"warmup": WARMUP, "steps": list(STEPS), "step_s": STEP_S, "max_calls": MAX_CALLS}
    return TargetPlan(
        target_fields={"account": st.header["account"], "region": st.header["region"]},
        requests=[],
        instance_type=facts.get("instance_type"),
        price_per_hour=facts.get("price_per_hour", "unknown"),
        idle_tail=idle_tail_for(facts.get("instance_type")),
        smoke=deployed_smoke(dep),
        contract=facts.get("contract"),
        benchmark={**cost, **as_deployed(dep), **caps},
    )
```

- [ ] **Step 4: Wire it as a gated command.**

`src/gpubox/consent.py`:
- `COMMANDS = ("deploy", "stop", "start", "idle", "down", "benchmark")`, its comment unchanged.
- In `check_record`, "its command isn't deploy, stop, start, idle or down" becomes "its command isn't deploy, stop,
  start, idle, down or benchmark".
- `DONE_WORDS` gains `"benchmark": "the benchmark",`.
- Right after `idle_line`, add:

```python
def bench_line(doc: dict) -> str | None:
    """A benchmark plan's note (plan._notes, first): what it runs on, its caps and the most it can cost, from the
    plan's hashed `benchmark` block (bench.plan_benchmark), and that it changes no AWS resource. None for any other
    plan. Every value is escaped (_s)."""
    b = doc.get("benchmark")
    if doc.get("command") != "benchmark" or not isinstance(b, dict):
        return None
    lo, hi = b["copies"]
    usd = f"up to about ${_s(b['usd_up_to'])}" if b["usd_up_to"] is not None else "an unknown amount"
    return (
        f"benchmark: {_s(b['engine'])} on {_s(b['instance_type'])} as deployed ({_s(lo)}..{_s(hi)} copies), only "
        f"while it serves; up to {_s(b['warmup'])} warm-up calls, then {', '.join(_s(c) for c in b['steps'])} calls "
        f"in flight, {_s(format(b['step_s'], 'g'))} s or {_s(b['max_calls'])} calls each, at most {_s(b['max_s'])} "
        "s of load; it creates, changes and deletes no AWS resource and never wakes a copy; it can cost "
        f"{usd} [{_s(b['cost_evidence'])}: {_s(b['cost_basis'])}]"
    )
```

`src/gpubox/plan.py`:
- `HASHED` gains `"benchmark",  # recommend --benchmark: what it runs on, its caps and its bound (bench.plan_benchmark)`
  after `"quality_risk"`.
- `build_plan`'s document gains `**({"benchmark": dict(tp.benchmark)} if tp.benchmark else {}),` after its
  `quality_risk` line.
- `_cost`'s dict gains
  `"bench_usd": (p.get("benchmark") or {}).get("usd_up_to") if p.get("command") == "benchmark" else None,` after
  `"bedrock"`.
- In `_notes`, `consent.bench_line(p),` goes first in `lines`, and `always`'s set becomes
  `{"deploy", "start", "idle", "benchmark"}` (an always-warm copy has no idle tail to restart).
- In `recap`, before its `else`, add:

```python
    elif c["bench_usd"] is not None:
        spend = f", up to about ${c['bench_usd']} (estimate)"
```

`src/gpubox/targets/__init__.py`: `FROM_DEPLOYED` gains `"benchmark",` after `"idle",` (it plans what is deployed,
never gpubox.toml). `src/gpubox/targets/base.py`: `TargetPlan` gains, after `deps`:

```python
    # recommend --benchmark (bench.plan_benchmark): what it runs on, its caps and its bound; hashed, the card shows it
    benchmark: dict | None = None
```

`src/gpubox/targets/sagemaker/target.py`, in `SageMakerTarget.plan`, before `raise _no_plan(ctx.command)`:

```python
        if ctx.command == "benchmark":
            from gpubox import bench

            return bench.plan_benchmark(ctx, st=_ledger_state(ctx.app.deployment))  # not-deployed with no ledger
```

- [ ] **Step 5: Run the tests and the gate**

Run: `uv run --group dev pytest tests/unit/test_bench.py tests/unit/test_consent_records.py tests/unit/test_consent_view.py tests/unit/test_plan_binding.py -q 2>&1 | tail -5`
Expected: all pass.
Run: `make lint 2>&1 | tail -8` and then `make test 2>&1 | rg -n "passed|failed|error" | tail -8`
Expected: lint clean, and no failures.

- [ ] **Step 6: Hand back** (the main session commits `feat(bench): the cost bound, the serving refusal and the
gated benchmark plan`).

---

### Task 3: The approved run: `bench.run`, its file and its lines

Brief: make the smallest complete change. The approving process runs a `benchmark` plan as its apply, on the
one apply path (`consent.run_claimed`, `SageMakerTarget.apply`). There, `bench.run` checks serving again with the
apply's session. It runs Task 1's warm-up and sweep through `invoke_with`, and it saves the run to
`benchmark.json`. Add the `benchmark` flow and terminal phase, `gpubox approve --command benchmark`, and the lines
`gpubox approve` prints after the run. Touch no invoke code and no `ui/` code, because the page and its apply thread
already take any gated command.

**Files:**
- Modify: `src/gpubox/bench.py` (append, with `import json` at its top)
- Modify: `src/gpubox/state.py` (`benchmark_path` after `receipt_path`, `:80-81`)
- Modify: `src/gpubox/events.py` (`FLOWS` `:121-126`, `TERMINAL_PHASE` `:128-135`, `DETAIL_SCHEMAS`' phase list `:226`)
- Modify: `src/gpubox/targets/sagemaker/target.py` (`SageMakerTarget.apply` `:2120-2140`)
- Modify: `src/gpubox/cli.py` (`Planned` `:1855-1862`, `_done` `:1226-1291`, and `_bench_lines` right above
  `_recommend_lines`)
- Test: `tests/unit/test_bench.py` (append, with the new imports at its top). Also
  `tests/integration/local/test_approve.py` (one test, and `_pending_stop` gains a `command` keyword). Also
  `tests/integration/local/test_ui.py` (one test, with its imports inside it, as that file's tests that plan for
  real do)

**Interfaces:**
- Consumes (Tasks 1 and 2): `bench.load`, `sweep`, `outcome`, `refusal`, `as_deployed`, `STEPS`, `STEP_S`,
  `MAX_CALLS`, `WARMUP`, `MIN_P50` and `MIN_P95`. Also a `benchmark` plan's `deployment`, `region`, `smoke` and
  `benchmark` block. Existing code: `targets/sagemaker/phases.Phases.run`, `render.names` and `resources.describe`.
  From status: `status.state_of` and `window_end`. From invoke: `invoke.sagemaker.copy_counts`, `Clients.of`,
  `Endpoint` and `invoke_with`. From events: `events.now_ts`, `Emitter`, `read_events` and `until_terminal`. Also
  `state.atomic_write_json`. The test helpers `_approve_on_pty`, `_flat`, `YES`, `client`, `post` and `APPLIES`.
- Produces:
  - `bench.MEASURED = ("at", "engine", "copies", "evidence", "basis", "steps")`: what plain `recommend` shows of
    the last run.
  - `bench.run(plan: dict, emit, *, aws) -> dict`, the apply's result: `{deployment, command: "benchmark",
    instance_type, at, engine, copies, evidence: "measured", basis, steps}` (`copies`: serving when it ran).
  - `bench.save(dep: str, on: dict, measured: dict) -> None` and `bench.last_run(dep: str) -> dict | None` (the
    `MEASURED` keys, or None).
  - `state.benchmark_path(dep) -> Path` (`deployments/<id>/benchmark.json`).
  - `events.FLOWS["benchmark"] == ["plan", "consent", "benchmark"]`, `TERMINAL_PHASE["benchmark"] == "benchmark"`,
    and the `benchmark` phase's detail is `PHASE_DETAIL` (it holds `copies`).
  - `Planned.benchmark` (`gpubox approve --command benchmark`), `cli._bench_lines(b: dict) -> list[str]`,
    and `_done` printing them.

- [ ] **Step 1: Write the failing tests.** Add `from gpubox.cli import _bench_lines`
and `from gpubox.events import Emitter, read_events, until_terminal` at the top of `tests/unit/test_bench.py`.
Then append:

```python
STEP = {"concurrency": 1, "calls": 3, "ok": 2, "failed": {"ModelError": 1}, "seconds": 15.0, "rps": 0.13,
        "p50_ms": None, "p95_ms": None}  # fmt: skip
RUN = {"at": "2026-10-19T12:00:00.000Z", "engine": "ray", "copies": 1, "evidence": "measured", "basis": "b",
       "steps": [STEP]}  # fmt: skip


def test_the_last_run_is_shown_only_while_what_it_ran_on_is_deployed(gpubox_home):
    """R9, review focus 8: benchmark.json holds what the run ran on (save, as bench.run writes it); last_run drops a
    run of another type, engine or copies' bounds (not shown stale) and a file it can't read."""
    deployed(DEP)
    assert bench.last_run(DEP) is None  # no run yet
    bench.save(DEP, bench.as_deployed(DEP), RUN)
    assert bench.last_run(DEP) == RUN and tuple(RUN) == bench.MEASURED
    Ledger(state.ledger_path(DEP)).append("setting", key="max_copies", value=3)  # an idle verb or a redeploy since
    assert bench.last_run(DEP) is None
    state.benchmark_path(DEP).write_text("{not json")
    assert bench.last_run(DEP) is None


def test_a_follow_ends_at_the_benchmark_phase(gpubox_home):
    """gpubox events --follow (until_terminal) ends when the approved run's phase ends; its detail passes the phase
    schema (the emitter validates every event it writes)."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "benchmark"})
    em.emit("benchmark", "started", {})
    em.emit("benchmark", "succeeded", {"copies": 1})
    check = until_terminal()
    assert [check(e) for e in read_events(state.events_path(DEP))] == [False, False, True]


def test_a_runs_lines_label_every_measured_number():
    """Review focus 7: a percentile from too few answered calls is n/a. gpubox approve prints these lines after the
    run (cli._done), and plain recommend under its bound (Task 4)."""
    step = {"concurrency": 1, "calls": 300, "ok": 300, "failed": {}, "seconds": 15.1, "rps": 19.87, "p50_ms": 48,
            "p95_ms": 61}  # fmt: skip
    worse = {**step, "concurrency": 2, "calls": 150, "ok": 148, "failed": {"ModelError": 2}, "rps": 9.8,
             "p95_ms": None}  # fmt: skip
    none = {**step, "concurrency": 4, "calls": 40, "ok": 0, "failed": {"timeout": 40}, "rps": 0.0, "p50_ms": None,
            "p95_ms": None}  # fmt: skip
    b = {**RUN, "instance_type": "ml.c6i.xlarge", "engine": "tei", "basis": "closed loop",
         "steps": [step, worse, none]}  # fmt: skip
    assert _bench_lines(b) == [
        "measured on ml.c6i.xlarge as deployed (tei, 1 copy) at 2026-10-19T12:00:00.000Z [measured: closed loop]:",
        "  concurrency 1: 19.87 req/s, p50 48 ms, p95 61 ms (300 of 300 calls answered in 15.1 s)",
        "  concurrency 2: 9.8 req/s, p50 48 ms, p95 n/a (148 of 150 calls answered in 15.1 s; failed: ModelError x2)",
        "  concurrency 4: 0.0 req/s, no call answered (0 of 40 calls answered in 15.1 s; failed: timeout x40)",
    ]
```

In `tests/integration/local/test_approve.py`, `_pending_stop(dep, home)` becomes
`_pending_stop(dep, home, command="stop")`. Its `targets.make_plan("stop", config_for("stop", dep), ...)` plans
`command` instead. Its docstring says "A stop plan (or `command`'s)". Append:

```python
def test_a_benchmarks_card_shows_its_bound_and_yes_runs_it_on_the_one_apply_path(gpubox_home):
    """The benchmark plan's R1 and review focus 5: gpubox approve --command benchmark shows its own render's card
    (what it runs on, its caps, that it changes no AWS resource, and the bound, again in the recap right above the
    prompt); "yes" applies it through run_claimed, whose apply stops at the operator role here (no credentials)
    before any describe or call, and the plan is used up."""
    rec = _pending_stop(DEP, gpubox_home, command="benchmark")
    rc, out = _approve_on_pty(gpubox_home, [YES], "--command", "benchmark")
    flat = _flat(out)
    assert f"gpubox benchmark {DEP}" in out and "it creates, changes and deletes no AWS resource" in flat, out
    assert "up to 20 warm-up calls, then 1, 2, 4, 8 calls in flight, 15 s or 300 calls each" in flat
    assert f"at $0.204/h, up to about $0.12 (estimate); 0 deletes; plan {rec['plan_hash'][:12]}" in flat  # recap
    assert rc == 10 and "preflight/no-credentials" in out, out  # the operator assume failed: no credentials here
    assert not consent.pending_path(DEP, rec["plan_hash"]).exists()  # used up: its approval is spent
```

Append to `tests/integration/local/test_ui.py`:

```python
def test_the_page_shows_a_benchmarks_card_and_approve_runs_it_on_the_one_apply_path(server, gpubox_home):
    """The benchmark plan's R1, the page's half: the card gpubox approve prints (one formatter, plan.card), and
    Approve runs it in an apply thread through run_claimed, whose apply stops at the operator role here (no
    credentials) with its one consent failed event, and uses the plan up."""
    from gpubox.config import load_user
    from gpubox.targets.sagemaker.target import config_for
    from tests.helpers import deployed

    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\nstack = "gpubox"\n')
    deployed(DEP)
    doc = targets.make_plan("benchmark", config_for("benchmark", DEP), load_user(), region="us-east-1")
    consent.write_pending(doc)
    c = client(server)
    (item,) = c.get("/api/consent").json()["pending"]
    page = [x for s in item["card"]["sections"] for x in (s["line"], *s["items"])]
    assert consent.card_lines(doc, state.last_plan(DEP), state.last_deploy(DEP))[0] == [consent.HEADER_LINE, *page]
    assert any("it creates, changes and deletes no AWS resource" in x for x in page), page
    r = post(c, server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True})
    assert r.status_code == 202, r.text
    for worker in list(APPLIES):
        worker.join(60)
    last = [e for e in read_events(state.events_path(DEP)) if e["phase"] == "consent"][-1]
    assert (last["status"], last["error"]["code"]) == ("failed", "no-credentials"), last
    assert not consent.pending_path(DEP, doc["plan_hash"]).exists()
```

`bench.run` has no offline test past the operator role: these two run the apply path up to it, and Task 6's T2 runs
the rest.

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --group dev pytest tests/unit/test_bench.py tests/integration/local/test_approve.py tests/integration/local/test_ui.py -q 2>&1 | tail -8`
Expected: a collection error for `tests/unit/test_bench.py` (`ImportError: cannot import name '_bench_lines' from
'gpubox.cli'`), and approve's `Invalid value for '--command': 'benchmark'`. The page's test may pass already. The
page takes any gated command, and offline the apply stops at the operator role, before the command's own branch. It
stays, to pin that the one apply path runs a benchmark plan from the page too.

- [ ] **Step 3: Append to `src/gpubox/bench.py`** (with `import json` at its top):

```python
MEASURED = ("at", "engine", "copies", "evidence", "basis", "steps")  # what plain recommend shows of the last run


def run(plan: dict, emit, *, aws) -> dict:
    """The approved benchmark (SageMakerTarget.apply, after _approved: the approval, a fresh render's hash, and the
    operator session pinned to the plan's account and region): its one phase, `benchmark`. First the state again
    (R7), from the describes gpubox status makes, judged by status's own state_of and window_end: anything but
    serving, or a warm window ending inside the run, is refused before any call (status() itself would read this
    apply's own lock as `updating`). Then the warm-up and the sweep, every call through invoke_with with wake "start"
    and the plan's smoke request, on clients of this session, as an apply's smoke builds them: at 0 copies a call is
    refused before InvokeEndpoint (at_zero), so nothing wakes, and the sweep ends at its first failed call. The run
    goes to benchmark.json (save); plan.json and the ledger stay as they are, since nothing changed."""
    import base64

    from gpubox.events import now_ts
    from gpubox.invoke.sagemaker import Clients, Endpoint, copy_counts, invoke_with
    from gpubox.targets.sagemaker.phases import Phases
    from gpubox.targets.sagemaker.render import names
    from gpubox.targets.sagemaker.resources import describe
    from gpubox.targets.sagemaker.status import state_of, window_end

    dep, smoke, b = plan["deployment"], plan["smoke"], plan["benchmark"]
    n, body = names(dep), base64.b64decode(smoke.get("body_base64", ""))
    with Phases(emit).run("benchmark") as out:
        ep = describe(aws, "endpoint", n["endpoint"]) or {}
        ic = describe(aws, "inference-component", n["ic"]) or {}
        current, desired = copy_counts(ic)
        end = window_end(describe(aws, "scheduled-action", n["warm_until"]))
        seen = {
            "deployment": dep,
            "state": state_of(ep.get("EndpointStatus"), ic.get("InferenceComponentStatus"), current, desired),
            "warm_until": now_ts(end) if end else None,
        }
        why = refusal(seen, datetime.now(timezone.utc))
        if why is not None:
            raise why  # before any call: only the reads ran
        clients, at = Clients.of(aws), now_ts()
        endpoint = Endpoint(n["endpoint"], n["ic"], engine=b["engine"])  # wake "start", whatever the deployment's

        def send() -> Reply:
            return invoke_with(clients, endpoint, body, route=None,
                               content_type=smoke.get("content_type", "application/json"),
                               custom_attributes=smoke.get("custom_attributes", ""), accept=smoke.get("accept"))  # fmt: skip

        load(send, workers=1, seconds=STEP_S, max_calls=WARMUP)  # the warm-up, uncounted; its first failure raises
        measured = {
            "at": at,
            "engine": b["engine"],
            "copies": current,
            "evidence": "measured",
            "basis": (
                "closed loop through InvokeEndpoint with the deploy's smoke request, the same request every call (an "
                "engine's prefix cache or the app's own cache may answer repeats faster than real traffic): "
                f"{', '.join(map(str, STEPS))} calls in flight, {STEP_S:g} s or {MAX_CALLS} calls each inside "
                f"{len(STEPS) * STEP_S:g} s, after up to {WARMUP} warm-up calls; the latency is each reply's, "
                f"client-side on the approving machine (the network to {plan['region']} and SageMaker's routing in "
                f"it), a p50 from {MIN_P50} answered calls and a p95 from {MIN_P95}, else null; the sweep ends at its "
                "first failed call"
            ),
            "steps": sweep(lambda: outcome(send)),
        }
        save(dep, {k: b[k] for k in ("instance_type", "engine", "copies")}, measured)
        out["copies"] = current
    return {"deployment": dep, "command": "benchmark", "instance_type": b["instance_type"], **measured}


def save(dep: str, on: dict, measured: dict) -> None:
    """The last run, for plain recommend (R9): state.benchmark_path, written atomically as receipt.json is, with what
    it ran on (`on`: as_deployed's keys, from the approved plan) and what it measured (MEASURED's keys)."""
    from gpubox import state

    state.atomic_write_json(state.benchmark_path(dep), {"on": on, **measured})


def last_run(dep: str) -> dict | None:
    """The last run's MEASURED keys, or None: no run yet, a file it can't read (read as down's receipt is,
    teardown.existing_receipt), or a run on another type, engine or copies' bounds than what is deployed now
    (as_deployed): dropped, not shown stale (R9)."""
    from gpubox import state

    try:
        got = json.loads(state.benchmark_path(dep).read_text())
    except (OSError, ValueError):
        return None
    # shortcut: a hand-edited file with these keys but wrong types fails recommend's schema check (an error, never a
    # wrong number); check the block here if that ever happens
    if not isinstance(got, dict) or got.get("on") != as_deployed(dep) or not all(k in got for k in MEASURED):
        return None
    return {k: got[k] for k in MEASURED}
```

- [ ] **Step 4: Wire the apply.**

`src/gpubox/state.py`, after `receipt_path`:

```python
def benchmark_path(dep: str) -> Path:
    """The last `recommend --benchmark` run (bench.save), which plain recommend shows (bench.last_run)."""
    return dep_dir(dep) / "benchmark.json"
```

`src/gpubox/events.py`: `FLOWS` gains `"benchmark": ["plan", "consent", "benchmark"],` after `"idle"` (the approved
run, bench.run). `TERMINAL_PHASE` gains `"benchmark": "benchmark",` after `"idle"`. `DETAIL_SCHEMAS`' list
`["stop", "start", "idle"]` becomes `["stop", "start", "idle", "benchmark"]`.

`src/gpubox/targets/sagemaker/target.py`, in `SageMakerTarget.apply`, before `raise _not_applied(plan["command"])`:

```python
        if plan["command"] == "benchmark":
            from gpubox import bench

            return bench.run(plan, emit, aws=aws)
```

`src/gpubox/cli.py`: `Planned` gains `benchmark = "benchmark"` after `down`. In `_done`, before its final `else:`:

```python
    elif command == "benchmark":
        _say(g, *_bench_lines(result))
```

and right above `_recommend_lines`:

```python
def _bench_lines(b: dict) -> list[str]:
    """A benchmark run's lines (bench.run's result, or plain recommend's `benchmark` block with a run): what it ran on
    and when, then each step with every number beside its label, a percentile from too few answered calls n/a. Every
    field is escaped (escape.shown)."""

    def s(v) -> str:
        return shown(str(v))

    copies = f"{s(b['copies'])} cop{'y' if b['copies'] == 1 else 'ies'}"
    out = [f"measured on {s(b['instance_type'])} as deployed ({s(b['engine'])}, {copies}) at {s(b['at'])} "
           f"[{s(b['evidence'])}: {s(b['basis'])}]:"]  # fmt: skip
    for st in b["steps"]:
        pcts = {"p50": st["p50_ms"], "p95": st["p95_ms"]}  # None: too few answered calls (bench.MIN_P50, MIN_P95)
        said = ", ".join(f"{k} {s(v)} ms" if v is not None else f"{k} n/a" for k, v in pcts.items())
        lat = said if st["ok"] else "no call answered"
        failed = "; failed: " + ", ".join(f"{s(k)} x{s(v)}" for k, v in st["failed"].items()) if st["failed"] else ""
        out.append(f"  concurrency {s(st['concurrency'])}: {s(st['rps'])} req/s, {lat} ({s(st['ok'])} of "
                   f"{s(st['calls'])} calls answered in {s(st['seconds'])} s{failed})")  # fmt: skip
    return out
```

- [ ] **Step 5: Run the tests and the gate**

Run: `uv run --group dev pytest tests/unit/test_bench.py tests/integration/local/test_approve.py tests/integration/local/test_ui.py tests/unit/test_operator_paths.py -q 2>&1 | tail -5`
Expected: all pass. `test_operator_paths` passes unchanged: `bench.run` uses the session `_approved` made, and adds
no `connect` or `connect_operator` call site.
Run: `make lint 2>&1 | tail -8` and then `make test 2>&1 | rg -n "passed|failed|error" | tail -8`
Expected: lint clean, and no failures.

- [ ] **Step 6: Hand back** (the main session commits `feat(bench): the approved run, on the one apply path`).

---

### Task 4: The CLI and the `recommend` document

Brief: make the smallest complete change. `gpubox recommend --benchmark` reads the state (R7), then files
the plan through `_gated`, as `gpubox stop` does. Plain `recommend` adds the `benchmark` block for a deployed
deployment. The block holds the bound, and the last run while it is of what is deployed. The text prints both,
every number with its label. Reuse `_gated`, `_no_profile`, `targets.config_for`, the target's `status` and Task
3's `_bench_lines`.

**Files:**
- Modify: `src/gpubox/cli.py` (`_recommend_lines` and `recommend_cmd`, `:2373-2442`, with `_bench_cost_line` right
  above `_recommend_lines`)
- Modify: `src/gpubox/events.py` (`BENCH_STEP_SCHEMA` and `BENCH_SCHEMA` after `ROW_SCHEMA`, `:278-325`,
  and `"benchmark"` in `RECOMMEND_DOC_SCHEMA["properties"]`, `:326-337`)
- Modify: `src/gpubox/recommend.py:1-4` (the module docstring)
- Modify: `tests/integration/local/test_cli_scaffold.py:35` (`GATED`)
- Test: `tests/integration/local/test_recommend_cli.py` (append), `tests/unit/test_bench.py` (append the schema
  test, with its import at the top)

**Interfaces:**
- Consumes (Tasks 2 and 3): `bench.cost_of`, `refusal`, `last_run`, `MEASURED` and `cli._bench_lines`. Existing
  code: `cli._gated`, `_no_profile` and `_app_config`. Also `targets.config_for("invoke", dep)` and
  `targets.get(target).status(dep)`. Also `shown`, `_say` and `validate_doc`.
- Produces:
  - The CLI `gpubox recommend [--benchmark]`. With nothing deployed, `--benchmark` gives `targets.config_for`'s
    `preflight`/`not-deployed`, before any AWS call. Then it reads the state. A deployment that isn't serving gives
    `not-serving` (exit 10), and nothing is filed. A serving one goes to the gate, which files the plan and exits 3
    (Task 6 runs that leg).
  - `cli._bench_cost_line(b: dict) -> str`.
  - `events.BENCH_STEP_SCHEMA` and `events.BENCH_SCHEMA`.
  - The `recommend` document's optional `benchmark` object: `{instance_type, max_s, usd_up_to, cost_evidence,
    cost_basis}`, and after a run of what is deployed also `{at, engine, copies, evidence: "measured", basis,
    steps: [step]}`.

- [ ] **Step 1: Write the failing tests.** Append to `tests/integration/local/test_recommend_cli.py`. Its imports
gain `from gpubox import bench, state`, `from gpubox.config import APP_FILE, load_app`,
`from gpubox.ledger import Ledger` and `from tests.helpers import deployed`.

```python
COST = {
    "instance_type": "ml.c6i.xlarge", "max_s": 435, "usd_up_to": 0.12, "cost_evidence": "estimate",
    "cost_basis": "$0.204/h x (at most 435 s of load + the 1644 s idle tail its calls restart); instance time only, "
    "not SageMaker's per-GB data processing",
}  # fmt: skip
COST_LINE = (
    "benchmark: gpubox recommend --benchmark files a plan to measure what is deployed (ml.c6i.xlarge) while it "
    f"serves, for at most 435 s of load; it can cost up to about $0.12 [estimate: {COST['cost_basis']}]"
)
STEP = {"concurrency": 1, "calls": 300, "ok": 300, "failed": {}, "seconds": 15.1, "rps": 19.87, "p50_ms": 48,
        "p95_ms": 61}  # fmt: skip


def deployed_blank(home, tmp_path):
    """A blank app with what a finished deploy leaves on disk (tests.helpers.deployed: ml.c6i.xlarge, $0.204/h)."""
    d = blank(home, tmp_path)
    dep = load_app(d / APP_FILE).deployment
    deployed(dep)
    return dep, d


def filed(dep: str) -> list:
    pdir = state.pending_dir(dep)
    return sorted(pdir.iterdir()) if pdir.exists() else []


def test_recommend_of_a_deployed_app_says_first_what_a_benchmark_can_cost(gpubox_home, tmp_path):
    dep, d = deployed_blank(gpubox_home, tmp_path)
    doc = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    validate_doc("recommend", doc)
    assert doc["benchmark"] == COST  # no AWS call: the offline tier has no credentials
    assert COST_LINE in run(gpubox_home, "recommend", "--dir", str(d)).stdout.splitlines()
    state.update_deployment(dep, state="deleted")  # gpubox down took it
    assert "benchmark" not in json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)


def test_a_benchmark_of_an_app_never_deployed_is_refused_with_no_aws_call(gpubox_home, tmp_path):
    d = blank(gpubox_home, tmp_path)
    assert "benchmark" not in json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    r = run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 10 and err["code"] == "not-deployed" and "gpubox deploy" in err["fix"]


def test_a_benchmark_reads_the_state_before_it_files_anything(gpubox_home, tmp_path):
    """Review focus 9: --profile is refused as on every gated command (exit 2, before any read); then the state is
    read before the gate files a plan (R7). Offline that read stops at no-credentials, and nothing is filed."""
    dep, d = deployed_blank(gpubox_home, tmp_path)
    assert run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--profile", "other").exit_code == 2
    r = run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials", r.stdout
    assert filed(dep) == []


def test_recommend_shows_the_last_run_until_what_is_deployed_changes(gpubox_home, tmp_path):
    """R9, review focus 8: the run the approval saved (bench.save, as bench.run writes it) shows under the bound,
    labelled measured with when it ran, until another type, engine or copies' bounds is deployed: then the bound
    alone."""
    dep, d = deployed_blank(gpubox_home, tmp_path)
    ran = {"at": "2026-10-19T12:00:00.000Z", "engine": "ray", "copies": 1, "evidence": "measured",
           "basis": "closed loop", "steps": [STEP]}  # fmt: skip
    bench.save(dep, bench.as_deployed(dep), ran)
    doc = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    validate_doc("recommend", doc)
    assert doc["benchmark"] == {**COST, **ran}
    assert run(gpubox_home, "recommend", "--dir", str(d)).stdout.splitlines()[-3:] == [
        COST_LINE,
        "measured on ml.c6i.xlarge as deployed (ray, 1 copy) at 2026-10-19T12:00:00.000Z [measured: closed loop]:",
        "  concurrency 1: 19.87 req/s, p50 48 ms, p95 61 ms (300 of 300 calls answered in 15.1 s)",
    ]
    Ledger(state.ledger_path(dep)).append("setting", key="max_copies", value=3)  # an idle verb or a redeploy since
    again = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)["benchmark"]
    assert "steps" not in again and again["usd_up_to"] == 0.40  # dropped, not shown stale; the bound follows
```

In `tests/integration/local/test_cli_scaffold.py`, `GATED` gains `"recommend --benchmark"`, so its two tests check
that it never guesses the deployment and has no `--yes`.

Add `from gpubox.events import SchemaError, validate_doc` at the top of `tests/unit/test_bench.py`, then append:

```python
COST = {"instance_type": "ml.c6i.xlarge", "max_s": 435, "usd_up_to": 0.12, "cost_evidence": "estimate",
        "cost_basis": "b"}  # fmt: skip


def test_the_recommend_document_takes_a_benchmark_and_refuses_half_of_one():
    base = {"v": 1, "deployment": DEP, "goal": "balanced", "rows": []}
    measured = {**COST, **RUN}
    validate_doc("recommend", {**base, "benchmark": COST})
    validate_doc("recommend", {**base, "benchmark": measured})
    validate_doc("recommend", {**base, "benchmark": {**COST, "usd_up_to": None, "cost_evidence": "unknown"}})
    for broken in (
        {**COST, "steps": [STEP]},  # steps without when and on what they ran (dependentRequired)
        {**measured, "evidence": "estimate"},  # a run is labelled measured
        {**measured, "at": "yesterday"},  # when it ran is gpubox's timestamp
        {**measured, "steps": [{**STEP, "failed": {"ModelError": 0}}]},  # a failed code counts at least one call
    ):
        with pytest.raises(SchemaError):
            validate_doc("recommend", {**base, "benchmark": broken})
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --group dev pytest tests/integration/local/test_recommend_cli.py tests/integration/local/test_cli_scaffold.py tests/unit/test_bench.py -q 2>&1 | tail -8`
Expected: failures. `benchmark` isn't in the document, there is no `--benchmark` option (exit 2: "No such
option"), and the schema accepts the broken blocks.

- [ ] **Step 3: The schema in `src/gpubox/events.py`.** Add these after `ROW_SCHEMA`, then add
`"benchmark": BENCH_SCHEMA,` to `RECOMMEND_DOC_SCHEMA["properties"]`, after `"note"`.

```python
BENCH_STEP_SCHEMA = {  # bench.summary: one closed-loop step of a benchmark run
    "type": "object",
    "additionalProperties": False,
    "required": ["concurrency", "calls", "ok", "failed", "seconds", "rps", "p50_ms", "p95_ms"],
    "properties": {
        "concurrency": {"type": "integer", "minimum": 1},
        "calls": {"type": "integer", "minimum": 0},
        "ok": {"type": "integer", "minimum": 0},
        "failed": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}},  # gpubox code: count
        "seconds": {"type": "number", "minimum": 0},
        "rps": {"type": "number", "minimum": 0},  # answered calls per second
        "p50_ms": {"type": ["integer", "null"], "minimum": 0},  # None: fewer than bench.MIN_P50 answered calls
        "p95_ms": {"type": ["integer", "null"], "minimum": 0},  # None: fewer than bench.MIN_P95
    },
}
BENCH_SCHEMA = {  # bench.cost_of, then the last run's keys (bench.last_run, MEASURED): every number labelled (pd:121)
    "type": "object",
    "additionalProperties": False,
    "required": ["instance_type", "max_s", "usd_up_to", "cost_evidence", "cost_basis"],
    "properties": {
        "instance_type": {"type": "string"},
        "max_s": {"type": "integer", "minimum": 1},
        "usd_up_to": {"type": ["number", "null"], "minimum": 0},  # None: no recorded rate (cost_evidence unknown)
        "cost_evidence": EVIDENCE_ENUM,
        "cost_basis": {"type": "string"},
        "at": {"type": "string", "pattern": TS_PATTERN},  # when the run started (events.now_ts)
        "engine": {"type": "string"},
        "copies": {"type": "integer", "minimum": 1},  # serving when it ran
        "evidence": {"const": "measured"},
        "basis": {"type": "string"},
        "steps": {"type": "array", "minItems": 1, "items": BENCH_STEP_SCHEMA},
    },
    "dependentRequired": {"steps": ["at", "engine", "copies", "evidence", "basis"]},
}
```

- [ ] **Step 4: The CLI in `src/gpubox/cli.py`.** Add this above `_recommend_lines`:

```python
def _bench_cost_line(b: dict) -> str:
    """What a benchmark can cost (bench.cost_of), as plain recommend prints it, above any last run."""
    usd = f"up to about ${shown(str(b['usd_up_to']))}" if b["usd_up_to"] is not None else "an unknown amount"
    return (
        "benchmark: gpubox recommend --benchmark files a plan to measure what is deployed "
        f"({shown(b['instance_type'])}) while it serves, for at most {b['max_s']} s of load; it can cost {usd} "
        f"[{shown(b['cost_evidence'])}: {shown(b['cost_basis'])}]"
    )
```

`_recommend_lines`' `return` becomes:

```python
    b = doc.get("benchmark")
    runs = [_bench_cost_line(b), *(_bench_lines(b) if b.get("steps") else [])] if b else []
    return [*out, *([s(doc["note"])] if doc.get("note") else []), *runs]
```

`recommend_cmd` becomes the code below. The EKS refusal, the gated-repo refusal and the rows are unchanged. Only
their placement is shown.

```python
@app.command("recommend")
@with_globals
def recommend_cmd(
    benchmark: Annotated[
        bool,
        typer.Option(
            "--benchmark",
            help="Measure what is deployed with a short load while it serves. Consent-gated: it files the plan for "
            "gpubox approve or gpubox ui (exit 3), whose card shows what it can cost.",
        ),
    ] = False,
    *,
    g: Globals,
) -> None:
    """Rank a few instance types by price, fit and time to the first 200, each labelled (no AWS call).

    For a deployment, also what a benchmark can cost and the last one's measured steps. --benchmark files one: once
    the person approves it, it measures the deployment as deployed (its instance type, engine and copies) with
    gpubox's own short load through InvokeEndpoint, only while it serves; it never wakes a copy.
    """

    from gpubox import bench
    from gpubox.detect import detect
    from gpubox.targets.sagemaker.target import recommend_for

    with handle(g, "recommend") as run:
        _, cfg = _app_config(run, gated=benchmark)  # a gated run never guesses the deployment
        # ... the EKS refusal, detection and the gated-repo refusal, unchanged ...
        rows, note = recommend_for(cfg, found)
        if benchmark:
            _no_profile(g)  # [aws] profile only, so the approval runs as the same identity (as _gated says)
            targets.config_for("invoke", cfg.deployment)  # never deployed or taken down: not-deployed, no AWS call
            # R7, before _gated takes the apply lock, which status reads as `updating` (busy_state)
            why = bench.refusal(targets.get(cfg.target).status(cfg.deployment), datetime.now(timezone.utc))
            if why is not None:
                raise why
            _gated(run, "benchmark")  # files the plan and exits 3; the approving process runs it (bench.run)
        cost = bench.cost_of(cfg.deployment)  # what a benchmark can cost: local files, no AWS call
        last = bench.last_run(cfg.deployment) if cost else None  # unless what is deployed changed since
        doc = {
            "v": 1,
            "deployment": cfg.deployment,
            "goal": cfg.goal,
            "rows": [r.to_dict() for r in rows],
            **({"note": note} if note else {}),
            **({"benchmark": {**cost, **(last or {})}} if cost else {}),
        }
        validate_doc("recommend", doc)
        if g.json_out:
            print_json(doc)
            return
        _say(g, *_recommend_lines(doc))
```

In `src/gpubox/recommend.py`'s module docstring, the sentence "A `gpubox recommend --benchmark` that measures rows
with gpubox's own client-side load is later work (product-decisions: AWS Inference Recommender is a no-go); nothing
here calls it." becomes: "`gpubox recommend --benchmark` files a consent-gated plan that measures what is deployed
with gpubox's own client-side load (bench.py; AWS Inference Recommender is a no-go): its numbers go in the
document's `benchmark` block, never in these rows."

- [ ] **Step 5: Run the tests and the gate**

Run: `uv run --group dev pytest tests/integration/local/test_recommend_cli.py tests/integration/local/test_cli_scaffold.py tests/unit/test_bench.py -q 2>&1 | tail -5`
Expected: all pass.
Run: `make lint 2>&1 | tail -8` and then `make test 2>&1 | rg -n "passed|failed|error|TOTAL" | tail -10`
Expected: clean. `src/gpubox/bench.py` appears in the unit+local report. Its only missed lines are `run`'s past
the operator role, which Task 6 covers. In `cli.py`, only the gate's lines after a serving read are missed (Task 6).

- [ ] **Step 6: Hand back** (the main session commits `feat(recommend): --benchmark files a gated benchmark plan`).

---

### Task 5: The skill and the docs

Brief: make the smallest complete change. Teach the agent when to file a benchmark, how to get it approved,
and how to relay the bound and the run. Record the rulings where the human reads them. Document the command, its
flow, its file and its error code. Name no model.

**Files:**
- Modify: `skills/gpubox-deploy/SKILL.md`: a new `## Benchmark (only when the person asks)` section right after
  `## Calls, logs and status`. Also, in the Deploy step that ends "`gpubox recommend --dir <dir> --json` (read-only, no
  AWS call) ranks the same rows with `quota` unknown; relay its labels as they are.", add the sentence "A deployed
  deployment's document also has a `benchmark` block: see Benchmark." after "relay its labels as they are."
- Modify: `docs/specs/2026-10-11-gpubox-interfaces.md`: section 1's global flags and command table, section 2's
  `preflight` row, section 4's flows table and terminal phases, and section 5.4's file tree
- Modify: `docs/product-decisions.md`: in "AWS Inference Recommender as an opt-in benchmark", after the worker's
  ruling bullet
- Test: `tests/unit/test_skill.py` (append)

**Interfaces:**
- Consumes: Task 4's CLI flag (`test_every_gpubox_command_named_exists_in_the_cli` checks every
  `gpubox recommend ... --benchmark` and `gpubox approve ... --command` the skill names). Also Task 3's
  `approve --command benchmark` and `benchmark` phase. Also the document keys
  (`benchmark.usd_up_to/cost_evidence/cost_basis/at/steps/evidence/basis`).
- Produces: docs only.

- [ ] **Step 1: The failing skill test.** Append to `tests/unit/test_skill.py`:

```python
def test_the_skill_files_a_benchmark_only_when_asked_and_has_it_approved():
    """The benchmark plan's R1: consent-gated, so a yes in chat runs nothing; the agent relays the free bound first,
    files the plan, and has the person approve it as any gated command; it never wakes, and comparing types is a
    redeploy."""
    body = SKILL.read_text()
    for must in (
        "## Benchmark (only when the person asks)",
        "`gpubox recommend --dir <dir> --benchmark --json`",
        "consent-gated like `stop`",
        "a yes in chat doesn't run it",
        "`usd_up_to`",
        "`not-serving`",
        "never wakes a deployment",
        "`--command benchmark`",
        "closed loop",
        "gpubox doesn't sweep types itself",
    ):
        assert must in body, must
```

Run: `uv run --group dev pytest tests/unit/test_skill.py -q 2>&1 | tail -3`
Expected: 1 failed (the section is missing).

- [ ] **Step 2: The skill section.** Insert it after the `## Calls, logs and status` section, word for word:

```markdown
## Benchmark (only when the person asks)
`gpubox recommend --dir <dir> --benchmark --json` files a plan to measure the deployment as it is deployed (its
instance type, engine and copies) with gpubox's own short load through InvokeEndpoint: up to 20 warm-up calls, then
a closed loop at 1, 2, 4 and 8 calls in flight, 15 s or 300 calls each, at most 435 s of load. It is consent-gated
like `stop`: the person's `gpubox approve` or `gpubox ui` runs it, and a yes in chat doesn't run it. It needs what
plain `recommend` needs (a `gpubox.toml` it accepts, and the Hub).
1. File it only when the person asks for a benchmark or measured numbers. First run
   `gpubox recommend --dir <dir> --json` (free, no AWS call) and relay its `benchmark` block: `usd_up_to` with
   `cost_evidence` and `cost_basis`, in these words or close: "A benchmark of `<deployment>` on `<instance_type>` can
   cost up to about $`<usd_up_to>` (an estimate: `<cost_basis>`)." Nothing deployed: no `benchmark` block, and
   nothing to benchmark.
2. `--benchmark` reads the state first, and it never wakes a deployment. A deployment that isn't `serving`, or
   whose warm window ends within the run, stops it with `not-serving` (exit 10), and nothing is filed: relay its
   `fix` (scaled to zero, or the window's end: `gpubox start`, which needs the person's approval too). Otherwise it
   files the plan and exits 3: go on from Consent's step 2, with `--command benchmark`. The card shows the bound, the
   caps and what it runs on, and that it changes no AWS resource.
3. Once approved it runs in the person's `gpubox approve` or `gpubox ui`, usually for about a minute. The follow of
   Consent's step 4 ends when its `benchmark` phase succeeds or fails. It checks `serving` again first, so a copy
   that went meanwhile is `not-serving` there too. It bills only the deployment's own time: its calls keep the copy
   up, so scale to zero comes up to the idle tail later, and an `auto` deployment may add copies under the load;
   `usd_up_to` counts both.
4. Then run `gpubox recommend --dir <dir> --json` again: its `benchmark` block now holds the run, with `at` (when it
   ran). Relay each of `benchmark.steps` with the label: `concurrency`, `rps`, `p50_ms`, `p95_ms`, `ok` of `calls`,
   and `failed` (error code: count), with `evidence` (`measured`) and its `basis`: closed loop, the same request
   every call (the deploy's smoke request, which an engine's or the app's cache may answer faster than real
   traffic), and client-side latency with the network in it. A null `p50_ms` or `p95_ms` means too few answered
   calls for it (100 and 200): say "n/a", never a guess. The sweep ends at its first failed call: that step is past
   what the deployment serves without errors, unless the code is `zero-copies` or `waking`, which means the copy
   went away (the window's end), not overload. A run of another instance type, engine or copies than what is
   deployed now isn't shown. The rows stay estimates.
5. To compare another instance type, deploy on it (`instance_type` in `gpubox.toml`, then Deploy, with the person's
   approval), benchmark again and compare; gpubox doesn't sweep types itself.
```

- [ ] **Step 3: The interfaces doc.**
- Section 1's global flags: "Consent-gated commands (`deploy`, `stop`, `start`, `down`, and `idle` once it ships in
  M1b)" becomes "Consent-gated commands (`deploy`, `stop`, `start`, `down`, `recommend --benchmark`, and `idle` once
  it ships in M1b)".
- Section 1's command table: the `approve` row's `--command deploy\|stop\|start\|down` becomes
  `--command deploy\|stop\|start\|down\|benchmark`, and this row goes after `doctor`:

```markdown
| `recommend` | `--benchmark` (file a plan to measure what is deployed, as deployed, with gpubox's own short closed-loop load through InvokeEndpoint: at most 435 s of load) | `--benchmark` only: it checks the deployment is `serving` with its warm window clear of the run (else `preflight`/`not-serving`, and nothing is filed), then files a `benchmark` plan (exit 3) whose card shows what it can cost (`usd_up_to`, an estimate), its caps and what it runs on; the approval runs it, checks `serving` again and never wakes a copy, and plain `recommend` then shows the run in its `benchmark` block | M1b (rows); after M1b (`--benchmark`) |
```

- Section 2's `preflight` row: its phases gain `benchmark` (the approved run's serving check) after
  `scaling-armed`. Its codes gain `not-serving` after `scaled-to-zero`, with the note (`recommend --benchmark`, at
  filing and again when approved: the deployment isn't serving, or its warm window ends within the run; the fix says
  how to get there).
- Section 4's flows table, after the `stop`, `start`, `idle` row:

```markdown
| `benchmark` (`recommend --benchmark`) | `plan`, `consent`, `benchmark` (its `succeeded` detail holds `copies`; the measured steps go to `benchmark.json`, never to an event) |
```

- Section 4's `events.TERMINAL_PHASE` list gains "`benchmark` → `benchmark`" after "`start` → `smoke`".
- Section 5.4's tree, after `receipt.json`:
  `benchmark.json             # the last approved recommend --benchmark run; plain recommend shows it`.

- [ ] **Step 4: `docs/product-decisions.md`.** After the "Worker's ruling" bullet of the IR section, add:

```markdown
- **Built (2026-10-19, [`plans/2026-10-19-recommend-benchmark.md`](plans/2026-10-19-recommend-benchmark.md)):**
  `gpubox recommend --benchmark` measures the deployment as deployed with the T2s' closed-loop method
  (`bench.load`, which `tests/engines_local` now runs) and the perf prototype's statistics
  (`tests/spike/perf/load.py`): up to 20 warm-up calls, then 1, 2, 4 and 8 calls in flight, 15 s or 300 calls each
  inside one 60 s deadline, at most 435 s of load, ending at the first failed call. A step's p50 needs 100 answered
  calls and its p95 200, else null. The rows stay estimates. To compare types, the agent redeploys and benchmarks
  again.
  - Consent-gated (controller's ruling, 2026-10-19): `--benchmark` checks that the deployment is serving with its
    warm window clear of the run (`not-serving` otherwise), then files a `benchmark` plan (exit 3). Its card shows
    what it can cost (`usd_up_to`, an estimate: the rate x the run plus the idle tail its calls restart, plus each
    copy an `auto` deployment may add), the caps and what it runs on, and the plan hash binds them. `gpubox approve`
    or `gpubox ui` runs it, checking serving again, and it never wakes a copy (wake "start" on every call). The run
    goes to `deployments/<id>/benchmark.json`, and plain `recommend`'s `benchmark` block shows the bound and the last
    run, labelled `measured` (closed loop, the deploy's smoke request every call, client-side latency), until another
    type, engine or copies is deployed.
  - Closed loop only (controller's ruling, 2026-10-19): the worker's ruling above names the T2s' closed-loop method,
    so the perf design's open-loop step and nonce-salted prompts (12.3 Q3) aren't built.
  - Short steps (controller's ruling, 2026-10-19): a step stops at 15 s or 300 calls, so a slow endpoint's
    percentiles are null; a bounded cost wins over a fuller step.
```

- [ ] **Step 5: Run the tests and the gate**

Run: `uv run --group dev pytest tests/unit/test_skill.py tests/unit/test_no_model_specific_code.py tests/unit/test_no_account_info.py -q 2>&1 | tail -3`
Expected: all pass (the command check finds `recommend --benchmark` and `approve --command`).
Run: `make lint 2>&1 | tail -5`
Expected: clean.

- [ ] **Step 6: Hand back** (the main session commits `docs(benchmark): the skill, the interfaces and the rulings`).

---

### Task 6 (END OF BRANCH, real AWS): the benchmark's legs in the TEI CPU rate T2, with cleanup verified

Brief: make the smallest complete change. Run this only after Tasks 1 to 5 are merged on unit and local
tests and review. Add the benchmark's legs to `test_tei_on_cpu_rate_and_overload_on_the_ic` (`test_t2_tei.py`,
R11) with that file's own helpers (`finding`, `harness`, `targets`, `approve_plan`). The CLI files the plan, and the
plan is approved as this file's `stop` and `down` are. Run it alone, verify the cleanup, and check `bench.py`'s
coverage.

**Cost and time:** the rate T2 holds one ml.c6i.xlarge ($0.204/h) for about 25 min instead of about 20. That time
covers the deploy (about 10 min, with the weights cache), the rate and plain recommend. It also covers the
benchmark's filing and run (about 1.5 min, at most 435 s of load), the burst, a stop and down. About $0.09 in all,
at most about $0.12 (estimate). The benchmark's legs add about $0.02. It takes one CPU instance slot (quota 8) and no GPU. It creates
only its own `gpubox-<id>` resources, tagged `gpubox:app=test-<id>`, which `down` and the reaper remove.

**Files:**
- Modify: `tests/integration/aws/test_t2_tei.py` (the rate T2 and its docstring). Its imports gain `import time`,
  `bench` in `from gpubox import bench, targets`, and `from gpubox.events import validate_doc`
- Modify: `docs/verification.md`: the engine T2 table's CPU TEI row, `:222` (the second test's time and the pair's cost),
  and the "The TEI T2" paragraph, `:247`

**Interfaces:**
- Consumes: `bench.cost_of`, `bench.MAX_S`, `bench.MAX_CALLS`, `bench.STEPS` and `bench.MEASURED`. Also the CLI
  `recommend [--benchmark]`. From the harness: `t2.cli`, `t2.admin`, `t2.reap`, `harness.plan` and
  `harness.emitter`. Also the `approve_plan` fixture, `targets.get("sagemaker").apply` and the file's `finding`.
- Produces: the T2 evidence and `build/bench-aws.coverage`.

- [ ] **Step 1: Add the legs.** In `test_tei_on_cpu_rate_and_overload_on_the_ic`, inside the
`with harness.proxy() as srv:` block, right after `rate = measure(...)` and before the burst's `ThreadPoolExecutor`:

```python
            # The benchmark plan's legs (Task 6): plain recommend's bound; the CLI files the plan once it has read the
            # state (R7); the plan is approved as this file's stop and down are (approve_plan, then the target's apply)
            free = t2.cli("recommend", "--dir", str(app_dir), "--json")
            assert free.returncode == 0, free.stderr.decode()
            cost = json.loads(free.stdout)["benchmark"]
            assert cost == bench.cost_of(dep) and cost["instance_type"] == CPU_TYPE, cost  # no run yet: the bound
            filed = t2.cli("recommend", "--dir", str(app_dir), "--benchmark", "--json")
            last = json.loads(filed.stdout.splitlines()[-1])
            assert filed.returncode == 3 and (last["phase"], last["status"]) == ("result", "needs-approval"), last
            bench_plan = harness.plan("benchmark", app_dir)  # the render gpubox approve and gpubox ui show
            assert bench_plan["plan_hash"] == last["detail"]["plan_hash"] and bench_plan["requests"] == [], bench_plan
            t0 = time.monotonic()
            res = targets.get("sagemaker").apply(bench_plan, approve_plan(bench_plan), harness.emitter(dep))
            took = time.monotonic() - t0
            got = (res["instance_type"], res["engine"], res["copies"], res["evidence"])
            assert got == (CPU_TYPE, "tei", 1, "measured"), res
            steps = res["steps"]
            assert [s["concurrency"] for s in steps] == list(bench.STEPS[: len(steps)]), steps
            assert all(s["calls"] <= bench.MAX_CALLS for s in steps) and took < bench.MAX_S + 180, (took, steps)
            shown = json.loads(t2.cli("recommend", "--dir", str(app_dir), "--json").stdout)
            validate_doc("recommend", shown)
            assert shown["benchmark"] == {**cost, **{k: res[k] for k in bench.MEASURED}}, shown["benchmark"]
            print(f"\nMEASURED benchmark {dep} {json.dumps(steps)}", flush=True)  # dep: for the read-only check after
            if any(s["failed"] for s in steps) or not steps[0]["ok"]:
                finding(findings, "benchmark-failed-calls", steps=steps)
```

Then, after the burst's three `finding` checks and before `down(t2, approve_plan, app_dir, dep, prefixes)`:

```python
        stop = harness.plan("stop", app_dir)  # the benchmark refuses what isn't serving, and files nothing
        targets.get("sagemaker").apply(stop, approve_plan(stop), harness.emitter(dep))
        refused = t2.cli("recommend", "--dir", str(app_dir), "--benchmark", "--json")
        err = json.loads(refused.stdout)["error"]
        assert (refused.returncode, err["code"]) == (10, "not-serving") and "gpubox start" in err["fix"], err
        ic = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert ic["RuntimeConfig"]["DesiredCopyCount"] == 0, ic["RuntimeConfig"]  # it read the state: nothing woke
```

In the test's docstring, after its first sentence, add: "Between the rate and the burst, the benchmark plan's legs:
plain recommend's bound (bench.cost_of: the ledger and plan.json, no AWS call), then recommend --benchmark through
the CLI, which reads the state and files the plan (exit 3), approved as the stop and down here are, measured inside
its caps (bench.MAX_CALLS a step, bench.MAX_S in all) and shown by plain recommend after; after the burst, `stop`,
then --benchmark refused not-serving with the IC still at 0 desired copies." Its "re-run -k rate_and_overload,
about $0.07" becomes "about $0.09".

In `docs/verification.md`:
- The engine T2 table's CPU TEI row (`:222`): the second test's "about 20 min (the second, estimate)" becomes "about
  25 min (the second, with the benchmark plan's legs; estimate)", and "about $0.11 together" becomes "about $0.13
  together".
- "The TEI T2" paragraph (`:247`): "`test_tei_on_cpu_rate_and_overload_on_the_ic` (the IC's rate, then a burst of
  1.5x the in-flight cap)" becomes "`test_tei_on_cpu_rate_and_overload_on_the_ic` (the IC's rate; then
  `gpubox recommend --benchmark` through the CLI, its bound first, the plan approved as the stop and down are and
  the measured steps inside their caps; a burst of 1.5x the in-flight cap; then after `stop` the benchmark's
  `not-serving` refusal with the IC still at 0 desired copies)".

- [ ] **Step 2: Check it offline first.** This collects only. Nothing runs against AWS.

Run: `uv run --group dev --group spike --group models pytest -m aws tests/integration/aws/test_t2_tei.py --collect-only -q 2>&1 | tail -6`
Expected: pytest lists the rate test. Then `make lint 2>&1 | tail -5` and `make test-tooling 2>&1 | tail -3` must pass.

- [ ] **Step 3: Preconditions.** `.env` names the test account, its admin and RO profiles, and `GPUBOX_AWS_CONFIG_FILE`.
Check them without printing anything secret:

Run: `uv run --group dev python -c "import dotenv,os; dotenv.load_dotenv(); print(all(os.environ.get(k) for k in ('GPUBOX_AWS_ACCOUNT','GPUBOX_AWS_PROFILE','GPUBOX_AWS_RO_PROFILE')))"`
Expected: `True`. No other spike may be running in the account (`docs/verification.md`, Spikes stay serial).

- [ ] **Step 4: Run the T2 alone, with coverage, then the verify sweep** (whatever the test did):

```bash
COVERAGE_FILE=build/bench-aws.coverage GPUBOX_T2=1 uv run --group dev --group spike --group models pytest -m aws \
  "tests/integration/aws/test_t2_tei.py::test_tei_on_cpu_rate_and_overload_on_the_ic" \
  --cov --cov-fail-under=0 --cov-report= -q 2>&1 | rg -n "MEASURED|FINDING|passed|failed|Error" | tail -20
uv run --group dev --group spike python -m tests.reaper.reap --verify 2>&1 | tail -10
```

Expected:
- 1 passed, with a `MEASURED benchmark [...]` line and no `FINDING`.
- The verify sweep reports nothing billable left from this run.
- A `FINDING` line is TEI's or SageMaker's behaviour (the rate's, the burst's or the benchmark's). Record it, and fix
  only what gpubox controls.

- [ ] **Step 5: Verify the cleanup read-only, by the `gpubox-` prefix.** These are read-only calls with the RO
profile, in the region the harness deployed to. Touch nothing you didn't create.

```bash
DEP=<the deployment ID from the MEASURED line>
set -a && . ./.env && set +a && AWS_CONFIG_FILE="${GPUBOX_AWS_CONFIG_FILE:-$AWS_CONFIG_FILE}" \
  aws sagemaker list-endpoints --region "${GPUBOX_AWS_REGION:-us-east-1}" --profile "$GPUBOX_AWS_RO_PROFILE" \
  --name-contains "gpubox-$DEP" --query 'length(Endpoints)' --output text
```

Expected: `0`. The ID comes from the model's name (`gpubox init`), not from the app dir `tei-rate`. Run the same
check, with the same `--region`, as `list-inference-components --name-contains "gpubox-$DEP" --query
'length(InferenceComponents)'`, which also expects `0`. Other sessions' resources are never listed or touched. The
kept `gpubox` stack and its `weights/` cache stay (working rules).

- [ ] **Step 6: `bench.py`'s coverage across the tiers** (R11). Run `make test` first if the files
`build/unit.coverage` and `build/local.coverage` are older than this branch's code.

```bash
uv run --group dev coverage combine -q --keep --data-file=build/bench.coverage build/unit.coverage \
  build/local.coverage build/bench-aws.coverage
uv run --group dev coverage report --data-file=build/bench.coverage --include='src/gpubox/bench.py' --fail-under=95 | tail -3
```

Expected: `src/gpubox/bench.py` at 95% or more (`run` runs in the T2's own process, through the target's apply).
The whole-repo gate (`make coverage`) runs with the milestone's full T2 run.

- [ ] **Step 7: Hand back.** Report the measured steps, the time, the receipt's cost and the cleanup lines. Then
delete your scratch folder. The main session commits (`test(t2): recommend --benchmark in the TEI CPU rate T2`) and
adds the result to `docs/progress.md`.

---

## Self-review notes

- **Spec coverage:**
  - The opt-in and the free default stay (Task 4: plain `recommend` runs no load and makes no AWS call).
  - Gpubox's own load, with the T2 loop and the perf prototype's rules (Task 1, R3).
  - Measured, labelled numbers. A percentile comes only from enough calls (Tasks 1, 3 and 4, R4, R9).
  - Runs only when asked, and only once the person approves it (Task 2's plan, Task 3's apply, Task 4's filing,
    Task 5's skill, R1).
  - The bill covers only the deployment's time, which the bound counts (Task 2, R8).
  - The consent step shows the cost on the card and in its recap. Plain `recommend` shows the cost before that
    (Tasks 2 and 4, R1, R8). The plan hash binds what the card shows (Task 2).
  - Refuses a deployment that is not serving, or whose window ends within the run. It refuses at filing and
    again once the person approves it. It never wakes a deployment (Tasks 2, 3 and 4, R7, Task 6).
  - Text and `--json` with the schema (Tasks 3 and 4).
  - The skill (Task 5).
  - The CPU T2 legs at the end, approved as the T2s approve `stop` and `down`, with cleanup (Task 6).
- **Names used across tasks:** `bench.OK`, `STEPS`, `STEP_S`, `MAX_CALLS`, `WARMUP`, `MIN_P50`, `MIN_P95`,
  `CALL_MAX_S`, `MAX_S`, `load`, `pct`, `summary`, `sweep`, `outcome` (Task 1). `usd_up_to`, `cost_of`, `refusal`,
  `WAIT_FIX`, `WINDOW_FIX`, `FIXES`, `as_deployed`, `plan_benchmark`, `consent.bench_line`, `TargetPlan.benchmark`
  (Task 2). `MEASURED`, `run`, `save`, `last_run`, `state.benchmark_path`, `Planned.benchmark`, `cli._bench_lines`
  (Task 3). `cli._bench_cost_line`, `events.BENCH_SCHEMA` and `BENCH_STEP_SCHEMA` (Task 4). The task that produces
  each name defines it, with the signature used later.
- **What the gate adds, by the house's own pieces:** a command in `COMMANDS`, `FROM_DEPLOYED`, `FLOWS`,
  `TERMINAL_PHASE` and `Planned`. A `SageMakerTarget.plan` and `apply` branch, as `idle` has. One hashed plan field
  and one card note. No new consent, UI or session code.

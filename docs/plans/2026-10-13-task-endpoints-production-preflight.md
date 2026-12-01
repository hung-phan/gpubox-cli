# Pre-flight rulings for the task-endpoints production plan

Status: accepted by the controller on 2026-10-14. Every ruling R1–R50 and R52 below overrides the plan's task text it names, except R31, which is changed as follows.

- **R31 as accepted:** `/r/` always answers 403 `proxy-loopback-only` to a non-loopback peer, `--host` or not. `--allow-host` names Hosts, not peers, and never opens `/r/`. The exposed warning says `/r/` stays on this machine, and to use `ssh -L` for another one. Why: `/r/` turns a bearer key into InvokeEndpoint with the operator's session, over plain HTTP. Cost if wrong: a LAN user has to tunnel to reach `/r/`.


Plan: `docs/plans/2026-10-13-task-endpoints-production.md` (11,357 lines, Task 20 at L7416, between Tasks 11 and 12).
Code checked: worktree `task-endpoints` HEAD 9802c3b (generic-models plus main plus the follow-ups: review rounds 1–4,
main's `ui/listen.py` / `gpubox ui --host`). Binding: `docs/product-decisions.md` "D1–D7 (worker's rulings, 2026-10-13)".
`L####` = plan line. `C#` = conflict, `DR#` = drift item, `R#` = proposed ruling (section 6). Nothing in the plan or the
code was edited.

I verified C1, C4 and C5 by running the code, not only by reading it. C1: TypeError, duplicate keyword. C4:
LENGTH_KEYS gives 40960, not 448. C5: the guard's PATTERN matches `bge`, `whisper` and `Whisper` in the quoted
comments.

## Most likely to break execution

1. **C7, Task 10:** `plan_deploy` sets `bundle = None` for vLLM/TEI (L6451) but keeps `excluded=list(bundle.excluded)`
   (target.py:231). Every vLLM and TEI plan raises AttributeError.
2. **C5, Tasks 10 and 15:** product-code comments `bge-small's` (L5834), `whisper-class` (L6486) and `(Whisper)` (L9727)
   hit `test_no_model_specific_code.py`. `make test` fails at Task 10's lint gate.
3. **C10, Task 10:** the start watch "deletes the IC" while it is Creating (L6601). SageMaker refuses that
   (M0 (f), apply.py's STUCK_IC note), and the watch calls `logs.read(dep, start_at=…)`, which doesn't exist. The
   crash-loop T2 test, which asserts "with the IC deleted", fails on real AWS.

## 1. Task pairs that share a file or an interface

Status: OK means producer and consumer agree. CONFLICT names the exact clash.

| # | Tasks | Shared file / interface | Producer → consumer | Status | Detail |
|---|---|---|---|---|---|
| 1 | 1–8 | `invoke/sagemaker.py` | 1 (`with_route` `,` writer) → 8 (`restore`, `Clients`, `ready`, `call_raw`, `invoke_raw`) | OK | Disjoint symbols. Task 8's `NO_CAPACITY` rebind clashes with current code, not with Task 1 (C6). |
| 2 | 1–11 | `invoke/sagemaker.py`, `routes.route_of` | 1 → 11 (`open_stream` attrs) | OK | — |
| 3 | 8–11 | `invoke/sagemaker.py` | 8 (`Clients`, `restore`, `ready`) → 11 (`Stream`, `open_stream`, `STREAM`) | OK | — |
| 4 | 8–14 | `invoke/sagemaker.py` | 8 (`restore` table) → 14 (`STILL_STARTING`) | OK | Task 14 must add to Task 8's restore mapping, not a parallel table (R42). |
| 5 | 11–14 | `invoke/sagemaker.py` | — | OK | Disjoint. |
| 6 | 1–8 | `cli.py` `invoke` | 1 (attrs line, cli.py:856) → 8 (`check_route` after attrs, before MFA) | OK | — |
| 7 | 1–10 | `cli.py` `_init` | 1 (route grammar) → 10 (catalog example replaces `INVOKE_DEFAULTS`/`EXAMPLE`, L6658) | OK | — |
| 8 | 8–10 | `cli.py` | 8 (`ui`, `logs --request-id`, `invoke` check) / 10 (`plan`/`deploy --accept-quality-risk`) | OK | Disjoint commands. The flag dies in `_approved` (C9). |
| 9 | 8–11 | `cli.py` `invoke --stream` | 8 → 11 | OK | `--stream` must go through `check_route` and the same MFA placement. |
| 10 | 10–11 | `cli.py` invoke on the deployed contract | 10 → 11 | OK | — |
| 11 | 10–15 | `cli.py` `_init` | 10 (no `app/` for vLLM/TEI) → 15 (`render_task_app` for Ray) | OK | Task 15 must keep Task 10's `invoke`/`example_bytes`. |
| 12 | 1–5 | `config.py` | 1 (`_invoke` attrs) / 5 (`engine`, `[engine_args]`, `[scale] goal`, `[invoke] routes`) | OK | Task 5 must extend `APP_KEYS`, `INVOKE_KEYS` and `dump_app` order (target, then region…). |
| 13 | 1–10 | `target.py` N7 smoke route | 1 (route grammar) → 10 (`check_written`) | CONFLICT | C8: Task 10 drops the route argument. C33: Task 1 leaves `render.route_in` (`;` split) used at target.py:172. |
| 14 | 8–10 | `target.py` `DEPLOYED`, `deployed_contract`, `plan_lifecycle` | 8 → 10 (contract from the selection) | OK | — |
| 15 | 10–14 | `target.py` Ray branch | 10 → 14 | OK | — |
| 16 | 10–15 | `target.py` contract before bundle | 10 (`tei_limits(base, env)`, L6485) / 15 (moves the contract before the bundle) | CONFLICT | C26: Task 10's limits need env, which Task 15's reorder puts later. |
| 17 | 10–20 | `target.py`/`render.py` hash | 10 (engine not hashed) / 20 ("metrics hashed with the rest of engine") | CONFLICT | C24. |
| 18 | 8–20 | `target.py` `DEPLOYED` → `status.py` | 8 → 20 | CONFLICT | C24: `DEPLOYED` has no engine. Task 20 needs the family after stop/start. |
| 19 | 14–15 | `target.py`, `render.py` (stub_module, task_settings) | 14 → 15 | OK | — |
| 20 | 12–20 | `render.DETAILED`, `status.SERVING` | 20 → 12 (asserts) | OK | Conditional on spike V (D7, C35). |
| 21 | 1–15 | `templates/apps/skeleton/deployment.py` | 1 (`route_of` `,`) → 15 (HANDLERS skeleton on the runtime) | OK | Task 15's skeleton must keep Task 1's grammar. |
| 22 | 1–15 | `tests/unit/test_skeleton.py` | 1 → 15 | OK | — |
| 23 | 1–8 | `tests/unit/test_invoke_sagemaker_paths.py` | 1 (`with_route`, :129) / 8 (restore cases) | OK | — |
| 24 | 2–6 | `test_no_model_specific_code.py` | 2 (`VENDORED`, `.tmpl` in TEXT) → 6 (`ALLOWED` for configs.py) | OK | — |
| 25 | 2–7 | `test_no_model_specific_code.py` | 2 → 7 (`VENDORED` SOURCES.json, skips schemas/) | OK | — |
| 26 | 6–7 | `test_no_model_specific_code.py` | — | OK | — |
| 27 | 2–10 | Model-name guard → Task 10 product code | 2/generic-models → 10 | CONFLICT | C5: `bge-small's` L5834, `whisper-class` L6486. |
| 28 | 7–15 | Guard | 7 → 15 (`ALLOWED` `LIBRARY = "transformers"`) | CONFLICT | C5: `(Whisper)` L9727. L9449 says "No other stub file names it", which is false. |
| 29 | 2–15 | Guard | 2 → 15 | OK | Besides C5. |
| 30 | 2–7 | `pyproject.toml` | 2 (`models` group) / 7 | OK | — |
| 31 | 2–8 | `pyproject.toml` | 2 / 8 (`openai>=2.0` in dev) | OK | — |
| 32 | 2–13 | `pyproject.toml` | 2 / 13 (`container` marker) | OK | — |
| 33 | 2–14 | `pyproject.toml` | 2 (pyrefly `gpubox_serve`) / 14 | OK | — |
| 34 | 2–13 | `Makefile` | 2 (`lint`, `fix`, HUB) / 13 (`test-containers`, `test-aws` with models, coverage combine) | OK | — |
| 35 | 2–15 | `Makefile` HUB `models` group | 15 adds it, but 2's hub test needs it 13 tasks earlier | CONFLICT | C18. |
| 36 | 13–15 | `Makefile` | 13 / 15 | OK | — |
| 37 | 3–4 | `tests/spike/sm.py` | 3 (new helper params) → 4 | OK | Task 3 lands the params first. Their shape is C15. |
| 38 | 3–4 | `docs/spikes/2026-10-13-te-spikes-results.md` | 3 creates, 4 appends | OK | — |
| 39 | 3–15 | results doc | 3 → 15 | OK | — |
| 40 | 4–15 | results doc / R2 facts | 4 → 15 | OK | — |
| 41 | 3–7 | `tests/integration/hub/test_vllm_prompt_parity.py` / prompt evidence | 3 → 7 | OK | — |
| 42 | 7–9 | `detect/rules.py` (`choose_task`, `TaskChoice`) | 7 → 9 | OK | — |
| 43 | 7–8 | `serve_runtime/errors.py` `envelope(request_id=)` | 7 (already writes `request_id`, L2696) → 8 ("modify errors.py (request_id)", L3655) | OK | Task 8's edit is a no-op. Drop it from Files (R46). |
| 44 | 7–15 | `contracts/contract.py` | 7 → 15 | OK | — |
| 45 | 7–10 | `catalog.json`, examples (`transcription.multipart`) | 7 (no `model` field, L3080–3084) / 10 (adds a `model` field) | CONFLICT | C14. |
| 46 | 7–15 | catalog / examples | 7 → 15 | OK | — |
| 47 | 7–10 | `Catalog.example_type` | 10 adds, used by `_init` | OK | — |
| 48 | 10–15 | `targets/sagemaker/render.py` | 10 (`Inputs.env/isolated/ic/startup_s/target`) → 15 (`stub_module`, `task_settings`, `RAY_BATCH`) | OK | — |
| 49 | 10–16 | `render.py` | 10 → 16 | OK | — |
| 50 | 15–20 | `render.py` (`DETAILED`) | 20 → 15 (edits after it) | OK | — |
| 51 | 10–15 | `apply.py` | 10 (start watch, `startup_s + 300` deadline) / 15 (bundle) | OK | vLLM/TEI plans have no `bundle` request, so `for r in of("bundle")` is empty. |
| 52 | 8–10 | `targets/sagemaker/logs.py` | 8 (lines for one request ID) / 10 (start watch reads new lines) | CONFLICT | C10: Task 10 calls `logs.read(dep, start_at=)`. Both should share `fetch(aws, dep, start_ms, seen)`. |
| 53 | 8–10 | `targets/base.py` `TargetPlan.contract` / engine, selection | 8 → 10 | OK | — |
| 54 | 8–10 | `plan.py` (contract hashed, engine doc) | 8 → 10 | OK | — |
| 55 | 8–10 | `events.py` `PLAN_DOC_SCHEMA` | 8 → 10 | OK | No top-level `additionalProperties: false`, so both additions validate. |
| 56 | 10–20 | `consent.py` / `consent.html` | 10 (engine lines, `notes(p)`) → 20 (metrics cost line) | OK | Hold lines must survive (C13). |
| 57 | 8–15 | `tests/helpers.py` `deployed(dep, contract=None)` | 8 → 15 | OK | — |
| 58 | 8–11 | `tests/integration/local/test_cli_sagemaker.py` | 8 → 11 (`_deployed_app`, `run_cli`, L7218–7223) | CONFLICT | C20: neither helper exists, and Task 8 doesn't add them. |
| 59 | 8–17 | `tests/integration/local/test_ui.py` | 8 → 17 | OK | — |
| 60 | 10–17 | `test_ui_pages_js.py` | 10 → 17 | OK | Use `_run(page, harness)`. There is no `REPO` (DR25). |
| 61 | 10–20 | `test_ui_pages_js.py` | 10 → 20 | OK | — |
| 62 | 17–20 | `test_ui_pages_js.py` | — | OK | — |
| 63 | 8–11 | `tests/unit/test_proxy_surface.py` | 8 → 11 (stream cases) | OK | D1 contradiction on L3710 (C34). |
| 64 | 10–13 | `engine_env.py` / `test_engine_env.py` (`REF_IPS`, `REF_BYTES`, `tei_sizes`) | 10 → 13 (measures, pins) | CONFLICT | C22: Task 13's Files (L7867) says `REF_RPS`. Every other place says `REF_IPS`. |
| 65 | 10–15 | `tests/unit/test_sagemaker_render.py` | 10 → 15 | OK | — |
| 66 | 10–16 | `test_sagemaker_render.py` | 10 → 16 | OK | — |
| 67 | 10–20 | `test_sagemaker_render.py` | 10 → 20 | OK | — |
| 68 | 10–14 | `tests/unit/test_sagemaker_target_paths.py` | 10 → 14 | OK | — |
| 69 | 10–15 | `test_sagemaker_target_paths.py` | 10 → 15 | OK | — |
| 70 | 10–20 | `tests/unit/test_plan_engine_lines.py` | 10 → 20 | OK | D1 wording (C34). |
| 71 | 10–12 | `tests/integration/aws/t2.py` `T2.init_model` | 10 → 12 | OK | — |
| 72 | 12–13 | `t2.py` `T2.retarget`, `harness.proxy` | 12 → 13 | OK | — |
| 73 | 12–16 | `t2.py` | 12 → 16 | OK | — |
| 74 | 12–13 | `tests/integration/aws/conftest.py` `LONG` | 12 / 13 | OK | — |
| 75 | 12–15 | `conftest.py` `LONG` | 12 / 15 | OK | — |
| 76 | 13–15 | `conftest.py` `LONG` | 13 / 15 | OK | — |
| 77 | 12–13 | `docs/verification.md` | 12 / 13 (T1 engine tier) | OK | — |
| 78 | 13–16 | `docs/verification.md` | 13 / 16 | OK | — |
| 79 | 16–18 | `docs/verification.md` | 16 / 18 | OK | — |
| 80 | 18–19 | `docs/verification.md`, progress | 18 / 19 | OK | — |
| 81 | 13–16 | `tests/engines_local` (`pull`, `serve(..., cpus=, extra_mounts=)`, `timed`, `inputs_per_second`) | 13 → 16 | OK | — |
| 82 | 9–16 | `contracts/select.py` / `test_select.py` | 9 → 16 | OK | — |
| 83 | 14–15 | `serve_runtime/loading.py`, ingress | 14 → 15 (unwritten `load` is 501) | OK | — |
| 84 | 2–3 | `images` pins (vllm, tei-cuda) | 2 → 3 | OK | — |
| 85 | 2–9 | `engines/vllm.json`, `tei.json` capability data | 2 → 9 | OK | C2 is in Task 9's own test. |
| 86 | 2–10 | `images.for_instance(instance_type, family)` | 2 → 10 | OK | — |
| 87 | 2–13 | `images.engine("tei-cpu")`, `FAMILIES` | 2 → 13 | OK | — |
| 88 | 2–16 | `images` Ray variants | 2 → 16 | OK | — |
| 89 | 3–8 | V's `ModelError` keys → `restore` | 3 → 8 | OK | Spike R is the fallback (L163). |
| 90 | 3–9 | V pooling evidence → select | 3 → 9 | OK | — |
| 91 | 3–10 | V CPU reservation, startup, always-on routes → vLLM preset | 3 → 10 | CONFLICT | C35: D2 makes the vLLM half of Task 10 conditional on V. The plan has no gate, and its capacity fallback lets 8–19 proceed. |
| 92 | 3–11 | `v-stream-parts.json`, `v-stream-raw.json` → `test_sse.py` | 3 → 11 | CONFLICT | C19: `RAW` is read at import (L6881), so the Joiner tests can't run without V. That contradicts L7101 and L163. |
| 93 | 3–13 | `tei-cuda` verdict → T13 GPU test | 3 → 13 | OK | — |
| 94 | 3–17 | V stream bytes → UI stream | 3 → 17 | OK | — |
| 95 | 3–20 | V metrics → `DETAILED` | 3 → 20 | OK | Conditional (D7). |
| 96 | 3–7 | V (d) "is `model` required" → `transcription.multipart` | 3 → 7 | CONFLICT | C14: spike V (d) always sends `model`, so it can't answer L3084's question. |
| 97 | 4–14 | R1/R2 Ray facts → `gpubox_serve` | 4 → 14 | OK | — |
| 98 | 4–8 | R1 `ModelError` on CPU → restore fixture | 4 → 8 | OK | — |
| 99 | 5–9 | `cfg.engine/goal/engine_args` → select | 5 → 9 | OK | — |
| 100 | 5–10 | config keys → render/plan | 5 → 10 | OK | — |
| 101 | 6–7 | `RepoFiles` → `choose_task` | 6 → 7 | OK | — |
| 102 | 6–9 | `RepoFiles.module_config`, modules → select | 6 → 9 | OK | — |
| 103 | 6–10 | `Detection.files` → `plan_deploy` | 6 → 10 | OK | — |
| 104 | 7–8 | `Contract`, `RouteSpec`, `envelope` → proxy | 7 → 8 | OK | — |
| 105 | 7–9 | `choose_task`, `TaskChoice` → select | 7 → 9 | OK | — |
| 106 | 7–14 | `Contract` → runtime | 7 → 14 | OK | — |
| 107 | 7–17 | `RouteSpec.media/shape/example` → UI picker | 7 → 17 | OK | — |
| 108 | 9–10 | `engine_args.check(accept_quality_risk=)` → plan and apply | 9 → 10 | CONFLICT | C9: the apply re-render (`_approved`) can't carry it. |
| 109 | 9–15 | `Selection` for Ray tasks → stubs | 9 → 15 | OK | — |
| 110 | 9–13 | `TEI_SST2` hedge → T13 sst-2 on TEI | 9 → 13 | CONFLICT | C23. |
| 111 | 11–12 | `Stream`/`open_stream` → T2 | 11 → 12 | OK | — |
| 112 | 8–12 | `/r/` proxy → `harness.proxy` | 8 → 12 | OK | — |
| 113 | 12–17 | T12's UI stream check → Task 17's branch | 17 → 12 (but 12 runs first) | CONFLICT | C21. |
| 114 | 14–16 | runtime → Ray DLC T1 | 14 → 16 | OK | — |
| 115 | 15–16 | stubs → T2 representatives | 15 → 16 | OK | — |
| 116 | 8–17 | `proxy.Limits` instance in `build_app` | 8 (inline, L4292) → 17 (needs the name) | CONFLICT | C32. |
| 117 | 11–17 | proxy stream block | 11 → 17 (re-implements it) | CONFLICT | C41: duplicated logic. |
| 118 | 8–13 | D1 translation (proxy) / T13 T2 asserts `unknown-route` for `/v1/embeddings` (L8265) | 8 → 13 | CONFLICT | C34. |
| 119 | 1–14 | `routes.route_of` vendored in the runtime | 1 → 14 | OK | — |
| 120 | 5–15 | `[invoke] routes` | 5 → 15 | OK | — |
| 121 | 18–all | SKILL.md and docs quote every task's surface | all → 18 | CONFLICT | C34: L11194 "for an OpenAI /v1/embeddings… set engine = vllm" contradicts D1. |
| 122 | 19–all | full run: guard, coverage, Step 6b decisions | all → 19 | CONFLICT | C50: Step 6b's D6 line is stale (D6 already decided). |
| 123 | 10–13 | `DTYPE` for float32 TEI (L8330) | 10 → 13 | OK | — |

## 2. Each task checked against itself

| Task | Status | Findings (C# / DR#) |
|---|---|---|
| 1 Route grammar | CONFLICT | C33 (third reader `templates/render.route_in` not updated). C46 (Files omit `tests/unit/test_gliner2_fixture.py`, and "30 passed" against 31 parametrized cases). |
| 2 Engine pins, R0, capabilities | CONFLICT | C17 (Step 5, L989: `/tmp/tei-cuda-manifest.json`). C18 (hub test needs the `models` group that only Task 15 adds to HUB). Otherwise consistent: VENDORED and `product_files` skip, `.tmpl` in TEXT, lock v2. |
| 3 Spike V | CONFLICT | C15 (sm.py helper params. "pass isolated through create_ic_placed" is meaningless, because isolation is a Model and endpoint-config field). C16 (always-on routes run before the cut-stream check. Step 4 claims "chat still answers after /scale_elastic_ep" but never records it). C14 (call (d) always sends `model`). C44 (`drop_ic` polls without a deadline). |
| 4 Spikes R1, R2 | OK | Consumes Task 3's helpers. R's `ModelError` record is the documented fallback (L1996). |
| 5 gpubox.toml keys | OK | Must extend `APP_KEYS`/`INVOKE_KEYS`/`dump_app`. `_unknown` message format kept. |
| 6 Hub repo files | OK | ALLOWED entries for `configs.py` counted (2). |
| 7 Catalog, schemas, detection | CONFLICT | C14 (`transcription.multipart` has no `model`. Task 10 adds one). Task 8's `request_id` edit to `errors.py` is already done here (L2696). |
| 8 `/r/` proxy | CONFLICT | C6, C27, C28, C29, C30, C31, C32, C42, C47. Also: Files say "modify errors.py (request_id)", which Task 7 already did. |
| 9 Selection, sizing, refusals | CONFLICT | C1, C2, C3, C4 (four tests fail as written). C9 (the `accept_quality_risk` interface stops at plan). |
| 10 vLLM/TEI presets | CONFLICT | C5, C7, C8, C9, C10, C11, C12, C13, C35, C36, C39, C43, C49. C37 = DR16 (`rules.TEI_TASKS`/`LLM_TASKS` kept only by `tests/unit/test_detect_rules.py:8,125` once `task_warnings`/`instance_candidates` go). DR18 (browser_view "drop env" is a no-op). |
| 11 Streaming, snippets | CONFLICT | C19, C20. C30 (snippets hardcode `http://127.0.0.1:8000`, L7263). C34 (L7271 asserts no openai snippet on TEI). |
| 20 Observability | CONFLICT | C24 (the engine family after stop/start. Only `report` knows the state, so Task 20 needs a second `reads` block. "hashed with the rest of engine" against Task 10). |
| 12 T2 GPU | CONFLICT | C21 (UI stream check before Task 17 exists). C38 (transcription asserts only `isinstance(str)`). C45 (t2.py needs `import secrets`). |
| 13 TEI T1/T2 | CONFLICT | C22 (`REF_RPS`). C23 (sst-2 on TEI unconditional). C34 (L8265 asserts `unknown-route` for `/v1/embeddings`). |
| 14 Ray contract runtime | OK | `STILL_STARTING` belongs in Task 8's restore table (R42). |
| 15 Ray stubs, init | CONFLICT | C5 (L9727 `(Whisper)`. L9449's "no other stub file names it" is false). C25 (`_calls` and `_every_route_goes_to` don't exist. The plan must rewrite more N7 tests than the two it names. The HANDLERS gate must be route-aware). C26. C40. C48 (renamed T2 skeleton test). |
| 16 Ray DLC T1/T2 | CONFLICT | C38 (transcription asserts only `isinstance(str)` on a tone). |
| 17 UI | CONFLICT | C41 (stream block re-implements Task 11's). Needs the `Limits` name from Task 8 (C32). |
| 18 SKILL.md and docs | CONFLICT | C34 (L11194 tells users to switch to vLLM for `/v1/embeddings`. D1 says `/r/` serves it on TEI). The "TEI-native" string check (L11165) still holds for direct InvokeEndpoint. |
| 19 Full run | CONFLICT | C50 (Step 6b treats D6 as pending, but product-decisions has it decided). The self-review (L11335) claims every measured constant has an evidence test, but `VLLM_GPU_IC` has none (C43). |

## 3. Drift from current code

| # | Task | The plan quotes | Current code (equivalent) | Ruling |
|---|---|---|---|---|
| DR1 | 1 | route readers: `routes.route_of`, the skeleton's `route_of`, `invoke.sagemaker.with_route` | A third reader, `templates/render.route_in` (`;` split), feeds the N7 gate (target.py:172) and is tested in `tests/unit/test_app_written.py:181` | R33 |
| DR2 | 1 | Files / "30 passed" | `tests/unit/test_gliner2_fixture.py` also reads `route=`. The case count is 31 | R46 |
| DR3 | 3 | `sm.create_model(..., isolated)`, `create_endpoint_config(..., data_cache, detailed_metrics)`, isolation through `create_ic_placed` | `create_model(run, suffix, image_uri, env, data, extra, role_arn)`, `create_endpoint_config(run, instance_type, ami, suffix, max_instances)`, `create_ic`/`create_ic_placed` have none of these. `new_run` names runs `m0{item}-…` | R15 |
| DR4 | 8 | `UiServer(port=0, rotate_key=False)`, `cli.ui` constructs `UiServer(port, rotate_key=…)` (L3666, L4292, L4316) | `UiServer(port=0, listen=None)`, built by `cli._ui_server(g, port, host, allow_host)` from `listen_on(host, allow_host)` (main's `ui/listen.py`). Tests call `UiServer(0, listen_on(None, ["gpubox.test"]))` positionally (test_ui_listen.py:132) | R27 |
| DR5 | 8 | "at server start (inside the event loop, before serving) raise the thread limiter" | uvicorn `lifespan="off"`. `run()` → `server.run(sockets=…)`. No startup hook | R28 |
| DR6 | 8 | `NO_CAPACITY = re.compile(…)` (L3803) | `NO_CAPACITY = "has no capacity"` (str) used by `classify` (`NO_CAPACITY in message`) and imported by `tests/integration/aws/test_t2_lifecycle.py:18,135,148` | R6 |
| DR7 | 8 | `proxy.refuse(req, hosts, key)` Host check | `Guard` lowercases Host. `Launch.hosts` holds names plus port. `launch.base(name)`, `links()`, `url()` exist | R29, R30 |
| DR8 | 8 | the base-URL line `http://127.0.0.1:<port>/r/` | Under `--host <ip>`, listen.py binds only that IP (`local = host_name(ip)`), so 127.0.0.1 is wrong | R30 |
| DR9 | 8 | `INVOKE_STATUS`, `RETRY_AFTER`, `PROXIED_CSP` re-declared in `ui/proxy.py` | The same tables already live in `ui/server.py` | R42 |
| DR10 | 8 | new `gpubox ui --rotate-key` | An existing `gpubox key rotate` M4 stub ("Rotate the EKS Serve gate key") | R47 |
| DR11 | 10 | `check_written(cfg, where)` with the smoke built after it (L6453) | `check_written(cfg, where, route)`, called with `route_in(smoke…)` after the smoke (target.py:171–172) | R8 |
| DR12 | 10 | `plan_deploy` return unchanged | `excluded=list(bundle.excluded)` (target.py:231) | R7 |
| DR13 | 10 | `logs.read(dep, start_at=…)` (L6601) | `logs.read(dep, since, *, follow, profile)` opens its own session. The apply path has `tail(aws, dep)` and `fetch(aws, dep, start_ms, seen)` (apply.wait_ic already uses `tail`) | R10 |
| DR14 | 10 | "delete the IC" while Creating | apply.py STUCK_IC: DeleteInferenceComponent is refused while Creating (M0 (f): CREATE_IN_PROGRESS). The teardown rule is to delete the endpoint | R10 |
| DR15 | 10 | `tests/unit/test_sagemaker_logs.py` (L6601, L6832) | Only `tests/unit/test_sagemaker_logs_paths.py` exists | R49 |
| DR16 | 10 | delete `instance_candidates`, replace `task_warnings` | `rules.TEI_TASKS`/`LLM_TASKS` are then used only by `tests/unit/test_detect_rules.py:8,125` | R37 |
| DR17 | 10 | new `update-downtime` warning (L6343) | `plan_deploy` already emits `redeploy-outage`, asserted by `test_t2_preflight_paths.py:140` and `test_t2_redeploy.py:128` | R11 |
| DR18 | 10 | `_approved`'s re-render "carries" `accept_quality_risk` (L6458 covers only the UI) | target.py:485 calls `targets.make_plan(plan["command"], cfg, user, region=plan["region"])`. `make_plan` has no such parameter | R9 |
| DR19 | 10 | consent.html `notes(p)` replaced by engine lines | `notes(p)` starts with the hold lines | R13 |
| DR20 | 10 | browser_view "drop env" | env isn't in `BROWSER_FIELDS`, so nothing to drop (harmless no-op) | R46 |
| DR21 | 11 | `_deployed_app(tmp_path)`, `run_cli(...)` (L7218–7223) | `test_cli_sagemaker.py` has `run(home, *args)`, `blank`, the `offline` fixture | R20 |
| DR22 | 12 | `t2.py` new helpers use `secrets` | t2.py doesn't import `secrets` | R45 |
| DR23 | 15 | `_calls(tree, "load")`, `_every_route_goes_to(tree, "predict")`, `_handlers_empty` (L10070–10077) | `render.unwritten(app_dir, recorded, route)` uses `_referenced(tree, "load")` and `_dispatches(tree) and _routes(tree).get(smoke_route) == "predict"`. N7 tests at `test_app_written.py:129–203` depend on `ROUTES`/`DEFAULT_ROUTE` | R25 |
| DR24 | 15 | the second test in `test_t2_skeleton.py` by its old name | now `test_a_start_whose_load_outlasts_the_scale_in_window_holds_its_copy_then_releases_it` | R48 |
| DR25 | 17 / 10 | `test_ui_pages_js` `REPO` | No `REPO` constant. The helper is `_run(page, harness)` | R46 |
| DR26 | 20 | status reads the engine from `DEPLOYED`. The state is known at the one `reads` block | `DEPLOYED` has no engine (the deployed contract does: `deployed_facts(dep)["contract"]["engine"]`). `status()` has one `reads(...)` before `report(...)` computes the state | R24 |
| DR27 | 2 | Makefile HUB with `models` | HUB runs without a `models` group, and pyproject has none until Task 2 | R18 |

## 4. D1–D7 against the plan

- **D1 (TEI CPU default. `/r/` translates OpenAI `/v1/embeddings` and Cohere `/v1/rerank` to TEI `/embed`/`/rerank`. Direct InvokeEndpoint stays TEI-native and labelled so): not covered. C34.**
  - The default engine (TEI on CPU) is built (Task 9, L61 "default (b)").
  - The `/r/` translation is built nowhere. The plan forbids it: Global L38 says the proxy "never rewrites a body".
  - These plan lines contradict the ruling:
    - Task 8 test L3710 asserts `code_of(TEI, "/v1/embeddings") == (404, "unknown-route")`.
    - Task 10 engine lines L6143, L6194, L6237 say "not OpenAI-compatible: engine = vllm serves…", which is wrong for `/r/`.
    - Task 11 L7271 asserts there is no openai snippet for TEI.
    - Task 13 T2 L8265 asserts `unknown-route` for `/v1/embeddings`.
    - Task 18 L11194 tells users to switch engines.
  - Owner: Task 8. Ruling R34.
- **D2 (always-on vLLM routes are accepted only if spike V shows that none changes cost or serving state, and none leaks data. If not, stop at Task 10): Task 10 is conditional on V, but the plan has no gate. C35, C36.**
  - Task 3 records the always-on routes (L1540, L1732), but nothing reads that record before Task 10.
  - The capacity fallback (L163) says "Tasks 8 to 19" proceed without V. Under D2, the vLLM preset can't ship until V passes.
  - D2's "documented" half has no owner either. No task writes the admin-route line into plan, consent or SKILL from `vllm.json`. Ruling R36.
- **D3 (one copy, one instance, scale to zero, stated plainly): covered.** Task 10's `availability`, `update-downtime` and consent lines, and Task 18 L11195.
  - It duplicates the existing `redeploy-outage` (C11).
- **D4 (g6.2xlarge not allowlisted, shown recommended with the measured penalty): covered.** Task 10's `vllm-cpu-cores` warning with its "recommended, not enabled" row (L5698).
  - The penalty is measured by spike V. Until V runs it is an estimate and must be labelled so.
- **D5 (Graviton refused, `engine-needs-gpu`): covered.** Task 9's refusal, test L4985.
  - The images.py docstring (L1085–1086) says "product-decisions, Pending", but D5 is now a ruling. Ruling R50.
- **D6 (pooling reranker lifted. LLM embedders and rerankers on vLLM pooling): covered.** Task 9 L5000–5006.
  - Task 19 Step 6b (L11303) still says D6's Pending line moves "only on the human's word". That's stale (C50).
- **D7 (detailed observability on by default for vLLM, CloudWatch cost at plan and consent, set at endpoint creation only): covered by Task 20.**
  - The `DETAILED` constant is pinned to V's metrics evidence, so it is conditional on V like the rest of the vLLM preset (C35).
  - The spike helper can't create an endpoint config with MetricsConfig yet (C15).

## 5. Things a reviewer would call defects

| # | Task | Defect | Ruling |
|---|---|---|---|
| C39 | 10 | L6811: `DTYPE in {None, "float32", "float16"}` asserts nothing (every outcome passes) | R39 |
| C38 | 12, 16 | ASR on a synthetic tone asserts only `isinstance(text, str)` | R38 |
| C40 | 15 | the object-detection stub's shape test asserts only `isinstance(out, list)` | R40 |
| C41 | 17 | the UI invoke stream block re-implements Task 11's proxy stream handling (error event, close, slot release) | R41 |
| C42 | 8 | `ui/proxy.py` re-declares `INVOKE_STATUS`/`RETRY_AFTER`/`PROXIED_CSP` from `ui/server.py`. A third `RETRY_AFTER` appears with Task 14's `STILL_STARTING` | R42 |
| C43 | 10, 19 | `VLLM_GPU_IC` is called "pinned to evidence", and the self-review (L11335) says every measured constant has an evidence test, but none is written for it | R43 |
| C44 | 3 | `drop_ic` polls `describe_inference_component` with no deadline (same shape as `create_ic_placed`'s unbounded loop) | R44 |
| C52 | 10, 12, 13 | the T2 files each define their own `deploy()`/`model_request()` | R52 |

## 6. Proposed rulings (what to build, why, the cost if wrong)

- **R1 (C1, Task 9):** `encoder(**docs)` merges into one dict:
  `repo(cfg, **{"modules_dot_json": MODULES, "1_Pooling__config_dot_json": POOL, **docs})`.
  - Why: today any override of either key raises TypeError (verified). The three overriding calls, L5014, L5016 and L5017, fail.
  - Cost if wrong: none, test-only.
- **R2 (C2, Task 9):** the "declared vLLM" encoder test (L5069) uses an architecture read from Task 2's
  `engines/vllm.json` pooling list (the first entry), not `"XModel"`.
  - Why: select checks the vLLM registry, so `XModel` is `architecture-unsupported`. Reading the vendored list keeps it
    generic (no model name in tests either).
  - Cost: if the list is empty the test must skip loudly.
- **R3 (C3, Task 9):** `engine_args.check` validates names and values first, then quality risks.
  - Why: L4787 expects `engine-arg-bad-value` for `int3`. Today's order (L4900–4904) answers `eval-gate-required` for a
    value that doesn't exist.
  - Cost: if wrong, users see a quality-risk refusal for a typo.
- **R4 (C4, Task 9):** the speech-decoder sizing case drops `max_position_embeddings`
  (`{k: v for k, v in SMALL.items() if k != "max_position_embeddings"} | {"max_target_positions": 448}`), matching real
  seq2seq configs, which have no `max_position_embeddings`.
  - Why: `LENGTH_KEYS` order returns 40960 (verified).
  - Alternative: `model_max` = min over the keys present.
  - Cost: none.
- **R5 (C5, Tasks 10 and 15):** reword the three comments without family names:
  - L5834 → "the CPU fixture Task 13 measures"
  - L6486 → "a seq2seq speech decoder on 2 cores"
  - L9727 → "a seq2seq decoder"
  - Fix L9449's claim.
  - Why: the guard fails `make test`, which is the lint gate before every commit.
  - Cost if ignored: Task 10 can't commit.
- **R6 (C6, Task 8):** don't rebind `NO_CAPACITY`. Name the regex `NO_CAPACITY_RE`, or match
  `NO_CAPACITY in message.lower()`.
  - Why: `classify` and `test_t2_lifecycle` use the str. A Pattern makes `in` raise TypeError on the zero-copies path,
    which is exactly the path the proxy's 409 depends on.
  - Cost: a broken wake/zero-copies answer.
- **R7 (C7, Task 10):** `excluded=list(bundle.excluded) if bundle else []`.
  - Why: AttributeError on every vLLM and TEI plan.
  - Cost: Task 10 can't plan anything new.
- **R8 (C8, Task 10):** keep today's order: smoke, then `check_written(cfg, where, route_in(smoke…))` inside the Ray
  branch (via R33's single reader).
  - Why: the N7 gate (the smoke's route reaching an unwritten `predict()`) silently falls back to the default route.
    That regresses `test_app_written.py:129`.
  - Cost: an unwritten app passes plan and fails after billing.
- **R9 (C9, Tasks 9 and 10):** `targets.make_plan(..., accept_quality_risk=False)` → `PlanContext.accept_quality_risk`.
  `_approved` passes `bool(plan.get("quality_risk"))` (the approved doc's own record).
  - Why: the apply re-render otherwise refuses (`eval-gate-required`) or hashes differently (`plan-changed`) for every
    approved plan with a risk.
  - Cost: `--accept-quality-risk` plans never apply.
- **R10 (C10, Task 10):** the start watch reads with the apply's session (`logs.fetch(aws, dep, start_ms, seen)`, as
  `wait_ic` already does with `tail`).
  - On a fatal line it raises `engine-start-failed` without deleting the IC.
  - The fix line names `gpubox down`, which deletes the endpoint (the approved teardown, as STUCK_IC does).
  - The T2 test asserts "fails within ~10 min, then `down` leaves nothing", not "IC deleted".
  - Why: SageMaker refuses DeleteInferenceComponent while Creating (M0 (f)). `logs.read` has no `start_at` and opens
    its own session.
  - Cost: a failing real-AWS test and a crash loop billed until the deadline.
- **R11 (C11, Task 10):** one warning for one fact. Keep `update-downtime` (it carries D3's family-aware text), delete
  `redeploy-outage`, and list `test_t2_preflight_paths.py` and `test_t2_redeploy.py` in Task 10's Files with the new
  code.
  - Why: two consent lines for the same outage.
  - Cost: two T2 asserts fail if left.
- **R12 (C12, Task 10):** `_init` can raise a plain `GpuboxError` before the engine loop, for example
  `quantization-unsupported`. For an LLM task, wrap it as `SelectionRefused(err, "vllm")`. Or stop init before it
  calls `contract(task, engine)`.
  - Why: today's text leaves `engine = "ray"` and `contract("chat", "ray")` raises KeyError.
  - Cost: a traceback instead of a refusal.
- **R13 (C13, Task 10):** the engine lines are appended after the hold lines in `consent.html` `notes(p)`.
  - Why: hold lines are a consent boundary (spec).
  - Cost: consent drops its "held" warnings.
- **R14 (C14, Tasks 3, 7, 10):** Task 7 owns `transcription.multipart` (no `model` field).
  - Spike V (d) adds one call without `model` and records its status.
  - Task 10 adds the deployment ID as `model` only if that call fails.
  - Why: two tasks write the same file differently, and V can't answer the question as written.
  - Cost: an example that 400s on vLLM 0.30.
- **R15 (C15, Task 3):**
  - `create_model(..., isolated=False)` sets `EnableNetworkIsolation`.
  - `create_endpoint_config(..., isolated=False, data_cache=False, detailed_metrics=False)` sets the isolation, the
    data-cache field and `MetricsConfig`.
  - Drop "through create_ic_placed".
  - Why: those are Model and endpoint-config fields. The IC has none.
  - Cost: V tests a configuration plan never renders.
- **R16 (C16, Task 3):** run the cut-stream check before the always-on routes. After them, call chat once and record
  `always_on.chat_after` (status plus latency).
  - Why: `/scale_elastic_ep` may drain the engine, so a later cut stream is measured on a drained engine. D2 needs the
    "serving state" fact recorded, not claimed.
  - Cost: D2 decided on missing evidence.
- **R17 (C17, Task 2):** write the manifest to `.scratch/<name>/` (or keep it in a variable).
  - Why: the scratch rule ("never /tmp").
  - Cost: a blocked step.
- **R18 (C18, Tasks 2 and 15):** move the `models` group onto Makefile HUB in Task 2.
  - Why: Task 2's `test_engine_capabilities` imports transformers (L903).
  - Cost: Task 2's hub run fails, or is run by hand, unlike CI.
- **R19 (C19, Task 11):** split `test_sse.py` into `test_sse_joiner.py` (parts only) and `test_sse_stream.py` (RAW), or
  load RAW in a fixture that skips with a reason until V lands.
  - Why: module-level RAW stops collection of the Joiner tests, which contradicts the critical path (L163, L7101).
  - Cost: Task 11 blocked on GPU capacity.
- **R20 (C20, Task 11):** use the file's `offline` fixture and `run(home, *args)`, or have Task 8 add the two helpers and
  list them in its Files.
  - Why: they don't exist.
  - Cost: an immediate NameError.
- **R21 (C21, Task 12):** move the UI stream check into Task 17's T2 step, or run Task 17 before Task 12.
  - Why: before Task 17 a buffered SSE passes, so the check proves nothing.
  - Cost: a false "streams in the UI" record.
- **R22 (C22, Task 13):** `REF_IPS` everywhere. Fix L7867.
  - Cost: an implementer adds a second constant.
- **R23 (C23, Task 13):** Task 13's T1 sst-2-on-TEI assertion follows Task 9's `TEI_SST2` hedge. Assert TEI when the
  hedge says so. If not, assert the Ray fallback with its reason.
  - Cost: a red T1 on a documented case.
- **R24 (C24, Task 20):**
  - Read the family from `deployed_facts(dep)["contract"]["engine"]` (or add `engine` to `DEPLOYED`, Task 8).
  - Add a second `reads("read serving metrics")` block after `report` knows the state.
  - Delete "hashed with the rest of engine": `MetricsConfig` sits in the endpoint-config request, which is already
    hashed.
  - Why: the wrong family after stop/start. A metrics read for a stopped deployment.
  - Cost: wrong status lines.
- **R25 (C25, Task 15):** write the new gate on the current helpers:
  - load: `_referenced(tree, "load") or _passed(tree, "load")`.
  - predict: the smoke route's handler is `predict` in `HANDLERS` or falls through to `predict`, i.e. route-aware, not
    `_handlers_empty`.
  - Rewrite every N7 test in `test_app_written.py:123–203` (route reach, annotated or `.get` dispatch, `route_in`), not
    only the two named.
  - Why: the named helpers don't exist, and a HANDLERS skeleton whose smoke route isn't a HANDLERS key reaches `predict`.
  - Cost: unwritten apps deploy.
- **R26 (C26, Tasks 10 and 15):** the Ray contract is built before the bundle (Task 15). TEI limits are merged into the
  contract after env is rendered (Task 10's `embedding_limits(base, files) | tei_limits(base, env)` stays after
  `tei_env`).
  - Why: Task 15's reorder must not move Task 10's TEI path.
  - Cost: a TEI contract without its batch limit, so the proxy never answers 413/422 early.
- **R27 (C27, Task 8):** `UiServer(port=0, listen=None, *, rotate_key=False)`. `_ui_server(g, port, host, allow_host,
  rotate_key)`. The CLI passes it.
  - Why: keeps main's `--host` and the positional tests.
  - Cost: `gpubox ui --host` breaks.
- **R28 (C28, Task 8):** `run()` becomes `asyncio.run(self._serve())`, where `_serve` sets
  `current_default_thread_limiter().total_tokens = 128` and awaits `server.serve(sockets=…)`. `start_in_thread` uses the
  same coroutine.
  - Why: with `lifespan="off"` there is no startup hook, and the limiter is per event loop.
  - Cost: proxy calls queue behind 40 threads.
- **R29 (C29, Task 8):** `proxy.refuse` reuses Guard's normalized Host (lowercased, against `launch.hosts`), or relies on
  Guard and drops its own Host check.
  - Why: `Host: 127.0.0.1:8000` against `localhost` casing. Two checks drift.
  - Cost: valid SDK calls refused.
- **R30 (C30, Tasks 8 and 11):** the base-URL line, discovery and route snippets take their base from `launch.base()`.
  When the request is served, they can take it from the request's Host. They never use a literal `127.0.0.1:8000`.
  - Why: under `--host <ip>`, 127.0.0.1 isn't bound.
  - Cost: printed URLs that don't connect.
- **R31 (C31, Task 8):** `/r/` answers 403 `proxy-loopback-only` to non-loopback peers unless `--allow-host` names them.
  The exposed warning names `/r/`.
  - Why: a bearer key over plain HTTP on a LAN grants InvokeEndpoint with the operator's session.
  - Cost of not doing it: key theft means paid invocations.
- **R32 (C32, Task 8):** bind `limits = proxy.Limits(PROXY_CALLS, PROXY_STREAMS)` in `build_app` and pass it to
  `proxy.endpoint`. Task 17 reuses `limits`.
  - Cost: Task 17 builds a second limiter, so caps are per surface, not per deployment.
- **R33 (C33, Task 1):** `templates/render.route_in` delegates to `routes.route_of` (one parser).
  - Why: the N7 gate otherwise misreads `route=/predict,trace=1`.
  - Cost: the gate silently checks the wrong route.
- **R34 (D1, Task 8 owns. Tasks 10, 11, 13 and 18 follow):**
  - Build a translation table in `ui/proxy.py`, keyed by (engine family, route) and data-driven from the catalog, never
    by model:
    - OpenAI `/v1/embeddings` → TEI `/embed`: `input` str or list. `encoding_format` float, or base64 as
      little-endian float32 (the OpenAI SDK's default). Token-ID input refused 400. `dimensions` refused unless equal.
      Response `{object: "list", data: [{object: "embedding", index, embedding}], model, usage: {prompt_tokens: 0,
      total_tokens: 0}}`.
    - Cohere `/v1/rerank` → TEI `/rerank`: `query`, `documents`, `top_n` → `query`, `texts`. Response `{results: [{index,
      relevance_score}], id, meta}`.
    - TEI 413/422/429 re-enveloped in the caller's family.
  - TEI contracts list both proxy-only routes as `proxy_only: true` (with `models`).
  - Direct InvokeEndpoint and `gpubox invoke` stay TEI-native.
  - Edit Global L38 ("never rewrites a body, except D1's documented engine-generic translations").
  - Flip L3710 and L8265 to assert the translation.
  - Task 10's engine line: "TEI-native over InvokeEndpoint; OpenAI /v1/embeddings and Cohere /v1/rerank through gpubox
    ui".
  - Task 11 emits an openai snippet for TEI embeddings.
  - Task 18 L11194 rewritten.
  - Why: a binding ruling with no owner. Every listed assert contradicts it.
  - Cost if not built: the default encoder path has no SDK compatibility, which is the reason D1 chose TEI.
- **R35 (D2, Tasks 3 and 10):** add an explicit gate step at the top of Task 10.
  - It reads `docs/spikes/te/v.json` `always_on`.
  - PASS: every well-formed call is refused or a no-op, chat answers after it, no restart, no foreign data.
  - On FAIL, or V not run: build Task 10's TEI and Ray parts. Leave the vLLM preset unselectable
    (`engine-unverified`) and stop for the human.
  - Amend L163's fallback accordingly.
  - Why: D2's condition.
  - Cost if not: a vLLM default shipped with an unvetted state-changing route.
- **R36 (D2, Task 10):** plan, consent and SKILL name the always-on routes from `vllm.json` ("reachable by any principal
  with sagemaker:InvokeEndpoint: …").
  - Why: D2 is "accepted and documented". Nothing documents it.
  - Cost: an undisclosed surface.
- **R37 (C37, DR16, Task 10):** keep `rules.TEI_TASKS`/`LLM_TASKS` until a task deletes them together with
  `tests/unit/test_detect_rules.py:8,125`. If Task 10 deletes them, it lists that file.
  - Cost: an import error in unit tests.
- **R38 (C38, Tasks 12 and 16):** ASR uses a recorded spoken clip, generated once and committed under
  `tests/fixtures/media/`. It then asserts a known word. Or it asserts the response schema (the `text` key), the
  duration fields and a non-empty decode.
  - Cost: none.
- **R39 (C39, Task 10):** assert the exact `DTYPE`: `checkpoint_dtype(files)`'s mapping (`float16` → `float16`, else
  `float32`, or absent on CPU).
  - Cost: none.
- **R40 (C40, Task 15):** assert each detection has `label` (str), `score` (0..1) and a `box` with four ints, against the
  vendored response schema.
- **R41 (C41, Task 17):** the UI's stream route calls Task 11's `proxy.streamed(stream, request_id, slot)`.
  - Why: duplicated error-event and slot logic drift.
  - Cost: two stream behaviours.
- **R42 (C42, Tasks 8 and 14):** one status table and one `RETRY_AFTER` table, in `invoke/sagemaker.py` (or `ui/http.py`),
  imported by `server.py` and `proxy.py`. Task 14 adds `STILL_STARTING` there.
  - Cost: three diverging retry hints.
- **R43 (C43, Tasks 10 and 19):** Task 10 adds `test_vllm_gpu_ic_is_spike_vs_reservation` reading `v.json`. Under the
  fallback, the test skips with "estimate (M0's 1 core)".
- **R44 (C44, Task 3):** `drop_ic(..., deadline_s=900)` raises TimeoutError naming the IC.
  - Cost: a hung spike holding the GPU lock.
- **R45 (C45, Task 12):** add `import secrets` to t2.py in the step that uses it.
- **R46 (C46, DR2, DR20, DR25, Tasks 1, 8, 10, 17):** plan text corrections only:
  - Task 1 Files plus 31 cases.
  - Drop Task 8's errors.py edit.
  - Drop "drop env".
  - Use `_run(page, harness)`.
- **R47 (C47, Task 8):** keep `gpubox ui --rotate-key`. Rename the M4 stub's help to "Rotate the EKS Serve gate key (M4)",
  so docs never call either one "the key".
  - Cost: user confusion only.
- **R48 (C48, Task 15):** edit the test by its current name.
- **R49 (C49, DR15, Task 10):** put `fatal_line` tests in `tests/unit/test_sagemaker_logs_paths.py` (or create
  `test_sagemaker_logs.py` and list it under Create).
- **R50 (C50, D5, D6, Tasks 2 and 19):**
  - The images.py docstring cites D5's ruling, not "Pending".
  - Step 6b: D1 to D7 are decided rulings (the human may override). Check the code matches them, and keep D6 as decided.
- **R52 (C52, Tasks 10, 12, 13):** one `deploy()`/`model_request()` pair in `tests/integration/aws/t2.py`, imported by the
  T2 files.
  - Cost: helpers diverge per file.

## Counts

- Pair rows: 123 (CONFLICT in 22 of them)
- Task rows: 20
- Conflicts: 51 distinct (C1–C50 and C52, with C51 skipped). That includes 8 reviewer defects and
  the D-ruling gaps C34 (D1), C35 and C36 (D2).
- Drift items: 27 (DR1–DR27)
- Proposed rulings: 51 (R1–R50, R52)

## 7. Rulings from Task 2's probe (2026-10-14)

- **R53 (security, Tasks 3, 9 and 10):** the vLLM image's AWS hosting library runs `/opt/ml/model/model.py` at start, and handlers named in `CUSTOM_*` env vars, whatever `--trust-remote-code` says (`docs/spikes/te/r0.json`, `vllm.sagemaker_standards`). gpubox puts the weights at `/opt/ml/model`.
  - **What to build:** vLLM and TEI deployments stage no `*.py` file, nor any other file the library loads as code. `FORBIDDEN_ENV` covers `CUSTOM_*` and the library's handler variables. Spike V (Task 3) proves that a planted `model.py` doesn't run. If V shows that pointing `SAGEMAKER_MODEL_PATH` at an empty directory is safe, Task 10 adds that too.
  - **Why:** a Hub repo must never run code gpubox didn't choose.
  - **Cost if wrong:** arbitrary code in the container, with the runtime role's credentials.
- **R53, extended (Task 2's review):** the vLLM image starts through `standard-supervisor`. By default, `standard-supervisor` runs `pip install -r /opt/ml/model/requirements.txt --find-links /opt/ml/model/requirements` before vLLM starts (`STANDARD_AUTO_INSTALL_REQ`, default true, and `STANDARD_PIP_ARGS`). It also turns `SUPERVISOR_*` env vars into extra programs.
  - **What to build:** Task 10 renders `STANDARD_AUTO_INSTALL_REQ=false`, and `FORBIDDEN_ENV` refuses `STANDARD_*`, `SUPERVISOR_*`, `PROCESS_*` and every other prefix r0.json records as changing what runs. Staging ships no `requirements.txt` and no `requirements/` directory to a vLLM or TEI model dir. Spike V plants one and shows it isn't installed.
  - **Why:** an install runs a package's build code or a wheel's `.pth`, and under network isolation a `requirements.txt` that needs PyPI stops the endpoint from starting.
  - **Cost if wrong:** repo code runs in the container, or a deploy never starts.
- **R56 (Task 9):** vLLM serves converted architectures as well as its registry tables. One example is `*ForSequenceClassification`, built from the causal-LM class. So `select` must not refuse a reranker or classifier only because its architecture isn't in `engines/vllm.json`'s `score`/`pooling` sets.
  - **What to build:** follow vLLM's own conversion rule, a causal-LM architecture in the registry plus a sequence-classification head. If that rule isn't in the vendored data, Task 9 adds it to the probe's output first.
  - **Cost if wrong:** servable rerankers are refused.
- **R57 (Tasks 9, 10, 13):** some TEI GPU model types need fp16 and flash-attention (for example Mistral- and Qwen2-based encoders). On TEI CUDA, Task 9 refuses or warns from tei.json's data, never from a model name. Task 13's GPU check covers one such model type.
- **R58 (Task 10, env):** a vLLM or TEI container's env is allowlist-only: exactly the keys gpubox renders, and no passthrough from `gpubox.toml`. vLLM's own `VLLM_*` variables are a code path too (`VLLM_PLUGINS` picks which installed plugins load), and r0.json doesn't inventory them as a family. Model-family settings go through `[engine_args]` and its per-engine allowlist. A test asserts that the rendered env's keys are a subset of the allowlist.
  - **Cost if wrong:** a user can't set an unlisted variable without a gpubox change.
- **R54 (Task 9):** TEI support is decided by `engines/tei.json`'s own model types and architectures. `auto_map` alone doesn't refuse a `model_type` TEI serves natively (for example `nomic_bert` and `gte`, which transformers 5.19 also registers).
  - **Why:** TEI runs its own implementation, not the repo's code.
  - **Cost if wrong:** a servable encoder is refused.
- **R55 (Tasks 9 and 10, D2):**
  - **What to build:** `engine_args.FORBIDDEN` adds `enable_scale_out` and `tokens_only`, and `FORBIDDEN_ENV` adds `VLLM_ENABLE_COHERE_API`. That makes the scale-out and Cohere routes `NEVER_ENABLED`.
  - **What spike V vets for D2:** the 7 routes that stay always on: `/scale_elastic_ep`, `/is_scaling_elastic_ep`, `POST /ping`, `/generative_scoring`, `/v1/chat/completions/batch`, `/v1/messages/count_tokens` and `/v2/embed`.
  - **Cost if wrong:** a user can't enable scale-out, which is M1b or later anyway.

## 8. Rulings from spike V (Task 3, 2026-10-14)

Evidence: `docs/spikes/2026-10-13-te-spikes-results.md` and `docs/spikes/te/v.json`.

- **R53, final (Tasks 10 and 13):** what V showed, copy by copy (`v.json` `r53.verdict`).
  - `STANDARD_AUTO_INSTALL_REQ=false` stopped the `requirements.txt` install. The control, with the image's default, installed it.
  - With that setting and no `CUSTOM_*` env, a planted `model.py` still runs inside the vLLM API server.
  - `SAGEMAKER_MODEL_PATH` set to an empty directory (V used `/srv`) stopped `model.py`, and the copy still served. That copy also had `STANDARD_AUTO_INSTALL_REQ=false`, so it shows nothing about requirements on its own.
  - TEI showed no planted file running, but there was no log-readability control: the run read no TEI log line at all. So for TEI the result is "no mark seen", not "proven not to run".
  - **What to build:** Task 10 renders both settings either way: `SAGEMAKER_MODEL_PATH` to an empty directory and `STANDARD_AUTO_INSTALL_REQ=false`. Staging still ships no `*.py` and no `requirements*` to a vLLM or TEI model dir, which is what covers TEI.
  - **Test:** a unit test asserts that the rendered env holds both settings.
- **R59 (D2, `/v2/embed`):** accepted on the source evidence. Its handler is `/v1/embeddings`'s, it validates its input, and the copy kept serving. That makes D2 PASS: the other six always-on routes pass R35's rule as measured.
  - Task 12's T2 makes one well-formed `/v2/embed` call. It runs at Task 19's full run, per the human's "e2e at the end".
- **R60 (Tasks 8, 10 and 18, R36):** vLLM's `/metrics` (Prometheus text) is reachable through `route=` by any principal with `sagemaker:InvokeEndpoint`.
  - Plan, consent and SKILL name it, with the seven always-on routes.
  - Task 8's `/r/` proxy never forwards it: it isn't in any contract's route list.
- **R61 (Task 20, D7 revised):** SageMaker detailed observability showed no engine metric, only SageMaker's own 23 names.
  - **What to build:** `gpubox status` reads vLLM's serving metrics with one `InvokeEndpoint` call, `route=/metrics`, and only while a copy is up. It never wakes a deployment. It parses a small, capped response (at most 1 MiB, refused above).
  - **D7 is now off by default** (no engine metrics, and CloudWatch bills it). `DETAILED` stays empty.
- **R62 (Task 11):** there is no recorded cut stream, because deleting the IC drained the in-flight stream to `[DONE]`. Task 11's cut-stream tests use `v-stream-raw.json`'s real `ok` bytes, truncated at chunk and byte boundaries. That data comes from the real recording. It isn't fabricated.
- **R63 (R15):** `DataCacheConfig` exists only on the inference component, so `data_cache` is a `create_ic` parameter.
- **R64 (Task 7):** `test_vllm_prompt_parity.py` runs once Task 7's `models.json` exists, in the hub tier.
- **R65 (Task 2's probe):** r0.json's `inventoried: false` for endpoint plugins can become "none installed; `VLLM_PLUGINS` unset", per V's evidence, on the next probe run.

## 9. Rulings from spike R (Task 4, 2026-10-14)

Evidence: `docs/spikes/te/r.json` and the results doc's "Spike R" section.

- **R66 (Tasks 8 and 11, also P6 and main):** in botocore, `retries={"max_attempts": 1}` allows one retry. So botocore can send a request twice, and a retried `InvokeEndpoint` re-runs inference.
  - Every runtime client gpubox builds (`invoke/sagemaker.py` `RUNTIME`, the `/r/` proxy, the streaming client) uses `retries={"total_max_attempts": 1}`, so it is never sent twice.
  - The spike configs and the plan's `STREAM` config change the same way.
  - Test: the client's resolved retry config allows exactly one attempt.
- **R67 (Tasks 10, 14 and 15, the scale-out warning):** a Ray copy's `/ping` is healthy about 85 s before its app has loaded. That happens at IC start and at every scale-out alike. So a request routed to a loading copy can wait, then get a 424 at 60 s. The counts: 1 of 24 calls at IC start, and 0 of 173 at scale-out, where one call waited 49.1 s.
  - The warning, renamed `copy-start-errors`, is on for every Ray deployment, because the cause is structural, not measured per model.
  - Task 14's "still starting" mapping covers both loading answers recorded (424/0, and 424/504 under `RAYSERVE_BACKEND_TIMEOUT=58`). Its test reads both of R's `start_errors` records.
  - No rerun: the rule doesn't depend on the scale-out share.
- **R68 (Task 15):** `RAYSERVE_BACKEND_TIMEOUT=58` makes both APIs answer `{"error": "Request timeout"}` at 58 s, and Serve cancels the work. With the image's default of 300 s, the abandoned work runs on. Task 15 renders 58.
- **R69 (Tasks 8 and 11):** a buffered reply on the stream API arrives in parts of at most 8 KiB. The joiner never assumes one part.

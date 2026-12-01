# Task-Typed Endpoints, Production Grade: Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every deployment exposes the standard API of its task kind. That task's production engine serves it: vLLM, TEI or the Ray contract runtime. Task and goal choose the engine, never the model. Two private paths reach the deployment: InvokeEndpoint, and a local `/r/<deployment>/<route>` proxy. An OpenAI SDK can use that proxy as its `base_url` for every vLLM route. Encoder embeddings, rerank and classification default to TEI's native routes (`/embed`, `/rerank`, `/predict`). An OpenAI SDK cannot call those routes. Plan, init and consent say so, and they name `engine = "vllm"` as the alternative (OpenAI's `/v1/embeddings`, Cohere's `/v1/rerank`, on a GPU). The human's decision D1 below picks which of the two is the default.

**Architecture:** Four parts share one route grammar (`route=<standard path>`, `,`-separated): the proxy, `gpubox invoke`, the snippets and a gpubox-owned Ray contract runtime. `init` copies that runtime into Ray apps. A data catalog maps each task kind to its contract (routes, shapes, limits) per engine. Plan does this:

- reads the model's small Hub files at the pinned commit
- picks the task by the study's detection order
- picks the engine by task and goal, with capability data extracted from the pinned engine images
- sizes vLLM from the KV-cache estimate
- refuses what the engine cannot serve correctly
- renders env-only vLLM and TEI containers (weights at `/opt/ml/model`, network isolated) next to today's Ray render

**Tech Stack:** Python 3.12 (dev) / 3.13 (Ray image), Typer, Starlette, uvicorn, boto3/botocore, huggingface_hub, jsonschema 4.26 (Draft 2020-12), Ray Serve 2.59 and transformers 5.19 (in the pinned Ray DLC), AWS AL2023 vLLM SageMaker DLC (vLLM 0.30.0), Hugging Face TEI 1.9.4 SageMaker DLCs (CPU, CUDA), Docker (local container tests), the OpenAI Python SDK (tests and snippets), pytest + xdist, ruff, pyrefly.

**Spec:** `docs/research/2026-10-13-task-endpoints.md` (the study). Read it with `docs/product-decisions.md` "No model-specific code in the product" and "Production grade everywhere (human, 2026-10-13)". Those two decisions lift the TEI/vLLM gate. Task and goal choose the engine, and no non-production path ships as a default. Read it also with `docs/research/2026-10-12-deployment-spec.md` (gpubox.toml v2, engine catalog 3.1, env rules 2.3, isolation 9.1), `docs/research/2026-10-12-performance-and-scaling.md` (goals 2.2, vLLM sizing 3.2, engine defaults 4.1-4.2), `docs/plans/2026-10-11-m1a-part-b-sagemaker.md` (Task 15: the skipped vLLM template, and how T2 tests are written), `docs/spikes/2026-10-11-m0-results.md` (M0 (g): TEI CPU on an IC. M0 (j): the AL2023 vLLM image on an IC, streaming, honest `/ping`), `docs/verification.md` and `docs/working-rules.md`.

> **Pre-flight rulings (2026-10-14):** The pre-flight scan found 51 rulings (C1–C52, R1–R52). [`2026-10-13-task-endpoints-production-preflight.md`](2026-10-13-task-endpoints-production-preflight.md) holds them. Each ruling overrides the task text it names. Read the rulings for your task before you do its steps.

## Global Constraints

- Before Task 1: the `generic-models` branch (the generic skeleton, `task`, the GLiNER2 test fixture, `tests/unit/test_no_model_specific_code.py`) merged to `main`, and its review fix round is done. Branch `task-endpoints` from that `main` in a worktree. The fix round touched `cli._init`, `detect`, `targets.make_plan`, `target.plan_deploy`, `apply`, `plan.py`, `consent.py`, `templates/render.py` and `consent.html`. Every task that edits that code re-reads the merged code first. It then applies its steps to that code, not to the snippets quoted here.
- **Merge order with P6** (`docs/plans/2026-10-12-p6-consent-boundary.md`, in flight): this branch merges after P6, or rebases onto it, whichever lands second. Each affected task carries a "P6 rebase" note. The overlaps:
  - P6 Task 9 deletes `aws.connect` (six call sites, grepped). Task 11 here adds a seventh call site, `stream_deployment`. It uses `connect_agent(invoke=True)` after the rebase.
  - P6 Task 3 changes `bundles.build(root, *, roots=)` to safe reads. P6 Task 6 makes apply upload the broker's snapshot. Task 15 here adds `extra=`. After the rebase, `build` takes both `roots=` and `extra=`, and the snapshot carries `contract.json`.
  - P6 routes every human-side project read through its safe reads. It routes every init write through `housekeeping.create_new_file`. The new reads and writes here (`isolated_for`, `uses_runtime`, `runtime_warning`, `render_task_app`, the examples) use them after the rebase.
  - P6 Task 12 changes `UiServer(port, renderer=None)` and adds the broker. P6 Task 17 rewrites `consent.html` and the Guard, and adds `summary_lines`/`consent_view`. Tasks 8, 10, 11 and 17 here edit the same code. `engine_lines` goes through P6's `consent_view`/`summary_lines`, and `/r/` belongs to the broker.
  - P6 Task 5 splits `~/.gpubox` into `state/` and `private/`. The proxy key lives in `private/proxy-key`. With one broker per user, `gpubox ui --rotate-key` rotates the broker's key. The running broker reloads it, and scripts that hold the old key get 401.
- No mocks: real Hugging Face Hub, real local processes and containers, real SageMaker in the test account. Never moto, botocore Stubber, `unittest.mock` or fake Hub/AWS responses (`docs/verification.md`).
- Coverage: every file's line coverage, the total line coverage and the total function coverage are at least 95%. `make coverage` and `tests/covgate.py` measure unit + integration combined. Use `# pragma: no cover` only for lines that genuinely cannot run, each with its reason. Coverage measures `source = ["gpubox"]` only. A test therefore never measures code copied into an app (`app/gpubox_serve/`). Tests of the runtime and the stubs import `gpubox.serve_runtime.*` directly.
- Lint gate before every commit: `make lint` (ruff format check, ruff check, pyrefly, the account-info guard) and `make test` pass. `scripts/` joins ruff (Task 2) with its own per-file ignores. pyrefly's `ignore-missing-imports` gains `gpubox_serve`, `gpubox_serve.*`, `sentence_transformers` and `sentence_transformers.*` (Task 2). The reason: the app copies and the `models` test group are not importable in every venv.
- Only the main session commits (working-rules). A subagent that implements a task stops at its commit step and reports. The main session runs the commit.
- No model-specific code: nothing under `src/gpubox/` or `skills/` names a model or a model library, branches on one, or ships code for one. The exceptions are entries in `tests/unit/test_no_model_specific_code.py`'s `ALLOWED` (one file, the exact literal, how many times it appears, a reason over 40 characters) or `VENDORED` (a whole data file extracted from a pinned engine or spec, carrying `source` and `sha256`). Model names appear only under `tests/`.
- Task and goal choose the engine, with the instance's accelerator, never a model ID. Model-family engine settings are data in `[engine_args]`, on a per-engine allowlist. Plan and consent show them.
- No path that is not production grade ships as a default. There are no Ray chat, completion or embedding stubs. Those tasks run on vLLM or TEI. A `custom` app whose model is an LLM gets the `generic-app-on-gpu` warning at plan and consent.
- Route grammar: writers put `route=<path>` first and join other attributes with `,`. The one reader is `(?:^|[,;\s])route=(/[^\s,;]+)`. The allowlist decodes the path once, then compares it exactly and case-sensitively. It refuses `..`, `.`, `//`, `?`, `#`, `,`, `;`, `\`, whitespace and non-ASCII.
- Limits: request bodies above 6,291,456 bytes get 413. That is the InvokeEndpoint API reference cap. Spike C saw 20 MB pass, which gpubox does not promise. Each route's worst-case response stays under 6,291,456 bytes. For vLLM embeddings, the model's dimension sets the batch limit (Task 10). A non-streaming response must finish within 60 s, and each engine's configuration keeps its own work inside that time. Ray generation stops at 55 s (`max_time=55`). The Ray adapter gives up at 58 s (`RAYSERVE_BACKEND_TIMEOUT=58`). Serve queues at most a few requests per copy (`max_queued_requests`), then answers 503. gpubox sizes vLLM's default output cap so a reply without `max_tokens` ends inside 55 s (`SM_VLLM_OVERRIDE_GENERATION_CONFIG`'s `max_new_tokens`, Task 9). TEI's `MAX_CONCURRENT_REQUESTS` comes from measured throughput, so TEI answers 429 (`Overloaded`) rather than queue past about 50 s. That value never goes below one full batch (Task 13). It counts inputs, because TEI takes a permit per input. A streaming response may take 8 min. `CustomAttributes` holds at most 1024 printable ASCII characters. Every Ray text route has `max_input_length` in characters. The HF task specs take one input per request, so Ray routes have no batch limit. Their schemas refuse arrays.
- vLLM engine: AWS AL2023 vLLM SageMaker DLC, tag `server-sagemaker-cuda-v2.6`, digest `sha256:64fa565e864edb53c376b754bd3813935a78298edc1b9ed940d052bda7c63c4f` (anonymously readable at `public.ecr.aws/deep-learning-containers/vllm`), image label `com.amazonaws.ml.engines.sagemaker.dlc.framework.vllm-server.0-30-0`, so vLLM 0.30.0, AMI `al2023-ami-sagemaker-inference-gpu-4-1`. Version floor 0.14.1 (CVE-2025-6242 fixed in 0.11.0, CVE-2026-24779 in 0.14.1). Never set `VLLM_SERVER_DEV_MODE`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING`, any profiler setting, `trust-remote-code`, `allowed-local-media-path`, `allowed-media-domains`, `api-key`, `middleware`, `port`, `host` or `enable-fault-tolerance`. vLLM registers some routes with no gate: for every model that generates, `/scale_elastic_ep`, `/is_scaling_elastic_ep`, the render routes and the generate routes (vLLM's `routers.py`). Any direct invoker reaches them through AWS's `route=` middleware. Task 2 lists them with their registration condition. Spike V records what each one does. The human decides (D2) before Task 10. Defaults: `SM_VLLM_GPU_MEMORY_UTILIZATION=0.90`. `SM_VLLM_MAX_MODEL_LEN` = min(8192, model maximum, what the KV room fits), with a consent warning for reasoning templates (product-decisions: "Reasoning LLMs keep a max length of 8,192 with a consent warning"). `SM_VLLM_DTYPE` is explicit for float32 checkpoints (`float32`), because `dtype=auto` would serve them at fp16, which is a quality change (product-decisions "Quality-changing knobs are opt-in only"). Also `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` and `HF_HUB_OFFLINE=1`.
- TEI engine: TEI 1.9.4. CPU `tei-cpu` digest `sha256:0c2a795db4354fe80f7bb42a50a43c2c9acc3d9d27d6f98315009261368afd54` (tag `2.0.1-tei1.9.4-cpu-py310-ubuntu24.04`), Task 2 pins CUDA `tei-cuda` on the AMI that spike V runs it on (`al2023-ami-sagemaker-inference-gpu-4-1`). Env: `HF_MODEL_ID=/opt/ml/model`, `RAYON_NUM_THREADS=2` on the 2-core CPU reservation, `MAX_BATCH_TOKENS=16384`, `AUTO_TRUNCATE=true` and `HF_HUB_OFFLINE=1`. `MAX_CLIENT_BATCH_SIZE` (at most 32) and `MAX_CONCURRENT_REQUESTS` come per model from the measured rate, so each holds about 50 s of work (`engine_env.tei_sizes`, Tasks 10 and 13). The contract's batch limit is the rendered one. On CUDA, `DTYPE` = the checkpoint's (`float32` unless it is float16, because TEI's CUDA default is float16). TEI's contract is TEI-native. It binds one route at startup (`/embed`, `/embed_sparse`, `/rerank`, `/predict` or `/similarity`), has no `route=`, and is not OpenAI-compatible. TEI's `/predict` applies softmax to every classifier with more than one label (TEI 1.9.4 `core/src/infer.rs`), so a multi-label classifier never goes to TEI. TEI's own errors (1.9.4 `router/src/http/server.rs`): a batch over `MAX_CLIENT_BATCH_SIZE` is 422 `Validation` (not 413), a full queue 429 `Overloaded`, an empty input 400 `Empty`, and a backend failure 424 `Backend`. Each error comes as `{"error", "error_type"}`.
- Concurrency on Ray (PS4, `docs/spikes/2026-10-12-perf-spikes-results.md`): Ray `num_cpus` = the IC's reserved cores, and `torch.set_num_threads` = the same, set in the model thread. A replica makes one model call at a time, through a single-worker executor. There is no async offload, and no two threads in one tokenizer. Dynamic batching (`@serve.batch(max_batch_size=8, batch_wait_timeout_s=0.01)`) applies to the batchable tasks on a GPU, unless `goal = "latency"`. On CPU it applies only to `goal = "throughput"`. The scaling target is 2, or 8 with batching (perf study 2.4). `max_ongoing_requests` is 3, which is 1.5 x the target, Ray's guidance. It is 2 for generation tasks, and 16 with batching (PS4's setting, so a batch can fill). `max_queued_requests` is the same. Past that, Serve answers 503 at once (Task 15). The local proxy limits each deployment's concurrent calls and streams. It answers 429 with `Retry-After` when full (Task 8).
- Availability: every deployment is one copy on one instance that scales to zero when idle (M1a's render). `[scale]` presets beyond `goal` are M1b's. Plan and consent say so in one line, with the measured cold start. They also say that a change of model, revision, engine or contract recreates the inference component. The deployment is then down for about one IC start, and an update that fails does not roll back (Task 10). The human's decision D3 says whether that is v1's production shape.
- Observability: every proxied call gets a request ID. The proxy sends it as `InferenceId`, and returns it as `x-request-id` and in error bodies, with one access-log line per call (Task 8). `gpubox status` shows vLLM's serving metrics from SageMaker detailed observability. Plan shows the CloudWatch cost of those metrics (Task 20, D7).
- Plan refuses quality-changing knobs (FP8 KV cache, a non-default dtype, quantization or speculative settings) with `eval-gate-required`, unless the user gives `--accept-quality-risk`. Consent shows the risk (product-decisions, 2026-10-12, perf study 4.6).
- Network: vLLM and TEI deployments, and Ray catalog apps (no `code/requirements.txt`), render `EnableNetworkIsolation` on the Model and the endpoint config. Docs and plan output say "no egress", never "no credentials" (spike B: isolated containers still receive the runtime role's credentials).
- The local proxy: `gpubox ui` on 127.0.0.1 (default port 8000), path `/r/<deployment>/<route>`, `Authorization: Bearer <key>`. The key is in `~/.gpubox/proxy-key`, mode 0600, and `gpubox ui --rotate-key` replaces it. The proxy refuses any request with an `Origin` header, or with a `Sec-Fetch-Site` other than `none`. It keeps the Host check and sends no CORS headers. It never rewrites a body. The one exception is D1's documented engine-generic translations: OpenAI `/v1/embeddings` and Cohere `/v1/rerank` to TEI's `/embed` and `/rerank` (R34). It never wakes a deployment, and answers 409 `zero-copies` with `x-should-retry: false`. It also sends `x-should-retry: false` on 500 `load-failed`.
- Goals: `balanced` (default), `latency`, `throughput`, `cost`, in `[scale] goal` (M1b's `[scale]` work adds the presets later).
- Nothing public or reachable: local servers bind 127.0.0.1. Local engine containers run on an `--internal` Docker network with no published ports.
- AWS tests use the test account in `.env`. They tag resources `gpubox:app=test-*` and tear them down in `finally`, then run the verify sweep (`make test-aws`). GPU tests carry the `aws_gpu` mark, because only one ml.g6.xlarge runs at a time: the account's quota `L-D470D954` is 1. Every plan-only test whose plan needs the g6 quota carries the mark too (preflight counts it). Every test of 10 minutes or more is in `tests/integration/aws/conftest.py`'s `LONG`. `make test-aws` runs with the `models` group. Task 13's GPU parity check computes its reference locally. Make read-only AWS calls only, except inside T2 tests and spikes. Use `aws ...` for the AWS CLI on this machine, with `AWS_CONFIG_FILE` set to `tests.testenv.aws_config()`. Profiles may live in `GPUBOX_AWS_CONFIG_FILE`. Spike and T2 code that calls `sagemaker-runtime` uses an explicit `Config`: a read timeout above the call's longest wait, and `max_attempts` 1, so a slow call is never invoked twice. That code also catches `BotoCoreError` next to `ClientError`. Evidence files go through `tests.spike.perf.common.redact`, because a `ModelError` message carries the account ID.
- No account IDs, ARNs, profile or cluster names in the repo: `.env` and placeholders (`<test-account>`) only (`tests/unit/test_no_account_info.py`). The guard already allows the AWS DLC registry accounts (763104351884, 683313688378).
- Prices: ml.c6i.xlarge $0.204/h, ml.g6.xlarge $1.1267/h (us-east-1, `instances.json`).
- No outreach until the employer check (product-decisions). The upstream issue text for the Ray adapter's `/ping` goes into `docs/spikes/te/`. An agent never files it.

## Review Focus

The five inputs or conditions the study implies that no task's tests would otherwise exercise, most likely first. Each line names the test that its owning task adds.

1. **An OpenAI client sending its own model name** (`model="gpt-4o"`, or the Hub ID with another casing) to a vLLM deployment: vLLM answers 404 "model does not exist" deep in the container. A person expects a clear 404 that names the IDs that work. Task 8 adds `test_r_refuses_an_unknown_model_name_with_the_names_that_work` (local proxy). Task 12 asserts that both served names work end to end.
2. **A client that disconnects mid-stream** (an SDK user leaves `for chunk in stream` early): the proxy must stop reading SageMaker's event stream and free its thread. If it does not, a few abandoned streams exhaust the threadpool. Task 11 adds `test_closing_the_event_iterator_closes_the_upstream_stream` (unit, on a real generator over a real `EventStream`-shaped iterable built from recorded spike bytes). Task 12 adds the `check_abandoned_streams` step of `test_vllm_serves_every_llm_route_then_down_leaves_nothing` (T2: break after 2 chunks, three times. Then 10 more requests succeed and the thread count returns to its baseline).
3. **A batch over the engine's limit** (33 texts to TEI's `MAX_CLIENT_BATCH_SIZE` 32, 300 inputs to vLLM embeddings): the person expects a clear status and message, never SageMaker's 424 or a 500. Task 13 fix round 1 ruled the split, and it is this. A gpubox ui `/r/` caller gets gpubox's own 413 `too-many-inputs` from the deployed contract's limit, before any paid call. That is Task 8's proxy check, for TEI's routes and vLLM embeddings alike, because vLLM embeddings has no client batch limit of its own. A direct boto3 caller gets TEI's own answer, restored from SageMaker's `ModelError`: TEI 1.9.4's 422 with `error_type: "Validation"`. `gpubox invoke` gets the same answer, because it sends the body as it is. `router/src/http/server.rs` verifies that `Validation` maps to 422, and not to 413. Task 13 adds `test_over_the_batch_limit_is_the_engines_own_422` (TEI container). `test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3` (T2) checks both halves: the proxy's 413, and TEI's 422 through `invoke_deployment`. Task 8's `test_restore_gives_back_the_containers_status_and_body_never_the_log_stream` restores a container's 413 `ModelError` as 413, so any status the container chose comes back as that status.
4. **A route path the client percent-encodes or doubles a slash in** (`/r/<dep>/v1%2Fchat%2Fcompletions`, `/r/<dep>//v1/models`, `/r/<dep>/v1/chat/completions/`): the allowlist must see one exact path. A near miss must get 404 `unknown-route` with the real routes listed. It must never reach the container. Task 1 adds the grammar cases. Task 8 adds `test_r_encoded_and_near_miss_paths`.
5. **A gpubox.toml edited after deploy** (the user changes `task` or `[invoke]`): the proxy, `gpubox invoke` and the UI must keep the deployed contract (plan.json), not the edited file. Plan must show the contract diff. Task 8 adds `test_r_uses_the_deployed_contract_not_the_edited_file`. Task 8 also adds `test_invoke_refuses_a_route_outside_the_deployed_contract` and `test_the_page_refuses_a_route_outside_the_deployed_contract`, for `gpubox invoke` and for the UI's invoke route. Both check `route=` against the deployed contract before any AWS call. Task 10 adds `test_plan_shows_a_contract_change`.
6. **Parallel callers** (an SDK user with a thread pool, a RAG indexer): the callers share one replica's model, its tokenizer and the proxy's threads. Task 15 adds `test_32_parallel_requests_match_the_sequential_answers` (in process, every Ray stub). Task 16 adds the same test in the pinned Ray image, with batching on. Task 8 adds `test_50_parallel_requests_stay_answered_and_the_page_stays_up` (local proxy). Task 12 sends 16 concurrent SDK calls to vLLM.

## Human decisions this plan needs

The main session asks these questions before the task named. It records each answer in `docs/product-decisions.md` and applies it. Until the human answers, the tasks build the plan's default, which is in brackets.

- **D1, before Task 9: the default engine for encoder embeddings and rerank.** (a) vLLM's pooling runner on a GPU, so `/v1/embeddings` and `/v1/rerank` (OpenAI and Cohere SDKs, LangChain, LlamaIndex) are the default routes, at $1.1267/h. (b) [default] TEI on CPU with its native `/embed` and `/rerank` ($0.204/h). Init, plan and consent label (b) "TEI-native, not OpenAI-compatible", and `engine = "vllm"` is the opt-in to the standard routes. The study recommended (a) (7.3). "TEI first" is the worker's reading of "everything is production grade", not the human's words. The plan builds and tests both paths either way. D1 only picks the catalog order.
- **D2, before Task 10: vLLM's always-on non-inference routes** (`/scale_elastic_ep`, `/is_scaling_elastic_ep`, render and generate. Spike V records what each one does through `route=`). (i) [default] accept and document them. Only principals with `sagemaker:InvokeEndpoint` on the endpoint reach them: the user's own roles, snippets B and S, Lambda and CI. Consent names them. (ii) a gpubox route allowlist in front of vLLM (an own image, M1b). (iii) move chat to SageMaker's native OpenAI path, which reaches only `/v1/chat/completions` (study 4.3).
- **D3, before Task 10: one copy on one instance as v1's production shape.** [default] Ship it, and state it at plan and consent ("one copy, one instance, scale to zero: not highly available; cold start about N min; an update takes it down for about M min and doesn't roll back"). The other option: make M1b's `warm` and `auto` presets a prerequisite before we call the engines production grade. Zero-downtime updates also need `MaxInstanceCount` 2, which needs a second g6 instance, and the quota is 1 today.
- **D4, any time: allowlist a larger g6 type for vLLM** (ml.g6.2xlarge, 4 physical cores, $1.222/h): vLLM 0.30 wants 3 cores for one GPU (perf study 3.2), and g6.xlarge has 2. [default] Not allowlisted. Plan shows it as "recommended, not enabled", with Task 12's measured throughput penalty.
- **D5, any time: Graviton plus AWS's arm64 vLLM SageMaker CPU image** (`server-arm64-sagemaker-cpu` tags in `public.ecr.aws/deep-learning-containers/vllm`) for small LLMs on accounts with no GPU quota. [default] Refused (`engine-needs-gpu`) until the allowlist holds a Graviton type.
- **D6, before Task 9: the Pending line "The AL2023 pooling reranker path ... (changes 6 and 7)"** in product-decisions. This plan ships LLM embedders and rerankers on vLLM's pooling runner by default. That line holds this pending. [default] The plan treats "Production grade everywhere" as lifting the line. The human confirms, and the line moves to a decided section.
- **D7, before Task 20: SageMaker detailed observability on vLLM endpoints by default.** It puts TTFT, inter-token latency, queue and KV-cache use in `gpubox status`. CloudWatch bills the metrics it publishes while a copy runs. Spike V measures how many metrics that is. At the custom-metric list price that is cents per copy-hour, next to $1.1267/h for the instance. [default] On for vLLM, shown on plan and consent with its cost. The other option: off by default, with an opt-in key in `gpubox.toml` (a small follow-up in Task 5's config). Either way, gpubox sets it at endpoint creation. To switch it on an existing deployment is `endpoint-change`: `down`, then deploy.

---

## File Structure

```
src/gpubox/serve_runtime/            NEW  gpubox-owned contract runtime (stdlib + starlette + jsonschema); also copied by
  __init__.py                             init into Ray apps as app/gpubox_serve/ (relative imports only)
  routes.py                               route grammar (Task 1)
  contract.py                             RouteSpec, Contract (Task 7)
  errors.py                               error envelopes per route family, ContractError (Task 7)
  validate.py                             SchemaStore: vendored Draft 2020-12 schemas (Task 7)
  ingress.py, loading.py, media.py,       the Ray request path (Task 14); the Ray decorator and bind() stay in
  multipart.py                            the app's deployment.py
  stubs/__init__.py, pipeline.py, qa.py,  default load/predict per Ray task (Task 15)
  seq2seq.py, image_features.py, speech.py, oip.py
src/gpubox/contracts/                NEW  the task catalog (Task 7)
  catalog.json, catalog.py                task -> engines -> routes (data) and its loader
  schemas/*.json, schemas/SOURCES.json    vendored, patched, self-contained request/response schemas
  overlays/*.json                         RFC 6902 patches applied by scripts/bump_schemas.py
  examples/*                              one example request per route
  select.py                               engine selection and plan refusals (Task 9)
  sizing.py                               vLLM KV-cache sizing (Task 9)
  engine_args.py                          the [engine_args] allowlist (Task 9)
src/gpubox/engines/                  NEW  capability data extracted from the pinned images (Task 2)
  __init__.py, tei.json, vllm.json
src/gpubox/detect/configs.py         NEW  the repo's small JSON files at the pinned sha (Task 6)
src/gpubox/detect/rules.py           MOD  choose_task: the study's detection order (Task 7)
src/gpubox/detect/__init__.py        MOD  Detection.files (Task 6)
src/gpubox/config.py                 MOD  engine, [engine_args], [scale] goal, [invoke] routes (Task 5)
src/gpubox/engines.lock.json         MOD  v2: family, version, vllm (AL2023), tei-cuda (Task 2)
src/gpubox/targets/sagemaker/images.py   MOD  variant(family, accelerator) (Task 2)
src/gpubox/targets/sagemaker/engine_env.py NEW  SM_VLLM_* and TEI env from a selection (Task 10)
src/gpubox/targets/sagemaker/render.py   MOD  env-only containers, isolation, data cache, forbidden env (Task 10)
src/gpubox/targets/sagemaker/target.py   MOD  plan_deploy with selection; deployed contract (Task 10)
src/gpubox/plan.py, events.py, consent.py MOD plan doc fields and consent lines (Task 10)
src/gpubox/invoke/sagemaker.py       MOD  with_route, call_raw/restore, open_stream (Tasks 1, 8, 11)
src/gpubox/invoke/sse.py             NEW  SSE reassembly across PayloadParts (Task 11)
src/gpubox/ui/proxy.py               NEW  the /r/ surface (Task 8)
src/gpubox/ui/server.py              MOD  Guard branch for /r/, playground routes (Tasks 8, 17)
src/gpubox/ui/static/playground.html MOD  route picker, file input, typed responses (Task 17)
src/gpubox/snippets.py               MOD  shapes O, H, M, S per route (Task 11)
src/gpubox/cli.py                    MOD  init per task, invoke --stream, ui --rotate-key (Tasks 8, 10, 11, 15)
src/gpubox/templates/render.py       MOD  render_task_app (Task 15)
src/gpubox/templates/apps/task/deployment.py.tmpl  NEW  per-task Ray app (Task 15)
src/gpubox/templates/apps/skeleton/deployment.py   MOD  custom app on the runtime (Tasks 1, 15)
scripts/probe_engines.py             NEW  pins, image probes, capability data, --check (Task 2)
scripts/bump_schemas.py              NEW  vendor + patch schemas, --check (Task 7)
skills/gpubox-deploy/SKILL.md        MOD  (Task 18)
tests/fixtures/models.json           NEW  one pinned public model per task (Task 7)
tests/fixtures/apps/gliner2/deployment.py  MOD  the route parser (Task 1)
tests/fixtures/apps/oip_linear/      NEW  the oip-v2 fixture app (Task 15)
tests/spike/te/                      NEW  spikes R0 (local), V (GPU), R1/R2 (CPU) (Tasks 2-4)
tests/unit/...                       NEW  per task
tests/integration/local/test_proxy_surface.py      NEW (Task 8)
tests/integration/hub/test_detect_tasks.py, test_pipeline_tasks.py, test_select_hub.py, test_init_engine_tasks.py, test_stubs_inprocess.py, test_vllm_prompt_parity.py  NEW (7, 7, 9, 10, 15, 3)
tests/integration/containers/          NEW  T1 engine containers (Docker + one read-only ECR login), marker `container`,
  test_t1_tei_container.py, test_t1_ray_containers.py   its own make target and coverage file (Tasks 13, 16)
tests/integration/aws/test_t2_plan_engines.py, test_t2_vllm.py, test_t2_tei.py, test_t2_ray_tasks.py  NEW (10, 12, 13, 16)
tests/engines_local.py                 NEW  pinned engine images run locally on an --internal network (Tasks 13, 16)
src/gpubox/targets/sagemaker/status.py MOD  vLLM serving metrics from detailed observability (Task 20)
src/gpubox/templates/render.py       MOD  also unwritten() on the runtime skeleton, stub_module, task_batches (Task 15)
docs/spikes/te/tei-throughput.json, ray-cpu.json  NEW  measured rates the unit tests pin (Tasks 13, 16)
docs/...                             MOD  specs (interfaces, design), deployment spec, testing, README, progress (Tasks 18, 19)
```

## Tasks and sizes

S is under half a day, M half a day to a day and a half, L two to three days. One-time spikes (Tasks 3, 4): about $1.65, capped at about $2.50 (more if spike V uses ml.g6.4xlarge instead, below). Each full run of the new T2 tests: about $2.45. The run goes up to about $3.10 with slow GPU starts and one TEI rate re-run. GPU tests run one at a time, because the g6 endpoint quota is 1.

| # | Task | Size | Tier | AWS cost |
|---|---|---|---|---|
| 1 | Route grammar: one parser, `,` writers | S | T0 | $0 |
| 2 | Engine pins, local image probes (spike R0), capability data | M | T0, T1 (read-only) | $0 |
| 3 | Spike V: vLLM and TEI on a GPU IC, isolated, `route=`, streaming, timeouts, admin routes, observability | L | spike (GPU) | ~$1.55 (cap $2.35) |
| 4 | Spikes R1 and R2 on a Ray CPU IC | S | spike (CPU) | ~$0.12 |
| 5 | gpubox.toml keys: `engine`, `[engine_args]`, `[scale] goal`, `[invoke] routes` | S | T0 | $0 |
| 6 | Hub repo files at the pinned sha | S | T0, T1 (Hub) | $0 |
| 7 | Task catalog, vendored schemas, detection order, fixtures list | L | T0, T1 (Hub) | $0 |
| 8 | The `/r/` proxy surface: limits, request IDs, client cache | L | T0, T1 (local) | $0 |
| 9 | Engine selection by task and goal, vLLM sizing, plan refusals | L | T0, T1 (Hub) | $0 |
| 10 | vLLM and TEI presets: render, plan, consent, init, IC start watch | L | T0, T1, T2 (plans read-only, one CPU crash-loop apply) | ~$0.05 |
| 11 | Real streaming, `gpubox invoke --stream`, snippets per route | M | T0, T1 (local) | $0 |
| 20 | Observability: vLLM serving metrics in `gpubox status` | S | T0 (its T2 check runs in Task 12) | $0 |
| 12 | T2 GPU: vLLM chat, stream, vision, embeddings (LLM and encoder), rerank, ASR, OpenAI SDK | M | T2 (GPU) | ~$1.50 per run (up to $2.05) |
| 13 | TEI: local container parity, 422/429, rates (T1), then T2 CPU and GPU | L | T1 (containers), T2 | ~$0.73 per run (up to $0.80) |
| 14 | The Ray contract runtime (`gpubox_serve`) | L | T0 | $0 |
| 15 | Ray stubs per task, init for Ray tasks, in-process model tests | L | T0, T1 (Hub, models group) | $0 |
| 16 | Ray DLC containers locally (T1: concurrency, ASR speed) and T2 Ray representatives | M | T1 (containers), T2 (CPU) | ~$0.17 per run (up to $0.20) |
| 17 | UI: route picker, media input, typed responses | M | T1 (local) | $0 |
| 18 | SKILL.md and the docs | M | T0 | $0 |
| 19 | Full run: guard, coverage, cost table, decisions, progress | S | all | the T2 total: ~$2.45 (up to ~$3.10) |

Task 20 comes after Task 11 and before Task 12, because Task 12's test asserts what Task 20 shows. The table lists the tasks in that order.

**Critical path and the GPU capacity fallback.** The latest GPU evidence (the perf spikes, 2026-10-12) is three ml.g6.xlarge `InsufficientInstanceCapacity` failures in a row with no instance started. Spike V feeds Task 8 (the `ModelError` keys) and Tasks 9, 10 and 13 (the TEI CUDA verdict, the decode rate, the vLLM CPU reservation). It also feeds Tasks 11 and 17 (the recorded stream bytes). So that a capacity outage doesn't block Tasks 8 to 19:
- Spike R (CPU) records a real `ModelError`, because its probe answers 4xx and 5xx on purpose. So Task 8's `restore` fixture comes from R when V hasn't run. V's record replaces it when V lands.
- Task 11's `Joiner` unit tests run on SSE text split at every byte. That input is pure parser input, not an AWS response. The `Stream` tests run on V's recorded event-stream bytes. They wait for V, and they are the last step of Task 11.
- Until V passes, three things hold. `tei-cuda` stays out of `images.FAMILIES["tei"]`, so TEI runs on CPU for every goal with the warning `tei-gpu-unverified`. The vLLM output cap uses the formula's estimate, labelled so. The vLLM IC keeps M0's 1-core reservation.
- Spike V retries g6.xlarge in three windows at least 2 h apart. After the third failure it runs on ml.g6.4xlarge with `GPUBOX_SPIKE_GPU_INSTANCE=ml.g6.4xlarge`. That type has the same L4 GPU, and the account's endpoint quota for it is 50 (working-rules). Record the findings that depend on CPU cores as "measured on 16 vCPU". Check its SageMaker price before the run and record it. The price is roughly twice g6.xlarge's, so the cap rises to about $4.40.
- Task 20 waits for V, as Task 12 does, because its metric names and cost come from V's `observability` record. Task 20 is small and $0, so it comes right after V.
- Schedule risk: up to two days of wall time to wait for capacity. Tasks 5, 6, 7, 9 (sizing with estimates), 14 and 15 do not wait for V.

---
### Task 1: Route grammar: one parser, `,` writers

The study's 2.3. Today `invoke/sagemaker.route_attributes` writes `route=<path>` alone, and `[invoke] custom_attributes` may join attributes with `;`. The skeleton and the GLiNER2 fixture split on `;` only. So `route=/predict,trace=x` routes to `/predict,trace=x` (404), and AWS's vLLM image would read `route=/a;x=1` as the path `/a;x=1`.

**Files:**
- Create: `src/gpubox/serve_runtime/__init__.py`, `src/gpubox/serve_runtime/routes.py`, `tests/unit/test_routes.py`
- Modify: `src/gpubox/invoke/sagemaker.py` (`route_attributes`), `src/gpubox/cli.py` (`invoke --route`), `src/gpubox/config.py` (`_invoke`), `src/gpubox/targets/sagemaker/target.py` (`plan_deploy` warning), `src/gpubox/templates/apps/skeleton/deployment.py` (`route_of`), `tests/fixtures/apps/gliner2/deployment.py` (`_route`), `tests/unit/test_skeleton.py`, `tests/unit/test_invoke_sagemaker_paths.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `gpubox.serve_runtime.RUNTIME_VERSION: str` (`"1"`)
  - `gpubox.serve_runtime.routes.ROUTE_RE: re.Pattern`, `route_of(custom_attributes: str | None) -> str | None`, `normalize(path: str) -> str`, `with_route(route: str, other: str | None = None) -> str`, `uses_semicolons(custom_attributes: str | None) -> bool`, `class RouteError(ValueError)` with `.code` (`"bad-route"` or `"bad-attributes"`) and `.detail`
  - `invoke.sagemaker.route_attributes(route: str | None) -> str | None` now returns `with_route(route)`
  - plan warning code `route-separator`

- [ ] **Step 1: Write the failing test `tests/unit/test_routes.py`**

```python
"""The route= grammar (task-endpoints study 2.3): one reader for gpubox's proxy, gpubox invoke, the snippets and the
Ray contract runtime, and one writer that puts route= first and joins with ',' as AWS's vLLM image reads it."""

import pytest

from gpubox.serve_runtime.routes import RouteError, normalize, route_of, uses_semicolons, with_route


@pytest.mark.parametrize(
    "attrs,route",
    [
        ("", None),
        (None, None),
        ("route=/predict", "/predict"),
        ("route=/predict,trace=x", "/predict"),  # the ',' AWS's images split on
        ("route=/a;x=1", "/a"),  # gpubox's ';' until 2026-10-13
        ("a=1; route=/v1/embeddings", "/v1/embeddings"),
        ("a=1,route=/v1/rerank", "/v1/rerank"),
        (" route=/x", "/x"),
        ("xroute=/a", None),  # anchored on a separator
        ("route=predict", None),  # a route is a path
        ("trace=1", None),
    ],
)
def test_route_of_reads_both_separators_and_anchors(attrs, route):
    assert route_of(attrs) == route


@pytest.mark.parametrize(
    "path,exact",
    [
        ("/v1/chat/completions", "/v1/chat/completions"),
        ("/v1%2Fchat%2Fcompletions", "/v1/chat/completions"),  # decoded once
        ("/pipeline/token-classification", "/pipeline/token-classification"),
        ("/predict/", "/predict/"),  # kept: the allowlist's exact match refuses it later
        ("/%252e%252e/x", "/%2e%2e/x"),  # decoded once only: no '..' appears, and no route matches it
    ],
)
def test_normalize_decodes_once_and_keeps_the_exact_path(path, exact):
    assert normalize(path) == exact


@pytest.mark.parametrize(
    "path",
    ["predict", "/a/../b", "/./a", "/%2e%2e/x", "//v1/models", "/a?b=1", "/a#b", "/a,b", "/a;b", "/a b", "/a\\b", "/café"],
)
def test_normalize_refuses_paths_that_could_mean_another_path(path):
    with pytest.raises(RouteError) as e:
        normalize(path)
    assert e.value.code == "bad-route"


def test_with_route_writes_route_first_and_commas():
    assert with_route("/v1/chat/completions") == "route=/v1/chat/completions"
    assert with_route("/predict", "trace=1; route=/old") == "route=/predict,trace=1"
    assert with_route("/predict", "a=1,b=2") == "route=/predict,a=1,b=2"
    assert route_of(with_route("/v1/rerank", "a=1")) == "/v1/rerank"


def test_with_route_refuses_long_or_non_ascii_attributes():
    with pytest.raises(RouteError) as e:
        with_route("/predict", "x=" + "y" * 1100)
    assert e.value.code == "bad-attributes"
    with pytest.raises(RouteError):
        with_route("/predict", "x=é")


def test_uses_semicolons_spots_the_old_separator_only():
    assert uses_semicolons("route=/predict;trace=1")
    assert not uses_semicolons("route=/predict,trace=1")
    assert not uses_semicolons(None)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_routes.py -v`
Expected: collection error, `ModuleNotFoundError: No module named 'gpubox.serve_runtime'`.

- [ ] **Step 3: Create `src/gpubox/serve_runtime/__init__.py`**

```python
"""gpubox's contract runtime (task-endpoints study 6.2): the route grammar, the contract, error envelopes and the Ray
request path. gpubox imports it as `gpubox.serve_runtime`; `gpubox init` copies it into Ray apps as `app/gpubox_serve/`,
so every module uses relative imports and needs only the standard library, starlette and jsonschema (all in the pinned
Ray image, docs/spikes/ds/a-freeze-ray-cpu.json)."""

RUNTIME_VERSION = "1"
```

- [ ] **Step 4: Create `src/gpubox/serve_runtime/routes.py`**

```python
"""The `route=` grammar (task-endpoints study 2.3), shared by gpubox's local proxy, `gpubox invoke`, the snippets and
the Ray contract runtime.

Writers put `route=<path>` first and join any other attributes with `,`, the separator AWS's vLLM and vLLM-Omni
SageMaker images read (`route=(/[^\\s,]+)` in scripts/docker/vllm/sagemaker_serve.py). The reader anchors on a separator,
so `xroute=/a` doesn't match, and also stops at `;`, gpubox's separator until 2026-10-13, so older files still work.
"""

from __future__ import annotations

import re
from urllib.parse import unquote

ROUTE_RE = re.compile(r"(?:^|[,;\s])route=(/[^\s,;]+)")
SEPARATOR = ","
ATTRS_MAX = 1024  # InvokeEndpoint's CustomAttributes: at most 1024 printable ASCII characters
PATH_MAX = 256
_FORBIDDEN = "?#,;\\"


class RouteError(ValueError):
    """A route gpubox can't send or serve. `code` is bad-route (the path) or bad-attributes (the whole string)."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code, self.detail = code, detail


def route_of(custom_attributes: str | None) -> str | None:
    """The route a CustomAttributes string names, as written (normalize before comparing), or None."""
    m = ROUTE_RE.search(custom_attributes or "")
    return m.group(1) if m else None


def normalize(path: str) -> str:
    """The exact path an allowlist compares: percent-decoded once. Refused when it could name another path or holds
    what a separator, a query or a shell would read differently."""
    decoded = unquote(path)
    segments = decoded.split("/")[1:]
    if (
        not decoded.startswith("/")
        or len(decoded) > PATH_MAX
        or "//" in decoded
        or any(c in decoded for c in _FORBIDDEN)
        or any(s in {".", ".."} for s in segments)
        or not all("!" <= c <= "~" for c in decoded)
    ):
        raise RouteError(
            "bad-route",
            f"{path!r} isn't a route gpubox can send: one /-separated path of printable ASCII, with no '.' or '..' "
            "segment, '//', '?', '#', ',', ';', '\\' or space",
        )
    return decoded


def with_route(route: str, other: str | None = None) -> str:
    """CustomAttributes with `route=<path>` first, then `other`'s attributes (any route= in it dropped), joined by
    `,`."""
    path = normalize(route)
    kept = [p.strip() for p in re.split(r"[,;]", other or "") if p.strip() and p.split("=", 1)[0].strip() != "route"]
    attrs = SEPARATOR.join([f"route={path}", *kept])
    if len(attrs) > ATTRS_MAX or not all(" " <= c <= "~" for c in attrs):
        raise RouteError("bad-attributes", f"CustomAttributes must be at most {ATTRS_MAX} printable ASCII characters")
    return attrs


def uses_semicolons(custom_attributes: str | None) -> bool:
    """True for a string that joins attributes with ';', which AWS's vLLM image would read as part of the path."""
    return ";" in (custom_attributes or "")
```

- [ ] **Step 5: Run the test to see it pass**

Run: `uv run --group dev pytest tests/unit/test_routes.py -v`
Expected: 30 passed.

- [ ] **Step 6: Use the writer in `src/gpubox/invoke/sagemaker.py`.** Replace:

```python
def route_attributes(route: str | None) -> str | None:
    return f"route={route}" if route else None
```

with:

```python
def route_attributes(route: str | None) -> str | None:
    """`route=<route>` in the grammar every engine reads (serve_runtime.routes), or None for no route."""
    if not route:
        return None
    try:
        return with_route(route)
    except RouteError as e:
        raise GpuboxError("invoke", "bad-request", e.detail, "pass a route like /v1/chat/completions") from e
```

and add `from gpubox.serve_runtime.routes import RouteError, with_route` to its imports. Delete the module's own `with_route(attrs, route)`. It joins with `"; "` and puts the route last. `routes.with_route(route, other)` replaces it, route first, `,`-joined.

- [ ] **Step 7: Keep `[invoke]`'s other attributes on `gpubox invoke --route`.** In `src/gpubox/cli.py`, in `invoke`, drop `with_route` from the `from gpubox.invoke.sagemaker import ...` line, add `from gpubox.serve_runtime.routes import RouteError, with_route` beside it, and replace:

```python
        attrs = with_route(defaults.custom_attributes, route) if route else (defaults.custom_attributes or "")
```

with:

```python
        try:
            attrs = with_route(route, defaults.custom_attributes) if route else (defaults.custom_attributes or "")
        except RouteError as e:
            raise GpuboxError("invoke", "bad-request", e.detail, "pass a route like /predict to --route") from e
```

In `tests/unit/test_invoke_sagemaker_paths.py`, change `test_route_replaces_only_the_route_pair_of_the_apps_custom_attributes` to import `from gpubox.serve_runtime.routes import with_route`, call `with_route("/v1/x", attrs)`, and expect the new grammar: `(None, "route=/v1/x")`, `("", "route=/v1/x")`, `("route=/predict", "route=/v1/x")`, `("trace=on; route=/predict; lang=en", "route=/v1/x,trace=on,lang=en")`, `("trace=on", "route=/v1/x,trace=on")`, `("route = /predict ;trace=on", "route=/v1/x,trace=on")` (`with_route` replaces any pair whose key is `route`, spaced or not).

- [ ] **Step 8: Check a route in `[invoke] custom_attributes` when gpubox.toml loads.** In `src/gpubox/config.py`, at the end of `_invoke` before `return InvokeConfig(`, add:

```python
    attrs = raw.get("custom_attributes")
    if isinstance(attrs, str) and route_of(attrs) is not None:
        try:
            normalize(route_of(attrs) or "")
        except RouteError as e:
            raise _bad(path, f"`invoke.custom_attributes`: {e.detail}") from e
```

and add `from gpubox.serve_runtime.routes import RouteError, normalize, route_of` to the imports.

- [ ] **Step 9: Warn on the old separator at plan.** In `src/gpubox/targets/sagemaker/target.py` `plan_deploy`, after `warnings = []`, add:

```python
    if routes.uses_semicolons((cfg.invoke.custom_attributes if cfg.invoke else None)):
        warnings.append(
            {
                "code": "route-separator",
                "message": "[invoke] custom_attributes joins attributes with ';'; gpubox writes ',' now, and AWS's vLLM "
                "image reads everything up to a ',' as the route: change ';' to ','",
            }
        )
```

with `from gpubox.serve_runtime import routes` in the imports.

- [ ] **Step 10: The skeleton and the GLiNER2 fixture read the same grammar.** In `src/gpubox/templates/apps/skeleton/deployment.py`, replace:

```python
def route_of(custom_attributes: str) -> str:
    parts = dict(p.strip().split("=", 1) for p in custom_attributes.split(";") if "=" in p)
    return parts.get("route", "") or DEFAULT_ROUTE
```

with:

```python
ROUTE_RE = re.compile(r"(?:^|[,;\s])route=(/[^\s,;]+)")  # gpubox's grammar: route= first, ',' (';' still read)


def route_of(custom_attributes: str) -> str:
    m = ROUTE_RE.search(custom_attributes or "")
    return m.group(1) if m else DEFAULT_ROUTE
```

and add `import re` to its imports. In `tests/fixtures/apps/gliner2/deployment.py`, replace `_route` with:

```python
ROUTE_RE = re.compile(r"(?:^|[,;\s])route=(/[^\s,;]+)")  # gpubox's route grammar (task-endpoints study 2.3)


def _route(custom_attributes: str) -> str:
    m = ROUTE_RE.search(custom_attributes or "")
    return m.group(1) if m else "/predict"
```

and add `import re`. (Task 15 moves the skeleton onto `gpubox_serve`. This step keeps every reader the same until then.)

- [ ] **Step 11: Extend the skeleton's and the fixture's tests.** In `tests/unit/test_skeleton.py`, add these cases to the `test_route_comes_from_custom_attributes` parametrize list:

```python
        ("route=/v1/embeddings,trace=1", "/v1/embeddings"),
        ("xroute=/a", "/predict"),
```

and in `tests/unit/test_gliner2_fixture.py` add:

```python
def test_the_fixture_reads_gpuboxs_route_grammar():
    route = _template_function("_route")
    assert route("route=/predict,trace=x") == "/predict"
    assert route("a=1; route=/predict") == "/predict"
    assert route("") == "/predict"
```

(`_template_function` compiles one function alone, so give it the regex. Change `_template_function` to compile `ROUTE_RE`'s assignment and `import re` with the function. To do that, keep the `ast.Import` and `ast.ImportFrom` nodes for `re`, and the `ast.Assign` nodes whose target is `ROUTE_RE`.) In `tests/unit/test_invoke_sagemaker_paths.py` add:

```python
def test_route_attributes_write_the_grammar_and_refuse_bad_paths():
    from gpubox.errors import GpuboxError
    from gpubox.invoke.sagemaker import route_attributes

    assert route_attributes("/v1/chat/completions") == "route=/v1/chat/completions"
    assert route_attributes(None) is None
    with pytest.raises(GpuboxError) as e:
        route_attributes("/a/../b")
    assert e.value.code == "bad-request"
```

- [ ] **Step 12: Run the suites**

Run: `make lint && make test`
Expected: both pass. `tests/unit/test_routes.py` 30 passed. `serve_runtime/routes.py` at 100% lines.

- [ ] **Step 13: Commit (main session)**

```bash
git add src/gpubox/serve_runtime src/gpubox/invoke/sagemaker.py src/gpubox/cli.py src/gpubox/config.py \
  src/gpubox/targets/sagemaker/target.py src/gpubox/templates/apps/skeleton/deployment.py \
  tests/fixtures/apps/gliner2/deployment.py tests/unit/test_routes.py tests/unit/test_skeleton.py \
  tests/unit/test_gliner2_fixture.py tests/unit/test_invoke_sagemaker_paths.py
git commit -m "feat(routes): one route= grammar: route first, comma-separated, ';' still read (study 2.3)"
```

---

### Task 2: Engine pins, local image probes (spike R0), capability data

The vLLM and TEI presets need facts gpubox must never guess. Each image's facts are its digest, its engine version, and the architectures and model types it serves. gpubox also needs the tool parsers, the reasoning parsers and the CLI flags the image has. It needs to know which POST routes the AWS `route=` middleware can reach, and whether the vLLM image wires that middleware. This task extracts these facts from the pinned images and from the engines' sources at their pinned versions. It commits them as vendored data, and it makes the lock record family and version. It costs $0. Public ECR reads are anonymous. One read-only `ecr:DescribeImages` call resolves the TEI CUDA tag. The script probes the vLLM image locally under `--network none`.

**Files:**
- Create: `scripts/probe_engines.py`, `src/gpubox/engines/__init__.py`, `src/gpubox/engines/vllm.json`, `src/gpubox/engines/tei.json`, `tests/unit/test_engines_lock.py`, `tests/integration/hub/test_engine_capabilities.py`, `docs/spikes/te/r0.json` (written by the script)
- Modify: `src/gpubox/engines.lock.json` (v2), `src/gpubox/targets/sagemaker/images.py`, `tests/unit/test_images.py` (`AMIS` gains `vllm` and `tei-cuda`), `tests/unit/test_no_model_specific_code.py` (`VENDORED`, `.tmpl` in `TEXT`), `Makefile` (`lint`, `fix-lint` and `format` cover `scripts`), `.ruff.toml` (`scripts/**` per-file ignores), `pyproject.toml` (pyrefly `ignore-missing-imports`)

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `engines.lock.json` v2: every entry has `family` (`ray` | `tei` | `vllm`) and `version`. New keys: `vllm` (AL2023) and `tei-cuda`. `huggingface-vllm` gains `"fallback": true`
  - `images.Engine` gains `family: str`, `version: str` and `fallback: bool`. The module gains `images.variant(family: str, accelerator: str) -> Engine` and `images.FAMILIES: dict[str, dict[str, str]]`. It also gains `images.VLLM_FLOOR = (0, 14, 1)`, `images.version_tuple(v: str) -> tuple[int, ...]` and `images.for_instance(instance_type: str, family: str = "ray") -> Engine`
  - `gpubox.engines.tei() -> TeiCaps` with `.version`, `.model_types(accelerator: str) -> frozenset[str]` and `.remote_code_types` (`frozenset[str]`). `.remote_code_types` holds the model types TEI implements that the Hub library doesn't register. A repo of that type ships its code as `auto_map`, and TEI's own implementation is that code's family. Also `gpubox.engines.vllm() -> VllmCaps` with `.version`, `.generate`, `.pooling`, `.score`, `.multimodal` and `.transcription` (`frozenset[str]` of architectures). It also has `.tool_parsers`, `.reasoning_parsers` and `.flags` (`frozenset[str]` of CLI flags without `--`). It also has `.routes` (`tuple[dict, ...]`: `{method, path, file, condition}`), where `condition` is the `if` test in `routers.py` that registers the route's module, or `"always"`. Last, it has `.middleware` (`bool`) and `.telemetry_opt_out` (`str`, the env var the image's telemetry script reads, or `""`)

- [ ] **Step 1: Write the failing unit test `tests/unit/test_engines_lock.py`**

```python
"""engines.lock.json v2 and the capability data extracted from the pinned images (Task 2): what the presets rely on."""

from gpubox import engines
from gpubox.targets.sagemaker import images

# Routes the AWS route= middleware may reach on the pinned vLLM image, by the condition in vLLM's routers.py that
# registers them (vllm.json's `condition`, read from the source, never from a decorator scan alone). A new POST route,
# or a known one under a new condition, fails here until a human reviews it.
INFERENCE_POST = {
    "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/rerank", "/v2/rerank", "/rerank", "/score",
    "/v1/score", "/pooling", "/classify", "/tokenize", "/detokenize", "/v1/audio/transcriptions",
    "/v1/audio/translations", "/v1/responses", "/v1/messages", "/invocations", "/v1/responses/{response_id}/cancel",
}
# Registered with no gate for every model that generates (or renders), and not inference: reachable by any direct
# invoker (snippets B and S, Lambda, CI) through route=. /scale_elastic_ep with a valid body drains requests
# (drain_timeout 120 s). The set the human reviews as decision D2 (plan "Human decisions"). Step 4 adds the render,
# derender and token-in/token-out generate paths exactly as vllm.json lists them for the pinned image.
REVIEWED_ALWAYS_ON = {"/scale_elastic_ep", "/is_scaling_elastic_ep"}
# Conditions gpubox never turns on: dev mode, runtime LoRA, a profiler, fault tolerance (engine_env.FORBIDDEN_ENV and
# engine_args.FORBIDDEN refuse each).
NEVER_ENABLED = ("VLLM_SERVER_DEV_MODE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING", "profiler", "enable_fault_tolerance")


def test_every_engine_is_digest_pinned_with_family_and_version():
    for key, e in images.lock()["sagemaker"].items():
        assert images.DIGEST_URI.match(e["uri"]), key
        assert e["family"] in images.FAMILIES and e["version"], key
        assert (e["accelerator"] == "gpu") == bool(e["ami"]), key


def test_the_vllm_preset_is_the_al2023_image_above_the_ssrf_floor():
    e = images.variant("vllm", "gpu")
    assert e.key == "vllm" and e.tag == "server-sagemaker-cuda-v2.6"
    assert e.uri.endswith("@sha256:64fa565e864edb53c376b754bd3813935a78298edc1b9ed940d052bda7c63c4f")
    assert e.ami == "al2023-ami-sagemaker-inference-gpu-4-1"
    assert images.version_tuple(e.version) >= images.VLLM_FLOOR
    assert engines.vllm().version == e.version and engines.vllm().middleware


def test_families_resolve_by_accelerator_and_refuse_what_they_lack():
    from gpubox.errors import GpuboxError

    assert images.variant("tei", "cpu").key == "tei-cpu" and images.variant("tei", "gpu").key == "tei-cuda"
    assert images.variant("ray", "gpu").key == "ray-cuda"
    try:
        images.variant("vllm", "cpu")
    except GpuboxError as e:
        assert e.code == "engine-needs-gpu"
    else:
        raise AssertionError("vllm has no CPU variant")
    assert images.lock()["sagemaker"]["huggingface-vllm"]["fallback"] is True


def test_tei_model_types_follow_its_backends():
    tei = engines.tei()
    assert tei.version == images.variant("tei", "cpu").version == "1.9.4"
    assert {"bert", "xlm-roberta", "distilbert", "mpnet", "modernbert"} <= tei.model_types("cpu")
    assert {"mistral", "qwen2"} <= tei.model_types("gpu") - tei.model_types("cpu")  # CUDA-only in TEI's candle


def test_vllm_capabilities_hold_what_the_presets_use():
    v = engines.vllm()
    assert {"Qwen3ForCausalLM", "Idefics3ForConditionalGeneration"} <= v.generate | v.multimodal
    assert {"max-model-len", "gpu-memory-utilization", "served-model-name", "runner", "hf-overrides"} <= v.flags
    assert "hermes" in v.tool_parsers


def test_every_reachable_post_route_is_inference_or_reviewed():
    reachable = {
        r["path"]: r["condition"]
        for r in engines.vllm().routes
        if r["method"] == "POST" and not any(flag in r["condition"] for flag in NEVER_ENABLED)
    }
    unexpected = set(reachable) - INFERENCE_POST - REVIEWED_ALWAYS_ON
    assert not unexpected, f"vLLM POST routes reachable through route=: review them with the human: {unexpected}"
    assert REVIEWED_ALWAYS_ON <= set(reachable), "a reviewed always-on route moved: re-read routers.py"


def test_every_route_records_where_it_is_registered():
    assert all(r["condition"] for r in engines.vllm().routes)
    assert any(r["condition"] == "always" for r in engines.vllm().routes)


def test_transcription_and_tei_remote_code_families_are_data():
    assert engines.vllm().transcription  # architectures whose class implements SupportsTranscription
    assert engines.tei().remote_code_types <= engines.tei().model_types("gpu")
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_engines_lock.py -v`
Expected: collection error, `ModuleNotFoundError: No module named 'gpubox.engines'`.

- [ ] **Step 3: Create `scripts/probe_engines.py`**

```python
"""Pins and capability data for the vLLM and TEI presets (task-endpoints plan Task 2, spike R0). $0: anonymous
public-ECR reads, one optional read-only ecr:DescribeImages for the TEI CUDA tag, and local `docker run --network none`
probes of the pinned vLLM image. Never writes to AWS.

  uv run --group dev --group spike --group models python scripts/probe_engines.py write [--tei-cuda]   # refresh
  uv run --group dev --group spike --group models python scripts/probe_engines.py check                # diff

`write` refreshes src/gpubox/engines/{vllm,tei}.json and docs/spikes/te/r0.json; with --tei-cuda it also resolves the TEI
CUDA DLC's digest for TEI 1.9.4 (read-only, with GPUBOX_AWS_RO_PROFILE from .env, through tests.testenv's AWS config
files) and prints the lock entry to add. The models group gives the Hub library's registered model types, which
separate TEI's own implementations of remote-code families from its stock ones.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # tests.testenv: the .env and AWS config files the tests use (a worktree searches up)
LOCK = REPO / "src/gpubox/engines.lock.json"
OUT = REPO / "src/gpubox/engines"
EVIDENCE = REPO / "docs/spikes/te/r0.json"
PUBLIC = "https://public.ecr.aws"
MEDIA = (
    "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json"
)
VLLM_REPO = "deep-learning-containers/vllm"
TEI_TAG = "v1.9.4"
TEI_RAW = f"https://raw.githubusercontent.com/huggingface/text-embeddings-inference/{TEI_TAG}"
TEI_SOURCES = ("backends/candle/src/lib.rs", "router/src/lib.rs", "router/src/http/server.rs")
ROUTE_DECORATOR = re.compile(r"@(?:router|app)\.(get|post|put|delete)\(\s*[\"']([^\"']+)[\"']")
PARSER_REGISTER = re.compile(r"register_module\(\s*\[?\s*[\"']([\w.-]+)[\"']")
PARSER_NAMES = re.compile(r"[\"']([\w.-]+)[\"']")


def _get(url: str, headers: dict | None = None) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120) as r:  # noqa: S310  fixed https URLs
        return r.read()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def public_config(repo: str, digest: str) -> dict:
    """The image config of a public-ECR digest (anonymous token): labels, env, entrypoint; and the manifest's sha256."""
    token = json.loads(_get(f"{PUBLIC}/token/?scope=repository:{repo}:pull"))["token"]
    auth = {"Authorization": f"Bearer {token}", "Accept": MEDIA}
    raw = _get(f"{PUBLIC}/v2/{repo}/manifests/{digest}", auth)
    manifest = json.loads(raw)
    config = json.loads(_get(f"{PUBLIC}/v2/{repo}/blobs/{manifest['config']['digest']}", auth))
    c = config.get("config", {})
    return {
        "manifest_sha256": "sha256:" + sha256(raw),
        "labels": c.get("Labels") or {},
        "env": dict(e.split("=", 1) for e in c.get("Env") or []),
        "entrypoint": c.get("Entrypoint"),
        "compressed_bytes": sum(layer["size"] for layer in manifest.get("layers", [])),
    }


def label_version(labels: dict, framework: str) -> str:
    """`com.amazonaws.ml.engines.sagemaker.dlc.framework.<framework>.0-30-0` -> `0.30.0`."""
    prefix = f"com.amazonaws.ml.engines.sagemaker.dlc.framework.{framework}."
    found = [k[len(prefix) :] for k in labels if k.startswith(prefix)]
    if len(found) != 1:
        raise SystemExit(f"expected one {prefix}* label, found {found}")
    return found[0].replace("-", ".")


def docker(*args: str, check: bool = True) -> str:
    exe = shutil.which("docker") or "docker"
    return subprocess.run([exe, *args], capture_output=True, text=True, check=check, timeout=3600).stdout


def copy_tree(image: str, inside: str, dest: Path) -> None:
    """`docker create` + `docker cp`: no process of the image runs."""
    cid = docker("create", image).strip()
    try:
        docker("cp", f"{cid}:{inside}", str(dest))
    finally:
        docker("rm", "-f", cid)


def vllm_package_dir(image: str) -> str:
    """Where the image's vllm package lives, found without importing vllm (no GPU, no network)."""
    code = 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])'
    out = docker("run", "--rm", "--network", "none", "--entrypoint", "python3", image, "-c", code)
    return out.strip().splitlines()[-1]


def registry_archs(registry_py: str) -> dict[str, list[str]]:
    """vLLM's model registry dicts, read with ast (no import): `_TEXT_GENERATION_MODELS` and the rest."""
    tree = ast.parse(registry_py)
    out: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Dict):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            name = getattr(target, "id", "")
            if name.endswith("_MODELS"):
                out[name] = sorted(k.value for k in node.value.keys if isinstance(k, ast.Constant))
    return out


def lazy_parser_names(init_py: str) -> set[str]:
    """Parser names a package registers lazily from a top-level dict (`{"hermes": ("module", "Class"), ...}`)."""
    names: set[str] = set()
    for node in ast.parse(init_py).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            if "PARSER" in getattr(node.targets[0], "id", "").upper():
                names.update(k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str))
    return names


def dataclass_fields(source: str, cls: str) -> list[str]:
    """Field names of a dataclass in source (EngineArgs, FrontendArgs): vLLM 0.30 generates its CLI flags from them."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return [s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
    return []


def route_conditions(pkg: Path) -> dict[str, str]:
    """Each module that registers routes -> the `if` tests on the way to it, read from the source of
    vllm/entrypoints/launchers/api_server/routers.py's register_api_routers and every register_*/attach_router function
    it calls (nested tests join with " and "; none is "always"). A decorator scan alone can't tell a dev-mode route
    from an always-on one, and spike V's 4xx can't either (a live route rejects an empty body too)."""
    found: dict[str, str] = {}

    def module_file(mod: str) -> Path:
        base = pkg.parent / Path(*mod.split("."))
        return base.with_suffix(".py") if base.with_suffix(".py").exists() else base / "__init__.py"

    def walk(path: Path, func: str, conds: tuple[str, ...], seen: set) -> None:
        if (path, func) in seen or not path.exists():
            return
        seen.add((path, func))
        tree = ast.parse(path.read_text(errors="replace"))
        target = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func), None)
        if target is None:
            return

        def visit(stmts, here: tuple[str, ...]) -> None:
            for s in stmts:
                if isinstance(s, ast.If):
                    visit(s.body, (*here, ast.unparse(s.test)))
                    visit(s.orelse, (*here, f"not ({ast.unparse(s.test)})"))
                elif isinstance(s, ast.ImportFrom) and s.module:
                    mod = s.module if s.level == 0 else ".".join([*path.relative_to(pkg.parent).with_suffix("").parts[: -s.level], s.module])
                    found.setdefault(mod, " and ".join(here) or "always")
                    for alias in s.names:
                        walk(module_file(mod), alias.name, here, seen)

        visit(target.body, conds)

    walk(pkg / "entrypoints/launchers/api_server/routers.py", "register_api_routers", (), set())
    return found


def transcription_archs(pkg: Path, registry: dict[str, list[str]]) -> list[str]:
    """Architectures whose model class subclasses SupportsTranscription (ast, no import)."""
    classes = set()
    for py in (pkg / "model_executor/models").glob("*.py"):
        for node in ast.parse(py.read_text(errors="replace")).body:
            if isinstance(node, ast.ClassDef) and any(ast.unparse(b).endswith("SupportsTranscription") for b in node.bases):
                classes.add(node.name)
    every = {a for archs in registry.values() for a in archs}
    return sorted(classes & every)


def probe_vllm(lock: dict) -> tuple[dict, dict]:
    entry = lock["sagemaker"]["vllm"]
    digest = entry["uri"].split("@", 1)[1]
    cfg = public_config(VLLM_REPO, digest)
    if cfg["manifest_sha256"] != digest:
        raise SystemExit(f"public ECR's vllm manifest is {cfg['manifest_sha256']}, the lock pins {digest}")
    image = f"public.ecr.aws/{VLLM_REPO}@{digest}"
    docker("pull", image)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        pkg = vllm_package_dir(image)
        for f in ("sagemaker_serve.py", "sagemaker_args.py", "sagemaker_entrypoint.sh", "bash_telemetry.sh"):
            try:
                copy_tree(image, f"/usr/local/bin/{f}", t / f)
            except subprocess.CalledProcessError:  # not in this image: recorded as absent below
                pass
        copy_tree(image, pkg, t / "vllm")
        files = {p: (t / p).read_text(errors="replace") for p in ("sagemaker_serve.py", "sagemaker_entrypoint.sh")
                 if (t / p).exists()}
        telemetry = (t / "bash_telemetry.sh").read_text(errors="replace") if (t / "bash_telemetry.sh").exists() else ""
        archs = registry_archs((t / "vllm/model_executor/models/registry.py").read_text())
        transcription = transcription_archs(t / "vllm", archs)
        conditions = route_conditions(t / "vllm")
        routes = []
        for py in sorted((t / "vllm/entrypoints").rglob("*.py")):
            module = ".".join(py.relative_to(t).with_suffix("").parts).removesuffix(".__init__")
            # the module's own condition, else its nearest registered parent's; never imported: never served
            owner = next((m for m in sorted(conditions, key=len, reverse=True) if module == m or module.startswith(m + ".")), None)
            condition = conditions[owner] if owner else "unregistered"
            for method, path in ROUTE_DECORATOR.findall(py.read_text(errors="replace")):
                routes.append({"method": method.upper(), "path": path, "file": py.relative_to(t).as_posix(),
                               "condition": condition})
        tool, reasoning = set(), set()
        for sub, names in (("tool_parsers", tool), ("reasoning", reasoning)):
            for py in (t / "vllm").rglob("*.py"):
                if f"/{sub}/" in py.as_posix() or py.parent.name == sub:
                    text = py.read_text(errors="replace")
                    for m in re.finditer(r"register_(?:lazy_)?module\(([^)]*)\)", text):
                        names.update(PARSER_NAMES.findall(m.group(1))[:1])  # the first string is the parser's name
                    if py.name == "__init__.py":
                        names.update(lazy_parser_names(text))
        arg_utils = (t / "vllm/engine/arg_utils.py").read_text()
        cli_args = (t / "vllm/entrypoints/openai/cli_args.py").read_text()
        flags = sorted({f.replace("_", "-") for f in dataclass_fields(arg_utils, "EngineArgs")
                        + dataclass_fields(cli_args, "FrontendArgs")})
    serve = files.get("sagemaker_serve.py", "")
    entry_sh = files.get("sagemaker_entrypoint.sh", "")
    opt_out = next(iter(re.findall(r"\b(OPT_OUT_TRACKING)\b", telemetry)), "")
    caps = {
        "v": 1,
        "version": label_version(cfg["labels"], "vllm-server"),
        "image": entry["uri"],
        "source": f"{image}: vllm/model_executor/models/registry.py, vllm/entrypoints/**, vllm/engine/arg_utils.py",
        "sha256": sha256(json.dumps([archs, routes, flags], sort_keys=True).encode()),
        "architectures": {
            "generate": archs.get("_TEXT_GENERATION_MODELS", []),
            "pooling": archs.get("_EMBEDDING_MODELS", []),
            "score": archs.get("_CROSS_ENCODER_MODELS", []),
            "multimodal": archs.get("_MULTIMODAL_MODELS", []),
            "transcription": transcription,
        },
        "tool_parsers": sorted(tool),
        "reasoning_parsers": sorted(reasoning),
        "flags": flags,
        "routes": sorted(routes, key=lambda r: (r["path"], r["method"])),
        "middleware": "SageMakerRouteMiddleware" in serve and "--middleware sagemaker_serve" in entry_sh,
        "middleware_regex": next(iter(re.findall(r're\.search\(r"([^"]+)"', serve)), ""),
        "telemetry_opt_out": opt_out,
    }
    evidence = {"vllm": {"digest": digest, "public_manifest_matches": True, **{k: cfg[k] for k in
                ("entrypoint", "compressed_bytes")}, "env": cfg["env"], "version": caps["version"],
                "middleware": caps["middleware"], "middleware_regex": caps["middleware_regex"],
                "telemetry_opt_out": opt_out, "dev_mode_in_image_env": "VLLM_SERVER_DEV_MODE" in cfg["env"]}}
    return caps, evidence


def tei_model_types() -> dict:
    """TEI's `enum Config` (serde renames) and the arms that refuse a model type on CPU, at the pinned tag."""
    lib = _get(f"{TEI_RAW}/{TEI_SOURCES[0]}").decode()
    enum = re.search(r"enum Config \{(.*?)\n\}", lib, re.S)
    if not enum:
        raise SystemExit("TEI's enum Config wasn't found")
    names, rename = {}, None
    for raw_line in enum.group(1).splitlines():
        line = raw_line.strip()
        r = re.search(r'rename\(deserialize = "([^"]+)"\)|rename = "([^"]+)"|alias = "([^"]+)"', line)
        if r:
            rename = next(g for g in r.groups() if g)
            if "alias" in line:
                names.setdefault("_alias", []).append(rename)
                rename = None
            continue
        v = re.match(r"(\w+)\(", line)
        if v:
            variant = v.group(1)
            kebab = re.sub(r"(?<!^)(?=[A-Z])", "-", variant).lower()
            names[variant] = rename or kebab
            rename = None
    aliases = names.pop("_alias", [])
    cpu_refused = set(re.findall(r"\(Config::(\w+)\(_\), Device::Cpu \| Device::Metal\(_\)\) => Err", lib))
    every = set(names.values()) | set(aliases)
    cpu = {t for v, t in names.items() if v not in cpu_refused}
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES  # the models group (transformers 5.19)

    return {
        "v": 1,
        "version": TEI_TAG.lstrip("v"),
        "source": f"{TEI_RAW}/{TEI_SOURCES[0]}",
        "sha256": sha256(lib.encode()),
        "model_types": {"cpu": sorted(cpu | ({"new"} if "gte" in cpu else set())), "gpu": sorted(every)},
        # TEI's own implementations of model types the Hub library doesn't register: their repos ship the code as
        # auto_map, and TEI runs that family natively (select._tei serves auto_map repos only of these types)
        "remote_code_types": sorted(every - set(CONFIG_MAPPING_NAMES)),
    }


def tei_cuda_digest() -> dict:
    """The TEI 1.9.4 CUDA DLC in AWS's registry, read-only with GPUBOX_AWS_RO_PROFILE (never written), through the
    AWS config and credentials files the tests use (tests.testenv: GPUBOX_AWS_CONFIG_FILE, else AWS_CONFIG_FILE)."""
    from tests.spike import sm

    s = sm.session(read_only=True)  # the identity-pinned read-only session (account checked against .env)
    ecr = s.client("ecr")
    found = []
    for page in ecr.get_paginator("describe_images").paginate(registryId="683313688378", repositoryName="tei"):
        for d in page["imageDetails"]:
            tags = d.get("imageTags") or []
            if any("tei1.9.4-gpu" in t for t in tags):
                found.append({"digest": d["imageDigest"], "tags": sorted(tags), "pushed": str(d["imagePushedAt"])})
    if not found:
        raise SystemExit("no tei1.9.4-gpu tag in 683313688378/tei")
    return max(found, key=lambda d: d["pushed"])


def write(tei_cuda: bool) -> None:
    lock = json.loads(LOCK.read_text())
    vllm_caps, evidence = probe_vllm(lock)
    tei_caps = tei_model_types()
    (OUT / "vllm.json").write_text(json.dumps(vllm_caps, indent=1, sort_keys=True) + "\n")
    (OUT / "tei.json").write_text(json.dumps(tei_caps, indent=1, sort_keys=True) + "\n")
    evidence["tei"] = {"source_sha256": tei_caps["sha256"], "model_types": tei_caps["model_types"]}
    if tei_cuda:
        evidence["tei_cuda"] = tei_cuda_digest()
        print(json.dumps(evidence["tei_cuda"], indent=2))
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


def check() -> int:
    """Re-derive the TEI data from its pinned source and the vLLM version from the image label; exit 1 on drift."""
    drift = []
    tei = json.loads((OUT / "tei.json").read_text())
    if tei_model_types()["model_types"] != tei["model_types"]:
        drift.append("tei.json model_types")
    lock = json.loads(LOCK.read_text())
    digest = lock["sagemaker"]["vllm"]["uri"].split("@", 1)[1]
    cfg = public_config(VLLM_REPO, digest)
    if label_version(cfg["labels"], "vllm-server") != json.loads((OUT / "vllm.json").read_text())["version"]:
        drift.append("vllm.json version")
    print("drift: " + ", ".join(drift) if drift else "no drift")
    return 1 if drift else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "write":
        write("--tei-cuda" in sys.argv)
    elif cmd == "check":
        raise SystemExit(check())
    else:
        raise SystemExit(__doc__)
```

The route inventory is a source scan. It lists every decorated route in the package, the gated ones included. Each route carries the registration condition that `route_conditions` read from `routers.py`. Task 3 then checks through the real middleware that the gated ones are absent (404), and what the always-on ones do.

- [ ] **Step 4: Run the probe**

Run: `uv run --group dev --group spike --group models python scripts/probe_engines.py write --tei-cuda`
Expected: the script writes `src/gpubox/engines/vllm.json`, `src/gpubox/engines/tei.json` and `docs/spikes/te/r0.json`. It pulls the vLLM image once (9.9 GB compressed). It prints the TEI CUDA entry, for example `{"digest": "sha256:…", "tags": ["2.0.1-tei1.9.4-gpu-py310-cu122-ubuntu22.04", …]}`. Check `r0.json`: `vllm.version` is `0.30.0`, `middleware` is `true`, `dev_mode_in_image_env` is `false`, `middleware_regex` is `route=(/[^\s,]+)`. If `middleware` is `false`, stop. The pinned image then routes by body shape only, and Tasks 3, 8 and 10 must send no `route=` to vLLM. Record that in `docs/progress.md` and ask the human. Then read `vllm.json`'s routes that aren't in `INFERENCE_POST` and whose `condition` is `always`, or names only `supported_tasks` or `args` other than the `NEVER_ENABLED` flags. Write them into the test's `REVIEWED_ALWAYS_ON` exactly as listed: the render, derender and generate paths, beside the two elastic EP ones. Copy the list into the D2 question for the human (plan "Human decisions"). Check `architectures.transcription` holds `WhisperForConditionalGeneration`-like entries (a non-empty set). Check `tei.json`'s `remote_code_types` holds TEI's `new` (GTE) and `nomic_bert` families.

- [ ] **Step 5: Pin the TEI CUDA image to the AMI spike V runs.** Spike V runs vLLM and TEI CUDA on one endpoint config. So the pair production renders must be the pair the spike tests. `tei-cuda` gets `al2023-ami-sagemaker-inference-gpu-4-1`, the vLLM image's AMI, when the image's CUDA runs on that AMI's driver. Newer drivers run older CUDA user-space. Check it: with the digest from Step 4, read the image config (read-only) and its `NVIDIA_REQUIRE_CUDA`:

```bash
set -a; . ./.env; set +a
export AWS_CONFIG_FILE="$(uv run --group dev python -c 'from tests import testenv; print(testenv.aws_config())')"
export AWS_SHARED_CREDENTIALS_FILE="$(uv run --group dev python -c 'from tests import testenv; print(testenv.aws_credentials_file())')"
aws ecr batch-get-image --registry-id 683313688378 --repository-name tei \
  --image-ids imageDigest=<digest from step 4> --profile "$GPUBOX_AWS_RO_PROFILE" --region us-east-1 \
  --query 'images[0].imageManifest' --output text > /tmp/tei-cuda-manifest.json
```

Read the config digest from the manifest, fetch it with `aws ecr get-download-url-for-layer --layer-digest <config digest>` and `curl`, and take `NVIDIA_REQUIRE_CUDA` from its `config.Env`. If its CUDA major is 12 or 13 (gpu-4-1's driver supports both), pin gpu-4-1. If not, stop and ask: the spike would need a second endpoint config for TEI. Add the evidence to `docs/spikes/te/r0.json` under `tei_cuda` (`nvidia_require_cuda`, `ami`).

- [ ] **Step 6: Write `src/gpubox/engines.lock.json` v2.** Replace the file with (the `tei-cuda` digest, tag and AMI from Steps 4 and 5):

```json
{
  "v": 2,
  "as_of": "<today's date>",
  "region": "us-east-1",
  "source": "Ray, TEI CPU and HF vLLM digests from M0 (tests/spike/images.json). vllm is AWS's AL2023 vLLM SageMaker DLC that passed M0 (j); its version is the image label com.amazonaws.ml.engines.sagemaker.dlc.framework.vllm-server.0-30-0. tei-cuda was resolved read-only by scripts/probe_engines.py (docs/spikes/te/r0.json). huggingface-vllm is the documented fallback and is never selected. The engine is chosen by task and goal (contracts/select.py), the variant by the instance's accelerator (images.variant).",
  "sagemaker": {
    "ray-cpu": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/ray@sha256:1034b43dc77db55e45752be37ba487e1feb0d4ed7c5ab700ed28dded9aa4cb2d",
                "tag": "serve-ml-sagemaker-cpu-v1.5.0", "family": "ray", "version": "2.59.0", "accelerator": "cpu", "ami": null},
    "ray-cuda": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/ray@sha256:751de62bdcd8e76b39452dd5ef5bd3eb165ce9f22b202cb78378fc4d1ff1e343",
                 "tag": "serve-ml-sagemaker-cuda-v1.5.0", "family": "ray", "version": "2.59.0", "accelerator": "gpu",
                 "ami": "al2-ami-sagemaker-inference-gpu-3-1"},
    "vllm": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/vllm@sha256:64fa565e864edb53c376b754bd3813935a78298edc1b9ed940d052bda7c63c4f",
             "tag": "server-sagemaker-cuda-v2.6", "family": "vllm", "version": "0.30.0", "accelerator": "gpu",
             "ami": "al2023-ami-sagemaker-inference-gpu-4-1", "public_mirror": "public.ecr.aws/deep-learning-containers/vllm"},
    "huggingface-vllm": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-vllm@sha256:9429cd9d17eca19939b054063bf93348b09b04ce22a1d45b6cea72be5e46d782",
                         "tag": "0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04", "family": "vllm", "version": "0.30.0",
                         "accelerator": "gpu", "ami": "al2023-ami-sagemaker-inference-gpu-4-1", "fallback": true},
    "tei-cpu": {"uri": "683313688378.dkr.ecr.us-east-1.amazonaws.com/tei-cpu@sha256:0c2a795db4354fe80f7bb42a50a43c2c9acc3d9d27d6f98315009261368afd54",
                "tag": "2.0.1-tei1.9.4-cpu-py310-ubuntu24.04", "family": "tei", "version": "1.9.4", "accelerator": "cpu", "ami": null},
    "tei-cuda": {"uri": "683313688378.dkr.ecr.us-east-1.amazonaws.com/tei@<digest from step 4>",
                 "tag": "<the 2.0.1-tei1.9.4-gpu tag from step 4>", "family": "tei", "version": "1.9.4", "accelerator": "gpu",
                 "ami": "al2023-ami-sagemaker-inference-gpu-4-1"}
  }
}
```

- [ ] **Step 7: Rewrite `src/gpubox/targets/sagemaker/images.py`**

```python
"""Pinned SageMaker DLC images (`engines.lock.json` v2, deployment spec 3.1). A family (ray, tei, vllm) has one variant
per accelerator; plan picks the family by task and goal (contracts/select.py) and the variant by the instance."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import allowlist

DIGEST_URI = re.compile(r"^\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$")
FAMILIES = {
    "ray": {"cpu": "ray-cpu", "gpu": "ray-cuda"},
    "tei": {"cpu": "tei-cpu", "gpu": "tei-cuda"},
    "vllm": {"gpu": "vllm"},
}
VLLM_FLOOR = (0, 14, 1)  # CVE-2026-24779, the MediaConnector SSRF allowlist bypass, is fixed in 0.14.1


@dataclass(frozen=True)
class Engine:
    key: str
    uri: str
    tag: str
    accelerator: str  # cpu | gpu
    ami: str | None  # InferenceAmiVersion; every GPU image records one (spec section 4)
    family: str = "ray"
    version: str = ""
    fallback: bool = False


@lru_cache(maxsize=1)
def lock() -> dict:
    return json.loads(resources.files("gpubox").joinpath("engines.lock.json").read_text())


def engine(key: str) -> Engine:
    e = lock()["sagemaker"][key]
    return Engine(
        key=key,
        uri=e["uri"],
        tag=e["tag"],
        accelerator=e["accelerator"],
        ami=e["ami"],
        family=e["family"],
        version=e["version"],
        fallback=bool(e.get("fallback")),
    )


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", v)[:3])


def variant(family: str, accelerator: str) -> Engine:
    """The pinned image of a family for an accelerator. gpubox's lock has no vLLM CPU variant: AWS's arm64 vLLM
    SageMaker CPU image needs a Graviton type, which isn't on the allowlist (product-decisions, Pending)."""
    key = FAMILIES.get(family, {}).get(accelerator)
    if key is None:
        raise GpuboxError(
            "preflight",
            "engine-needs-gpu" if family == "vllm" else "engine-unavailable",
            f"engine {family} has no {accelerator.upper()} image in gpubox's lock",
            "set instance_type to ml.g6.xlarge" if family == "vllm" else "pick another engine or instance type",
        )
    return engine(key)


def for_instance(instance_type: str, family: str = "ray") -> Engine:
    """The family's variant for an allowlisted instance type's accelerator."""
    return variant(family, "gpu" if allowlist.load()[instance_type].gpu is not None else "cpu")
```

- [ ] **Step 8: Create `src/gpubox/engines/__init__.py`**

```python
"""What the pinned engines can serve, extracted from the images and sources by scripts/probe_engines.py (Task 2) and
vendored as data (vllm.json, tei.json; each records its source and sha256). Engine capability data is not model code:
these files are VENDORED in tests/unit/test_no_model_specific_code.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources


def _data(name: str) -> dict:
    return json.loads(resources.files("gpubox.engines").joinpath(name).read_text())


@dataclass(frozen=True)
class TeiCaps:
    version: str
    cpu: frozenset[str]
    gpu: frozenset[str]
    remote_code_types: frozenset[str] = frozenset()

    def model_types(self, accelerator: str) -> frozenset[str]:
        return self.cpu if accelerator == "cpu" else self.gpu


@dataclass(frozen=True)
class VllmCaps:
    version: str
    generate: frozenset[str]
    pooling: frozenset[str]
    score: frozenset[str]
    multimodal: frozenset[str]
    transcription: frozenset[str]
    tool_parsers: frozenset[str]
    reasoning_parsers: frozenset[str]
    flags: frozenset[str]
    routes: tuple[dict, ...]
    middleware: bool
    telemetry_opt_out: str

    @property
    def architectures(self) -> frozenset[str]:
        return self.generate | self.pooling | self.score | self.multimodal | self.transcription


@lru_cache(maxsize=1)
def tei() -> TeiCaps:
    d = _data("tei.json")
    return TeiCaps(
        d["version"],
        frozenset(d["model_types"]["cpu"]),
        frozenset(d["model_types"]["gpu"]),
        frozenset(d.get("remote_code_types", ())),
    )


@lru_cache(maxsize=1)
def vllm() -> VllmCaps:
    d = _data("vllm.json")
    a = d["architectures"]
    return VllmCaps(
        version=d["version"],
        generate=frozenset(a["generate"]),
        pooling=frozenset(a["pooling"]),
        score=frozenset(a["score"]),
        multimodal=frozenset(a["multimodal"]),
        transcription=frozenset(a.get("transcription", ())),
        tool_parsers=frozenset(d["tool_parsers"]),
        reasoning_parsers=frozenset(d["reasoning_parsers"]),
        flags=frozenset(d["flags"]),
        routes=tuple(d["routes"]),
        middleware=bool(d["middleware"]),
        telemetry_opt_out=d.get("telemetry_opt_out", ""),
    )
```

- [ ] **Step 9: Let the guard take vendored data files.** In `tests/unit/test_no_model_specific_code.py`, after `ALLOWED`, add:

```python
# Whole data files extracted from a pinned engine or a published spec by a script, never written by hand: engine
# capability lists name architectures and model types because the engine does. Each must record its source and sha256.
VENDORED = (
    ("src/gpubox/engines/vllm.json", "vLLM's model registry, flags, routes and parsers in the pinned AL2023 image"),
    ("src/gpubox/engines/tei.json", "TEI's model types at its pinned tag (backends/candle/src/lib.rs)"),
)
```

change `product_files` to skip them:

```python
def product_files(repo: Path = REPO) -> list[Path]:
    vendored = {where for where, _why in VENDORED}
    return sorted(
        p
        for root in ROOTS
        for p in ((repo / root).rglob("*") if (repo / root).is_dir() else [repo / root])
        if p.is_file()
        and p.suffix in TEXT
        and "__pycache__" not in p.parts
        and p.relative_to(repo).as_posix() not in vendored
    )
```

and add:

```python
def test_every_vendored_file_says_where_it_came_from():
    for where, why in VENDORED:
        doc = json.loads((REPO / where).read_text(encoding="utf-8"))
        assert doc.get("source") and len(doc.get("sha256", "")) == 64, where
        assert len(why) > 30, where
```

with `import json` at the top. Add `".tmpl"` to `TEXT`, so the guard scans the task app template (`src/gpubox/templates/apps/task/deployment.py.tmpl`, Task 15) like the Python it becomes.

- [ ] **Step 10: Add `scripts` to the lint gate.** In `Makefile`, change both ruff lines of `lint` (`ruff format ... --check`, `ruff check ...`), of `fix-lint` and of `format` from `src tests` to `src tests scripts`. In `.ruff.toml`'s `[lint.per-file-ignores]` add:

```toml
"scripts/**" = [
    "INP001", # one-file maintenance scripts, not a package
    "S404",   # they run docker and git as child processes
    "S603",   # with fixed argument lists
    "S607",   # docker resolved from PATH (shutil.which first)
]
```

Add the `models` dependency group to `pyproject.toml` now (Task 2's probe, Task 7's library-name probe, Task 13's parity tests and Task 15's in-process stubs use it):

```toml
models = [  # tests and maintenance scripts only: the reference libraries and the Ray stubs' in-process runtime
  "torch>=2.10",
  "transformers==5.19.*",  # the pinned Ray image's (spike A)
  "sentence-transformers>=5.1",
  "pillow>=11",
  "soundfile>=0.13",
  "starlette>=0.48",
  "jsonschema>=4.26",
]

[tool.uv.sources]
torch = [{ index = "pytorch-cpu" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

and run `uv lock`. The model-name guard does not scan pyproject.toml, and nothing under `src/` imports these. In `pyproject.toml`'s `[tool.pyrefly]` `ignore-missing-imports`, add `"gpubox_serve", "gpubox_serve.*"` (the copy init writes into apps, imported by the templates and the app fixtures) and `"sentence_transformers", "sentence_transformers.*"` (the `models` test group, not always synced). pyrefly's `project-includes` stays `["src", "tests"]`: the scripts import `yaml` and `transformers` from groups pyrefly's venv may lack, and ruff covers them.

- [ ] **Step 11: Write `tests/integration/hub/test_engine_capabilities.py`** (network: GitHub raw and public ECR, both anonymous)

```python
"""The vendored engine data still matches its pinned sources (scripts/probe_engines.py check): TEI's model types at
its tag, and the vLLM version on the pinned image's label. Free: anonymous reads only."""

import subprocess
import sys

import pytest

from tests.integration.aws.t2 import REPO


@pytest.mark.network
def test_vendored_engine_data_matches_its_sources():
    r = subprocess.run(
        [sys.executable, "scripts/probe_engines.py", "check"], cwd=REPO, capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no drift" in r.stdout
```

- [ ] **Step 12: Update `tests/unit/test_images.py`** for `for_instance(instance_type, family)`. Replace any assertion on `images.RAY` with `images.FAMILIES["ray"]`. Add the two new lock keys to its `AMIS` dict (`"vllm": "al2023-ami-sagemaker-inference-gpu-4-1"`, `"tei-cuda": "al2023-ami-sagemaker-inference-gpu-4-1"`), which `test_...` compares against every lock entry. Add `assert images.for_instance("ml.g6.xlarge", "tei").key == "tei-cuda"`. `tests/integration/hub/test_engine_capabilities.py` runs the probe's `check`, which imports transformers: run it with `--group models`.

- [ ] **Step 13: Run the suites**

Run: `uv run --group dev pytest tests/unit/test_engines_lock.py tests/unit/test_images.py tests/unit/test_no_model_specific_code.py -v && make lint && make test && uv run --group dev --group models pytest -m network tests/integration/hub/test_engine_capabilities.py -v`
Expected: all pass. If `test_every_reachable_post_route_is_inference_or_reviewed` fails, the pinned image exposes a POST route outside both sets. Add it to the D2 question for the human (plan "Human decisions"), and record the routes in `docs/progress.md`. Do not start Task 10 until the human answers D2.

- [ ] **Step 14: Commit (main session)**

```bash
git add scripts/probe_engines.py src/gpubox/engines src/gpubox/engines.lock.json src/gpubox/targets/sagemaker/images.py \
  tests/unit/test_engines_lock.py tests/unit/test_images.py tests/unit/test_no_model_specific_code.py \
  tests/integration/hub/test_engine_capabilities.py docs/spikes/te/r0.json Makefile .ruff.toml pyproject.toml uv.lock
git commit -m "feat(engines): lock v2 with vLLM AL2023 and TEI CUDA pins; capability data probed from the images (R0)"
```

---
### Task 3: Spike V: vLLM and TEI on a GPU IC, isolated, with `route=`, streaming, timeouts and the admin routes

The riskiest piece goes first, before any preset code. Task 3 renders the pinned images the way Task 10 will render them. Weights are the primary `S3Prefix` data source at `/opt/ml/model`. `EnableNetworkIsolation` goes on the Model and on the endpoint config, with gpubox's env. One ml.g6.xlarge endpoint serves six inference components in turn. They are (a) vLLM chat and (a2) the same with three reserved cores. Then (b) vLLM pooling for an LLM embedder, and (b2) vLLM pooling for an encoder (decision D1's option). Last are (c) TEI CUDA and (d) vLLM transcription. M0 (j) proved vLLM chat and streaming on an IC without isolation and without `route=`. M0 (g) proved TEI on a CPU IC. Nothing has proved isolation for vLLM, the `route=` middleware, which admin routes it reaches, or what they do. Nothing has proved where `PayloadPart`s split SSE events, or what a `ModelError` and a mid-stream failure look like to botocore. Nothing has proved what happens past 60 s under load, or whether vLLM stops the work SageMaker gave up on. Nothing has proved the decode rate that sizes the output cap, or whether a bigger CPU reservation places and helps. Nothing has proved the pooling runner on SageMaker (LLM and encoder), the embedding prompts, transcription, or TEI's CUDA image on an IC.

**Files:**
- Create: `tests/spike/te/__init__.py`, `tests/spike/te/test_v_engines_gpu.py`, `docs/spikes/te/v.json`, `docs/spikes/te/v-stream-parts.json` and `docs/spikes/te/v-stream-raw.json` (written by the test), `docs/spikes/2026-10-13-te-spikes-results.md`, `tests/integration/hub/test_vllm_prompt_parity.py`
- Modify: `tests/spike/sm.py` (`create_model(..., isolated=False)`, `create_endpoint_config(..., isolated=False)`, `create_ic(..., data_cache=False)`)

**Interfaces:**
- Consumes: Task 2 `images.engine("vllm")`, `images.engine("tei-cuda")` and `vllm.json`'s always-on routes. From `tests/spike/sm.py`: `new_run`, `stage`, `create_model`, `create_endpoint_config`, `create_endpoint`, `wait_endpoint`, `create_ic_placed`, `tail_logs`, `teardown` and `gpu_quota_ok`. Also `tests/spike/perf/common.redact`.
- Produces (evidence the later tasks read):
  - `v.json` keys `instance`, `a.honest_ping_s`, `a.served_names`, `a.model_error_response_keys`, `a.model_error`, `a.dev_gated` (path to status, each 404), `a.always_on` (path to what a well-formed body did), `a.observe` (`/v1/models`, `/metrics`, `/ping` statuses), `a.stream` (`parts`, `parts_not_ending_on_event`, `first_part_s`), `a.stream_error`, `a.decode` (`c1_tok_s`, `c8_tok_s`), `a.timeout_storm` (`statuses`, `max_s`, `over_60`), `a.after_storm` (short-request latencies, `aborted_log_lines`), `a.long_stream`, `a.cut_stream` (what botocore raised when the IC went away mid-stream), `a2` (`placed`, `decode`), `b.embeddings`, `b.token_ids_status`, `b.prompt`, `b.query_with_prompt`, `b2.embeddings`, `b2.vectors`, `c.tei_cuda`, `d.transcription`
  - `v-stream-parts.json`: `{"parts_base64": [...]}`, the first 40 `PayloadPart` byte strings of a real stream, the SSE reassembly fixture for Task 11
  - `v-stream-raw.json`: `{"ok": [...], "cut": [...]}`. These are the raw HTTP chunks (base64) of a whole event stream, and of one stream the IC's deletion cut. Task 11's unit tests parse them with botocore's own `EventStream` and parser

- [ ] **Step 1: Add isolation and the data cache to the spike helpers.** In `tests/spike/sm.py`, give `create_model` a keyword `isolated: bool = False`, and pass `**({"EnableNetworkIsolation": True} if isolated else {})` to `create_model`. Give `create_endpoint_config` the same keyword and pass it to `create_endpoint_config`. Give `create_endpoint_config` also `detailed_metrics: bool = False`, which passes `MetricsConfig={"EnableDetailedObservability": True, "MetricPublishFrequencyInSeconds": 60}` (Task 20's evidence). Give `create_ic` a keyword `data_cache: bool = False`, and, when it is true, add `"DataCacheConfig": {"EnableCaching": True}` to `Specification`. Pass `data_cache` and `isolated` through `create_ic_placed`. Run `make test-tooling` (expected: pass, because the offline helper tests don't call them).

- [ ] **Step 2: Write the spike `tests/spike/te/test_v_engines_gpu.py`**

```python
"""Spike V (task-endpoints plan Task 3): the production vLLM and TEI presets on a GPU inference component, rendered
as Task 10 will render them: weights as the primary S3Prefix ModelDataSource at /opt/ml/model, EnableNetworkIsolation on
the Model and the endpoint config, gpubox's engine env. One GPU endpoint, six ICs in turn: (a) vLLM chat, (a2) the same
with 3 reserved cores, (b) vLLM pooling for an LLM embedder, (b2) vLLM pooling for an encoder, (c) TEI CUDA, (d) vLLM
transcription. Writes docs/spikes/te/v.json, v-stream-parts.json and v-stream-raw.json, redacted.
Cost: ml.g6.xlarge at $1.1267/h for about 83 minutes, about $1.55; a capacity wait (M0 (e): 27 min) can take it to $2.35.
GPUBOX_SPIKE_GPU_INSTANCE=ml.g6.4xlarge runs it on the fallback type (plan, Tasks and sizes)."""

import base64
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from huggingface_hub import hf_hub_download

from gpubox.targets.sagemaker import images
from tests.spike import sm
from tests.spike.perf.common import redact

OUT = Path("docs/spikes/te/v.json")
PARTS = Path("docs/spikes/te/v-stream-parts.json")
RAW = Path("docs/spikes/te/v-stream-raw.json")
INSTANCE = os.environ.get("GPUBOX_SPIKE_GPU_INSTANCE", sm.GPU_INSTANCE)
# One call is never retried (a retry would run the generation again) and reads past SageMaker's own 60 s and 8 min, so
# the spike records SageMaker's answer, not the client's timeout. 40 connections: the timeout storm sends 32 at once.
RT = Config(read_timeout=600, connect_timeout=10, retries={"max_attempts": 1, "mode": "standard"}, max_pool_connections=40)
CHAT_MODEL = ("Qwen/Qwen3-0.6B", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
EMBED_MODEL = ("Qwen/Qwen3-Embedding-0.6B", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*", "merges.txt"])
ENCODER_MODEL = ("BAAI/bge-small-en-v1.5", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
TEI_MODEL = ENCODER_MODEL
ASR_MODEL = ("openai/whisper-large-v3-turbo", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
SPEECH = ("Narsil/asr_dummy", "1.flac")  # a public speech clip (the Hub library's own pipeline docs use this dataset)
DEV_GATED = ("/sleep", "/wake_up", "/collective_rpc", "/reset_prefix_cache", "/server_info", "/v1/load_lora_adapter",
             "/start_profile")  # registered only in dev mode, with runtime LoRA or a profiler: absent means 404
OBSERVE = ("/v1/models", "/metrics", "/ping")  # GET routes: through POST /invocations they answer 405, or 404
# Task 2's REVIEWED_ALWAYS_ON, each with a well-formed body (add the render, derender and generate paths from vllm.json
# with the bodies their routers parse). /scale_elastic_ep keeps the current size and a short drain.
ALWAYS_ON = {"/is_scaling_elastic_ep": {}, "/scale_elastic_ep": {"new_data_parallel_size": 1, "drain_timeout": 5}}
QUIET = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1"}
QUERY = "what does gpubox deploy?"
TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]


def vllm_env(name: str, model_id: str, extra: dict | None = None) -> dict:
    return {
        "SM_VLLM_MODEL": "/opt/ml/model",
        "SM_VLLM_SERVED_MODEL_NAME": json.dumps([name, model_id]),
        "SM_VLLM_MAX_MODEL_LEN": "8192",
        "SM_VLLM_GPU_MEMORY_UTILIZATION": "0.90",
        **QUIET,
        **(extra or {}),
    }


def runtime(run):
    return run.session.client("sagemaker-runtime", config=RT)


def call(run, ep, ic, body, attrs=None, content_type="application/json", rt=None) -> dict:
    """One InvokeEndpoint, recording the parsed ModelError fields (the evidence file is redacted as a whole)."""
    rt, t0 = rt or runtime(run), time.time()
    kw = {"EndpointName": ep, "InferenceComponentName": ic, "ContentType": content_type,
          "Body": body if isinstance(body, bytes) else json.dumps(body).encode()}
    if attrs:
        kw["CustomAttributes"] = attrs
    try:
        r = rt.invoke_endpoint(**kw)
        return {"status": 200, "s": round(time.time() - t0, 2), "body": r["Body"].read()[:20000].decode(errors="replace")}
    except ClientError as e:
        resp = e.response
        return {
            "status": resp["ResponseMetadata"]["HTTPStatusCode"],
            "s": round(time.time() - t0, 2),
            "code": resp["Error"].get("Code"),
            "response_keys": sorted(resp),
            "original_status": resp.get("OriginalStatusCode"),
            "original_message": str(resp.get("OriginalMessage", ""))[:500],
            "has_log_stream_arn": "LogStreamArn" in resp,
            "message": resp["Error"].get("Message", "")[:300],
        }
    except BotoCoreError as e:  # a read timeout or a dropped connection: the client's view, recorded as such
        return {"status": None, "s": round(time.time() - t0, 2), "error": type(e).__name__, "detail": str(e)[:300]}


def stream(run, ep, ic, body, attrs, keep_parts=False) -> dict:
    rt, t0 = runtime(run), time.time()
    try:
        r = rt.invoke_endpoint_with_response_stream(
            EndpointName=ep, InferenceComponentName=ic, ContentType="application/json", CustomAttributes=attrs,
            Body=json.dumps(body).encode())
    except ClientError as e:
        return {"error_at": "start", "code": e.response["Error"].get("Code"), "keys": sorted(e.response),
                "original_status": e.response.get("OriginalStatusCode")}
    except BotoCoreError as e:
        return {"error_at": "start", "error": type(e).__name__}
    parts, first, raw = [], None, b""
    try:
        for event in r["Body"]:
            b = event.get("PayloadPart", {}).get("Bytes", b"")
            if b:
                first = first if first is not None else round(time.time() - t0, 2)
                parts.append(b)
                raw += b
    except (ClientError, BotoCoreError) as e:  # ModelStreamError / InternalStreamFailure arrive while iterating
        return {"error_at": "stream", "type": type(e).__name__, "detail": str(e)[:300], "parts": len(parts)}
    if keep_parts:
        PARTS.write_text(json.dumps({"parts_base64": [base64.b64encode(p).decode() for p in parts[:40]]}) + "\n")
    return {
        "parts": len(parts),
        "parts_not_ending_on_event": sum(1 for p in parts if not p.endswith(b"\n\n")),
        "first_part_s": first,
        "total_s": round(time.time() - t0, 2),
        "done": b"[DONE]" in raw,
    }


def raw_stream(run, ep, ic, body, attrs, cut=None) -> tuple[list[str], dict]:
    """The event stream's raw HTTP chunks (base64), unparsed, for Task 11's botocore-parser tests. `cut()` runs after the
    first chunk (it deletes the IC), so the recording ends the way a stream that breaks mid-way ends."""
    r = runtime(run).invoke_endpoint_with_response_stream(
        EndpointName=ep, InferenceComponentName=ic, ContentType="application/json", CustomAttributes=attrs,
        Body=json.dumps(body).encode())
    chunks, note = [], {"ended": "complete"}
    try:
        for chunk in r["Body"]._raw_stream.stream(4096):  # the bytes botocore's EventStream parses
            chunks.append(base64.b64encode(chunk).decode())
            if cut and len(chunks) == 1:
                cut()
    except Exception as e:  # the connection ending under the read: record how
        note = {"ended": type(e).__name__, "detail": str(e)[:300]}
    return chunks, {**note, "chunks": len(chunks)}


def decode_rate(run, ep, ic, name: str, concurrency: int) -> float:
    """Aggregate output tokens per second over `concurrency` parallel 256-token generations."""
    body = {"model": name, "prompt": "Count slowly:", "max_tokens": 256, "ignore_eos": True}
    rt, t0 = runtime(run), time.time()
    with ThreadPoolExecutor(concurrency) as pool:
        got = list(pool.map(lambda _: call(run, ep, ic, body, "route=/v1/completions", rt=rt), range(concurrency)))
    tokens = sum(json.loads(g["body"])["usage"]["completion_tokens"] for g in got if g["status"] == 200)
    return round(tokens / (time.time() - t0), 1)


def serve_ic(run, ep, model, *, gpus=1, cpus=1) -> tuple[str, dict]:
    ic, placement = sm.create_ic_placed(run, ep, model, cpus=cpus, memory_mb=512, gpus=gpus, data_cache=True)
    return ic, {"ic_s": placement[-1]["seconds"], "attempts": len(placement), "cpus": cpus}


def drop_ic(run, ic) -> None:
    smc = run.session.client("sagemaker")
    try:
        smc.delete_inference_component(InferenceComponentName=ic)
    except ClientError:  # already being deleted (the cut stream)
        pass
    while True:
        try:
            smc.describe_inference_component(InferenceComponentName=ic)
            time.sleep(15)
        except ClientError:
            return


def first_ok(run, ep, ic, body, attrs, content_type="application/json") -> float:
    t0 = time.time()
    while time.time() - t0 < 900:
        if call(run, ep, ic, body, attrs, content_type)["status"] == 200:
            return round(time.time() - t0, 1)
        time.sleep(5)
    raise AssertionError("no 200 within 15 min of InService")


def multipart(fields: dict, file: tuple[str, bytes, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                   for k, v in fields.items())
    name, data, ctype = file
    out += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return out, f"multipart/form-data; boundary={boundary}"


def check_chat(run, ep, ic, name) -> dict:
    a: dict[str, Any] = {}
    chat = {"model": name, "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}
    a["honest_ping_s"] = first_ok(run, ep, ic, chat, "route=/v1/chat/completions,trace=1")
    a["completions"] = call(run, ep, ic, {"model": name, "prompt": "Paris is", "max_tokens": 8}, "route=/v1/completions")
    a["no_route"] = call(run, ep, ic, chat)
    a["served_names"] = {n: call(run, ep, ic, {**chat, "model": n}, "route=/v1/chat/completions")["status"]
                         for n in (name, CHAT_MODEL[0], "gpt-4o")}
    err = call(run, ep, ic, {**chat, "max_tokens": 100000}, "route=/v1/chat/completions")
    a["model_error"], a["model_error_response_keys"] = err, err.get("response_keys")
    a["dev_gated"] = {p: call(run, ep, ic, {}, f"route={p}")["status"] for p in DEV_GATED}
    a["observe"] = {p: call(run, ep, ic, {}, f"route={p}")["status"] for p in OBSERVE}
    a["stream"] = stream(run, ep, ic, {**chat, "max_tokens": 128, "stream": True}, "route=/v1/chat/completions",
                         keep_parts=True)
    a["stream_error"] = stream(run, ep, ic, {**chat, "max_tokens": 100000, "stream": True},
                               "route=/v1/chat/completions")
    a["decode"] = {"c1_tok_s": decode_rate(run, ep, ic, name, 1), "c8_tok_s": decode_rate(run, ep, ic, name, 8)}
    # Past 60 s under load: 32 parallel 7000-token non-streaming requests, then whether vLLM kept generating them
    long_body = {**chat, "messages": [{"role": "user", "content": "Count from 1 to 100000, one number per line."}],
                 "max_tokens": 7000, "ignore_eos": True}
    rt = runtime(run)
    with ThreadPoolExecutor(32) as pool:
        storm = list(pool.map(lambda _: call(run, ep, ic, long_body, "route=/v1/chat/completions", rt=rt), range(32)))
    a["timeout_storm"] = {"statuses": sorted({str(s["status"]) for s in storm}), "max_s": max(s["s"] for s in storm),
                          "over_60": sum(1 for s in storm if s["s"] > 60), "codes": sorted({str(s.get("code")) for s in storm}),
                          "sample_error": next((s for s in storm if s["status"] != 200), None)}
    probe, latencies = {**chat, "max_tokens": 4}, []
    for _ in range(6):  # a minute of short requests: back to the baseline only if vLLM dropped the abandoned work
        time.sleep(10)
        latencies.append(call(run, ep, ic, probe, "route=/v1/chat/completions")["s"])
    a["after_storm"] = {"latencies_s": latencies,
                        "aborted_log_lines": sm.tail_logs(run, ic, 2000).count("Aborted request")}
    a["long_stream"] = stream(run, ep, ic, {**long_body, "stream": True}, "route=/v1/chat/completions")
    ok, a["raw_ok"] = raw_stream(run, ep, ic, {**chat, "max_tokens": 64, "stream": True}, "route=/v1/chat/completions")
    # The always-on admin routes with well-formed bodies (decision D2), last: /scale_elastic_ep may drain the engine
    a["always_on"] = {p: call(run, ep, ic, body, f"route={p}") for p, body in ALWAYS_ON.items()}
    smc = run.session.client("sagemaker")
    cut, a["cut_stream"] = raw_stream(run, ep, ic, {**long_body, "stream": True}, "route=/v1/chat/completions",
                                      cut=lambda: smc.delete_inference_component(InferenceComponentName=ic))
    RAW.write_text(json.dumps(redact({"ok": ok, "cut": cut})) + "\n")
    return a


def run_ics(run) -> list[str]:
    return [name for kind, name in run.created if kind == "inference-component"]


def observed(names: set[str]) -> dict:
    """What SageMaker detailed observability published for this run's endpoint and ICs (Task 20's evidence): every
    recently active metric with a dimension naming one of them, by namespace, with its dimension names; read-only
    ListMetrics. `series` is what CloudWatch bills while a copy runs."""
    cw = sm.session(read_only=True).client("cloudwatch")
    found: dict[str, dict[str, list[str]]] = {}
    for page in cw.get_paginator("list_metrics").paginate(RecentlyActive="PT3H"):
        for m in page["Metrics"]:
            dims = {d["Name"]: d["Value"] for d in m.get("Dimensions", [])}
            if set(dims.values()) & names:
                found.setdefault(m["Namespace"], {})[m["MetricName"]] = sorted(dims)
    return {"namespaces": {ns: dict(sorted(ms.items())) for ns, ms in sorted(found.items())},
            "series": sum(len(ms) for ms in found.values())}


@pytest.mark.aws
def test_v_vllm_and_tei_presets_on_a_gpu_ic(aws_stack):
    if not sm.gpu_quota_ok(sm.session(read_only=True), INSTANCE):
        pytest.skip(f"blocked: no free {INSTANCE} endpoint instance")
    run = sm.new_run("tev")
    vllm, tei = images.engine("vllm"), images.engine("tei-cuda")
    result: dict[str, Any] = {"status": "failed", "instance": INSTANCE, "vllm": vllm.uri.split("@")[1],
                              "tei_cuda": tei.uri.split("@")[1]}
    try:
        name = run.name()
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, INSTANCE, ami=vllm.ami, isolated=True,
                                                               detailed_metrics=True))
        result["endpoint_s"] = sm.wait_endpoint(run, ep, deadline_s=3600)
        chat_data = {"S3Uri": sm.stage(run, CHAT_MODEL[0], "main", CHAT_MODEL[1]), "S3DataType": "S3Prefix",
                     "CompressionType": "None"}
        m = sm.create_model(run, "chat", vllm.uri, env=vllm_env(name, CHAT_MODEL[0]), data=chat_data, isolated=True)
        # (a) vLLM chat on M0's 1-core reservation; the check ends by deleting the IC under a stream
        ic, place = serve_ic(run, ep, m)
        result["a"] = {**place, **check_chat(run, ep, ic, name)}
        a = result["a"]
        assert a["served_names"][name] == 200 and a["completions"]["status"] == 200, a
        assert all(s == 404 for s in a["dev_gated"].values()), a["dev_gated"]  # absent, not a live route refusing {}
        drop_ic(run, ic)
        # (a2) the same model with 3 reserved cores, if the GPU instance places it (vLLM 0.30 wants 2 + 1 cores)
        try:
            ic, place = serve_ic(run, ep, m, cpus=3)
            first_ok(run, ep, ic, {"model": name, "prompt": "hi", "max_tokens": 4}, "route=/v1/completions")
            result["a2"] = {"placed": True, **place, "decode": {"c1_tok_s": decode_rate(run, ep, ic, name, 1),
                                                                "c8_tok_s": decode_rate(run, ep, ic, name, 8)}}
            drop_ic(run, ic)
        except (RuntimeError, AssertionError) as e:
            result["a2"] = {"placed": False, "error": str(e)[:300]}
        # (b) vLLM pooling: an LLM embedder, with its own query prompt (vLLM's OpenAI route doesn't apply it)
        data = {"S3Uri": sm.stage(run, EMBED_MODEL[0], "main", EMBED_MODEL[1]), "S3DataType": "S3Prefix",
                "CompressionType": "None"}
        m = sm.create_model(run, "embed", vllm.uri, data=data, isolated=True,
                            env=vllm_env(name, EMBED_MODEL[0], {"SM_VLLM_RUNNER": "pooling"}))
        ic, b = serve_ic(run, ep, m)
        emb = {"model": name, "input": ["gpubox deploys models", "a fruit"]}
        b["honest_ping_s"] = first_ok(run, ep, ic, emb, "route=/v1/embeddings")
        got = call(run, ep, ic, emb, "route=/v1/embeddings")
        vecs = [d["embedding"] for d in json.loads(got["body"])["data"]] if got["status"] == 200 else []
        b["embeddings"] = {"status": got["status"], "dims": len(vecs[0]) if vecs else 0,
                           "head": [round(x, 5) for x in vecs[0][:4]] if vecs else [],
                           "norm": round(sum(x * x for x in vecs[0]) ** 0.5, 4) if vecs else None}
        prompts = json.loads(Path(hf_hub_download(EMBED_MODEL[0], "config_sentence_transformers.json")).read_text())
        b["prompt"] = prompts.get("prompts", {}).get("query", "")
        q = call(run, ep, ic, {"model": name, "input": [b["prompt"] + QUERY]}, "route=/v1/embeddings")
        b["query_with_prompt"] = [round(x, 6) for x in json.loads(q["body"])["data"][0]["embedding"]] if q["status"] == 200 else []
        b["base64_status"] = call(run, ep, ic, {**emb, "encoding_format": "base64"}, "route=/v1/embeddings")["status"]
        b["token_ids_status"] = call(run, ep, ic, {"model": name, "input": [[1, 2, 3]]}, "route=/v1/embeddings")["status"]
        b["chat_on_pooling"] = call(run, ep, ic, {"model": name, "messages": [{"role": "user", "content": "hi"}]},
                                    "route=/v1/chat/completions")["status"]
        result["b"] = b
        assert b["embeddings"]["status"] == 200 and b["embeddings"]["dims"] == 1024, b
        drop_ic(run, ic)
        # (b2) vLLM pooling on an encoder: the standard /v1/embeddings for an encoder (decision D1's option a)
        data = {"S3Uri": sm.stage(run, ENCODER_MODEL[0], "main", ENCODER_MODEL[1]), "S3DataType": "S3Prefix",
                "CompressionType": "None"}
        m = sm.create_model(run, "encoder", vllm.uri, data=data, isolated=True,
                            env=vllm_env(name, ENCODER_MODEL[0], {"SM_VLLM_RUNNER": "pooling", "SM_VLLM_MAX_MODEL_LEN": "512"}))
        ic, b2 = serve_ic(run, ep, m)
        b2["honest_ping_s"] = first_ok(run, ep, ic, {"model": name, "input": ["x"]}, "route=/v1/embeddings")
        got = call(run, ep, ic, {"model": name, "input": TEXTS, "encoding_format": "float"}, "route=/v1/embeddings")
        vecs = [d["embedding"] for d in json.loads(got["body"])["data"]] if got["status"] == 200 else []
        b2["embeddings"] = {"status": got["status"], "dims": len(vecs[0]) if vecs else 0}
        b2["vectors"] = [[round(x, 6) for x in v] for v in vecs]  # the parity test compares them to the reference
        result["b2"] = b2
        drop_ic(run, ic)
        # (c) TEI's CUDA image on an IC (untested before this), on the AMI the lock pins for it (Task 2 Step 5)
        assert tei.ami == vllm.ami, "tei-cuda must be pinned to the AMI this endpoint config runs"
        data = {"S3Uri": sm.stage(run, TEI_MODEL[0], "main", TEI_MODEL[1]), "S3DataType": "S3Prefix",
                "CompressionType": "None"}
        env = {"HF_MODEL_ID": "/opt/ml/model", "MAX_BATCH_TOKENS": "16384", "MAX_CLIENT_BATCH_SIZE": "32",
               "AUTO_TRUNCATE": "true", "HF_HUB_OFFLINE": "1", "DTYPE": "float32"}
        m = sm.create_model(run, "tei", tei.uri, env=env, data=data, isolated=True)
        ic, c = serve_ic(run, ep, m)
        c["honest_ping_s"] = first_ok(run, ep, ic, {"inputs": ["hello"]}, None)
        got = call(run, ep, ic, {"inputs": ["hello", "world"]})
        c["embed"] = {"status": got["status"], "dims": len(json.loads(got["body"])[0]) if got["status"] == 200 else 0}
        c["over_batch"] = call(run, ep, ic, {"inputs": ["x"] * 33})
        result["c"] = c
        assert c["embed"]["status"] == 200 and c["embed"]["dims"] == 384, c
        drop_ic(run, ic)
        # (d) vLLM transcription: OpenAI's multipart route through route= (AWS's middleware passes multipart verbatim)
        data = {"S3Uri": sm.stage(run, ASR_MODEL[0], "main", ASR_MODEL[1]), "S3DataType": "S3Prefix",
                "CompressionType": "None"}
        m = sm.create_model(run, "asr", vllm.uri, data=data, isolated=True,
                            env=vllm_env(name, ASR_MODEL[0], {"SM_VLLM_MAX_MODEL_LEN": "448"}))
        ic, d = serve_ic(run, ep, m)
        audio = Path(hf_hub_download(SPEECH[0], SPEECH[1], repo_type="dataset")).read_bytes()
        form, ctype = multipart({"model": name, "response_format": "json"}, ("speech.flac", audio, "audio/flac"))
        d["honest_ping_s"] = first_ok(run, ep, ic, form, "route=/v1/audio/transcriptions", ctype)
        got = call(run, ep, ic, form, "route=/v1/audio/transcriptions", ctype)
        d["transcription"] = {"status": got["status"], "text": json.loads(got["body"]).get("text", "")[:200]
                              if got["status"] == 200 else got}
        result["d"] = d
        assert got["status"] == 200 and d["transcription"]["text"].strip(), d
        time.sleep(180)  # three publish periods: what detailed observability sent for this run's ICs (Task 20)
        result["observability"] = observed({ep, *run_ics(run)})
        result["status"] = "passed"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(redact(result), indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []
```

Write `tests/integration/hub/test_vllm_prompt_parity.py` (network, the `models` group, $0). It reads `v.json`. It compares what vLLM returned with the reference library on CPU, for the LLM embedder's prompted query and the encoder's vectors:

```python
"""Spike V's vLLM embeddings against the reference library (Task 3, run after it): the LLM embedder's query with its
prompt prepended by the caller (vLLM's OpenAI route doesn't apply prompts), and the encoder on vLLM's pooling runner.
bf16 on the GPU against fp32 here: cosine at least 0.999."""

import json
import math
from pathlib import Path

import pytest

V = Path(__file__).resolve().parents[3] / "docs/spikes/te/v.json"
FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
QUERY = "what does gpubox deploy?"
TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


@pytest.mark.network
def test_a_prompted_query_on_vllm_matches_the_reference():
    from sentence_transformers import SentenceTransformer

    b = json.loads(V.read_text())["b"]
    repo = "Qwen/Qwen3-Embedding-0.6B"
    ref = SentenceTransformer(repo, revision=FIXTURES[repo]["sha"], device="cpu").encode(QUERY, prompt_name="query")
    assert b["prompt"] and cosine(b["query_with_prompt"], ref.tolist()) >= 0.999


@pytest.mark.network
def test_an_encoder_on_vllm_pooling_matches_the_reference():
    from sentence_transformers import SentenceTransformer

    b2 = json.loads(V.read_text())["b2"]
    repo = "BAAI/bge-small-en-v1.5"
    ref = SentenceTransformer(repo, revision=FIXTURES[repo]["sha"], device="cpu").encode(TEXTS)
    assert all(cosine(g, w) >= 0.999 for g, w in zip(b2["vectors"], ref.tolist(), strict=True))
```

(It needs Task 7's `tests/fixtures/models.json`. Run it at the end of Task 7. Spike V staged `main`. So if a fixture's pinned sha differs from the `main` the spike staged, re-pin the fixture to the staged sha. If bf16 numerics put a cosine between 0.995 and 0.999, record the value in the results doc. Then ask the human before shipping the path: it is the eval gate's question, not a tolerance to widen.)

- [ ] **Step 3: Run it (main session, real AWS)**

Run: `GPUBOX_SPIKE=1 uv run --group dev --group spike pytest tests/spike/te/test_v_engines_gpu.py -v -s`
Expected: 1 passed in about 80 min, or skipped as blocked (quota) or failed with InsufficientInstanceCapacity. On capacity failures follow the plan's capacity fallback (Tasks and sizes): three windows at least 2 h apart on ml.g6.xlarge, then `GPUBOX_SPIKE_GPU_INSTANCE=ml.g6.4xlarge`. Then `uv run --group dev --group spike python -m tests.reaper.reap --verify` prints no leftovers. Check `v.json` and `v-stream-raw.json`: no account ID or ARN (the guard test fails on one: `redact` covers the known shapes, so redact any other by value).

- [ ] **Step 4: Write `docs/spikes/2026-10-13-te-spikes-results.md`** with one section per check and the decision it drives, in these words or close:
  - **Isolation:** every IC served with `EnableNetworkIsolation` and `HF_HUB_OFFLINE=1`: the presets render isolated.
  - **Honest `/ping`:** `honest_ping_s` per IC (M0 (j) saw 0.5 s).
  - **`route=`:** `route=/v1/chat/completions,trace=1` reached chat. Every dev-gated route answered exactly 404 (absent). A 4xx other than 404 means the route is registered: stop and ask the human. `always_on`: what each always-on admin route did with a well-formed body (status, body, and whether chat still answered after `/scale_elastic_ep`). This is the evidence for decision D2.
  - **Served names:** both the deployment ID and the Hub ID worked (`served_names`), and `gpt-4o` got the status recorded. Task 8's model check answers that case itself.
  - **ModelError:** the botocore response keys (`model_error_response_keys`): Task 8's `restore` reads `OriginalStatusCode` and `OriginalMessage` from them, and never returns `LogStreamArn`.
  - **Decode rate:** `a.decode` (and `a2.decode`): the output tokens per second at concurrency 1 and 8. Task 9's `sizing.non_stream_tokens` calibrates its estimate with them (the measured-to-estimated ratio, labelled "measured on <instance>").
  - **60 s under load:** `timeout_storm`: how many of 32 parallel non-streaming 7000-token requests passed 60 s. It also records what SageMaker returned for them (status, code, message: Task 8 maps it to 504 `timeout` with "set stream: true"). `after_storm`: whether vLLM aborted the abandoned requests, or kept generating them. The evidence is `aborted_log_lines`, and short-request latencies back to the baseline within a minute. If it kept generating, plan's vLLM line says "a non-streaming request that times out keeps the GPU busy until it ends; the default output cap bounds it". Task 12 then checks the cap holds. `long_stream`: the same request streamed completes.
  - **Streaming:** `parts` and `parts_not_ending_on_event`: if above 0, SSE events do split across parts, and Task 11 needs its joiner (Task 11 writes the joiner either way). `stream_error` says whether a bad streamed request fails at start (a `ModelError`) or mid-stream. `cut_stream` says how a stream ends when its IC goes away (the exception botocore raises, recorded raw in `v-stream-raw.json`'s `cut`).
  - **CPU reservation:** `a2.placed` and `a2.decode` against `a.decode`. If 3 cores placed and raised `c8_tok_s` by 10% or more, Task 10 renders vLLM ICs with 3 cores on g6.xlarge. If not, the 1-core reservation stays. Plan's `vllm-cpu-cores` warning then says the copy is capped at 1 vCPU, and gives the measured rate.
  - **Pooling:** `b.embeddings` (dims 1024, norm about 1.0: vLLM applied the sentence-transformers Normalize module), `base64_status`, and `token_ids_status`. If `token_ids_status` is 200, vLLM embeds token-ID arrays silently, so Task 8's proxy refuses integer arrays on `/v1/embeddings`. `b.prompt` and the parity test: vLLM doesn't apply the query prompt, so plan tells the caller to prepend it (Task 9's `embedding-prompts` warning).
  - **Encoders on vLLM (D1):** `b2` served 384-dim vectors and the parity test passed: `engine = "vllm"` on an encoder embedder is a tested option. If it failed, `select` refuses `engine = "vllm"` for encoders with the reason, and D1's option (a) needs a follow-up.
  - **TEI CUDA on an IC:** `c` passed or failed. If it failed, delete `tei-cuda` from `engines.lock.json` and `images.FAMILIES["tei"]`, and Task 9 keeps TEI on CPU for every goal with the warning `tei-gpu-unverified`.
  - **Transcription on vLLM:** `d` passed: Task 7's `automatic-speech-recognition` row lists vLLM first, for GPU deployments. If it failed, the row keeps Ray only and the results doc says why.
  - **Detailed observability:** `observability`: the namespaces, metric names and dimensions SageMaker published for the vLLM ICs and for TEI's (`c`), and `series`. Task 20 sets `render.DETAILED` to the engines with metrics there, and `status.SERVING` to vLLM's published names. It takes plan's cost line from `series`. If nothing arrived, `DETAILED` is empty, and the results doc says so.
  - **Cost:** endpoint minutes times the instance's rate.
  - **Not filed:** the evidence for D2 goes to the human. Nothing goes upstream (no outreach until the employer check).

- [ ] **Step 5: Commit (main session)**

```bash
git add tests/spike/sm.py tests/spike/te/__init__.py tests/spike/te/test_v_engines_gpu.py docs/spikes/te/v.json \
  docs/spikes/te/v-stream-parts.json docs/spikes/te/v-stream-raw.json docs/spikes/2026-10-13-te-spikes-results.md
git commit -m "spike(te): V: vLLM chat, pooling and transcription, TEI CUDA, on an isolated GPU IC: route=, streams, 60 s"
```

---

### Task 4: Spikes R1 and R2 on a Ray CPU IC

The study's 7.2. **R1:** a `multipart/form-data` body through InvokeEndpoint reaches a Ray app unchanged (before `/v1/audio/transcriptions` ships on Ray). **R2:** InvokeEndpointWithResponseStream against the Ray adapter: (i) a buffered response arrives as one `PayloadPart`? (ii) does a buffered response that takes over 60 s complete under the 8 min streaming limit? (iii) the response-size ceiling at 7, 20 and 26 MB. (iv) the errors a caller sees while a new copy loads in its constructor (90 s). It records those errors at IC start and at a scale-out to a second copy. The app needs only the standard library, starlette and ray, so it ships no `code/requirements.txt`.

**Files:**
- Create: `tests/spike/te/apps/probe/deployment.py`, `tests/spike/te/apps/probe/config.yaml`, `tests/spike/te/test_r_ray_cpu.py`, `docs/spikes/te/r.json` (written by the test)
- Modify: `docs/spikes/2026-10-13-te-spikes-results.md` (R1, R2 sections), `docs/spikes/te/upstream-ray-ping.md` (new: the issue text for aws/deep-learning-containers, for the human to file after the employer check)

**Interfaces:**
- Consumes: `tests/spike/sm.py` (`upload_bundle`, `create_model`, `create_endpoint_config(max_instances=2)`, `create_ic`, `wait_ic`, `teardown`), `images.engine("ray-cpu")`.
- Produces: `r.json` keys `r1` (`fields`, `content_type_seen`), `r2.one_part` and `r2.slow_70s`. `r2.slow_70s` covers non-stream and stream, and whether the app saw its request cancelled. Then `r2.sizes` (bytes to status for both APIs) and `r2.start_errors` (statuses and the first error of each, with its message). Then `r2.scale_out_errors` and `r2.model_errors`: a container 400 and 500 as botocore returns them. `r2.model_errors` is the CPU source of Task 8's `restore` fixture when spike V hasn't run. Then `r2.headers_seen`: the `X-Amzn-SageMaker-*` headers the container got, `InferenceId` included. Tasks 8, 14 and 15 read these decision lines: the response cap, and whether multipart passes. They also read what a request that waits on a loading copy gets, and whether Ray cancels an abandoned request.

- [ ] **Step 1: Write the probe app `tests/spike/te/apps/probe/deployment.py`**

```python
"""Spike R's probe app (task-endpoints plan Task 4): stdlib, starlette and ray only, so the bundle has no
code/requirements.txt. Its constructor sleeps PROBE_LOAD_S seconds (the constructor-loading pattern, study 6.2).
Routes (route= in CustomAttributes): /echo describes the body and the SageMaker headers it got (multipart parsed with
the stdlib email parser); /slow sleeps {"seconds": n} without blocking the event loop and counts finished and
cancelled sleeps; /state returns the counts; /big answers {"bytes": n} bytes; /fail answers {"status": n}."""

import asyncio
import hashlib
import json
import os
import re
import time
from email.parser import BytesParser
from email.policy import default

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

ROUTE_RE = re.compile(r"(?:^|[,;\s])route=(/[^\s,;]+)")


def form_fields(content_type: str, body: bytes) -> list[dict]:
    msg = BytesParser(policy=default).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode() + body)
    return [
        {"name": p.get_param("name", header="content-disposition"), "filename": p.get_filename(),
         "type": p.get_content_type(), "bytes": len(p.get_payload(decode=True) or b"")}
        for p in msg.iter_parts()
    ] if msg.is_multipart() else []


@serve.deployment(num_replicas=1, max_ongoing_requests=8)
class Probe:
    def __init__(self):
        time.sleep(float(os.environ.get("PROBE_LOAD_S", "0")))
        self.slow = {"finished": 0, "cancelled": 0}

    async def __call__(self, request: Request):
        m = ROUTE_RE.search(request.headers.get("x-amzn-sagemaker-custom-attributes", ""))
        route, body = (m.group(1) if m else "/echo"), await request.body()
        ctype = request.headers.get("content-type", "")
        if route == "/echo":
            seen = sorted(k for k in request.headers if k.lower().startswith("x-amzn-sagemaker"))
            return JSONResponse({"content_type": ctype, "bytes": len(body), "headers": seen,
                                 "sha256": hashlib.sha256(body).hexdigest(), "fields": form_fields(ctype, body)})
        if route == "/slow":
            seconds = float(json.loads(body)["seconds"])
            try:
                await asyncio.sleep(seconds)
            except asyncio.CancelledError:  # Serve cancels a request whose caller went away
                self.slow["cancelled"] += 1
                raise
            self.slow["finished"] += 1
            return JSONResponse({"slept": seconds})
        if route == "/state":
            return JSONResponse(self.slow)
        if route == "/big":
            return Response(b"x" * int(json.loads(body)["bytes"]), media_type="application/octet-stream")
        if route == "/fail":
            status = int(json.loads(body)["status"])
            return JSONResponse({"error": f"probe failure {status}", "error_type": "probe"}, status_code=status)
        return JSONResponse({"error": "unknown-route", "route": route}, status_code=404)


app = Probe.bind()
```

and `tests/spike/te/apps/probe/config.yaml`:

```yaml
applications:
  - name: app
    route_prefix: /
    import_path: deployment:app
```

- [ ] **Step 2: Write `tests/spike/te/test_r_ray_cpu.py`**

```python
"""Spikes R1 and R2 (task-endpoints study 7.2) on one ml.c6i.xlarge endpoint with MaxInstanceCount 2, the Ray CPU DLC
and the probe app (constructor sleeps 90 s). Writes docs/spikes/te/r.json. Cost: about 25 min of one instance plus about
10 min of a second, about $0.12 at $0.204/h."""

import json
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from gpubox.targets.sagemaker import images
from tests.spike import sm
from tests.spike.perf.common import redact

OUT = Path("docs/spikes/te/r.json")
APP = Path(__file__).with_name("apps") / "probe"
LOAD_S = 90
SIZES = (7_000_000, 20_000_000, 26_000_000)
# Never retried (a retry re-runs /slow and re-queues behind the loading constructor) and read past 60 s and 8 min, so
# r.json records SageMaker's answers, not the client's own timeout.
RT = Config(read_timeout=600, connect_timeout=10, retries={"max_attempts": 1, "mode": "standard"})


def invoke(run, ep, ic, body: bytes, attrs: str, ctype="application/json", inference_id=None) -> dict:
    rt, t0 = run.session.client("sagemaker-runtime", config=RT), time.time()
    extra = {"InferenceId": inference_id} if inference_id else {}
    try:
        r = rt.invoke_endpoint(EndpointName=ep, InferenceComponentName=ic, Body=body, ContentType=ctype,
                               CustomAttributes=attrs, **extra)
        return {"status": 200, "s": round(time.time() - t0, 1), "bytes": len(r["Body"].read())}
    except ClientError as e:
        resp = e.response
        return {"status": resp["ResponseMetadata"]["HTTPStatusCode"], "s": round(time.time() - t0, 1),
                "code": resp["Error"].get("Code"), "message": resp["Error"].get("Message", "")[:300],
                "response_keys": sorted(resp), "original_status": resp.get("OriginalStatusCode"),
                "original_message": str(resp.get("OriginalMessage", ""))[:300]}
    except BotoCoreError as e:
        return {"status": None, "s": round(time.time() - t0, 1), "error": type(e).__name__, "detail": str(e)[:300]}


def invoke_stream(run, ep, ic, body: bytes, attrs: str) -> dict:
    rt, t0 = run.session.client("sagemaker-runtime", config=RT), time.time()
    try:
        r = rt.invoke_endpoint_with_response_stream(EndpointName=ep, InferenceComponentName=ic, Body=body,
                                                    ContentType="application/json", CustomAttributes=attrs)
        parts = [e["PayloadPart"]["Bytes"] for e in r["Body"] if "PayloadPart" in e]
        return {"status": 200, "s": round(time.time() - t0, 1), "parts": len(parts), "bytes": sum(map(len, parts))}
    except Exception as e:  # ClientError at start, or an event-stream error
        return {"status": getattr(e, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode"),
                "type": type(e).__name__, "s": round(time.time() - t0, 1), "detail": str(e)[:200]}


def invoke_body(rt, ep, ic, body: bytes, attrs: str) -> bytes:
    return rt.invoke_endpoint(EndpointName=ep, InferenceComponentName=ic, Body=body, ContentType="application/json",
                              CustomAttributes=attrs)["Body"].read()


def multipart() -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    audio = bytes(range(256)) * 40
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nx\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            "Content-Type: audio/wav\r\n\r\n").encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def errors_until_ok(run, ep, ic, seconds: float) -> dict:
    """Call /echo every 2 s for `seconds`: the statuses a caller sees while a copy loads, and the first error of each
    kind as botocore returned it (Task 14's smoke treats SageMaker's container-timeout answer as "still loading")."""
    seen, first, t0 = [], {}, time.time()
    while time.time() - t0 < seconds:
        got = invoke(run, ep, ic, b"{}", "route=/echo")
        seen.append(got["status"])
        if got["status"] != 200:
            first.setdefault(str(got["status"]), got)
        time.sleep(2)
    return {"calls": len(seen), "non_200": sum(1 for s in seen if s != 200), "statuses": sorted(set(map(str, seen))),
            "first_errors": first}


@pytest.mark.aws
def test_r1_r2_on_a_ray_cpu_ic(aws_stack):
    run = sm.new_run("ter")
    result: dict[str, Any] = {"status": "failed"}
    try:
        bundle = sm.upload_bundle(run, APP)
        data = {"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"}
        m = sm.create_model(run, "probe", images.engine("ray-cpu").uri, env={"PROBE_LOAD_S": str(LOAD_S)}, data=data)
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE, max_instances=2))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, m, cpus=2, memory_mb=4096)
        sm.wait_ic(run, ic, deadline_s=1800)
        result["start_errors"] = errors_until_ok(run, ep, ic, LOAD_S + 30)  # (iv) at IC start
        body, ctype = multipart()
        r1 = invoke(run, ep, ic, body, "route=/echo", ctype)
        rt = run.session.client("sagemaker-runtime", config=RT)
        echoed = json.loads(rt.invoke_endpoint(EndpointName=ep, InferenceComponentName=ic, Body=body, ContentType=ctype,
                                               CustomAttributes="route=/echo")["Body"].read())
        result["r1"] = {**r1, "content_type_seen": echoed["content_type"], "fields": echoed["fields"],
                        "same_bytes": echoed["bytes"] == len(body)}
        r2: dict[str, Any] = {"one_part": invoke_stream(run, ep, ic, b'{"bytes": 100000}', "route=/big")}
        r2["model_errors"] = {s: invoke(run, ep, ic, json.dumps({"status": s}).encode(), "route=/fail")
                              for s in (400, 413, 500)}
        seen = json.loads(rt.invoke_endpoint(EndpointName=ep, InferenceComponentName=ic, Body=b"{}",
                                             ContentType="application/json", CustomAttributes="route=/echo",
                                             InferenceId="gpubox-spike-r-0001")["Body"].read())
        r2["headers_seen"] = seen["headers"]  # does InferenceId reach the container? (Task 8's request IDs)
        slow = json.dumps({"seconds": 70}).encode()
        r2["slow_70s"] = {"non_stream": invoke(run, ep, ic, slow, "route=/slow"),
                          "stream": invoke_stream(run, ep, ic, slow, "route=/slow")}
        time.sleep(15)  # let a sleep SageMaker gave up on finish or be cancelled
        r2["slow_70s"]["app_state"] = json.loads(invoke_body(rt, ep, ic, b"{}", "route=/state"))
        r2["sizes"] = {n: {"invoke": invoke(run, ep, ic, json.dumps({"bytes": n}).encode(), "route=/big"),
                           "stream": invoke_stream(run, ep, ic, json.dumps({"bytes": n}).encode(), "route=/big")}
                       for n in SIZES}
        smc = run.session.client("sagemaker")
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 2})
        r2["scale_out_errors"] = errors_until_ok(run, ep, ic, 600)  # (iv) while the second copy places and loads
        result["r2"] = r2
        assert result["r1"]["same_bytes"] and result["r1"]["fields"], result["r1"]
        result["status"] = "passed"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(redact(result), indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []
```

- [ ] **Step 3: Run it (main session, real AWS)**

Run: `GPUBOX_SPIKE=1 uv run --group dev --group spike pytest tests/spike/te/test_r_ray_cpu.py -v -s`, then the verify sweep.
Expected: 1 passed in about 35 min. Leftovers `[]`. `r.json` holds no account ID. The `ModelError` messages carry one, and `redact` replaces it.

- [ ] **Step 4: Record the decisions** in `docs/spikes/2026-10-13-te-spikes-results.md`:
  - **R1:** multipart reached the app unchanged (`same_bytes`, both `fields`). If it did, `/v1/audio/transcriptions` ships on Ray in Task 15. If not, Task 15 omits it, and plan lists it as "needs R1".
  - **R2 (i):** a buffered response's part count.
  - **R2 (ii):** whether `/slow` 70 s failed through InvokeEndpoint and succeeded through the stream API. Also `app_state`: whether Ray cancelled the app's sleep when SageMaker gave up, or ran it to the end and held the replica. Either way, nothing on Ray is meant to run past 55 s in this plan. Task 15 sets `RAYSERVE_BACKEND_TIMEOUT=58` on every Ray container, so the adapter gives up just before SageMaker does. If the stream API completed past 60 s, the results doc records it for a later long-job shape (study 7.2), not for this plan.
  - **R2 (iii):** the largest size that returned 200 on each API. gpubox keeps 6,291,456 bytes as its promise, unless both APIs failed below it. If they did, the cap drops to the largest passing size, and Task 7's route limits shrink to match.
  - **R2 (iv):** `start_errors` and `scale_out_errors`: the share of non-200s while a copy loads. Also `first_errors`: what SageMaker answers a request that waits on a loading constructor past 60 s (status, code, message). Task 14's smoke treats exactly that answer as "still loading" until `STARTUP_S` (its unit test reads this record). If the share is above 0, plan's warning `scale-out-errors` goes on every Ray deployment (Task 14). That warning reads "scale-out may return errors while a copy loads, up to the load time". Then `docs/spikes/te/upstream-ray-ping.md` gets the evidence.
  - **ModelError on CPU:** `model_errors`: a container's 400, 413 and 500 as botocore returns them (the keys and `OriginalStatusCode`). Task 8's `restore` test reads them when spike V hasn't run yet (the capacity fallback).
  - **InferenceId:** `headers_seen`: whether `X-Amzn-SageMaker-Inference-Id` reaches the container. If it does, Task 14's runtime logs it on every error line, so `gpubox logs --request-id` (Task 8) finds a Ray request's log lines.
- [ ] **Step 5: Write `docs/spikes/te/upstream-ray-ping.md`**: the issue for aws/deep-learning-containers ("Ray Serve SageMaker adapter: `/ping` should report application readiness, not `/-/healthz`"). Cite `scripts/docker/ray/sagemaker_serve.py`, Ray's `proxy_router.py` `ready_for_traffic`, and R2 (iv)'s numbers. End it with "Not filed: the human files it after the employer check (product-decisions, 2026-10-12)."

- [ ] **Step 6: Commit (main session)**

```bash
git add tests/spike/te/apps tests/spike/te/test_r_ray_cpu.py docs/spikes/te/r.json docs/spikes/te/upstream-ray-ping.md \
  docs/spikes/2026-10-13-te-spikes-results.md
git commit -m "spike(te): R1 multipart and R2 buffered streaming, response ceiling and loading errors on Ray CPU"
```

---

### Task 5: gpubox.toml keys: `engine`, `[engine_args]`, `[scale] goal`, `[invoke] routes`

The deployment spec's `engine` (2.1), the perf design's `goal` (2.6, where only `goal` lands now and M1b adds the presets), the study's `[engine_args]` (6.4) and `[invoke] routes` (6.4, `custom` only). This task only loads these keys, validates their structure and writes them. Task 9 checks `[engine_args]` against the chosen engine's allowlist.

**Files:**
- Modify: `src/gpubox/config.py`, `tests/unit/test_config.py`

**Interfaces:**
- Consumes: Task 1 `routes.normalize`.
- Produces:
  - `config.ENGINES = ("ray", "tei", "vllm")`, `config.GOALS = ("balanced", "latency", "throughput", "cost")`
  - `AppConfig.engine: str = ""` (empty: plan selects), `AppConfig.engine_args: dict = {}`, `AppConfig.goal: str = "balanced"`
  - `InvokeConfig.routes: tuple[str, ...] = ()`
  - `load_app` and `dump_app` round-trip all four

- [ ] **Step 1: Write the failing tests** (append to `tests/unit/test_config.py`)

```python
def _write(tmp_path, body: str):
    p = tmp_path / "gpubox.toml"
    p.write_text('v = 1\ndeployment = "m-3fa9c2"\napp = "m"\nmodel = "org/m"\nrevision = "main"\ntarget = "sagemaker"\n' + body)
    return p


def test_engine_goal_engine_args_and_routes_round_trip(tmp_path):
    from gpubox.config import dump_app, load_app

    p = _write(
        tmp_path,
        'engine = "vllm"\n[engine_args]\nmax_model_len = 4096\nhf_overrides = {architectures = ["X"]}\n'
        '[scale]\ngoal = "latency"\n[invoke]\ncustom_attributes = "route=/predict"\nroutes = ["/predict", "/score"]\n',
    )
    cfg = load_app(p)
    assert (cfg.engine, cfg.goal) == ("vllm", "latency")
    assert cfg.engine_args == {"max_model_len": 4096, "hf_overrides": {"architectures": ["X"]}}
    assert cfg.invoke.routes == ("/predict", "/score")
    p.write_text(dump_app(cfg))
    again = load_app(p)
    assert (again.engine, again.goal, again.engine_args, again.invoke.routes) == (
        cfg.engine, cfg.goal, cfg.engine_args, cfg.invoke.routes)


def test_defaults_when_absent(tmp_path):
    from gpubox.config import dump_app, load_app

    cfg = load_app(_write(tmp_path, ""))
    assert (cfg.engine, cfg.goal, cfg.engine_args) == ("", "balanced", {})
    text = dump_app(cfg)
    assert "engine" not in text and "[scale]" not in text  # defaults aren't written


@pytest.mark.parametrize(
    "body,msg",
    [
        ('engine = "tgi"\n', "`engine` must be one of ray, tei, vllm"),
        ('[scale]\ngoal = "fast"\n', "`scale.goal` must be one of balanced, latency, throughput, cost"),
        ('[scale]\npreset = "warm"\n', "unknown keys ['preset'] in [scale]"),
        ("[engine_args]\nMaxLen = 1\n", "`engine_args` keys are lower-case"),
        ('[engine_args]\nx = "' + "y" * 5000 + '"\n', "`engine_args` is over 4096 characters"),
        ('[invoke]\nroutes = ["predict"]\n', "`invoke.routes`"),
        ('[invoke]\nroutes = "/predict"\n', "`invoke.routes` must be a list"),
    ],
)
def test_bad_values_are_refused(tmp_path, body, msg):
    from gpubox.config import load_app
    from gpubox.errors import GpuboxError

    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, body))
    assert msg in e.value.cause
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --group dev pytest tests/unit/test_config.py -v -k "engine or defaults or bad_values"`
Expected: failures: `unknown keys ['engine', ...]`.

- [ ] **Step 3: Implement in `src/gpubox/config.py`.** Add `"engine", "engine_args", "scale"` to `APP_KEYS`. Change `INVOKE_KEYS` to `("content_type", "accept", "custom_attributes", "example", "routes")`. Add the constants and fields:

```python
ENGINES = ("ray", "tei", "vllm")  # deployment spec 3.1; empty: plan selects by task and goal (contracts/select.py)
GOALS = ("balanced", "latency", "throughput", "cost")  # perf design 2.2
SCALE_KEYS = {"goal"}  # M1b's [scale] work adds preset, min, max, target and routing
ENGINE_ARG_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
ENGINE_ARGS_MAX = 4096  # serialized characters: they become container env values (1024 each) and consent lines
ROUTES_MAX = 32
```

In `InvokeConfig` add `routes: tuple[str, ...] = ()`. In `AppConfig` add `engine: str = ""`, `engine_args: dict = field(default_factory=dict)`, `goal: str = "balanced"`. Add the parsers:

```python
def _engine(path: Path, data: dict) -> str:
    engine = data.get("engine", "")
    if "engine" in data and engine not in ENGINES:
        raise _bad(path, f"`engine` must be one of {', '.join(ENGINES)}")
    return engine


def _goal(path: Path, raw) -> str:
    if raw is None:
        return "balanced"
    if not isinstance(raw, dict):
        raise _bad(path, "[scale] must be a table")
    _unknown(path, raw, SCALE_KEYS, "[scale]")
    goal = raw.get("goal", "balanced")
    if goal not in GOALS:
        raise _bad(path, f"`scale.goal` must be one of {', '.join(GOALS)}")
    return goal


def _engine_args(path: Path, raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise _bad(path, "[engine_args] must be a table")
    bad = [k for k in raw if not ENGINE_ARG_KEY.match(k)]
    if bad:
        raise _bad(path, f"`engine_args` keys are lower-case words with underscores: {bad}")
    if len(json.dumps(raw, sort_keys=True, default=str)) > ENGINE_ARGS_MAX:
        raise _bad(path, f"`engine_args` is over {ENGINE_ARGS_MAX} characters")
    return dict(raw)


def _routes(path: Path, raw) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(r, str) for r in raw) or len(raw) > ROUTES_MAX:
        raise _bad(path, f"`invoke.routes` must be a list of at most {ROUTES_MAX} route paths like \"/predict\"")
    try:
        return tuple(dict.fromkeys(normalize(r) for r in raw))
    except RouteError as e:
        raise _bad(path, f"`invoke.routes`: {e.detail}") from e
```

with `import json` at the top. In `_invoke`, pass `routes=_routes(path, raw.get("routes"))` to `InvokeConfig`. In `load_app`, pass `engine=_engine(path, data)`, `engine_args=_engine_args(path, data.get("engine_args"))`, `goal=_goal(path, data.get("scale"))`. In `dump_app`, after `d["target"] = cfg.target`, add `if cfg.engine: d["engine"] = cfg.engine`. After the `eks` block add:

```python
    if cfg.engine_args:
        d["engine_args"] = dict(cfg.engine_args)
    if cfg.goal != "balanced":
        d["scale"] = {"goal": cfg.goal}
```

and make the `invoke` dump write `routes` as a list (skip it when empty): `{k: (list(v) if k == "routes" else v) for k in INVOKE_KEYS if (v := getattr(cfg.invoke, k)) not in (None, ())}`.

- [ ] **Step 4: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_config.py -v && make lint && make test`
Expected: all pass.

- [ ] **Step 5: Commit (main session)**

```bash
git add src/gpubox/config.py tests/unit/test_config.py
git commit -m "feat(config): engine, [engine_args], [scale] goal and [invoke] routes in gpubox.toml"
```

---

### Task 6: Hub repo files at the pinned sha

Detection, selection and sizing need the repo's small JSON files. These are `config.json` (architectures, labels, `problem_type`, `quantization_config`, `auto_map`, KV shape), the tokenizer config (chat template, mask token), sentence-transformers' `modules.json`, the pooling configs, `config_sentence_transformers.json` (prompts, model type), `generation_config.json`, a processor's `chat_template.json` and `chat_template.jinja`. gpubox reads them with huggingface_hub at the commit plan pins. It reads a file only when the file list has it. It reads at most 8 MiB of each file.

**Files:**
- Create: `src/gpubox/detect/configs.py`, `tests/unit/test_detect_configs.py`, `tests/integration/hub/test_detect_configs_hub.py`
- Modify: `src/gpubox/detect/__init__.py` (`Detection.files`, `detect` reads them), `tests/unit/test_no_model_specific_code.py` (`ALLOWED` for `configs.py`)

**Interfaces:**
- Consumes: `detect.hub.HubMeta` (`repo`, `sha`, `files`).
- Produces:
  - `configs.RepoFiles` (frozen): `present: frozenset[str]`, `docs: dict[str, object]` (parsed JSON by repo path), `chat_template: str`. Properties: `config`, `tokenizer_config`, `generation_config`, `st_config` (dicts, `{}` when absent), `modules` (list of dicts). Methods: `module_config(kind: str) -> dict` (the config of the first module whose type ends with `kind`, for example `"Pooling"`), `has(path: str) -> bool`. Class attribute: `RepoFiles.EMPTY`
  - `configs.read(meta: HubMeta) -> RepoFiles` (the Hub). `configs.parse(present, texts: dict[str, bytes]) -> RepoFiles` (pure)
  - `Detection.files: RepoFiles = RepoFiles.EMPTY`

- [ ] **Step 1: Write the failing unit test `tests/unit/test_detect_configs.py`**

```python
"""The repo files detection reads (Task 6), parsed from bytes: no Hub here (the Hub path is in integration/hub)."""

import json

import pytest

from gpubox.detect.configs import RepoFiles, parse
from gpubox.detect.hub import HubMeta
from gpubox.errors import GpuboxError


def j(obj) -> bytes:
    return json.dumps(obj).encode()


def test_it_parses_the_files_and_finds_module_configs():
    files = parse(
        {"config.json", "modules.json", "1_Pooling/config.json", "tokenizer_config.json"},
        {
            "config.json": j({"architectures": ["XForSequenceClassification"], "id2label": {"0": "LABEL_0"}}),
            "modules.json": j([{"idx": 0, "path": "", "type": "sentence_transformers.models.Transformer"},
                               {"idx": 1, "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}]),
            "1_Pooling/config.json": j({"pooling_mode_cls_token": True}),
            "tokenizer_config.json": j({"chat_template": "{{ messages }}", "mask_token": "[MASK]"}),
        },
    )
    assert files.config["architectures"] == ["XForSequenceClassification"]
    assert files.module_config("Pooling") == {"pooling_mode_cls_token": True}
    assert files.chat_template == "{{ messages }}" and files.tokenizer_config["mask_token"] == "[MASK]"
    assert files.has("modules.json") and not files.has("2_Normalize")


def test_a_chat_template_comes_from_any_of_its_three_homes():
    assert parse({"chat_template.jinja"}, {"chat_template.jinja": b"{{ x }}"}).chat_template == "{{ x }}"
    assert parse({"chat_template.json"}, {"chat_template.json": j({"chat_template": "{{ y }}"})}).chat_template == "{{ y }}"
    listed = parse({"tokenizer_config.json"}, {"tokenizer_config.json": j({"chat_template": [
        {"name": "default", "template": "{{ z }}"}, {"name": "tool_use", "template": "t"}]})})
    assert listed.chat_template == "{{ z }}"


def test_bad_json_is_a_preflight_error_naming_the_file():
    with pytest.raises(GpuboxError) as e:
        parse({"config.json"}, {"config.json": b"{nope"})
    assert e.value.code == "bad-repo-file" and "config.json" in e.value.cause


def test_empty_is_empty():
    assert RepoFiles.EMPTY.config == {} and RepoFiles.EMPTY.modules == [] and RepoFiles.EMPTY.chat_template == ""


def meta(files) -> HubMeta:
    return HubMeta(repo="org/m", sha="0" * 40, library_name=None, pipeline_tag=None, architectures=(), tags=(),
                   gated=False, weights_bytes=1, files=tuple(files))


def test_a_listed_file_over_the_cap_is_refused_before_any_download():
    from gpubox.detect.configs import MAX_FILE, _download

    with pytest.raises(GpuboxError) as e:
        _download(meta([("config.json", MAX_FILE + 1)]), "config.json")
    assert e.value.code == "repo-file-too-large"


def test_an_unreachable_hub_is_hub_unreachable(tmp_path):
    """HF_HUB_OFFLINE with an empty cache, in a child process (the library reads the variable at import): the real
    hf_hub_download refuses the read with no network call, as it does for a user offline. Coverage follows the child
    (pyproject: patch = ["subprocess"])."""
    import os
    import subprocess
    import sys

    code = (
        "from gpubox.detect.configs import _download\n"
        "from gpubox.detect.hub import HubMeta\n"
        "from gpubox.errors import GpuboxError\n"
        "m = HubMeta(repo='org/m', sha='0' * 40, library_name=None, pipeline_tag=None, architectures=(), tags=(),"
        " gated=False, weights_bytes=1, files=(('config.json', 10),))\n"
        "try:\n    _download(m, 'config.json', tries=1)\nexcept GpuboxError as e:\n    print(e.code)\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60, check=True)
    assert r.stdout.strip() == "hub-unreachable"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_detect_configs.py -v`
Expected: `ModuleNotFoundError: No module named 'gpubox.detect.configs'`.

- [ ] **Step 3: Create `src/gpubox/detect/configs.py`**

```python
"""The small files of a Hub repo that decide its task, contract and engine (task-endpoints study 2.2 and 6.3), read at
the commit plan pins, never the weights. Files are read only when the repo's file list has them, at most 8 MiB each."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, ClassVar

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from gpubox.detect.hub import HubMeta

JSON_FILES = (
    "config.json",
    "tokenizer_config.json",
    "generation_config.json",
    "modules.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "1_Pooling/config.json",
)
TEXT_FILES = ("chat_template.jinja",)
MAX_FILE = 8 * 2**20


@dataclass(frozen=True)
class RepoFiles:
    present: frozenset[str] = frozenset()
    docs: dict = field(default_factory=dict)  # repo path -> parsed JSON
    chat_template: str = ""
    EMPTY: ClassVar[RepoFiles]

    def _doc(self, path: str) -> dict:
        d = self.docs.get(path)
        return d if isinstance(d, dict) else {}

    @property
    def config(self) -> dict:
        return self._doc("config.json")

    @property
    def tokenizer_config(self) -> dict:
        return self._doc("tokenizer_config.json")

    @property
    def generation_config(self) -> dict:
        return self._doc("generation_config.json")

    @property
    def st_config(self) -> dict:
        return self._doc("config_sentence_transformers.json")

    @property
    def modules(self) -> list[dict]:
        m = self.docs.get("modules.json")
        return [x for x in m if isinstance(x, dict)] if isinstance(m, list) else []

    def module_config(self, kind: str) -> dict:
        """The config of the first modules.json module whose type ends with `kind` (Pooling, Dense, ...).
        With no modules.json, TEI's own default place: 1_Pooling/config.json."""
        for m in self.modules:
            if str(m.get("type", "")).endswith("." + kind):
                return self._doc(str(PurePosixPath(m.get("path") or ".") / "config.json").lstrip("./"))
        return self._doc("1_Pooling/config.json") if kind == "Pooling" else {}

    def has(self, path: str) -> bool:
        return path in self.present or any(p.startswith(path.rstrip("/") + "/") for p in self.present)


RepoFiles.EMPTY = RepoFiles()


def _template(docs: dict, texts: dict[str, bytes]) -> str:
    if "chat_template.jinja" in texts:
        return texts["chat_template.jinja"].decode("utf-8", errors="replace")
    for path in ("tokenizer_config.json", "chat_template.json"):
        t = (docs.get(path) or {}).get("chat_template") if isinstance(docs.get(path), dict) else None
        if isinstance(t, list):  # named templates: the default one, else the first
            t = next((x.get("template") for x in t if x.get("name") == "default"), t[0].get("template") if t else "")
        if isinstance(t, str) and t:
            return t
    return ""


def parse(present: set[str] | frozenset[str], texts: dict[str, bytes]) -> RepoFiles:
    docs = {}
    for path, raw in texts.items():
        if path.endswith(".json"):
            try:
                docs[path] = json.loads(raw)
            except ValueError as e:
                raise GpuboxError(
                    "preflight", "bad-repo-file", f"the repo's {path} isn't valid JSON ({e})", "pick another revision"
                ) from e
    return RepoFiles(present=frozenset(present), docs=docs, chat_template=_template(docs, texts))


def _wanted(meta: HubMeta, modules: list[dict]) -> list[str]:
    names = {n for n, _ in meta.files}
    module_files = {f"{m['path']}/config.json" for m in modules if m.get("path") and isinstance(m.get("path"), str)}
    return [p for p in (*JSON_FILES, *TEXT_FILES, *sorted(module_files)) if p in names]


def _download(meta: HubMeta, path: str, tries: int = 3) -> bytes:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    size = dict(meta.files).get(path, 0)
    if size > MAX_FILE:
        raise GpuboxError("preflight", "repo-file-too-large", f"{meta.repo}'s {path} is {size} bytes", "pick another revision")
    for attempt in range(tries):
        try:
            with Path(hf_hub_download(meta.repo, path, revision=meta.sha)).open("rb") as fh:
                return fh.read(MAX_FILE + 1)
        except (HfHubHTTPError, OSError) as e:
            if attempt + 1 == tries:
                raise GpuboxError(
                    "preflight", "hub-unreachable", f"couldn't read {meta.repo}'s {path}: {type(e).__name__}",
                    "check your network, then plan again",
                ) from e
            time.sleep(2**attempt)
    raise AssertionError("unreachable")  # pragma: no cover  the loop returns or raises


def read(meta: HubMeta) -> RepoFiles:
    """The repo's small files at meta.sha (the Hub). modules.json first: it names the module configs to read."""
    texts: dict[str, bytes] = {}
    if "modules.json" in {n for n, _ in meta.files}:
        texts["modules.json"] = _download(meta, "modules.json")
    first = parse({"modules.json"} & texts.keys(), texts)
    for path in _wanted(meta, first.modules):
        if path not in texts:
            texts[path] = _download(meta, path)
    return parse({n for n, _ in meta.files}, texts)
```

- [ ] **Step 4: Carry the files on `Detection`.** First re-read the post-fix-round `src/gpubox/detect/__init__.py`, `cli._init` (it calls `detect(model_id, "main", target=target)`) and `targets.make_plan` (`detect(cfg.model, cfg.revision, target=cfg.target)`, then its own `gated-repo` refusal). Keep their contract. Keep the `*, target` keyword. Keep `check(meta, sized=target == "sagemaker")`, the M1 fix that `test_sagemakers_instance_sizes_refuse_no_init_for_another_target` pins. A gated repo must reach `make_plan`'s `gated-repo` refusal and init's `gated-repo` warning. It must not reach `hub-unreachable` after three retries of a download it can't make. In `src/gpubox/detect/__init__.py`:

```python
from dataclasses import dataclass, field

from gpubox.detect.configs import RepoFiles, read
from gpubox.detect.hub import HubMeta, fetch
from gpubox.detect.rules import accelerator, check, staged_bytes, task_of


@dataclass(frozen=True)
class Detection:
    meta: HubMeta
    task: str | None  # the Hub's pipeline_tag (or the library family's task): a hint, never a code path
    accelerator: str  # cpu | gpu: plan's default hardware when gpubox.toml sets no instance_type
    files: RepoFiles = field(default=RepoFiles.EMPTY)  # config.json and the other small files at meta.sha


def detect(repo: str, revision: str = "main", *, target: str = "sagemaker") -> Detection:
    """The size refusal uses the allowlist of the target deployed to: only SageMaker's (M1). A gated repo's files
    aren't read (they need a token gpubox doesn't hold): init warns and plan refuses `gated-repo` on meta.gated."""
    meta = fetch(repo, revision)
    check(meta, sized=target == "sagemaker")
    task = task_of(meta)
    files = RepoFiles.EMPTY if meta.gated else read(meta)
    return Detection(meta=meta, task=task, accelerator=accelerator(task, staged_bytes(meta)), files=files)
```

Add a case to `tests/integration/hub/test_detect_configs_hub.py`. It checks that a gated public repo's `detect` returns `files == RepoFiles.EMPTY` with no error. Pick a gated repo the existing hub tests already use for `gated-repo`, so no new model name appears.

- [ ] **Step 5: Allow the sentence-transformers file names in `configs.py`.** In `tests/unit/test_no_model_specific_code.py` `ALLOWED`, add:

```python
    (
        "src/gpubox/detect/configs.py",
        "config_sentence_transformers.json",
        2,
        "the file name embedding repos use for prompts and model type, which TEI and vLLM read too (study 6.3)",
    ),
    (
        "src/gpubox/detect/configs.py",
        "sentence_bert_config.json",
        1,
        "the file name embedding repos use for max_seq_length, which TEI reads too (study 6.3)",
    ),
```

(The guard counts each literal: a second use is a new code path and fails. If `configs.py` as written uses one of them a different number of times, set the count to what it uses and say so in the commit. `configs.py` names no module type: `module_config` matches on the type's last segment, so no library prefix needs an entry.)

- [ ] **Step 6: Write `tests/integration/hub/test_detect_configs_hub.py`**

```python
"""The real Hub: the small files at a pinned sha (Task 6). Fixture models are named only in tests."""

import pytest

from gpubox.detect.configs import read
from gpubox.detect.hub import fetch


@pytest.mark.network
def test_a_sentence_transformers_repo_gives_its_modules_and_pooling():
    files = read(fetch("BAAI/bge-small-en-v1.5", "main"))
    assert [m["type"].rsplit(".", 1)[-1] for m in files.modules] == ["Transformer", "Pooling", "Normalize"]
    assert files.module_config("Pooling")["pooling_mode_cls_token"] is True


@pytest.mark.network
def test_a_processor_chat_template_is_found():
    assert "image" in read(fetch("HuggingFaceTB/SmolVLM-256M-Instruct", "main")).chat_template.lower()


@pytest.mark.network
def test_a_repo_without_the_files_is_empty_not_an_error():
    files = read(fetch("microsoft/resnet-18", "main"))
    assert files.config["architectures"] == ["ResNetForImageClassification"] and files.modules == []
```

- [ ] **Step 7: Run the suites**

Run: `uv run --group dev pytest tests/unit/test_detect_configs.py -v && uv run --group dev pytest -m network tests/integration/hub/test_detect_configs_hub.py -v && make lint && make test && make test-hub`
Expected: all pass, the existing hub suite included (`detect` now reads files at every init and plan). (Existing unit tests that build `Detection(meta=..., task=..., accelerator=...)` keep working through the default.)

- [ ] **Step 8: Commit (main session)**

```bash
git add src/gpubox/detect/configs.py src/gpubox/detect/__init__.py tests/unit/test_detect_configs.py \
  tests/integration/hub/test_detect_configs_hub.py tests/unit/test_no_model_specific_code.py
git commit -m "feat(detect): read a repo's config, tokenizer, sentence-transformers and template files at the pinned sha"
```

---
### Task 7: Task catalog, vendored schemas, detection order, fixtures list

This task covers four sections of the study: 2.2 (detection), 3 (the task table), 4.3 (what each engine serves) and 6.2 (schemas and overlays). The production ruling revises them. Chat, completion, vision chat and LLM embedders/rerankers are vLLM rows. Encoder embeddings, rerank, sequence classification, sparse embeddings and similarity are TEI rows (TEI-native, one route). The other tasks are Ray rows. There is no Ray row for chat, completion or embeddings. A task is data: a catalog entry, examples and schema ids. Its Ray stub comes in Task 15.

**Files:**
- Create: `src/gpubox/serve_runtime/contract.py`, `src/gpubox/serve_runtime/errors.py`, `src/gpubox/serve_runtime/validate.py`, `src/gpubox/contracts/__init__.py`, `src/gpubox/contracts/catalog.json`, `src/gpubox/contracts/catalog.py`, `src/gpubox/contracts/overlays/openai.create-speech.json`, `src/gpubox/contracts/schemas/` (written by the script), `src/gpubox/contracts/examples/*`, `scripts/bump_schemas.py`, `tests/fixtures/models.json`, `tests/unit/test_contract.py`, `tests/unit/test_catalog.py`, `tests/unit/test_schemas.py`, `tests/unit/test_choose_task.py`, `tests/integration/hub/test_detect_tasks.py`, `tests/integration/hub/test_pipeline_tasks.py`. Also commit Task 3's `tests/integration/hub/test_vllm_prompt_parity.py` here (it needs `models.json`)
- Modify: `src/gpubox/detect/rules.py` (`choose_task`, `TaskChoice`), `tests/unit/test_no_model_specific_code.py` (`VENDORED` for the schemas)

**Interfaces:**
- Consumes: Task 6 `RepoFiles`, `HubMeta`. Task 1 `routes.normalize`.
- Produces:
  - `serve_runtime.contract.RouteSpec(path, family, shape, media: tuple[str, ...], accept="application/json", stream=False, schema="", example="", limits: dict = {}, alias_of="")`. `Contract(task, engine, routes: tuple[RouteSpec, ...], models: tuple[str, ...] = (), v=1)` with `.primary`, `.route(path) -> RouteSpec | None`, `.paths() -> list[str]`, `.to_dict()`, `Contract.from_dict(d)`, `Contract.load(path)`. `accepts(spec, content_type) -> bool`
  - `serve_runtime.errors.envelope(family, status, code, message, param=None) -> dict`. `family_of(path) -> str`. `class ContractError(Exception)(status, code, message, *, param=None, headers=None)` with `.body(family) -> dict`. `RETRY_AFTER = {"loading": "20"}`
  - `serve_runtime.validate.SchemaStore(root: Path)` with `.check(schema_id: str, doc) -> None` (raises `ContractError(400, "invalid-request", ...)` with `param` the JSON pointer)
  - `contracts.catalog.load() -> Catalog`. `Catalog.tasks: dict[str, TaskSpec]`, `Catalog.refused: dict[str, str]`, `Catalog.required: dict[str, tuple[str, ...]]` (route shape to the JSON keys a request must carry, and plan checks the smoke example against it), `Catalog.task(name) -> TaskSpec | None`, `Catalog.contract(task: str, engine: str, *, deployment: str, models: tuple[str, ...] = (), extra_routes: tuple[str, ...] = (), limits: dict[str, dict] | None = None) -> Contract`, `Catalog.example(name: str) -> bytes`
  - `TaskSpec(name, hub: tuple[str, ...], when: str, engines: dict[str, tuple[RouteSpec, ...]], ray: dict, url_media: bool)` where `ray` holds `stub`, `pipeline_task`, `heads`, `generation`
  - `detect.rules.TaskChoice(task: str, reason: str, notes: tuple[str, ...] = ())`. `detect.rules.choose_task(meta: HubMeta, files: RepoFiles, declared: str = "") -> TaskChoice`. Helpers: `label_count(config) -> int`, `is_sparse(meta, files) -> bool`, `is_cross_encoder(files) -> bool`, `is_one_label_scorer(files) -> bool`, `is_regression(files) -> bool`
  - `tests/fixtures/models.json`: `{"<repo>": {"sha": "...", "task": "<catalog task or 'refused:<code>'>", "use": ["detect", "t1", "t2"]}}`

- [ ] **Step 1: Write the failing tests `tests/unit/test_contract.py` and `tests/unit/test_catalog.py`**

```python
# tests/unit/test_contract.py
"""Contracts and their error envelopes (study 4.1 and 6.2), pure."""

import pytest

from gpubox.serve_runtime.contract import Contract, RouteSpec, accepts
from gpubox.serve_runtime.errors import ContractError, envelope, family_of

CHAT = RouteSpec("/v1/chat/completions", "openai", "openai.chat", ("application/json",), stream=True)
EMBED = RouteSpec("/embed", "tei", "tei.embed", ("application/json",), limits={"max_client_batch_size": 32})


def test_a_contract_round_trips_and_finds_routes_exactly():
    c = Contract("chat", "vllm", (CHAT,), models=("dep-1a2b3c", "org/m"))
    again = Contract.from_dict(c.to_dict())
    assert again == c and again.primary == CHAT and again.paths() == ["/v1/chat/completions"]
    assert c.route("/v1/chat/completions") == CHAT
    assert c.route("/v1/chat/completions/") is None and c.route("/V1/chat/completions") is None


@pytest.mark.parametrize(
    "media,ctype,ok",
    [
        (("application/json",), "application/json; charset=utf-8", True),
        (("application/json",), "text/plain", False),
        (("image/png", "image/jpeg"), "IMAGE/PNG", True),
        (("*",), "application/x-anything", True),
        (("multipart/form-data",), "multipart/form-data; boundary=x", True),
        (("application/json",), "", True),  # no type: the [invoke] default, JSON
    ],
)
def test_accepts_compares_the_media_type_only(media, ctype, ok):
    assert accepts(RouteSpec("/x", "raw", "raw", media), ctype) is ok


def test_envelopes_follow_the_route_family():
    assert envelope("openai", 404, "unknown-route", "no such route") == {
        "error": {"message": "no such route", "type": "invalid_request_error", "param": None, "code": "unknown-route"}
    }
    assert envelope("openai", 503, "loading", "still loading")["error"]["type"] == "server_error"
    assert envelope("tei", 413, "body-too-large", "too big") == {"error": "too big", "error_type": "body-too-large"}
    assert family_of("/v1/embeddings") == "openai" and family_of("/v2/rerank") == "rerank"
    assert family_of("/pipeline/fill-mask") == "tei" and family_of("/predict") == "tei"
    e = ContractError(400, "invalid-request", "bad", param="/inputs")
    assert e.body("openai")["error"]["param"] == "/inputs" and e.body("hf") == {"error": "bad", "error_type": "invalid-request"}
```

```python
# tests/unit/test_catalog.py
"""The task catalog (study 3, 4.3, 6.4; production ruling): every task's engines and routes, as data."""

import pytest

from gpubox.contracts import catalog
from gpubox.serve_runtime.routes import normalize

CAT = catalog.load()


def test_llm_tasks_are_vllm_only_and_encoders_are_tei_first():
    for task in ("chat", "completion", "vision-chat"):
        assert list(CAT.task(task).engines) == ["vllm"], task
    assert list(CAT.task("embeddings").engines) == ["tei", "vllm"]  # decision D1 may swap these two
    assert list(CAT.task("text-ranking").engines) == ["tei", "vllm"]
    assert list(CAT.task("text-classification").engines) == ["tei", "ray"]
    assert list(CAT.task("sparse-embeddings").engines) == ["tei"]
    assert list(CAT.task("automatic-speech-recognition").engines) == ["vllm", "ray"]  # vLLM on a GPU, Ray on CPU


TEXT_SHAPES = {"hf.text-classification", "hf.token-classification", "hf.zero-shot-classification", "hf.fill-mask",
               "hf.question-answering", "hf.summarization", "hf.text2text-generation", "hf.text-to-speech",
               "openai.speech"}


def test_every_ray_text_route_has_a_length_limit_and_no_batch_limit():
    """The HF task specs take one input per request (their schemas refuse arrays), so length is what binds."""
    for name, spec in CAT.tasks.items():
        for r in spec.engines.get("ray", ()):
            assert "max_client_batch_size" not in r.limits, (name, r.path)
            if r.shape in TEXT_SHAPES:
                assert {"max_input_length", "max_context_length"} & set(r.limits), (name, r.path)


def test_engine_routes_name_their_required_keys_and_limits_override_per_deployment():
    for name, spec in CAT.tasks.items():
        for engine, routes in spec.engines.items():
            if engine in {"tei", "vllm"} and routes[0].media == ("application/json",):
                assert CAT.required.get(routes[0].shape), (name, engine)
    c = CAT.contract("embeddings", "vllm", deployment="d", limits={"/v1/embeddings": {"max_client_batch_size": 76}})
    assert c.primary.limits["max_client_batch_size"] == 76


def test_no_ray_route_for_chat_completion_or_embeddings():
    for task in ("chat", "completion", "vision-chat", "embeddings", "sparse-embeddings", "text-ranking"):
        assert "ray" not in CAT.task(task).engines, task


def test_tei_contracts_have_one_route_and_ray_contracts_alias_predict():
    for name, spec in CAT.tasks.items():
        if "tei" in spec.engines:
            assert len(spec.engines["tei"]) == 1, name
        if "ray" in spec.engines and name != "custom":
            c = CAT.contract(name, "ray", deployment="dep-1a2b3c")
            assert c.route("/predict").alias_of == c.primary.path, name


def test_every_route_is_a_normal_path_with_an_example_or_a_file_input():
    for name, spec in CAT.tasks.items():
        for engine, routes in spec.engines.items():
            for r in routes:
                assert normalize(r.path.replace("{deployment}", "dep-1a2b3c")) == r.path.replace("{deployment}", "dep-1a2b3c")
                assert r.example or r.media == ("multipart/form-data",), (name, engine, r.path)
                if r.example:
                    assert CAT.example(r.example), r.example


def test_the_oip_route_names_the_deployment():
    c = CAT.contract("oip-v2", "ray", deployment="dep-1a2b3c")
    assert c.primary.path == "/v2/models/dep-1a2b3c/infer"


def test_custom_takes_its_declared_routes():
    c = CAT.contract("custom", "ray", deployment="dep-1a2b3c", extra_routes=("/score",))
    assert c.paths() == ["/predict", "/score"]


def test_refused_tasks_say_why():
    assert set(CAT.refused) >= {"translation", "text-to-image", "image-to-image", "audio-text-to-text"}
    assert all(len(why) > 40 for why in CAT.refused.values())
    with pytest.raises(KeyError):
        CAT.contract("translation", "ray", deployment="dep-1a2b3c")
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --group dev pytest tests/unit/test_contract.py tests/unit/test_catalog.py -v`
Expected: `ModuleNotFoundError` for `gpubox.serve_runtime.contract` and `gpubox.contracts`.

- [ ] **Step 3: Create `src/gpubox/serve_runtime/errors.py`**

```python
"""Error bodies per route family (study 4.1 and 6.2): the OpenAI envelope on OpenAI and Cohere routes, TEI's
{"error", "error_type"} on TEI, Hugging Face task, Open Inference and raw routes. The same shapes come from the Ray
runtime, gpubox's proxy and, for TEI and vLLM, the engines themselves."""

from __future__ import annotations

OPENAI_FAMILIES = ("openai", "rerank")
OPENAI_TYPES = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}
RETRY_AFTER = {"loading": "20", "waking": "30"}


def family_of(path: str) -> str:
    """The family of an error answered before a route is known (an unknown route, a bad key)."""
    if path.startswith(("/v1/rerank", "/v2/rerank")):
        return "rerank"
    return "openai" if path.startswith("/v1/") else "tei"


def envelope(family: str, status: int, code: str, message: str, param: str | None = None,
             request_id: str | None = None) -> dict:
    """The family's error body. `request_id` (gpubox's proxy, Task 8) goes inside OpenAI's error object and at the top
    level of TEI's shape, so a caller can quote it to `gpubox logs --request-id`."""
    rid = {"request_id": request_id} if request_id else {}
    if family in OPENAI_FAMILIES:
        kind = OPENAI_TYPES.get(status, "server_error" if status >= 500 else "invalid_request_error")
        return {"error": {"message": message, "type": kind, "param": param, "code": code, **rid}}
    return {"error": message, "error_type": code, **rid}


class ContractError(Exception):
    """A request the contract refuses, with its status, code and message; `.body(family)` is its error body."""

    def __init__(self, status: int, code: str, message: str, *, param: str | None = None, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.param = status, code, message, param
        self.headers = dict(headers or {})

    def body(self, family: str) -> dict:
        return envelope(family, self.status, self.code, self.message, self.param)
```

- [ ] **Step 4: Create `src/gpubox/serve_runtime/contract.py`**

```python
"""A deployment's contract (study 2.1): its task, engine and routes, each with its family, shape, media types, reply
type, streaming, request schema, example and limits. The plan carries it, the proxy enforces it, and Ray apps load it
from app/contract.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

JSON_TYPES = ("application/json",)


@dataclass(frozen=True)
class RouteSpec:
    path: str
    family: str  # openai | rerank | tei | hf | oip | raw
    shape: str  # openai.chat, tei.embed, hf.token-classification, oip.infer, raw, ...
    media: tuple[str, ...]  # request content types it takes; ("*",) is any
    accept: str = "application/json"  # its reply type
    stream: bool = False  # SSE with "stream": true, on an engine that streams
    schema: str = ""  # the request schema id (Ray routes), in SchemaStore
    example: str = ""  # an example request file in contracts/examples
    limits: dict = field(default_factory=dict)  # max_client_batch_size, max_input_length, max_audio_seconds
    alias_of: str = ""  # /predict on Ray: the primary route's alias


def media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def accepts(spec: RouteSpec, content_type: str) -> bool:
    """Whether a request's Content-Type is one the route takes (parameters such as charset or boundary ignored). No
    Content-Type counts as JSON, the [invoke] default."""
    got = media_type(content_type) or "application/json"
    return "*" in spec.media or got in spec.media or (got.endswith("+json") and "application/json" in spec.media)


@dataclass(frozen=True)
class Contract:
    task: str
    engine: str  # ray | tei | vllm
    routes: tuple[RouteSpec, ...]
    models: tuple[str, ...] = ()  # the names an OpenAI client may send as `model`
    v: int = 1

    @property
    def primary(self) -> RouteSpec:
        return self.routes[0]

    def route(self, path: str) -> RouteSpec | None:
        return next((r for r in self.routes if r.path == path), None)

    def paths(self) -> list[str]:
        return [r.path for r in self.routes]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["routes"] = [{**r, "media": list(r["media"])} for r in d["routes"]]
        d["models"] = list(self.models)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Contract:
        routes = tuple(RouteSpec(**{**r, "media": tuple(r["media"])}) for r in d["routes"])
        return cls(task=d["task"], engine=d["engine"], routes=routes, models=tuple(d.get("models", ())), v=d.get("v", 1))

    @classmethod
    def load(cls, path: Path) -> Contract:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
```

- [ ] **Step 5: Create `src/gpubox/serve_runtime/validate.py`**

```python
"""Request validation against vendored, self-contained JSON Schema 2020-12 documents (study 6.2). The schemas are
built at bump time (scripts/bump_schemas.py) with gpubox's overlays already applied, so nothing is patched at run time.
Unknown fields pass as extras: the vendored schemas don't set additionalProperties to false."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import TYPE_CHECKING

from jsonschema import Draft202012Validator

from .errors import ContractError

if TYPE_CHECKING:
    from pathlib import Path


def pointer(path) -> str:
    return "/" + "/".join(str(p) for p in path) if path else "/"


class SchemaStore:
    def __init__(self, root: Path):
        self.root = root

    @lru_cache(maxsize=64)  # noqa: B019  one store per app: the cache lives as long as the replica
    def validator(self, schema_id: str) -> Draft202012Validator:
        doc = json.loads((self.root / f"{schema_id}.json").read_text(encoding="utf-8"))
        return Draft202012Validator(doc)

    def check(self, schema_id: str, doc) -> None:
        if not schema_id:
            return
        errors = sorted(self.validator(schema_id).iter_errors(doc), key=lambda e: list(e.absolute_path))
        if errors:
            first = errors[0]
            raise ContractError(400, "invalid-request", f"{pointer(first.absolute_path)}: {first.message}",
                                param=pointer(first.absolute_path))
```

- [ ] **Step 6: Create `src/gpubox/contracts/catalog.json`**

```json
{
  "v": 1,
  "media": {
    "json": ["application/json"],
    "image": ["image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif", "image/bmp", "image/tiff", "image/x-image", "application/json"],
    "audio": ["audio/wav", "audio/x-wav", "audio/wave", "audio/flac", "audio/x-flac", "audio/ogg", "audio/mpeg", "application/json"],
    "multipart": ["multipart/form-data"],
    "any": ["*"]
  },
  "required": {
    "openai.chat": ["messages"], "openai.completion": ["prompt"], "openai.embeddings": ["input"],
    "cohere.rerank": ["query", "documents"], "tei.embed": ["inputs"], "tei.embed_sparse": ["inputs"],
    "tei.similarity": ["inputs"], "tei.rerank": ["query", "texts"], "tei.predict": ["inputs"]
  },
  "tasks": {
    "chat": {"hub": ["text-generation"], "when": "chat-template", "engines": {"vllm": [
      {"path": "/v1/chat/completions", "family": "openai", "shape": "openai.chat", "media": "json", "stream": true, "example": "chat.json"},
      {"path": "/v1/completions", "family": "openai", "shape": "openai.completion", "media": "json", "stream": true, "example": "completion.json"}]}},
    "completion": {"hub": ["text-generation"], "when": "no-chat-template", "engines": {"vllm": [
      {"path": "/v1/completions", "family": "openai", "shape": "openai.completion", "media": "json", "stream": true, "example": "completion.json"}]}},
    "vision-chat": {"hub": ["image-text-to-text", "image-to-text"], "when": "chat-template", "url_media": true, "engines": {"vllm": [
      {"path": "/v1/chat/completions", "family": "openai", "shape": "openai.chat", "media": "json", "stream": true, "example": "vision-chat.json"}]}},
    "embeddings": {"hub": ["feature-extraction", "sentence-similarity"], "engines": {
      "tei": [{"path": "/embed", "family": "tei", "shape": "tei.embed", "media": "json", "example": "embed.json", "limits": {"max_client_batch_size": 32}}],
      "vllm": [{"path": "/v1/embeddings", "family": "openai", "shape": "openai.embeddings", "media": "json", "example": "embeddings.json", "limits": {"max_client_batch_size": 256}}]}},
    "sparse-embeddings": {"hub": [], "engines": {
      "tei": [{"path": "/embed_sparse", "family": "tei", "shape": "tei.embed_sparse", "media": "json", "example": "embed.json", "limits": {"max_client_batch_size": 32}}]}},
    "sentence-similarity": {"hub": ["sentence-similarity"], "engines": {
      "tei": [{"path": "/similarity", "family": "tei", "shape": "tei.similarity", "media": "json", "example": "similarity.json", "limits": {"max_client_batch_size": 32}}]}},
    "text-ranking": {"hub": ["text-ranking"], "engines": {
      "tei": [{"path": "/rerank", "family": "tei", "shape": "tei.rerank", "media": "json", "example": "rerank-tei.json", "limits": {"max_client_batch_size": 32}}],
      "vllm": [{"path": "/v1/rerank", "family": "rerank", "shape": "cohere.rerank", "media": "json", "example": "rerank-cohere.json", "limits": {"max_client_batch_size": 256}},
               {"path": "/v2/rerank", "family": "rerank", "shape": "cohere.rerank", "media": "json", "example": "rerank-cohere.json", "limits": {"max_client_batch_size": 256}}]}},
    "text-classification": {"hub": ["text-classification"], "ray": {"stub": "pipeline", "pipeline_task": "text-classification", "heads": ["ForSequenceClassification"]}, "engines": {
      "tei": [{"path": "/predict", "family": "tei", "shape": "tei.predict", "media": "json", "example": "predict-tei.json", "limits": {"max_client_batch_size": 32}}],
      "ray": [{"path": "/pipeline/text-classification", "family": "hf", "shape": "hf.text-classification", "media": "json", "schema": "hf/text-classification.input", "example": "text-classification.json", "limits": {"max_input_length": 20000}}]}},
    "token-classification": {"hub": ["token-classification"], "ray": {"stub": "pipeline", "pipeline_task": "token-classification", "heads": ["ForTokenClassification"]}, "engines": {"ray": [
      {"path": "/pipeline/token-classification", "family": "hf", "shape": "hf.token-classification", "media": "json", "schema": "hf/token-classification.input", "example": "token-classification.json", "limits": {"max_input_length": 20000}}]}},
    "zero-shot-classification": {"hub": ["zero-shot-classification"], "ray": {"stub": "pipeline", "pipeline_task": "zero-shot-classification", "heads": ["ForSequenceClassification"]}, "engines": {"ray": [
      {"path": "/pipeline/zero-shot-classification", "family": "hf", "shape": "hf.zero-shot-classification", "media": "json", "schema": "hf/zero-shot-classification.input", "example": "zero-shot-classification.json", "limits": {"max_candidate_labels": 32, "max_input_length": 20000}}]}},
    "fill-mask": {"hub": ["fill-mask"], "ray": {"stub": "pipeline", "pipeline_task": "fill-mask", "heads": ["ForMaskedLM"]}, "engines": {"ray": [
      {"path": "/pipeline/fill-mask", "family": "hf", "shape": "hf.fill-mask", "media": "json", "schema": "hf/fill-mask.input", "example": "fill-mask.json", "limits": {"max_input_length": 20000}}]}},
    "question-answering": {"hub": ["question-answering"], "ray": {"stub": "qa", "heads": ["ForQuestionAnswering"]}, "engines": {"ray": [
      {"path": "/pipeline/question-answering", "family": "hf", "shape": "hf.question-answering", "media": "json", "schema": "hf/question-answering.input", "example": "question-answering.json", "limits": {"max_question_length": 2000, "max_context_length": 50000, "max_windows": 32}}]}},
    "summarization": {"hub": ["summarization"], "ray": {"stub": "seq2seq", "heads": ["ForConditionalGeneration"], "generation": true}, "engines": {"ray": [
      {"path": "/pipeline/summarization", "family": "hf", "shape": "hf.summarization", "media": "json", "schema": "hf/summarization.input", "example": "summarization.json", "limits": {"max_time_s": 55, "max_input_length": 50000}}]}},
    "text2text-generation": {"hub": ["text2text-generation"], "ray": {"stub": "seq2seq", "heads": ["ForConditionalGeneration"], "generation": true}, "engines": {"ray": [
      {"path": "/pipeline/text2text-generation", "family": "hf", "shape": "hf.text2text-generation", "media": "json", "schema": "hf/text2text-generation.input", "example": "text2text.json", "limits": {"max_time_s": 55, "max_input_length": 20000}}]}},
    "image-classification": {"hub": ["image-classification"], "ray": {"stub": "pipeline", "pipeline_task": "image-classification", "heads": ["ForImageClassification"]}, "engines": {"ray": [
      {"path": "/pipeline/image-classification", "family": "hf", "shape": "hf.image-classification", "media": "image", "schema": "hf/image-classification.input", "example": "image.png"}]}},
    "zero-shot-image-classification": {"hub": ["zero-shot-image-classification"], "ray": {"stub": "pipeline", "pipeline_task": "zero-shot-image-classification", "heads": []}, "engines": {"ray": [
      {"path": "/pipeline/zero-shot-image-classification", "family": "hf", "shape": "hf.zero-shot-image-classification", "media": "json", "schema": "hf/zero-shot-image-classification.input", "example": "zero-shot-image.json", "limits": {"max_candidate_labels": 32}}]}},
    "image-feature-extraction": {"hub": ["image-feature-extraction"], "ray": {"stub": "image-features", "heads": []}, "engines": {"ray": [
      {"path": "/pipeline/image-feature-extraction", "family": "hf", "shape": "hf.image-feature-extraction", "media": "image", "example": "image.png"}]}},
    "object-detection": {"hub": ["object-detection"], "ray": {"stub": "pipeline", "pipeline_task": "object-detection", "heads": ["ForObjectDetection"]}, "engines": {"ray": [
      {"path": "/pipeline/object-detection", "family": "hf", "shape": "hf.object-detection", "media": "image", "schema": "hf/object-detection.input", "example": "image.png"}]}},
    "image-segmentation": {"hub": ["image-segmentation"], "ray": {"stub": "pipeline", "pipeline_task": "image-segmentation", "heads": []}, "engines": {"ray": [
      {"path": "/pipeline/image-segmentation", "family": "hf", "shape": "hf.image-segmentation", "media": "image", "schema": "hf/image-segmentation.input", "example": "image.png", "limits": {"max_masks": 32}}]}},
    "zero-shot-object-detection": {"hub": ["zero-shot-object-detection"], "ray": {"stub": "pipeline", "pipeline_task": "zero-shot-object-detection", "heads": ["ForObjectDetection"]}, "engines": {"ray": [
      {"path": "/pipeline/zero-shot-object-detection", "family": "hf", "shape": "hf.zero-shot-object-detection", "media": "json", "schema": "hf/zero-shot-object-detection.input", "example": "zero-shot-detection.json", "limits": {"max_candidate_labels": 32}}]}},
    "image-to-text": {"hub": ["image-to-text"], "when": "no-chat-template", "ray": {"stub": "pipeline", "pipeline_task": "image-to-text", "heads": [], "generation": true}, "engines": {"ray": [
      {"path": "/pipeline/image-to-text", "family": "hf", "shape": "hf.image-to-text", "media": "image", "schema": "hf/image-to-text.input", "example": "image.png", "limits": {"max_time_s": 55}}]}},
    "automatic-speech-recognition": {"hub": ["automatic-speech-recognition"], "ray": {"stub": "asr", "heads": [], "generation": true}, "engines": {
      "vllm": [{"path": "/v1/audio/transcriptions", "family": "openai", "shape": "openai.transcription", "media": "multipart", "example": "transcription.multipart"}],
      "ray": [
      {"path": "/pipeline/automatic-speech-recognition", "family": "hf", "shape": "hf.automatic-speech-recognition", "media": "audio", "schema": "hf/automatic-speech-recognition.input", "example": "audio.wav", "limits": {"max_audio_seconds": 120, "max_time_s": 55}},
      {"path": "/v1/audio/transcriptions", "family": "openai", "shape": "openai.transcription", "media": "multipart", "limits": {"max_audio_seconds": 120, "max_time_s": 55}}]}},
    "audio-classification": {"hub": ["audio-classification"], "ray": {"stub": "pipeline", "pipeline_task": "audio-classification", "heads": ["ForAudioClassification", "ForSequenceClassification"]}, "engines": {"ray": [
      {"path": "/pipeline/audio-classification", "family": "hf", "shape": "hf.audio-classification", "media": "audio", "schema": "hf/audio-classification.input", "example": "audio.wav", "limits": {"max_audio_seconds": 120}}]}},
    "text-to-speech": {"hub": ["text-to-speech", "text-to-audio"], "ray": {"stub": "tts", "heads": [], "generation": true}, "engines": {"ray": [
      {"path": "/v1/audio/speech", "family": "openai", "shape": "openai.speech", "media": "json", "accept": "audio/wav", "schema": "openai/create-speech", "example": "speech-openai.json", "limits": {"max_input_length": 2000, "max_time_s": 55}},
      {"path": "/pipeline/text-to-speech", "family": "hf", "shape": "hf.text-to-speech", "media": "json", "accept": "audio/wav", "schema": "hf/text-to-speech.input", "example": "speech-hf.json", "limits": {"max_input_length": 2000, "max_time_s": 55}}]}},
    "oip-v2": {"hub": [], "ray": {"stub": "oip", "heads": []}, "engines": {"ray": [
      {"path": "/v2/models/{deployment}/infer", "family": "oip", "shape": "oip.infer", "media": "json", "schema": "oip/inference-request", "example": "oip-infer.json"},
      {"path": "/v2/models/{deployment}", "family": "oip", "shape": "oip.metadata", "media": "json", "example": "oip-metadata.json"}]}},
    "custom": {"hub": [], "ray": {"stub": "custom", "heads": []}, "engines": {"ray": [
      {"path": "/predict", "family": "raw", "shape": "raw", "media": "any", "accept": "*/*", "example": "predict.json"}]}}
  },
  "refused": {
    "translation": "translation needs sentencepiece, which the pinned Ray image lacks; it comes with M1b's vendored deps. Set task = \"custom\" and bring your own code meanwhile",
    "text-to-image": "image generation needs a diffusion library the pinned Ray image lacks; Ray CUDA with it vendored comes with M1b (spike E). Set task = \"custom\" meanwhile",
    "image-to-image": "image editing needs a diffusion library the pinned Ray image lacks; Ray CUDA with it vendored comes with M1b (spike E). Set task = \"custom\" meanwhile",
    "audio-text-to-text": "no audio-chat configuration is verified on the allowlisted GPU yet; set task = \"custom\" to serve it with your own code",
    "text-to-video": "video generation waits for the vLLM-Omni decision (product-decisions, Pending); set task = \"custom\" meanwhile",
    "image-to-video": "video generation waits for the vLLM-Omni decision (product-decisions, Pending); set task = \"custom\" meanwhile",
    "any-to-any": "any-to-any models wait for the vLLM-Omni decision (product-decisions, Pending); set task = \"custom\" meanwhile",
    "video-text-to-text": "video chat isn't verified on the allowlisted GPU yet; set task = \"custom\" to serve it with your own code"
  }
}
```

- [ ] **Step 7: Create `src/gpubox/contracts/__init__.py`** with the docstring `"""The task catalog: which contract each task kind has on each engine (task-endpoints study 3 and 4.3)."""`, and `src/gpubox/contracts/catalog.py`:

```python
"""The task catalog (catalog.json): each task kind's engines, in preference order, with each engine's routes, and the
tasks gpubox refuses with their reasons. Adding a task means data here, examples, and a Ray stub (Task 15) or nothing
more for an engine that serves it natively. No entry names a model or a model library."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from gpubox.serve_runtime.contract import Contract, RouteSpec

PREDICT = "/predict"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    hub: tuple[str, ...]
    when: str  # "", chat-template, no-chat-template
    engines: dict[str, tuple[RouteSpec, ...]]
    ray: dict = field(default_factory=dict)  # stub, pipeline_task, heads, generation
    url_media: bool = False  # requests may carry media URLs (vision chat): served isolated, URLs refused by the proxy


@dataclass(frozen=True)
class Catalog:
    tasks: dict[str, TaskSpec]
    refused: dict[str, str]
    required: dict[str, tuple[str, ...]] = field(default_factory=dict)  # shape -> the JSON keys a request must have

    def task(self, name: str) -> TaskSpec | None:
        return self.tasks.get(name)

    def contract(
        self,
        task: str,
        engine: str,
        *,
        deployment: str,
        models: tuple[str, ...] = (),
        extra_routes: tuple[str, ...] = (),
        limits: dict[str, dict] | None = None,
    ) -> Contract:
        """A deployment's contract. Ray catalog tasks also answer /predict, an alias of the primary route; `custom`
        takes its declared [invoke] routes; `{deployment}` in a path becomes the deployment ID. `limits` (route path
        to limits) overrides the catalog's per deployment: plan sizes vLLM's embedding batch from the model's
        dimension and caps audio seconds on CPU."""
        spec, over = self.tasks[task], dict(limits or {})
        routes = [
            RouteSpec(**{**r.__dict__, "path": r.path.replace("{deployment}", deployment),
                         "limits": {**r.limits, **over.get(r.path, {})}})
            for r in spec.engines[engine]
        ]
        if engine == "ray" and task != "custom" and routes[0].path != PREDICT:
            routes.append(RouteSpec(**{**routes[0].__dict__, "path": PREDICT, "alias_of": routes[0].path}))
        if task == "custom":
            base = routes[0]
            routes += [RouteSpec(**{**base.__dict__, "path": p, "example": ""}) for p in extra_routes if p != base.path]
        return Contract(task=task, engine=engine, routes=tuple(routes), models=models)

    def example(self, name: str) -> bytes:
        return resources.files("gpubox.contracts").joinpath("examples", name).read_bytes()


def _route(raw: dict, media: dict[str, list[str]]) -> RouteSpec:
    kinds = raw.get("media", "json")
    return RouteSpec(
        path=raw["path"],
        family=raw["family"],
        shape=raw["shape"],
        media=tuple(media[kinds] if isinstance(kinds, str) else kinds),
        accept=raw.get("accept", "application/json"),
        stream=bool(raw.get("stream", False)),
        schema=raw.get("schema", ""),
        example=raw.get("example", ""),
        limits=dict(raw.get("limits", {})),
    )


@lru_cache(maxsize=1)
def load() -> Catalog:
    doc = json.loads(resources.files("gpubox.contracts").joinpath("catalog.json").read_text())
    tasks = {
        name: TaskSpec(
            name=name,
            hub=tuple(t.get("hub", ())),
            when=t.get("when", ""),
            engines={e: tuple(_route(r, doc["media"]) for r in routes) for e, routes in t["engines"].items()},
            ray=dict(t.get("ray", {})),
            url_media=bool(t.get("url_media", False)),
        )
        for name, t in doc["tasks"].items()
    }
    required = {shape: tuple(keys) for shape, keys in doc.get("required", {}).items()}
    return Catalog(tasks=tasks, refused=dict(doc["refused"]), required=required)
```

- [ ] **Step 8: Create the examples in `src/gpubox/contracts/examples/`.** JSON files (one line each, UTF-8, ending in a newline):

| File | Content |
|---|---|
| `chat.json` | `{"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}` |
| `completion.json` | `{"prompt": "Once upon a time", "max_tokens": 16}` |
| `vision-chat.json` | `{"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe the image in one sentence."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,{image_base64}"}}]}], "max_tokens": 32}` |
| `embed.json` | `{"inputs": ["gpubox deploys models"]}` |
| `embeddings.json` | `{"input": ["gpubox deploys models"]}` |
| `similarity.json` | `{"inputs": {"source_sentence": "a cat", "sentences": ["a kitten", "a car"]}}` |
| `rerank-tei.json` | `{"query": "what is gpubox", "texts": ["a CLI that deploys models", "a fruit"]}` |
| `rerank-cohere.json` | `{"query": "what is gpubox", "documents": ["a CLI that deploys models", "a fruit"], "top_n": 2}` |
| `predict-tei.json` | `{"inputs": "I love this"}` |
| `text-classification.json` | `{"inputs": "I love this"}` |
| `token-classification.json` | `{"inputs": "Ada Lovelace joined Acme in London", "parameters": {"aggregation_strategy": "simple"}}` |
| `zero-shot-classification.json` | `{"inputs": "The team won 3-1", "parameters": {"candidate_labels": ["sports", "politics"]}}` |
| `fill-mask.json` | `{"inputs": "Paris is the {mask} of France"}` |
| `question-answering.json` | `{"inputs": {"question": "Who joined Acme?", "context": "Ada joined Acme in London."}}` |
| `summarization.json` | `{"inputs": "gpubox deploys any Hugging Face model into your own AWS account, privately, with a plan you approve, and scales it to zero when it is idle so it costs nothing between demos."}` |
| `text2text.json` | `{"inputs": "Rewrite politely: send me the file"}` |
| `zero-shot-image.json` | `{"inputs": "{image_base64}", "parameters": {"candidate_labels": ["a red square", "a blue circle"]}}` |
| `zero-shot-detection.json` | `{"inputs": "{image_base64}", "parameters": {"candidate_labels": ["a red square"]}}` |
| `speech-openai.json` | `{"input": "Hello from gpubox", "voice": "default", "response_format": "wav"}` |
| `speech-hf.json` | `{"inputs": "Hello from gpubox"}` |
| `oip-infer.json` | `{"inputs": [{"name": "x", "shape": [1, 4], "datatype": "FP32", "data": [1, 2, 3, 4]}]}` |
| `oip-metadata.json` | `{}` |
| `predict.json` | `{"inputs": "Hello, world"}` |

`init` fills `{mask}` and `{image_base64}` (Task 10 for engine tasks, Task 15 for Ray tasks). `{mask}` becomes the tokenizer's `mask_token` (else `[MASK]`), and `{image_base64}` becomes `image.png` as base64. Write the two binary examples with the standard library (deterministic bytes), then commit them:

```bash
uv run --group dev python - <<'EOF'
import math, struct, wave, zlib
from pathlib import Path
out = Path("src/gpubox/contracts/examples")
w = h = 32
rows = b"".join(b"\x00" + b"".join(bytes((200, 30, 30) if 8 <= x < 24 and 8 <= y < 24 else (240, 240, 240)) for x in range(w)) for y in range(h))
def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
(out / "image.png").write_bytes(png)
with wave.open(str(out / "audio.wav"), "wb") as f:
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
    f.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(16000)))
b = "gpuboxexample"  # the fixed boundary Catalog.example_type names for .multipart examples
form = (f'--{b}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
        f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
        'Content-Type: audio/wav\r\n\r\n').encode() + (out / "audio.wav").read_bytes() + f"\r\n--{b}--\r\n".encode()
(out / "transcription.multipart").write_bytes(form)
EOF
```

(`transcription.multipart` has no `model` field: the deployment is the model, and vLLM takes its served name as the default. If vLLM 0.30 requires the field, init writes the deployment ID into it. Spike V (d) shows which.)

- [ ] **Step 9: Write `scripts/bump_schemas.py`**

```python
"""Vendor the request schemas the Ray contract runtime validates (task-endpoints study 6.2) from their published
sources at pinned commits, as self-contained JSON Schema 2020-12 documents, then apply gpubox's overlays (RFC 6902 patches
in src/gpubox/contracts/overlays/, the only schema bytes gpubox writes). Writes src/gpubox/contracts/schemas/ and
SOURCES.json, and copies each source's licence. TEI and vLLM validate their own requests, so only Ray routes are here.

  uv run --group dev --group spike python scripts/bump_schemas.py write <huggingface.js commit> <openai-openapi commit> <open-inference-protocol commit>
  uv run --group dev --group spike python scripts/bump_schemas.py check
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import yaml  # PyYAML, in the spike group (cfn-lint depends on it)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src/gpubox/contracts/schemas"
OVERLAYS = REPO / "src/gpubox/contracts/overlays"
HF_TASKS = (
    "text-classification", "token-classification", "zero-shot-classification", "fill-mask", "question-answering",
    "summarization", "text2text-generation", "image-classification", "zero-shot-image-classification",
    "object-detection", "image-segmentation", "zero-shot-object-detection", "image-to-text",
    "automatic-speech-recognition", "audio-classification", "text-to-speech",
)
HF = "https://raw.githubusercontent.com/huggingface/huggingface.js/{c}/packages/tasks/src/tasks/{p}"
OPENAI = "https://raw.githubusercontent.com/openai/openai-openapi/{c}/openapi.json"
OIP = "https://raw.githubusercontent.com/kserve/open-inference-protocol/{c}/specification/protocol/open_inference_rest.yaml"
LICENSES = {
    "huggingface.js": "https://raw.githubusercontent.com/huggingface/huggingface.js/{c}/LICENSE",
    "openai-openapi": "https://raw.githubusercontent.com/openai/openai-openapi/{c}/LICENSE",
    "open-inference-protocol": "https://raw.githubusercontent.com/kserve/open-inference-protocol/{c}/LICENSE",
}


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310  fixed https URLs
        return r.read()


def nullable(node):
    """OpenAPI's `nullable: true` (in the HF specs under draft-06) as JSON Schema's `type: [..., "null"]`, and
    string defaults of "null" dropped, so `"prompt_name": null` validates (study 6.2)."""
    if isinstance(node, dict):
        node = {k: nullable(v) for k, v in node.items()}
        if node.pop("nullable", False) and "type" in node:
            t = node["type"]
            node["type"] = sorted({*(t if isinstance(t, list) else [t]), "null"})
        if node.get("default") == "null":
            node.pop("default")
        return node
    if isinstance(node, list):
        return [nullable(v) for v in node]
    return node


def bundle(root: dict, resolve) -> dict:
    """Inline every $ref into $defs (internal `#/definitions/X`, `#/components/schemas/X`, or another file's
    `<file>#/definitions/X` through `resolve(file)`), so the document stands alone."""
    defs: dict = {}

    def walk(node, here: dict):
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                file, _, frag = ref.partition("#")
                doc = resolve(file) if file else here
                target = doc
                for part in frag.strip("/").split("/"):
                    target = target[part]
                name = (file.rsplit("/", 1)[-1].removesuffix(".json") + "." if file else "") + frag.rsplit("/", 1)[-1]
                if name not in defs:
                    defs[name] = {}
                    defs[name] = walk(copy.deepcopy(target), doc)
                return {**{k: v for k, v in node.items() if k != "$ref"}, "$ref": f"#/$defs/{name}"}
            return {k: walk(v, here) for k, v in node.items() if k not in {"definitions", "$schema", "$id"}}
        if isinstance(node, list):
            return [walk(v, here) for v in node]
        return node

    body = walk(root, root)
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **body, **({"$defs": defs} if defs else {})}


def apply_patch(doc: dict, ops: list[dict]) -> dict:
    import jsonpatch  # dev only: overlays are applied here, never at run time

    return jsonpatch.apply_patch(doc, ops)


def build(hf_commit: str, oai_commit: str, oip_commit: str) -> dict[str, tuple[dict, dict]]:
    out: dict[str, tuple[dict, dict]] = {}
    cache: dict[str, dict] = {}

    def hf_file(path: str) -> dict:
        url = HF.format(c=hf_commit, p=path.removeprefix("/inference/src/tasks/"))
        cache.setdefault(url, json.loads(get(url)))
        return cache[url]

    for task in HF_TASKS:
        url = HF.format(c=hf_commit, p=f"{task}/spec/input.json")
        raw = get(url)
        doc = bundle(nullable(json.loads(raw)), hf_file)
        out[f"hf/{task}.input"] = (doc, {"source": url, "upstream_sha256": hashlib.sha256(raw).hexdigest(),
                                         "license": "huggingface.js"})
    raw = get(OPENAI.format(c=oai_commit))
    spec = json.loads(raw)
    speech = bundle({"$ref": "#/components/schemas/CreateSpeechRequest"}, lambda f: spec)
    speech = {**speech, **speech["$defs"].pop("CreateSpeechRequest")}
    speech.pop("$ref", None)
    out["openai/create-speech"] = (speech, {"source": OPENAI.format(c=oai_commit),
                                           "upstream_sha256": hashlib.sha256(raw).hexdigest(), "license": "openai-openapi"})
    raw = get(OIP.format(c=oip_commit))
    oip = yaml.safe_load(raw)
    req = bundle({"$ref": "#/components/schemas/inference_request"}, lambda f: oip)
    req = {**req, **req["$defs"].pop("inference_request")}
    req.pop("$ref", None)
    out["oip/inference-request"] = (req, {"source": OIP.format(c=oip_commit),
                                         "upstream_sha256": hashlib.sha256(raw).hexdigest(),
                                         "license": "open-inference-protocol"})
    for sid, (doc, meta) in list(out.items()):
        overlay = OVERLAYS / f"{sid.replace('/', '.')}.json"
        if overlay.exists():
            ops = json.loads(overlay.read_text())
            out[sid] = (apply_patch(doc, ops["patch"]), {**meta, "overlay": overlay.name, "overlay_version": ops["v"]})
    return out


def write(hf_commit: str, oai_commit: str, oip_commit: str) -> None:
    sources = {"commits": {"huggingface.js": hf_commit, "openai-openapi": oai_commit, "open-inference-protocol": oip_commit},
               "schemas": {}}
    for sid, (doc, meta) in build(hf_commit, oai_commit, oip_commit).items():
        path = OUT / f"{sid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
        path.write_text(text)
        sources["schemas"][sid] = {**meta, "sha256": hashlib.sha256(text.encode()).hexdigest()}
    (OUT / "LICENSES").mkdir(exist_ok=True)
    for name, url in LICENSES.items():
        commit = sources["commits"][name]
        (OUT / "LICENSES" / f"{name}.txt").write_bytes(get(url.format(c=commit)))
    sources["source"] = "scripts/bump_schemas.py"
    sources["sha256"] = hashlib.sha256(json.dumps(sources["schemas"], sort_keys=True).encode()).hexdigest()
    (OUT / "SOURCES.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")


def check() -> int:
    sources = json.loads((OUT / "SOURCES.json").read_text())
    c = sources["commits"]
    drift = [sid for sid, (doc, _) in build(c["huggingface.js"], c["openai-openapi"], c["open-inference-protocol"]).items()
             if json.dumps(doc, indent=1, sort_keys=True) + "\n" != (OUT / f"{sid}.json").read_text()]
    print("drift: " + ", ".join(drift) if drift else "no drift")
    return 1 if drift else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["write"] and len(sys.argv) == 5:
        write(*sys.argv[2:5])
    elif sys.argv[1:2] == ["check"]:
        raise SystemExit(check())
    else:
        raise SystemExit(__doc__)
```

Add `jsonpatch>=1.33` to the `dev` dependency group in `pyproject.toml`.

- [ ] **Step 10: Write the one overlay `src/gpubox/contracts/overlays/openai.create-speech.json`.** OpenAI 2.3.0 requires `model`. The deployment is the model, so the overlay makes it optional (study 3, Notes):

```json
{"v": 1, "why": "the deployment is the model: `model` is optional, as vLLM makes it", "patch": [
  {"op": "test", "path": "/required", "value": ["model", "input", "voice"]},
  {"op": "replace", "path": "/required", "value": ["input", "voice"]}
]}
```

(If the `test` op fails at bump time, OpenAI changed `required`: read the new list, keep `model` out of it, and bump `v`.)

- [ ] **Step 11: Vendor the schemas.** Resolve each source's current commit, then write:

```bash
HF=$(git ls-remote https://github.com/huggingface/huggingface.js refs/heads/main | cut -f1)
OAI=$(git ls-remote https://github.com/openai/openai-openapi refs/heads/main | cut -f1)
OIP=$(git ls-remote https://github.com/kserve/open-inference-protocol refs/heads/main | cut -f1)
uv run --group dev --group spike python scripts/bump_schemas.py write "$HF" "$OAI" "$OIP"
```

Expected: 18 schema files under `src/gpubox/contracts/schemas/{hf,openai,oip}/`, `SOURCES.json`, three licence texts. Read the licences: huggingface.js and openai-openapi must be MIT and open-inference-protocol Apache-2.0 (the study marked this unverified). If any isn't, stop and ask the human before committing.

- [ ] **Step 12: Mark the schemas vendored.** In `tests/unit/test_no_model_specific_code.py` `VENDORED` add `("src/gpubox/contracts/schemas/SOURCES.json", "the commits, URLs and hashes of the vendored request schemas (scripts/bump_schemas.py)")`, and change `product_files` to also skip every path under `src/gpubox/contracts/schemas/` (the vendored schema bodies quote upstream examples). Then write `tests/unit/test_schemas.py`:

```python
"""The vendored schemas (Task 7): self-contained 2020-12 documents, hashed in SOURCES.json, and every Ray route's
example is valid against its schema (study 6.2's unit test)."""

import hashlib
import json
from importlib import resources
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from gpubox.contracts import catalog
from gpubox.serve_runtime.validate import SchemaStore

ROOT = Path(str(resources.files("gpubox.contracts").joinpath("schemas")))
SOURCES = json.loads((ROOT / "SOURCES.json").read_text())


@pytest.mark.parametrize("sid", sorted(SOURCES["schemas"]))
def test_each_schema_is_valid_self_contained_and_hashed(sid):
    text = (ROOT / f"{sid}.json").read_text()
    doc = json.loads(text)
    Draft202012Validator.check_schema(doc)
    assert "$ref" not in json.dumps(doc).replace('"$ref": "#/$defs/', "")  # every $ref is internal
    assert hashlib.sha256(text.encode()).hexdigest() == SOURCES["schemas"][sid]["sha256"]


def test_every_ray_json_example_validates_against_its_route_schema():
    cat, store = catalog.load(), SchemaStore(ROOT)
    for spec in cat.tasks.values():
        for r in spec.engines.get("ray", ()):
            if r.schema and r.example.endswith(".json"):
                text = cat.example(r.example).decode().replace("{mask}", "[MASK]").replace("{image_base64}", "AAAA")
                store.check(r.schema, json.loads(text))


def test_the_speech_overlay_made_model_optional():
    req = json.loads((ROOT / "openai/create-speech.json").read_text())["required"]
    assert "model" not in req and {"input", "voice"} <= set(req)


def test_null_values_are_accepted_where_the_spec_says_nullable():
    store = SchemaStore(ROOT)
    store.check("hf/text-classification.input", {"inputs": "x", "parameters": None})
```

(The last test can fail because that spec has no nullable `parameters`. Then pick a field the bump's `nullable` pass converted. Read it from the generated file, and use it.)

- [ ] **Step 13: Write the failing detection test `tests/unit/test_choose_task.py`**

```python
"""The study's detection order (2.2) on real configs read once from the Hub and written here as data: pure."""

import json

import pytest

from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.detect.rules import choose_task


def meta(tag=None, library=None, tags=(), files=("config.json",)) -> HubMeta:
    return HubMeta(repo="org/m", sha="0" * 40, library_name=library, pipeline_tag=tag, architectures=(), tags=tuple(tags),
                   gated=False, weights_bytes=1, files=tuple((f, 10) for f in files))


def repo(**docs) -> object:
    texts = {k.replace("__", "/").replace("_dot_", "."): (v if isinstance(v, bytes) else json.dumps(v).encode())
             for k, v in docs.items()}
    return parse(set(texts), texts)


CE = {"architectures": ["XForSequenceClassification"], "id2label": {"0": "LABEL_0"},
      "sbert_ce_default_activation_function": "torch.nn.modules.linear.Identity"}
ONE = {"architectures": ["XForSequenceClassification"], "id2label": {"0": "LABEL_0"}}
REG = {**ONE, "problem_type": "regression"}


@pytest.mark.parametrize(
    "m,files,declared,task",
    [
        (meta("text-generation"), repo(tokenizer_config_dot_json={"chat_template": "{{x}}"}), "", "chat"),
        (meta("text-generation"), repo(config_dot_json={}), "", "completion"),
        (meta("image-text-to-text"), repo(config_dot_json={}), "", "vision-chat"),
        (meta("image-to-text"), repo(chat_template_dot_jinja=b"{{x}}"), "", "vision-chat"),
        (meta("image-to-text"), repo(config_dot_json={}), "", "image-to-text"),
        (meta("feature-extraction"), repo(config_dot_json={}), "", "embeddings"),
        (meta("sentence-similarity", "sentence-transformers"), repo(config_dot_json={}), "", "embeddings"),
        (meta("sentence-similarity"), repo(config_dot_json={}), "", "sentence-similarity"),
        (meta("feature-extraction"), repo(modules_dot_json=[{"path": "", "type": "sentence_transformers.sparse_encoder.models.MLMTransformer"}]), "", "sparse-embeddings"),
        (meta("text-classification"), repo(config_dot_json=CE), "", "text-ranking"),
        (meta("text-classification"), repo(config_dot_json=ONE), "", "text-classification"),
        (meta(None), repo(config_dot_json=ONE), "", "text-ranking"),  # TEI's rule, only without a tag
        (meta(None), repo(config_dot_json=REG), "", "custom"),  # a regression scorer is no reranker
        (meta(None, "sentence-transformers"), repo(config_dot_json={}), "", "embeddings"),
        (meta(None, "gliner2"), repo(config_dot_json={}), "", "custom"),
        (meta("depth-estimation"), repo(config_dot_json={}), "", "custom"),
        (meta("translation"), repo(config_dot_json={}), "", "translation"),  # refused later, with its reason
        (meta("text-classification"), repo(config_dot_json=CE), "text-classification", "text-classification"),
        (meta("text-generation"), repo(config_dot_json={}), "custom", "custom"),
        (meta(None), repo(config_dot_json={}), "text-generation", "completion"),  # an older init's Hub tag
    ],
)
def test_detection_order(m, files, declared, task):
    assert choose_task(m, files, declared).task == task


def test_a_one_label_classifier_gets_a_hint_and_reasons_name_their_source():
    got = choose_task(meta("text-classification"), repo(config_dot_json=ONE))
    assert any('task = "text-ranking"' in n for n in got.notes)
    ce = choose_task(meta("text-classification"), repo(config_dot_json=CE))
    assert "config.json" in ce.reason and "text-classification" in ce.reason
```

(`repo(...)`'s keyword names stand in for paths: `__` is `/` and `_dot_` is `.`.)

- [ ] **Step 14: Implement `choose_task` in `src/gpubox/detect/rules.py`.** Append:

```python
@dataclass(frozen=True)
class TaskChoice:
    task: str  # a catalog task, a refused task, or "custom"
    reason: str  # one line: why, naming the file or tag it came from
    notes: tuple[str, ...] = ()  # hints init and plan print


CROSS_ENCODER_KEY = "sbert_ce_default_activation_function"  # config.json: the cross-encoder signal (study 2.2)
SPARSE_MODULE = ".sparse_encoder."  # modules.json types of a sparse encoder
HUB_ALIASES = {"text-to-audio": "text-to-speech"}


def label_count(config: dict) -> int:
    """The Hub config rule: id2label's size, else num_labels, else 2 (PretrainedConfig's default)."""
    id2label = config.get("id2label")
    if isinstance(id2label, dict) and id2label:
        return len(id2label)
    n = config.get("num_labels")
    return n if isinstance(n, int) and n > 0 else 2


def _archs(files: RepoFiles) -> list[str]:
    a = files.config.get("architectures")
    return [x for x in a if isinstance(x, str)] if isinstance(a, list) else []


def is_regression(files: RepoFiles) -> bool:
    return files.config.get("problem_type") == "regression"


def is_one_label_scorer(files: RepoFiles) -> bool:
    return (
        any(a.endswith("ForSequenceClassification") for a in _archs(files))
        and label_count(files.config) == 1
        and not is_regression(files)
    )


def is_sparse(meta: HubMeta, files: RepoFiles) -> bool:
    return (
        any(SPARSE_MODULE in str(m.get("type", "")) for m in files.modules)
        or files.st_config.get("model_type") == "SparseEncoder"
        or "sparse-encoder" in meta.tags
    )


def is_cross_encoder(files: RepoFiles) -> bool:
    return CROSS_ENCODER_KEY in files.config or files.st_config.get("model_type") == "CrossEncoder"


def _from_tag(tag: str, meta: HubMeta, files: RepoFiles, where: str) -> TaskChoice:
    from gpubox.contracts import catalog

    cat, template = catalog.load(), bool(files.chat_template)
    library = meta.library_name or next((t for t in meta.tags if t in LIBRARY_TASKS), None)
    tag = HUB_ALIASES.get(tag, tag)
    if tag == "text-generation":
        return TaskChoice("chat" if template else "completion",
                          f"{where} text-generation, {'with' if template else 'without'} a chat template",
                          ("chat template found: a base model with a template may answer poorly; read the model card",)
                          if template else ())
    if tag == "image-text-to-text" or (tag == "image-to-text" and template):
        return TaskChoice("vision-chat", f"{where} {tag}" + (" with a chat template" if tag == "image-to-text" else ""))
    if tag == "feature-extraction":
        return TaskChoice("embeddings", f"{where} feature-extraction")
    if tag == "sentence-similarity":
        if LIBRARY_TASKS.get(library or "") == "feature-extraction":
            return TaskChoice("embeddings", f"{where} sentence-similarity, from a library whose models embed text")
        return TaskChoice("sentence-similarity", f"{where} sentence-similarity")
    if tag == "text-classification":
        if is_cross_encoder(files):
            return TaskChoice("text-ranking", f"config.json: cross-encoder metadata; {where} text-classification")
        notes = ('a 1-label classifier: set task = "text-ranking" in gpubox.toml if it is a cross-encoder',) \
            if is_one_label_scorer(files) else ()
        return TaskChoice("text-classification", f"{where} text-classification", notes)
    if tag in cat.tasks or tag in cat.refused:
        return TaskChoice(tag, f"{where} {tag}")
    return TaskChoice("custom", f"{where} {tag}, which has no gpubox contract: your own code serves it",
                      ('write load and predict in app/deployment.py; set task = "oip-v2" for tensor I/O',))


def choose_task(meta: HubMeta, files: RepoFiles, declared: str = "") -> TaskChoice:
    """The study's detection order (2.2): gpubox.toml's task, a sparse encoder, the Hub tag with its promotions, the
    1-label rule and the library family without a tag, else custom. A declared value that isn't a catalog task (an
    older init wrote the Hub's tag) is read as the tag."""
    from gpubox.contracts import catalog

    cat = catalog.load()
    if declared and (declared in cat.tasks or declared in cat.refused):
        return TaskChoice(declared, "gpubox.toml sets task")
    if is_sparse(meta, files):
        return TaskChoice("sparse-embeddings", "modules.json: a sparse encoder")
    if declared:
        return _from_tag(declared, meta, files, "gpubox.toml's task")
    if meta.pipeline_tag:
        return _from_tag(meta.pipeline_tag, meta, files, "the Hub tag")
    if is_one_label_scorer(files):
        return TaskChoice("text-ranking", "config.json: a 1-label sequence classifier and no Hub tag (TEI's rule)")
    family = meta.library_name or next((t for t in meta.tags if t in LIBRARY_TASKS), None)
    if LIBRARY_TASKS.get(family or "") == "feature-extraction":
        return TaskChoice("embeddings", f"library {family}, whose models embed text, and no Hub tag")
    return TaskChoice("custom", "no Hub tag and no library that names a task: your own code serves it",
                      ('write load and predict in app/deployment.py; set task = "oip-v2" for tensor I/O',))
```

with `from dataclasses import dataclass` and, under `TYPE_CHECKING`, `from gpubox.detect.configs import RepoFiles`. Keep the one `sentence-transformers` literal `rules.py` already has (`LIBRARY_TASKS`, `ALLOWED` once): the library checks go through `LIBRARY_TASKS`, and no string names a library, so the guard's count stays 1. `CROSS_ENCODER_KEY` and `SPARSE_MODULE` match no guarded name and need no entry.

- [ ] **Step 15: Write `tests/fixtures/models.json`.** Every fixture model is public and ungated (study 6.5). Pin each at its current commit:

```bash
uv run --group dev python - <<'EOF'
import json
from huggingface_hub import HfApi
FIX = {
 "HuggingFaceTB/SmolLM2-135M-Instruct": ("chat", ["detect"]),
 "HuggingFaceTB/SmolLM2-135M": ("completion", ["detect"]),
 "Qwen/Qwen3-0.6B": ("chat", ["detect", "t2"]),
 "HuggingFaceTB/SmolVLM-256M-Instruct": ("vision-chat", ["detect", "t2"]),
 "BAAI/bge-small-en-v1.5": ("embeddings", ["detect", "t1", "t2"]),
 "sentence-transformers/all-MiniLM-L6-v2": ("embeddings", ["detect", "t1", "t2"]),
 "Qwen/Qwen3-Embedding-0.6B": ("embeddings", ["detect", "t2"]),
 "prithivida/Splade_PP_en_v1": ("sparse-embeddings", ["detect", "t1", "t2"]),
 "cross-encoder/ms-marco-MiniLM-L6-v2": ("text-ranking", ["detect", "t1", "t2"]),
 "BAAI/bge-reranker-base": ("text-classification", ["detect"]),
 "Qwen/Qwen3-Reranker-0.6B": ("text-ranking", ["detect", "t2"]),
 "HuggingFaceFW/fineweb-edu-classifier": ("text-classification", ["detect", "t1", "t2"]),
 "SamLowe/roberta-base-go_emotions": ("text-classification", ["detect", "t1"]),  # multi-label (problem_type): Ray
 "distilbert/distilbert-base-uncased-finetuned-sst-2-english": ("text-classification", ["detect", "t1", "t2"]),
 "dslim/distilbert-NER": ("token-classification", ["detect", "t1", "t2"]),
 "typeform/distilbert-base-uncased-mnli": ("zero-shot-classification", ["detect", "t1"]),
 "distilbert/distilbert-base-uncased": ("fill-mask", ["detect", "t1"]),
 "distilbert/distilbert-base-cased-distilled-squad": ("question-answering", ["detect", "t1"]),
 "Falconsai/text_summarization": ("summarization", ["detect", "t1", "t2"]),
 "Helsinki-NLP/opus-mt-en-de": ("refused:translation", ["detect"]),
 "microsoft/resnet-18": ("image-classification", ["detect", "t1", "t2"]),
 "openai/clip-vit-base-patch32": ("zero-shot-image-classification", ["detect", "t1"]),
 "facebook/dinov2-small": ("image-feature-extraction", ["detect", "t1"]),
 "hustvl/yolos-tiny": ("object-detection", ["detect", "t1", "t2"]),
 "google/owlvit-base-patch32": ("zero-shot-object-detection", ["detect", "t1"]),
 "nvidia/segformer-b0-finetuned-ade-512-512": ("image-segmentation", ["detect", "t1"]),
 "nlpconnect/vit-gpt2-image-captioning": ("image-to-text", ["detect", "t1"]),
 "openai/whisper-tiny": ("automatic-speech-recognition", ["detect", "t1", "t2"]),
 "openai/whisper-large-v3-turbo": ("automatic-speech-recognition", ["detect", "t2"]),  # vLLM transcription on a GPU
 "superb/wav2vec2-base-superb-ks": ("audio-classification", ["detect", "t1"]),
 "facebook/mms-tts-eng": ("text-to-speech", ["detect", "t1", "t2"]),
 "hf-internal-testing/tiny-stable-diffusion-torch": ("refused:text-to-image", ["detect"]),
 "hexgrad/Kokoro-82M": ("text-to-speech", ["detect"]),
 "fastino/gliner2-base-v1": ("custom", ["detect"]),
 "Qwen/Qwen2.5-0.5B-Instruct-AWQ": ("chat", ["detect"]),
 "Qwen/Qwen2.5-0.5B-Instruct-GGUF": ("refused:no-weights", ["detect"]),
}
api = HfApi()
out = {repo: {"sha": api.model_info(repo).sha, "task": task, "use": use} for repo, (task, use) in FIX.items()}
open("tests/fixtures/models.json", "w").write(json.dumps(out, indent=1, sort_keys=True) + "\n")
EOF
```

- [ ] **Step 16: Write `tests/integration/hub/test_detect_tasks.py`**

```python
"""Detection on the live Hub at pinned shas (study 6.5): every fixture model's task, from its real files."""

import json
from pathlib import Path

import pytest

from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import choose_task
from gpubox.errors import GpuboxError

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(FIXTURES))
def test_each_fixture_detects_its_task(repo):
    want = FIXTURES[repo]["task"]
    if want == "refused:no-weights":
        from gpubox.detect import detect

        with pytest.raises(GpuboxError) as e:
            detect(repo, FIXTURES[repo]["sha"])
        assert e.value.code == "no-weights"
        return
    meta = fetch(repo, FIXTURES[repo]["sha"])
    got = choose_task(meta, read(meta)).task
    assert got == want.removeprefix("refused:"), (repo, got)
```

Then write the $0 probe that moves Task 15's biggest catalog risk to the front: `tests/integration/hub/test_pipeline_tasks.py`. It runs in the `models` group with transformers 5.19, the version the pinned Ray image has. It downloads no model.

```python
"""Every name the catalog and the Ray stubs give the Hub library exists in the pinned version (Task 7): each Ray
task's pipeline_task, and each Auto class the stubs load. Task 15 would otherwise find a renamed or removed one last."""

import importlib

import pytest

from gpubox.contracts import catalog

CAT = catalog.load()
PIPELINE_TASKS = sorted({s.ray["pipeline_task"] for s in CAT.tasks.values() if s.ray.get("pipeline_task")}
                        | {"image-feature-extraction", "automatic-speech-recognition", "text-to-speech"})
AUTO = ("AutoModelForSequenceClassification", "AutoModelForTokenClassification", "AutoModelForMaskedLM",
        "AutoModelForImageClassification", "AutoModelForObjectDetection", "AutoModelForZeroShotObjectDetection",
        "AutoModelForAudioClassification", "AutoModelForQuestionAnswering", "AutoModelForSeq2SeqLM", "AutoTokenizer")


@pytest.mark.network
@pytest.mark.parametrize("task", PIPELINE_TASKS)
def test_the_pipeline_task_exists_in_the_pinned_library(task):
    lib = importlib.import_module("transformers")
    assert lib.__version__.startswith("5.19"), lib.__version__
    lib.pipelines.check_task(task)  # raises KeyError for a task the version doesn't have


@pytest.mark.network
def test_every_auto_class_the_stubs_load_exists():
    lib = importlib.import_module("transformers")
    assert [a for a in AUTO if not hasattr(lib, a)] == []
```

(The test carries the `network` mark, so it runs in the hub suite. The hub suite syncs the `models` group from Task 15 on. Until then, run it with `--group models` by hand. A missing name is a finding for the catalog now, not in Task 15. Change the row's `pipeline_task`, or move the task to an Auto-class stub, generically.)

- [ ] **Step 17: Run the suites**

Run: `uv run --group dev pytest tests/unit/test_contract.py tests/unit/test_catalog.py tests/unit/test_schemas.py tests/unit/test_choose_task.py -v && uv run --group dev pytest -m network tests/integration/hub/test_detect_tasks.py -v && uv run --group dev --group models pytest -m network tests/integration/hub/test_pipeline_tasks.py tests/integration/hub/test_vllm_prompt_parity.py -v && make lint && make test && make test-hub`
Expected: all pass. The parity test passes after spike V runs. Until then it is the one expected failure, and Task 7 commits without it. A Hub fixture whose task differs is a finding. Read its files: either the fixture's expected task or the rule is wrong. Fix the rule only with a generic signal, never a model name.

- [ ] **Step 18: Commit (main session)**

```bash
git add src/gpubox/serve_runtime/contract.py src/gpubox/serve_runtime/errors.py src/gpubox/serve_runtime/validate.py \
  src/gpubox/contracts scripts/bump_schemas.py src/gpubox/detect/rules.py tests/fixtures/models.json \
  tests/unit/test_contract.py tests/unit/test_catalog.py tests/unit/test_schemas.py tests/unit/test_choose_task.py \
  tests/integration/hub/test_detect_tasks.py tests/integration/hub/test_pipeline_tasks.py \
  tests/integration/hub/test_vllm_prompt_parity.py tests/unit/test_no_model_specific_code.py pyproject.toml uv.lock
git commit -m "feat(contracts): the task catalog, vendored schemas with overlays, and the study's detection order"
```

---

### Task 8: The `/r/` proxy surface

The study's 4.4, with question 5 answered: a stable key in gpubox's state directory. `/r/` belongs to `gpubox ui` (under P6, the broker). `http://127.0.0.1:<port>/r/<deployment>/<route>` takes standard paths. `OpenAI(base_url=".../r/<deployment>/v1", api_key=<key>)`, LiteLLM, httpx or curl can therefore call a private deployment. Before any AWS call it checks the deployed contract's routes, the size cap, the media type, the OpenAI `model` name, media URLs and token-ID inputs. It sends the body, Content-Type and Accept unchanged with `route=<path>` (none for TEI). It never wakes a deployment. It restores the container's own status and body from SageMaker's `ModelError`. It is built for parallel callers. It holds one set of botocore clients per deployment, never one per request from the shared, non-thread-safe boto3 Session. It reads a copy count at most every 5 s while copies are up. Per-deployment caps on calls and streams answer 429 with `Retry-After` when full. Every call carries a request ID. The proxy sends the ID as `InferenceId` and returns it as `x-request-id` and in error bodies. It also writes the ID to an access log that `gpubox logs --request-id` reads. Real token streaming through it comes in Task 11. Until then a `"stream": true` body goes through InvokeEndpoint and returns as one complete SSE body.

**Files:**
- Create: `src/gpubox/ui/proxy.py`, `tests/unit/test_proxy_rules.py`, `tests/integration/local/test_proxy_surface.py`
- Modify: `src/gpubox/invoke/sagemaker.py` (`restore`, `Clients`, `ready`, `call_raw`, `invoke_raw`), `src/gpubox/serve_runtime/errors.py` (`request_id`), `src/gpubox/targets/base.py` (`TargetPlan.contract`), `src/gpubox/plan.py` (`contract` in the doc and the hash), `src/gpubox/events.py` (`PLAN_DOC_SCHEMA`), `src/gpubox/targets/sagemaker/target.py` (`DEPLOYED`, `deployed_contract`, `check_route`, `plan_lifecycle` carries the contract), `src/gpubox/targets/sagemaker/logs.py` (lines for one request ID), `src/gpubox/ui/server.py` (Guard, routes, `Sessions.clients`, the invoke route's contract check, `UiServer(port, rotate_key=False)`), `src/gpubox/cli.py` (`ui --rotate-key`, the base-URL line, `invoke`'s contract check, `logs --request-id`), `tests/helpers.py` (`deployed(dep, contract=None)`), `tests/unit/test_invoke_sagemaker_paths.py`, `tests/integration/local/test_cli_sagemaker.py`, `tests/integration/local/test_ui.py`, `pyproject.toml` (`openai>=2.0` in `dev`)
- P6 rebase: `/r/` and `Sessions` belong to P6's broker (P6 Task 12), whose sessions use the invoke-only profile. `proxy-key` lives under P6's `private/`.

**Interfaces:**
- Consumes: Task 1 `routes.normalize`, `with_route`. Task 7 `Contract`, `RouteSpec`, `accepts`, `envelope`, `family_of`, `catalog.load().contract`. `invoke.sagemaker.Endpoint`, `Reply`, `aws_failure`, `zero_copy_error`, `copies`, `invoke_request`, `RUNTIME`. `server.Sessions`, `server._read_capped`.
- Produces:
  - `invoke.sagemaker.restore(response: dict) -> Reply | None`. `Clients` (`control`, `runtime`, `stream`, `copies_ok_until`, `Clients.of(aws)`). `ready(clients, ep, now=time.monotonic) -> None` (raises `zero-copies` or `waking`, and caches a positive count `COPIES_TTL_S`). `call_raw(clients, ep, body, *, content_type, custom_attributes, accept, inference_id=None) -> Reply`. `invoke_raw(clients, ep, body, *, content_type, custom_attributes=None, accept=None, inference_id=None) -> Reply`. `PROXY_CALLS = 32`, `PROXY_STREAMS = 16`
  - `serve_runtime.errors.envelope(..., request_id=None)`: the request ID inside OpenAI's `error` object, or a top-level `request_id` in TEI's shape
  - `TargetPlan.contract: dict | None = None`. The plan doc key `contract` (hashed, carried through stop and start)
  - `target.deployed_contract(dep: str) -> Contract`. `target.check_route(dep: str, custom_attributes: str | None) -> None` (raises `GpuboxError("invoke", "unknown-route", ...)` for a route outside the deployed contract)
  - `ui.proxy.KEY_FILE`, `proxy_key(rotate: bool = False) -> str`, `refuse(req, hosts, key) -> Response | None`, `ProxyError(status, code, message, headers=None)`, `checked(contract, path, body, content_type) -> tuple[RouteSpec, object | None]`, `discovery(dep, contract, port) -> dict`, `models_list(contract) -> dict`, `error(family, status, code, message, headers=None, request_id=None) -> JSONResponse`, `passthrough(reply, request_id) -> Response`, `answer(e: GpuboxError, family, request_id) -> JSONResponse`, `Limits(calls=PROXY_CALLS, streams=PROXY_STREAMS)` with `.enter(dep, kind) -> contextmanager` (raises `ProxyError(429, "proxy-busy", ..., {"retry-after": "1"})`), `new_request_id() -> str`, `ACCESS_LOG` and `ACCESS_LOG_FILE` (one JSON line per call: time, deployment, route, status, ms, request ID, bytes in and out. `UiServer` attaches a `RotatingFileHandler` on `~/.gpubox/proxy-access.log`, mode 0600), `endpoint(sessions, port_of, limits)`
  - `server.Sessions.clients(dep, region, account) -> Clients` (built once per key under the lock). `server.build_app(launch, sessions=None, proxy_key=None)`, `server.UiServer(port=0, rotate_key=False)` (raises AnyIO's default thread limiter to 128 tokens at start). CLI `gpubox ui --rotate-key`. CLI `gpubox logs --request-id <id>`

- [ ] **Step 1: Write the failing unit test `tests/unit/test_proxy_rules.py`**

```python
"""The /r/ proxy's checks and its ModelError restoration (study 4.4), pure: no server, no AWS. The ModelErrors are the
ones spikes V and R recorded from botocore (docs/spikes/te/v.json and r.json)."""

import json
from pathlib import Path

import pytest

from gpubox.contracts import catalog
from gpubox.invoke.sagemaker import restore
from gpubox.ui.proxy import ProxyError, checked

CAT = catalog.load()
CHAT = CAT.contract("chat", "vllm", deployment="dep-1a2b3c", models=("dep-1a2b3c", "org/m"))
VISION = CAT.contract("vision-chat", "vllm", deployment="dep-1a2b3c", models=("dep-1a2b3c",))
EMB = CAT.contract("embeddings", "vllm", deployment="dep-1a2b3c", models=("dep-1a2b3c",))
TEI = CAT.contract("embeddings", "tei", deployment="dep-1a2b3c")


def j(obj) -> bytes:
    return json.dumps(obj).encode()


def code_of(contract, path, body, ctype="application/json"):
    with pytest.raises(ProxyError) as e:
        checked(contract, path, body, ctype)
    return e.value.status, e.value.code


def test_known_routes_pass_with_the_parsed_body():
    spec, doc = checked(CHAT, "/v1/chat/completions", j({"messages": []}), "application/json")
    assert spec.path == "/v1/chat/completions" and doc == {"messages": []}
    assert checked(CHAT, "/v1%2Fchat%2Fcompletions", j({}), "application/json")[0].path == "/v1/chat/completions"


def test_routes_outside_the_contract_and_bad_paths():
    assert code_of(CHAT, "/v1/embeddings", j({})) == (404, "unknown-route")
    assert code_of(CHAT, "/v1/chat/completions/", j({})) == (404, "unknown-route")
    assert code_of(CHAT, "//v1/models", j({})) == (400, "bad-route")
    assert code_of(TEI, "/v1/embeddings", j({})) == (404, "unknown-route")  # TEI's one route is /embed


def test_size_media_and_json():
    assert code_of(CHAT, "/v1/chat/completions", b"x" * 6_291_457) == (413, "body-too-large")
    assert code_of(CHAT, "/v1/chat/completions", b"hi", "text/plain") == (415, "unsupported-media-type")
    assert code_of(CHAT, "/v1/chat/completions", b"{nope") == (400, "bad-json")


def test_an_unknown_model_name_is_refused_with_the_names_that_work():
    with pytest.raises(ProxyError) as e:
        checked(CHAT, "/v1/chat/completions", j({"model": "gpt-4o", "messages": []}), "application/json")
    assert (e.value.status, e.value.code) == (404, "model-not-found")
    assert "dep-1a2b3c" in e.value.message and "org/m" in e.value.message
    assert checked(CHAT, "/v1/chat/completions", j({"model": "org/m"}), "application/json")


def test_media_urls_are_refused_and_data_urls_pass():
    part = lambda url: {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}  # noqa: E731
    assert code_of(VISION, "/v1/chat/completions", j(part("https://x.example/a.png"))) == (400, "remote-url")
    assert code_of(VISION, "/v1/chat/completions", j(part("file:///etc/passwd"))) == (400, "remote-url")
    assert checked(VISION, "/v1/chat/completions", j(part("data:image/png;base64,AAAA")), "application/json")


def test_token_id_inputs_and_batches_over_the_limit():
    assert code_of(EMB, "/v1/embeddings", j({"input": [[1, 2, 3]]})) == (400, "unsupported-parameter")
    assert code_of(EMB, "/v1/embeddings", j({"input": [1, 2, 3]})) == (400, "unsupported-parameter")
    assert code_of(EMB, "/v1/embeddings", j({"input": ["x"] * 257})) == (413, "too-many-inputs")
    assert checked(EMB, "/v1/embeddings", j({"input": ["x"] * 256}), "application/json")


SPIKES = Path(__file__).resolve().parents[2] / "docs/spikes/te"


def recorded_model_errors() -> list[dict]:
    """The ModelErrors the spikes recorded through botocore, rebuilt as the response dicts botocore gives a caller
    (the keys and values as recorded, redacted): vLLM's 400 from spike V when it has run, and the probe's 400, 413 and
    500 from spike R (CPU), so this test doesn't wait for GPU capacity."""
    out = []
    for name, picks in (("v.json", lambda d: [d.get("a", {}).get("model_error")]),
                        ("r.json", lambda d: list(d.get("r2", {}).get("model_errors", {}).values()))):
        path = SPIKES / name
        for rec in picks(json.loads(path.read_text())) if path.exists() else []:
            if rec and rec.get("code") == "ModelError":
                out.append({"Error": {"Code": rec["code"], "Message": rec["message"]},
                            "ResponseMetadata": {"HTTPStatusCode": rec["status"]},
                            "OriginalStatusCode": rec["original_status"], "OriginalMessage": rec["original_message"],
                            **({"LogStreamArn": "<redacted>"} if rec.get("has_log_stream_arn") else {})})
    return out


def test_restore_gives_back_the_containers_status_and_body_never_the_log_stream():
    errors = recorded_model_errors()
    assert errors, "run spike R (Task 4) or spike V (Task 3) first: this test reads their recorded ModelErrors"
    for response in errors:
        r = restore(response)
        assert r.status == response["OriginalStatusCode"] and 400 <= r.status <= 599
        assert r.body == str(response["OriginalMessage"]).encode() and b"LogStream" not in r.body
        assert r.content_type in {"application/json", "text/plain; charset=utf-8"}
    assert any(restore(e).status == 413 for e in errors)  # the container's 413 stays a 413 (Review Focus 3)
    assert restore({"Error": {"Code": "ThrottlingException"}}) is None
```

The spikes can't produce every case. An `OriginalStatusCode` outside 400 to 599, which `restore` turns into 502, is a branch of `restore`'s own guard. Test that branch only through `restore(...)` on a recorded response with that one field changed. That checks gpubox's guard on real keys, not a fake AWS shape. If the spikes recorded different keys than `OriginalStatusCode` and `OriginalMessage`, use the recorded ones here and in Step 3.

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_proxy_rules.py -v`
Expected: `ImportError: cannot import name 'restore'`.

- [ ] **Step 3: Add the raw path to `src/gpubox/invoke/sagemaker.py`** (after `copy_counts`):

```python
def restore(response: dict) -> Reply | None:
    """A container error as the container sent it: SageMaker wraps every container 4xx and 5xx in a 424 ModelError
    with OriginalStatusCode and OriginalMessage (study 4.4). None for SageMaker's own errors. LogStreamArn (an ARN)
    is never returned."""
    if response.get("Error", {}).get("Code") != "ModelError":
        return None
    status = response.get("OriginalStatusCode")
    status = status if isinstance(status, int) and 400 <= status <= 599 else 502
    text = str(response.get("OriginalMessage", ""))
    try:
        json.loads(text)
        ctype = "application/json"
    except ValueError:
        ctype = "text/plain; charset=utf-8"
    return Reply(status, text.encode("utf-8"), ctype)


PROXY_CALLS = 32  # concurrent non-streaming calls per deployment through the proxy (then 429)
PROXY_STREAMS = 16  # concurrent streams per deployment (then 429)
COPIES_TTL_S = 5.0  # a positive copy count is trusted this long; a zero is never cached
NO_CAPACITY = re.compile(r"no capacity", re.IGNORECASE)  # SageMaker's answer to a call at 0 copies (M0 (b))


@dataclass
class Clients:
    """One deployment's botocore clients for the proxy, built once from its session (Sessions holds them, built
    under its lock: a boto3 Session isn't thread-safe, its clients are; boto3's session guide), with connection pools
    sized to the proxy's caps, and when a positive copy count was last seen."""

    control: object  # sagemaker: DescribeInferenceComponent
    runtime: object  # sagemaker-runtime, RUNTIME's timeouts
    stream: object = None  # sagemaker-runtime, STREAM's timeouts (Task 11)
    copies_ok_until: float = 0.0

    @classmethod
    def of(cls, aws) -> Clients:
        pool = Config(max_pool_connections=PROXY_CALLS + PROXY_STREAMS)
        return cls(
            control=aws.client("sagemaker", config=CONFIG.merge(pool)),
            runtime=aws.client("sagemaker-runtime", config=RUNTIME.merge(pool)),
        )


def ready(clients: Clients, ep: Endpoint, now=time.monotonic) -> None:
    """Never wake a deployment: at 0 copies, refuse before InvokeEndpoint (M0 (b): even a refused call wakes it).
    The control-plane read is made at most once per COPIES_TTL_S while copies are up (DescribeInferenceComponent
    throttles at data-plane rates); a zero count is never cached, and a no-capacity answer drops the cache."""
    if clients.copies_ok_until > now():
        return
    try:
        current, desired = copies(clients.control, ep.ic)
    except (ClientError, BotoCoreError) as e:
        raise aws_failure(e) from e
    err = zero_copy_error(current, desired)
    if err:
        raise err
    clients.copies_ok_until = now() + COPIES_TTL_S


def call_raw(
    clients: Clients, ep: Endpoint, body: bytes, *, content_type: str, custom_attributes: str | None,
    accept: str | None, inference_id: str | None = None,
) -> Reply:
    """InvokeEndpoint for the proxy: a container's error comes back as its own status and body (restore); only
    SageMaker's own failures raise. A no-capacity answer (the copies went to 0 inside the cache window) re-reads the
    copy count, so the caller gets zero-copies or waking, never SageMaker's raw 400."""
    kw = invoke_request(
        ep, body, route=None, content_type=content_type, custom_attributes=custom_attributes or "", accept=accept
    )
    if inference_id:
        kw["InferenceId"] = inference_id  # InvokeEndpoint's own request ID field: it reaches the logs (Task 8 Step 10)
    try:
        r = clients.runtime.invoke_endpoint(**kw)
        return Reply(200, r["Body"].read(), r.get("ContentType", "application/octet-stream"))
    except ClientError as e:
        restored = restore(e.response)  # pyrefly: ignore[missing-attribute]  botocore is untyped: no narrowing
        if restored is not None:
            return restored
        if NO_CAPACITY.search(str(e)):
            clients.copies_ok_until = 0.0
            ready(clients, ep)
        raise aws_failure(e) from e
    except BotoCoreError as e:
        raise aws_failure(e) from e


def invoke_raw(
    clients: Clients, ep: Endpoint, body: bytes, *, content_type: str, custom_attributes: str | None = None,
    accept: str | None = None, inference_id: str | None = None,
) -> Reply:
    ready(clients, ep)
    return call_raw(clients, ep, body, content_type=content_type, custom_attributes=custom_attributes, accept=accept,
                    inference_id=inference_id)
```

(imports: `re`, `time`, `dataclasses.dataclass`, `botocore.config.Config`, and `CONFIG` from `gpubox.targets.sagemaker.aws`.) Add `tests/unit/test_invoke_sagemaker_paths.py::test_a_positive_copy_count_is_cached_and_a_zero_never`. Give it a `Clients` whose `control` is a real botocore client for a region with no credentials. The call fails with `NoCredentialsError` before any network. The test asserts that `ready` inside the window makes no call. Outside the window `ready` reaches the client and raises gpubox's `no-credentials`. Use `now=` to move time.

In `aws_failure`'s `ClientError` branch, before `return classify(...)`, add:

```python
        code = err.get("Code", "")
        if code in {"ThrottlingException", "ServiceUnavailable", "ModelNotReadyException"}:
            fix = "retry after a few seconds" if code == "ThrottlingException" else "retry in half a minute"
            return GpuboxError("invoke", code, scrub(err.get("Message", ""))[:500] or code, fix)
```

- [ ] **Step 4: Carry the contract in plans.** In `src/gpubox/targets/base.py` `TargetPlan` add `contract: dict | None = None  # the deployment's contract (Contract.to_dict): routes, engine, served names`. In `src/gpubox/plan.py` add `"contract"` to `HASHED` after `"smoke"`. In `build_plan`, after the `smoke` line, add `**({"contract": dict(tp.contract)} if tp.contract is not None else {}),`. Add `"task"` and `"routes"` to `BROWSER_FIELDS`. In `browser_view` set `out["routes"] = [r["path"] for r in doc.get("contract", {}).get("routes", [])]`. In `src/gpubox/events.py` add `"contract": {"type": "object", "required": ["task", "engine", "routes"]}` to `PLAN_DOC_SCHEMA["properties"]`. In `src/gpubox/targets/sagemaker/target.py`, change `DEPLOYED` to `("model", "revision", "template", "task", "instance_type", "price_per_hour", "smoke", "contract")`, pass `contract=facts.get("contract")` to the `TargetPlan` in `plan_lifecycle`, and add:

```python
def deployed_contract(dep: str) -> Contract:
    """The contract of what is deployed (the last approved plan's, carried through stop and start), never
    gpubox.toml's. A deployment from before plans carried one is a custom Ray app: /predict and its smoke's route."""
    facts = deployed_facts(dep)
    if facts.get("contract"):
        return Contract.from_dict(facts["contract"])
    route = routes.route_of((facts.get("smoke") or {}).get("custom_attributes")) or "/predict"
    return catalog.load().contract("custom", "ray", deployment=dep, extra_routes=(route,))
```

(imports: `from gpubox.contracts import catalog`, `from gpubox.serve_runtime.contract import Contract`). In `tests/helpers.py`, change `deployed(dep)` to `deployed(dep, contract: dict | None = None)` and add `**({"contract": contract} if contract else {}),` to the plan.json it writes.

- [ ] **Step 5: Create `src/gpubox/ui/proxy.py`**

```python
"""The `/r/<deployment>/<route>` surface of `gpubox ui` (task-endpoints study 4.4): standard paths on 127.0.0.1, so an
OpenAI SDK, LiteLLM or httpx can call a private deployment. The path after /r/<deployment> is the route, sent as
`route=<route>` (none to TEI, whose one route is bound at startup) with the body, Content-Type and Accept unchanged:
the proxy never rewrites a body. Before any AWS call it checks the deployed contract's routes, the size cap, the media
type, the OpenAI `model` name, media URLs and token-ID inputs. It never wakes a deployment, and it restores the
container's own status and body from SageMaker's ModelError.

Auth is a bearer key in ~/.gpubox/proxy-key (mode 0600), since SDKs send no cookies. A request with an Origin header,
or a Sec-Fetch-Site other than `none`, is refused, so no web page can call it; there are no CORS headers."""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from typing import TYPE_CHECKING

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

from gpubox import ids, state, targets
from gpubox.errors import GpuboxError
from gpubox.invoke import MAX_BODY, is_json
from gpubox.serve_runtime.contract import Contract, RouteSpec, accepts
from gpubox.serve_runtime.errors import envelope, family_of
from gpubox.serve_runtime.routes import RouteError, normalize, with_route

if TYPE_CHECKING:
    from pathlib import Path

KEY_FILE = "proxy-key"
KEY_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
LOAD_FAILED = re.compile(rb'"(?:error|code|error_type)"\s*:\s*"load-failed"')
URL_PARTS = ("image_url", "video_url", "audio_url")
INPUT_KEYS = ("input", "inputs", "documents", "texts")
PROXIED_CSP = "default-src 'none'; sandbox"
STATUS = {
    "unknown-deployment": 404,
    "not-deployed": 404,
    "unpinned": 409,
    "zero-copies": 409,
    "waking": 503,
    "model-loading": 503,
    "timeout": 504,
    "ThrottlingException": 429,
    "ServiceUnavailable": 503,
    "ModelNotReadyException": 503,
    "mfa-required": 412,
    "no-credentials": 502,
    "aws-unreachable": 502,
    "bad-request": 400,
    "body-too-large": 413,
}
RETRY_AFTER = {
    "waking": "30",
    "model-loading": "20",
    "ServiceUnavailable": "30",
    "ModelNotReadyException": "30",
    "ThrottlingException": "5",
}
NO_RETRY = {"zero-copies", "load-failed"}  # retrying can't help: the SDK's x-should-retry: false (study 4.4)
ACCESS_LOG = logging.getLogger("gpubox.proxy.access")  # one JSON line per /r/ call, to ACCESS_LOG_FILE
ACCESS_LOG_FILE = "proxy-access.log"  # in ~/.gpubox (mode 0600, rotated at 10 MB, 3 kept); no bodies, no headers


class ProxyError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, dict(headers or {})


def new_request_id() -> str:
    return "gbx-" + secrets.token_hex(8)


class Limits:
    """Per-deployment caps on the proxy's calls and streams. A stream holds a worker thread for its whole life, and
    AnyIO's default pool is 40 threads, so without caps 40 open streams would stall every other /r/ call and the UI.
    Full: 429 proxy-busy with Retry-After, never a queue (the SDKs retry 429 themselves)."""

    def __init__(self, calls: int, streams: int):
        self.caps, self.held, self.lock = {"call": calls, "stream": streams}, {}, threading.Lock()

    @contextlib.contextmanager
    def enter(self, dep: str, kind: str):
        with self.lock:
            n = self.held.get((dep, kind), 0)
            if n >= self.caps[kind]:
                raise ProxyError(429, "proxy-busy", f"{dep} already has {n} {kind}s in flight through gpubox ui; "
                                 "retry in a second", {"retry-after": "1"})
            self.held[(dep, kind)] = n + 1
        try:
            yield
        finally:
            with self.lock:
                self.held[(dep, kind)] -= 1


def key_path() -> Path:
    return state.ensure_root() / KEY_FILE


def proxy_key(rotate: bool = False) -> str:
    """The stable bearer key (study question 5): made once, mode 0600, replaced only by `gpubox ui --rotate-key`."""
    path = key_path()
    if path.exists() and not rotate:
        if path.stat().st_mode & 0o077:
            raise GpuboxError(
                "preflight",
                "proxy-key-mode",
                f"{path} can be read by other users",
                f"run chmod 600 {path}, or gpubox ui --rotate-key",
            )
        key = path.read_text(encoding="ascii").strip()
        if KEY_RE.fullmatch(key):
            return key
    key = secrets.token_urlsafe(32)
    tmp = path.with_name(KEY_FILE + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(key + "\n")
    os.replace(tmp, path)
    return key


def error(
    family: str, status: int, code: str, message: str, headers: dict | None = None, request_id: str | None = None
) -> JSONResponse:
    h = {**(headers or {}), "cache-control": "no-store", "content-security-policy": PROXIED_CSP}
    if request_id:
        h["x-request-id"] = request_id  # the OpenAI SDK exposes it as the response's request ID
    if code in NO_RETRY:
        h["x-should-retry"] = "false"
    return JSONResponse(envelope(family, status, code, message, request_id=request_id), status_code=status, headers=h)


def rest_of(req: Request) -> str:
    """The route as the client sent it: the raw path after /r/<deployment>, so normalize decodes it exactly once."""
    raw = req.scope.get("raw_path") or req.url.path.encode()
    parts = raw.decode("latin-1").split("/", 3)  # "", "r", "<deployment>", "<route...>"
    return "/" + (parts[3] if len(parts) > 3 else "")


def refuse(req: Request, hosts: set[str], key: str) -> Response | None:
    family = family_of(rest_of(req))
    if req.headers.get("host") not in hosts:
        return error(family, 403, "bad-host", "this server answers only 127.0.0.1 or localhost on its own port")
    if "origin" in req.headers or req.headers.get("sec-fetch-site", "none") != "none":
        return error(family, 403, "browser-request", "the /r/ surface is for scripts and SDKs; a web page can't call it")
    scheme, _, token = req.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip().encode(), key.encode()):
        return error(
            family,
            401,
            "unauthorized",
            "send Authorization: Bearer <the key in ~/.gpubox/proxy-key>",
            {"www-authenticate": "Bearer"},
        )
    return None


def _remote_url(node) -> bool:
    if isinstance(node, dict):
        for k, v in node.items():
            if k in URL_PARTS:
                url = v.get("url") if isinstance(v, dict) else v
                if isinstance(url, str) and url.lower().startswith(("http://", "https://", "file:")):
                    return True
            if _remote_url(v):
                return True
    elif isinstance(node, list):
        return any(_remote_url(v) for v in node)
    return False


def _token_ids(value) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(isinstance(i, int) for i in value) or all(
        isinstance(r, list) and r and all(isinstance(i, int) for i in r) for r in value
    )


def checked(contract: Contract, path: str, body: bytes, content_type: str) -> tuple[RouteSpec, object | None]:
    """Every check the proxy makes before an AWS call, in order. Raises ProxyError."""
    try:
        exact = normalize(path)
    except RouteError as e:
        raise ProxyError(400, "bad-route", e.detail) from e
    spec = contract.route(exact)
    if spec is None:
        routes_ = ", ".join(contract.paths())
        raise ProxyError(404, "unknown-route", f"{exact} isn't a route of this deployment; its routes: {routes_}")
    if len(body) > MAX_BODY:
        raise ProxyError(413, "body-too-large", f"the request body is {len(body)} bytes; the cap is {MAX_BODY}")
    if not accepts(spec, content_type):
        got = content_type or "no content type"
        raise ProxyError(415, "unsupported-media-type", f"{spec.path} takes {', '.join(spec.media)}, not {got}")
    if not is_json(content_type or "application/json"):
        return spec, None
    try:
        doc = json.loads(body) if body else {}
    except (ValueError, RecursionError) as e:
        raise ProxyError(400, "bad-json", f"the body isn't usable JSON ({type(e).__name__})") from e
    if not isinstance(doc, dict):
        return spec, doc
    model = doc.get("model")
    if contract.engine == "vllm" and model is not None and model not in contract.models:
        names_ = ", ".join(contract.models)
        raise ProxyError(404, "model-not-found", f"model {model!r} isn't served here; use one of: {names_}")
    if _remote_url(doc):
        raise ProxyError(
            400,
            "remote-url",
            "gpubox deployments have no network access: send media inline as a data: URL (base64), not a URL",
        )
    if spec.shape == "openai.embeddings" and _token_ids(doc.get("input")):
        raise ProxyError(
            400,
            "unsupported-parameter",
            "token-ID input is tokenizer-specific and would be embedded as noise; send text "
            "(LangChain: set check_embedding_ctx_length=False)",
        )
    limit = spec.limits.get("max_client_batch_size")
    if contract.engine == "vllm" and limit:
        n = next((len(doc[k]) for k in INPUT_KEYS if isinstance(doc.get(k), list)), 1)
        if n > limit:
            raise ProxyError(413, "too-many-inputs", f"{n} inputs; {spec.path} takes at most {limit} per request")
    return spec, doc


def models_list(contract: Contract) -> dict:
    data = [{"id": m, "object": "model", "created": 0, "owned_by": "gpubox"} for m in contract.models]
    return {"object": "list", "data": data}


def discovery(dep: str, contract: Contract, port: int) -> dict:
    base = f"http://127.0.0.1:{port}/r/{dep}"
    openai = any(r.family in {"openai", "rerank"} for r in contract.routes)
    return {
        "v": 1,
        "deployment": dep,
        "task": contract.task,
        "engine": contract.engine,
        "base_url": base,
        **({"openai_base_url": f"{base}/v1", "models": list(contract.models)} if openai else {}),
        "routes": [
            {
                "path": r.path,
                "family": r.family,
                "shape": r.shape,
                "media": list(r.media),
                "accept": r.accept,
                "stream": r.stream and contract.engine == "vllm",
                "limits": r.limits,
                **({"alias_of": r.alias_of} if r.alias_of else {}),
            }
            for r in contract.routes
        ],
        "limits": {"request_bytes": MAX_BODY, "response_s": 60, "stream_s": 480},
        "auth": "Authorization: Bearer <the key in ~/.gpubox/proxy-key>",
    }


def answer(e: GpuboxError, family: str, request_id: str | None = None) -> JSONResponse:
    from gpubox.targets.sagemaker.aws import scrub

    status = STATUS.get(e.code, 403 if e.cls == "preflight" else 502)
    headers = {"retry-after": RETRY_AFTER[e.code]} if e.code in RETRY_AFTER else None
    message = scrub(e.cause) + (f"; {scrub(e.fix)}" if e.fix else "")
    if e.code == "timeout":
        message += '; set "stream": true for generations that take longer than 60 s'
    return error(family, status, e.code, message, headers, request_id)


def passthrough(reply, request_id: str | None = None) -> Response:
    headers = {"cache-control": "no-store", "content-security-policy": PROXIED_CSP}
    if request_id:
        headers["x-request-id"] = request_id
    if reply.status == 500 and LOAD_FAILED.search(reply.body):
        headers["x-should-retry"] = "false"
    return Response(reply.body, status_code=reply.status, media_type=reply.content_type, headers=headers)


def logged(dep: str, path: str, rid: str, t0: float, size: int, response: Response) -> Response:
    """One access-log line per call: what `gpubox logs --request-id` reads to find the call's time and deployment."""
    ACCESS_LOG.info(json.dumps({"t": round(time.time(), 3), "deployment": dep, "route": path, "request_id": rid,
                                "status": response.status_code, "ms": round((time.monotonic() - t0) * 1000),
                                "bytes_in": size, "bytes_out": int(response.headers.get("content-length") or 0)}))
    return response


def endpoint(sessions, port_of, limits: Limits):
    """The handler for /r/{deployment} and /r/{deployment}/{rest:path}. `port_of()` gives the server's port."""
    from gpubox.invoke.sagemaker import Endpoint, invoke_raw
    from gpubox.targets.sagemaker.render import names
    from gpubox.targets.sagemaker.target import deployed_contract
    from gpubox.ui.server import _read_capped

    async def handle(request: Request) -> Response:
        rid, t0 = new_request_id(), time.monotonic()
        response = await serve(request, rid)
        size = int(request.headers.get("content-length") or 0)
        return logged(request.path_params["deployment"], rest_of(request), rid, t0, size, response)

    async def serve(request: Request, rid: str) -> Response:
        dep, path = request.path_params["deployment"], rest_of(request)
        family, connected = family_of(path), False
        try:
            entry = state.get_deployment(dep) if ids.is_id(dep) else None
            if entry is None:
                raise GpuboxError("preflight", "unknown-deployment", "no such deployment", "see gpubox ls")
            cfg = targets.config_for("invoke", dep)  # what is deployed; refuses one that was taken down
            contract = deployed_contract(dep)
            if request.method == "GET":
                if path in {"/", ""}:
                    return JSONResponse(discovery(dep, contract, port_of()), headers={"cache-control": "no-store"})
                if path == "/v1/models" and contract.models:
                    return JSONResponse(models_list(contract), headers={"cache-control": "no-store"})
                raise ProxyError(405, "method-not-allowed", "routes take POST; GET serves / and /v1/models only")
            account = entry.get("account")
            if not account:
                raise GpuboxError(
                    "preflight",
                    "unpinned",
                    "the index has no account for this deployment",
                    "run gpubox deploy again (it records the account)",
                )
            body = await _read_capped(request, MAX_BODY)
            ctype = request.headers.get("content-type") or "application/json"
            spec, _doc = checked(contract, path, body, ctype)
            family = spec.family
            attrs = None if contract.engine == "tei" else with_route(spec.path)
            with limits.enter(dep, "call"):
                clients = await run_in_threadpool(sessions.clients, dep, cfg.region or "", account)
                connected = True
                n = names(dep)
                reply = await run_in_threadpool(
                    invoke_raw,
                    clients,
                    Endpoint(n["endpoint"], n["ic"]),
                    body,
                    content_type=ctype,
                    custom_attributes=attrs,
                    accept=request.headers.get("accept"),
                    inference_id=rid,
                )
            return passthrough(reply, rid)
        except ProxyError as e:
            return error(family, e.status, e.code, e.message, e.headers, rid)
        except GpuboxError as e:
            if connected and e.cls == "preflight":  # the session itself failed: a fresh one next time
                sessions.drop(dep)
            return answer(e, family, rid)
        except ClientDisconnect:  # the client went away mid-upload: nobody to answer
            return Response(status_code=400)

    return handle
```

- [ ] **Step 6: Wire it into `src/gpubox/ui/server.py`.** Give `Guard.__init__` a parameter `proxy_key: str | None = None` stored as `self.proxy_key`, and at the top of `Guard.check`:

```python
        if req.url.path == "/r" or req.url.path.startswith("/r/"):  # scripts and SDKs: the bearer key, never cookies
            from gpubox.ui import proxy

            if self.proxy_key is None:
                return _deny(503, "proxy-off", "the /r/ surface is off in this server", "run gpubox ui")
            return proxy.refuse(req, self.launch.hosts, self.proxy_key)
```

Change `build_app(launch, sessions=None)` to `build_app(launch, sessions=None, proxy_key=None)`. Import `from gpubox.ui import proxy` at its top. Add to `routes` (one `Limits` per app):

```python
        Route("/r/{deployment}", r_endpoint, methods=["GET", "POST"]),
        Route("/r/{deployment}/{rest:path}", r_endpoint, methods=["GET", "POST"]),
```

Build `r_endpoint = proxy.endpoint(sessions, lambda: launch.port, proxy.Limits(PROXY_CALLS, PROXY_STREAMS))` once above them. Build the middleware as `Middleware(Guard, launch=launch, proxy_key=proxy_key)`. Give `Sessions` a `clients(dep, region, account)` method. Under `self._lock` it gives the `Clients.of(aws)` of `get`'s session, cached beside it per key and dropped with it by `drop`. No request thread then builds a client from the shared boto3 Session. Change `UiServer.__init__(self, port: int = 0)` to `__init__(self, port: int = 0, rotate_key: bool = False)`. Pass `proxy_key=proxy.proxy_key(rotate_key)` to `build_app`. At server start, inside the event loop and before serving, raise AnyIO's default thread limiter with `anyio.to_thread.current_default_thread_limiter().total_tokens = 128`. The proxy's caps (32 calls and 16 streams per deployment) and the UI's own handlers then fit beside each other.

- [ ] **Step 6b: The deployed contract decides the route in `gpubox invoke` and the UI too** (Review Focus 5). In `src/gpubox/targets/sagemaker/target.py` add:

```python
def check_route(dep: str, custom_attributes: str | None) -> None:
    """A route= outside what is deployed is refused before any AWS call: the edited gpubox.toml's [invoke] never
    reaches the container (or vLLM's admin paths). TEI takes no route."""
    contract = deployed_contract(dep)
    raw = routes.route_of(custom_attributes)
    if raw is None:
        return
    try:
        path = routes.normalize(raw)
    except routes.RouteError as e:
        raise GpuboxError("invoke", "bad-request", e.detail, "fix route= in [invoke] custom_attributes") from e
    if contract.engine == "tei" or contract.route(path) is None:
        known = "none (TEI takes no route=)" if contract.engine == "tei" else ", ".join(contract.paths())
        raise GpuboxError("invoke", "unknown-route", f"{path} isn't a route of what is deployed; its routes: {known}",
                          "fix [invoke] custom_attributes or --route, or deploy the edited gpubox.toml")
```

Call it in `cli.invoke` after the code builds `attrs` and before the MFA prompt. Call it in `server.invoke_route` before `invoke_deployment` (a `GpuboxError` there already becomes the page's error). Add `test_invoke_refuses_a_route_outside_the_deployed_contract` to `tests/integration/local/test_cli_sagemaker.py` (a deployed chat contract, `--route /v1/embeddings`: exit code for `unknown-route`, before any AWS call, with the routes listed). Add `test_the_page_refuses_a_route_outside_the_deployed_contract` to `tests/integration/local/test_ui.py` (the same through `POST /api/d/<id>/invoke` with `x-gpubox-custom-attributes: route=/v1/embeddings`).

- [ ] **Step 7: `gpubox ui --rotate-key` and the base-URL line.** In `src/gpubox/cli.py` `ui`, add the option `rotate_key: Annotated[bool, typer.Option("--rotate-key", help="Replace the /r/ proxy key in ~/.gpubox/proxy-key.")] = False`, construct `UiServer(port, rotate_key=rotate_key)`, and after the playground links print:

```python
                typer.echo(
                    f"Scripts and SDKs: http://127.0.0.1:{srv.launch.port}/r/<deployment>/<route> (OpenAI base_url: "
                    ".../r/<deployment>/v1), with Authorization: Bearer <the key in ~/.gpubox/proxy-key>.",
                    err=True,
                )
```

Add `openai>=2.0` to the `dev` group in `pyproject.toml`, then `uv lock`.

- [ ] **Step 8: Write the local test `tests/integration/local/test_proxy_surface.py`**

```python
"""The /r/ surface on real uvicorn (Task 8): auth, browser refusal, the deployed contract's routes, the checks before
any AWS call, local answers, and the OpenAI SDK's view of them. There are no AWS credentials here, so a request that
passes every check ends at the session step; the AWS path runs in T2 (tests/integration/aws/test_t2_vllm.py)."""

import json
import time

import httpx
import openai
import pytest

from gpubox import state
from gpubox.contracts import catalog
from gpubox.ui.proxy import KEY_FILE, proxy_key
from gpubox.ui.server import UiServer
from tests.helpers import DEP, NO_AWS, deployed

CHAT = catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m")).to_dict()


@pytest.fixture
def srv(gpubox_home, tmp_path, monkeypatch):
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    deployed(DEP, contract=CHAT)
    s = UiServer(0).start_in_thread()
    yield s
    s.stop()


def base(s) -> str:
    return f"http://127.0.0.1:{s.launch.port}/r/{DEP}"


def auth() -> dict:
    return {"authorization": f"Bearer {proxy_key()}"}


def sdk(s) -> openai.OpenAI:
    return openai.OpenAI(base_url=base(s) + "/v1", api_key=proxy_key(), max_retries=0)


def test_the_key_file_is_private_and_stable_until_rotated(srv, gpubox_home):
    path = gpubox_home / ".gpubox" / KEY_FILE
    assert path.stat().st_mode & 0o777 == 0o600
    first = proxy_key()
    assert proxy_key() == first != proxy_key(rotate=True)


def test_no_key_a_wrong_key_and_browser_requests_are_refused(srv):
    assert httpx.get(base(srv) + "/v1/models").status_code == 401
    assert httpx.get(base(srv) + "/v1/models", headers={"authorization": "Bearer nope"}).status_code == 401
    r = httpx.post(base(srv) + "/v1/chat/completions", headers={**auth(), "origin": "http://evil.example"}, json={})
    assert (r.status_code, r.json()["error"]["code"]) == (403, "browser-request")
    assert httpx.get(base(srv) + "/", headers={**auth(), "sec-fetch-site": "cross-site"}).status_code == 403
    assert httpx.get(base(srv) + "/", headers={**auth(), "host": "attacker.example"}).status_code == 403
    assert "access-control-allow-origin" not in httpx.get(base(srv) + "/", headers=auth()).headers


def test_discovery_and_models_are_answered_locally(srv):
    d = httpx.get(base(srv) + "/", headers=auth()).json()
    assert (d["task"], d["engine"], d["openai_base_url"]) == ("chat", "vllm", base(srv) + "/v1")
    assert [r["path"] for r in d["routes"]] == ["/v1/chat/completions", "/v1/completions"]
    assert [m.id for m in sdk(srv).models.list()] == [DEP, "org/m"]


def test_r_refuses_an_unknown_model_name_with_the_names_that_work(srv):
    with pytest.raises(openai.NotFoundError) as e:
        sdk(srv).chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    assert e.value.code == "model-not-found" and DEP in e.value.message


def test_r_encoded_and_near_miss_paths(srv):
    h = {**auth(), "content-type": "application/json"}
    near = httpx.post(base(srv) + "/v1/chat/completions/", headers=h, content=b"{}")
    assert near.json()["error"]["code"] == "unknown-route" and "/v1/chat/completions" in near.json()["error"]["message"]
    double = httpx.post(base(srv) + "//v1/chat/completions", headers=h, content=b"{}")
    assert double.json()["error"]["code"] == "bad-route"
    encoded = httpx.post(base(srv) + "/v1%2Fchat%2Fcompletions", headers=h, content=json.dumps({"model": DEP}).encode())
    assert encoded.json()["error"]["code"] not in {"unknown-route", "bad-route"}  # it is the chat route: it met AWS


def test_checks_before_aws_answer_in_the_routes_family(srv):
    h = auth()
    r = httpx.post(base(srv) + "/v1/chat/completions", headers={**h, "content-type": "text/plain"}, content=b"x")
    assert (r.status_code, r.json()["error"]["type"]) == (415, "invalid_request_error")
    big = httpx.post(base(srv) + "/v1/chat/completions", headers={**h, "content-type": "application/json"},
                     content=b"x" * 6_291_457)
    assert big.status_code == 413
    assert httpx.get(base(srv) + "/v1/chat/completions", headers=h).status_code == 405


def test_a_request_that_passes_every_check_meets_aws_and_is_not_a_500(srv):
    with pytest.raises(openai.APIStatusError) as e:
        sdk(srv).chat.completions.create(model=DEP, messages=[{"role": "user", "content": "hi"}])
    assert e.value.status_code in {403, 502} and "arn:" not in e.value.message


def test_r_uses_the_deployed_contract_not_the_edited_file(srv, tmp_path):
    (tmp_path / "gpubox.toml").write_text('v = 1\ndeployment = "x"\n')  # an edit after deploy: never read
    assert httpx.get(base(srv) + "/", headers=auth()).json()["task"] == "chat"


def test_every_answer_carries_a_request_id_and_errors_quote_it(srv):
    r = httpx.post(base(srv) + "/v1/embeddings", headers={**auth(), "content-type": "application/json"}, content=b"{}")
    rid = r.headers["x-request-id"]
    assert rid.startswith("gbx-") and r.json()["error"]["request_id"] == rid


def test_50_parallel_requests_stay_answered_and_the_page_stays_up(srv):
    """Review Focus 6: 50 SDK-shaped calls at once (each ends at the session step: no AWS credentials here) all get
    an answer, none a 500, and a discovery GET made meanwhile answers within a second."""
    import concurrent.futures

    def one(_):
        return httpx.post(base(srv) + "/v1/chat/completions", headers={**auth(), "content-type": "application/json"},
                          content=json.dumps({"model": DEP, "messages": []}).encode(), timeout=30).status_code

    with concurrent.futures.ThreadPoolExecutor(50) as pool:
        futures = [pool.submit(one, i) for i in range(50)]
        t0 = time.monotonic()
        assert httpx.get(base(srv) + "/", headers=auth(), timeout=5).status_code == 200
        assert time.monotonic() - t0 < 1.0
        statuses = [f.result() for f in futures]
    assert all(s in {403, 429, 502} for s in statuses) and 500 not in statuses


def test_the_limits_answer_429_when_full_and_free_their_slot():
    from gpubox.ui.proxy import Limits, ProxyError

    limits = Limits(calls=1, streams=1)
    with limits.enter("d", "call"):
        with pytest.raises(ProxyError) as e:
            with limits.enter("d", "call"):
                pass
        assert (e.value.status, e.value.headers["retry-after"]) == (429, "1")
        with limits.enter("d", "stream"), limits.enter("other", "call"):
            pass
    with limits.enter("d", "call"):
        pass
```

And for `gpubox logs --request-id <id>`: in `src/gpubox/cli.py` `logs`, the option reads `~/.gpubox/proxy-access.log` for the line with that ID, which gives its deployment and time. It then prints the deployment's CloudWatch lines from 5 s before the call to 5 s after it ended. It reads them with `logs.read(dep, start_at)`, the reader `gpubox logs` uses, stopped at the end time. It also says which lines carry the ID itself. A Ray app logs the ID when spike R's `headers_seen` shows `X-Amzn-SageMaker-Inference-Id` reaches the container. vLLM and TEI log their own IDs, so the option matches their lines by time. Test the access-log lookup and the time window locally in `tests/integration/local/test_cli_sagemaker.py::test_logs_request_id_finds_the_call_and_its_window` (the CloudWatch read itself is T2, Task 12).

- [ ] **Step 9: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_proxy_rules.py tests/unit/test_invoke_sagemaker_paths.py tests/integration/local/test_proxy_surface.py tests/integration/local/test_cli_sagemaker.py tests/integration/local/test_ui.py -v && make lint && make test`
Expected: all pass. `ui/proxy.py` at 95% or more from unit + local (Task 12's T2 measures its AWS reply path again).

- [ ] **Step 10: Commit (main session)**

```bash
git add src/gpubox/ui/proxy.py src/gpubox/ui/server.py src/gpubox/invoke/sagemaker.py src/gpubox/targets/base.py \
  src/gpubox/plan.py src/gpubox/events.py src/gpubox/targets/sagemaker/target.py src/gpubox/targets/sagemaker/logs.py \
  src/gpubox/serve_runtime/errors.py src/gpubox/cli.py tests/helpers.py tests/unit/test_proxy_rules.py \
  tests/unit/test_invoke_sagemaker_paths.py tests/integration/local/test_proxy_surface.py \
  tests/integration/local/test_cli_sagemaker.py tests/integration/local/test_ui.py pyproject.toml uv.lock
git commit -m "feat(proxy): /r/<deployment>/<route>: a bearer key, browser refusal, contract checks, ModelError restored"
```

---

### Task 9: Engine selection by task and goal, vLLM sizing, plan refusals

The production ruling as code: the engine is the first one in the task's catalog order that can serve the model correctly. The choice reads generic metadata (the task, `config.json`'s architectures, model type and quantization, the embedding module files) and the pinned engines' capability data. It never reads a model ID. Every case the study lists as "this would serve wrong answers" (2.2 "Checks before a contract is chosen", 6.3) is a refusal. Each refusal gives its reason and fix, at plan, before any AWS call. vLLM's `max_model_len` comes from the KV estimate of the performance study 3.2. Its default output cap comes from the same section's decode estimate, calibrated by spike V, so that a non-streaming reply ends inside 60 s. Without the eval gate or `--accept-quality-risk`, gpubox refuses settings that change outputs. All of it is pure. Task 10 wires it into plan and init.

**Files:**
- Create: `src/gpubox/contracts/sizing.py`, `src/gpubox/contracts/engine_args.py`, `src/gpubox/contracts/select.py`, `tests/unit/test_sizing.py`, `tests/unit/test_engine_args.py`, `tests/unit/test_select.py`, `tests/integration/hub/test_select_hub.py`
- Modify: `src/gpubox/detect/rules.py` (`text_quant`), `src/gpubox/targets/sagemaker/instances.json` (the GPU's bandwidth and compute capability)

**Interfaces:**
- Consumes: Task 2 `engines.tei()`, `engines.vllm()`, `images.FAMILIES`. Task 5 `config.GOALS`, `AppConfig.engine`, `engine_args`, `goal`. Task 6 `RepoFiles`. Task 7 `catalog.load()`, `TaskChoice`, `rules.label_count`, `is_regression`, `LIBRARY_TASKS`. `rules.accelerator`, `rules.LLM_TASKS`, `allowlist.load()`, `allowlist.fit`, `allowlist.of_accelerator`.
- Produces:
  - `sizing.Sizing(max_model_len: int, model_max: int | None, kv_per_token: int | None, kv_tokens: int | None, concurrency: float | None, gpu_weights_bytes: int, notes: tuple[str, ...] = ())`. `sizing.size_vllm(config: dict, weights_bytes: int, gpu_memory_gb: float, *, utilization: float = 0.90, cap: int = 8192) -> Sizing`. `sizing.kv_per_token(config) -> int | None`. `sizing.UTILIZATION`, `sizing.DEFAULT_CAP`
  - `engine_args.check(engine: str, args: dict) -> dict[str, str]` (each value as its env string: `"true"`, a number, compact JSON). `engine_args.VLLM`, `engine_args.TEI`, `engine_args.FORBIDDEN`
  - `select.Selection(task, engine, accelerator, reason, task_reason, pooling="", runner="", prompts=(), prompt_texts=(), proposed_args=(), warnings=(), notes=())`. `select.select(meta, files, *, choice: TaskChoice, engine: str = "", goal: str = "balanced", instance_type: str = "", engine_args: dict | None = None, weights_bytes: int = 0, accept_quality_risk: bool = False) -> Selection` (raises `select.SelectionRefused`, a `GpuboxError("preflight", <code>, ...)` with `.engine`). `select.is_decoder(files) -> bool`. `select.quant_method(files) -> str`. `select.quant_scheme(files) -> str`
  - `sizing.non_stream_tokens(sizing, *, bandwidth_gbs) -> int`, `sizing.target(sizing) -> int`, `sizing.DECODE_CALIBRATION`, `sizing.MIN_OUTPUT`. `size_vllm(..., dtype="auto")`
  - `engine_args.check(engine, args, *, accept_quality_risk=False)`, `engine_args.quality_risks(engine, args) -> list[str]`, `engine_args.QUALITY`
  - `instances.json` GPU entries gain `bandwidth_gbs` and `compute_capability`
  - refusal codes: `task-refused`, `engine-not-for-task`, `engine-not-for-model`, `engine-needs-gpu`, `architecture-unsupported`, `head-mismatch`, `quantized-needs-vllm`, `quantization-unsupported`, `pooling-required`, `pooling-unsupported`, `module-unsupported`, `no-chat-template`, `tokenizer-needs-sentencepiece`, `engine-args-required`, `remote-code`, `kv-too-small`, `eval-gate-required`. Warning codes: `tei-normalizes`, `reasoning-max-len`, `reasoning-in-content`, `tools-off`, `embedding-prompts`, `generic-app-on-gpu`, `default-load-unfit`, `tei-gpu-unverified`

- [ ] **Step 1: Write the failing test `tests/unit/test_sizing.py`.** The configs are the real fields of the performance study's worked examples (3.2), as data:

```python
"""vLLM sizing (performance study 3.2): the KV formula on full-attention decoders, "unknown" where it can't count,
and max_model_len lowered only as far as one sequence still fits."""

import pytest

from gpubox.contracts.sizing import MIN_OUTPUT, kv_per_token, non_stream_tokens, size_vllm
from gpubox.errors import GpuboxError

SMALL = {"num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
         "hidden_size": 1024, "max_position_embeddings": 40960, "torch_dtype": "bfloat16"}  # Qwen3-0.6B's fields
EIGHT_B = {**SMALL, "num_hidden_layers": 36, "num_attention_heads": 32, "hidden_size": 4096}  # Qwen3-8B's


def test_the_kv_formula_counts_k_and_v_per_kv_head():
    assert kv_per_token(SMALL) == 112 * 1024  # 2 x 28 x 8 x 128 x 2 bytes
    assert kv_per_token({**SMALL, "head_dim": None}) == 2 * 28 * 8 * 64 * 2  # hidden / heads, only without head_dim
    assert kv_per_token({k: v for k, v in SMALL.items() if k != "num_key_value_heads"}) == 2 * 28 * 16 * 128 * 2


@pytest.mark.parametrize("extra", [{"kv_lora_rank": 512}, {"layer_types": ["full", "sliding"]},
                                   {"sliding_window": 4096}, {"vision_config": {}}, {"layers_block_type": ["mamba"]}])
def test_shapes_the_formula_cant_count_are_unknown(extra):
    s = size_vllm({**SMALL, **extra}, 1_500_000_000, 24)
    assert s.kv_per_token is None and s.max_model_len == 8192 and "unknown" in s.notes[0]


def test_the_worked_examples():
    small = size_vllm(SMALL, 1_500_000_000, 24)
    assert small.max_model_len == 8192 and 160_000 < small.kv_tokens < 165_000 and 19 < small.concurrency < 21
    big = size_vllm(EIGHT_B, 16_380_000_000, 24)
    assert big.max_model_len == 8192 and 23_000 < big.kv_tokens < 25_500 and 2.5 < big.concurrency < 3.5


def test_a_short_model_maximum_wins_and_fp32_stays_fp32_unless_the_user_opts_in():
    assert size_vllm({**SMALL, "max_position_embeddings": 2048}, 1_500_000_000, 24).max_model_len == 2048
    assert size_vllm({**SMALL, "max_target_positions": 448}, 1_500_000_000, 24).max_model_len == 448  # speech decoders
    fp32 = {**SMALL, "torch_dtype": "float32"}
    assert size_vllm(fp32, 3_000_000_000, 24).gpu_weights_bytes == 3_000_000_000  # served at float32 (no quality change)
    assert size_vllm(fp32, 3_000_000_000, 24, dtype="bfloat16").gpu_weights_bytes == 1_500_000_000  # the opt-in


def test_the_length_drops_until_a_sequence_fits_then_refuses():
    # room = 21.6e9 - 1.1 x weights; 147,456 bytes of KV per token for EIGHT_B
    tight = size_vllm(EIGHT_B, 18_800_000_000, 24)  # about 6,240 tokens of KV room: 4096 fits, 8192 doesn't
    assert tight.max_model_len == 4096 and "lowered from 8192" in tight.notes[0]
    with pytest.raises(GpuboxError) as e:
        size_vllm(EIGHT_B, 19_500_000_000, 24)  # about 1,017 tokens: not even one 2048-token sequence
    assert e.value.code == "kv-too-small"
    with pytest.raises(GpuboxError) as e:
        size_vllm(EIGHT_B, 22_000_000_000, 24)
    assert e.value.code == "model-too-large"


def test_a_user_cap_is_honoured_below_the_default():
    assert size_vllm(SMALL, 1_500_000_000, 24, cap=4096).max_model_len == 4096


def test_the_non_streaming_output_cap_fits_55_seconds_at_the_target_load():
    small = size_vllm(SMALL, 1_500_000_000, 24)
    big = size_vllm(EIGHT_B, 16_380_000_000, 24)
    a = non_stream_tokens(small, bandwidth_gbs=300)
    b = non_stream_tokens(big, bandwidth_gbs=300)
    assert MIN_OUTPUT <= b < a <= small.max_model_len  # a bigger model decodes slower, so its cap is lower
    assert 1000 < a < 2500 and 300 < b < 700  # the perf study's 3.2 arithmetic at 50% of the ceiling
    unknown = size_vllm({**SMALL, "sliding_window": 4096}, 1_500_000_000, 24)
    assert MIN_OUTPUT <= non_stream_tokens(unknown, bandwidth_gbs=300)  # weights only when KV is unknown


def test_the_decode_calibration_follows_spike_v():
    """DECODE_CALIBRATION is spike V's measured per-stream rate at concurrency 8 over this module's estimate for the
    spike's model (SMALL is its config), rounded to 2 places; 1.0 until the spike has run."""
    import json
    from pathlib import Path

    from gpubox.contracts import sizing

    v = Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json"
    if not v.exists():
        assert sizing.DECODE_CALIBRATION == 1.0
        return
    measured = json.loads(v.read_text())["a"]["decode"]["c8_tok_s"] / 8
    s = size_vllm(SMALL, 1_500_000_000, 24)
    kv = s.kv_per_token * 8 * 128  # the spike's 256-token generations: about 128 tokens of context on average
    estimated = sizing.DECODE_SHARE * 300e9 / (s.gpu_weights_bytes + kv)
    assert sizing.DECODE_CALIBRATION == round(measured / estimated, 2)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sizing.py -v`
Expected: `ModuleNotFoundError: No module named 'gpubox.contracts.sizing'`.

- [ ] **Step 3: Create `src/gpubox/contracts/sizing.py`**

```python
"""vLLM sizing at plan (performance study 3.2): how many KV-cache tokens a model's config leaves on the GPU, the
max_model_len that fits, and the default output cap that keeps a non-streaming reply inside SageMaker's 60 s. Pure:
config.json in, numbers out. The formula holds only for full-attention decoders with one K and one V per KV head;
where it can't count (latent, windowed, hybrid or multimodal attention) the size is "unknown" and the default cap
stays. vLLM itself refuses to start when one sequence doesn't fit, and its image's supervisor restarts it, so the IC
would sit in Creating: apply's start watch (Task 10) stops at the first fatal log line instead."""

from __future__ import annotations

from dataclasses import dataclass

from gpubox.errors import GpuboxError

UTILIZATION = 0.90  # SM_VLLM_GPU_MEMORY_UTILIZATION, set explicitly so the estimate and the engine agree
DEFAULT_CAP = 8192  # product-decisions: reasoning models too, with a consent warning
MIN_LEN = 2048
OVERHEAD_MIN = 1.5e9  # activations, CUDA graphs, the runtime (heuristic; PS5 calibrates)
OVERHEAD_SHARE = 0.10
KV_BYTES = 2  # vLLM's kv_cache_dtype "auto": the model's half-precision dtype
UNKNOWN_KEYS = ("kv_lora_rank", "layer_types", "layers_block_type", "vision_config", "audio_config")
LENGTH_KEYS = ("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length", "max_target_positions")
NON_STREAM_S = 55  # SageMaker's 60 s for a non-streaming reply, less a margin
MIN_OUTPUT = 256  # never a default cap below this: such a model is for streaming, and plan says so
DECODE_SHARE = 0.5  # expected share of the bandwidth ceiling (heuristic, perf study 3.2: 50-70%)
# Measured over estimated per-stream decode at concurrency 8, from spike V (docs/spikes/te/v.json a.decode); 1.0 until
# it runs. tests/unit/test_sizing.py pins it to the evidence file once it exists.
DECODE_CALIBRATION = 1.0


@dataclass(frozen=True)
class Sizing:
    max_model_len: int
    model_max: int | None
    kv_per_token: int | None  # bytes; None: unknown
    kv_tokens: int | None
    concurrency: float | None  # full-length sequences at once
    gpu_weights_bytes: int
    notes: tuple[str, ...] = ()


def text_config(config: dict) -> dict:
    tc = config.get("text_config")
    return tc if isinstance(tc, dict) else config


def model_max(config: dict) -> int | None:
    tc = text_config(config)
    return next((v for k in LENGTH_KEYS if isinstance(v := tc.get(k), int) and v > 0), None)


def unknown_reason(config: dict) -> str:
    tc = text_config(config)
    for key in UNKNOWN_KEYS:
        if key in config or key in tc:
            return key
    if tc.get("sliding_window") and tc.get("use_sliding_window", True):
        return "sliding_window"
    return ""


def kv_per_token(config: dict) -> int | None:
    if unknown_reason(config):
        return None
    tc = text_config(config)
    layers, heads, hidden = tc.get("num_hidden_layers"), tc.get("num_attention_heads"), tc.get("hidden_size")
    kv_heads = tc.get("num_key_value_heads") or heads
    head_dim = tc.get("head_dim")
    if not head_dim and isinstance(hidden, int) and isinstance(heads, int) and heads:
        head_dim = hidden // heads
    if not all(isinstance(v, int) and v > 0 for v in (layers, kv_heads, head_dim)):
        return None
    return 2 * layers * kv_heads * head_dim * KV_BYTES


def checkpoint_dtype(config: dict) -> str:
    return str(config.get("torch_dtype") or config.get("dtype") or text_config(config).get("torch_dtype") or "")


def gpu_weights(config: dict, weights_bytes: int, dtype: str = "auto") -> int:
    """GPU bytes of the weights. A float32 checkpoint is served at float32 (engine_env sets SM_VLLM_DTYPE): vLLM's
    `auto` would halve it to fp16, a quality change the user opts into with [engine_args] dtype (eval-gated)."""
    halved = checkpoint_dtype(config) == "float32" and dtype in {"float16", "bfloat16", "half"}
    return weights_bytes // 2 if halved else weights_bytes


def size_vllm(
    config: dict, weights_bytes: int, gpu_memory_gb: float, *, utilization: float = UTILIZATION, cap: int = DEFAULT_CAP,
    dtype: str = "auto",
) -> Sizing:
    weights = gpu_weights(config, weights_bytes, dtype)
    room = gpu_memory_gb * 1e9 * utilization - weights - max(OVERHEAD_MIN, OVERHEAD_SHARE * weights)
    if room <= 0:
        raise GpuboxError(
            "preflight",
            "model-too-large",
            f"the weights ({weights / 1e9:.1f} GB on the GPU) leave no room for the KV cache in {gpu_memory_gb} GB at "
            f"{utilization:.2f} utilization",
            "pick a smaller or quantized variant of the model",
        )
    longest = model_max(config)
    want = min(cap, longest) if longest else cap
    per = kv_per_token(config)
    if per is None:
        why = unknown_reason(config) or "config.json lacks the layer and head counts"
        return Sizing(want, longest, None, None, None, weights, (f"KV: unknown ({why}), measured at first start",))
    tokens, length = int(room // per), want
    while length > MIN_LEN and tokens < length:
        length //= 2
    if tokens < length:
        raise GpuboxError(
            "preflight",
            "kv-too-small",
            f"the KV cache fits about {tokens} tokens on the GPU, less than one {length}-token sequence",
            "pick a smaller or quantized variant of the model",
        )
    notes = () if length == want else (f"max_model_len lowered from {want} to {length}: the KV cache fits {tokens} tokens",)
    return Sizing(length, longest, per, tokens, round(tokens / length, 1), weights, notes)


def target(sizing: Sizing) -> int:
    """vLLM's in-flight target per copy (perf study 2.4): min(8, max(1, floor(0.5 x concurrency)))."""
    return min(8, max(1, int(0.5 * (sizing.concurrency or 2))))


def non_stream_tokens(sizing: Sizing, *, bandwidth_gbs: float) -> int:
    """The default output cap (SM_VLLM_OVERRIDE_GENERATION_CONFIG's max_new_tokens): what one stream decodes in
    NON_STREAM_S at the target concurrency, with every sequence at half of max_model_len. A decode step reads the
    weights once plus every live sequence's KV (perf study 3.2); expected is DECODE_SHARE of that ceiling, calibrated
    by spike V. A request may still ask for more with max_tokens; it should stream."""
    kv = (sizing.kv_per_token or 0) * target(sizing) * sizing.max_model_len // 2
    per_stream = DECODE_SHARE * DECODE_CALIBRATION * bandwidth_gbs * 1e9 / (sizing.gpu_weights_bytes + kv)
    return max(MIN_OUTPUT, min(sizing.max_model_len, int(per_stream * NON_STREAM_S)))
```

- [ ] **Step 4: Write the failing test `tests/unit/test_engine_args.py`**

```python
"""[engine_args] (study 6.4): an allowlist per engine, the security flags never on it, values as env strings."""

import pytest

from gpubox.contracts.engine_args import FORBIDDEN, check, quality_risks
from gpubox.engines import vllm
from gpubox.errors import GpuboxError


def code(engine, args) -> str:
    with pytest.raises(GpuboxError) as e:
        check(engine, args)
    return e.value.code


def test_values_become_env_strings():
    parser = sorted(vllm().tool_parsers)[0]
    got = check("vllm", {"tool_call_parser": parser, "enable_auto_tool_choice": True, "max_num_seqs": 64,
                         "hf_overrides": {"architectures": ["XForSequenceClassification"]}})
    assert got == {"tool_call_parser": parser, "enable_auto_tool_choice": "true", "max_num_seqs": "64",
                   "hf_overrides": '{"architectures":["XForSequenceClassification"]}'}
    assert check("tei", {"pooling": "mean", "auto_truncate": False}) == {"pooling": "mean", "auto_truncate": "false"}
    assert check("vllm", {}) == {}


def test_the_security_flags_are_never_allowed():
    assert {"trust_remote_code", "allowed_local_media_path", "allowed_media_domains", "api_key", "middleware",
            "port", "host", "enable_lora"} <= FORBIDDEN
    for key in sorted(FORBIDDEN):
        assert code("vllm", {key: True}) == "engine-arg-forbidden"


def test_unknown_keys_bad_values_and_ray():
    assert code("vllm", {"enforce_eager": True}) == "engine-arg-not-allowed"
    assert code("vllm", {"tool_call_parser": "no-such-parser"}) == "engine-arg-bad-value"
    assert code("vllm", {"max_num_seqs": "many"}) == "engine-arg-bad-value"
    assert code("vllm", {"kv_cache_dtype": "int3"}) == "engine-arg-bad-value"
    assert code("tei", {"pooling": "max"}) == "engine-arg-bad-value"
    assert code("ray", {"pooling": "mean"}) == "engine-args-for-ray"


def test_quality_changing_knobs_wait_for_the_eval_gate_or_an_explicit_risk():
    """product-decisions 2026-10-12: quantization, bf16 and the like are opt-in only, behind the eval gate, and
    --accept-quality-risk is the only bypass; perf study 4.1 marks an FP8 KV cache eval-gated."""
    assert code("vllm", {"kv_cache_dtype": "fp8"}) == "eval-gate-required"
    assert code("vllm", {"dtype": "float16"}) == "eval-gate-required"
    assert check("vllm", {"kv_cache_dtype": "fp8"}, accept_quality_risk=True) == {"kv_cache_dtype": "fp8"}
    assert check("vllm", {"kv_cache_dtype": "auto", "dtype": "auto"}) == {"kv_cache_dtype": "auto", "dtype": "auto"}
    assert quality_risks("vllm", {"kv_cache_dtype": "fp8", "max_num_seqs": 8}) == ["kv_cache_dtype=fp8"]
```

- [ ] **Step 5: Create `src/gpubox/contracts/engine_args.py`**

```python
"""[engine_args] (task-endpoints study 6.4): data that sets an engine's documented flags, on a per-engine allowlist.
The security flags (Global Constraints: remote code, local media paths, media domains, the API key, middleware, the
port and host, runtime LoRA) are never on it. vLLM's become SM_VLLM_<NAME> env vars, which AWS's image turns into
--<name> flags ("true" a bare flag, "false" none); TEI's become its env vars. Plan prints them and consent covers them
(they are in the CreateModel request). A Ray app sets its own in app/deployment.py."""

from __future__ import annotations

import json

from gpubox import engines
from gpubox.errors import GpuboxError

FORBIDDEN = frozenset(
    {
        "trust_remote_code",
        "allowed_local_media_path",
        "allowed_media_domains",
        "api_key",
        "middleware",
        "port",
        "host",
        "enable_lora",
        "served_model_name",
        "model",
        "allow_runtime_lora_updating",
        "profiler_config",
        "enable_fault_tolerance",
    }
)
INT = "int"
BOOL = "bool"
JSON = "json"
VLLM = {
    "tool_call_parser": "tool-parser",
    "enable_auto_tool_choice": BOOL,
    "reasoning_parser": "reasoning-parser",
    "hf_overrides": JSON,
    "chat_template_content_format": ("auto", "string", "openai"),
    "max_model_len": INT,
    "max_num_seqs": INT,
    "max_num_batched_tokens": INT,
    "kv_cache_dtype": ("auto", "fp8", "fp8_e4m3", "fp8_e5m2"),
    "dtype": ("auto", "float16", "bfloat16", "float32"),
    "limit_mm_per_prompt": JSON,
    "mm_processor_kwargs": JSON,
    "pooler_config": JSON,
    "override_generation_config": JSON,
}
TEI = {
    "pooling": ("cls", "mean", "splade", "last-token"),
    "max_batch_tokens": INT,
    "max_client_batch_size": INT,
    "auto_truncate": BOOL,
    "default_prompt_name": "text",
}
ALLOWED = {"vllm": VLLM, "tei": TEI}
# Settings that change outputs (perf study 4.6): refused without the eval gate (M1b) unless the plan is made with
# --accept-quality-risk, and then shown at consent as a risk the human accepted.
QUALITY = {"vllm": {"kv_cache_dtype": "auto", "dtype": "auto"}, "tei": {}}  # key -> the value that changes nothing


def quality_risks(engine: str, args: dict) -> list[str]:
    safe = QUALITY.get(engine, {})
    return [f"{k}={args[k]}" for k in sorted(args) if k in safe and str(args[k]) != safe[k]]


def _bad(code: str, cause: str, fix: str) -> GpuboxError:
    return GpuboxError("preflight", code, cause, fix)


def _value(engine: str, key: str, kind, value) -> str:
    caps = engines.vllm() if engine == "vllm" else None
    ok, text = False, ""
    if kind == BOOL:
        ok, text = isinstance(value, bool), str(value).lower()
    elif kind == INT:
        ok, text = isinstance(value, int) and not isinstance(value, bool) and value > 0, str(value)
    elif kind == JSON:
        ok, text = isinstance(value, (dict, list)), json.dumps(value, separators=(",", ":"), sort_keys=True)
    elif kind == "text":
        ok, text = isinstance(value, str) and value.isprintable() and 0 < len(value) <= 128, str(value)
    elif kind == "tool-parser":
        ok, text = caps is not None and value in caps.tool_parsers, str(value)
    elif kind == "reasoning-parser":
        ok, text = caps is not None and value in caps.reasoning_parsers, str(value)
    elif isinstance(kind, tuple):
        ok, text = value in kind, str(value)
    if not ok:
        allowed = ", ".join(kind) if isinstance(kind, tuple) else kind
        raise _bad("engine-arg-bad-value", f"[engine_args] {key} = {value!r} isn't valid for {engine}",
                   f"use a {allowed} value")
    return text


def check(engine: str, args: dict, *, accept_quality_risk: bool = False) -> dict[str, str]:
    if not args:
        return {}
    risks = quality_risks(engine, args)
    if risks and not accept_quality_risk:
        raise _bad("eval-gate-required", f"[engine_args] {', '.join(risks)} changes the model's outputs, and the eval "
                   "gate that checks it comes with M1b", "remove it, or plan with --accept-quality-risk to take the risk "
                   "unevaluated (consent shows it)")
    if engine not in ALLOWED:
        raise _bad("engine-args-for-ray", "[engine_args] sets a TEI or vLLM engine's flags; this app runs on Ray",
                   "remove [engine_args]; a Ray app sets its own settings in app/deployment.py")
    out = {}
    for key, value in sorted(args.items()):
        if key in FORBIDDEN:
            raise _bad("engine-arg-forbidden", f"[engine_args] {key} is a security setting gpubox never lets an app set",
                       f"remove {key} from [engine_args]")
        if key not in ALLOWED[engine]:
            raise _bad("engine-arg-not-allowed", f"[engine_args] {key} isn't on gpubox's {engine} allowlist",
                       f"use one of: {', '.join(sorted(ALLOWED[engine]))}")
        if engine == "vllm" and key.replace("_", "-") not in engines.vllm().flags:
            raise _bad("engine-arg-not-allowed", f"the pinned vLLM {engines.vllm().version} has no --{key.replace('_', '-')}",
                       "remove it, or bump engines.lock.json to a vLLM that has it")
        out[key] = _value(engine, key, ALLOWED[engine][key], value)
    return out
```

- [ ] **Step 6: Write the failing test `tests/unit/test_select.py`.** The configs are generic shapes (architecture suffixes, model types the pinned engines list), and the guard doesn't scan tests:

```python
"""Engine selection by task and goal, and the plan refusals (study 2.2, 6.3; production ruling): pure."""

import json

import pytest

from gpubox import engines
from gpubox.contracts.select import select
from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.detect.rules import TaskChoice
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import images

TEI_CPU = sorted(engines.tei().model_types("cpu"))
ENCODER = "bert" if "bert" in TEI_CPU else TEI_CPU[0]
DECODER_ARCH = sorted(a for a in engines.vllm().generate if a.endswith("ForCausalLM"))[0]
VLM_ARCH = sorted(engines.vllm().multimodal)[0]
POOL = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}
MODULES = [{"path": "", "type": "sentence_transformers.models.Transformer"},
           {"path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
           {"path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}]
LLM = {"architectures": [DECODER_ARCH], "model_type": "x", "num_hidden_layers": 4, "num_key_value_heads": 2,
       "head_dim": 64, "max_position_embeddings": 32768}


def meta(tag=None) -> HubMeta:
    return HubMeta(repo="org/m", sha="0" * 40, library_name=None, pipeline_tag=tag, architectures=(), tags=(),
                   gated=False, weights_bytes=100_000_000, files=(("config.json", 10), ("model.safetensors", 100_000_000)))


def repo(config: dict, **docs):
    texts = {"config.json": json.dumps(config).encode()}
    texts.update({k.replace("__", "/").replace("_dot_", "."): (v if isinstance(v, bytes) else json.dumps(v).encode())
                  for k, v in docs.items()})
    return parse(set(texts), texts)


def encoder(**docs):
    return repo({"architectures": ["XModel"], "model_type": ENCODER},
                modules_dot_json=MODULES, **{"1_Pooling__config_dot_json": POOL}, **docs)


def pick(task, files, **kw):
    return select(meta(), files, choice=TaskChoice(task, "test"), weights_bytes=100_000_000, **kw)


def refused(task, files, **kw) -> str:
    with pytest.raises(GpuboxError) as e:
        pick(task, files, **kw)
    return e.value.code


def test_llm_tasks_go_to_vllm_on_a_gpu():
    chat = pick("chat", repo(LLM, tokenizer_config_dot_json={"chat_template": "{{ m }}"}))
    assert (chat.engine, chat.accelerator, chat.runner) == ("vllm", "gpu", "")
    assert refused("chat", repo(LLM), instance_type="ml.c6i.xlarge") == "engine-needs-gpu"
    vision = pick("vision-chat", repo({**LLM, "architectures": [VLM_ARCH]}, chat_template_dot_jinja=b"{{ m }}"))
    assert vision.engine == "vllm"
    assert refused("vision-chat", repo({**LLM, "architectures": [VLM_ARCH]})) == "no-chat-template"
    assert refused("chat", repo({**LLM, "architectures": ["MadeUpForCausalLM"]})) == "architecture-unsupported"


def test_encoder_embeddings_go_to_tei_and_the_goal_picks_the_accelerator():
    cheap = pick("embeddings", encoder())
    assert (cheap.engine, cheap.accelerator, cheap.pooling) == ("tei", "cpu", "cls")
    fast = pick("embeddings", encoder(), goal="throughput")
    assert fast.engine == "tei"
    assert fast.accelerator == ("gpu" if "gpu" in images.FAMILIES["tei"] else "cpu")


def test_llm_embedders_and_rerankers_go_to_vllm_pooling():
    emb = pick("embeddings", repo(LLM, modules_dot_json=MODULES, **{"1_Pooling__config_dot_json":
                                  {"pooling_mode_lasttoken": True}}))
    assert (emb.engine, emb.runner) == ("vllm", "pooling")
    assert refused("text-ranking", repo(LLM)) == "engine-args-required"
    rr = pick("text-ranking", repo(LLM), engine_args={"hf_overrides": {"architectures": ["XForSequenceClassification"]}})
    assert (rr.engine, rr.runner) == ("vllm", "pooling")


def test_pooling_and_modules_tei_cant_run_are_refused():
    bare = repo({"architectures": ["XModel"], "model_type": ENCODER})
    assert refused("embeddings", bare) == "pooling-required"
    assert pick("embeddings", bare, engine_args={"pooling": "mean"}).pooling == "mean"
    assert refused("embeddings", encoder(**{"1_Pooling__config_dot_json": {"pooling_mode_max_tokens": True}})) \
        == "pooling-unsupported"
    dense = [*MODULES, {"path": "3_Dense", "type": "sentence_transformers.models.Dense"}]
    assert refused("embeddings", encoder(modules_dot_json=dense)) == "module-unsupported"
    no_norm = pick("embeddings", encoder(modules_dot_json=MODULES[:2]))
    assert [w["code"] for w in no_norm.warnings] == ["tei-normalizes"]


def test_classifiers_keep_their_contract():
    three = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER,
             "id2label": {"0": "a", "1": "b", "2": "c"}}
    assert pick("text-classification", repo(three)).engine == "tei"
    one = {**three, "id2label": {"0": "LABEL_0"}}
    assert pick("text-classification", repo(one)).engine == "ray"  # TEI would bind /rerank to a 1-label model
    assert pick("text-ranking", repo(one)).engine == "tei"
    assert refused("text-ranking", repo({**one, "problem_type": "regression"}), engine="tei") == "head-mismatch"


def test_ray_tasks_check_the_head_the_tokenizer_and_remote_code():
    ok = {"architectures": ["XForTokenClassification"], "model_type": "x"}
    assert pick("token-classification", repo(ok, tokenizer_dot_json={})).engine == "ray"
    assert refused("token-classification", repo({**ok, "architectures": ["XModel"]})) == "head-mismatch"
    spm = parse({"config.json", "spiece.model"}, {"config.json": json.dumps(ok).encode()})
    assert refused("token-classification", spm) == "tokenizer-needs-sentencepiece"
    assert refused("token-classification", repo({**ok, "auto_map": {"AutoModel": "m.X"}})) == "remote-code"


def test_quantized_checkpoints_only_on_vllm():
    q = {**LLM, "quantization_config": {"quant_method": "awq"}}
    assert pick("chat", repo(q, tokenizer_config_dot_json={"chat_template": "x"})).engine == "vllm"
    three = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER, "id2label": {"0": "a", "1": "b"},
             "quantization_config": {"quant_method": "gptq"}}
    assert refused("text-classification", repo(three)) == "quantized-needs-vllm"
    assert refused("chat", repo({**LLM, "quantization_config": {"quant_method": "made-up"}})) == "quantization-unsupported"


def test_refused_tasks_declared_engines_and_warnings():
    assert refused("translation", repo(LLM)) == "task-refused"
    assert refused("chat", repo(LLM, chat_template_dot_jinja=b"x"), engine="ray") == "engine-not-for-task"
    thinking = pick("chat", repo(LLM, chat_template_dot_jinja=b"{% if enable_thinking %}<think>{% endif %}"))
    assert {w["code"] for w in thinking.warnings} == {"reasoning-max-len", "reasoning-in-content"}  # model type "x"
    custom = pick("custom", repo(LLM))
    assert custom.engine == "ray" and [w["code"] for w in custom.warnings] == ["generic-app-on-gpu"]


def test_a_multi_label_or_regression_classifier_never_goes_to_tei():
    """TEI 1.9.4's /predict softmaxes every head with more than one label (core/src/infer.rs) and never reads
    problem_type: the Hub library's pipeline (Ray) applies the sigmoid a multi-label model needs."""
    three = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER,
             "id2label": {"0": "a", "1": "b", "2": "c"}}
    assert pick("text-classification", repo({**three, "problem_type": "multi_label_classification"})).engine == "ray"
    assert pick("text-classification", repo({**three, "problem_type": "regression"})).engine == "ray"
    assert pick("text-classification", repo({**three, "problem_type": "single_label_classification"})).engine == "tei"


def test_an_encoder_on_a_declared_vllm_and_the_internal_code_never_surfaces():
    emb = pick("embeddings", encoder(), engine="vllm")  # decision D1's option: OpenAI's /v1/embeddings on a GPU
    assert (emb.engine, emb.runner, emb.accelerator) == ("vllm", "pooling", "gpu")
    one = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER, "id2label": {"0": "LABEL_0"}}
    with pytest.raises(GpuboxError) as e:
        pick("text-ranking", repo(one), engine="vllm")
    assert e.value.code == "engine-not-for-model" and "TEI" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        pick("embeddings", repo(LLM, modules_dot_json=MODULES), engine="tei")  # a decoder, declared on TEI
    assert e.value.code == "engine-not-for-model" and "vllm" in e.value.fix and e.value.engine == "tei"


def test_refusals_carry_the_engine_that_refused():
    with pytest.raises(GpuboxError) as e:
        pick("text-ranking", repo(LLM))
    assert (e.value.code, e.value.engine) == ("engine-args-required", "vllm")  # init writes vLLM's contract


def test_speech_goes_to_vllm_on_a_gpu_and_to_ray_on_cpu():
    arch = sorted(engines.vllm().transcription)[0]
    asr = {"architectures": [arch], "model_type": "x"}
    assert pick("automatic-speech-recognition", repo(asr)).engine == "ray"  # small, balanced: Ray on CPU
    assert pick("automatic-speech-recognition", repo(asr), goal="latency").engine == "vllm"
    assert pick("automatic-speech-recognition", repo(asr), instance_type="ml.g6.xlarge").engine == "vllm"
    assert refused("automatic-speech-recognition", repo(asr), engine="vllm", instance_type="ml.c6i.xlarge") \
        == "engine-needs-gpu"


def test_a_quantization_scheme_the_gpu_cant_run_is_refused():
    fp4 = {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"num_bits": 4, "type": "float"}}}}
    assert refused("chat", repo({**LLM, "quantization_config": fp4}, chat_template_dot_jinja=b"x")) \
        == "quantization-unsupported"
    int4 = {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"num_bits": 4, "type": "int"}}}}
    assert pick("chat", repo({**LLM, "quantization_config": int4}, chat_template_dot_jinja=b"x")).engine == "vllm"


def test_chat_proposes_a_matching_reasoning_parser_and_warns_on_tools():
    parser = sorted(engines.vllm().reasoning_parsers)[0]
    sel = pick("chat", repo({**LLM, "model_type": parser},
                            chat_template_dot_jinja=b"{% if enable_thinking %}<think>{% endif %}{{ tools }}"))
    assert dict(sel.proposed_args) == {"reasoning_parser": parser}  # a match on vendored data, no model named
    assert "tools-off" in {w["code"] for w in sel.warnings}


def test_vllm_embeddings_name_the_prompts_the_caller_must_prepend():
    st = {"prompts": {"query": "Instruct: retrieve\nQuery: ", "document": ""}}
    sel = pick("embeddings", repo(LLM, modules_dot_json=MODULES, config_sentence_transformers_dot_json=st,
                                  **{"1_Pooling__config_dot_json": {"pooling_mode_lasttoken": True}}))
    assert sel.engine == "vllm" and dict(sel.prompt_texts)["query"].startswith("Instruct")
    assert "embedding-prompts" in {w["code"] for w in sel.warnings}


def test_remote_code_on_tei_and_a_repo_the_library_cant_load():
    assert refused("embeddings", encoder(config_dot_json={"architectures": ["XModel"], "model_type": ENCODER,
                                                           "auto_map": {"AutoModel": "m.X"}})) == "remote-code"
    if engines.tei().remote_code_types:  # TEI's own implementation of a remote-code family is served
        family = sorted(engines.tei().remote_code_types & engines.tei().model_types("cpu"))[:1]
        for mt in family:
            assert pick("embeddings", repo({"architectures": ["XModel"], "model_type": mt, "auto_map": {"AutoModel": "m.X"}},
                                           modules_dot_json=MODULES, **{"1_Pooling__config_dot_json": POOL})).engine == "tei"
    raw = parse({"config.json", "model.pth"}, {"config.json": json.dumps({"dim": 512}).encode()})
    sel = pick("text-to-speech", raw)
    assert sel.engine == "ray" and "default-load-unfit" in {w["code"] for w in sel.warnings}


def test_quality_changing_engine_args_need_the_risk_accepted():
    assert refused("chat", repo(LLM, chat_template_dot_jinja=b"x"), engine_args={"kv_cache_dtype": "fp8"}) \
        == "eval-gate-required"
    assert pick("chat", repo(LLM, chat_template_dot_jinja=b"x"), engine_args={"kv_cache_dtype": "fp8"},
                accept_quality_risk=True).engine == "vllm"
```

(`encoder(config_dot_json=...)` replaces the encoder's config: `repo` writes `config.json` first, then the keyword files over it.)

(The guard doesn't scan `tests/`, so the module type strings in `MODULES` are fine there.)

- [ ] **Step 7: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_select.py -v`
Expected: `ModuleNotFoundError: No module named 'gpubox.contracts.select'`.

- [ ] **Step 8: Create `src/gpubox/contracts/select.py`**

```python
"""Engine selection by task and goal, never by model (product-decisions, "Production grade everywhere"), and the plan
refusals of the task-endpoints study (2.2 "Checks before a contract is chosen", 6.3). The engine is the first of the
task's catalog engines that serves this model correctly; a model none serves correctly is refused with the reason and
the fix, before any AWS call. Every check reads generic metadata (the task, config.json's architectures, model type,
problem type and quantization, the embedding module files, the chat template) and the pinned engines' capability
data; no model ID is read."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox import engines
from gpubox.contracts import catalog
from gpubox.contracts import engine_args as knobs  # `engine_args` is select()'s parameter (the [engine_args] table)
from gpubox.detect import rules
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import allowlist, images

if TYPE_CHECKING:
    from gpubox.detect.configs import RepoFiles
    from gpubox.detect.hub import HubMeta
    from gpubox.detect.rules import TaskChoice

GPU_GOALS = ("latency", "throughput")
DECODER_SUFFIXES = ("ForCausalLM", "LMHeadModel")
CLASSIFIER_SUFFIXES = ("ForSequenceClassification", "ForTokenClassification")
TEI_POOLING = {"pooling_mode_cls_token": "cls", "pooling_mode_mean_tokens": "mean", "pooling_mode_lasttoken": "last-token"}
TEI_MODULES = {"dense": ("Transformer", "Pooling", "Normalize"), "sparse": ("MLMTransformer", "SpladePooling")}
TEI_PROBLEM_TYPES = ("", "single_label_classification")  # TEI's /predict softmaxes every multi-label head (infer.rs)
# Quantization methods vLLM 0.30 runs on Ada GPUs (L4), from its "Supported Hardware" table; the others are refused.
VLLM_QUANT = frozenset({"awq", "awq_marlin", "gptq", "gptq_marlin", "fp8", "compressed-tensors", "bitsandbytes", "modelopt"})
# Schemes inside an allowed method that need a newer GPU than the allowlist's (compute capability, from the scheme's
# own kernels: FP4 needs Blackwell, sm_100); a scheme gpubox can't place is refused, not left to crash at start.
SCHEME_MIN_CC = {"fp4": (10, 0), "nvfp4": (10, 0), "mxfp4": (10, 0)}
REASONING_MARKERS = ("enable_thinking", "<think>")
TOOL_MARKERS = ("tools", "tool_call")
SPM_FILES = (".model", ".spm")
TEXT_TOKENIZERS = ("tokenizer.json", "vocab.txt", "vocab.json")
RAW_WEIGHTS = (".pth", ".pt", ".ckpt")
MEDIA_TASKS = frozenset({"image-classification", "image-feature-extraction", "object-detection", "image-segmentation",
                         "audio-classification", "custom", "oip-v2"})
NOT_HERE = "not-this-engine"  # an engine the model isn't for (an encoder on vLLM): the next engine is tried


@dataclass(frozen=True)
class Selection:
    task: str
    engine: str  # ray | tei | vllm
    accelerator: str  # cpu | gpu
    reason: str  # why this engine, one line, for plan and consent
    task_reason: str  # TaskChoice.reason
    pooling: str = ""  # TEI POOLING: cls, mean, splade, last-token
    runner: str = ""  # vLLM: "" (generate) or "pooling"
    prompts: tuple[str, ...] = ()  # the embedding prompt names (RepoFiles.st_config "prompts")
    prompt_texts: tuple[tuple[str, str], ...] = ()  # (name, text): vLLM doesn't apply them, so plan shows them
    proposed_args: tuple[tuple[str, str], ...] = ()  # [engine_args] init writes (key, value): data matches only
    warnings: tuple[dict, ...] = ()
    notes: tuple[str, ...] = ()


class SelectionRefused(GpuboxError):
    """A refusal, with the engine whose check refused (init writes that engine's contract, so a later fix such as
    [engine_args] hf_overrides keeps the routes and the example it wrote)."""

    def __init__(self, err: GpuboxError, engine: str):
        super().__init__(err.cls, err.code, err.cause, err.fix)
        self.engine = engine


def _refuse(code: str, cause: str, fix: str) -> GpuboxError:
    return GpuboxError("preflight", code, cause, fix)


def _archs(files: RepoFiles) -> list[str]:
    a = files.config.get("architectures")
    return [x for x in a if isinstance(x, str)] if isinstance(a, list) else []


def is_decoder(files: RepoFiles) -> bool:
    return any(a.endswith(DECODER_SUFFIXES) for a in _archs(files)) or files.config.get("is_decoder") is True


def quant_method(files: RepoFiles) -> str:
    q = files.config.get("quantization_config") or rules.text_quant(files.config)
    return str(q.get("quant_method", "unknown")).lower() if isinstance(q, dict) else ""


def quant_scheme(files: RepoFiles) -> str:
    """The scheme inside the method, from quantization_config's own fields: compressed-tensors' 4-bit float weights,
    modelopt's quant_algo, or an MXFP4 method. "" when nothing in SCHEME_MIN_CC applies."""
    q = files.config.get("quantization_config") or rules.text_quant(files.config) or {}
    method = str(q.get("quant_method", "")).lower()
    if method in SCHEME_MIN_CC:
        return method
    algo = str(q.get("quant_algo", "")).lower()
    if algo in SCHEME_MIN_CC:
        return algo
    for group in (q.get("config_groups") or {}).values():
        w = group.get("weights") if isinstance(group, dict) else None
        if isinstance(w, dict) and w.get("num_bits") == 4 and w.get("type") == "float":
            return "fp4"
    return ""


def _gpu_cc(instance_type: str) -> tuple[int, ...]:
    types = [instance_type] if instance_type else allowlist.of_accelerator("gpu")
    gpu = allowlist.load()[types[0]].gpu or {}
    return images.version_tuple(str(gpu.get("compute_capability", "0.0")))


def _tei_accelerator(goal: str, instance_type: str, model_type: str, weights_bytes: int) -> tuple[str, list[dict]]:
    caps, warnings = engines.tei(), []
    if instance_type:
        return ("gpu" if allowlist.load()[instance_type].gpu is not None else "cpu"), warnings
    has_gpu = "gpu" in images.FAMILIES["tei"]
    cpu_ok = model_type in caps.model_types("cpu") and any(
        allowlist.fit(weights_bytes, t)["ok"] for t in allowlist.of_accelerator("cpu")
    )
    if goal in GPU_GOALS:
        if has_gpu and model_type in caps.model_types("gpu"):
            return "gpu", warnings
        warnings.append({"code": "tei-gpu-unverified", "message": f"goal {goal} would run TEI on a GPU; TEI's GPU "
                         "image isn't verified on an inference component, so this runs on CPU"})
        return "cpu", warnings
    return ("cpu" if cpu_ok or not has_gpu else "gpu"), warnings


def _pooling(task: str, files: RepoFiles, args: dict) -> str:
    if task == "sparse-embeddings":
        return "splade"
    if args.get("pooling"):
        return str(args["pooling"])
    if not files.modules:
        raise _refuse("pooling-required", "the repo has no modules.json, so its pooling is unknown, and TEI would pool "
                      "with CLS without a word", '[engine_args] pooling = "cls", "mean" or "last-token", from the '
                      "model card")
    cfg = files.module_config("Pooling")
    modes = [mode for key, mode in TEI_POOLING.items() if cfg.get(key) is True]
    others = [k for k, v in cfg.items() if k.startswith("pooling_mode_") and v is True and k not in TEI_POOLING]
    if others or len(modes) != 1:
        raise _refuse("pooling-unsupported", f"the pooling in 1_Pooling/config.json ({', '.join(others or modes) or 'none'}) "
                      "isn't one TEI runs (cls, mean, last-token)", 'set task = "custom" and pool in app/deployment.py')
    return modes[0]


def _modules(kind: str, files: RepoFiles) -> list[dict]:
    allowed = TEI_MODULES[kind]
    bad = [str(m.get("type", "")) for m in files.modules if not str(m.get("type", "")).endswith(allowed)]
    if bad:
        raise _refuse("module-unsupported", f"modules.json has {', '.join(bad)}, which TEI doesn't run, so its vectors "
                      "would differ from the model's", 'set task = "custom" and run the modules in app/deployment.py')
    if kind == "dense" and files.modules and not any(str(m.get("type", "")).endswith("Normalize") for m in files.modules):
        return [{"code": "tei-normalizes", "message": "modules.json has no Normalize module, but TEI normalizes "
                 'embeddings unless a request sends "normalize": false'}]
    return []


def _prompts(files: RepoFiles) -> tuple[tuple[str, str], ...]:
    p = files.st_config.get("prompts")
    return tuple(sorted((str(k), str(v)) for k, v in p.items())) if isinstance(p, dict) else ()


def _tei(task: str, meta: HubMeta, files: RepoFiles, args: dict, goal: str, instance_type: str, size: int) -> Selection:
    if is_decoder(files):
        raise _refuse(NOT_HERE, "an LLM (decoder): vLLM serves it", "")
    mt, caps = str(files.config.get("model_type", "")), engines.tei()
    if files.config.get("auto_map") and mt not in caps.remote_code_types:
        raise _refuse("remote-code", f"the repo brings its own model code (auto_map) for model type {mt or 'unknown'}, "
                      f"and TEI would run its stock {mt or 'model'} instead: the vectors would differ from the model's",
                      'set task = "custom" and bring the code in app/')
    accel, warnings = _tei_accelerator(goal, instance_type, mt, size)
    if mt not in caps.model_types(accel):
        raise _refuse("architecture-unsupported", f"TEI {caps.version} on {accel.upper()} doesn't serve model type "
                      f"{mt or 'unknown'}", 'set task = "custom" to serve it with your own code')
    archs, labels = _archs(files), rules.label_count(files.config)
    seq = any(a.endswith("ForSequenceClassification") for a in archs)
    problem = str(files.config.get("problem_type") or "")
    pooling = ""
    if task == "text-classification":
        if not seq:
            raise _refuse("head-mismatch", "text-classification needs a *ForSequenceClassification head; without one a "
                          "random head would answer", "pick the fine-tuned classifier of the model")
        if labels == 1:
            raise _refuse(NOT_HERE, "TEI serves a 1-label classifier as a reranker", "")
        if problem not in TEI_PROBLEM_TYPES:  # multi-label or regression: softmax would make the scores wrong
            raise _refuse(NOT_HERE, f"TEI's /predict applies softmax, and this classifier is {problem}", "")
    elif task == "text-ranking":
        if not seq or labels != 1 or rules.is_regression(files):
            raise _refuse("head-mismatch", "a reranker needs a 1-label *ForSequenceClassification head that isn't a "
                          "regression scorer", 'set task = "text-classification" for a scorer')
    elif task == "sparse-embeddings":
        if not any(a.endswith("ForMaskedLM") for a in archs):
            raise _refuse("head-mismatch", "sparse embeddings need the *ForMaskedLM head", "pick the sparse encoder")
        warnings += _modules("sparse", files)
        pooling = "splade"
    else:
        if any(a.endswith(CLASSIFIER_SUFFIXES) for a in archs):
            raise _refuse("head-mismatch", "embeddings come from the base encoder, and this is a classifier",
                          "pick the embedding model, or set task to the classifier's task")
        warnings += _modules("dense", files)
        pooling = _pooling(task, files, args)
    why = f"TEI {caps.version} on {accel.upper()}: an encoder (model type {mt}) for {task}; goal {goal}"
    texts = _prompts(files)
    return Selection(task, "tei", accel, why, "", pooling=pooling, prompts=tuple(n for n, _ in texts),
                     warnings=tuple(warnings))


ASR_GPU_BYTES = 1_000_000_000  # speech weights above this decode too slowly on 2 CPU cores (opinion; Task 16 measures)


def _gpu_bound(task: str, meta: HubMeta, goal: str, instance_type: str, size: int) -> bool:
    """Whether a task that also has a Ray CPU row (ASR) goes to vLLM: a GPU instance, a GPU goal, weights above
    ASR_GPU_BYTES, or a model the size rule puts on a GPU. (engine = "vllm" in gpubox.toml skips this check.)"""
    if instance_type:
        return allowlist.load()[instance_type].gpu is not None
    return goal in GPU_GOALS or size > ASR_GPU_BYTES or rules.accelerator(meta.pipeline_tag or task, size) == "gpu"


def _vllm(task: str, meta: HubMeta, files: RepoFiles, args: dict, goal: str, instance_type: str, size: int,
          explicit: bool) -> Selection:
    caps, archs = engines.vllm(), _archs(files)
    arch = archs[0] if archs else ""
    if task == "automatic-speech-recognition" and not explicit and not _gpu_bound(task, meta, goal, instance_type, size):
        raise _refuse(NOT_HERE, "a small speech model on CPU: Ray serves it", "")
    if instance_type and allowlist.load()[instance_type].gpu is None:
        raise _refuse("engine-needs-gpu", f"{task} runs on vLLM, which needs a GPU; {instance_type} has none",
                      "set instance_type to a GPU type: " + ", ".join(allowlist.of_accelerator("gpu")))
    runner, warnings, proposed = "", [], []
    if files.config.get("auto_map") and arch not in caps.architectures:  # before the support check: it says why
        raise _refuse("remote-code", "the model needs its own remote code, which gpubox never runs in vLLM",
                      'set task = "custom" and bring the code in app/')
    if task in {"chat", "completion"}:
        supported = caps.generate | caps.multimodal
    elif task == "vision-chat":
        supported = caps.multimodal
        if not files.chat_template:
            raise _refuse("no-chat-template", "vision chat needs a chat template, and the repo has none",
                          "pick the instruct variant of the model")
    elif task == "automatic-speech-recognition":
        supported = caps.transcription
    elif task == "embeddings":
        if not is_decoder(files) and not explicit:
            raise _refuse(NOT_HERE, "an encoder: TEI serves it", "")
        supported, runner = caps.pooling | caps.generate, "pooling"
    else:  # text-ranking
        if not is_decoder(files):
            raise _refuse(NOT_HERE if not explicit else "engine-not-for-model", "an encoder cross-encoder: TEI serves "
                          "it (vLLM's cross-encoder scoring isn't verified on SageMaker yet)", "remove engine from "
                          "gpubox.toml: TEI serves it")
        if "hf_overrides" not in args:
            raise _refuse("engine-args-required", "an LLM reranker needs vLLM's hf_overrides to score with the right "
                          "head; without them vLLM attaches a random one", "set [engine_args] hf_overrides as vLLM's "
                          "score-model docs give for this model family")
        supported, runner = caps.pooling | caps.score | caps.generate, "pooling"
    if arch not in supported:
        raise _refuse("architecture-unsupported", f"the pinned vLLM {caps.version} doesn't serve {arch or 'this model'}"
                      f" for {task}", 'set task = "custom" to serve it with your own code')
    scheme = quant_scheme(files)
    if scheme and _gpu_cc(instance_type) < SCHEME_MIN_CC[scheme]:
        need = ".".join(map(str, SCHEME_MIN_CC[scheme]))
        raise _refuse("quantization-unsupported", f"the checkpoint is {scheme}-quantized, which needs a GPU of compute "
                      f"capability {need} or more; the allowlisted GPU has less", "pick the FP8, AWQ or GPTQ variant")
    template = files.chat_template
    if task in {"chat", "vision-chat"} and any(m in template for m in REASONING_MARKERS):
        warnings.append({"code": "reasoning-max-len", "message": "the chat template has a thinking switch: answers "
                         "may stop at max_model_len with finish_reason length; raise [engine_args] max_model_len, or "
                         "turn thinking off per request"})
        mt = str(files.config.get("model_type", "")).lower()
        parser = next((p for p in sorted(caps.reasoning_parsers, key=len, reverse=True) if mt.startswith(p.lower())), "")
        if parser and "reasoning_parser" not in args:
            proposed.append(("reasoning_parser", parser))  # data match: the model type and vLLM's parser names
        elif not parser and "reasoning_parser" not in args:
            warnings.append({"code": "reasoning-in-content", "message": "no vLLM reasoning parser matches this model "
                             "type: the thinking text arrives in message.content; set [engine_args] reasoning_parser "
                             f"(one of {', '.join(sorted(caps.reasoning_parsers))})"})
    if task in {"chat", "vision-chat"} and any(m in template for m in TOOL_MARKERS) and "tool_call_parser" not in args:
        warnings.append({"code": "tools-off", "message": "the chat template takes tools, but no tool-call parser is set: "
                         "requests with tools answer 400 until [engine_args] sets tool_call_parser (one of vLLM's: "
                         "see the model card) and enable_auto_tool_choice = true"})
    texts = _prompts(files) if task == "embeddings" else ()
    if any(t for _, t in texts):
        shown = "; ".join(f"{n}: {t!r}" for n, t in texts if t)
        warnings.append({"code": "embedding-prompts", "message": "vLLM doesn't apply the model's prompts on "
                         f"/v1/embeddings: prepend the prompt to each input yourself ({shown})"})
    why = f"vLLM {caps.version} on GPU: {task}" + (" (pooling runner)" if runner else "") + f"; goal {goal}"
    return Selection(task, "vllm", "gpu", why, "", runner=runner, prompts=tuple(n for n, _ in texts),
                     prompt_texts=texts, proposed_args=tuple(proposed), warnings=tuple(warnings))


def _ray(task: str, meta: HubMeta, files: RepoFiles, instance_type: str, size: int) -> Selection:
    spec = catalog.load().task(task)
    archs, heads = _archs(files), tuple((spec.ray if spec else {}).get("heads", ()))
    warnings: list[dict] = []
    if task == "custom":
        if is_decoder(files) or meta.pipeline_tag in rules.LLM_TASKS:
            warnings.append({"code": "generic-app-on-gpu", "message": "this looks like an LLM served by your own Ray "
                             "app: no continuous batching and no token streaming; set task = \"chat\" for vLLM"})
    else:
        if files.config.get("auto_map"):
            raise _refuse("remote-code", "the model needs its own remote code, which the task's default code never "
                          "runs", 'set task = "custom" and bring the code in app/')
        if heads and not any(a.endswith(heads) for a in archs):
            raise _refuse("head-mismatch", f"{task} loads a {' or '.join('*' + h for h in heads)} head and config.json "
                          f"has {', '.join(archs) or 'none'}: a random head would answer", "pick the model fine-tuned "
                          "for the task, or set task to what it is")
        if task not in MEDIA_TASKS and not any(files.has(f) for f in TEXT_TOKENIZERS) and any(
            p.endswith(SPM_FILES) for p in files.present
        ):
            raise _refuse("tokenizer-needs-sentencepiece", "the tokenizer is only a sentencepiece file, which the "
                          "pinned Ray image can't read", "wait for M1b's vendored deps, or pick a model with a "
                          "tokenizer.json")
        no_config = not files.config.get("model_type") and not files.config.get("architectures")
        raw_only = any(p.endswith(RAW_WEIGHTS) for p in files.present) and not any(
            p.endswith(".safetensors") for p in files.present
        )
        if no_config or raw_only:  # the Hub library can't load it: init writes load() and predict() for you to fill
            warnings.append({"code": "default-load-unfit", "message": "the task's default code loads models with the "
                             "Hub library, and this repo has " + ("no model_type in config.json" if no_config else
                             "only raw checkpoint files") + f": write load() and predict() for {task} in "
                             "app/deployment.py (plan refuses app-not-written until you do)"})
    accel = rules.accelerator(meta.pipeline_tag or task, size)
    if instance_type:
        accel = "gpu" if allowlist.load()[instance_type].gpu is not None else "cpu"
    why = f"Ray Serve on {accel.upper()}: " + ("your own code" if task == "custom" else f"the {task} contract runtime")
    return Selection(task, "ray", accel, why, "", warnings=tuple(warnings))


def _serves(task: str, spec, try_one) -> list[str]:
    """The task's engines that would serve this model (for a refusal's fix)."""
    out = []
    for e in spec.engines:
        try:
            try_one(e, False)
            out.append(e)
        except GpuboxError:
            continue
    return out


def select(
    meta: HubMeta,
    files: RepoFiles,
    *,
    choice: TaskChoice,
    engine: str = "",
    goal: str = "balanced",
    instance_type: str = "",
    engine_args: dict | None = None,
    weights_bytes: int = 0,
    accept_quality_risk: bool = False,
) -> Selection:
    cat, task = catalog.load(), choice.task
    if task in cat.refused:
        raise _refuse("task-refused", f"task {task}: {cat.refused[task]}", 'set task = "custom" in gpubox.toml')
    spec = cat.task(task)
    if spec is None:
        raise ValueError(f"choose_task gave {task}, which isn't in the catalog")
    args = dict(engine_args or {})
    candidates = [engine] if engine else list(spec.engines)
    if engine and engine not in spec.engines:
        raise _refuse("engine-not-for-task", f"engine {engine} doesn't serve {task}; {', '.join(spec.engines)} does",
                      f'remove engine from gpubox.toml, or set engine = "{next(iter(spec.engines))}"')
    quant = quant_method(files)
    if quant:
        if "vllm" not in candidates:
            raise _refuse("quantized-needs-vllm", f"the checkpoint is quantized ({quant}); only vLLM on a GPU serves "
                          f"quantized checkpoints, and vLLM doesn't serve {task}", "use the model's unquantized variant")
        if quant not in VLLM_QUANT:
            raise _refuse("quantization-unsupported", f"vLLM on the allowlisted GPU doesn't run {quant} checkpoints",
                          f"pick a variant quantized with one of: {', '.join(sorted(VLLM_QUANT))}")
        candidates = ["vllm"]

    def try_one(e: str, explicit: bool) -> Selection:
        if e != "ray":
            knobs.check(e, args, accept_quality_risk=accept_quality_risk)
        elif args and len(candidates) == 1:  # a TEI-or-Ray task falls to Ray only when TEI can't serve it
            knobs.check("ray", args)
        if e == "tei":
            return _tei(task, meta, files, args, goal, instance_type, weights_bytes)
        if e == "vllm":
            return _vllm(task, meta, files, args, goal, instance_type, weights_bytes, explicit)
        return _ray(task, meta, files, instance_type, weights_bytes)

    errors: list[tuple[str, GpuboxError]] = []
    for e in candidates:
        try:
            sel = try_one(e, explicit=bool(engine))
        except GpuboxError as err:
            errors.append((e, err))
            continue
        return Selection(**{**sel.__dict__, "task_reason": choice.reason, "notes": tuple(choice.notes)})
    real = next(((e, err) for e, err in errors if err.code != NOT_HERE), None)
    if real is not None:
        raise SelectionRefused(real[1], real[0])
    # every candidate said "not this engine": only a declared engine gets here (the catalog's own order always has
    # a fitting engine or a real refusal). Never surface the internal code: name the engines that do serve it.
    e, err = errors[0]
    serves = [x for x in _serves(task, spec, try_one) if x != e] if engine else []
    fix = (f'remove engine from gpubox.toml (plan then picks {serves[0]})' if serves
           else 'set task = "custom" to serve it with your own code')
    raise SelectionRefused(_refuse("engine-not-for-model", f"engine {e} doesn't serve this model for {task}: "
                                   f"{err.cause}", fix), e)
```

It needs `rules.text_quant(config) -> dict | None` (a multimodal config keeps its `quantization_config` under `text_config`). Add it to `src/gpubox/detect/rules.py` next to `label_count`:

```python
def text_quant(config: dict) -> dict | None:
    """A multimodal config keeps its quantization under text_config."""
    tc = config.get("text_config")
    q = tc.get("quantization_config") if isinstance(tc, dict) else None
    return q if isinstance(q, dict) else None
```

The engine order is the catalog's. A TEI-first task (embeddings, text-ranking, text-classification) therefore tries TEI, then vLLM or Ray. ASR tries vLLM for GPU-bound models, then Ray. A `not-this-engine` error only moves to the next engine. It covers an encoder on vLLM, a decoder on TEI, a 1-label or multi-label classifier on TEI, and a small speech model on vLLM. When no engine fits, `select` raises the first real refusal. A bad pooling config then says `pooling-unsupported`, not "vLLM doesn't serve encoders". `not-this-engine` never reaches a user. When every candidate said it, and only a declared `engine` can get there, the refusal is `engine-not-for-model`. Its fix names the engine that does serve the model. Every refusal is a `SelectionRefused` carrying the engine that refused, which init uses (Task 10). `engine = "vllm"` on an encoder embedder is the opt-in to OpenAI's `/v1/embeddings` on a GPU (decision D1). On an encoder cross-encoder it is refused until vLLM's cross-encoder path is verified on SageMaker. The module import is `engine_args as knobs` because `select`'s own `engine_args` parameter (the `[engine_args]` table) would otherwise shadow it. The contract diff between engines is Task 10's `contract-change` warning.

Give the GPU entry of `src/gpubox/targets/sagemaker/instances.json` two fields the rules read: `"bandwidth_gbs": 300` and `"compute_capability": "8.9"`. They are the L4's memory bandwidth and Ada's compute capability, from NVIDIA's L4 datasheet, the perf study's [l4] source. Add them to `tests/unit/test_allowlist.py`'s expectation if it pins the entry.

- [ ] **Step 9: Run the unit tests**

Run: `uv run --group dev pytest tests/unit/test_sizing.py tests/unit/test_engine_args.py tests/unit/test_select.py -v`
Expected: all pass. A failure on `ENCODER` or `DECODER_ARCH` means the capability data from Task 2 is missing its sets: fix Task 2's probe, never the test.

- [ ] **Step 10: Write `tests/integration/hub/test_select_hub.py`**: every fixture's real files at its pinned sha, through `choose_task` and `select`:

```python
"""Selection on the live Hub (study 6.5): each fixture model's real files pick the engine the production ruling says,
or the refusal the study lists."""

import json
from pathlib import Path

import pytest

from gpubox import engines
from gpubox.contracts.select import select
from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import choose_task, staged_bytes
from gpubox.errors import GpuboxError

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
RERANK_OVERRIDES = {"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"],
                    "is_original_qwen3_reranker": True}  # vLLM's documented hf_overrides for this family
TEI_SST2 = "tei" if "distilbert" in engines.tei().model_types("cpu") else "ray"
WANT = {
    "Qwen/Qwen3-0.6B": ("vllm", ""),
    "HuggingFaceTB/SmolVLM-256M-Instruct": ("vllm", ""),
    "BAAI/bge-small-en-v1.5": ("tei", "cls"),
    "sentence-transformers/all-MiniLM-L6-v2": ("tei", "mean"),
    "Qwen/Qwen3-Embedding-0.6B": ("vllm", ""),
    "prithivida/Splade_PP_en_v1": ("tei", "splade"),
    "cross-encoder/ms-marco-MiniLM-L6-v2": ("tei", ""),
    "HuggingFaceFW/fineweb-edu-classifier": ("ray", ""),
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": (TEI_SST2, ""),
    "dslim/distilbert-NER": ("ray", ""),
    "microsoft/resnet-18": ("ray", ""),
    "openai/whisper-tiny": ("ray", ""),
    "openai/whisper-large-v3-turbo": ("vllm", ""),  # over ASR_GPU_BYTES: vLLM transcription on a GPU
    "SamLowe/roberta-base-go_emotions": ("ray", ""),  # multi-label: TEI would softmax it
    "hexgrad/Kokoro-82M": ("ray", ""),  # warned default-load-unfit (below)
    "fastino/gliner2-base-v1": ("ray", ""),
    "Qwen/Qwen2.5-0.5B-Instruct-AWQ": ("vllm", ""),
}
REFUSED = {"Qwen/Qwen3-Reranker-0.6B": "engine-args-required", "Helsinki-NLP/opus-mt-en-de": "task-refused",
           "hf-internal-testing/tiny-stable-diffusion-torch": "task-refused"}
WARNED = {"hexgrad/Kokoro-82M": "default-load-unfit", "Qwen/Qwen3-Embedding-0.6B": "embedding-prompts"}


def run(repo: str, **kw):
    meta = fetch(repo, FIXTURES[repo]["sha"])
    files = read(meta)
    return select(meta, files, choice=choose_task(meta, files), weights_bytes=staged_bytes(meta), **kw)


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(WANT))
def test_each_fixture_gets_its_engine(repo):
    sel = run(repo)
    assert (sel.engine, sel.pooling) == WANT[repo], (repo, sel)


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(REFUSED))
def test_each_refused_fixture_says_why(repo):
    with pytest.raises(GpuboxError) as e:
        run(repo)
    assert e.value.code == REFUSED[repo] and len(e.value.fix) > 10


@pytest.mark.network
def test_the_llm_reranker_runs_on_vllm_with_its_overrides():
    sel = run("Qwen/Qwen3-Reranker-0.6B", engine_args={"hf_overrides": RERANK_OVERRIDES})
    assert (sel.engine, sel.runner) == ("vllm", "pooling")


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(WARNED))
def test_each_warned_fixture_says_so(repo):
    assert WARNED[repo] in {w["code"] for w in run(repo).warnings}


@pytest.mark.network
def test_the_chat_fixture_gets_its_reasoning_parser_proposed():
    sel = run("Qwen/Qwen3-0.6B")
    assert dict(sel.proposed_args).get("reasoning_parser") in engines.vllm().reasoning_parsers
```

- [ ] **Step 11: Run the suites**

Run: `uv run --group dev pytest -m network tests/integration/hub/test_select_hub.py -v && make lint && make test && make test-hub`
Expected: all pass, the existing hub suite included. A fixture that selects differently is a finding. Read its files. Decide whether the rule or the expectation is wrong. Fix the rule only with a generic signal. (Kokoro's expectation rests on its `config.json` having no `model_type` and its weights being `.pth` only. If the pinned sha differs, the generic rule decides and the expectation follows the files.)

- [ ] **Step 12: Commit (main session)**

```bash
git add src/gpubox/contracts/sizing.py src/gpubox/contracts/engine_args.py src/gpubox/contracts/select.py \
  src/gpubox/detect/rules.py src/gpubox/targets/sagemaker/instances.json tests/unit/test_sizing.py \
  tests/unit/test_engine_args.py tests/unit/test_select.py tests/integration/hub/test_select_hub.py
git commit -m "feat(select): engines by task and goal, vLLM KV sizing, [engine_args] allowlist, the study's refusals"
```

---

### Task 10: vLLM and TEI presets: render, plan, consent, init

The selection becomes a deployment. A vLLM or TEI deployment is an env-only container. It holds the pinned image, gpubox's engine env and the data cache. It also holds `EnableNetworkIsolation` on the Model and the endpoint config. The weights are the Model's primary `S3Prefix` data source at `/opt/ml/model`. It has no `AdditionalModelDataSources`, so research change 26's refusal doesn't apply. No code bundle. The IC's CPU reservation, its startup timeout and its scaling target are per engine (spike V's CPU-reservation finding, M0's measured starts, perf study 2.4). Apply watches the IC's log while it starts. Apply stops at an engine-fatal line instead of billing a crash loop for 35 min. Plan shows the task with its reason, the engine with its reason, and the routes (TEI's labelled not OpenAI-compatible). Plan also shows the network, vLLM's sizing and output cap, `[engine_args]` and any quality risk accepted. Plan ends with one availability line: one copy, one instance, scale to zero, the cold start, an update's downtime. Consent shows the same lines on both surfaces, and so does `gpubox plan`'s text. `init` of a vLLM or TEI task writes gpubox.toml and an example from the catalog, and no `app/`. That gpubox.toml carries any `[engine_args]` the selection proposes from vendored data. Ray tasks keep today's skeleton until Task 15.

P6 rebase: `engine_lines` goes through P6's `consent_view`/`summary_lines` (P6 Task 17), and `isolated_for` reads `app/code/requirements.txt` through P6's safe reads (P6 Task 3).

**Files:**
- Create: `src/gpubox/targets/sagemaker/engine_env.py`, `tests/unit/test_engine_env.py`, `tests/unit/test_render_engines.py`, `tests/unit/test_plan_engine_lines.py`, `tests/integration/hub/test_init_engine_tasks.py`, `tests/integration/aws/test_t2_plan_engines.py`
- Modify: `src/gpubox/targets/sagemaker/render.py` (`Inputs.env`, `Inputs.isolated`, `Inputs.ic`, `Inputs.startup_s`, `Inputs.target`, `_container`, isolation, `lint`), `src/gpubox/targets/sagemaker/target.py` (`plan_deploy`, `contract_warning`, `engine_doc`, `availability_line`, and remove `task_warnings`), `src/gpubox/targets/sagemaker/apply.py` (the skipped bundle phase, the IC start watch), `src/gpubox/targets/sagemaker/logs.py` (`FATAL`, `fatal_line`), `src/gpubox/targets/base.py` (`TargetPlan.engine`, `TargetPlan.selection`), `src/gpubox/plan.py`, `src/gpubox/events.py` (`PLAN_DOC_SCHEMA`, the `init` doc), `src/gpubox/consent.py` (`engine_lines`), `src/gpubox/ui/static/consent.html` (`engineLines`), `src/gpubox/contracts/catalog.py` (`Catalog.filled`), `src/gpubox/cli.py` (`_init`, `_hint`, `_print_plan`, `plan`/`deploy --accept-quality-risk`)
- Modify the existing tests this task changes the behaviour of, each with its new expectation. `tests/unit/test_sagemaker_target_paths.py`: drop the `task_warnings` cases and the `instance_candidates` ones, because candidates now come from the selection's accelerator. `tests/unit/test_cli_render_paths.py`: `_hint` takes `doc["engine"]`, so add `"engine": ""` to its cases and the "on Ray" wording. `tests/integration/hub/test_cli_core.py`: an LLM init now writes a vLLM preset with no `app/`, `edit` `[]` and the "Nothing to edit" line. The GLiNER2 fixture's init now records `task = "custom"` where it recorded `""`. `tests/integration/aws/test_t2_preflight_paths.py`: `model-too-large` on c6i. Qwen2.5-3B now selects vLLM and gets `engine-needs-gpu`. So use a non-LLM model too large for c6i, such as `google/flan-t5-xl` (text2text-generation, about 11 GB, a `tokenizer.json`), pinned at its sha. `tests/integration/local/test_ui_pages_js.py`

**Interfaces:**
- Consumes: from Task 9, `select.select`, `Selection`, `sizing.size_vllm`, `sizing.DEFAULT_CAP`, `engine_args.check`. From Task 8, `TargetPlan.contract`, `deployed_facts`. From Task 7, `catalog.load().contract`, `Catalog.example`, `rules.choose_task`. From Task 6, `Detection.files`. From Task 2, `images.for_instance(instance, family)`, `images.VLLM_FLOOR`, `images.version_tuple`, `images.lock()`. From Task 1, `routes.with_route`, `routes.route_of`, `routes.normalize`.
- Produces:
  - `engine_env.vllm_env(sel, sizing, *, deployment: str, model: str, goal: str, args: dict[str, str], dtype: str, max_new_tokens: int) -> dict[str, str]`. `engine_env.tei_env(sel, *, args: dict[str, str], weights_bytes: int, dtype: str) -> dict[str, str]`. `engine_env.tei_sizes(weights_bytes, accelerator) -> tuple[int, int]` (the batch limit and the in-flight input cap), `engine_env.REF_IPS`, `engine_env.REF_BYTES`, `engine_env.QUEUE_S`. `engine_env.forbidden(env: dict) -> list[str]`. `engine_env.ENGINE_ENV_NAMES` (every name gpubox writes, which `render.lint`'s secret-name check exempts). `engine_env.WEIGHTS_DIR`
  - `render.Inputs.env: dict` (default `{}`), `render.Inputs.isolated: bool` (default `False`), `render.Inputs.ic: dict | None` (the IC's `ComputeResourceRequirements`, where `None` keeps `CPU_IC`/`GPU_IC`), `render.Inputs.startup_s: int` (default `STARTUP_S`), `render.Inputs.target: float` (default `5.0`, today's). Also `render.ENGINE_FAMILIES = ("tei", "vllm")`, `render.STARTUP_BY_ENGINE` and `render.VLLM_GPU_IC`
  - `target.contract_warning(dep: str, new: Contract) -> dict | None` (code `contract-change`), `target.engine_doc(...) -> dict`, `target.isolated_for(sel, where: Path) -> bool`
  - plan doc keys `engine` (`family`, `version`, `image_tag`, `accelerator`, `network`, `engine_args`, and for vLLM `max_model_len`, `kv`, `kv_tokens`, `concurrency`) and `selection` (`task`, `task_reason`, `engine_reason`, `goal`, `pooling`, `prompts`, `notes`), not hashed (what they describe is in `requests` and `contract`, which are)
  - `consent.engine_lines(doc: dict) -> list[str]`, used by `summary`. `engineLines(p)` in consent.html's pure block, the same lines
  - `Catalog.filled(name: str, mask: str = "[MASK]") -> bytes` (`mask`, not `mask_token`: ruff S107 reads a `*_token` default as a password)
  - `init` doc keys `engine` (`""` when selection refused) and `routes`. Init reports the warning codes from Task 9 as warnings
  - warnings `vllm-cpu-cores` (with a "recommended, not enabled" row), `contract-change`, `smoke-route`, `update-downtime`, `quality-risk`. Refusals `smoke-route`, `smoke-shape`. The engine doc's `availability` and `max_new_tokens`
  - `target.smoke_checks(contract, smoke, example) -> list[dict]`, `target.embedding_limits(contract, files) -> dict`, `target.tei_limits(contract, env) -> dict`, `target.cores_warning(instance, family, cores_reserved) -> dict | None`, `target.update_warning(dep, family) -> dict | None`, `target.availability(family, accelerator) -> dict`. Also `PlanContext.accept_quality_risk` and `Catalog.example_type(name) -> str`
  - plan doc key `quality_risk` (hashed: what the human accepts). CLI `gpubox plan|deploy --accept-quality-risk`
  - `logs.FATAL` (engine-fatal log signatures) and `logs.fatal_line(lines) -> str | None`. Apply's IC wait stops with `GpuboxError("container", "engine-start-failed", <the line>, <fix>, logs_tail=...)` and deletes the IC

- [ ] **Step 1: Write the failing test `tests/unit/test_engine_env.py`**

```python
"""The engine containers' env (deployment spec 2.3; performance study 4.1-4.2): pure."""

import json

from gpubox import engines
from gpubox.contracts.select import Selection
from gpubox.contracts.sizing import Sizing
from gpubox.targets.sagemaker.engine_env import (
    QUEUE_S, REF_BYTES, REF_IPS, TEI_DEFAULTS, forbidden, tei_env, tei_sizes, vllm_env,
)

SIZE = Sizing(8192, 40960, 114688, 160000, 19.5, 1_500_000_000)


def sel(**kw) -> Selection:
    return Selection(**{"task": "chat", "engine": "vllm", "accelerator": "gpu", "reason": "r", "task_reason": "t", **kw})


def vllm(selection=None, *, goal="balanced", args=None, dtype="", cap=1500):
    return vllm_env(selection or sel(), SIZE, deployment="dep-1a2b3c", model="org/m", goal=goal, args=args or {},
                    dtype=dtype, max_new_tokens=cap)


def test_vllm_env_has_the_weights_names_length_cap_and_quiet_settings():
    env = vllm()
    assert env["SM_VLLM_MODEL"] == "/opt/ml/model"
    assert json.loads(env["SM_VLLM_SERVED_MODEL_NAME"]) == ["dep-1a2b3c", "org/m"]
    assert (env["SM_VLLM_MAX_MODEL_LEN"], env["SM_VLLM_GPU_MEMORY_UTILIZATION"]) == ("8192", "0.90")
    assert json.loads(env["SM_VLLM_OVERRIDE_GENERATION_CONFIG"]) == {"max_new_tokens": 1500}  # inside 60 s
    assert env["VLLM_NO_USAGE_STATS"] == env["DO_NOT_TRACK"] == env["HF_HUB_OFFLINE"] == "1"
    assert "SM_VLLM_RUNNER" not in env and "SM_VLLM_PERFORMANCE_MODE" not in env and forbidden(env) == []
    assert "SM_VLLM_DTYPE" not in env and vllm(dtype="float32")["SM_VLLM_DTYPE"] == "float32"  # fp32 stays fp32


def test_goal_runner_and_engine_args():
    env = vllm(sel(runner="pooling", task="embeddings"), goal="throughput",
               args={"max_num_seqs": "64", "max_model_len": "4096",
                     "override_generation_config": '{"temperature":0.2}'})
    assert env["SM_VLLM_RUNNER"] == "pooling" and env["SM_VLLM_MAX_NUM_SEQS"] == "64"
    assert env["SM_VLLM_MAX_MODEL_LEN"] == "8192"  # sizing's value: plan sized with the user's cap already
    assert "SM_VLLM_OVERRIDE_GENERATION_CONFIG" not in env  # a pooling model generates nothing
    if "performance-mode" in engines.vllm().flags:
        assert env["SM_VLLM_PERFORMANCE_MODE"] == "throughput"
    chat = vllm(args={"override_generation_config": '{"temperature":0.2,"max_new_tokens":99}'})
    assert json.loads(chat["SM_VLLM_OVERRIDE_GENERATION_CONFIG"]) == {"temperature": 0.2, "max_new_tokens": 99}


def test_tei_env_on_cpu_and_gpu():
    cpu = tei_env(sel(task="embeddings", engine="tei", accelerator="cpu", pooling="cls"), args={},
                  weights_bytes=133_000_000, dtype="float32")
    assert cpu == {"HF_MODEL_ID": "/opt/ml/model", "HF_HUB_OFFLINE": "1", "MAX_BATCH_TOKENS": "16384",
                   "MAX_CLIENT_BATCH_SIZE": "32", "MAX_CONCURRENT_REQUESTS": str(tei_sizes(133_000_000, "cpu")[1]),
                   "AUTO_TRUNCATE": "true", "RAYON_NUM_THREADS": "2", "POOLING": "cls"}
    gpu = tei_env(sel(task="sentence-similarity", engine="tei", accelerator="gpu", pooling="mean"),
                  args={"max_batch_tokens": "32768"}, weights_bytes=90_000_000, dtype="bfloat16")
    assert "RAYON_NUM_THREADS" not in gpu and gpu["TASK"] == "sentence-similarity" and gpu["MAX_BATCH_TOKENS"] == "32768"
    assert gpu["DTYPE"] == "float32"  # TEI's CUDA default is float16: a bf16 checkpoint keeps its range at float32
    fp16 = tei_env(sel(task="embeddings", engine="tei", accelerator="gpu", pooling="cls"), args={},
                   weights_bytes=90_000_000, dtype="float16")
    assert fp16["DTYPE"] == "float16"


def test_tei_sizes_keep_a_full_batch_and_the_queue_inside_the_reply_cap():
    """(MAX_CLIENT_BATCH_SIZE, MAX_CONCURRENT_REQUESTS) from Task 13's measured rate: a bigger model gets a smaller
    batch and queue; the batch is at most TEI's 32, the queue at least one batch (TEI takes a permit per input) and
    at most TEI's 512, and neither holds more than about QUEUE_S of maximum-length work."""
    small, big, huge = (tei_sizes(b, "cpu") for b in (90_000_000, 1_300_000_000, 10**12))
    assert small[0] == int(TEI_DEFAULTS["MAX_CLIENT_BATCH_SIZE"]) == 32 and 32 <= small[1] <= 512
    assert big[0] <= small[0] and big[0] <= big[1] < small[1]
    assert huge == (1, 1)
    rate = REF_IPS["cpu"] * REF_BYTES / 1_300_000_000
    assert big[1] / rate <= QUEUE_S + 1


def test_forbidden_names_every_security_setting():
    bad = {"VLLM_SERVER_DEV_MODE": "1", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1", "VLLM_TORCH_PROFILER_DIR": "/t",
           "SM_VLLM_TRUST_REMOTE_CODE": "true", "SM_VLLM_API_KEY": "x", "SM_VLLM_ALLOWED_MEDIA_DOMAINS": "[]",
           "SM_VLLM_ALLOWED_LOCAL_MEDIA_PATH": "/", "SM_VLLM_MIDDLEWARE": "x", "SM_VLLM_PORT": "1", "SM_VLLM_HOST": "x",
           "SM_VLLM_ENABLE_LORA": "true", "API_KEY": "x", "HF_TOKEN": "x"}
    assert forbidden(bad) == sorted(bad)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_engine_env.py -v`
Expected: `ModuleNotFoundError: No module named 'gpubox.targets.sagemaker.engine_env'`.

- [ ] **Step 3: Create `src/gpubox/targets/sagemaker/engine_env.py`**

```python
"""The environment of the engine containers (deployment spec 2.3; performance study 4.1-4.2). AWS's vLLM image turns
each SM_VLLM_<NAME> into --<name> ("true" a bare flag, "false" no flag, a JSON array one token per item); TEI reads
its own variables, and binds /invocations to one route at startup (TASK, POOLING and the model type decide which).
The weights are the Model's primary data source, at /opt/ml/model. Never a security setting: render.lint refuses
FORBIDDEN_ENV on every container (Global Constraints). Every name written here is in ENGINE_ENV_NAMES, which
render.lint's secret-name check exempts (MAX_BATCH_TOKENS holds "TOKEN" and is no secret)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from gpubox import engines
from gpubox.contracts.engine_args import TEI, VLLM
from gpubox.contracts.sizing import UTILIZATION

if TYPE_CHECKING:
    from gpubox.contracts.select import Selection
    from gpubox.contracts.sizing import Sizing

WEIGHTS_DIR = "/opt/ml/model"
OFFLINE = {"HF_HUB_OFFLINE": "1"}  # isolated: nothing to fetch, and nothing tried
VLLM_QUIET = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
PERFORMANCE_MODE = {"latency": "interactivity", "throughput": "throughput"}  # balanced, cost: vLLM's default
TEI_DEFAULTS = {
    "MAX_BATCH_TOKENS": "16384",
    "MAX_CLIENT_BATCH_SIZE": "32",
    "AUTO_TRUNCATE": "true",
}
CPU_THREADS = "2"  # the IC's 2-core CPU reservation (render.CPU_IC); the image bakes in 8
# TEI's queue: at most about QUEUE_S of work waits, so an overloaded copy answers 429 early instead of past 60 s.
# TEI takes one permit per input, not per request (router/src/http/server.rs: every text of a batch, every pair of
# a rerank), so MAX_CONCURRENT_REQUESTS counts inputs, and it is never below one full client batch (else a 32-text
# batch would always get 429). REF_IPS: inputs per second at the model's maximum length (the worst case, so the cap
# holds for any input) for a model of REF_BYTES, measured by Task 13 (T1 for CPU on 2 cores, T2 for GPU); the
# estimate scales inversely with the weights. tests/unit/test_engine_env.py pins them to Task 13's evidence.
QUEUE_S = 50
REF_BYTES = 133_000_000  # the CPU fixture Task 13 measures (bge-small's staged files)
REF_IPS = {"cpu": 8.0, "gpu": 400.0}  # placeholders until Task 13 measures them (labelled estimate in plan)
TEI_QUEUE_MIN, TEI_QUEUE_MAX = int(TEI_DEFAULTS["MAX_CLIENT_BATCH_SIZE"]), 512  # TEI's own defaults: 32 and 512
FORBIDDEN_ENV = re.compile(
    r"^(?:VLLM_SERVER_DEV_MODE|VLLM_ALLOW_RUNTIME_LORA_UPDATING|VLLM_\w*PROFILE\w*|API_KEY|HF_TOKEN"
    r"|HUGGING_FACE_HUB_TOKEN|TRUST_REMOTE_CODE|SM_VLLM_(?:TRUST_REMOTE_CODE|ALLOWED_LOCAL_MEDIA_PATH"
    r"|ALLOWED_MEDIA_DOMAINS|API_KEY|MIDDLEWARE|PORT|HOST|ENABLE_LORA|PROFILER_CONFIG|ALLOW_RUNTIME_LORA_UPDATING"
    r"|ENABLE_FAULT_TOLERANCE))$"
)
ENGINE_ENV_NAMES = frozenset(
    {
        "SM_VLLM_MODEL", "SM_VLLM_SERVED_MODEL_NAME", "SM_VLLM_MAX_MODEL_LEN", "SM_VLLM_GPU_MEMORY_UTILIZATION",
        "SM_VLLM_RUNNER", "SM_VLLM_PERFORMANCE_MODE", "SM_VLLM_DTYPE", "SM_VLLM_OVERRIDE_GENERATION_CONFIG",
        *VLLM_QUIET, *OFFLINE, "HF_MODEL_ID", *TEI_DEFAULTS, "MAX_CONCURRENT_REQUESTS", "RAYON_NUM_THREADS",
        "POOLING", "TASK", "DTYPE",
        *(f"SM_VLLM_{k.upper()}" for k in VLLM), *(k.upper() for k in TEI),
    }
)


def tei_sizes(weights_bytes: int, accelerator: str) -> tuple[int, int]:
    """(MAX_CLIENT_BATCH_SIZE, MAX_CONCURRENT_REQUESTS): one full batch of maximum-length inputs, and the whole
    queue, each about QUEUE_S of work at the estimated rate, so a request TEI accepts ends inside the 60 s reply cap
    and the rest get TEI's 429 at once (a big encoder on 2 cores gets a batch under 32: 32 long texts would take
    longer than 60 s there)."""
    work = int(REF_IPS[accelerator] * REF_BYTES / max(weights_bytes, 1) * QUEUE_S)
    batch = max(1, min(TEI_QUEUE_MIN, work))
    return batch, max(batch, min(TEI_QUEUE_MAX, work))


def vllm_env(
    sel: Selection, sizing: Sizing, *, deployment: str, model: str, goal: str, args: dict[str, str], dtype: str,
    max_new_tokens: int,
) -> dict:
    """`dtype`: the SM_VLLM_DTYPE to set ("" for none: vLLM's auto keeps a 16-bit checkpoint's dtype; "float32" for
    a float32 checkpoint, which auto would halve). `max_new_tokens`: the default output cap (sizing.non_stream_tokens),
    merged under any override_generation_config the user set (the user's keys win)."""
    caps = engines.vllm()
    env = {
        "SM_VLLM_MODEL": WEIGHTS_DIR,
        "SM_VLLM_SERVED_MODEL_NAME": json.dumps([deployment, model]),  # both names work as `model` (spike V)
        "SM_VLLM_MAX_MODEL_LEN": str(sizing.max_model_len),
        "SM_VLLM_GPU_MEMORY_UTILIZATION": f"{UTILIZATION:.2f}",
        **VLLM_QUIET,
        **OFFLINE,
    }
    if caps.telemetry_opt_out:
        env[caps.telemetry_opt_out] = "true"
    if sel.runner:
        env["SM_VLLM_RUNNER"] = sel.runner
    if dtype and "dtype" not in args:
        env["SM_VLLM_DTYPE"] = dtype
    mode = PERFORMANCE_MODE.get(goal)
    if mode and "performance-mode" in caps.flags:
        env["SM_VLLM_PERFORMANCE_MODE"] = mode
    for key, value in args.items():
        if key not in {"max_model_len", "override_generation_config"}:  # sized by plan; merged below
            env[f"SM_VLLM_{key.upper()}"] = value
    if not sel.runner:  # a generating model: the default output cap keeps a non-streaming reply inside 60 s
        own = json.loads(args.get("override_generation_config", "{}"))
        env["SM_VLLM_OVERRIDE_GENERATION_CONFIG"] = json.dumps({"max_new_tokens": max_new_tokens, **own},
                                                               separators=(",", ":"), sort_keys=True)
    return env


def tei_env(sel: Selection, *, args: dict[str, str], weights_bytes: int, dtype: str) -> dict:
    """`dtype`: the checkpoint's. On CUDA, TEI defaults to float16: a float16 checkpoint keeps it, any other runs at
    float32, so no output changes without the user's opt-in (product-decisions, quality-changing knobs)."""
    batch, queue = tei_sizes(weights_bytes, sel.accelerator)
    env = {"HF_MODEL_ID": WEIGHTS_DIR, **OFFLINE, **TEI_DEFAULTS, "MAX_CLIENT_BATCH_SIZE": str(batch),
           "MAX_CONCURRENT_REQUESTS": str(queue)}
    if sel.accelerator == "cpu":
        env["RAYON_NUM_THREADS"] = CPU_THREADS
    else:
        env["DTYPE"] = "float16" if dtype == "float16" else "float32"
    if sel.pooling:
        env["POOLING"] = sel.pooling
    if sel.task == "sentence-similarity":
        env["TASK"] = "sentence-similarity"  # TEI binds /invocations to /similarity (router/src/http/server.rs)
    for key, value in args.items():
        env[key.upper()] = value
    return env


def forbidden(env: dict) -> list[str]:
    return sorted(k for k in env if FORBIDDEN_ENV.match(k))
```

`vllm_env` writes `json.dumps(..., separators=(",", ":"))` for the override, so the env value is the compact JSON the image passes as one token. The test above reads it back with `json.loads`.

- [ ] **Step 4: Write the failing render test `tests/unit/test_render_engines.py`**

```python
"""Engine containers in the render (Task 10): env-only, weights at /opt/ml/model, isolated, cached, linted. Pure."""

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import images
from gpubox.targets.sagemaker.render import deploy_requests, lint, validate
from tests.unit.test_sagemaker_render import inputs

VLLM_ENV = {"SM_VLLM_MODEL": "/opt/ml/model", "SM_VLLM_MAX_MODEL_LEN": "8192"}


def engine_inputs(family: str, instance: str = "ml.g6.xlarge", **kw):
    """`kw` overrides any default (env, isolated, engine), so a test can change one of them."""
    fields = {"instance_type": instance, "engine": images.for_instance(instance, family), "bundle_sha256": None,
              "bundle_files": (), "env": dict(VLLM_ENV if family == "vllm" else {"HF_MODEL_ID": "/opt/ml/model"}),
              "isolated": True}
    return inputs(**{**fields, **kw})


def get(reqs, kind):
    return next(r["request"] for r in reqs if r["kind"] == kind)


@pytest.mark.parametrize(("family", "instance"), [("vllm", "ml.g6.xlarge"), ("tei", "ml.c6i.xlarge")])
def test_an_engine_container_is_env_only_isolated_and_cached(family, instance):
    reqs = deploy_requests(engine_inputs(family, instance))
    validate(reqs)
    lint(reqs)
    assert [r["kind"] for r in reqs][:2] == ["weights", "model"]  # no bundle
    model, config = get(reqs, "model"), get(reqs, "endpoint-config")
    c = model["PrimaryContainer"]
    assert c["ModelDataSource"]["S3DataSource"]["S3DataType"] == "S3Prefix"
    assert c["ModelDataSource"]["S3DataSource"]["CompressionType"] == "None"
    assert c["ModelDataSource"]["S3DataSource"]["S3Uri"].endswith("/")
    assert "AdditionalModelDataSources" not in c and c["Image"] == images.for_instance(instance, family).uri
    assert model["EnableNetworkIsolation"] is True and config["EnableNetworkIsolation"] is True
    assert get(reqs, "inference-component")["Specification"]["DataCacheConfig"] == {"EnableCaching": True}


def test_lint_refuses_a_security_setting_an_open_engine_and_an_old_vllm():
    vllm = images.engine("vllm")
    reqs = deploy_requests(engine_inputs("vllm", env={**VLLM_ENV, "SM_VLLM_TRUST_REMOTE_CODE": "true"}))
    with pytest.raises(GpuboxError, match="SM_VLLM_TRUST_REMOTE_CODE"):
        lint(reqs, engine=vllm)
    with pytest.raises(GpuboxError, match="isolation"):
        lint(deploy_requests(engine_inputs("vllm", isolated=False)), engine=vllm)
    old = images.Engine(**{**vllm.__dict__, "version": "0.11.0"})
    with pytest.raises(GpuboxError, match="0.14.1"):
        lint(deploy_requests(engine_inputs("vllm", engine=old)), engine=old)


def test_a_ray_app_is_unchanged_and_isolates_only_when_asked():
    reqs = deploy_requests(inputs())
    assert "EnableNetworkIsolation" not in get(reqs, "model")
    iso = deploy_requests(inputs(isolated=True))
    assert get(iso, "model")["EnableNetworkIsolation"] is True and get(iso, "endpoint-config")["EnableNetworkIsolation"]


def test_lint_passes_the_env_gpubox_itself_writes():
    """MAX_BATCH_TOKENS and SM_VLLM_MAX_NUM_BATCHED_TOKENS hold "TOKEN": the secret-name check exempts every name
    engine_env writes (ENGINE_ENV_NAMES) and nothing else."""
    from gpubox.contracts.select import Selection
    from gpubox.contracts.sizing import Sizing
    from gpubox.targets.sagemaker.engine_env import tei_env, vllm_env

    tei = tei_env(Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls"), args={"max_batch_tokens": "8192"},
                  weights_bytes=133_000_000, dtype="float32")
    lint(deploy_requests(engine_inputs("tei", "ml.c6i.xlarge", env=tei)), engine=images.engine("tei-cpu"))
    vllm = vllm_env(Selection("chat", "vllm", "gpu", "r", "t"), Sizing(8192, 40960, 1, 1, 1.0, 1), deployment="d",
                    model="m", goal="throughput", args={"max_num_batched_tokens": "8192"}, dtype="", max_new_tokens=900)
    lint(deploy_requests(engine_inputs("vllm", env=vllm)), engine=images.engine("vllm"))
    with pytest.raises(GpuboxError, match="looks like a secret"):
        lint(deploy_requests(engine_inputs("tei", "ml.c6i.xlarge", env={**tei, "MY_API_TOKEN": "x"})))


def test_engine_ics_get_their_own_reservation_startup_and_target():
    from gpubox.targets.sagemaker.render import STARTUP_BY_ENGINE

    ic = deploy_requests(engine_inputs("vllm", ic={"NumberOfCpuCoresRequired": 3, "MinMemoryRequiredInMb": 512,
                                                    "NumberOfAcceleratorDevicesRequired": 1},
                                       startup_s=STARTUP_BY_ENGINE["vllm"], target=8.0))
    spec = get(ic, "inference-component")["Specification"]
    assert spec["ComputeResourceRequirements"]["NumberOfCpuCoresRequired"] == 3
    assert spec["StartupParameters"]["ContainerStartupHealthCheckTimeoutInSeconds"] == STARTUP_BY_ENGINE["vllm"]
    policy = get(ic, "scaling-policy")
    assert policy["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == 8.0
    ray = get(deploy_requests(inputs()), "scaling-policy")
    assert ray["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == 5.0  # today's Ray render unchanged
```

`inputs(**kw)` in `tests/unit/test_sagemaker_render.py` takes the new fields as keywords. `engine_inputs` merges its defaults with `kw`, so `env=`, `isolated=` and `engine=` override a default instead of arriving twice. The startup-parameter and policy key names in the last test are render.py's own. Use the names it already writes. `lint` takes the plan's `Engine` (`lint(reqs, engine=...)`, which `plan_deploy` passes). The request carries no gpubox-only field that names the engine's version. So `lint` checks the version floor and the isolation rule against the engine plan chose.

- [ ] **Step 5: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_render_engines.py -v`
Expected: `TypeError: Inputs.__init__() got an unexpected keyword argument 'env'`.

- [ ] **Step 6: Change `src/gpubox/targets/sagemaker/render.py`.** Add to `Inputs`, after `bundle_files`:

```python
    env: dict = field(default_factory=dict)  # an engine container's env (engine_env); Ray's comes from _container
    isolated: bool = False  # EnableNetworkIsolation on the Model and the endpoint config: no egress
```

Add the constant `ENGINE_FAMILIES = ("tei", "vllm")` after `RAY_ENGINES`, and at the end of `_container`, before the `raise ValueError`:

```python
    if inp.engine.family in ENGINE_FAMILIES:
        # The weights are the primary data source: SageMaker puts an uncompressed S3Prefix at /opt/ml/model (M0 (g),
        # (j)), where SM_VLLM_MODEL and HF_MODEL_ID point. No bundle, no AdditionalModelDataSources: data cache allowed.
        return {
            "Image": inp.engine.uri,
            "Environment": dict(inp.env),
            "ModelDataSource": {"S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}},
        }
```

Add the per-engine IC fields to `Inputs` too:

```python
    ic: dict | None = None  # ComputeResourceRequirements; None keeps CPU_IC / GPU_IC (the Ray render, unchanged)
    startup_s: int = STARTUP_S  # ModelDataDownloadTimeout and ContainerStartupHealthCheckTimeout
    target: float = 5.0  # the target-tracking TargetValue: in-flight requests per copy (perf study 2.4)
```

Add `STARTUP_BY_ENGINE = {"vllm": 1200, "tei": 600, "ray": STARTUP_S}` as well. Those are an opinion, about three times M0's measured IC starts: vLLM 381-397 s, TEI's 41 s copy start. A Ray app's own load can take longer. Add `VLLM_GPU_IC = {**GPU_IC, "NumberOfCpuCoresRequired": <3 if spike V's a2 placed and helped, else 1>}`, from `docs/spikes/te/v.json`. `tests/unit/test_render_engines.py` pins the value to the evidence the way Task 14 pins `RAY_SCALE_OUT_ERRORS`. Use them where the render writes the IC's `ComputeResourceRequirements`, its two startup timeouts and the scaling policy's `TargetValue`. In `deploy_requests`, after it builds `model` and before it names it, add `**({"EnableNetworkIsolation": True} if inp.isolated else {})` to the Model body. Add the same to the endpoint config body, so both hashes include it:

```python
    iso = {"EnableNetworkIsolation": True} if inp.isolated else {}
    model = {"ExecutionRoleArn": inp.runtime_role_arn, "PrimaryContainer": _container(inp), **iso, "Tags": tags}
    ...
    config = {"ExecutionRoleArn": inp.runtime_role_arn, "ProductionVariants": [variant], **iso, "Tags": tags}
```

In `lint`'s existing environment loop, skip the name check for names gpubox writes: `if (k not in ENGINE_ENV_NAMES and SECRET_ENV.search(k)) or SECRET_VALUE.search(v):` (the value check stays for every name), with `from gpubox.targets.sagemaker.engine_env import ENGINE_ENV_NAMES`. Change `lint(reqs)` to `lint(reqs, engine: Engine | None = None)` and add at its end:

```python
    from gpubox.targets.sagemaker.engine_env import forbidden
    from gpubox.targets.sagemaker.images import VLLM_FLOOR, version_tuple

    for r in reqs:
        if r["api"] != "sagemaker:CreateModel":
            continue
        req = r["request"]
        bad_env = forbidden(req["PrimaryContainer"].get("Environment", {}))
        if bad_env:
            raise bad(f"{r['name']} sets {', '.join(bad_env)}, a security setting gpubox never renders")
        if engine is not None and engine.family in ENGINE_FAMILIES and not req.get("EnableNetworkIsolation"):
            raise bad(f"{r['name']} runs {engine.family} without network isolation; engine deployments are isolated")
        if engine is not None and engine.family == "vllm" and version_tuple(engine.version) < VLLM_FLOOR:
            floor = ".".join(map(str, VLLM_FLOOR))
            raise bad(f"vLLM {engine.version} is below gpubox's floor {floor} (CVE-2026-24779)")
```

(`lint(reqs)` without an engine, as `stop`, `start` and the Ray tests call it, checks the env only.)

- [ ] **Step 7: Run the render tests**

Run: `uv run --group dev pytest tests/unit/test_render_engines.py tests/unit/test_sagemaker_render.py -v`
Expected: all pass (the Ray render is byte-for-byte unchanged: no `EnableNetworkIsolation` key when `isolated` is false, so Ray Model names and hashes don't change).

- [ ] **Step 8: Write the failing plan-lines test `tests/unit/test_plan_engine_lines.py`**: the engine lines plan and consent print, the contract diff, and the smoke route check (Review Focus 5):

```python
"""What plan and consent say about the engine (Task 10), and the contract change after a deploy (Review Focus 5)."""

from gpubox.consent import engine_lines, summary
from gpubox.contracts import catalog
from gpubox.targets.sagemaker.target import contract_warning
from tests.helpers import DEP, deployed

CAT = catalog.load()
DOC = {
    "command": "deploy", "deployment": DEP, "account": "123456789012", "region": "us-east-1",
    "instance_type": "ml.g6.xlarge", "price_per_hour": {"usd": 1.1267, "source": "s", "as_of": "d"},
    "idle_tail": "unknown", "resources": [], "plan_hash": "0" * 64, "warnings": [],
    "selection": {"task": "chat", "task_reason": "the Hub tag text-generation, with a chat template",
                  "engine_reason": "vLLM 0.30.0 on GPU: chat; goal balanced", "goal": "balanced", "pooling": "",
                  "prompts": [], "notes": []},
    "engine": {"family": "vllm", "version": "0.30.0", "image_tag": "server-sagemaker-cuda-v2.6", "accelerator": "gpu",
               "network": "isolated", "engine_args": {"max_num_seqs": "64"}, "max_model_len": 8192,
               "kv": "estimated", "kv_tokens": 162000, "concurrency": 19.8, "max_new_tokens": 1569,
               "availability": {"copies": 1, "instances": 1, "scale_to_zero": True, "cold_start_min": 15,
                                "update_down_min": 7}},
    "contract": CAT.contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m")).to_dict(),
}
TEI_DOC = {
    **DOC, "instance_type": "ml.c6i.xlarge",
    "selection": {**DOC["selection"], "task": "embeddings", "task_reason": "the Hub tag feature-extraction",
                  "engine_reason": "TEI 1.9.4 on CPU: embeddings; goal balanced", "pooling": "cls"},
    "engine": {"family": "tei", "version": "1.9.4", "image_tag": "2.0.1-tei1.9.4-cpu-py310-ubuntu24.04",
               "accelerator": "cpu", "network": "isolated", "engine_args": {}, "tei_batch": 32, "tei_in_flight": 400,
               "availability": {"copies": 1, "instances": 1, "scale_to_zero": True, "cold_start_min": 7,
                                "update_down_min": 2}},
    "contract": CAT.contract("embeddings", "tei", deployment=DEP).to_dict(),
}


def test_plan_and_consent_name_the_task_engine_routes_network_and_sizing():
    lines = engine_lines(DOC)
    assert lines[0] == "task:     chat (the Hub tag text-generation, with a chat template)"
    assert lines[1].startswith("engine:   vllm 0.30.0 on GPU, network isolated (no egress)")
    assert "routes:   /v1/chat/completions, /v1/completions" in lines
    assert any(x.startswith("vLLM:     max_model_len 8192, KV about 162000 tokens, 19.8 full sequences") for x in lines)
    assert any("replies without max_tokens stop at about 1569 tokens" in x for x in lines)
    assert "engine args: max_num_seqs=64" in lines
    assert "scale:    one copy on one instance, scales to zero when idle: not highly available; a cold start takes " \
           "about 15 min; an update takes it down for about 7 min and doesn't roll back" in lines
    text = summary(DOC)
    assert all(f"  {x}" in text for x in lines)


def test_a_tei_contract_says_it_takes_no_route_and_isnt_openai():
    doc = {**DOC, "engine": {**DOC["engine"], "family": "tei", "version": "1.9.4", "accelerator": "cpu",
                             "engine_args": {}}, "contract": CAT.contract("embeddings", "tei", deployment=DEP).to_dict()}
    assert ("routes:   /embed (TEI-native: one route, no route=; not OpenAI-compatible: engine = \"vllm\" serves "
            "/v1/embeddings on a GPU)") in engine_lines(doc)


def test_an_accepted_quality_risk_is_a_line_of_its_own():
    lines = engine_lines({**DOC, "quality_risk": ["kv_cache_dtype=fp8"]})
    assert "quality:  accepted unevaluated: kv_cache_dtype=fp8 (it changes outputs; the eval gate comes with M1b)" \
        in lines


def test_gpubox_plan_prints_the_same_lines(gpubox_home):
    from gpubox.cli import _plan_text

    text = _plan_text(DOC)
    assert all(x in text for x in engine_lines(DOC))


def test_plan_shows_a_contract_change(gpubox_home):
    from gpubox import state

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    deployed(DEP, contract=CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,)).to_dict())
    w = contract_warning(DEP, CAT.contract("embeddings", "tei", deployment=DEP))
    assert w["code"] == "contract-change"
    assert "vllm to tei" in w["message"] and "routes lost: /v1/embeddings" in w["message"] and "/embed" in w["message"]
    assert contract_warning(DEP, CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,))) is None
    assert contract_warning("never-deployed-0a1b2c", CAT.contract("chat", "vllm", deployment=DEP)) is None
```

- [ ] **Step 9: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_plan_engine_lines.py -v`
Expected: `ImportError: cannot import name 'engine_lines'`.

- [ ] **Step 10: Add `engine_lines` to `src/gpubox/consent.py`** and call it from `summary` right after the instance line:

```python
def engine_lines(doc: dict) -> list[str]:
    """The task, engine, network, routes, vLLM sizing and [engine_args] lines of a deploy plan (Task 10), as plan,
    the TTY consent card and the consent page print them (consent.html's engineLines makes the same lines)."""
    sel, eng, contract = doc.get("selection"), doc.get("engine"), doc.get("contract")
    out = []
    if sel:
        out.append(f"task:     {sel['task']} ({sel['task_reason']})")
    if eng:
        network = "isolated (no egress)" if eng["network"] == "isolated" else "open"
        why = f"; {sel['engine_reason']}" if sel else ""
        out.append(f"engine:   {eng['family']} {eng['version']} on {eng['accelerator'].upper()}, network {network}{why}")
    if contract:
        paths = ", ".join(r["path"] for r in contract["routes"])
        alt = ': engine = "vllm" serves /v1/embeddings on a GPU' if contract["task"] == "embeddings" else ""
        tei = f" (TEI-native: one route, no route=; not OpenAI-compatible{alt})"
        out.append(f"routes:   {paths}" + (tei if contract["engine"] == "tei" else ""))
    if eng and eng.get("max_model_len"):
        kv = (f"KV about {eng['kv_tokens']} tokens, {eng['concurrency']} full sequences at once"
              if eng.get("kv") == "estimated" else "KV unknown until the first start")
        cap = (f"; replies without max_tokens stop at about {eng['max_new_tokens']} tokens (60 s without streaming)"
               if eng.get("max_new_tokens") else "")
        out.append(f"vLLM:     max_model_len {eng['max_model_len']}, {kv}{cap}")
    if eng and eng.get("tei_batch"):
        out.append(f"TEI:      at most {eng['tei_batch']} inputs per request and {eng['tei_in_flight']} in flight, "
                   "about 50 s of work (estimated from the model's size); past them TEI answers 422 or 429")
    if eng and eng.get("engine_args"):
        out.append("engine args: " + ", ".join(f"{k}={v}" for k, v in sorted(eng["engine_args"].items())))
    if doc.get("quality_risk"):
        out.append(f"quality:  accepted unevaluated: {', '.join(doc['quality_risk'])} (it changes outputs; the eval "
                   "gate comes with M1b)")
    if sel and sel.get("prompts"):
        out.append("prompts:  " + ", ".join(sel["prompts"]) + ' (send "prompt_name" per request)')
    a = (eng or {}).get("availability")
    if a:
        out.append(f"scale:    one copy on one instance, scales to zero when idle: not highly available; a cold start "
                   f"takes about {a['cold_start_min']} min; an update takes it down for about {a['update_down_min']} "
                   "min and doesn't roll back")
    return out
```

In `summary`, after `f"  instance: ..."`, add `lines += [f"  {x}" for x in engine_lines(doc)]`. `gpubox plan`'s own text doesn't go through `summary`. In `src/gpubox/cli.py`, factor what `_print_plan` writes into `_plan_text(doc) -> str`, with the same lines, so its existing tests keep passing. Add the engine lines after the instance line there too, `*(f"  {x}" for x in consent.engine_lines(doc))`.

- [ ] **Step 11: The same lines on the consent page.** In `src/gpubox/ui/static/consent.html`, inside the pure block (before `// pure:end`), add:

```javascript
// The engine lines of a deploy plan, as consent.engine_lines prints them (Task 10).
function engineLines(p) {
  const sel = p.selection, eng = p.engine, c = p.contract, out = [];
  if (sel) out.push(`task:     ${sel.task} (${sel.task_reason})`);
  if (eng) {
    const net = eng.network === "isolated" ? "isolated (no egress)" : "open";
    out.push(`engine:   ${eng.family} ${eng.version} on ${eng.accelerator.toUpperCase()}, network ${net}` +
             (sel ? `; ${sel.engine_reason}` : ""));
  }
  if (c) {
    const alt = c.task === "embeddings" ? ': engine = "vllm" serves /v1/embeddings on a GPU' : "";
    out.push(`routes:   ${c.routes.map(r => r.path).join(", ")}` +
             (c.engine === "tei" ? ` (TEI-native: one route, no route=; not OpenAI-compatible${alt})` : ""));
  }
  if (eng && eng.max_model_len) {
    const kv = eng.kv === "estimated" ? `KV about ${eng.kv_tokens} tokens, ${eng.concurrency} full sequences at once`
                                      : "KV unknown until the first start";
    const cap = eng.max_new_tokens
      ? `; replies without max_tokens stop at about ${eng.max_new_tokens} tokens (60 s without streaming)` : "";
    out.push(`vLLM:     max_model_len ${eng.max_model_len}, ${kv}${cap}`);
  }
  if (eng && eng.tei_batch) {
    out.push(`TEI:      at most ${eng.tei_batch} inputs per request and ${eng.tei_in_flight} in flight, ` +
             "about 50 s of work (estimated from the model's size); past them TEI answers 422 or 429");
  }
  if (eng && eng.engine_args && Object.keys(eng.engine_args).length) {
    out.push("engine args: " + Object.keys(eng.engine_args).sort().map(k => `${k}=${eng.engine_args[k]}`).join(", "));
  }
  if (p.quality_risk && p.quality_risk.length) {
    out.push(`quality:  accepted unevaluated: ${p.quality_risk.join(", ")} (it changes outputs; the eval gate comes with M1b)`);
  }
  if (sel && sel.prompts && sel.prompts.length) out.push(`prompts:  ${sel.prompts.join(", ")} (send "prompt_name" per request)`);
  const a = eng && eng.availability;
  if (a) {
    out.push(`scale:    one copy on one instance, scales to zero when idle: not highly available; a cold start takes ` +
             `about ${a.cold_start_min} min; an update takes it down for about ${a.update_down_min} min and doesn't roll back`);
  }
  return out;
}
```

and make `notes(p)` start with `const out = [...engineLines(p), ...(p.warnings || []).map(...)]`. In `src/gpubox/plan.py`, add `"engine"`, `"selection"`, `"contract"` and `"quality_risk"` to `BROWSER_FIELDS`, and in `browser_view` drop the engine's env (the consent page shows no names): `if "engine" in out: out["engine"] = {k: v for k, v in out["engine"].items() if k != "env"}`. Then add to `tests/integration/local/test_ui_pages_js.py`:

```python
def test_the_consent_page_prints_the_engine_lines_plan_prints():
    from gpubox.consent import engine_lines
    from tests.unit.test_plan_engine_lines import DOC, TEI_DOC

    for doc in (DOC, TEI_DOC):
        got = _run("consent.html", f"console.log(JSON.stringify(engineLines({json.dumps(doc)})));")
        assert got == engine_lines(doc)
```

- [ ] **Step 12: Carry the engine and selection in plans.** In `src/gpubox/targets/base.py` `TargetPlan` add:

```python
    engine: dict | None = None  # family, version, image_tag, accelerator, network, engine_args, vLLM sizing
    selection: dict | None = None  # task, task_reason, engine_reason, goal, pooling, prompts, notes
```

In `src/gpubox/plan.py` `build_plan`, replace `**({"task": app.task} if app.task else {}),` with:

```python
        **({"task": tp.selection["task"]} if tp.selection else ({"task": app.task} if app.task else {})),
```

and after the `contract` line add `**({"engine": dict(tp.engine)} if tp.engine else {}), **({"selection": dict(tp.selection)} if tp.selection else {}), **({"quality_risk": list(tp.quality_risk)} if tp.quality_risk else {}),` (with `quality_risk: tuple[str, ...] = ()` on `TargetPlan`). Neither `engine` nor `selection` goes in `HASHED`: the image, env and isolation are in `requests`, the routes in `contract`, both hashed. `quality_risk` does go in `HASHED`: it is what the human accepts. In `src/gpubox/events.py` `PLAN_DOC_SCHEMA["properties"]` add `"engine": {"type": "object", "required": ["family", "version", "accelerator", "network"]}` and `"selection": {"type": "object", "required": ["task", "task_reason", "engine_reason", "goal"]}`.

- [ ] **Step 13: Wire the selection into `plan_deploy`** in `src/gpubox/targets/sagemaker/target.py`. Add the imports `from gpubox.contracts import catalog, engine_args, select as selecting, sizing`, `from gpubox.serve_runtime.contract import Contract` and `from gpubox.targets.sagemaker import engine_env`. Delete `task_warnings` (and its cases in `tests/unit/test_sagemaker_target_paths.py`: the `generic-app-on-gpu` warning now comes from `select`, the `engine-pending` one is gone). Add these helpers above `plan_deploy` (each pure, so `tests/unit/test_plan_engine_lines.py` tests it):

```python
CORES_FOR_VLLM = 3  # vLLM 0.30: 2 + 1 physical cores for one GPU (API server, engine core, worker) (perf study 3.2)
# Off-list types plan may show as "recommended, not enabled" (perf study 7, product-decisions "Off-list instance
# types"): never deployed; adding one is the human's decision (D4). The quota code is read read-only from Service
# Quotas when this is written ("<type> for endpoint usage") and recorded here, never guessed.
RECOMMENDED_OFF_LIST = {"vllm": {"type": "ml.g6.2xlarge", "usd_per_hour": 1.222, "quota_code": "<from Service Quotas>",
                                 "why": "the same L4 with 4 physical cores, which vLLM wants for one GPU"}}
# Measured vLLM throughput penalty on g6.xlarge (aggregate tokens/s at concurrency 8, Task 12's T2, against spike V's
# a2 with 3 cores where it placed); "" until measured.
VLLM_CORES_PENALTY = ""
# Minutes, measured: a cold start (an alarm wake from 0 instances: M0 (b) CPU 6.1-7 min, M0 (j) GPU 14.7 min) and an
# update's downtime (one IC start: M0 (a) Ray CPU 199 s, M0 (j) vLLM 381-397 s, M0 (g) TEI 41 s copy start; Task 12
# records the measured downtime of a model swap and replaces the vLLM figure).
COLD_START_MIN = {"cpu": 7, "gpu": 15}
UPDATE_DOWN_MIN = {"vllm": 7, "tei": 2, "ray": 4}
EMBED_BYTES_PER_VALUE = 20  # float JSON, worst case (study 4.6: 12-20 B per value)
TEI_TARGET = 12.0  # perf study 2.4 (Baseten's starting point for TEI)


def isolated_for(sel: selecting.Selection, where: Path) -> bool:
    """No egress for every engine deployment and every Ray catalog app; an app that installs packages at start
    (app/code/requirements.txt) or runs its own code (custom) keeps the network (deployment spec 9.1)."""
    if sel.engine != "ray":
        return True
    return sel.task != "custom" and not (where / "app" / "code" / "requirements.txt").exists()


def contract_warning(dep: str, new: Contract) -> dict | None:
    """A change of engine or routes against what is deployed (Review Focus 5): clients of a lost route break."""
    old = deployed_facts(dep).get("contract")
    if not old:
        return None
    before = Contract.from_dict(old)
    lost = [p for p in before.paths() if p not in new.paths()]
    added = [p for p in new.paths() if p not in before.paths()]
    if before.engine == new.engine and not lost and not added:
        return None
    parts = [f"engine {before.engine} to {new.engine}"] if before.engine != new.engine else []
    parts += [f"routes lost: {', '.join(lost)}"] if lost else []
    parts += [f"routes added: {', '.join(added)}"] if added else []
    return {"code": "contract-change", "message": "the API changes for clients of this deployment: " + "; ".join(parts)}


def update_warning(dep: str, family: str) -> dict | None:
    """A redeploy over a live deployment recreates its IC: down for one IC start, and a failed start doesn't roll
    back (one instance, quota 1 on g6: decision D3)."""
    if not deployed_facts(dep):
        return None
    return {"code": "update-downtime", "message": f"this update recreates the inference component: the deployment is "
            f"down for about {UPDATE_DOWN_MIN[family]} min while the new one starts, and if it fails to start nothing "
            "serves until you fix it and deploy again (no rollback)"}


def availability(family: str, accelerator: str) -> dict:
    return {"copies": 1, "instances": 1, "scale_to_zero": True, "cold_start_min": COLD_START_MIN[accelerator],
            "update_down_min": UPDATE_DOWN_MIN[family]}


def embedding_limits(contract: Contract, files) -> dict[str, dict]:
    """vLLM's /v1/embeddings batch limit from the model's dimension, so the float worst case stays under the 6 MiB
    reply cap (study 4.6): 256 inputs is about 21 MB of JSON at 4096 dimensions."""
    route = contract.route("/v1/embeddings")
    dim = sizing.text_config(files.config).get("hidden_size")
    if route is None or not isinstance(dim, int) or dim <= 0:
        return {}
    fits = int(MAX_BODY // (dim * EMBED_BYTES_PER_VALUE + 64))
    return {route.path: {"max_client_batch_size": max(1, min(route.limits.get("max_client_batch_size", 256), fits))}}


def smoke_checks(contract: Contract, smoke: dict, example: bytes) -> list[dict]:
    """The smoke request against the contract plan shows, before any AWS call: its route is one of the contract's (or
    absent on TEI), vLLM gets an explicit route= (its body-shape dispatch is no contract), and the example carries the
    keys the route's shape needs (Catalog.required). Returns warnings; raises smoke-route or smoke-shape."""
    out, raw = [], routes.route_of(smoke.get("custom_attributes"))
    if contract.engine == "tei":
        if raw:
            out.append({"code": "smoke-route", "message": f"TEI takes no route=: the smoke request's route={raw} is "
                        "ignored; remove custom_attributes from [invoke]"})
        spec = contract.primary
    else:
        if raw is None and contract.engine == "vllm":
            raise GpuboxError("preflight", "smoke-route", "[invoke] sends no route=, and vLLM's routes are chosen by "
                              "route=", f'set [invoke] custom_attributes = "route={contract.primary.path}"')
        spec = contract.route(routes.normalize(raw)) if raw else contract.primary
        if spec is None:
            raise GpuboxError("preflight", "smoke-route", f"[invoke] sends route={raw}, which isn't a route of this "
                              f"deployment ({', '.join(contract.paths())})", "fix [invoke] custom_attributes")
    need = catalog.load().required.get(spec.shape, ())
    try:
        doc = json.loads(example) if need else {}
    except ValueError:
        doc = None
    missing = [k for k in need if not isinstance(doc, dict) or k not in doc]
    if missing:
        raise GpuboxError("preflight", "smoke-shape", f"the [invoke] example has no {', '.join(missing)}, which "
                          f"{spec.path} ({spec.shape}) needs", f"use the example gpubox init writes for {spec.path} "
                          "(init the model into a new directory and copy examples/ and [invoke])")
    return out


def cores_warning(instance: str, family: str, cores_reserved: int) -> dict | None:
    cores = allowlist.load()[instance].vcpu // 2
    if family != "vllm" or cores >= CORES_FOR_VLLM:
        return None
    row = RECOMMENDED_OFF_LIST["vllm"]
    measured = f" (measured: {VLLM_CORES_PENALTY})" if VLLM_CORES_PENALTY else ""
    return {"code": "vllm-cpu-cores", "message": f"vLLM wants {CORES_FOR_VLLM} physical cores for one GPU; {instance} "
            f"has {cores} and this copy reserves {cores_reserved} vCPU: throughput and latency are lower than the GPU "
            f"allows{measured}. Recommended, not enabled: {row['type']} (${row['usd_per_hour']}/h, quota "
            f"{row['quota_code']}): {row['why']}",
            "recommended_not_enabled": dict(row)}


def engine_doc(engine, isolated: bool, args: dict, size: sizing.Sizing | None, max_new_tokens: int | None,
               accelerator: str, env: dict | None = None) -> dict:
    doc = {
        "family": engine.family,
        "version": engine.version,
        "image_tag": engine.tag,
        "accelerator": engine.accelerator,
        "network": "isolated" if isolated else "open",
        "engine_args": dict(args),
        "availability": availability(engine.family, accelerator),
    }
    if size is not None:
        doc |= {
            "max_model_len": size.max_model_len,
            "kv": "estimated" if size.kv_per_token else "unknown",
            "kv_tokens": size.kv_tokens,
            "concurrency": size.concurrency,
            **({"max_new_tokens": max_new_tokens} if max_new_tokens else {}),
        }
    if engine.family == "tei" and env:
        doc |= {"tei_batch": int(env["MAX_CLIENT_BATCH_SIZE"]), "tei_in_flight": int(env["MAX_CONCURRENT_REQUESTS"])}
    return doc


def tei_limits(contract: Contract, env: dict) -> dict[str, dict]:
    """TEI's batch limit as plan sized it (or the user's max_client_batch_size), on its one route, so the contract,
    the snippets and the UI show the number TEI enforces (its own 422 past it)."""
    if contract.engine != "tei" or "MAX_CLIENT_BATCH_SIZE" not in env:
        return {}
    return {r.path: {"max_client_batch_size": int(env["MAX_CLIENT_BATCH_SIZE"])} for r in contract.routes
            if "max_client_batch_size" in r.limits}
```

(`json` and `MAX_BODY` from `gpubox.invoke` in the imports.) Then change `plan_deploy`'s body. After `rules.check(meta)` and the `size` line, choose the task and engine:

```python
    files = ctx.detection.files
    choice = rules.choose_task(meta, files, cfg.task)
    sel = selecting.select(
        meta, files, choice=choice, engine=cfg.engine, goal=cfg.goal, instance_type=cfg.instance_type,
        engine_args=cfg.engine_args, weights_bytes=size, accept_quality_risk=ctx.accept_quality_risk,
    )
    where = app_dir(cfg.deployment, ctx.app_dir)
    bundle = None
    if sel.engine == "ray":
        check_written(cfg, where)
        bundle = bundles.build(where / "app")
    smoke = smoke_request(for_app(where))
```

(`PlanContext` gains `accept_quality_risk: bool = False`. `gpubox plan --accept-quality-risk` and `gpubox deploy --accept-quality-risk` set it, and pass it through `targets.make_plan`. The UI's re-render carries it from the plan it re-renders.) Replace `candidates = instance_candidates(cfg, ctx.detection)` with `candidates = [cfg.instance_type] if cfg.instance_type else allowlist.of_accelerator(sel.accelerator)` (delete `instance_candidates`, now unused), and after `check_fit(cfg.model, size, instance)`:

```python
        engine = images.for_instance(instance, sel.engine)
        args = engine_args.check(sel.engine, cfg.engine_args, accept_quality_risk=ctx.accept_quality_risk) \
            if sel.engine != "ray" else {}
        size_doc, env, max_new, dtype = None, {}, None, sizing.checkpoint_dtype(files.config)
        ic, startup, target = None, render.STARTUP_BY_ENGINE[sel.engine], 5.0
        if sel.engine == "vllm":
            gpu = allowlist.load()[instance].gpu
            cap = min(int(args.get("max_model_len", sizing.DEFAULT_CAP)), sizing.DEFAULT_CAP * 16)
            size_doc = sizing.size_vllm(files.config, size, gpu["memory_gb"], cap=cap, dtype=args.get("dtype", "auto"))
            max_new = None if sel.runner else sizing.non_stream_tokens(size_doc, bandwidth_gbs=gpu["bandwidth_gbs"])
            env = engine_env.vllm_env(sel, size_doc, deployment=cfg.deployment, model=cfg.model, goal=cfg.goal,
                                      args=args, dtype="float32" if dtype == "float32" else "", max_new_tokens=max_new or 0)
            ic, target = render.VLLM_GPU_IC, float(sizing.target(size_doc))
        elif sel.engine == "tei":
            env = engine_env.tei_env(sel, args=args, weights_bytes=size, dtype=dtype)
            target = TEI_TARGET
        isolated = isolated_for(sel, where)
```

and pass `engine=engine, env=env, isolated=isolated, ic=ic, startup_s=startup, target=target, bundle_sha256=bundle.sha256 if bundle else None, bundle_files=bundle.files if bundle else ()` to `render.Inputs`. Change `render.lint(reqs)` to `render.lint(reqs, engine=engine)`. Build the contract and its checks after `render.validate(reqs)`:

```python
    models = (cfg.deployment, cfg.model) if sel.engine == "vllm" else ()
    base = catalog.load().contract(sel.task, sel.engine, deployment=cfg.deployment, models=models)
    limits = embedding_limits(base, files) | tei_limits(base, env)
    if sel.task == "automatic-speech-recognition" and sel.accelerator == "cpu":  # whisper-class decode on 2 cores
        limits |= {r.path: {"max_audio_seconds": 60} for r in base.routes if "max_audio_seconds" in r.limits}
    contract = catalog.load().contract(
        sel.task, sel.engine, deployment=cfg.deployment, models=models, limits=limits,
        extra_routes=tuple(cfg.invoke.routes) if cfg.invoke and sel.task == "custom" else (),
    )
    warnings += smoke_checks(contract, smoke, smoke_example_bytes(for_app(where)))
```

(`smoke_example_bytes` reads `[invoke] example` as `smoke_request` does. Reuse what `smoke_request` already reads.) Replace `warnings += task_warnings(...)` with:

```python
    warnings += list(sel.warnings)
    if size_doc is not None:
        warnings += [{"code": "vllm-max-model-len", "message": n} for n in size_doc.notes]
    reserved = (ic or render.GPU_IC)["NumberOfCpuCoresRequired"] if sel.accelerator == "gpu" else 2
    for w in (cores_warning(instance, sel.engine, reserved), contract_warning(cfg.deployment, contract),
              update_warning(cfg.deployment, sel.engine)):
        if w:
            warnings.append(w)
    risks = engine_args.quality_risks(sel.engine, cfg.engine_args)
    if risks:
        warnings.append({"code": "quality-risk", "message": f"accepted unevaluated: {', '.join(risks)}"})
```

and add to the returned `TargetPlan`: `contract=contract.to_dict()`, `engine=engine_doc(engine, isolated, args, size_doc, max_new, sel.accelerator, env)`, `quality_risk=tuple(risks)`, `selection={"task": sel.task, "task_reason": sel.task_reason, "engine_reason": sel.reason, "goal": cfg.goal, "pooling": sel.pooling, "prompts": list(sel.prompts), "notes": list(sel.notes)}`. Update `plan_deploy`'s docstring to: "The task picks the contract and, with the goal, the engine (contracts/select.py). The instance's accelerator picks the engine's image. vLLM and TEI deployments are env-only containers, weights at /opt/ml/model, network isolated. Ray deployments run the app's code. No model ID picks anything (product-decisions, 2026-10-13)."

Add the helper tests to `tests/unit/test_plan_engine_lines.py`:

```python
def test_the_smoke_must_fit_the_contract_plan_shows():
    import pytest

    from gpubox.errors import GpuboxError
    from gpubox.targets.sagemaker.target import smoke_checks

    rerank = CAT.contract("text-ranking", "vllm", deployment=DEP, models=(DEP,))
    tei_body = b'{"query": "q", "texts": ["a"]}'
    for attrs, body, code in ((None, tei_body, "smoke-route"), ("route=/v1/rerank", tei_body, "smoke-shape"),
                              ("route=/v1/embeddings", tei_body, "smoke-route")):
        with pytest.raises(GpuboxError) as e:
            smoke_checks(rerank, {"custom_attributes": attrs}, body)
        assert e.value.code == code
    assert smoke_checks(rerank, {"custom_attributes": "route=/v1/rerank"}, b'{"query": "q", "documents": ["a"]}') == []
    tei = CAT.contract("text-ranking", "tei", deployment=DEP)
    assert [w["code"] for w in smoke_checks(tei, {"custom_attributes": "route=/rerank"}, tei_body)] == ["smoke-route"]


def test_the_embedding_batch_follows_the_dimension():
    from gpubox.detect.configs import parse
    from gpubox.targets.sagemaker.target import embedding_limits

    emb = CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,))
    big = parse({"config.json"}, {"config.json": b'{"hidden_size": 4096}'})
    small = parse({"config.json"}, {"config.json": b'{"hidden_size": 384}'})
    n = embedding_limits(emb, big)["/v1/embeddings"]["max_client_batch_size"]
    assert 60 < n < 90 and n * 4096 * 20 < 6_291_456
    assert embedding_limits(emb, small)["/v1/embeddings"]["max_client_batch_size"] == 256


def test_the_tei_batch_limit_is_the_one_plan_sized_and_plan_prints_it():
    from gpubox.consent import engine_lines
    from gpubox.targets.sagemaker.target import tei_limits

    tei = CAT.contract("embeddings", "tei", deployment=DEP)
    env = {"MAX_CLIENT_BATCH_SIZE": "12", "MAX_CONCURRENT_REQUESTS": "40"}
    assert tei_limits(tei, env) == {"/embed": {"max_client_batch_size": 12}}
    assert tei_limits(CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,)), env) == {}
    doc = {"engine": {"family": "tei", "version": "1.9.4", "accelerator": "cpu", "network": "isolated",
                      "tei_batch": 12, "tei_in_flight": 40}}
    line = next(x for x in engine_lines(doc) if x.startswith("TEI:"))
    assert "12 inputs per request" in line and "40 in flight" in line


def test_the_cpu_cores_warning_names_the_recommended_type_and_the_reservation():
    from gpubox.targets.sagemaker.target import cores_warning

    w = cores_warning("ml.g6.xlarge", "vllm", 1)
    assert "ml.g6.2xlarge" in w["message"] and "reserves 1 vCPU" in w["message"]
    assert w["recommended_not_enabled"]["type"] == "ml.g6.2xlarge" and cores_warning("ml.g6.xlarge", "tei", 1) is None
```

- [ ] **Step 14: Record a skipped bundle phase.** In `src/gpubox/targets/sagemaker/apply.py`, where the deploy runs `for r in of("bundle"):`, add before it:

```python
    if not of("bundle"):  # vLLM and TEI serve the model with no app code; the flow's phase list stays complete
        with phases.run("bundle") as out:
            out["skipped"] = "the engine serves the model with no app code"
```

Then watch the IC while it starts. AWS's vLLM image runs the server under `standard-supervisor`, which restarts it after a crash (scripts/docker/vllm/sagemaker_entrypoint.sh). So a start that can't succeed leaves the IC in `Creating` until its startup timeout (M0 (f)), and bills the GPU. A start can't succeed with too little memory, or with a KV cache that can't hold one sequence. It also can't succeed with a quantization the GPU can't run, or with an unknown KV shape that doesn't fit. In `src/gpubox/targets/sagemaker/logs.py` add:

```python
# Engine-fatal lines: a start that prints one won't succeed on a retry (vLLM 0.30, TEI 1.9.4, the Ray runtime's
# load-failed line is not fatal: the copy serves 500 load-failed with the cause instead).
FATAL = (
    re.compile(r"CUDA out of memory|torch\.OutOfMemoryError"),
    re.compile(r"No available memory for the cache blocks"),
    re.compile(r"max_model_len.*(?:greater than|larger than|exceeds)", re.IGNORECASE),
    re.compile(r"(?:quantization|quant_method).*(?:not supported|unsupported)", re.IGNORECASE),
    re.compile(r"Engine core initialization failed"),
    re.compile(r"Error: Could not start backend", re.IGNORECASE),  # TEI's start failure
)
REPEATS = 3  # the same traceback's last line this many times: a crash loop


def fatal_line(lines: list[str]) -> str | None:
    """The first engine-fatal line, or a traceback's last line repeated REPEATS times."""
    for line in lines:
        if any(p.search(line) for p in FATAL):
            return line.strip()[:500]
    ends = [ln.strip() for ln in lines if re.match(r"^\w+(?:\.\w+)*(?:Error|Exception): ", ln.strip())]
    return next((e for e in ends if ends.count(e) >= REPEATS), None)
```

Then change `apply.py`'s IC wait, the loop that polls `DescribeInferenceComponent` until `InService` (`IC_DEADLINE_S`). Every 60 s while the IC is `Creating`, read its new log lines with `logs.read(dep, start_at=<the last poll's time>)`, the reader `gpubox logs` uses. When `fatal_line` finds a line, delete the IC and raise `GpuboxError("container", "engine-start-failed", f"the engine can't start: {line}", "read the log tail; for an out-of-memory or KV start pick a smaller or quantized model, or lower [engine_args] max_model_len", logs_tail=<the last 40 lines, redacted>)`. The deadline becomes the plan's own `startup_s + 300` (the render's per-engine `STARTUP_BY_ENGINE`), not the fixed `IC_DEADLINE_S`. Unit-test `fatal_line` in `tests/unit/test_sagemaker_logs.py` on log text recorded from real starts: spike V's IC logs through `sm.tail_logs`, and M0 (f)'s crash loop in `docs/spikes/`. Quote the recorded lines, redacted. Add the apply path to `tests/integration/aws/test_t2_apply_paths.py` as `test_a_crash_looping_start_stops_at_its_repeated_traceback`. It uses a custom Ray app whose `app/deployment.py` raises `RuntimeError("gpubox start-watch probe")` at import, a real crash loop on CPU, the shape M0 (f) saw. The test fails with `engine-start-failed` naming that line within about 10 min of the IC's creation, with the IC deleted. Then `down` leaves nothing (ml.c6i.xlarge, about 15 min, about $0.05). gpubox's own sizing exists so vLLM never reaches this path. The watch is the guard for what the estimates miss.

- [ ] **Step 15: `Catalog.filled` and `init` for engine tasks.** In `src/gpubox/contracts/catalog.py` add to `Catalog`:

```python
    def filled(self, name: str, mask: str = "[MASK]") -> bytes:
        """An example with its placeholders filled: {mask} (the tokenizer's mask token) and {image_base64} (the
        catalog's image.png), so every example is a request the route takes as written."""
        import base64

        text = self.example(name).decode("utf-8")
        image = base64.b64encode(self.example("image.png")).decode("ascii")
        return text.replace("{mask}", mask).replace("{image_base64}", image).encode("utf-8")
```

In `src/gpubox/cli.py` `_init`, set `engine, proposed = "ray", {}` before the `--blank` branch. `--blank`, `--on eks` and `--on bedrock` keep today's generic skeleton. EKS runs Ray apps only until M4, and an engine preset there would write no `app/` EKS can run. For a model on SageMaker, after `found = detect(...)`, choose the task and engine. This step makes no AWS call, and reads the Hub files only:

```python
        from gpubox.contracts import catalog
        from gpubox.contracts.select import SelectionRefused, select
        from gpubox.detect.rules import choose_task, staged_bytes
        from gpubox.serve_runtime.routes import with_route

        choice = choose_task(found.meta, found.files)
        task = choice.task
        if target == "sagemaker":
            try:
                sel = select(found.meta, found.files, choice=choice, weights_bytes=staged_bytes(found.meta))
                engine, acc, proposed = sel.engine, sel.accelerator, dict(sel.proposed_args)
                warnings += [dict(w) for w in sel.warnings]
            except SelectionRefused as e:  # plan refuses it too; init still writes the app so the user can fix it
                engine = e.engine  # the engine whose check refused: its contract and example are the ones to fix
                warnings.append({"code": e.code, "message": f"{e.cause}; {e.fix}"})
            except GpuboxError as e:  # task-refused and the like: no engine, today's skeleton
                warnings.append({"code": e.code, "message": f"{e.cause}; {e.fix}"})
        warnings += [{"code": "task-note", "message": n} for n in choice.notes]
```

`proposed` (for example a reasoning parser matched from vendored data) goes into the written `AppConfig(engine_args=proposed)`, and init's text says so: `f"[engine_args] {k} = {v!r}: proposed from the engine's own list for this model type; plan and consent show it"`.

Then, when `engine in {"tei", "vllm"}`, write no `app/`: set `invoke` from the contract's primary route and write the filled example:

```python
    if engine in {"tei", "vllm"}:
        primary = catalog.load().contract(task, engine, deployment=dep).primary
        mask = str(found.files.tokenizer_config.get("mask_token") or "[MASK]")
        invoke = InvokeConfig(
            content_type=catalog.load().example_type(primary.example),  # multipart: with the example's boundary
            custom_attributes=None if engine == "tei" else with_route(primary.path),
            example=f"examples/{primary.example}",
        )
        example_bytes, wrote = catalog.load().filled(primary.example, mask), []
    else:
        invoke, example_bytes = INVOKE_DEFAULTS, EXAMPLE
        wrote = render_app(app_dir)
```

and use `invoke` and `example_bytes` where `_init` used `INVOKE_DEFAULTS` and `EXAMPLE` (the `AppConfig(invoke=...)`, the example path and its bytes). `Catalog.example_type(name) -> str` maps an example's suffix to its content type: `.png` image/png, `.wav` audio/wav, `.multipart` `multipart/form-data; boundary=gpuboxexample`, else application/json. The vLLM transcription route's example is `transcription.multipart`, a form with `model` and `audio.wav` as `file` under that fixed boundary. Task 7 Step 8's script writes it with the other binary examples. Add it there, and give the catalog's vLLM ASR route `"example": "transcription.multipart"`. The `task` written to gpubox.toml is `choice.task` (a catalog task, or `custom`), so plan reads the same task back (step 1 of 2.2). The returned doc gains `"engine": engine` and `"routes": catalog.load().contract(task, engine, deployment=dep).paths() if catalog.load().task(task) else []`, and `"edit": [] if engine in {"tei", "vllm"} else list(EDIT)`. Add `"engine": {"type": "string"}` and `"routes": {"type": "array", "items": {"type": "string"}}` to the `init` doc schema in `src/gpubox/events.py`. In `init`'s text output, when `doc["edit"]` is empty, print `f"Nothing to edit: {doc['engine']} serves {doc['model']} with the {doc['task']} API ({', '.join(doc['routes'])})."` instead of the "Edit ..." line. Change `_hint` to name the engine: `f"Hint: task {doc['task']} on {doc['engine'] or 'Ray'}; plan picks a {doc['accelerator'].upper()} instance ({first}, ${...}/h while a copy runs) for it. Set instance_type, or [scale] goal, in gpubox.toml to choose another."`

- [ ] **Step 16: Write `tests/integration/hub/test_init_engine_tasks.py`** (network: the real Hub, no AWS)

```python
"""init for engine tasks (Task 10) on real Hub repos at their pinned shas: gpubox.toml from the catalog, an example
the route takes, no app/."""

import json
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gpubox.cli import app

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
CASES = {
    "Qwen/Qwen3-0.6B": ("chat", "vllm", "route=/v1/chat/completions", "chat.json"),
    "BAAI/bge-small-en-v1.5": ("embeddings", "tei", None, "embed.json"),
    "cross-encoder/ms-marco-MiniLM-L6-v2": ("text-ranking", "tei", None, "rerank-tei.json"),
}


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(CASES))
def test_init_writes_the_catalog_contract_and_no_app(gpubox_home, tmp_path, repo):
    task, engine, attrs, example = CASES[repo]
    out = tmp_path / "app"
    r = CliRunner().invoke(app, ["--json", "--dir", str(out), "init", repo])
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout.splitlines()[-1])
    assert (doc["task"], doc["engine"], doc["edit"]) == (task, engine, [])
    toml = tomllib.loads((out / "gpubox.toml").read_text())
    assert toml["task"] == task and toml["invoke"].get("custom_attributes") == attrs
    assert json.loads((out / "examples" / example).read_text())
    assert not (out / "app").exists()


@pytest.mark.network
def test_init_of_a_refused_selection_writes_the_refusing_engines_contract(gpubox_home, tmp_path):
    out = tmp_path / "rr"
    r = CliRunner().invoke(app, ["--json", "--dir", str(out), "init", "Qwen/Qwen3-Reranker-0.6B"])
    doc = json.loads(r.stdout.splitlines()[-1])
    assert r.exit_code == 0 and any(w["code"] == "engine-args-required" for w in doc["warnings"])
    toml = tomllib.loads((out / "gpubox.toml").read_text())
    assert doc["engine"] == "vllm" and toml["invoke"]["custom_attributes"] == "route=/v1/rerank"  # not TEI's shape
    assert "documents" in json.loads((out / "examples" / "rerank-cohere.json").read_text())


@pytest.mark.network
def test_init_proposes_the_reasoning_parser_it_matched(gpubox_home, tmp_path):
    out = tmp_path / "chat"
    assert CliRunner().invoke(app, ["--json", "--dir", str(out), "init", "Qwen/Qwen3-0.6B"]).exit_code == 0
    assert tomllib.loads((out / "gpubox.toml").read_text())["engine_args"]["reasoning_parser"]


@pytest.mark.network
def test_blank_and_eks_inits_keep_the_generic_skeleton(gpubox_home, tmp_path):
    blank = CliRunner().invoke(app, ["--json", "--dir", str(tmp_path / "b"), "init", "--blank"])
    assert blank.exit_code == 0 and json.loads(blank.stdout.splitlines()[-1])["engine"] == "ray"
    eks = CliRunner().invoke(app, ["--json", "--dir", str(tmp_path / "e"), "--context", "c", "-n", "ns", "init",
                                   "--on", "eks", "Qwen/Qwen3-0.6B"])
    assert eks.exit_code == 0 and (tmp_path / "e" / "app" / "deployment.py").exists()
```

(init reads `main`. These repos' current `main` must keep the shape the fixture sha has. If one drifts, the test names it: re-pin the fixture or pick another public model of the same shape.)

- [ ] **Step 17: Write the plan-only T2 test `tests/integration/aws/test_t2_plan_engines.py`** (real AWS, read-only: plan makes Describe, ListEndpoints and Service Quotas reads and writes nothing, $0). First add the harness helper to `tests/integration/aws/t2.py`'s `T2`, beside `init_hero`:

```python
    def init_model(self, name: str, model: str, **fields) -> tuple[str, Path]:
        """`gpubox init` any model as a test app (gpubox:app=test-<id>, which the reaper matches), with AppConfig
        fields set (engine, engine_args, goal, instance_type): the engine and Ray task deployments of the
        task-endpoints plan. init's own app (none for vLLM and TEI, the task's for Ray) is kept."""
        from gpubox.config import APP_FILE, load_app, write_app

        app_dir = self.tmp / name
        r = self.cli("init", model, "--dir", str(app_dir), "--json", timeout=180)
        assert r.returncode == 0, r.stderr.decode()
        dep = json.loads(r.stdout)["deployment"]
        cfg = load_app(app_dir / APP_FILE)
        cfg.app = f"test-{dep}"
        for key, value in fields.items():
            setattr(cfg, key, value)
        write_app(app_dir / APP_FILE, cfg)
        self.deployments.append(dep)
        return dep, app_dir
```

Then the test:

```python
"""Plans of engine deployments against the test account (Task 10): read-only, nothing created, $0. The real quota,
live-state and botocore validation paths, with the engine's image, env, isolation and contract."""

import json

import pytest

from gpubox.consent import engine_lines

from tests.integration.aws import t2 as harness


def model_request(doc: dict) -> dict:
    return next(r["request"] for r in doc["requests"] if r["kind"] == "model")


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="its preflight counts the account's one free ml.g6.xlarge (quota L-D470D954 = 1)")
def test_a_chat_plan_is_vllm_on_the_gpu_isolated(t2):
    dep, app_dir = t2.init_model("chat", "Qwen/Qwen3-0.6B")
    try:
        doc = harness.plan("deploy", app_dir)
        assert (doc["engine"]["family"], doc["instance_type"], doc["engine"]["network"]) == (
            "vllm", "ml.g6.xlarge", "isolated")
        assert doc["engine"]["max_model_len"] == 8192 and doc["contract"]["models"] == [dep, "Qwen/Qwen3-0.6B"]
        env = model_request(doc)["PrimaryContainer"]["Environment"]
        assert env["SM_VLLM_MODEL"] == "/opt/ml/model" and model_request(doc)["EnableNetworkIsolation"] is True
        codes = {w["code"] for w in doc["warnings"]}
        assert {"vllm-cpu-cores", "reasoning-max-len"} <= codes and "generic-app-on-gpu" not in codes
        assert json.loads(env["SM_VLLM_OVERRIDE_GENERATION_CONFIG"])["max_new_tokens"] == doc["engine"]["max_new_tokens"]
        assert doc["engine"]["availability"]["copies"] == 1
        assert doc["engine"]["engine_args"].get("reasoning_parser")  # init proposed it; plan renders it
        assert env.get("SM_VLLM_REASONING_PARSER") == doc["engine"]["engine_args"]["reasoning_parser"]
        assert [r["kind"] for r in doc["resources"]][:2] == ["weights", "model"]
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_an_embedding_plan_is_tei_on_cpu(t2):
    dep, app_dir = t2.init_model("emb", "BAAI/bge-small-en-v1.5")
    try:
        cpu = harness.plan("deploy", app_dir)
        assert (cpu["engine"]["family"], cpu["instance_type"]) == ("tei", "ml.c6i.xlarge")
        env = model_request(cpu)["PrimaryContainer"]["Environment"]
        assert env["POOLING"] == "cls" and int(env["MAX_CONCURRENT_REQUESTS"]) >= int(env["MAX_CLIENT_BATCH_SIZE"])
        limit = cpu["contract"]["routes"][0]["limits"]["max_client_batch_size"]
        assert limit == int(env["MAX_CLIENT_BATCH_SIZE"]) and any(x.startswith("TEI:") for x in engine_lines(cpu))
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="the throughput goal puts TEI on the account's one free ml.g6.xlarge (quota 1)")
def test_the_throughput_goal_moves_tei_to_the_gpu(t2):
    fast, fast_dir = t2.init_model("emb-fast", "sentence-transformers/all-MiniLM-L6-v2", goal="throughput")
    try:
        quick = harness.plan("deploy", fast_dir)
        assert quick["engine"]["family"] == "tei" and quick["selection"]["goal"] == "throughput"
        assert model_request(quick)["PrimaryContainer"]["Environment"].get("DTYPE") in {None, "float32", "float16"}
    finally:
        assert t2.reap(fast) == []
```

(The two GPU plans are `aws_gpu`, so they wait on `gpu.lock` behind a running GPU deploy instead of failing its quota check. `test_t2_plan.py` is `aws_exclusive` for the same reason.)

- [ ] **Step 18: Run the suites**

Run: `uv run --group dev pytest tests/unit/test_engine_env.py tests/unit/test_render_engines.py tests/unit/test_plan_engine_lines.py tests/unit/test_sagemaker_target_paths.py tests/unit/test_cli_render_paths.py tests/unit/test_sagemaker_logs.py -v && uv run --group dev pytest -m network tests/integration/hub/test_init_engine_tasks.py -v && uv run --group dev pytest tests/integration/local/test_ui_pages_js.py -v && make lint && make test && make test-hub && GPUBOX_T2=1 uv run --group dev pytest -m aws tests/integration/aws/test_t2_plan_engines.py tests/integration/aws/test_t2_preflight_paths.py -v && GPUBOX_T2=1 uv run --group dev pytest -m aws tests/integration/aws/test_t2_apply_paths.py -k crash_looping -v`
Expected: all pass, the existing hub suite (`test_cli_core`) and `test_t2_preflight_paths` with their new expectations included. The T2 plan tests create nothing, and the crash-loop test leaves nothing (`make test-aws`'s verify sweep finds nothing new).

- [ ] **Step 19: Commit (main session)**

```bash
git add src/gpubox/targets/sagemaker/engine_env.py src/gpubox/targets/sagemaker/render.py \
  src/gpubox/targets/sagemaker/target.py src/gpubox/targets/sagemaker/apply.py src/gpubox/targets/base.py \
  src/gpubox/plan.py src/gpubox/events.py src/gpubox/consent.py src/gpubox/ui/static/consent.html \
  src/gpubox/contracts/catalog.py src/gpubox/contracts/catalog.json src/gpubox/contracts/examples \
  src/gpubox/targets/sagemaker/logs.py src/gpubox/targets/base.py src/gpubox/cli.py tests/unit/test_engine_env.py \
  tests/unit/test_render_engines.py tests/unit/test_plan_engine_lines.py tests/unit/test_sagemaker_target_paths.py \
  tests/unit/test_cli_render_paths.py tests/unit/test_sagemaker_logs.py tests/integration/local/test_ui_pages_js.py \
  tests/integration/hub/test_init_engine_tasks.py tests/integration/hub/test_cli_core.py \
  tests/integration/aws/test_t2_plan_engines.py tests/integration/aws/test_t2_preflight_paths.py \
  tests/integration/aws/test_t2_apply_paths.py tests/integration/aws/t2.py
git commit -m "feat(presets): vLLM and TEI deployments: env-only isolated containers, plan and consent lines, init"
```

---

### Task 11: Real streaming, `gpubox invoke --stream`, snippets per route

Token streaming end to end. gpubox joins SageMaker's `InvokeEndpointWithResponseStream` events back into whole SSE events, and spike V recorded where `PayloadPart`s split them. The `/r/` proxy sends the whole events on as `text/event-stream`, and `gpubox invoke --stream` prints them. A client that closes its connection closes the upstream stream at once (Review Focus 2). A stream error mid-way becomes one final SSE error event in the route family's envelope, which the OpenAI SDK raises. The script panel gets the study's shapes per route: O (OpenAI SDK through the proxy), H (HTTP through the proxy), M (multipart), S (boto3 streaming). B (boto3) now shows how to read a container's own status from `ModelError`.

**Files:**
- Create: `src/gpubox/invoke/sse.py`, `tests/unit/test_sse.py`, `tests/unit/test_snippets_routes.py`
- Modify: `src/gpubox/invoke/sagemaker.py` (`Stream`, `open_stream`, `stream_deployment`), `src/gpubox/ui/proxy.py` (`streamed`, the stream branch), `src/gpubox/cli.py` (`invoke --stream`), `src/gpubox/snippets.py` (`route_snippets`, B's error handling), `src/gpubox/ui/server.py` (`snippets_route` passes the contract and port), `tests/unit/test_snippets.py` (B's new lines)

**Interfaces:**
- Consumes: from Task 3, `docs/spikes/te/v-stream-parts.json`. From Task 8, `restore`, `ready`, `passthrough`, `PROXIED_CSP`, `checked`, `deployed_contract`. From Task 7, `envelope`, `Contract`, `RouteSpec.stream`. From Task 1, `routes.route_of`, `normalize`.
- Produces:
  - `sse.Joiner(limit: int = 6_291_456)` with `.feed(chunk: bytes) -> list[bytes]` (whole events, each ending `b"\n\n"`) and `.flush() -> bytes`. `sse.data_of(event: bytes) -> bytes | None` (the `data:` payload)
  - `invoke.sagemaker.Stream(body, family: str, request_id: str | None = None)`: iterable of whole SSE events, `.close()`. `STREAM` (read timeout 480 s, one attempt). `open_stream(clients, ep, body, *, content_type, custom_attributes, accept=None, family="openai", inference_id=None) -> Stream | Reply`. `stream_deployment(dep, body, *, user, region, account, profile=None, mfa_code=None, content_type, custom_attributes, accept=None, family="openai") -> Stream | Reply`. `error_event(family, code, message, request_id=None) -> bytes`. Error code `stream-broken`
  - `ui.proxy.streamed(stream: Stream, request_id=None, slot=None) -> StreamingResponse`. `Limits(..., streams_total=64)`
  - P6 rebase: `stream_deployment` uses `connect_agent(invoke=True)` (P6 Task 9 deletes `aws.connect`. This is the seventh call site its grep must find)
  - CLI `gpubox invoke --stream`
  - `snippets.snippets(..., contract: Contract | None = None, port: int = 8000)` adds ids `openai`, `http`, `stream` where the route has them. `LABELS` gains them

- [ ] **Step 1: Write the failing test `tests/unit/test_sse.py`**

```python
"""SSE reassembly across PayloadParts (study 4.2) and the stream wrapper's close and error paths. The parts are the
first 40 that spike V recorded from a real vLLM stream through InvokeEndpointWithResponseStream, and the raw event-stream
bytes it recorded (a whole stream, and one cut by deleting its IC) go through botocore's own EventStream parser: no
AWS response shape is written here."""

import base64
import json
from pathlib import Path

import botocore.session
import pytest
from botocore import parsers
from botocore.eventstream import EventStream

from gpubox.invoke.sagemaker import Stream
from gpubox.invoke.sse import Joiner, data_of

SPIKES = Path(__file__).resolve().parents[2] / "docs/spikes/te"
PARTS = [base64.b64decode(p) for p in json.loads((SPIKES / "v-stream-parts.json").read_text())["parts_base64"]]
RAW = json.loads((SPIKES / "v-stream-raw.json").read_text())


def joined(chunks) -> list[bytes]:
    j, out = Joiner(), []
    for c in chunks:
        out += j.feed(c)
    return out + ([j.flush()] if j.buf else [])


def test_the_recorded_parts_join_into_whole_events_whatever_the_split():
    events = joined(PARTS)
    assert events and all(e.endswith(b"\n\n") and e.startswith(b"data: ") for e in events)
    raw = b"".join(PARTS)
    assert joined([raw[i:i + 1] for i in range(len(raw))]) == events  # one byte at a time
    assert joined([raw]) == events


def test_crlf_separators_the_size_limit_and_a_tail_without_its_blank_line():
    assert joined([b"data: a\r", b"\n\r\ndata: b\r\n\r\n"]) == [b"data: a\n\n", b"data: b\n\n"]
    assert joined([b"data: tail"]) == [b"data: tail\n\n"]
    with pytest.raises(ValueError):
        Joiner(limit=8).feed(b"data: 0123456789")
    assert data_of(b"data: {\"x\": 1}\n\n") == b'{"x": 1}' and data_of(b": keep-alive\n\n") is None


class Replay:
    """The HTTP body under botocore's EventStream: spike V's recorded chunks, in order (the transport only; botocore
    parses them)."""

    def __init__(self, chunks):
        self.chunks, self.sent, self.closed = [base64.b64decode(c) for c in chunks], 0, False

    def stream(self, amt=1024):
        for c in self.chunks:
            if self.closed:
                return
            self.sent += 1
            yield c

    def close(self):
        self.closed = True


def event_stream(chunks) -> tuple[EventStream, Replay]:
    model = botocore.session.get_session().get_service_model("sagemaker-runtime")
    shape = model.operation_model("InvokeEndpointWithResponseStream").output_shape.members["Body"]
    raw = Replay(chunks)
    return EventStream(raw, shape, parsers.EventStreamJSONParser(), "InvokeEndpointWithResponseStream"), raw


def test_a_whole_recorded_stream_parses_into_events_that_end_with_done():
    body, _raw = event_stream(RAW["ok"])
    events = list(Stream(body, "openai"))
    assert events and data_of(events[-1]) == b"[DONE]"


def test_closing_the_event_iterator_closes_the_upstream_stream():
    body, raw = event_stream(RAW["ok"])
    it = iter(Stream(body, "openai"))
    next(it), next(it)
    it.close()  # what the proxy does when its client goes away
    assert raw.closed and raw.sent < len(raw.chunks)


def test_a_stream_cut_mid_way_ends_with_one_error_event_in_the_routes_envelope():
    """Spike V deleted the IC under a stream: whatever SageMaker sent (an error frame, which botocore raises as
    EventStreamError, or bytes that just stop), the caller's last event is an error, never a silent truncation."""
    body, raw = event_stream(RAW["cut"])
    events = list(Stream(body, "openai"))
    last = json.loads(data_of(events[-1]))
    assert last["error"]["code"] in {"stream-broken", "ModelStreamError", "InternalStreamFailure"}, last
    assert raw.closed
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sse.py -v`
Expected: `ModuleNotFoundError: No module named 'gpubox.invoke.sse'`.

- [ ] **Step 3: Create `src/gpubox/invoke/sse.py`**

```python
"""Server-sent events from byte chunks that split them anywhere: SageMaker's PayloadParts don't end on event
boundaries (spike V, a.stream.parts_not_ending_on_event). An event ends at a blank line (\\n\\n, or \\r\\n\\r\\n,
normalized here). Each event is held whole before it goes on, and one larger than the response cap is an error."""

from __future__ import annotations

from gpubox.invoke import MAX_BODY


class Joiner:
    def __init__(self, limit: int = MAX_BODY):
        self.buf, self.limit = b"", limit

    def feed(self, chunk: bytes) -> list[bytes]:
        self.buf = (self.buf + chunk).replace(b"\r\n", b"\n")
        out = []
        while (i := self.buf.find(b"\n\n")) >= 0:
            out.append(self.buf[: i + 2])
            self.buf = self.buf[i + 2 :]
        if len(self.buf) > self.limit:
            raise ValueError(f"a server-sent event over {self.limit} bytes")
        return out

    def flush(self) -> bytes:
        tail, self.buf = self.buf.rstrip(b"\n"), b""
        return tail + b"\n\n" if tail.strip() else b""


def data_of(event: bytes) -> bytes | None:
    """The data of a one-line `data:` event, or None for comments and other fields."""
    for line in event.split(b"\n"):
        if line.startswith(b"data:"):
            return line[5:].lstrip(b" ")
    return None
```

- [ ] **Step 4: Add the stream path to `src/gpubox/invoke/sagemaker.py`** (after `invoke_raw`, with the imports `contextlib`, `from gpubox.invoke.sse import Joiner, data_of`, `from gpubox.serve_runtime.errors import envelope`). `Clients.of` (Task 8) now also builds `stream=aws.client("sagemaker-runtime", config=STREAM.merge(pool))`, so the proxy's streams share one cached client per deployment:

```python
def error_event(family: str, code: str, message: str, request_id: str | None = None) -> bytes:
    """A stream that fails after it started: one last event the route's clients read as an error (the OpenAI SDK
    raises APIError on a data event with an `error` key)."""
    body = envelope(family, 500, code, scrub(message)[:500], request_id=request_id)
    return b"data: " + json.dumps(body).encode() + b"\n\n"


# A stream's first PayloadPart may wait behind a queue and a prefill, and a stream may run 8 min (SageMaker's own
# limit): botocore's read timeout must outlast both, unlike RUNTIME's 70 s. Never retried: it would re-run the work.
STREAM = Config(read_timeout=480, connect_timeout=10, retries={"mode": "standard", "max_attempts": 1})


class Stream:
    """InvokeEndpointWithResponseStream's events as whole SSE events (sse.Joiner). A stream error arrives as an
    exception while iterating (botocore raises EventStreamError, a ClientError, for ModelStreamError and
    InternalStreamFailure frames) and becomes one final error event. An OpenAI-family stream that ends without
    `data: [DONE]` was cut (spike V, a.cut_stream): it ends with a stream-broken error event, never silently. close()
    closes the HTTP response, which also ends a read blocked in another thread, so an abandoned stream frees its
    thread."""

    def __init__(self, body, family: str, request_id: str | None = None):
        self._body, self._family, self._closed, self._rid = body, family, False, request_id

    def __iter__(self):
        joiner, done = Joiner(), False
        try:
            for event in self._body:
                if self._closed:
                    return
                part = event.get("PayloadPart", {}).get("Bytes")
                if part:
                    for whole in joiner.feed(part):
                        done = done or data_of(whole) == b"[DONE]"
                        yield whole
            tail = joiner.flush()
            if tail:
                done = done or data_of(tail) == b"[DONE]"
                yield tail
            if not done and self._family in {"openai", "rerank"}:
                yield error_event(self._family, "stream-broken", "the stream ended before it finished", self._rid)
        except (ClientError, BotoCoreError, ValueError) as e:
            if not self._closed:
                code = e.response.get("Error", {}).get("Code", "stream-failed") if isinstance(e, ClientError) else "stream-failed"  # pyrefly: ignore[missing-attribute]  botocore is untyped
                yield error_event(self._family, code, str(e), self._rid)
        finally:
            self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with contextlib.suppress(Exception):  # an already-closed or half-read response: nothing left to free
                self._body.close()


def open_stream(
    clients: Clients, ep: Endpoint, body: bytes, *, content_type: str, custom_attributes: str | None,
    accept: str | None = None, family: str = "openai", inference_id: str | None = None,
) -> Stream | Reply:
    """The streaming call, after the zero-copy check (never wakes), on the deployment's cached stream client (STREAM's
    timeouts). An error before the first event is the container's own status and body (restore), or a gpubox error
    for SageMaker's own."""
    ready(clients, ep)
    kw = invoke_request(ep, body, route=None, content_type=content_type, custom_attributes=custom_attributes or "",
                        accept=accept)
    if inference_id:
        kw["InferenceId"] = inference_id
    try:
        r = clients.stream.invoke_endpoint_with_response_stream(**kw)
    except ClientError as e:
        restored = restore(e.response)  # pyrefly: ignore[missing-attribute]  botocore is untyped: no narrowing
        if restored is not None:
            return restored
        raise aws_failure(e) from e
    except BotoCoreError as e:
        raise aws_failure(e) from e
    return Stream(r["Body"], family, inference_id)


def stream_deployment(
    dep: str, body: bytes, *, user, region: str | None, account: str | None, profile: str | None = None,
    mfa_code: str | None = None, content_type: str, custom_attributes: str | None, accept: str | None = None,
    family: str = "openai",
) -> Stream | Reply:
    """`gpubox invoke --stream`: the operator role pinned to the deployment's account, as invoke_deployment."""
    from gpubox.targets.sagemaker.aws import connect, pin
    from gpubox.targets.sagemaker.render import names

    aws = connect(user, region=region, deployment=dep, write=True, profile=profile, mfa_code=mfa_code)
    if account:
        pin(aws, account, aws.region)
    n = names(dep)
    return open_stream(Clients.of(aws), Endpoint(n["endpoint"], n["ic"]), body, content_type=content_type,
                       custom_attributes=custom_attributes, accept=accept, family=family)
```

- [ ] **Step 5: Run the SSE tests**

Run: `uv run --group dev pytest tests/unit/test_sse.py -v`
Expected: all pass. (The `Joiner` tests need only `v-stream-parts.json`. The three `Stream` tests need spike V's `v-stream-raw.json`. Under the capacity fallback, write and commit the rest of the task first. Add these three last, after V runs.)

- [ ] **Step 6: Stream through the proxy.** In `src/gpubox/ui/proxy.py` add (imports `from starlette.responses import StreamingResponse`):

```python
def streamed(stream, request_id: str | None = None, slot=None) -> StreamingResponse:
    """SSE out as it comes in. The events are read in the threadpool one at a time; when the client goes away,
    Starlette cancels this generator and its finally closes the upstream stream, which ends the blocked read and
    frees the thread (Review Focus 2), then releases the stream's slot in Limits (`slot`, an entered context)."""
    it = iter(stream)

    async def events():
        try:
            while (chunk := await run_in_threadpool(next, it, None)) is not None:
                yield chunk
        finally:
            stream.close()
            if slot is not None:
                slot.__exit__(None, None, None)

    headers = {"cache-control": "no-store", "content-security-policy": PROXIED_CSP, "x-accel-buffering": "no",
               **({"x-request-id": request_id} if request_id else {})}
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)
```

and in `endpoint`'s `handle`, replace the `reply = await run_in_threadpool(invoke_raw, ...)` block with:

```python
            ep = Endpoint(n["endpoint"], n["ic"])
            accept = request.headers.get("accept")
            if spec.stream and contract.engine == "vllm" and isinstance(_doc, dict) and _doc.get("stream") is True:
                slot = limits.enter(dep, "stream")
                slot.__enter__()  # held for the stream's life; streamed() releases it (429 proxy-busy when full)
                try:
                    opened = await run_in_threadpool(
                        open_stream, clients, ep, body, content_type=ctype, custom_attributes=attrs, accept=accept,
                        family=spec.family, inference_id=rid,
                    )
                except BaseException:
                    slot.__exit__(None, None, None)
                    raise
                if isinstance(opened, Reply):
                    slot.__exit__(None, None, None)
                    return passthrough(opened, rid)
                return streamed(opened, rid, slot)
            with limits.enter(dep, "call"):
                reply = await run_in_threadpool(
                    invoke_raw, clients, ep, body, content_type=ctype, custom_attributes=attrs, accept=accept,
                    inference_id=rid,
                )
            return passthrough(reply, rid)
```

(imports in `endpoint`: `from gpubox.invoke.sagemaker import Endpoint, Reply, invoke_raw, open_stream`. `clients` comes from `sessions.clients(...)` as in Task 8, outside the call slot, which this block now takes itself.) A `"stream": true` body on a route that doesn't stream (TEI, Ray) still goes through InvokeEndpoint unchanged. Ray answers buffered SSE, and TEI ignores the field. `Limits` gains a total cap across deployments, `streams_total=64`, half of the 128 threads the server allows. So streams can never take the threads the calls and the UI need. Add that case to `test_the_limits_answer_429_when_full_and_free_their_slot`.

- [ ] **Step 7: `gpubox invoke --stream`.** In `src/gpubox/cli.py` `invoke`, add the option:

```python
    stream: Annotated[
        bool, typer.Option("--stream", help='Print the reply as it streams (a vLLM route, with "stream": true).')
    ] = False,
```

and after `check_headers(...)`, before the MFA prompt:

```python
        family = "openai"
        if stream:
            from gpubox.serve_runtime.errors import family_of
            from gpubox.serve_runtime.routes import normalize, route_of
            from gpubox.targets.sagemaker.target import deployed_contract

            if g.json_out:
                raise UsageError("--stream writes server-sent events as they come; drop --json")
            contract = deployed_contract(res.deployment)
            path = normalize(route_of(attrs) or contract.primary.path)
            spec = contract.route(path)
            if spec is None or not spec.stream or contract.engine != "vllm":
                raise GpuboxError("invoke", "no-stream", f"{path} on {res.deployment} doesn't stream",
                                  "drop --stream: the reply comes whole")
            try:
                streaming = json.loads(body).get("stream") is True
            except (ValueError, AttributeError):
                streaming = False
            if not streaming:
                raise UsageError('--stream needs "stream": true in the request body')
            family = family_of(path)
```

and replace the `reply = invoke_deployment(...)` call and `_print_reply` with:

```python
        if stream:
            from gpubox.invoke.sagemaker import Reply, classify, stream_deployment

            opened = stream_deployment(
                cfg.deployment, body, user=user, region=cfg.region, account=account, profile=g.profile,
                mfa_code=code, content_type=defaults.content_type, custom_attributes=attrs, accept=defaults.accept,
                family=family,
            )
            if isinstance(opened, Reply):  # the container refused it before the first event
                raise classify(opened.status, "ModelError", opened.body.decode("utf-8", errors="replace"))
            for event in opened:
                sys.stdout.buffer.write(event)
                sys.stdout.buffer.flush()
            return
        reply = invoke_deployment(...)  # unchanged
        _print_reply(g, cfg.deployment, reply, warnings)
```

Add a local test to `tests/integration/local/test_cli_sagemaker.py` beside `test_invoke_checks_its_body_before_any_aws_call`:

```python
def test_invoke_stream_checks_the_route_and_the_body_before_any_aws_call(offline, tmp_path):
    from gpubox.contracts import catalog
    from tests.helpers import DEP, deployed

    _deployed_app(tmp_path)  # this file's helper that indexes an app and records an account
    deployed(DEP, contract=catalog.load().contract("embeddings", "tei", deployment=DEP).to_dict())
    r = run_cli("-d", DEP, "invoke", "--stream", "--data", '{"inputs": "x", "stream": true}')
    assert r.exit_code != 0 and "no-stream" in r.output
    deployed(DEP, contract=catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP,)).to_dict())
    r = run_cli("-d", DEP, "invoke", "--stream", "--data", '{"messages": []}')
    assert r.exit_code == 2 and '"stream": true' in r.output
```

(use the helpers this file already has for an indexed, deployed app. If their names differ, use those.)

- [ ] **Step 8: Write the failing snippet test `tests/unit/test_snippets_routes.py`**

```python
"""Snippets per route (study 3, shapes O, H, M, S; B reads ModelError): code that compiles, names no credentials,
and calls the route the contract has."""

import json
import re

import pytest

from gpubox.contracts import catalog
from gpubox.snippets import snippets

CAT = catalog.load()
DOC = {"kind": "sagemaker", "deployment": "dep-1a2b3c", "region": "us-east-1", "endpoint_name": "gpubox-dep-1a2b3c",
       "inference_component_name": "gpubox-dep-1a2b3c"}
CHAT = CAT.contract("chat", "vllm", deployment="dep-1a2b3c", models=("dep-1a2b3c", "org/m"))
EMB = CAT.contract("embeddings", "tei", deployment="dep-1a2b3c")
ASR = CAT.contract("automatic-speech-recognition", "ray", deployment="dep-1a2b3c")


def code(contract, body, ct="application/json", attrs=None):
    out = snippets(DOC, body, ct, custom_attributes=attrs, contract=contract, port=8000)
    for k, v in out.items():
        if k != "cli":
            compile(v, k, "exec")
    return out


def test_a_streaming_chat_route_gets_the_openai_http_and_stream_shapes():
    out = code(CHAT, json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}),
               attrs="route=/v1/chat/completions")
    assert {"python", "cli", "sdk", "openai", "http", "stream"} <= set(out)
    assert 'base_url="http://127.0.0.1:8000/r/dep-1a2b3c/v1"' in out["openai"]
    assert "client.chat.completions.create(**request)" in out["openai"] and "delta.content" in out["openai"]
    assert "invoke_endpoint_with_response_stream" in out["stream"] and 'b"\\n\\n"' in out["stream"]
    assert "OriginalStatusCode" in out["python"]


def test_a_tei_route_sends_no_route_and_gets_http():
    out = code(EMB, json.dumps({"inputs": ["x"]}))
    assert "openai" not in out and "stream" not in out
    assert "CustomAttributes" not in out["python"] and "/r/dep-1a2b3c/embed" in out["http"]


def test_a_multipart_route_gets_a_form_upload():
    out = code(ASR, "", "multipart/form-data", attrs="route=/v1/audio/transcriptions")
    assert 'files={"file": open("audio.wav", "rb")}' in out["http"]


@pytest.mark.parametrize("contract", [CHAT, EMB, ASR])
def test_no_snippet_holds_a_key_an_account_or_an_arn(contract):
    for text in code(contract, "{}").values():
        assert not re.search(r"\b\d{12}\b|arn:aws|AKIA|ASIA", text)
        assert "proxy-key" in text or "boto3" in text or "aws " in text
```

- [ ] **Step 9: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_snippets_routes.py -v`
Expected: `TypeError: snippets() got an unexpected keyword argument 'contract'`.

- [ ] **Step 10: Write the route snippets in `src/gpubox/snippets.py`.** Add to `LABELS`: `"openai": "OpenAI SDK (through gpubox ui)"`, `"http": "HTTP (through gpubox ui)"`, `"stream": "Python (boto3, streaming)"`. Add:

```python
# route: (the SDK call, a streamed chunk's text in the SDK, the same in a raw SSE chunk); "" where it doesn't stream
OPENAI_CALLS = {
    "/v1/chat/completions": (
        "client.chat.completions.create(**request)",
        "chunk.choices[0].delta.content",
        'chunk["choices"][0]["delta"].get("content")',
    ),
    "/v1/completions": ("client.completions.create(**request)", "chunk.choices[0].text", 'chunk["choices"][0].get("text")'),
    "/v1/embeddings": ("client.embeddings.create(**request)", "", ""),
    "/v1/audio/speech": ("client.audio.speech.create(**request)", "", ""),
}
KEY_LINE = 'key = (Path.home() / ".gpubox" / "proxy-key").read_text().strip()  # gpubox ui made it (mode 0600)'
PROXY_NOTE = "# Through gpubox ui's local proxy: start `gpubox ui` first. It never wakes a deployment at 0 copies."


def _proxy(doc: dict, port: int) -> str:
    return f"http://127.0.0.1:{port}/r/{doc['deployment']}"


def _openai(doc: dict, body: str, path: str, models: tuple[str, ...], port: int) -> str | None:
    call = OPENAI_CALLS.get(path)
    ok, parsed = _parsed(body)
    if call is None or not ok or not isinstance(parsed, dict):
        return None
    request = {"model": models[0] if models else doc["deployment"], **parsed}
    lines = [PROXY_NOTE, "from pathlib import Path", "", "from openai import OpenAI", "", KEY_LINE,
             f"client = OpenAI(base_url={_q(_proxy(doc, port) + '/v1')}, api_key=key)", f"request = {_literal(request)}"]
    if path == "/v1/audio/speech":
        fmt = str(parsed.get("response_format", "mp3"))
        lines += [f"response = {call[0]}", f"response.write_to_file({_q('speech.' + fmt)})"]
    elif parsed.get("stream") is True and call[1]:
        lines += [f"for chunk in {call[0]}:", f'    print({call[1]} or "", end="", flush=True)', "print()"]
    else:
        lines += [f"response = {call[0]}", "print(response.model_dump_json(indent=2))"]
    return "\n".join(lines) + "\n"


def _http(doc: dict, body: str, content_type: str, path: str, port: int) -> str:
    url = _proxy(doc, port) + path
    head = [PROXY_NOTE, "from pathlib import Path", "", "import httpx", "", KEY_LINE]
    if content_type.startswith("multipart/form-data"):
        send = [f"response = httpx.post({_q(url)}, headers={{\"Authorization\": f\"Bearer {{key}}\"}},",
                '                      files={"file": open("audio.wav", "rb")}, data={"model": '
                f'{_q(doc["deployment"])}}}, timeout=70)']
        return "\n".join([*head, *send, "print(response.status_code, response.text)"]) + "\n"
    setup, sent, needs_json = _python_body(body, content_type)
    imports = ["import json"] if needs_json else []
    send = ["response = httpx.post(", f"    {_q(url)},",
            f'    headers={{"Authorization": f"Bearer {{key}}", "Content-Type": {_q(content_type)}}},',
            f"    content={sent},", "    timeout=70,", ")"]
    return "\n".join([*imports, *head, *setup, *send, "print(response.status_code, response.text)"]) + "\n"


def _stream(doc: dict, body: str, content_type: str, attrs: str | None, profile: str, field: str) -> str:
    setup, sent, needs_json = _python_body(body, content_type)
    attrs_kw = [f"    CustomAttributes={_q(attrs)},"] if attrs else []
    lines = [*_header(doc, profile), "import json", "", "import boto3", "", *setup, "",
             f"session = boto3.Session(profile_name={_q(profile)}, region_name={_q(doc['region'])})",
             'runtime = session.client("sagemaker-runtime")', "response = runtime.invoke_endpoint_with_response_stream(",
             f"    EndpointName={_q(doc['endpoint_name'])},", f"    InferenceComponentName={_q(doc['inference_component_name'])},",
             f"    ContentType={_q(content_type)},", *attrs_kw, f"    Body={sent},", ")",
             'buffer = b""', 'for event in response["Body"]:  # parts split events anywhere: join on the blank line',
             '    buffer += event.get("PayloadPart", {}).get("Bytes", b"")', '    while b"\\n\\n" in buffer:',
             '        event_bytes, buffer = buffer.split(b"\\n\\n", 1)',
             '        if event_bytes.startswith(b"data: ") and event_bytes != b"data: [DONE]":',
             "            chunk = json.loads(event_bytes[6:])",
             f'            print({field} or "", end="", flush=True)', "print()"]
    return "\n".join(lines) + "\n"


def route_snippets(doc: dict, body: str, content_type: str, attrs: str | None, profile: str, *, contract,
                   port: int) -> dict[str, str]:
    from gpubox.serve_runtime.routes import normalize, route_of

    path = route_of(attrs) or contract.primary.path
    spec = contract.route(normalize(path)) or contract.primary
    out = {}
    o = _openai(doc, body, spec.path, contract.models, port) if spec.family == "openai" else None
    if o:
        out["openai"] = o
    out["http"] = _http(doc, body, content_type, spec.path, port)
    call = OPENAI_CALLS.get(spec.path)
    if spec.stream and contract.engine == "vllm" and call and call[2]:
        out["stream"] = _stream(doc, body, content_type, attrs, profile, call[2])
    return out
```

Give `snippets` the keywords `contract=None, port: int = 8000`. When the caller passes a `contract`, merge `route_snippets(...)` into the generator's result. In `_sagemaker`'s Python snippet, wrap the call so B shows the container's own error (study 4.4, "The snippets show how to read it"):

```python
        "from botocore.exceptions import ClientError",
        "",
        ...
        "try:",
        "    response = runtime.invoke_endpoint(",
        ...  # the same keyword lines, indented four more spaces
        "    )",
        "except ClientError as e:  # the container's own error comes back as ModelError with its status and body",
        '    if e.response["Error"]["Code"] == "ModelError":',
        '        print(e.response.get("OriginalStatusCode"), e.response.get("OriginalMessage"))',
        "    raise",
```

and update `tests/unit/test_snippets.py`'s expected Python text to match. The request's keyword lines move four spaces right, and nothing else in the other two snippets changes. In `src/gpubox/ui/server.py` `snippets_route`, pass `contract=deployed_contract(request.path_params["deployment"])` and `port=launch.port` (import `deployed_contract` from `gpubox.targets.sagemaker.target` inside the function).

- [ ] **Step 11: Run the suites**

Run: `uv run --group dev pytest tests/unit/test_sse.py tests/unit/test_snippets_routes.py tests/unit/test_snippets.py tests/integration/local/test_cli_sagemaker.py tests/integration/local/test_proxy_surface.py -v && make lint && make test`
Expected: all pass. `invoke/sse.py` at 100%. Task 12's T2 measures `Stream` and `open_stream` again.

- [ ] **Step 12: Commit (main session)**

```bash
git add src/gpubox/invoke/sse.py src/gpubox/invoke/sagemaker.py src/gpubox/ui/proxy.py src/gpubox/ui/server.py \
  src/gpubox/cli.py src/gpubox/snippets.py tests/unit/test_sse.py tests/unit/test_snippets_routes.py \
  tests/unit/test_snippets.py tests/integration/local/test_cli_sagemaker.py
git commit -m "feat(stream): SSE through InvokeEndpointWithResponseStream, invoke --stream, snippets per route"
```

---

### Task 20: Observability: vLLM serving metrics in `gpubox status`

An LLM endpoint in production needs its serving health in view. That is time to first token, the time between tokens, the requests waiting, and how full the KV cache is. SageMaker's detailed observability gives them, and gpubox does not reach into the container. `MetricsConfig.EnableDetailedObservability` on the endpoint config scrapes a Deep Learning Container's Prometheus endpoint. SageMaker finds that path automatically for DLCs, and `ContainerMetricsConfig` names it for other containers. SageMaker then publishes container, per-GPU and host metrics to CloudWatch every `MetricPublishFrequencyInSeconds`. Botocore's SageMaker model verifies this: `CreateEndpointConfig.MetricsConfig` and `ContainerDefinition.ContainerMetricsConfig`. Otherwise only InvokeEndpoint's `route=` reaches vLLM's own `/metrics`. Such a call counts as traffic and keeps a copy awake, so gpubox never polls it. Render turns detailed observability on for the engines whose metrics spike V saw arrive. `gpubox status` reads the last 15 minutes with one read-only `GetMetricData` call. It shows a `serving` key, labelled with its source. Plan shows the line with the CloudWatch cost spike V measured (D7). Evaluation note for later plans: TEI also serves `/metrics` on its HTTP port (TEI 1.9.4 `router/src/http/server.rs`). Its separate Prometheus port 9000 is the default. So the default scrape may find `/metrics`, and spike V records whether it did. The Ray adapter proxies only `/invocations` and `/ping`, so a Ray app has no container metrics until it exposes them itself. `ContainerMetricsConfig` with the adapter's port is a follow-up, not this plan.

**Cost per run:** $0 here, because these are unit tests. The read-only T2 check runs inside Task 12. Each deployment with detailed observability pays CloudWatch for its published metrics while a copy runs. The count is spike V's `observability.series`, at CloudWatch's custom-metric rate, and plan prints it.

**Files:**
- Modify: `src/gpubox/targets/sagemaker/render.py` (`DETAILED`, `METRICS_CONFIG`), `src/gpubox/targets/sagemaker/status.py` (`serving`), `src/gpubox/targets/sagemaker/target.py` (the plan line and its cost), `src/gpubox/consent.py` and `src/gpubox/ui/static/consent.html` (`engine_lines`' `metrics:` line), `tests/unit/test_sagemaker_render.py`, `tests/unit/test_plan_engine_lines.py`, `tests/integration/local/test_ui_pages_js.py`
- Create: `tests/unit/test_status_serving.py`

**Interfaces:**
- Consumes: Task 3 `docs/spikes/te/v.json` `observability` (namespaces, metric names and dimensions per engine, `series`). Task 10 `engine_doc`, `engine_lines`. `status.status` and `aws.client("cloudwatch")`. The stack's `Reads` statement already allows `cloudwatch:GetMetricData` on `*` (`src/gpubox/bootstrap/gpubox.yaml`).
- Produces: `render.DETAILED: frozenset[str]` (engine families) and `render.METRICS_CONFIG`. `status.SERVING: dict[str, tuple[str, str, str]]` (key to namespace, metric name, kind `histogram` or `gauge`), `status.serving_queries(dep, ic) -> list[dict]` and `status.serving_doc(results) -> dict`. The status doc's `serving` key (`{"source", "window_s", "ttft_s", "itl_s", "waiting", "kv_cache_used"}`). Each value is `{"mean": ..}` or `{"avg": .., "max": ..}`, or absent when there were no samples. `engine_doc`'s `metrics` (`{"detailed": bool, "series": int, "usd_per_copy_hour": float}`). The plan line `metrics:`.
- P6 rebase: status reads go through P6's read-only session as the other status reads do.

- [ ] **Step 1: Write the failing tests.** In `tests/unit/test_sagemaker_render.py`:

```python
def test_detailed_observability_is_on_for_the_engines_spike_v_saw_publish():
    from gpubox.targets.sagemaker.render import DETAILED, METRICS_CONFIG

    vllm = get(deploy_requests(engine_inputs("vllm")), "endpoint-config")
    assert (vllm.get("MetricsConfig") == METRICS_CONFIG) is ("vllm" in DETAILED)
    assert "MetricsConfig" not in get(deploy_requests(inputs()), "endpoint-config")  # Ray: nothing to scrape
    assert METRICS_CONFIG == {"EnableDetailedObservability": True, "MetricPublishFrequencyInSeconds": 60}
```

Create `tests/unit/test_status_serving.py`:

```python
"""vLLM's serving metrics in gpubox status (Task 20): the names are spike V's record, the queries one read-only
GetMetricData call for the last 15 min, and the doc labels its source and leaves out what had no samples."""

import json
from pathlib import Path

from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.status import SERVING, serving_doc, serving_queries

V = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json").read_text())


def test_the_metric_names_are_the_ones_spike_v_saw_published():
    seen = V["observability"]["namespaces"]
    assert ("vllm" in render.DETAILED) is bool(SERVING)
    for namespace, name, _kind in SERVING.values():
        assert name in seen.get(namespace, {}), (namespace, name)


def test_one_query_per_series_scoped_to_the_deployment():
    queries = serving_queries("dep-1a2b3c", "gpubox-dep-1a2b3c")
    assert len({q["Id"] for q in queries}) == len(queries) <= 500  # one GetMetricData call
    for q in queries:
        dims = {d["Value"] for d in q["MetricStat"]["Metric"]["Dimensions"]}
        assert dims & {"gpubox-dep-1a2b3c"}, q
        assert q["MetricStat"]["Period"] == 900 and q["ReturnData"] is True


def test_the_doc_labels_its_source_and_drops_series_without_samples():
    results = [{"Id": q["Id"], "Values": [2.0] if i % 2 == 0 else [], "Timestamps": []}
               for i, q in enumerate(serving_queries("dep-1a2b3c", "gpubox-dep-1a2b3c"))]
    doc = serving_doc(results)
    assert doc["source"].startswith("SageMaker detailed observability") and doc["window_s"] == 900
    assert set(doc) <= {"source", "window_s", "ttft_s", "itl_s", "waiting", "kv_cache_used"}
    assert serving_doc([])["source"] and len(serving_doc([])) == 2  # no samples: the label only
```

and in `tests/unit/test_plan_engine_lines.py`, give `DOC["engine"]` a `"metrics": {"detailed": True, "series": 40, "usd_per_copy_hour": 0.0164}`. Then assert the line `metrics:  SageMaker detailed observability: TTFT, inter-token latency, queue and KV cache in gpubox status; CloudWatch bills its 40 metrics while a copy runs, about $0.0164 per copy-hour`. The consent page's `engineLines` prints the same line, and `test_the_consent_page_prints_the_engine_lines_plan_prints` checks it.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_render.py tests/unit/test_status_serving.py tests/unit/test_plan_engine_lines.py -v`
Expected: `ImportError: cannot import name 'DETAILED'`.

- [ ] **Step 3: Render it.** In `src/gpubox/targets/sagemaker/render.py`:

```python
# SageMaker detailed observability (botocore: CreateEndpointConfig.MetricsConfig) for the engines whose metrics spike V
# saw arrive (docs/spikes/te/v.json `observability`); a DLC's Prometheus path is found automatically. Set at endpoint
# creation: changing it later is an endpoint-config change, which plan refuses as endpoint-change.
DETAILED = frozenset({"vllm"})  # add "tei" if v.json shows TEI's metrics too
METRICS_CONFIG = {"EnableDetailedObservability": True, "MetricPublishFrequencyInSeconds": 60}
```

Then, where render builds the endpoint config, add `if inp.engine.family in DETAILED: config["MetricsConfig"] = dict(METRICS_CONFIG)` before `_named`, so the config's name and the plan hash carry it. If spike V's record shows no metric from any engine, `DETAILED` is empty and `SERVING` is `{}`. The rest of this task then ships only the plan line's absence, and the results doc says why.

- [ ] **Step 4: Read it in `gpubox status`.** In `src/gpubox/targets/sagemaker/status.py`:

```python
WINDOW_S = 900
SOURCE = "SageMaker detailed observability (CloudWatch), the last 15 min"
# key: (namespace, metric name, kind), exactly as spike V recorded them (docs/spikes/te/v.json `observability`);
# tests/unit/test_status_serving.py pins them. A histogram is read as its mean over the window (Sum of its _sum
# series over Sum of its _count series, if the record shows vLLM's histograms published that way; else the
# Average statistic of the one series); a gauge as its Average and Maximum.
SERVING: dict[str, tuple[str, str, str]] = {
    # "ttft_s": ("<namespace>", "<vllm:time_to_first_token_seconds as published>", "histogram"),
    # "itl_s": ("<namespace>", "<vllm:inter_token_latency_seconds as published>", "histogram"),
    # "waiting": ("<namespace>", "<vllm:num_requests_waiting as published>", "gauge"),
    # "kv_cache_used": ("<namespace>", "<vllm:kv_cache_usage_perc as published>", "gauge"),
}
```

Fill the four entries from `v.json`. The implementer copies the names and the dimension `v.json` lists for the IC, and never guesses. Then write `serving_queries(dep, ic)`: one `MetricDataQuery` per series and statistic, `Period` 900, the IC's dimension. Then write the pure function `serving_doc(results)`. It gives the keys above with numbers rounded to 3 places, leaves a key out when its series had no values, and always gives `source` and `window_s`. In `status`, handle a deployment whose plan's engine family is in `DETAILED` and whose state is `serving`. After the describes, inside the same `reads(...)` block, call `res = aws.client("cloudwatch").get_metric_data(MetricDataQueries=serving_queries(dep, n["ic"]), StartTime=now - 900 s, EndTime=now)`. Then set `doc["serving"] = serving_doc(res["MetricDataResults"])`. A failure of that one read leaves `serving` out with `"serving_error": "<code>"`, and never fails status. Task 12's T2 check covers the read itself against the real account, with no stubbed AWS. The tests above cover the pure functions.

- [ ] **Step 5: The plan line and its cost.** In `target.engine_doc`, add `"metrics": {"detailed": engine.family in render.DETAILED, "series": OBS_SERIES, "usd_per_copy_hour": round(OBS_SERIES * CW_METRIC_MONTH_USD / 730, 4)}` for engine deployments. `OBS_SERIES` is `v.json`'s `observability.series` for the engine. `CW_METRIC_MONTH_USD = 0.30` is CloudWatch's list price for a custom metric per month, prorated by the hour. Check the pricing page when you implement this, and record the date in the comment. In `consent.engine_lines` and `consent.html`'s `engineLines`, add this after the TEI line: `metrics:  SageMaker detailed observability: TTFT, inter-token latency, queue and KV cache in gpubox status; CloudWatch bills its {series} metrics while a copy runs, about ${usd} per copy-hour` when `detailed` is true. The plan hashes the `metrics` key with the rest of `engine`, because it changes what the human pays.

- [ ] **Step 6: Run the tests and the gates**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_render.py tests/unit/test_status_serving.py tests/unit/test_plan_engine_lines.py tests/integration/local/test_ui_pages_js.py -v && make lint && make test`
Expected: pass. Task 12's T2 check (`check_chat`) then asserts `("serving" in status) is ("vllm" in render.DETAILED)` on the real deployment, with numbers after its calls.

- [ ] **Step 7: Commit (main session)**

```bash
git add src/gpubox/targets/sagemaker/render.py src/gpubox/targets/sagemaker/status.py \
  src/gpubox/targets/sagemaker/target.py src/gpubox/consent.py src/gpubox/ui/static/consent.html \
  tests/unit/test_sagemaker_render.py tests/unit/test_status_serving.py tests/unit/test_plan_engine_lines.py \
  tests/integration/local/test_ui_pages_js.py
git commit -m "feat(status): vLLM serving metrics from SageMaker detailed observability, with their cost on the plan"
```

---

### Task 12: T2 GPU: vLLM chat, stream, vision, embeddings (LLM and encoder), rerank, ASR, OpenAI SDK

The vLLM preset end to end in the test account. It runs through gpubox's own deploy, its `/r/` proxy with the OpenAI SDK, `gpubox invoke --stream`, the UI's stream branch and the snippets. Then it runs `down` and the verify sweep. One deployment on one ml.g6.xlarge endpoint takes six models in turn, as a user editing gpubox.toml would. Each redeploy recreates the IC on the same endpoint (`render.reconcile`), so the endpoint starts once. The six models are chat, vision chat, an LLM embedder and an encoder embedder on vLLM (decision D1's option). The last two are an LLM reranker with `[engine_args] hf_overrides` and speech to text. The test also measures what plan and consent promise: an update's downtime and the throughput on g6.xlarge's two cores. It also measures 16 concurrent SDK calls, and that vLLM stops generating for a client that left. Mark it `aws_gpu`, because only one GPU test runs at a time (quota `L-D470D954` is 1), and list it in `LONG`.

**Cost per run:** the endpoint runs for about 80 min at $1.1267/h, about $1.50. That is a start of about 10 min, then six IC lifetimes of about 11 min each, then `down`. Each lifetime is staging, IC start (M0 (j): 397 s) and the checks. A slow GPU start (M0 (e): 27 min) takes it to about $2.05. That is the figure in the task table.

**Files:**
- Create: `tests/integration/aws/test_t2_vllm.py`
- Modify: `tests/integration/aws/t2.py` (`T2.retarget`, `proxy`, `page`), `tests/integration/aws/conftest.py` (`LONG`), `src/gpubox/cli.py` (`write_invoke`, factored out of `_init`'s engine branch), `src/gpubox/targets/sagemaker/target.py` (`VLLM_CORES_PENALTY`, `UPDATE_DOWN_MIN["vllm"]`, from this run), `docs/verification.md` (the GPU T2 line, its cost and the measured figures)

**Interfaces:**
- Consumes: Task 10 `T2.init_model`, the vLLM preset, `smoke_checks`. Task 8 `UiServer`, `proxy_key`, `gpubox logs --request-id`. Task 11 `streamed`, `gpubox invoke --stream`, `snippets(..., contract=, port=)`. Task 20 `gpubox status`'s serving metrics. Task 9 `[engine_args] hf_overrides`, `select`. `harness.plan`, `approve_plan`, `harness.emitter`, `t2.standing`, `t2.reap`, `targets.get("sagemaker").apply/teardown`.
- Produces: `T2.retarget(app_dir: Path, model: str, **fields) -> None`. `harness.proxy() -> contextmanager[UiServer]`. `harness.page(srv) -> httpx.Client`, which does the UI's launch token and CSRF handshake as `tests/integration/local/test_ui.py` does it. `cli.write_invoke(app_dir, *, task, engine, dep, mask_token) -> InvokeConfig`. The T2 evidence that Review Focus 1, 2 and 6 hold on the real path. The measured downtime and core penalty that plan prints.

- [ ] **Step 1: Add the harness helpers to `tests/integration/aws/t2.py`.** First move `_init`'s engine branch (Task 10 Step 15) into `cli.write_invoke(app_dir, *, task, engine, dep, mask_token) -> InvokeConfig`. It writes the contract's primary example under `examples/` and returns the `[invoke]` for it: route= first, none for TEI, the example's content type. `_init` then calls it, and its behaviour does not change. In `T2`, beside `init_model`:

```python
    def retarget(self, app_dir: Path, model: str, **fields) -> None:
        """Point a test app at another model, as a user editing gpubox.toml would: init the model into a scratch
        directory (Hub reads only), copy its model, revision, task and app/ (a Ray task's app; none for vLLM and
        TEI) into app_dir, keeping the deployment ID, apply `fields` (engine, engine_args, goal), and then write
        [invoke] and its example for the engine the plan will select with those fields, so the smoke request fits
        the contract plan checks (plan refuses smoke-route or smoke-shape otherwise). The next deploy recreates
        the IC on the same endpoint (render.reconcile)."""
        import shutil

        from gpubox.cli import write_invoke
        from gpubox.config import APP_FILE, load_app, write_app
        from gpubox.contracts.select import select
        from gpubox.detect import detect
        from gpubox.detect.rules import choose_task, staged_bytes

        scratch = self.tmp / f"scratch-{secrets.token_hex(3)}"
        r = self.cli("init", model, "--dir", str(scratch), "--json", timeout=180)
        assert r.returncode == 0, r.stderr.decode()
        new, cfg = load_app(scratch / APP_FILE), load_app(app_dir / APP_FILE)
        cfg.model, cfg.revision, cfg.task = new.model, new.revision, new.task
        cfg.engine_args, cfg.engine = dict(new.engine_args), ""
        for key, value in fields.items():
            setattr(cfg, key, value)
        shutil.rmtree(app_dir / "app", ignore_errors=True)
        if (scratch / "app").is_dir():
            shutil.copytree(scratch / "app", app_dir / "app")
        found = detect(cfg.model, cfg.revision)
        sel = select(found.meta, found.files, choice=choose_task(found.meta, found.files, cfg.task), engine=cfg.engine,
                     goal=cfg.goal, engine_args=cfg.engine_args, weights_bytes=staged_bytes(found.meta))
        mask = str(found.files.tokenizer_config.get("mask_token") or "[MASK]")
        cfg.invoke = write_invoke(app_dir, task=sel.task, engine=sel.engine, dep=cfg.deployment, mask_token=mask) \
            if sel.engine != "ray" else new.invoke
        if sel.engine == "ray":
            shutil.copytree(scratch / "examples", app_dir / "examples", dirs_exist_ok=True)
        write_app(app_dir / APP_FILE, cfg)
```

and at module level:

```python
@contextlib.contextmanager
def proxy() -> Generator[object, None, None]:
    """gpubox ui in this process on a free 127.0.0.1 port, with its /r/ surface and the test HOME's proxy key."""
    from gpubox.ui.server import UiServer

    srv = UiServer(0).start_in_thread()
    try:
        yield srv
    finally:
        srv.stop()


def page(srv) -> httpx.Client:
    """An httpx client holding the page's launch-token cookie and CSRF header, as a browser tab would."""
```

(Write `page` with the same handshake `tests/integration/local/test_ui.py`'s `client(server)` uses. Import it from there if it is importable without side effects.) Add `test_vllm_serves_every_llm_route_then_down_leaves_nothing` to `LONG` in `tests/integration/aws/conftest.py`.

- [ ] **Step 2: Write `tests/integration/aws/test_t2_vllm.py`**

```python
"""T2 GPU (task-endpoints plan Task 12): the vLLM preset through gpubox's deploy, the /r/ proxy with the OpenAI SDK,
gpubox invoke --stream, the UI's stream branch and the snippets, on one ml.g6.xlarge endpoint that takes six models in
turn (chat, vision chat, an LLM embedder, an encoder embedder on vLLM, an LLM reranker, speech to text), then down and
the verify sweep. Prints the measured update downtime and throughput (-s), which docs/verification.md and target.py record.
Cost: about 80 min of ml.g6.xlarge at $1.1267/h, about $1.50; up to about $2.05 with a slow GPU start (M0 (e))."""

import base64
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import openai
import pytest

from gpubox import targets
from gpubox.contracts import catalog
from gpubox.snippets import invocation, snippets
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.target import config_for, deployed_contract
from gpubox.ui.proxy import proxy_key
from tests.integration.aws import t2 as harness

CHAT, VISION = "Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolVLM-256M-Instruct"
EMBED, ENCODER, RERANK = "Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-small-en-v1.5", "Qwen/Qwen3-Reranker-0.6B"
ASR = "openai/whisper-large-v3-turbo"
RERANK_ARGS = {"hf_overrides": {"architectures": ["Qwen3ForSequenceClassification"],
                                "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": True}}
HI = [{"role": "user", "content": "Say hi in one word."}]


def deploy(approve_plan, app_dir) -> dict:
    doc = harness.plan("deploy", app_dir)
    targets.get("sagemaker").apply(doc, approve_plan(doc), harness.emitter(doc["deployment"]))
    return doc


def client(srv, dep) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1", api_key=proxy_key(), max_retries=0,
                         timeout=120)


def check_chat(srv, dep):
    c = client(srv, dep)
    assert [m.id for m in c.models.list()] == [dep, CHAT]
    for name in (dep, CHAT):  # both served names work end to end (Review Focus 1)
        r = c.chat.completions.create(model=name, messages=HI, max_completion_tokens=64)
        assert r.choices[0].message.content
        assert "<think>" not in r.choices[0].message.content  # init proposed the reasoning parser (Task 9)
    with pytest.raises(openai.NotFoundError) as e:
        c.chat.completions.create(model="gpt-4o", messages=HI, max_tokens=8)
    assert e.value.code == "model-not-found"
    with pytest.raises(openai.BadRequestError) as e:  # the container's own 400, restored from the ModelError
        c.chat.completions.create(model=dep, messages=HI, max_tokens=10**9)
    assert e.value.status_code == 400 and "arn:" not in str(e.value)
    chunks = list(c.chat.completions.create(model=dep, messages=HI, max_tokens=32, stream=True))
    assert len(chunks) >= 2 and "".join(ch.choices[0].delta.content or "" for ch in chunks if ch.choices)
    assert c.completions.create(model=dep, prompt="Once upon a time", max_tokens=8).choices[0].text


def check_concurrency_and_throughput(srv, dep) -> float:
    """Review Focus 6: 16 SDK calls at once all succeed; and the aggregate decode rate at concurrency 8 on
    g6.xlarge's two cores (the vllm-cpu-cores warning's number)."""
    c = client(srv, dep)
    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(lambda _: c.chat.completions.create(model=dep, messages=HI, max_tokens=16), range(16)))
    assert all(r.choices[0].message.content for r in got)
    t0 = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(lambda _: c.completions.create(model=dep, prompt="Count:", max_tokens=256,
                                                             extra_body={"ignore_eos": True}), range(8)))
    rate = sum(r.usage.completion_tokens for r in done) / (time.monotonic() - t0)
    print(f"MEASURED vllm c8 tokens/s on g6.xlarge: {rate:.1f}")
    return rate


def check_abandoned_streams(t2, srv, dep):
    """Review Focus 2: a client that breaks out of a stream frees its proxy thread and upstream stream, and vLLM stops
    generating for it (its log's "Aborted request" lines; spike V recorded what it does without the proxy)."""
    c = client(srv, dep)
    baseline = threading.active_count()
    for _ in range(3):
        stream = c.chat.completions.create(model=dep, messages=HI, max_tokens=512, stream=True)
        for n, _chunk in enumerate(stream):
            if n == 1:
                break
        stream.close()
    t0 = time.monotonic()
    for _ in range(10):
        assert c.chat.completions.create(model=dep, messages=HI, max_tokens=4).choices
    assert time.monotonic() - t0 < 120
    deadline = time.monotonic() + 60
    while threading.active_count() > baseline + 2 and time.monotonic() < deadline:
        time.sleep(2)
    assert threading.active_count() <= baseline + 2
    logs = t2.cli("-d", dep, "logs", "--since", "10m", timeout=120)
    assert logs.stdout.count(b"Aborted request") >= 3, "vLLM kept generating for clients that left"


def check_cli_ui_stream_logs_and_status(t2, srv, dep):
    body = json.dumps({"messages": HI, "max_tokens": 16, "stream": True})
    r = t2.cli("-d", dep, "invoke", "--stream", "--data", body, timeout=180)
    assert r.returncode == 0 and b"data: [DONE]" in r.stdout, r.stderr.decode()
    page = harness.page(srv)  # the UI's invoke route streams too (Task 17's branch, measured here)
    ui = page.post(f"/api/d/{dep}/invoke", content=body, timeout=120,
                   headers={"content-type": "application/json", "x-gpubox-custom-attributes": "route=/v1/chat/completions"})
    assert ui.headers["content-type"].startswith("text/event-stream") and b"[DONE]" in ui.content
    code = snippets(invocation(config_for("invoke", dep)), json.dumps({"messages": HI, "max_tokens": 8}),
                    custom_attributes="route=/v1/chat/completions", contract=deployed_contract(dep),
                    port=srv.launch.port)
    run = subprocess.run([sys.executable, "-c", code["openai"]], env=t2.env, capture_output=True, timeout=120)
    assert run.returncode == 0 and b'"choices"' in run.stdout, run.stderr.decode()
    bad = httpx.post(f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1/chat/completions", timeout=120,
                     headers={"authorization": f"Bearer {proxy_key()}"}, json={"model": dep, "messages": HI,
                                                                              "max_tokens": 10**9})
    rid = bad.headers["x-request-id"]
    found = t2.cli("-d", dep, "logs", "--request-id", rid, timeout=120)
    assert found.returncode == 0 and rid in found.stdout.decode()  # the access-log line, then the window's lines
    status = json.loads(t2.cli("-d", dep, "status", "--json", timeout=120).stdout)
    assert ("serving" in status) is ("vllm" in render.DETAILED), status  # Task 20, labelled by its source
    assert "serving_error" not in status


def check_vision(srv, dep):
    c = client(srv, dep)
    png = base64.b64encode(catalog.load().example("image.png")).decode()
    part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}
    r = c.chat.completions.create(model=dep, max_tokens=32, messages=[
        {"role": "user", "content": [{"type": "text", "text": "What colour is the square?"}, part]}])
    assert r.choices[0].message.content
    remote = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    with pytest.raises(openai.BadRequestError) as e:
        c.chat.completions.create(model=dep, max_tokens=8, messages=[{"role": "user", "content": [remote]}])
    assert e.value.code == "remote-url"


def check_embeddings(srv, dep):
    c = client(srv, dep)
    v = c.embeddings.create(model=dep, input=["gpubox deploys models"]).data[0].embedding  # the SDK sends base64
    assert len(v) == 1024 and abs(math.sqrt(sum(x * x for x in v)) - 1) < 0.01
    f = c.embeddings.create(model=dep, input=["x"], encoding_format="float").data[0].embedding
    assert len(f) == 1024
    with pytest.raises(openai.BadRequestError) as e:
        c.embeddings.create(model=dep, input=[[1, 2, 3]])
    assert e.value.code == "unsupported-parameter"
    limit = deployed_contract(dep).route("/v1/embeddings").limits["max_client_batch_size"]  # from the dimension
    with pytest.raises(openai.APIStatusError) as e:
        c.embeddings.create(model=dep, input=["x"] * (limit + 1))
    assert e.value.status_code == 413


def check_encoder_embeddings(srv, dep):
    """D1's option: an encoder on vLLM's pooling runner, OpenAI's route and SDK (spike V's parity test compared its
    vectors to the reference library)."""
    c = client(srv, dep)
    q, near, far = (d.embedding for d in c.embeddings.create(
        model=dep, input=["what does gpubox deploy?", "gpubox deploys models", "a fruit salad recipe"]).data)
    cos = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))  # noqa: E731
    assert len(q) == 384 and cos(q, near) > cos(q, far)


def check_rerank(srv, dep):
    r = httpx.post(f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1/rerank", timeout=120,
                   headers={"authorization": f"Bearer {proxy_key()}"},
                   json={"query": "what is gpubox", "documents": ["a fruit", "a CLI that deploys models"]})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert results[0]["index"] == 1 and results[0]["relevance_score"] > results[1]["relevance_score"]


def check_transcription(srv, dep):
    c = client(srv, dep)
    text = c.audio.transcriptions.create(model=dep, file=("a.wav", catalog.load().example("audio.wav")))
    assert isinstance(text.text, str)  # a 440 Hz tone: the route answers; spike V's real speech checked the words


def timed_swap(t2, approve_plan, app_dir, dep, srv, model, fields) -> tuple[dict, float]:
    """Retarget and redeploy, timing the downtime a caller sees: from the deploy's start (the old IC goes first) to
    the first 200 from the new contract's primary route (the update-downtime warning's number)."""
    t2.retarget(app_dir, model, **fields)
    t0 = time.monotonic()
    doc = deploy(approve_plan, app_dir)
    down_s = time.monotonic() - t0
    assert any(w["code"] == "update-downtime" for w in doc["warnings"])
    return doc, down_s


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one ml.g6.xlarge endpoint; the account's g6 endpoint quota is 1")
def test_vllm_serves_every_llm_route_then_down_leaves_nothing(t2, approve_plan):
    dep, app_dir = t2.init_model("vllm", CHAT)
    prefixes: tuple[str, ...] = ()
    try:
        doc = deploy(approve_plan, app_dir)
        prefixes = harness.blob_prefixes(doc)
        with harness.proxy() as srv:
            check_chat(srv, dep)
            check_concurrency_and_throughput(srv, dep)
            check_abandoned_streams(t2, srv, dep)
            check_cli_ui_stream_logs_and_status(t2, srv, dep)
            downtimes = []
            for model, fields, check, changes in ((VISION, {}, check_vision, True), (EMBED, {}, check_embeddings, True),
                                                  (ENCODER, {"engine": "vllm"}, check_encoder_embeddings, False),
                                                  (RERANK, {"engine_args": RERANK_ARGS}, check_rerank, True),
                                                  (ASR, {"goal": "latency"}, check_transcription, True)):
                doc, down_s = timed_swap(t2, approve_plan, app_dir, dep, srv, model, fields)
                prefixes += harness.blob_prefixes(doc)
                downtimes.append(down_s)
                assert any(w["code"] == "contract-change" for w in doc["warnings"]) is changes  # routes moved or not
                check(srv, dep)
            print(f"MEASURED vllm update downtime s: {[round(d) for d in downtimes]}")
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    finally:
        assert t2.reap(dep, prefixes) == []
```

(The vision swap loses `/v1/completions`. The embedder swap trades chat for `/v1/embeddings`. The encoder swap keeps `/v1/embeddings` on the same engine, so only `update-downtime` appears. The reranker swap trades it for `/v1/rerank` and `/v2/rerank`, and the speech swap for `/v1/audio/transcriptions`. `timed_swap` measures the deploy call's wall time, which includes staging the new weights before the old IC goes. It overstates the downtime a little, and never understates it.)

- [ ] **Step 3: Run it (main session, real AWS)**

Run: `GPUBOX_T2=1 uv run --group dev --group models pytest -m aws tests/integration/aws/test_t2_vllm.py -v -s`, then `make test-aws`'s verify sweep (`uv run --group dev --group spike python -m tests.reaper.reap --verify`).
Expected: 1 passed in about 80 min, and the sweep prints no leftovers. The deploy's own wait retries an `InsufficientInstanceCapacity`. Three in a row is a finding for the human, not a code bug.

- [ ] **Step 4: Record the measured figures.** Read the `MEASURED` lines. Set `target.UPDATE_DOWN_MIN["vllm"]` to the swaps' median downtime in minutes, rounded up. Set `target.VLLM_CORES_PENALTY` to `"<rate> tokens/s at concurrency 8 on 2 cores"`, with spike V's a2 rate beside it where 3 cores placed. Then add this under the T2 section of `docs/verification.md`: "`test_t2_vllm.py` (`aws_gpu`, `LONG`): one ml.g6.xlarge for about 80 min. About $1.50 per run, or up to $2.05 with a slow GPU start. Run it when the vLLM preset, the proxy's stream path or `engines.lock.json`'s vLLM entry changes. Measured on <date>: update downtime <n> min, and <rate> tokens/s at concurrency 8."

- [ ] **Step 5: Commit (main session)**

```bash
git add tests/integration/aws/test_t2_vllm.py tests/integration/aws/t2.py tests/integration/aws/conftest.py \
  src/gpubox/cli.py src/gpubox/targets/sagemaker/target.py docs/verification.md
git commit -m "test(t2): vLLM on a g6 IC: chat, stream, vision, embeddings, rerank, ASR, the proxy, the SDK and down"
```

---

### Task 13: TEI: local container parity (T1) and T2 CPU and GPU

TEI's correctness traps are silent: a wrong pooling, normalization, reranker activation or classifier activation returns plausible numbers. So T1 proves the TEI preset against the reference library first (T1, $0). It runs the pinned CPU image locally, with exactly the env plan renders and the IC's two cores (`docker run --cpus 2`). The vectors of every dense and sparse embedding fixture match the reference within cosine 0.999. The reranker's scores match the reference cross-encoder with a sigmoid. The classifier's `/predict` scores match the Hub library's pipeline (`top_k=None`). T1 also checks TEI's own 422 over its batch limit (Review Focus 3) and its 429 past the in-flight cap. It also takes a first rate. Then T2 runs TEI on a CPU IC, through the proxy and boto3. Where Task 3 kept `tei-cuda`, T2 also runs TEI on a GPU IC with a parity check against the reference. T2 measures on the target the rates (`engine_env.REF_IPS`) that size TEI's batch limit and in-flight cap (Task 10's `tei_sizes`). A burst on the IC shows that the excess gets 429 at once, and that every accepted request ends inside 60 s.

**Cost per run:** T1 $0. T2 CPU: two ml.c6i.xlarge endpoints, about 30 and 20 min, about $0.17. T2 GPU: one ml.g6.xlarge for about 30 min, about $0.56. About $0.73 together. One re-run of the rate test, if the IC's rate moves `REF_IPS["cpu"]`, costs about $0.07 more.

**Files:**
- Create: `tests/integration/containers/__init__.py`, `tests/integration/containers/test_t1_tei_container.py`, `tests/integration/aws/test_t2_tei.py`, `tests/engines_local.py`, `docs/spikes/te/tei-throughput.json` (written by the T1 and T2 tests)
- Modify: `pyproject.toml` (the `container` marker), `Makefile` (`test-containers` with its own coverage file, `test-aws` with the `models` group, `coverage` combines both), `tests/conftest.py` (the `container` marker set from the path, as `unit` and `integration` are), `src/gpubox/targets/sagemaker/engine_env.py` (`REF_RPS`, `REF_BYTES` from the measurement), `tests/unit/test_engine_env.py` (pin them), `tests/integration/aws/conftest.py` (`LONG`), `docs/verification.md` (the T1 engine container tier)

**Interfaces:**
- Consumes: Task 10 `engine_env.tei_env`, `engine_env.tei_sizes`, `REF_IPS`, `REF_BYTES`, `T2.init_model`, `T2.retarget`, `harness.proxy`. Task 9 `select`, `sizing.checkpoint_dtype`. Task 7 `choose_task`, `catalog.load().filled`. Task 6 `configs.read`. `ship.weights.select`. `tests.spike.sm.session`. Task 2 `images.engine("tei-cpu")`, `images.FAMILIES`.
- Produces:
  - `tests/engines_local.py`: `pull(image_uri: str, docker_config: Path) -> None` (read-only ECR login with the identity-pinned RO session into a private `DOCKER_CONFIG`), `weights_dir(repo: str, sha: str, dest: Path) -> Path`, `serve(image: str, env: dict, weights: Path, *, port: int, docker_config: Path, args: tuple[str, ...] = ("serve",), ready_path="/ping", timeout_s=600, cpus: float | None = None) -> contextmanager[str]` (yields `http://<container ip>:<port>`: an `--internal` network, no published ports, removed afterwards), `LONG_TEXT`, `timed(call)`, `inputs_per_second(call, inputs, *, seconds, workers) -> float`, `record_throughput(key, repo, weights_bytes, rate)`, `THROUGHPUT`
  - `docs/spikes/te/tei-throughput.json`: `{"cpu_local" | "cpu" | "gpu": {"model", "weights_bytes", "inputs_per_s", "input", "measured"}}`, the evidence `REF_IPS` is pinned to
  - the `container` tier: `make test-containers` runs `uv run --group dev --group models pytest -m container tests/integration/containers` with `COVERAGE_FILE=build/containers.coverage`, which `make coverage` combines with the others (the T1 tests run gpubox's own `select`, `tei_env` and bundle code in process). The marker is `container: T1 engine containers: Docker and one read-only ECR login, $0`

- [ ] **Step 1: The `models` group** (added in Task 2) holds the reference libraries this task's parity tests import. `make test-containers` (Step 4) runs with it, and so does `make test-aws`. The GPU parity check in Step 6 computes its reference in the test process.

- [ ] **Step 2: Write `tests/engines_local.py`**

```python
"""Pinned engine images run locally for T1 (task-endpoints plan Tasks 13 and 16): pulled with a read-only ECR login
into a private DOCKER_CONFIG (your own ~/.docker is never written), the model's files at /opt/ml/model, on an
--internal Docker network with no published ports (nothing reachable from outside this machine). The host reaches
the container by its bridge IP (Linux)."""

from __future__ import annotations

import base64
import contextlib
import json
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from huggingface_hub import hf_hub_download

from gpubox.detect.hub import fetch
from gpubox.ship.weights import select
from tests.spike import sm

if TYPE_CHECKING:
    from collections.abc import Generator

DOCKER = shutil.which("docker") or "docker"  # a full path: no PATH lookup in the child (ruff S607)


def docker(*args: str, config: Path, timeout: float = 1800, check: bool = True) -> str:
    env = {"DOCKER_CONFIG": str(config), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    return subprocess.run([DOCKER, *args], capture_output=True, text=True, timeout=timeout, check=check,
                          env=env).stdout.strip()


def pull(image_uri: str, docker_config: Path) -> None:
    """A read-only ECR login with the identity-pinned read-only session (tests.spike.sm: the AWS config and
    credentials files tests.testenv resolves, GPUBOX_AWS_CONFIG_FILE first), into a private DOCKER_CONFIG."""
    registry = image_uri.split("/", 1)[0]
    account = registry.split(".")[0]
    ecr = sm.session(read_only=True).client("ecr")
    data = ecr.get_authorization_token(registryIds=[account])["authorizationData"][0]
    user, password = base64.b64decode(data["authorizationToken"]).decode().split(":", 1)
    docker_config.mkdir(parents=True, exist_ok=True)
    subprocess.run([DOCKER, "login", "--username", user, "--password-stdin", registry], input=password, text=True,
                   check=True, capture_output=True, env={"DOCKER_CONFIG": str(docker_config), "PATH": "/usr/bin:/bin"})
    docker("pull", image_uri, config=docker_config, timeout=3600)


def weights_dir(repo: str, sha: str, dest: Path) -> Path:
    """The files plan stages for the model (ship.weights.select), at the pinned sha: /opt/ml/model's contents."""
    meta = fetch(repo, sha)
    for name, _size in select(meta.files):
        hf_hub_download(repo, name, revision=sha, local_dir=dest)
    return dest


@contextlib.contextmanager
def serve(image: str, env: dict, weights: Path, *, port: int, docker_config: Path, args: tuple[str, ...] = ("serve",),
          ready_path: str = "/ping", timeout_s: float = 600, cpus: float | None = None) -> Generator[str, None, None]:
    net, name = f"gpubox-t1-{secrets.token_hex(3)}", f"gpubox-t1-{secrets.token_hex(3)}"
    docker("network", "create", "--internal", net, config=docker_config)
    try:
        flags = [f"--env={k}={v}" for k, v in env.items()] + ([f"--cpus={cpus}"] if cpus else [])
        docker("run", "-d", "--name", name, "--network", net, "-v", f"{weights}:/opt/ml/model:ro", *flags, image,
               *args, config=docker_config)
        try:
            info = json.loads(docker("inspect", name, config=docker_config))[0]
            ip = info["NetworkSettings"]["Networks"][net]["IPAddress"]
            base, deadline = f"http://{ip}:{port}", time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                with contextlib.suppress(httpx.HTTPError):
                    if httpx.get(base + ready_path, timeout=5).status_code == 200:
                        break
                if docker("inspect", "-f", "{{.State.Running}}", name, config=docker_config) != "true":
                    raise RuntimeError("the engine container exited:\n" + docker("logs", name, config=docker_config,
                                                                                  check=False)[-3000:])
                time.sleep(3)
            else:
                raise TimeoutError(f"{image} wasn't ready in {timeout_s} s")
            yield base
        finally:
            docker("rm", "-f", name, config=docker_config, check=False)
    finally:
        docker("network", "rm", net, config=docker_config, check=False)
```

- [ ] **Step 3: Write `tests/integration/containers/test_t1_tei_container.py`** (and an empty `tests/integration/containers/__init__.py`)

```python
"""TEI's pinned CPU image locally (task-endpoints plan Task 13, T1, $0): the env plan renders and the files plan
stages, on the IC's two cores (--cpus 2); every TEI route's catalog example; parity with the reference libraries for
dense and sparse embeddings, reranking and classification; the engine's own 422 over its batch limit (Review Focus
3) and 429 past its in-flight cap; and a first rate for engine_env.REF_IPS (T2 measures the one it is pinned to).
Read-only AWS: one ecr:GetAuthorizationToken."""

import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from gpubox.contracts import catalog, sizing
from gpubox.contracts.select import select
from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import choose_task, staged_bytes
from gpubox.targets.sagemaker import images
from gpubox.targets.sagemaker.engine_env import tei_env
from tests import engines_local

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]
CAT = catalog.load()
CPUS = 2  # render.CPU_IC's NumberOfCpuCoresRequired: the IC's reservation, a hard CFS quota (PS3)


@pytest.fixture(scope="module")
def docker_config(tmp_path_factory):
    path = tmp_path_factory.mktemp("docker")
    engines_local.pull(images.engine("tei-cpu").uri, path)
    return path


def served(repo, tmp_path, docker_config):
    """The fixture's selection, the env plan renders for it, its staged files, and the container serving them."""
    sha = FIXTURES[repo]["sha"]
    meta = fetch(repo, sha)
    files, size = read(meta), staged_bytes(meta)
    sel = select(meta, files, choice=choose_task(meta, files), weights_bytes=size)
    assert sel.engine == "tei", sel
    env = tei_env(sel, args={}, weights_bytes=size, dtype=sizing.checkpoint_dtype(files.config))
    weights = engines_local.weights_dir(repo, sha, tmp_path / "w")
    ctx = engines_local.serve(images.engine("tei-cpu").uri, env, weights, port=8080, docker_config=docker_config,
                              cpus=CPUS)
    return sel, env, weights, ctx


def example_ok(base, sel) -> None:
    """The route's catalog example, as the snippets and the UI send it, answers 200."""
    example = json.loads(CAT.filled(CAT.contract(sel.task, "tei", deployment="d").primary.example))
    r = httpx.post(base + "/invocations", json=example, timeout=60)
    assert r.status_code == 200, r.text


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


@pytest.mark.parametrize("repo", ["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2"])
def test_dense_embeddings_match_the_reference(repo, tmp_path, docker_config):
    from sentence_transformers import SentenceTransformer

    sel, _env, weights, ctx = served(repo, tmp_path, docker_config)
    with ctx as base:
        example_ok(base, sel)
        got = httpx.post(base + "/invocations", json={"inputs": TEXTS}, timeout=60).json()
    want = SentenceTransformer(str(weights), device="cpu").encode(TEXTS)
    assert all(cosine(g, w) >= 0.999 for g, w in zip(got, want.tolist(), strict=True))


def test_sparse_embeddings_match_the_reference(tmp_path, docker_config):
    from sentence_transformers import SparseEncoder

    sel, _env, weights, ctx = served("prithivida/Splade_PP_en_v1", tmp_path, docker_config)
    assert sel.pooling == "splade"
    with ctx as base:
        example_ok(base, sel)
        got = httpx.post(base + "/invocations", json={"inputs": TEXTS[:1]}, timeout=60).json()[0]
    ref = SparseEncoder(str(weights), device="cpu").encode(TEXTS[:1], convert_to_sparse_tensor=False)[0]
    top = lambda pairs: {i for i, _ in sorted(pairs, key=lambda p: -p[1])[:20]}  # noqa: E731
    got_pairs = [(t["index"], t["value"]) for t in got]
    ref_pairs = [(int(i), float(v)) for i, v in enumerate(ref.tolist()) if v] if hasattr(ref, "tolist") else list(ref.items())
    assert len(top(got_pairs) & top(ref_pairs)) >= 18


def test_rerank_scores_match_the_reference_cross_encoder(tmp_path, docker_config):
    import torch
    from sentence_transformers import CrossEncoder

    sel, _env, weights, ctx = served("cross-encoder/ms-marco-MiniLM-L6-v2", tmp_path, docker_config)
    with ctx as base:
        example_ok(base, sel)
        got = httpx.post(base + "/invocations", json={"query": "what is gpubox", "texts": TEXTS}, timeout=60).json()
    ref = CrossEncoder(str(weights), device="cpu", activation_fn=torch.nn.Sigmoid()).predict(
        [("what is gpubox", t) for t in TEXTS])
    for item in got:
        assert abs(item["score"] - float(ref[item["index"]])) < 1e-3


def test_classifier_scores_match_the_hub_pipeline(tmp_path, docker_config):
    """TEI's /predict softmaxes a single-label classifier (core/src/infer.rs), as the Hub library's pipeline does with
    top_k=None: the same labels, the same scores (a multi-label model never reaches TEI: Task 9's select)."""
    from transformers import pipeline

    repo = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    sel, _env, weights, ctx = served(repo, tmp_path, docker_config)
    assert sel.task == "text-classification"
    with ctx as base:
        example_ok(base, sel)
        got = [httpx.post(base + "/invocations", json={"inputs": t}, timeout=60).json() for t in TEXTS]
    ref = pipeline("text-classification", model=str(weights), device="cpu", top_k=None)(TEXTS)
    for g, r in zip(got, ref, strict=True):
        want = {p["label"]: p["score"] for p in r}
        assert {p["label"] for p in g} == set(want)
        assert all(abs(p["score"] - want[p["label"]]) < 1e-3 for p in g)


def test_over_the_batch_limit_is_the_engines_own_422(tmp_path, docker_config):
    """TEI 1.9.4 maps a batch over MAX_CLIENT_BATCH_SIZE to Validation, which it answers as 422
    (router/src/http/server.rs), with its own message: the status gpubox gives back, never a 413 of its own."""
    _sel, env, _weights, ctx = served("BAAI/bge-small-en-v1.5", tmp_path, docker_config)
    limit = int(env["MAX_CLIENT_BATCH_SIZE"])
    with ctx as base:
        r = httpx.post(base + "/invocations", json={"inputs": ["x"] * (limit + 1)}, timeout=60)
    assert r.status_code == 422 and r.json()["error_type"] == "Validation"
    assert f"maximum allowed batch size {limit}" in r.json()["error"]


def test_a_first_rate_and_a_burst_past_the_cap_is_429_at_once(tmp_path, docker_config):
    """Inputs per second at the maximum length on 2 cores ("cpu_local" in docs/spikes/te/tei-throughput.json: the
    first value for REF_IPS; T2 measures "cpu" on the IC). Then 1.5x MAX_CONCURRENT_REQUESTS inputs at once: TEI
    takes a permit per input, so the excess is its own 429 Overloaded within seconds, and an accepted request waits
    about the queued inputs over the rate (the model engine_env.tei_sizes sizes by)."""
    repo = "BAAI/bge-small-en-v1.5"
    _sel, env, _weights, ctx = served(repo, tmp_path, docker_config)
    batch, cap = int(env["MAX_CLIENT_BATCH_SIZE"]), int(env["MAX_CONCURRENT_REQUESTS"])
    body = {"inputs": [engines_local.LONG_TEXT] * batch}
    with ctx as base, httpx.Client(timeout=900) as c:
        url = base + "/invocations"
        assert c.post(url, json=body).status_code == 200  # warm
        rate = engines_local.inputs_per_second(lambda: c.post(url, json=body).status_code == 200, batch, seconds=30,
                                               workers=max(1, min(4, cap // batch)))
        k = -(-cap * 3 // (2 * batch))
        with ThreadPoolExecutor(k) as pool:
            results = list(pool.map(lambda _: engines_local.timed(lambda: c.post(url, json=body)), range(k)))
    engines_local.record_throughput("cpu_local", repo, staged_bytes(fetch(repo, FIXTURES[repo]["sha"])), rate)
    busy = [(r, s) for r, s in results if r.status_code == 429]
    accepted = [s for r, s in results if r.status_code == 200]
    assert busy and all(r.json()["error_type"] == "Overloaded" and s < 5 for r, s in busy)
    assert accepted and len(accepted) + len(busy) == k
    assert max(accepted) <= 1.3 * cap / rate + 5
```

(If the reference library's sparse output type differs from both shapes the test reads, take the version's documented accessor. The comparison stays top-20 overlap ≥ 18. The 422 and 429 bodies are TEI 1.9.4's `ErrorResponse`, with `error` and `error_type` as the variant name. If the run shows other values, that is a finding about the pin. Record it in the results doc and assert what the engine returns.)

Add to `tests/engines_local.py`:

```python
LONG_TEXT = "gpubox deploys models to your own account " * 120  # past 512 tokens: AUTO_TRUNCATE cuts at the maximum
THROUGHPUT = Path(__file__).resolve().parents[1] / "docs/spikes/te/tei-throughput.json"


def timed(call: Callable[[], T]) -> tuple[T, float]:
    start = time.monotonic()
    out = call()
    return out, time.monotonic() - start


def inputs_per_second(call: Callable[[], bool], inputs: int, *, seconds: float, workers: int) -> float:
    """Inputs per second with `workers` calls of `inputs` inputs each in flight, for about `seconds`; `call` returns
    whether it succeeded (a failed call counts nothing)."""
    done, start = 0, time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        while time.monotonic() - start < seconds:
            done += inputs * sum(pool.map(lambda _: call(), range(workers)))
    return done / (time.monotonic() - start)


def record_throughput(key: str, repo: str, weights_bytes: int, rate: float) -> None:
    """One measured TEI rate into docs/spikes/te/tei-throughput.json (no account information: a model, its staged
    bytes, the rate, the date), the evidence tests/unit/test_engine_env.py pins REF_IPS to."""
    THROUGHPUT.parent.mkdir(parents=True, exist_ok=True)
    with (Path(tempfile.gettempdir()) / "gpubox-tei-throughput.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # the CPU and GPU T2 tests write it from parallel workers
        data = json.loads(THROUGHPUT.read_text()) if THROUGHPUT.exists() else {}
        data[key] = {"model": repo, "weights_bytes": weights_bytes, "inputs_per_s": round(rate, 3),
                     "input": "maximum length (truncated at 512 tokens)", "measured": time.strftime("%Y-%m-%d")}
        THROUGHPUT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
```

(imports: `import fcntl`, `import tempfile`, `from collections.abc import Callable`, `from concurrent.futures import ThreadPoolExecutor`, `from typing import TypeVar`, `T = TypeVar("T")`.)

- [ ] **Step 4: The container tier.** In `tests/conftest.py`, beside `SUITES`, add `TIERS = {"container": TESTS / "integration" / "containers"}  # docs/verification.md, T1 engine containers` and, in `pytest_collection_modifyitems`, mark each item under a tier's root with that tier, the way the code marks the suites. In `pyproject.toml`'s markers add `"container: under tests/integration/containers: T1 engine containers: the pinned engine image in local Docker, the Hub and one read-only ECR login, $0 (set from the path by tests/conftest.py)"`. In the `Makefile`:

```make
COV_CONTAINERS := build/containers.coverage
# T1 engine containers (docs/verification.md): local Docker, the Hub and one read-only ECR login; serial (each test owns
# the host's cores while it measures), with the reference libraries of the models group.
CONTAINERS := uv run --group dev --group models pytest -m container tests/integration/containers

test-containers:
	COVERAGE_FILE=$(COV_CONTAINERS) $(CONTAINERS) $(COV) --cov-report=term-missing
```

Add `test-containers` to `.PHONY`, to `help` ("test-containers   integration/containers: pinned engine images in local Docker (T1, $0; needs Docker)") and to `test-integration`. Give `AWS` the models group (`uv run --group dev --group spike --group models`). In `coverage`, run `COVERAGE_FILE=$(COV_CONTAINERS) $(CONTAINERS) $(COV) --cov-report=` after the hub line. Add `$(COV_CONTAINERS)` to both `coverage combine` lines, so the containers' in-process `select`, `tei_env` and `engines_local` calls count.

- [ ] **Step 5: Run T1 and take the first rate**

Run: `make test-containers`
Expected: 8 passed in about 15 min, and `docs/spikes/te/tei-throughput.json` has `cpu_local`. That time is the image pull once, then each model's start, and about 2 min for the rate test. A parity failure is a finding: the pooling, normalization or activation that plan renders differs from the model's own. Fix the rule in Task 9's `select`, never the tolerance. Then set `engine_env.REF_IPS["cpu"]` to 0.9 x `cpu_local.inputs_per_s` x `cpu_local.weights_bytes` / `REF_BYTES`. A workstation's core is usually faster than the IC's, and T2 corrects the value. Then run `uv run --group dev pytest tests/unit/test_engine_env.py -q`.

- [ ] **Step 6: Write `tests/integration/aws/test_t2_tei.py`**

```python
"""T2 (task-endpoints plan Task 13): TEI on a CPU IC (an embedder, then a reranker on the same endpoint), the rate
on the IC that engine_env.REF_IPS is pinned to with a burst past the in-flight cap, and, where the lock has TEI's
CUDA image, a GPU IC with parity against the reference and its rate; through the /r/ proxy and boto3, with the
engine's own 422 restored from the ModelError. Cost: ml.c6i.xlarge about 30 + 20 min ($0.17) and ml.g6.xlarge about
30 min ($0.56)."""

import json
import math
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from gpubox import targets
from gpubox.config import APP_FILE, load_app, load_user
from gpubox.detect.hub import fetch
from gpubox.detect.rules import staged_bytes
from gpubox.invoke.sagemaker import invoke_deployment
from gpubox.targets.sagemaker import images
from gpubox.targets.sagemaker.engine_env import REF_BYTES, REF_IPS
from gpubox.ui.proxy import proxy_key
from tests import engines_local
from tests.integration.aws import t2 as harness

TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]


def deploy(approve_plan, app_dir) -> dict:
    doc = harness.plan("deploy", app_dir)
    targets.get("sagemaker").apply(doc, approve_plan(doc), harness.emitter(doc["deployment"]))
    return doc


def model_env(doc: dict) -> dict:
    return next(r["request"] for r in doc["requests"] if r["kind"] == "model")["PrimaryContainer"]["Environment"]


def post(srv, dep, path, body) -> httpx.Response:
    return httpx.post(f"http://127.0.0.1:{srv.launch.port}/r/{dep}{path}", json=body, timeout=120,
                      headers={"authorization": f"Bearer {proxy_key()}"})


def down(t2, approve_plan, app_dir, dep, prefixes) -> None:
    doc = harness.plan("down", app_dir)
    rec = targets.get("sagemaker").teardown(doc, approve_plan(doc), harness.emitter(dep))["receipt"]
    assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []


def rate_on(srv, dep, env) -> float:
    batch = int(env["MAX_CLIENT_BATCH_SIZE"])
    body = {"inputs": [engines_local.LONG_TEXT] * batch}
    assert post(srv, dep, "/embed", body).status_code == 200  # warm
    workers = max(1, min(4, int(env["MAX_CONCURRENT_REQUESTS"]) // batch))
    return engines_local.inputs_per_second(lambda: post(srv, dep, "/embed", body).status_code == 200, batch,
                                           seconds=60, workers=workers)


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


@pytest.mark.aws
def test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3(t2, approve_plan):
    dep, app_dir = t2.init_model("tei", "BAAI/bge-small-en-v1.5")
    prefixes: tuple[str, ...] = ()
    try:
        doc = deploy(approve_plan, app_dir)
        prefixes = harness.blob_prefixes(doc)
        assert (doc["engine"]["family"], doc["instance_type"]) == ("tei", "ml.c6i.xlarge")
        limit = int(model_env(doc)["MAX_CLIENT_BATCH_SIZE"])
        assert doc["contract"]["routes"][0]["limits"]["max_client_batch_size"] == limit
        with harness.proxy() as srv:
            r = post(srv, dep, "/embed", {"inputs": ["gpubox deploys models"]})
            assert r.status_code == 200 and len(r.json()[0]) == 384
            assert post(srv, dep, "/v1/embeddings", {"input": ["x"]}).json()["error"]["code"] == "unknown-route"
            big = post(srv, dep, "/embed", {"inputs": ["x"] * (limit + 1)})  # Review Focus 3: TEI's own 422, restored
            assert big.status_code == 422 and big.json()["error_type"] == "Validation"
        reply = invoke_deployment(dep, json.dumps({"inputs": "hi"}).encode(), route=None, user=load_user(),
                                  region=harness.REGION, account=harness.ACCOUNT, custom_attributes="")
        assert reply.status == 200 and len(json.loads(reply.body)[0]) == 384
        t2.retarget(app_dir, "cross-encoder/ms-marco-MiniLM-L6-v2")
        doc = deploy(approve_plan, app_dir)
        prefixes += harness.blob_prefixes(doc)
        assert any(w["code"] == "contract-change" for w in doc["warnings"])
        with harness.proxy() as srv:
            ranked = post(srv, dep, "/rerank", {"query": "what is gpubox", "texts": ["a fruit", "a CLI that deploys"]})
            assert ranked.status_code == 200 and ranked.json()[0]["index"] == 1
        down(t2, approve_plan, app_dir, dep, prefixes)
    finally:
        assert t2.reap(dep, prefixes) == []


@pytest.mark.aws
def test_tei_on_cpu_rate_and_overload_on_the_ic(t2, approve_plan):
    """The rate REF_IPS["cpu"] is pinned to, on the IC with plan's env (inputs per second at the maximum length),
    then 1.5x the in-flight cap at once through the proxy: the excess is TEI's own 429 within seconds, through
    SageMaker's ModelError and the proxy's restore, and every accepted request ends inside the 60 s reply cap."""
    repo = "BAAI/bge-small-en-v1.5"
    dep, app_dir = t2.init_model("tei-rate", repo)
    prefixes: tuple[str, ...] = ()
    try:
        doc = deploy(approve_plan, app_dir)
        prefixes = harness.blob_prefixes(doc)
        env = model_env(doc)
        batch, cap = int(env["MAX_CLIENT_BATCH_SIZE"]), int(env["MAX_CONCURRENT_REQUESTS"])
        size = staged_bytes(fetch(repo, load_app(app_dir / APP_FILE).revision))
        with harness.proxy() as srv:
            rate = rate_on(srv, dep, env)
            engines_local.record_throughput("cpu", repo, size, rate)
            want = rate * size / REF_BYTES
            assert 0.75 * want <= REF_IPS["cpu"] <= 1.1 * want, f"set engine_env.REF_IPS['cpu'] = {want:.2f}, re-run"
            body = {"inputs": [engines_local.LONG_TEXT] * batch}
            k = -(-cap * 3 // (2 * batch))
            with ThreadPoolExecutor(k) as pool:
                results = list(pool.map(lambda _: engines_local.timed(lambda: post(srv, dep, "/embed", body)),
                                        range(k)))
        busy = [(r, s) for r, s in results if r.status_code == 429]
        accepted = [s for r, s in results if r.status_code == 200]
        assert busy and all(r.json()["error_type"] == "Overloaded" and s < 10 for r, s in busy)
        assert accepted and len(accepted) + len(busy) == k and max(accepted) < 60
        down(t2, approve_plan, app_dir, dep, prefixes)
    finally:
        assert t2.reap(dep, prefixes) == []


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one ml.g6.xlarge endpoint; the account's g6 endpoint quota is 1")
@pytest.mark.skipif("gpu" not in images.FAMILIES["tei"], reason="Task 3 found TEI's CUDA image unusable on an IC")
def test_tei_on_gpu_matches_the_reference_with_the_throughput_goal(t2, approve_plan):
    from sentence_transformers import SentenceTransformer

    repo = "sentence-transformers/all-MiniLM-L6-v2"
    dep, app_dir = t2.init_model("tei-gpu", repo, goal="throughput")
    prefixes: tuple[str, ...] = ()
    try:
        doc = deploy(approve_plan, app_dir)
        prefixes = harness.blob_prefixes(doc)
        assert (doc["engine"]["accelerator"], doc["instance_type"]) == ("gpu", "ml.g6.xlarge")
        env = model_env(doc)
        assert env["DTYPE"] == "float32"  # a float32 checkpoint: never TEI's CUDA default float16
        revision = load_app(app_dir / APP_FILE).revision
        with harness.proxy() as srv:
            got = post(srv, dep, "/embed", {"inputs": TEXTS}).json()
            rate = rate_on(srv, dep, env)
        engines_local.record_throughput("gpu", repo, staged_bytes(fetch(repo, revision)), rate)
        want = SentenceTransformer(repo, revision=revision, device="cpu").encode(TEXTS)
        assert all(cosine(g, w) >= 0.999 for g, w in zip(got, want.tolist(), strict=True))
        down(t2, approve_plan, app_dir, dep, prefixes)
    finally:
        assert t2.reap(dep, prefixes) == []
```

Add `test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3` and `test_tei_on_gpu_matches_the_reference_with_the_throughput_goal` to `LONG` in `tests/integration/aws/conftest.py`.

- [ ] **Step 7: Run T2 (main session, real AWS)**

Run: `GPUBOX_T2=1 uv run --group dev --group spike --group models pytest -m aws tests/integration/aws/test_t2_tei.py -v -n 3 --dist loadgroup`, then the verify sweep (`uv run --group dev --group spike python -m tests.reaper.reap --verify`).
Expected: 3 passed, or the GPU one skipped when Task 3 removed `tei-cuda`. No leftovers. `docs/spikes/te/tei-throughput.json` has `cpu` and, with `tei-cuda`, `gpu`. If the rate test names another `REF_IPS["cpu"]`, set it and re-run that test alone (`-k rate_and_overload`, about $0.07). Set `REF_IPS["gpu"]` from `gpu` the same way (rate x weights_bytes / REF_BYTES). The GPU test does not need a re-run, because the burst behaviour is the engine's and the CPU run proves it. If SageMaker answers the container's 429 as something other than a `ModelError` with `OriginalStatusCode` 429, the burst assertion names it. Record it in the results doc and in Task 8's restore table before you change the assertion.

- [ ] **Step 8: Pin the rates.** Add to `tests/unit/test_engine_env.py`:

```python
THROUGHPUT = Path(__file__).resolve().parents[2] / "docs/spikes/te/tei-throughput.json"


def test_the_tei_rates_are_task_13s_measurements_on_the_target():
    """REF_IPS is what Task 13's T2 measured on the IC (cpu) and on ml.g6.xlarge (gpu), scaled to REF_BYTES, never
    more than 10% above it (an overestimate queues past the 60 s reply cap) nor 25% below."""
    data = json.loads(THROUGHPUT.read_text())
    for acc in ("cpu", "gpu"):
        if acc not in data:
            assert acc == "gpu" and "gpu" not in images.FAMILIES["tei"], f"run Task 13's T2 TEI tests: no {acc} rate"
            continue
        m = data[acc]
        want = m["inputs_per_s"] * m["weights_bytes"] / REF_BYTES
        assert 0.75 * want <= REF_IPS[acc] <= 1.1 * want, acc
```

(imports: `from pathlib import Path`, `from gpubox.targets.sagemaker import images`.) Change `REF_IPS`'s comment to name the evidence: `# Task 13's T2 rates (docs/spikes/te/tei-throughput.json)`. Run: `uv run --group dev pytest tests/unit/test_engine_env.py -q`.

- [ ] **Step 9: Document the engine container tier.** In `docs/verification.md` add: "T1 engine containers (`tests/integration/containers`, marker `container`, `make test-containers`): the pinned engine image in local Docker with plan's env and the IC's CPU reservation (`--cpus`). It runs on an `--internal` network with no published ports. It uses the reference libraries of the `models` group. It uses the RO profile for one `ecr:GetAuthorizationToken`. Serial, $0, with its own coverage file that `make coverage` combines." Also add the T2 TEI lines with their costs (CPU about $0.17, GPU about $0.56). Also record that `docs/spikes/te/tei-throughput.json` holds the rates that pin `REF_IPS`. Re-measure them when the TEI pin or the CPU IC changes.

- [ ] **Step 10: Run the gates and commit (main session)**

Run: `make lint && make test`

```bash
git add pyproject.toml Makefile tests/conftest.py tests/engines_local.py tests/integration/containers \
  tests/integration/aws/test_t2_tei.py tests/integration/aws/conftest.py src/gpubox/targets/sagemaker/engine_env.py \
  tests/unit/test_engine_env.py docs/spikes/te/tei-throughput.json docs/verification.md
git commit -m "test(tei): pinned TEI image parity, 422 and 429 (T1), measured rates pinned, TEI on CPU and GPU ICs (T2)"
```

---

### Task 14: The Ray contract runtime (`gpubox_serve`)

The request path every Ray app shares (study 6.2), written once. `init` copies it into each app as `app/gpubox_serve/` (Task 15). It takes the route from the URL path, else from SageMaker's CustomAttributes, else the primary route. It holds the contract's allowlist on the exact decoded path. It checks the body cap, the media type, the vendored schema and the route's limits before the model runs. It decodes image, audio and multipart bodies, and it fetches no URL. It writes the route family's error bodies and holds a reply cap. It loads honestly in the replica constructor and retries the load with a backoff. For a failure a restart can fix, it restarts the replica a bounded number of times. It runs one model call at a time on one model thread. That thread's torch threads are the IC's reserved cores (PS4). It has a hook for Serve's dynamic batching. It writes one log line per error with SageMaker's InferenceId, so `gpubox logs --request-id` finds it. It imports stdlib, starlette, jsonschema, numpy, Pillow and soundfile only, all in the pinned Ray image (spike A). It uses relative imports only. The Ray decorator and `bind()` stay in the app's `deployment.py`, so the runtime is a plain ASGI handler that the unit tests serve in process.

**Files:**
- Create: `src/gpubox/serve_runtime/ingress.py`, `src/gpubox/serve_runtime/loading.py`, `src/gpubox/serve_runtime/media.py`, `src/gpubox/serve_runtime/multipart.py`, `tests/unit/test_serve_runtime.py`, `tests/unit/test_serve_media.py`
- Modify: `src/gpubox/invoke/sagemaker.py` (`LOAD_FAILED` reads every family's body. A loading Ray copy answers `timeout`, which the smoke waits on), `tests/unit/test_invoke_classify.py`, `src/gpubox/targets/sagemaker/target.py` (warning `scale-out-errors`), `pyproject.toml` (`numpy`, `pillow`, `soundfile` in `dev`)

**Interfaces:**
- Consumes: Task 1 `routes.normalize`, `route_of`. Task 7 `Contract`, `RouteSpec`, `accepts`, `media_type`, `envelope`, `family_of`, `ContractError`, `SchemaStore`. Task 4 `docs/spikes/te/r.json` (`r1`, `r2.start_errors`, `r2.scale_out_errors`, `headers_seen`).
- Produces:
  - `ingress.MAX_BODY`, `ingress.Call(route, body, content_type, doc=None, form={}, attrs="", inference_id="")` with `.image()`, `.audio(target_sr=None)`. `ingress.Reply(body, content_type=None, status=200, headers={})`. `ingress.Runtime` with `Runtime.from_app(app_dir: Path, *, load, predict=None, handlers=None, weights="", batch=None, threads=None, **load_opts) -> Runtime`, `async handle(request) -> Response`, `async run(fn, *args)` (on the model thread), `.loaded`, `.threads`, `check_health() -> None`, `close()`. `ingress.check_limits(spec, doc) -> None` (batch, labels, `max_input_length`, and question answering's `max_question_length`/`max_context_length`). `ingress.THREADS_ENV = "GPUBOX_CPUS"`, `ingress.INFERENCE_ID_HEADER`
  - `loading.Loaded(load, weights, *, run=..., attempts=3, backoff_s=(10, 30), restart_after_s=300, max_restarts=2, state_dir="/tmp")` with `.model`, `.error`, `.retryable`, `.attempts`, `.load_s`, `.restarts()`, `.note_failure(e)`, `.check_health()`. `loading.PermanentLoadError`. `loading.PERMANENT`
  - `invoke.sagemaker.STILL_STARTING` (what a loading Ray copy answers, classified `timeout`)
  - `media.refuse_remote(doc) -> None`, `media.media_bytes(call) -> tuple[bytes, str]`, `media.image_of(call)`, `media.audio_of(call, target_sr=None) -> tuple[numpy.ndarray, int]`, `media.resample(samples, sr, target) -> numpy.ndarray`, `media.MAX_PIXELS`
  - `multipart.Part(name, filename, content_type, data)`, `multipart.parse(body, content_type) -> dict[str, Part]`, `multipart.MAX_PARTS = 16`
  - error codes: `bad-route` 400, `unknown-route` 404, `load-failed` 500 (with `x-should-retry: false`), `body-too-large` 413, `unsupported-media-type` 415, `bad-json` 400, `invalid-request` 400, `too-many-inputs` 413, `too-many-labels` 400, `input-too-long` 400, `remote-url` 400, `bad-media` 400, `audio-too-long` 413, `bad-multipart` 400, `too-many-parts` 413, `not-implemented` 501, `predict-failed` 500, `response-too-large` 413

- [ ] **Step 1: Add the media libraries to the dev group.** In `pyproject.toml`'s `dev` group add `"numpy>=2"`, `"pillow>=11"`, `"soundfile>=0.13"` (the Ray image has all three, and the unit tests decode real images and audio with them). Run `uv lock`.

- [ ] **Step 2: Write the failing test `tests/unit/test_serve_runtime.py`**: the runtime as a real ASGI app in process, with a toy model:

```python
"""The Ray contract runtime's request path (study 6.2), served in process as a real Starlette app: routing, the
allowlist, the checks before the model runs, error bodies per family, honest loading and the reply cap."""

import json
import shutil
from importlib import resources
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from gpubox.contracts import catalog
from gpubox.serve_runtime.ingress import MAX_BODY, Reply, Runtime

SCHEMAS = Path(str(resources.files("gpubox.contracts").joinpath("schemas")))


def app_dir(tmp_path: Path, task: str = "text-classification", extra: tuple[str, ...] = ()) -> Path:
    contract = catalog.load().contract(task, "ray", deployment="dep-1a2b3c", extra_routes=extra)
    (tmp_path / "contract.json").write_text(json.dumps(contract.to_dict()))
    shutil.copytree(SCHEMAS, tmp_path / "schemas")
    return tmp_path


def client(rt: Runtime) -> TestClient:
    return TestClient(Starlette(routes=[Route("/{path:path}", rt.handle, methods=["POST"])]))


def classify(model, call):
    if call.doc["inputs"] == "boom":
        raise ValueError("the model broke")
    if call.doc["inputs"] == "gpu":
        raise RuntimeError("CUDA error: an illegal memory access was encountered")
    if call.doc["inputs"] == "huge":
        return Reply(b"x" * (MAX_BODY + 1), "application/octet-stream")
    return [{"label": model["label"], "score": 0.9}]


@pytest.fixture
def rt(tmp_path):
    return Runtime.from_app(app_dir(tmp_path), load=lambda w: {"label": "POSITIVE"}, predict=classify)


def test_the_route_comes_from_the_path_the_attributes_or_the_primary(rt):
    c = client(rt)
    attrs = {"x-amzn-sagemaker-custom-attributes": "route=/pipeline/text-classification,trace=1"}
    assert c.post("/invocations", json={"inputs": "hi"}, headers=attrs).json() == [{"label": "POSITIVE", "score": 0.9}]
    assert c.post("/invocations", json={"inputs": "hi"}).status_code == 200  # no route: the primary
    assert c.post("/pipeline/text-classification", json={"inputs": "hi"}).status_code == 200
    assert c.post("/invocations", json={"inputs": "hi"}, headers={"x-amzn-sagemaker-custom-attributes":
                                                                    "route=/predict"}).status_code == 200  # the alias


def test_the_allowlist_and_bad_paths(rt):
    c = client(rt)
    r = c.post("/pipeline/fill-mask", json={"inputs": "x"})
    assert r.status_code == 404 and r.json()["error_type"] == "unknown-route" and "/predict" in r.json()["error"]
    bad = c.post("/invocations", json={}, headers={"x-amzn-sagemaker-custom-attributes": "route=/a/../predict"})
    assert bad.status_code == 400 and bad.json()["error_type"] == "bad-route"


def test_checks_before_the_model_runs(rt):
    c = client(rt)
    assert c.post("/predict", content=b"x" * (MAX_BODY + 1)).status_code == 413
    assert c.post("/predict", content=b"hi", headers={"content-type": "text/plain"}).status_code == 415
    assert c.post("/predict", content=b"{nope", headers={"content-type": "application/json"}).json()["error_type"] == \
        "bad-json"
    invalid = c.post("/predict", json={"inputs": 3})
    assert invalid.status_code == 400 and invalid.json()["error_type"] == "invalid-request"
    many = c.post("/predict", json={"inputs": ["x"] * 33})  # the HF spec takes one string: an array is invalid
    assert many.status_code == 400 and many.json()["error_type"] == "invalid-request"
    long = c.post("/predict", json={"inputs": "x" * 20_001})
    assert long.status_code == 400 and long.json()["error_type"] == "input-too-long"


def test_model_failures_say_why_and_a_lost_gpu_fails_health(rt):
    c = client(rt)
    broke = c.post("/predict", json={"inputs": "boom"})
    assert broke.status_code == 500 and "the model broke" in broke.json()["error"]
    rt.check_health()
    c.post("/predict", json={"inputs": "gpu"})
    with pytest.raises(RuntimeError, match="CUDA error"):
        rt.check_health()
    assert c.post("/predict", json={"inputs": "huge"}).json()["error_type"] == "response-too-large"


def test_a_load_that_fails_answers_every_route_with_its_cause(tmp_path):
    def load(weights):
        raise FileNotFoundError(f"no weights in {weights!r}")

    rt = Runtime.from_app(app_dir(tmp_path), load=load, predict=classify, weights="/opt/ml/w", restart_after_s=0,
                          state_dir=str(tmp_path))
    r = client(rt).post("/predict", json={"inputs": "hi"})
    assert r.status_code == 500 and r.headers["x-should-retry"] == "false"
    assert r.json()["error_type"] == "load-failed" and "/opt/ml/w" in r.json()["error"]
    assert rt.loaded.attempts == 1  # a missing file is permanent: no retry
    rt.check_health()  # and no restart: it would fail again


def test_a_load_is_retried_and_a_retryable_failure_restarts_the_replica_at_most_twice(tmp_path):
    from gpubox.serve_runtime.loading import Loaded, PermanentLoadError

    tries = []

    def flaky(weights):
        tries.append(weights)
        if len(tries) < 3:
            raise RuntimeError("CUDA driver initialization failed")
        return "model"

    ok = Loaded(flaky, "w", backoff_s=(0.01,), state_dir=str(tmp_path))
    assert (ok.model, ok.error, ok.attempts) == ("model", None, 3)

    def unsupported(weights):
        raise PermanentLoadError("no config.json in /opt/ml/model")

    final = Loaded(unsupported, "w", backoff_s=(0.01,), restart_after_s=0, state_dir=str(tmp_path))
    assert final.attempts == 1 and not final.retryable and "config.json" in final.error
    final.check_health()

    def broken(weights):
        raise RuntimeError("out of memory")

    Loaded(broken, "w", backoff_s=(0.01,), restart_after_s=60, state_dir=str(tmp_path)).check_health()  # not yet
    for n in (1, 2):
        sick = Loaded(broken, "w", backoff_s=(0.01,), restart_after_s=0, state_dir=str(tmp_path))
        assert sick.attempts == 3 and sick.retryable
        for _ in range(3):  # it keeps failing until Serve replaces the replica, counted once
            with pytest.raises(RuntimeError, match=f"restart {n} of 2"):
                sick.check_health()
    capped = Loaded(broken, "w", backoff_s=(0.01,), restart_after_s=0, state_dir=str(tmp_path))
    capped.check_health()  # past the cap the cause stays the answer: never a crash loop
    assert capped.restarts() == 2


def test_one_model_call_at_a_time_on_one_model_thread(tmp_path, monkeypatch):
    """PS4: a replica runs one model call at a time, all on one thread that also ran the load (no two calls share
    a tokenizer or torch's threads), however many requests arrive at once."""
    import asyncio
    import threading
    import time

    import httpx

    names, active, peak = set(), [0], [0]
    lock = threading.Lock()

    def load(weights):
        names.add(threading.current_thread().name)
        return {"label": "POSITIVE"}

    def slow(model, call):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        names.add(threading.current_thread().name)
        time.sleep(0.02)
        with lock:
            active[0] -= 1
        return [{"label": model["label"], "score": 0.9}]

    monkeypatch.setenv("GPUBOX_CPUS", "2")
    rt = Runtime.from_app(app_dir(tmp_path), load=load, predict=slow)
    app = Starlette(routes=[Route("/{path:path}", rt.handle, methods=["POST"])])

    async def burst():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            return await asyncio.gather(*(c.post("/predict", json={"inputs": "hi"}) for _ in range(16)))

    replies = asyncio.run(burst())
    assert [r.status_code for r in replies] == [200] * 16
    assert peak[0] == 1 and len(names) == 1 and next(iter(names)).startswith("gpubox-model")
    assert rt.threads == 2
    monkeypatch.setenv("GPUBOX_CPUS", "x")
    assert Runtime.from_app(app_dir(tmp_path), load=load, predict=slow).threads is None
    rt.close()


def test_a_batch_hook_answers_the_routes_predict_answers(tmp_path):
    seen = []

    from gpubox.serve_runtime.errors import ContractError

    async def batch(call):  # deployment.py's @serve.batch method, as one call sees it
        seen.append(call.doc["inputs"])
        if call.doc["inputs"] == "bad":
            return ContractError(400, "invalid-request", "not this one")  # predict_batch's per-call failure
        return await rt.run(lambda model, c: [{"label": model["label"], "score": 1.0}], rt.loaded.model, call)

    rt = Runtime.from_app(app_dir(tmp_path), load=lambda w: {"label": "P"}, predict=classify, batch=batch)
    assert client(rt).post("/predict", json={"inputs": "hi"}).json() == [{"label": "P", "score": 1.0}]
    bad = client(rt).post("/predict", json={"inputs": "bad"})
    assert (bad.status_code, bad.json()["error_type"]) == (400, "invalid-request")
    assert seen == ["hi", "bad"]


def test_error_lines_carry_sagemakers_inference_id(rt, capsys):
    """One JSON line per error on stderr, with the InferenceId SageMaker passes (the proxy's request ID, Task 8) and,
    for a server-side failure, its cause: never the request body."""
    client(rt).post("/predict", json={"inputs": "boom"}, headers={"x-amzn-sagemaker-inference-id": "gbx-0a1b"})
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert line == {"gpubox": "error", "status": 500, "code": "predict-failed", "route": "/predict",
                    "inference_id": "gbx-0a1b", "cause": "ValueError: the model broke"}
    client(rt).post("/predict", json={"inputs": 3})
    bad = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert bad["code"] == "invalid-request" and "cause" not in bad


def test_check_limits_holds_each_routes_lengths_before_the_model():
    from gpubox.serve_runtime.contract import RouteSpec
    from gpubox.serve_runtime.errors import ContractError
    from gpubox.serve_runtime.ingress import check_limits

    qa = catalog.load().contract("question-answering", "ray", deployment="d").primary
    check_limits(qa, {"inputs": {"question": "q", "context": "c" * 50_000}})
    for doc, param in (({"inputs": {"question": "q" * 2001, "context": "c"}}, "/inputs/question"),
                       ({"inputs": {"question": "q", "context": "c" * 50_001}}, "/inputs/context")):
        with pytest.raises(ContractError) as e:
            check_limits(qa, doc)
        assert (e.value.status, e.value.code, e.value.param) == (400, "input-too-long", param)
    batched = RouteSpec("/score", "hf", "custom", ("application/json",), limits={"max_client_batch_size": 2})
    with pytest.raises(ContractError) as e:
        check_limits(batched, {"inputs": ["a", "b", "c"]})
    assert (e.value.status, e.value.code) == (413, "too-many-inputs")
    check_limits(batched, [1, 2, 3])  # not an object: the schema's business, not the limits'


def test_openai_routes_get_the_openai_envelope_and_unwritten_code_is_501(tmp_path):
    rt = Runtime.from_app(app_dir(tmp_path, "text-to-speech"), load=lambda w: None, handlers={})
    r = client(rt).post("/v1/audio/speech", json={"input": "hi", "voice": "default"})
    assert r.status_code == 501 and r.json()["error"]["code"] == "not-implemented"
    long = client(rt).post("/v1/audio/speech", json={"input": "x" * 2001, "voice": "default"})
    assert long.json()["error"]["code"] == "input-too-long"


def test_custom_routes_take_any_bytes(tmp_path):
    rt = Runtime.from_app(app_dir(tmp_path, "custom", ("/score",)), load=lambda w: None,
                          predict=lambda m, call: Reply(call.body[::-1], "application/octet-stream"))
    c = client(rt)
    assert c.post("/score", content=b"abc", headers={"content-type": "application/x-thing"}).content == b"cba"
```

- [ ] **Step 3: Write the failing test `tests/unit/test_serve_media.py`**

```python
"""Raw media and multipart for Ray routes (study 6.2): decoded from real bytes, URLs refused, limits held."""

import base64
import io
import json

import numpy as np
import pytest
import soundfile

from gpubox.contracts import catalog
from gpubox.serve_runtime.errors import ContractError
from gpubox.serve_runtime.ingress import Call
from gpubox.serve_runtime.media import audio_of, image_of, refuse_remote, resample
from gpubox.serve_runtime.multipart import parse

CAT = catalog.load()
PNG = CAT.example("image.png")
IMG = CAT.contract("image-classification", "ray", deployment="d").primary
ASR = CAT.contract("automatic-speech-recognition", "ray", deployment="d")


def wav(seconds: float, sr: int = 8000) -> bytes:
    buf = io.BytesIO()
    soundfile.write(buf, np.zeros(int(seconds * sr), dtype="float32"), sr, format="WAV")
    return buf.getvalue()


def test_an_image_comes_raw_as_base64_or_as_a_data_url():
    assert image_of(Call(IMG, PNG, "image/png")).size == (32, 32)
    b64 = base64.b64encode(PNG).decode()
    assert image_of(Call(IMG, b"", "application/json", doc={"inputs": b64})).mode == "RGB"
    assert image_of(Call(IMG, b"", "application/json", doc={"inputs": f"data:image/png;base64,{b64}"}))
    with pytest.raises(ContractError) as e:
        image_of(Call(IMG, b"not a png", "image/png"))
    assert e.value.code == "bad-media"


@pytest.mark.parametrize("url", ["https://x.example/a.png", "http://169.254.169.254/", "file:///etc/passwd", "s3://b/k"])
def test_urls_are_refused(url):
    with pytest.raises(ContractError) as e:
        refuse_remote({"inputs": url, "parameters": {"candidate_labels": ["a"]}})
    assert (e.value.status, e.value.code) == (400, "remote-url")


def test_audio_is_decoded_resampled_and_capped():
    samples, sr = audio_of(Call(ASR.primary, wav(1.0), "audio/wav"), target_sr=16000)
    assert sr == 16000 and len(samples) == 16000
    with pytest.raises(ContractError) as e:
        audio_of(Call(ASR.primary, wav(121.0), "audio/wav"))
    assert (e.value.status, e.value.code) == (413, "audio-too-long")
    assert len(resample(np.ones(100, dtype="float32"), 100, 50)) == 50


def test_multipart_parts_by_name():
    boundary = "gpuboxBOUNDARY"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ndep\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + wav(0.5) + f"\r\n--{boundary}--\r\n".encode()
    parts = parse(body, f"multipart/form-data; boundary={boundary}")
    assert parts["model"].data == b"dep" and parts["file"].filename == "a.wav"
    assert audio_of(Call(ASR.route("/v1/audio/transcriptions"), body, "multipart/form-data", form=parts))[1] == 8000
    with pytest.raises(ContractError) as e:
        parse(b"garbage", "multipart/form-data; boundary=x")
    assert e.value.code == "bad-multipart"
    too_many = "".join(f"--b\r\nContent-Disposition: form-data; name=\"f{i}\"\r\n\r\nx\r\n" for i in range(17)) + "--b--\r\n"
    with pytest.raises(ContractError) as e:
        parse(too_many.encode(), "multipart/form-data; boundary=b")
    assert e.value.code == "too-many-parts"


def test_json_bodies_with_media_routes_refuse_urls_in_the_runtime(tmp_path):
    from tests.unit.test_serve_runtime import app_dir, client
    from gpubox.serve_runtime.ingress import Runtime

    rt = Runtime.from_app(app_dir(tmp_path, "zero-shot-image-classification"), load=lambda w: None,
                          predict=lambda m, call: [{"label": "a", "score": 1.0}])
    r = client(rt).post("/predict", content=json.dumps({"inputs": "https://x.example/cat.png",
                                                         "parameters": {"candidate_labels": ["a"]}}),
                        headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error_type"] == "remote-url"
```

- [ ] **Step 4: Run them to see them fail**

Run: `uv run --group dev pytest tests/unit/test_serve_runtime.py tests/unit/test_serve_media.py -v`
Expected: `ModuleNotFoundError: No module named 'gpubox.serve_runtime.ingress'`.

- [ ] **Step 5: Create `src/gpubox/serve_runtime/loading.py`**

```python
"""Load once, in the replica's constructor (task-endpoints study 6.2, "Honest loading"): Serve doesn't mark a replica
running until its constructor returns, so early requests wait in Serve's queue instead of failing. A load that raises
is tried again with a backoff (a GPU still initialising, a neighbour's memory); a failure no retry can fix (PERMANENT:
the app's code, a missing file, PermanentLoadError from the stubs' checked_load) is final at once. A final failure is
recorded and the replica still comes up: every route answers 500 load-failed with the cause. A retryable one also
fails check_health after restart_after_s, so Serve replaces the replica, at most max_restarts times per container
(counted in a file under state_dir, which outlives the replica); past that the cause stays the answer, never a crash
loop. check_health also reports a failure that leaves the process unusable, such as a lost CUDA context."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

FATAL_MARKERS = ("CUDA error", "device-side assert", "NCCL error", "CUBLAS_STATUS")
ATTEMPTS = 3
BACKOFF_S = (10.0, 30.0)
RESTART_AFTER_S = 300.0  # long enough for the smoke and gpubox logs to show the cause first
MAX_RESTARTS = 2
RESTARTS_FILE = "gpubox-load-restarts"


class PermanentLoadError(Exception):
    """A load failure no retry or restart can fix: the stubs raise it for a missing or unsupported checkpoint."""


PERMANENT = (PermanentLoadError, ImportError, SyntaxError, NotImplementedError, FileNotFoundError)


def _direct(fn, *args):
    return fn(*args)


class Loaded:
    def __init__(self, load, weights: str, *, run=_direct, attempts: int = ATTEMPTS,
                 backoff_s: tuple[float, ...] = BACKOFF_S, restart_after_s: float = RESTART_AFTER_S,
                 max_restarts: int = MAX_RESTARTS, state_dir: str = "/tmp"):  # noqa: S108  the container's own /tmp
        self.model, self.error, self.fatal, self.retryable = None, None, None, False
        self._file, self._after = Path(state_dir) / RESTARTS_FILE, restart_after_s
        self._max, self._counted = max_restarts, 0
        t0, attempt = time.monotonic(), 0
        for attempt in range(1, attempts + 1):
            try:
                self.model, self.error = run(load, weights), None
                break
            except Exception as e:  # any load failure is the app's answer, never a crash loop
                traceback.print_exc(file=sys.stderr)
                self.error = f"{type(e).__name__}: {e}"[:2000]
                self.retryable = not isinstance(e, PERMANENT)
                if not self.retryable or attempt == attempts:
                    break
                time.sleep(backoff_s[min(attempt, len(backoff_s)) - 1])
        self.attempts, self.load_s = attempt, round(time.monotonic() - t0, 1)
        self._failed_at = time.monotonic() if self.error else None
        status = {"gpubox": "loaded" if self.error is None else "load-failed", "seconds": self.load_s,
                  "attempts": attempt, **({"retryable": self.retryable} if self.error else {})}
        print(json.dumps(status), file=sys.stderr, flush=True)

    def restarts(self) -> int:
        try:
            return int(self._file.read_text() or 0)
        except (OSError, ValueError):
            return 0

    def note_failure(self, e: BaseException) -> None:
        text = str(e)
        if any(m in text for m in FATAL_MARKERS):
            self.fatal = f"{type(e).__name__}: {text}"[:500]

    def check_health(self) -> None:
        if self.fatal:
            raise RuntimeError(self.fatal)
        if not (self.retryable and self._failed_at is not None and time.monotonic() - self._failed_at >= self._after):
            return
        if not self._counted:
            n = self.restarts()
            if n >= self._max:
                self.retryable = False  # the cap: keep answering load-failed with the cause
                return
            self._file.write_text(str(n + 1))
            self._counted = n + 1
        raise RuntimeError(f"the model failed to load ({self.error}); restart {self._counted} of {self._max}")
```

- [ ] **Step 6: Create `src/gpubox/serve_runtime/multipart.py`**

```python
"""multipart/form-data for Ray routes (OpenAI transcription), with the standard library's email parser: python-multipart
isn't in the pinned Ray image. Spike R1 showed SageMaker passes the body and its boundary through unchanged."""

from __future__ import annotations

from dataclasses import dataclass
from email import policy
from email.parser import BytesParser

from .errors import ContractError

MAX_PARTS = 16


@dataclass(frozen=True)
class Part:
    name: str
    filename: str
    content_type: str
    data: bytes


def parse(body: bytes, content_type: str) -> dict[str, Part]:
    head = b"Content-Type: " + content_type.encode("latin-1", errors="replace") + b"\r\n\r\n"
    msg = BytesParser(policy=policy.HTTP).parsebytes(head + body)
    parts = list(msg.iter_parts()) if msg.is_multipart() else []
    if not parts:
        raise ContractError(400, "bad-multipart", "the body isn't multipart/form-data with the boundary its header names")
    if len(parts) > MAX_PARTS:
        raise ContractError(413, "too-many-parts", f"{len(parts)} form parts; at most {MAX_PARTS}")
    out = {}
    for part in parts:
        name = part.get_param("name", header="content-disposition")
        if isinstance(name, str) and name:
            data = part.get_payload(decode=True)
            out[name] = Part(name, part.get_filename() or "", part.get_content_type(), data if isinstance(data, bytes) else b"")
    return out
```

- [ ] **Step 7: Create `src/gpubox/serve_runtime/media.py`**

```python
"""Raw media for Ray routes (task-endpoints study 6.2): image and audio from a raw body of the types the route takes,
from a multipart `file`, or from base64 or a data: URL in JSON `inputs`. A URL to fetch is refused: the apps run with no
egress, and fetching is the SSRF path vLLM's MediaConnector CVEs came from."""

from __future__ import annotations

import base64
import binascii
import io
import re
from typing import TYPE_CHECKING

from .errors import ContractError

if TYPE_CHECKING:
    from .ingress import Call

MAX_PIXELS = 40_000_000
DATA_URL = re.compile(r"^data:[\w/+.-]*(;[\w=.-]+)*;base64,", re.IGNORECASE)
REMOTE = ("http://", "https://", "file:", "ftp://", "s3://", "gs://")
MEDIA_KEYS = ("inputs", "image", "images", "audio", "url", "image_url")


def refuse_remote(doc) -> None:
    def walk(node, key: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, k)
        elif isinstance(node, list):
            for v in node:
                walk(v, key)
        elif isinstance(node, str) and key in MEDIA_KEYS and node.strip().lower().startswith(REMOTE):
            raise ContractError(400, "remote-url", "this app has no network access: send the media as base64 or a "
                                "data: URL, or as the raw body with its content type", param=f"/{key}")

    walk(doc)


def _b64(text: str) -> bytes:
    try:
        return base64.b64decode(DATA_URL.sub("", text.strip()), validate=True)
    except (binascii.Error, ValueError) as e:
        raise ContractError(400, "bad-media", "the media isn't valid base64", param="/inputs") from e


def media_bytes(call: Call) -> tuple[bytes, str]:
    if call.form.get("file") is not None:
        part = call.form["file"]
        return part.data, part.content_type
    kind = call.content_type.split(";", 1)[0].strip().lower()
    if kind.startswith(("image/", "audio/")):
        return call.body, kind
    doc = call.doc
    value = doc.get("inputs") if isinstance(doc, dict) else doc
    if isinstance(value, str):
        return _b64(value), ""
    raise ContractError(400, "bad-media", 'send the media as the raw body, a multipart "file", or base64 in "inputs"')


def image_of(call: Call):
    from PIL import Image

    data, _ = media_bytes(call)
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ContractError(400, "bad-media", f"the image can't be decoded ({type(e).__name__})") from e
    return img.convert("RGB")


def resample(samples, sr: int, target: int):
    import numpy as np

    if sr == target:
        return samples
    n = int(round(len(samples) * target / sr))
    return np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples).astype("float32")


def audio_of(call: Call, target_sr: int | None = None):
    import soundfile

    data, _ = media_bytes(call)
    try:
        samples, sr = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except (RuntimeError, soundfile.LibsndfileError, ValueError) as e:
        raise ContractError(400, "bad-media", f"the audio can't be decoded ({type(e).__name__})") from e
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    limit = call.route.limits.get("max_audio_seconds")
    if limit and len(samples) / sr > limit:
        raise ContractError(413, "audio-too-long", f"{len(samples) / sr:.0f} s of audio; at most {limit} s per request")
    if target_sr:
        return resample(samples, sr, target_sr), target_sr
    return samples, sr
```

- [ ] **Step 8: Create `src/gpubox/serve_runtime/ingress.py`**

```python
"""The request path of every Ray app gpubox writes (task-endpoints study 6.2), the same for every task: the route from
the URL path, else from SageMaker's CustomAttributes (routes.route_of), else the primary route; the contract's
allowlist on the exact decoded path; the body cap, media type, schema and limits before the model runs; the route
family's error bodies; and the reply cap. The load runs once, in the replica's constructor (loading.Loaded). The
load and every model call run on one model thread, one at a time (PS4: no async offload, no two threads in one
tokenizer), with torch's threads = the IC's reserved cores (GPUBOX_CPUS, which render sets); Serve's dynamic batching,
where the app turns it on, comes in through `batch`. Every error writes one JSON line to stderr with SageMaker's
InferenceId. Stdlib, starlette and jsonschema only, all in the pinned Ray image; relative imports, since init copies
this package into app/gpubox_serve/. app/deployment.py holds the Ray decorator and calls Runtime.from_app."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from starlette.responses import JSONResponse, Response

from . import media, multipart
from .contract import Contract, RouteSpec, accepts, media_type
from .errors import ContractError, envelope, family_of
from .loading import Loaded
from .routes import RouteError, normalize, route_of
from .validate import SchemaStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from starlette.requests import Request

MAX_BODY = 6_291_456  # InvokeEndpoint's documented cap, for requests and replies
ATTRS_HEADER = "x-amzn-sagemaker-custom-attributes"
INFERENCE_ID_HEADER = "x-amzn-sagemaker-inference-id"  # InvokeEndpoint's InferenceId (spike R: headers_seen)
SAGEMAKER_PATHS = ("/", "/invocations")  # the Ray adapter posts every /invocations to Serve's "/"
INPUT_KEYS = ("inputs", "input", "documents", "texts")
THREADS_ENV = "GPUBOX_CPUS"  # the IC's reserved cores (render, Task 15)
QA_LIMITS = (("question", "max_question_length"), ("context", "max_context_length"))


def threads_from_env() -> int | None:
    try:
        n = int(float(os.environ.get(THREADS_ENV, "")))
    except ValueError:
        return None
    return n if n > 0 else None


def _model_thread(threads: int | None) -> None:
    """The model thread's start (PS4): torch's intra-op threads = the IC's reserved cores, set in this thread."""
    if not threads:
        return
    try:
        import torch
    except ImportError:  # an own-code app without torch has nothing to set
        return
    torch.set_num_threads(threads)


@dataclass
class Call:
    """One request as a handler sees it: the route, the raw body and type, the parsed and validated JSON, the form."""

    route: RouteSpec
    body: bytes
    content_type: str
    doc: Any = None
    form: dict = field(default_factory=dict)
    attrs: str = ""
    inference_id: str = ""

    def image(self):
        return media.image_of(self)

    def audio(self, target_sr: int | None = None):
        return media.audio_of(self, target_sr)


@dataclass
class Reply:
    body: Any
    content_type: str | None = None
    status: int = 200
    headers: dict = field(default_factory=dict)


def error(family: str, status: int, code: str, message: str, *, param=None, headers=None, route: str = "",
          inference_id: str = "") -> JSONResponse:
    h = dict(headers or {})
    if code == "load-failed":
        h["x-should-retry"] = "false"  # retrying can't help (the OpenAI SDK reads it)
    line = {"gpubox": "error", "status": status, "code": code, "route": route, "inference_id": inference_id}
    if status >= 500:  # a server-side cause; a 4xx message may quote the request, so it stays out of the logs
        line["cause"] = message[:300]
    print(json.dumps(line), file=sys.stderr, flush=True)
    return JSONResponse(envelope(family, status, code, message, param), status_code=status, headers=h)


def check_limits(spec: RouteSpec, doc) -> None:
    if not isinstance(doc, dict):
        return
    lim = spec.limits
    n = next((len(doc[k]) for k in INPUT_KEYS if isinstance(doc.get(k), list)), 1)
    if "max_client_batch_size" in lim and n > lim["max_client_batch_size"]:
        raise ContractError(413, "too-many-inputs", f"{n} inputs; {spec.path} takes at most "
                            f"{lim['max_client_batch_size']} per request")
    params = doc.get("parameters") if isinstance(doc.get("parameters"), dict) else {}
    labels = params.get("candidate_labels")
    if "max_candidate_labels" in lim and isinstance(labels, list) and len(labels) > lim["max_candidate_labels"]:
        raise ContractError(400, "too-many-labels", f"{len(labels)} candidate labels; at most {lim['max_candidate_labels']}",
                            param="/parameters/candidate_labels")
    text = doc.get("input") if "input" in doc else doc.get("inputs")
    if "max_input_length" in lim and isinstance(text, str) and len(text) > lim["max_input_length"]:
        raise ContractError(400, "input-too-long", f"{len(text)} characters; at most {lim['max_input_length']}")
    pair = doc.get("inputs")
    for key, name in QA_LIMITS if isinstance(pair, dict) else ():
        value = pair.get(key)
        if name in lim and isinstance(value, str) and len(value) > lim[name]:
            raise ContractError(400, "input-too-long", f"the {key} has {len(value)} characters; at most {lim[name]}",
                                param=f"/inputs/{key}")


class Runtime:
    def __init__(self, contract: Contract, store: SchemaStore, loaded: Loaded, handlers: dict[str, Callable], *,
                 executor: ThreadPoolExecutor, threads: int | None = None, batch=None,
                 batched: frozenset = frozenset()):
        self.contract, self.store, self.loaded, self.handlers = contract, store, loaded, handlers
        self.executor, self.threads, self.batch, self.batched = executor, threads, batch, batched

    @classmethod
    def from_app(cls, app_dir: Path, *, load, predict=None, handlers=None, weights: str = "", batch=None,
                 threads: int | None = None, **load_opts) -> Runtime:
        """The app's runtime: app/contract.json, app/schemas/, and `load` run here, in the replica's constructor, on
        the model thread (torch's threads = `threads`, default GPUBOX_CPUS). `predict` answers every route without
        a handler of its own in `handlers` (route path to function). `batch`: an async callable taking one Call,
        deployment.py's @serve.batch method, which then answers the routes `predict` answers (it calls run itself).
        `load_opts` go to loading.Loaded (attempts, backoff_s, restart_after_s, max_restarts, state_dir)."""
        contract = Contract.load(app_dir / "contract.json")
        found = dict(handlers or {})
        if predict is not None:
            for r in contract.routes:
                found.setdefault(r.alias_of or r.path, predict)
        n = threads if threads is not None else threads_from_env()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpubox-model", initializer=_model_thread,
                                      initargs=(n,))
        loaded = Loaded(load, weights, run=lambda fn, *a: executor.submit(fn, *a).result(), **load_opts)
        batched = frozenset(k for k, fn in found.items() if fn is predict) if batch is not None else frozenset()
        return cls(contract, SchemaStore(app_dir / "schemas"), loaded, found, executor=executor, threads=n,
                   batch=batch, batched=batched)

    async def run(self, fn, *args):
        """`fn(*args)` on the model thread, awaited: the one place model code runs, one call at a time."""
        return await asyncio.get_running_loop().run_in_executor(self.executor, partial(fn, *args))

    def check_health(self) -> None:
        self.loaded.check_health()

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)

    def _route(self, request: Request) -> str:
        path = request.url.path
        if path in SAGEMAKER_PATHS:
            return route_of(request.headers.get(ATTRS_HEADER)) or self.contract.primary.path
        return path

    async def handle(self, request: Request) -> Response:
        raw, iid = self._route(request), request.headers.get(INFERENCE_ID_HEADER, "")
        family = family_of(raw)
        try:
            path = normalize(raw)
        except RouteError as e:
            return error(family, 400, "bad-route", e.detail, inference_id=iid)
        spec = self.contract.route(path)
        if spec is None:
            routes = ", ".join(self.contract.paths())
            return error(family, 404, "unknown-route", f"{path} isn't a route of this app; its routes: {routes}",
                         route=path, inference_id=iid)
        family, at = spec.family, {"route": spec.path, "inference_id": iid}
        if self.loaded.error is not None:
            return error(family, 500, "load-failed", f"the model failed to load: {self.loaded.error}", **at)
        try:
            call = await self._read(request, spec)
            key = spec.alias_of or spec.path
            if key in self.batched:
                result = await self.batch(call)
                if isinstance(result, BaseException):  # predict_batch gives a call's own failure as its item
                    raise result
            else:
                handler = self.handlers.get(key)
                if handler is None:
                    raise NotImplementedError(f"no handler for {spec.path} in app/deployment.py")
                result = await self.run(handler, self.loaded.model, call)
            return self._encode(spec, result)
        except ContractError as e:
            return error(family, e.status, e.code, e.message, param=e.param, headers=e.headers, **at)
        except NotImplementedError as e:
            return error(family, 501, "not-implemented", f"{spec.path}: {e}"[:500], **at)
        except Exception as e:  # the model's own failure: its cause, never a bare 500
            self.loaded.note_failure(e)
            return error(family, 500, "predict-failed", f"{type(e).__name__}: {e}"[:500], **at)

    async def _read(self, request: Request, spec: RouteSpec) -> Call:
        body = await request.body()
        if len(body) > MAX_BODY:
            raise ContractError(413, "body-too-large", f"the request body is {len(body)} bytes; the cap is {MAX_BODY}")
        ctype = request.headers.get("content-type") or "application/json"
        if not accepts(spec, ctype):
            raise ContractError(415, "unsupported-media-type", f"{spec.path} takes {', '.join(spec.media)}, not {ctype}")
        call = Call(spec, body, ctype, attrs=request.headers.get(ATTRS_HEADER, ""),
                    inference_id=request.headers.get(INFERENCE_ID_HEADER, ""))
        kind = media_type(ctype)
        if kind == "multipart/form-data":
            call.form = multipart.parse(body, ctype)
        elif kind == "application/json" or kind.endswith("+json"):
            try:
                call.doc = json.loads(body) if body else {}
            except (ValueError, RecursionError) as e:
                raise ContractError(400, "bad-json", f"the body isn't usable JSON ({type(e).__name__})") from e
            self.store.check(spec.schema, call.doc)
            check_limits(spec, call.doc)
            if any(m.startswith(("image/", "audio/")) for m in spec.media) or "image" in spec.shape:
                media.refuse_remote(call.doc)
        return call

    def _encode(self, spec: RouteSpec, result) -> Response:
        if isinstance(result, Response):  # an own-code app may answer with a Response of its own
            return result
        reply = result if isinstance(result, Reply) else Reply(result)
        if isinstance(reply.body, (bytes, bytearray)):
            data = bytes(reply.body)
            plain = spec.accept if spec.accept not in {"*/*", "application/json"} else "application/octet-stream"
            ctype = reply.content_type or plain
        else:
            data = json.dumps(reply.body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            ctype = reply.content_type or "application/json"
        if len(data) > MAX_BODY:
            raise ContractError(413, "response-too-large", f"the reply would be {len(data)} bytes, over the {MAX_BODY}-byte "
                                "cap: send fewer inputs per request")
        return Response(data, status_code=reply.status, media_type=ctype, headers=reply.headers)
```

(`_encode` runs inside `handle`'s `try`, so a JSON-unencodable result is a 500 `predict-failed` with its cause, and an oversized one the 413 above.)

- [ ] **Step 9: Run the runtime tests**

Run: `uv run --group dev pytest tests/unit/test_serve_runtime.py tests/unit/test_serve_media.py -v`
Expected: all pass. `serve_runtime/ingress.py`, `loading.py`, `media.py` and `multipart.py` reach 95% or more from these two files alone. The gate never depends on Ray workers (study 6.5).

- [ ] **Step 10: Read every family's load failure in gpubox invoke and the smoke.** In `src/gpubox/invoke/sagemaker.py`, change `LOAD_FAILED` to `re.compile(r'"(?:error|code|error_type)"\s*:\s*"load-failed"')` and add `MESSAGE = re.compile(r'"(?:message|error)"\s*:\s*"((?:[^"\\]|\\.)*)"')`. In `classify`'s load-failed branch, read the detail with `found = DETAIL.search(message) or MESSAGE.search(message)`. Then drop a leading `"the model failed to load: "` from it (`detail.removeprefix("the model failed to load: ")`). The runtime's TEI-shaped and OpenAI-shaped bodies then read like the skeleton's `{"error": "load-failed", "detail": ...}`. Add a case to `tests/unit/test_invoke_classify.py`:

```python
def test_the_contract_runtimes_load_failure_is_load_failed():
    from gpubox.invoke.sagemaker import classify

    tei_shape = '{"error": "the model failed to load: OSError: no weights", "error_type": "load-failed"}'
    openai_shape = ('{"error": {"message": "the model failed to load: OSError: no weights", "type": "server_error", '
                    '"param": null, "code": "load-failed"}}')
    for body in (tei_shape, openai_shape):
        e = classify(424, "ModelError", body)
        assert e.code == "load-failed" and "no weights" in e.cause
```

Then the smoke's wait on a loading Ray copy. With honest loading, a request that arrives while the constructor runs waits in Serve's queue. So the first answer the smoke gets is a timeout, not the skeleton's `{"error": "loading"}`. That timeout is the Ray adapter's own 504 `{"error": "Request timeout"}` after `RAYSERVE_BACKEND_TIMEOUT` (58 s, Task 15). The repository aws/deep-learning-containers verifies this in `scripts/docker/ray/sagemaker_serve.py`, which posts every `/invocations` to Serve's `/` and answers an `httpx.TimeoutException` that way. The timeout can also be SageMaker's own container timeout, as spike R2 (iv) recorded it in `first_errors`. In `src/gpubox/invoke/sagemaker.py` add, beside `LOADING`:

```python
# What a Ray copy answers while its constructor still loads (Task 14): the adapter's 504 after
# RAYSERVE_BACKEND_TIMEOUT, or SageMaker's own container timeout (spike R2 (iv), docs/spikes/te/r.json first_errors;
# take the second pattern's text from that record). The smoke waits on it until its deadline, as on "loading".
STILL_STARTING = re.compile(r'\\?"error\\?"\s*:\s*\\?"Request timeout|timed out while waiting for a response from container')
```

and in `classify`, after the `LOADING` check: `if code == "ModelError" and STILL_STARTING.search(message): return GpuboxError("invoke", "timeout", "the app didn't answer within 60 s: it is still loading, or the request runs longer than 60 s", "retry in a minute; gpubox logs shows whether it is loading")` (`timeout` is in `WAITING`, so the smoke waits, and `gpubox invoke` says the cause). Add to `tests/unit/test_invoke_classify.py`:

```python
def test_what_a_loading_ray_copy_answers_is_waited_on():
    """Every non-200 spike R2 (iv) saw while a Ray copy loaded, and the adapter's own 504, is one the smoke waits on
    (WAITING), never a failed deploy."""
    import json
    from pathlib import Path

    from gpubox.invoke.sagemaker import WAITING, classify

    r2 = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/te/r.json").read_text())["r2"]
    seen = [e for k in ("start_errors", "scale_out_errors") for e in r2[k]["first_errors"].values() if e["status"]]
    for e in seen:
        assert classify(e["status"], e.get("code", ""), e.get("message", "")).code in WAITING, e
    adapter = 'Received server error (504) from primary with message "{"error": "Request timeout"}".'
    assert classify(424, "ModelError", adapter).code == "timeout"
    crashed = 'Received server error (500) with message "{"error": "boom"}"'
    assert classify(424, "ModelError", crashed).code == "ModelError"
```

(If R recorded a start error the pattern does not match, add its exact text to `STILL_STARTING`. Serve's own 503 or 404 while the application deploys is such an error. Name the record in the comment. Never widen the pattern to every 5xx, which would hide a crashed app for 30 minutes.)

- [ ] **Step 11: Warn on Ray scale-out errors when spike R2 saw them.** Read `docs/spikes/te/r.json` `r2.scale_out_errors`: if its non-200 count is above 0, set `RAY_SCALE_OUT_ERRORS = True` in `src/gpubox/targets/sagemaker/target.py` (else `False`), with the comment `# spike R2 (iv), docs/spikes/2026-10-13-te-spikes-results.md: callers saw errors while a new Ray copy loaded`, and in `plan_deploy` after the selection warnings:

```python
    if sel.engine == "ray" and RAY_SCALE_OUT_ERRORS:
        warnings.append({"code": "scale-out-errors", "message": "scale-out may return errors while a new copy "
                         "loads, for up to its load time (the Ray image's /ping reports the proxy, not the app)"})
```

and pin the constant to the evidence in `tests/unit/test_sagemaker_target_paths.py`:

```python
def test_the_scale_out_warning_follows_spike_r2():
    import json
    from pathlib import Path

    from gpubox.targets.sagemaker import target

    r2 = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/te/r.json").read_text())["r2"]
    assert target.RAY_SCALE_OUT_ERRORS is (r2["scale_out_errors"]["non_200"] > 0)
```

The T2 Ray test (Task 16) checks the warning's presence on a real plan.

- [ ] **Step 12: Run the gates**

Run: `make lint && make test`
Expected: pass. Total coverage stays at 95% or more.

- [ ] **Step 13: Commit (main session)**

```bash
git add src/gpubox/serve_runtime src/gpubox/invoke/sagemaker.py src/gpubox/targets/sagemaker/target.py \
  tests/unit/test_serve_runtime.py tests/unit/test_serve_media.py tests/unit/test_invoke_classify.py \
  tests/unit/test_sagemaker_target_paths.py pyproject.toml uv.lock
git commit -m "feat(runtime): gpubox_serve: routing, allowlist, limits, schemas, media, honest loading, error bodies"
```

---

### Task 15: Ray stubs per task, init for Ray tasks, in-process model tests

Each Ray catalog task gets one default `load` and `predict` (study 6.3). The code is generic: it is keyed by the task, and it serves every model of that task. The Hub library's pipeline is the default for every task it serves. The Auto classes with the model's own `task_specific_params` are the default for extractive QA and seq2seq, because transformers 5 removed those pipelines. The pooled image features, ASR and TTS paths cover the rest. Every stub that loads a head loads it with its Auto class first. The stub fails `load-failed` when the weights lack the head, so no random head ever answers. `init` of a Ray task writes a complete app on the runtime, with no EDIT markers. The agent edits it only if the model needs more. For a model the Hub library can't load (`default-load-unfit`), `init` writes the same app with `load` and `predict` EDIT-marked, and plan refuses `app-not-written` until the agent writes them. The custom skeleton moves onto the same runtime and keeps I1's `app-not-written` gate. Every Ray app follows PS4. Ray `num_cpus` and torch's threads = the IC's reserved cores (`GPUBOX_CPUS`). The app runs one model call at a time. Dynamic batching (`@serve.batch`, 8) runs only for the batchable tasks on a GPU, or with `goal = "throughput"`. Plan sets `GPUBOX_BATCH` with the matching scaling target: 8 with batching, else 2. `max_ongoing_requests` is 3, or 2 for generation, or 16 with batching, and as many requests queue. The Ray adapter gets `RAYSERVE_BACKEND_TIMEOUT=58`. The deployed contract goes into the bundle as `contract.json` at plan, so the runtime enforces exactly what plan showed and consent approved. The tests run in process on every T1 fixture model at its pinned sha. They import the stubs from `gpubox.serve_runtime` itself, so the coverage gate counts them. An app's copied `gpubox_serve/` is outside the measured source.

P6 rebase: `bundles.build` takes both P6's `roots=` and this task's `extra=` (Global Constraints). `render_task_app`, `copy_runtime`, `uses_runtime` and `runtime_warning` read and write through P6's safe reads and `housekeeping.create_new_file`.

**Files:**
- Create: `src/gpubox/serve_runtime/stubs/__init__.py`, `pipeline.py`, `qa.py`, `seq2seq.py`, `image_features.py`, `speech.py`, `oip.py`; `src/gpubox/templates/apps/task/deployment.py.tmpl`; `tests/fixtures/apps/oip_linear/deployment.py`; `tests/unit/test_task_app.py`; `tests/integration/hub/test_stubs_inprocess.py`
- Modify: `src/gpubox/templates/apps/skeleton/deployment.py` (on the runtime), `src/gpubox/templates/render.py` (`render_task_app`, `copy_runtime`, `runtime_sha256`, `runtime_warning`), `src/gpubox/serve_runtime/loading.py` (an unwritten `load` is 501), `src/gpubox/serve_runtime/ingress.py` (the 501), `src/gpubox/serve_runtime/contract.py` (`dumps`), `src/gpubox/ship/bundle.py` (`build(root, extra=None)`), `src/gpubox/targets/sagemaker/target.py` (contract into the bundle, `runtime-changed`, `runtime-missing`), `src/gpubox/targets/sagemaker/apply.py` (the same bundle), `src/gpubox/cli.py` (`_init` for Ray tasks), `src/gpubox/contracts/catalog.json` (only if spike R1 failed), `src/gpubox/targets/sagemaker/render.py` (`RAY_ENV`, `GPUBOX_CPUS`, `inp.env` on Ray), `src/gpubox/templates/render.py` (`unwritten` on the runtime skeleton), `tests/unit/test_app_written.py`, `tests/unit/test_sagemaker_render.py`, `tests/unit/test_sagemaker_target_paths.py`, `tests/helpers.py` (`app_module`), `tests/unit/test_skeleton.py`, `tests/integration/local/test_skeleton_served.py`, `tests/integration/aws/test_t2_skeleton.py`, `tests/integration/aws/conftest.py` (`LONG`), `tests/unit/test_no_model_specific_code.py` (`ALLOWED`), `Makefile` (`HUB` with the `models` group)

**Interfaces:**
- Consumes: Task 14 `Runtime.from_app`, `Call`, `Reply`, `ContractError`, `media`. Task 13 the `models` group, `tests/engines_local.weights_dir`. Task 10 `_init`'s engine branch, `Catalog.filled`. Task 9 `select`. Task 7 `TaskSpec.ray` (`stub`, `pipeline_task`, `heads`, `generation`), route `limits`.
- Produces:
  - `stubs.LIBRARY`, `stubs.library()`, `stubs.checked_load(auto: str, weights: str, **kw)` (raises `loading.PermanentLoadError`), `stubs.jsonable(x)`, `stubs.params(call, allowed: tuple[str, ...]) -> dict`, `stubs.device(gpus: int) -> int`, `stubs.png_base64(image) -> str`. Each stub module `load(weights: str, settings: dict, gpus: int = 0)` and `predict(model, call, settings: dict)`. `pipeline.BATCHABLE` and `pipeline.predict_batch(model, calls, settings) -> list` (each item an answer or that call's exception). `qa.WINDOW_BATCH`
  - `render.stub_module(task) -> str`, `render.task_settings(task, deployment) -> dict`, `render.task_batches(task) -> bool`, `render.RAY_BATCH = 8`. `targets.sagemaker.render.RAY_ENV` with `RAYSERVE_BACKEND_TIMEOUT=58`. The Ray container env `GPUBOX_CPUS` (render) and `GPUBOX_BATCH` (plan)
  - `settings` (written into each app's deployment.py): `{"task", "pipeline_task", "deployment", "max_time_s"}`
  - `render.render_task_app(app_dir: Path, *, task: str, deployment: str, mask: str = "[MASK]", unfit: str = "") -> list[str]` (`unfit`: why the default can't load the model, and `render_task_app` then EDIT-marks `load` and `predict`). `render.copy_runtime(app_out: Path) -> None`. `render.runtime_sha256() -> str`. `render.runtime_warning(app_dir: Path) -> dict | None` (code `runtime-changed`). `render.uses_runtime(app_dir: Path) -> bool`
  - `contract.dumps(d: dict) -> bytes`. `bundles.build(root: Path, extra: dict[str, bytes] | None = None) -> Bundle`
  - `tests.helpers.app_module(app_dir: Path) -> dict` (app/deployment.py without the Ray import, decorator and `bind()`)
  - refusal `runtime-missing`, warning `runtime-changed`

- [ ] **Step 1: An unwritten `load` is 501, not a load failure** (study 5: "a half-written app says what's missing"). In `src/gpubox/serve_runtime/loading.py`, give `Loaded` an `unwritten: str | None` attribute. In `__init__`'s attempt loop, catch `NotImplementedError` before `Exception` and end the loop at once, with no retry and no restart:

```python
            except NotImplementedError as e:  # the skeleton's EDIT marker: not a failure, just not written yet
                self.unwritten = str(e) or "load() isn't written yet"
                break
```

(Set `self.unwritten = None` with the other attributes. Drop `NotImplementedError` from `PERMANENT`, which it no longer reaches. Log `"unwritten"` as the status.) In `ingress.Runtime.handle`, add this before the `load-failed` check:

```python
        if self.loaded.unwritten is not None:
            return error(family, 501, "not-implemented", self.loaded.unwritten, **at)
```

and a case in `tests/unit/test_serve_runtime.py`:

```python
def test_an_unwritten_load_is_501_with_what_to_edit(tmp_path):
    def load(weights):
        raise NotImplementedError("load() isn't written yet: edit app/deployment.py")

    r = client(Runtime.from_app(app_dir(tmp_path, "custom"), load=load, predict=classify)).post("/predict", json={})
    assert r.status_code == 501 and "edit app/deployment.py" in r.json()["error"]
```

- [ ] **Step 2: Write the stubs' shared module `src/gpubox/serve_runtime/stubs/__init__.py`**

```python
"""Default load and predict per Ray task (task-endpoints study 6.3): generic code keyed by the task, used for every
model of that task. It reads only the model's own files and generic metadata, never a model ID. The library is the
Hub's standard model library, the one way weights load generically (study 2.1); only this module names it."""

from __future__ import annotations

import base64
import importlib
import io

from ..errors import ContractError
from ..loading import PermanentLoadError

LIBRARY = "transformers"
MAX_TOP_K = 32


def library():
    return importlib.import_module(LIBRARY)


def device(gpus: int) -> int:
    return 0 if gpus else -1


def checked_load(auto: str, weights: str, **kw):
    """Load with the task's Auto class and refuse weights that lack its head: the library would attach a randomly
    initialised one with only a warning, and answer with plausible noise (study 2.2, Architecture)."""
    model, info = getattr(library(), auto).from_pretrained(weights, output_loading_info=True, **kw)
    missing = list(info.get("missing_keys") or [])
    if missing:  # permanent: no retry or replica restart loads a head the files don't have
        raise PermanentLoadError(f"the weights lack {len(missing)} parameters {auto} needs (first: {missing[0]}): a "
                                 "randomly initialised head would answer; this model isn't fine-tuned for the task")
    return model.eval()


def params(call, allowed: tuple[str, ...]) -> dict:
    p = call.doc.get("parameters") if isinstance(call.doc, dict) else None
    if p is None:
        return {}
    extra = sorted(set(p) - set(allowed))
    if extra:
        raise ContractError(400, "unsupported-parameter", f"{call.route.path} takes parameters "
                            f"{', '.join(allowed) or 'none'}; not {', '.join(extra)}", param=f"/parameters/{extra[0]}")
    top_k = p.get("top_k")
    if isinstance(top_k, int) and top_k > MAX_TOP_K:
        raise ContractError(400, "invalid-request", f"top_k is at most {MAX_TOP_K}", param="/parameters/top_k")
    return dict(p)


def jsonable(x):
    """Pipeline output as JSON: numpy and torch scalars and arrays become numbers and lists."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "item"):
        return x.item()
    return x


def png_base64(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
```

Add the guard entry to `tests/unit/test_no_model_specific_code.py` `ALLOWED`:

```python
    (
        "src/gpubox/serve_runtime/stubs/__init__.py",
        'LIBRARY = "transformers"',
        1,
        "the Hub's standard model library, the generic way the Ray task stubs load any model of a task (study 2.1, 6.3)",
    ),
```

No other stub file names it (they call `library()`), and their docstrings say "the Hub library".

- [ ] **Step 3: Write `src/gpubox/serve_runtime/stubs/pipeline.py`**

```python
"""The default for the tasks the Hub library's pipeline serves (study 6.3): text, token and zero-shot classification,
fill-mask, image and zero-shot image classification, object and zero-shot object detection, segmentation, captioning
and audio classification. The head is loaded with its Auto class and checked first (checked_load); the output is the
task's HF spec shape; parameters outside the spec's list are refused, not ignored."""

from __future__ import annotations

import json

from ..errors import ContractError
from . import checked_load, device, jsonable, library, params, png_base64

AUTO = {
    "text-classification": "AutoModelForSequenceClassification",
    "zero-shot-classification": "AutoModelForSequenceClassification",
    "token-classification": "AutoModelForTokenClassification",
    "fill-mask": "AutoModelForMaskedLM",
    "image-classification": "AutoModelForImageClassification",
    "object-detection": "AutoModelForObjectDetection",
    "zero-shot-object-detection": "AutoModelForZeroShotObjectDetection",
    "audio-classification": "AutoModelForAudioClassification",
}
PARAMS = {
    "text-classification": ("top_k", "function_to_apply"),
    "token-classification": ("aggregation_strategy", "ignore_labels", "stride"),
    "zero-shot-classification": ("candidate_labels", "hypothesis_template", "multi_label"),
    "fill-mask": ("top_k", "targets"),
    "image-classification": ("top_k", "function_to_apply"),
    "zero-shot-image-classification": ("candidate_labels", "hypothesis_template"),
    "object-detection": ("threshold",),
    "image-segmentation": ("threshold", "mask_threshold", "overlap_mask_area_threshold", "subtask"),
    "zero-shot-object-detection": ("candidate_labels", "threshold"),
    "image-to-text": ("max_new_tokens",),
    "audio-classification": ("top_k",),
}
IMAGE = frozenset({"image-classification", "zero-shot-image-classification", "object-detection", "image-segmentation",
                   "zero-shot-object-detection", "image-to-text"})
# One input per call and one answer per input, so Serve's dynamic batch can join calls (PS4: on a GPU, or for the
# throughput goal). Zero-shot (labels per call), detection, segmentation and captioning stay one call at a time.
BATCHABLE = frozenset({"text-classification", "token-classification", "fill-mask", "image-classification",
                       "audio-classification"})
MAX_NEW_TOKENS = 256


def load(weights: str, settings: dict, gpus: int = 0):
    task = settings["pipeline_task"]
    model = checked_load(AUTO[task], weights) if task in AUTO else weights
    return library().pipeline(task, model=model, device=device(gpus))


def _input(pipe, call, task: str):
    if task in IMAGE:
        return call.image()
    if task == "audio-classification":
        samples, sr = call.audio(target_sr=pipe.feature_extractor.sampling_rate)
        return {"raw": samples, "sampling_rate": sr}
    return call.doc["inputs"]


def _prepare(pipe, call, settings: dict):
    """The pipeline's input and keyword arguments for one call, every check before the model runs."""
    task = settings["pipeline_task"]
    kw = params(call, PARAMS[task])
    x = _input(pipe, call, task)
    if task == "text-classification" and "function_to_apply" not in kw and pipe.model.config.problem_type == "regression":
        kw["function_to_apply"] = "none"  # a regression scorer's raw value, never squashed
    if task == "image-to-text":
        kw = {"generate_kwargs": {"max_new_tokens": min(int(kw.get("max_new_tokens", 64)), MAX_NEW_TOKENS),
                                  "max_time": settings["max_time_s"]}}
    if task == "fill-mask":
        mask = pipe.tokenizer.mask_token
        if any(mask not in t for t in (x if isinstance(x, list) else [x])):
            raise ContractError(400, "invalid-request", f"each input needs the mask token {mask}", param="/inputs")
    return x, kw


def _shape(call, task: str, out):
    """One call's answer in the task's HF spec shape."""
    if task == "zero-shot-classification":
        rows = out if isinstance(out, list) else [out]
        shaped = [[{"label": label, "score": score} for label, score in zip(r["labels"], r["scores"], strict=True)]
                  for r in rows]
        return jsonable(shaped if isinstance(out, list) else shaped[0])
    if task == "image-segmentation":
        limit = call.route.limits.get("max_masks", 32)
        out = sorted(out, key=lambda m: -(m.get("score") or 0))[:limit]
        return [{"label": m["label"], "score": jsonable(m.get("score")), "mask": png_base64(m["mask"])} for m in out]
    if task in BATCHABLE and not isinstance(out, list):
        out = [out]  # in a batch, a top-1 classification is one dict per input; alone it is a list of one
    return jsonable(out)


def predict(pipe, call, settings: dict):
    x, kw = _prepare(pipe, call, settings)
    return _shape(call, settings["pipeline_task"], pipe(x, **kw))


def predict_batch(pipe, calls: list, settings: dict) -> list:
    """Serve's dynamic batch (the task app's @serve.batch method, on the model thread): calls with the same
    parameters run as one pipeline batch, and each gets the answer predict gives it alone. A call's own failure (a
    ContractError, or the batch's exception) is its item, which the runtime raises for that call only."""
    task = settings["pipeline_task"]
    out: list = [None] * len(calls)
    groups: dict[str, tuple[dict, list]] = {}
    for i, call in enumerate(calls):
        try:
            x, kw = _prepare(pipe, call, settings)
        except ContractError as e:
            out[i] = e
            continue
        groups.setdefault(json.dumps(kw, sort_keys=True, default=str), (kw, []))[1].append((i, call, x))
    for kw, items in groups.values():
        try:
            answers = pipe([x for _, _, x in items], batch_size=len(items), **kw)
        except Exception as e:  # the batch failed: each of its calls answers with the cause
            for i, _, _ in items:
                out[i] = e
            continue
        for (i, call, _), answer in zip(items, answers, strict=True):
            out[i] = _shape(call, task, answer)
    return out
```

- [ ] **Step 4: Write `qa.py`, `seq2seq.py`, `image_features.py`, `speech.py` and `oip.py`** in `src/gpubox/serve_runtime/stubs/`:

```python
# qa.py
"""Extractive question answering (study 6.3): the Auto class for the span head and the best span over the context,
scored start x end, at most max_answer_len tokens, across overlapping windows of a long context. The library's QA
pipeline is gone in its version 5, so this is that algorithm, generically."""

from __future__ import annotations

from ..errors import ContractError
from . import checked_load, library, params

ALLOWED = ("max_answer_len", "max_seq_len", "doc_stride")
WINDOW_BATCH = 8  # windows per forward pass: memory stays flat however long the context


def load(weights: str, settings: dict, gpus: int = 0):
    model = checked_load("AutoModelForQuestionAnswering", weights)
    return (model.to("cuda") if gpus else model), library().AutoTokenizer.from_pretrained(weights)


def predict(m, call, settings: dict):
    import torch

    model, tok = m
    p = params(call, ALLOWED)
    q, ctx = call.doc["inputs"]["question"], call.doc["inputs"]["context"]
    limit = min(int(p.get("max_seq_len", 384)), tok.model_max_length)
    enc = tok(q, ctx, truncation="only_second", max_length=limit, stride=int(p.get("doc_stride", 128)),
              return_overflowing_tokens=True, return_offsets_mapping=True, padding=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")
    windows = [enc.sequence_ids(i) for i in range(len(offsets))]
    enc.pop("overflow_to_sample_mapping", None)
    most = call.route.limits.get("max_windows", 32)
    if len(windows) > most:  # each window is a forward pass: bound the work inside the 60 s reply cap
        raise ContractError(400, "input-too-long", f"the context needs {len(windows)} windows of {limit} tokens; at "
                            f"most {most}: send a shorter context", param="/inputs/context")
    starts, ends = [], []
    with torch.inference_mode():
        for k in range(0, len(windows), WINDOW_BATCH):
            out = model(**{key: v[k:k + WINDOW_BATCH].to(model.device) for key, v in enc.items()})
            starts.append(out.start_logits.cpu())
            ends.append(out.end_logits.cpu())
    start_logits, end_logits = torch.cat(starts), torch.cat(ends)
    longest, best = int(p.get("max_answer_len", 30)), None
    for i, seq in enumerate(windows):
        idx = torch.tensor([j for j, s in enumerate(seq) if s == 1])
        if not len(idx):  # the question filled the window
            continue
        start, end = start_logits[i].softmax(-1)[idx], end_logits[i].softmax(-1)[idx]
        grid = torch.tril(torch.triu(start[:, None] * end[None, :]), longest - 1)
        score, flat = grid.flatten().max(0)
        a, b = divmod(int(flat), len(idx))
        span = (float(score), int(offsets[i][idx[a]][0]), int(offsets[i][idx[b]][1]))
        best = span if best is None or span[0] > best[0] else best
    score, s, e = best or (0.0, 0, 0)
    return {"answer": ctx[s:e], "score": score, "start": s, "end": e}
```

```python
# seq2seq.py
"""Summarization and text2text (study 6.3): the Auto class for sequence-to-sequence models, the model's own
task_specific_params (its prefix and generation settings) and generation_config.json, generation stopped at max_time
(55 s, inside SageMaker's 60 s). The library's pipelines for these tasks are gone in its version 5."""

from __future__ import annotations

from . import checked_load, library, params

GENERATE = ("max_new_tokens", "min_new_tokens", "num_beams", "do_sample", "temperature", "top_p", "top_k",
            "repetition_penalty", "no_repeat_ngram_size", "length_penalty", "early_stopping")
KEY = {"summarization": "summary_text", "text2text-generation": "generated_text"}
MAX_NEW_TOKENS = 1024


def load(weights: str, settings: dict, gpus: int = 0):
    model = checked_load("AutoModelForSeq2SeqLM", weights)
    return (model.to("cuda") if gpus else model), library().AutoTokenizer.from_pretrained(weights)


def predict(m, call, settings: dict):
    import torch

    model, tok = m
    task = settings["task"]
    p = params(call, ("generate_parameters", "clean_up_tokenization_spaces", "truncation"))
    own = dict((model.config.task_specific_params or {}).get(task.split("-")[0], {}))
    prefix = str(own.pop("prefix", ""))
    asked = {k: v for k, v in (p.get("generate_parameters") or {}).items() if k in GENERATE}
    gen = {**{k: v for k, v in own.items() if k in GENERATE or k in {"max_length", "min_length"}}, **asked}
    gen["max_new_tokens"] = min(int(gen.get("max_new_tokens", 256)), MAX_NEW_TOKENS)
    gen.pop("max_length", None)
    texts = call.doc["inputs"] if isinstance(call.doc["inputs"], list) else [call.doc["inputs"]]
    limit = tok.model_max_length if tok.model_max_length < 100_000 else 1024
    enc = tok([prefix + t for t in texts], truncation=True, max_length=limit, padding=True, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**{k: v.to(model.device) for k, v in enc.items()}, **gen, max_time=settings["max_time_s"])
    decoded = tok.batch_decode(out, skip_special_tokens=True,
                               clean_up_tokenization_spaces=bool(p.get("clean_up_tokenization_spaces", True)))
    return [{KEY[task]: t} for t in decoded]  # the HF spec's output is a list, one item per input
```

```python
# image_features.py
"""Image embeddings (study 3): the Hub library's image-feature-extraction pipeline, pooled; HF feature-extraction's
output shape, [[float]]. HF publishes no request spec for this task, so the body is the raw image."""

from __future__ import annotations

from . import device, jsonable, library


def load(weights: str, settings: dict, gpus: int = 0):
    return library().pipeline("image-feature-extraction", model=weights, device=device(gpus))


def predict(pipe, call, settings: dict):
    out = jsonable(pipe(call.image(), pool=True))
    return out if out and isinstance(out[0], list) else [out]
```

```python
# speech.py
"""Speech to text and text to speech (study 3): the Hub library's pipelines. ASR takes raw audio, or OpenAI's
multipart `file` on /v1/audio/transcriptions (spike R1), resampled to the model's rate, chunked past 30 s, at most
max_audio_seconds. TTS writes WAV or FLAC, and MP3 where the image's libsndfile writes it; OpenAI's options it can't
honour (another voice, another speed) are refused, not ignored."""

from __future__ import annotations

import io

from ..errors import ContractError
from ..ingress import Reply
from . import device, library

FORMATS = {"wav": ("WAV", "audio/wav"), "flac": ("FLAC", "audio/flac"), "mp3": ("MP3", "audio/mpeg")}


def load(weights: str, settings: dict, gpus: int = 0):
    task = "automatic-speech-recognition" if settings["task"] == "automatic-speech-recognition" else "text-to-speech"
    return library().pipeline(task, model=weights, device=device(gpus))


def _asr(pipe, call, settings: dict):
    samples, sr = call.audio(target_sr=pipe.feature_extractor.sampling_rate)
    long = len(samples) / sr > 30
    kw = {"chunk_length_s": 30} if long else {}
    if str(getattr(pipe, "type", "")).startswith("seq2seq"):  # a decoder (Whisper): stop generating inside 60 s
        kw["generate_kwargs"] = {"max_time": settings["max_time_s"]}
    out = pipe({"raw": samples, "sampling_rate": sr}, **kw)
    text = str(out["text"]).strip()
    if call.route.path != "/v1/audio/transcriptions":
        return {"text": text}
    fmt = call.form["response_format"].data.decode() if "response_format" in call.form else "json"
    if fmt == "text":
        return Reply(text.encode("utf-8"), "text/plain; charset=utf-8")
    if fmt != "json":
        raise ContractError(400, "unsupported-parameter", "response_format takes json or text", param="response_format")
    return {"text": text}


def _tts(pipe, call, settings: dict):
    import numpy as np
    import soundfile

    openai = call.route.path == "/v1/audio/speech"
    doc = call.doc
    text = doc["input"] if openai else doc["inputs"]
    fmt = str(doc.get("response_format") or ("mp3" if openai else "wav"))
    if openai and doc.get("voice") not in (None, "default"):
        raise ContractError(400, "unsupported-parameter", 'this model has one voice: "default"', param="/voice")
    if openai and float(doc.get("speed", 1.0)) != 1.0:
        raise ContractError(400, "unsupported-parameter", "speed other than 1.0 isn't supported", param="/speed")
    if fmt not in FORMATS or FORMATS[fmt][0] not in soundfile.available_formats():
        writable = [f for f, (sf, _) in FORMATS.items() if sf in soundfile.available_formats()]
        raise ContractError(400, "unsupported-parameter", f"response_format takes {', '.join(writable)}",
                            param="/response_format")
    out = pipe(text)
    buf = io.BytesIO()
    soundfile.write(buf, np.asarray(out["audio"], dtype="float32").squeeze(), int(out["sampling_rate"]),
                    format=FORMATS[fmt][0])
    return Reply(buf.getvalue(), FORMATS[fmt][1])


def predict(pipe, call, settings: dict):
    return _asr(pipe, call, settings) if settings["task"] == "automatic-speech-recognition" else _tts(pipe, call, settings)
```

```python
# oip.py
"""The Open Inference Protocol V2 contract (study 3, "Tensor"): the metadata route answers from the app's settings;
inference is the app's own (501 until app/deployment.py writes it), with the request validated against the vendored
inference_request schema by the runtime."""

from __future__ import annotations


def load(weights: str, settings: dict, gpus: int = 0):
    return None


def predict(model, call, settings: dict):
    if call.route.shape == "oip.metadata":
        return {"name": settings["deployment"], "versions": [], "platform": "gpubox-ray", "inputs": [], "outputs": []}
    raise NotImplementedError("inference isn't written yet: write predict in app/deployment.py")
```

- [ ] **Step 5: Write the task app template `src/gpubox/templates/apps/task/deployment.py.tmpl`**

```python
"""A Ray Serve app for the SageMaker Ray image, written by `gpubox init` for task {task}. gpubox's contract runtime
(app/gpubox_serve/, copied by init) serves the task's routes: {routes}. load and predict below are the task's
defaults (gpubox_serve/stubs/{stub}.py), generic for every model of the task; replace them only if this model needs
more (and predict_batch with predict, when the task batches). The routes, limits and errors are the contract plan
shows; plan puts contract.json in the bundle.

gpubox sets on the container: GPUBOX_WEIGHTS (the staged files), GPUBOX_GPUS (GPUs of this copy), GPUBOX_CPUS (the
copy's reserved cores: Ray's num_cpus and torch's threads, PS4) and GPUBOX_BATCH (8 when plan turns on dynamic
batching: a batchable task on a GPU, or goal = "throughput"; else 1)."""

import os
from pathlib import Path

from gpubox_serve.ingress import Reply, Runtime  # noqa: F401  Reply: return one for a non-JSON answer
from gpubox_serve.stubs import {stub} as stub
from ray import serve

APP = Path(__file__).resolve().parent
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
GPUS = int(os.environ.get("GPUBOX_GPUS") or 0)
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)
SETTINGS = {settings}
BATCH = int(os.environ.get("GPUBOX_BATCH") or 1) if SETTINGS["task"] in getattr(stub, "BATCHABLE", ()) else 1
# PS4 and perf study 2.4: 1.5 x the scaling target 2 ({max_ongoing} for this task), or 16 so a batch of 8 can fill;
# as many again wait in Serve's queue, and past that Serve answers 503 at once instead of queueing past 60 s.
MAX_ONGOING = 16 if BATCH > 1 else {max_ongoing}


def load(weights: str):
    return stub.load(weights, SETTINGS, gpus=GPUS)


def predict(model, call):
    return stub.predict(model, call, SETTINGS)


def predict_batch(model, calls):
    return stub.predict_batch(model, calls, SETTINGS)


@serve.deployment(max_ongoing_requests=MAX_ONGOING, max_queued_requests=MAX_ONGOING,
                  ray_actor_options={{"num_cpus": CPUS, **({{"num_gpus": GPUS}} if GPUS else {{}})}})
class App:
    def __init__(self):
        self.runtime = Runtime.from_app(APP, load=load, predict=predict, weights=WEIGHTS,  # loads here (study 6.2)
                                        batch=self.batched if BATCH > 1 else None)

    async def __call__(self, request):
        return await self.runtime.handle(request)

    @serve.batch(max_batch_size=BATCH, batch_wait_timeout_s=0.01)
    async def batched(self, calls):
        return await self.runtime.run(predict_batch, self.runtime.loaded.model, calls)

    def check_health(self):
        self.runtime.check_health()


app = App.bind()
```

`max_ongoing` is 2 for generation tasks (`ray.generation` true: summarization, text2text, captioning, ASR, TTS). Each of their calls may run up to `max_time` (55 s), so fewer calls wait inside a copy. For every other task `max_ongoing` is 3 (1.5 x the template's target 2, Ray's guidance in the perf study). For a model the default can't load (`unfit`, Task 9's `default-load-unfit`), `render_task_app` replaces the `load`, `predict` and `predict_batch` definitions with EDIT-marked ones:

```python
def load(weights: str):
    """EDIT: {unfit}, so the task's default can't load this model: load it from `weights` (the staged files) and
    return it. List what it imports in code/requirements.txt."""
    raise NotImplementedError("load() isn't written yet: this model needs its own load (edit app/deployment.py)")


def predict(model, call):
    """EDIT: answer one request in the task's shape (the contract's routes above; call.doc is the parsed body)."""
    raise NotImplementedError("predict() isn't written yet: edit app/deployment.py")


def predict_batch(model, calls):
    return [predict(model, call) for call in calls]
```

(Its `predict_batch` answers a batch call by call, so plan's batching changes nothing for it until the agent writes a real one.)

- [ ] **Step 6: Move the custom skeleton onto the runtime.** Replace `src/gpubox/templates/apps/skeleton/deployment.py` with:

```python
"""A Ray Serve app for the SageMaker Ray image, written by `gpubox init`, for your own code. Edit it to load and call
your model.

gpubox stages the model's files and sets these on the container:
- GPUBOX_WEIGHTS: the directory that holds the staged files (read-only);
- GPUBOX_MODEL_ID and GPUBOX_REVISION: the Hub repo ID and the commit sha they came from;
- GPUBOX_GPUS: how many GPUs this copy has (unset on a CPU instance);
- GPUBOX_CPUS: the copy's reserved cores (Ray's num_cpus below, and torch's threads in the model thread).

Write `load` and `predict` below (each marked EDIT), and list what they import in code/requirements.txt. gpubox's
contract runtime (app/gpubox_serve/) does the rest, the same for every app: `route=<path>` in CustomAttributes picks
the route ([invoke] routes in gpubox.toml lists them; /predict by default), unknown routes get 404 with the list, the
load runs once when the copy starts (requests wait for it), on one model thread that then runs one predict at a time;
a load that raises is tried again, then answers 500 load-failed with its cause; an unwritten function answers 501,
and a body over 6 MiB gets 413. Never start threads of your own above GPUBOX_CPUS (PS4: they only contend).
"""

import os
from pathlib import Path

from gpubox_serve.ingress import Reply, Runtime  # noqa: F401  Reply: return one for a non-JSON answer
from ray import serve

APP = Path(__file__).resolve().parent
WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "")
REVISION = os.environ.get("GPUBOX_REVISION", "")
GPUS = int(os.environ.get("GPUBOX_GPUS") or 0)
CPUS = float(os.environ.get("GPUBOX_CPUS") or 1)


def load(weights: str):
    """EDIT: load the model from `weights`, the directory of staged files, and return it. It runs once, when the
    copy starts."""
    raise NotImplementedError("load() isn't written yet: edit app/deployment.py and app/code/requirements.txt")


def predict(model, call):
    """EDIT: answer one request. `model` is what `load` returned. `call.doc` is the JSON body, parsed (`call.body`
    the raw bytes, `call.content_type` their type, `call.route.path` the route). Return anything JSON can encode,
    or Reply(bytes, content_type)."""
    raise NotImplementedError("predict() isn't written yet: edit app/deployment.py")


HANDLERS = {}  # optional: route path -> function(model, call), for an [invoke] route with a function of its own


# PS4: 1.5 x the scaling target 2, as many queued, then 503 at once (never a queue past SageMaker's 60 s).
@serve.deployment(max_ongoing_requests=3, max_queued_requests=3,
                  ray_actor_options={"num_cpus": CPUS, **({"num_gpus": GPUS} if GPUS else {})})
class App:
    def __init__(self):
        self.runtime = Runtime.from_app(APP, load=load, predict=predict, handlers=HANDLERS, weights=WEIGHTS)

    async def __call__(self, request):
        return await self.runtime.handle(request)

    def check_health(self):
        self.runtime.check_health()


app = App.bind()
```

- [ ] **Step 7: Render task apps and copy the runtime** in `src/gpubox/templates/render.py`:

```python
RUNTIME = "serve_runtime"  # gpubox's package, copied into apps as app/gpubox_serve/
STUB_MODULES = {"asr": "speech", "tts": "speech", "image-features": "image_features"}  # catalog stub -> module
RUNTIME_DIR = "gpubox_serve"
TASK_TEMPLATE = "apps/task/deployment.py.tmpl"


def _runtime_files():
    root = resources.files("gpubox").joinpath(RUNTIME)
    return [(rel, src) for rel, src in _walk(root) if rel.endswith(".py")]


def runtime_sha256() -> str:
    h = hashlib.sha256()
    for rel, src in _runtime_files():
        h.update(rel.encode() + b"\0" + src.read_bytes() + b"\0")
    return h.hexdigest()


def copy_runtime(app_out: Path) -> None:
    from gpubox.serve_runtime import RUNTIME_VERSION

    dest = app_out / RUNTIME_DIR
    for rel, src in _runtime_files():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(src.read_bytes())
    stamp = {"runtime": RUNTIME_VERSION, "sha256": runtime_sha256()}
    (dest / "VERSION").write_text(json.dumps(stamp, sort_keys=True) + "\n")


def uses_runtime(app_dir: Path) -> bool:
    code = app_dir / "app" / CODE
    return code.is_file() and "gpubox_serve" in code.read_text(encoding="utf-8", errors="replace")


def runtime_warning(app_dir: Path) -> dict | None:
    stamp = app_dir / "app" / RUNTIME_DIR / "VERSION"
    if not stamp.is_file():
        return None
    copied = json.loads(stamp.read_text()).get("sha256")
    if copied == runtime_sha256():
        return None
    return {"code": "runtime-changed", "message": "app/gpubox_serve differs from this gpubox's contract runtime; the "
            "app's copy is what deploys (its bytes are in the bundle hash). Re-run gpubox init into a new directory "
            "to take the current one"}


RAY_BATCH = 8  # @serve.batch's size when plan turns batching on (PS4's t2-b8-a0)


def stub_module(task: str) -> str:
    from gpubox.contracts import catalog

    stub = catalog.load().task(task).ray["stub"]
    return STUB_MODULES.get(stub, stub)


def task_settings(task: str, deployment: str) -> dict:
    """The SETTINGS a task app's deployment.py holds: what its stub reads."""
    from gpubox.contracts import catalog

    cat = catalog.load()
    return {
        "task": task,
        "pipeline_task": cat.task(task).ray.get("pipeline_task", ""),
        "deployment": deployment,
        "max_time_s": cat.contract(task, "ray", deployment=deployment).primary.limits.get("max_time_s", 55),
    }


def task_batches(task: str) -> bool:
    """Whether the task's default batches (its stub's BATCHABLE): plan turns GPUBOX_BATCH on only then."""
    from gpubox.contracts import catalog

    spec = catalog.load().task(task)
    if spec is None or task == "custom" or "ray" not in spec.engines:
        return False
    module = importlib.import_module(f"gpubox.serve_runtime.stubs.{stub_module(task)}")
    return task in getattr(module, "BATCHABLE", ())


def render_task_app(app_dir: Path, *, task: str, deployment: str, mask: str = "[MASK]", unfit: str = "") -> list[str]:
    """A complete Ray app for a catalog task (study 6.1): deployment.py from the task template, config.yaml, the
    runtime and the task's vendored schemas, and an example per route under examples/. No code/requirements.txt: the
    app needs nothing the image lacks, so plan renders it network-isolated. `unfit` (why the task's default can't
    load this model) writes load and predict EDIT-marked instead, for the agent; plan refuses app-not-written until
    they are written."""
    from gpubox.contracts import catalog

    cat = catalog.load()
    spec, contract = cat.task(task), cat.contract(task, "ray", deployment=deployment)
    out = app_dir / "app"
    out.mkdir(parents=True, exist_ok=True)
    text = resources.files("gpubox.templates").joinpath(TASK_TEMPLATE).read_text(encoding="utf-8")
    code = text.format(
        task=task, routes=", ".join(contract.paths()), stub=stub_module(task),
        settings=repr(task_settings(task, deployment)), max_ongoing=2 if spec.ray.get("generation") else 3,
    )
    if unfit:
        start, end = code.index("def load(weights: str):"), code.index("@serve.deployment")
        code = code[:start] + TASK_EDIT.format(unfit=unfit) + "\n\n" + code[end:]
    (out / CODE).write_text(code, encoding="utf-8")
    config = resources.files("gpubox.templates").joinpath(SKELETON, "config.yaml").read_bytes()
    (out / "config.yaml").write_bytes(config)
    copy_runtime(out)
    schemas = resources.files("gpubox.contracts").joinpath("schemas")
    for r in contract.routes:
        if r.schema:
            dest = out / "schemas" / f"{r.schema}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(schemas.joinpath(f"{r.schema}.json").read_bytes())
    examples = app_dir / "examples"
    examples.mkdir(exist_ok=True)
    for r in contract.routes:
        if r.example and not (examples / r.example).exists():
            (examples / r.example).write_bytes(cat.filled(r.example, mask))
    return [CODE, "config.yaml", RUNTIME_DIR, "schemas"]
```

(imports: `json`, `importlib`. `TASK_EDIT` is the EDIT-marked block of Step 5, a module constant with `{unfit}` its one placeholder.) `render_app` (the custom skeleton) also calls `copy_runtime(out)` after it writes its files.

**Keep I1's `app-not-written` gate on the runtime.** The skeleton now hands `load` and `predict` to `Runtime.from_app`. It no longer calls `load(WEIGHTS)`, and it no longer dispatches through `ROUTES`. So `render.unwritten` would find nothing unwritten, and plan would deploy an app that can only fail its smoke after the endpoint bills. In `src/gpubox/templates/render.py`:

```python
def _passed(tree: ast.Module, name: str) -> bool:
    """`name=name` as a keyword of a call: the app hands the function to Runtime.from_app."""
    return any(isinstance(n, ast.Call) and any(k.arg == name and isinstance(k.value, ast.Name) and k.value.id == name
                                               for k in n.keywords) for n in ast.walk(tree))


def _handlers_empty(tree: ast.Module) -> bool:
    """HANDLERS is absent or an empty dict literal: no route has a function of its own."""
    found = [n.value for n in tree.body
             if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "HANDLERS" for t in n.targets)]
    return not found or (len(found) == 1 and isinstance(found[0], ast.Dict) and not found[0].keys)
```

In `unwritten`, the load condition becomes `name == "load" and (_calls(tree, "load") or _passed(tree, "load"))`. The predict condition becomes `name == "predict" and (_every_route_goes_to(tree, "predict") or (_passed(tree, "predict") and _handlers_empty(tree)))`. In `tests/unit/test_app_written.py`, change the skeleton-specific edits to the new skeleton's text:
  - `PREDICT`'s message stays.
  - `WRITTEN_PREDICT = "    return {'files': model, 'payload': call.doc}"`.
  - In `test_a_written_app_is_never_refused`, the routed case becomes `.replace("HANDLERS = {}", 'HANDLERS = {"/predict": embed}')`, with `def embed(model, call):\n    return model` inserted before it. The own-load case becomes `.replace("load=load", "load=lambda w: sorted(os.listdir(w))")`.
  - In `test_routes_that_arent_a_literal_dict_of_predict_leave_predict_alone`, the edit becomes `.replace("HANDLERS = {}", 'HANDLERS = dict([("/predict", predict)])')`.

Add:

```python
def test_a_task_app_init_wrote_for_an_unfit_model_is_unwritten_and_a_complete_one_never(tmp_path):
    from gpubox.templates.render import render_task_app

    render_task_app(tmp_path / "unfit", task="text-to-speech", deployment="dep-1a2b3c",
                    unfit="this repo has only raw checkpoint files")
    assert unwritten(tmp_path / "unfit", skeleton_sha256()) == BOTH
    render_task_app(tmp_path / "done", task="text-to-speech", deployment="dep-1a2b3c")
    assert unwritten(tmp_path / "done", skeleton_sha256()) == []
```

`_init` records `skeleton_sha256` (the gate's arming record) for the custom skeleton, as today, and for an `unfit` task app. A complete task app has nothing to write, so `_init` records none.

- [ ] **Step 8: The deployed contract goes into the bundle.** In `src/gpubox/serve_runtime/contract.py` add:

```python
def dumps(d: dict) -> bytes:
    """contract.json's bytes: canonical, so plan's and apply's bundles hash the same."""
    return json.dumps(d, sort_keys=True, indent=1).encode("utf-8") + b"\n"
```

In `src/gpubox/ship/bundle.py`, change `build(root)` to `build(root: Path, extra: dict[str, bytes] | None = None)`. It takes the files on disk first, and skips any whose relative path is a key of `extra`. It then adds each `extra` item in sorted order as a regular file (mode 0644, mtime 0, its name in `rels`), scanned like the others. In `plan_deploy`, build the contract before the bundle: move the `contract = catalog.load().contract(...)` lines above `if sel.engine == "ray":`. Build the bundle with `bundles.build(where / "app", extra={"contract.json": contract_dumps(contract.to_dict())})`. There, also refuse an app whose code imports the runtime but lacks it, and warn on a changed copy:

```python
        if uses_runtime(where) and not (where / "app" / "gpubox_serve").is_dir():
            raise GpuboxError("preflight", "runtime-missing", "app/deployment.py uses gpubox_serve, and app/gpubox_serve/ "
                              "is missing", "re-run gpubox init into a new directory and copy your load and predict over")
        changed = runtime_warning(where)
        if changed:
            warnings.append(changed)
```

(`warnings` is created earlier for this. Move `warnings = []` above the bundle build.) In `src/gpubox/targets/sagemaker/apply.py`, the bundle step builds the same bytes: `bundles.build(app_dir / "app", extra={"contract.json": contract_dumps(plan["contract"])} if plan.get("contract") else None)`. Add to `tests/unit/test_bundle.py` (or the bundle test file this repo has):

```python
def test_extra_files_join_the_bundle_and_override_the_disk(tmp_path):
    from gpubox.ship.bundle import build

    (tmp_path / "deployment.py").write_text("x = 1\n")
    (tmp_path / "contract.json").write_text("stale\n")
    a = build(tmp_path, extra={"contract.json": b'{"v": 1}\n'})
    b = build(tmp_path, extra={"contract.json": b'{"v": 1}\n'})
    assert a.sha256 == b.sha256 and a.files == ("deployment.py", "contract.json")
    assert build(tmp_path, extra={"contract.json": b'{"v": 2}\n'}).sha256 != a.sha256
```

**The Ray container's env and scaling target (PS4).** In `src/gpubox/targets/sagemaker/render.py`, set `RAY_ENV = {"RAY_prestart_worker_first_driver": "0", "RAYSERVE_BACKEND_TIMEOUT": "58"}`. The Ray adapter then stops 2 s before SageMaker's 60 s and answers 504 `{"error": "Request timeout"}`, which Task 14's `STILL_STARTING` reads (spike R2 (ii)). In `_container`'s Ray branch, add `"GPUBOX_CPUS": str((GPU_IC if gpu else CPU_IC)["NumberOfCpuCoresRequired"])` beside `GPUBOX_GPUS`, and merge `**inp.env` last (plan's `GPUBOX_BATCH`). In `plan_deploy`, beside the vLLM and TEI branches of Task 10:

```python
        elif sel.engine == "ray":
            batches = task_batches(sel.task) and (cfg.goal == "throughput" or (sel.accelerator == "gpu"
                                                                               and cfg.goal != "latency"))
            batch = RAY_BATCH if batches else 1
            env, target = {"GPUBOX_BATCH": str(batch)}, (float(RAY_BATCH) if batches else 2.0)  # perf study 2.4
```

(`from gpubox.templates.render import RAY_BATCH, task_batches`.) Add to `tests/unit/test_sagemaker_render.py`:

```python
def test_a_ray_container_gets_its_cores_the_adapter_timeout_and_plans_env():
    env = get(deploy_requests(inputs(env={"GPUBOX_BATCH": "8"})), "model")["PrimaryContainer"]["Environment"]
    assert env["GPUBOX_CPUS"] == "2" and env["RAYSERVE_BACKEND_TIMEOUT"] == "58" and env["GPUBOX_BATCH"] == "8"
```

Add to `tests/unit/test_sagemaker_target_paths.py` a plan test over real `init`-written task apps:
  - a text-classification app on CPU with goal `balanced` plans `GPUBOX_BATCH` 1 and `TargetValue` 2.0
  - the same app with goal `throughput` plans 8 and 8.0
  - a summarization app with `throughput` plans 1 and 2.0, because it is not batchable
  - the custom skeleton plans 1 and 2.0

- [ ] **Step 9: `init` of a Ray task writes the task app.** In `src/gpubox/cli.py` `_init`, after the engine branch of Task 10, handle `engine == "ray"`:

```python
    elif engine == "ray" and task != "custom" and catalog.load().task(task):
        contract = catalog.load().contract(task, "ray", deployment=dep)
        primary = contract.primary
        image = any(m.startswith("image/") for m in primary.media) and primary.example.endswith(".png")
        audio = any(m.startswith("audio/") for m in primary.media) and primary.example.endswith(".wav")
        invoke = InvokeConfig(
            content_type="image/png" if image else "audio/wav" if audio else "application/json",
            accept=None if primary.accept in {"application/json", "*/*"} else primary.accept,
            custom_attributes=with_route(primary.path),
            example=f"examples/{primary.example}",
        )
        mask = str(found.files.tokenizer_config.get("mask_token") or "[MASK]")
        unfit = next((w["message"].split(": write", 1)[0] for w in warnings if w["code"] == "default-load-unfit"), "")
        wrote = render_task_app(app_dir, task=task, deployment=dep, mask=mask, unfit=unfit)
        example_bytes = (app_dir / "examples" / primary.example).read_bytes()
```

(`dep` is made before this branch: move `dep = ids.new_id(app_name)` above it.) For an `unfit` app, the doc's `edit` is `list(EDIT)`, as for the skeleton. The text output names the reason, and `_init` records `skeleton_sha256`, which arms plan's gate. Otherwise the doc's `edit` is `[]` for a task app too, and the text output says: `f"Nothing to edit: the {task} contract runtime serves {doc['model']} ({', '.join(doc['routes'])}); edit app/deployment.py only if this model needs more than the task's default."` `_init` records `skeleton_sha256` only for the custom skeleton (`render_app`), as today.

- [ ] **Step 10: If spike R1 failed, delete the multipart route.** If `docs/spikes/te/r.json` `r1.same_bytes` is `false`, delete the `/v1/audio/transcriptions` route from `catalog.json`'s `automatic-speech-recognition` entry, and add to `docs/spikes/2026-10-13-te-spikes-results.md`: "R1 failed: `/v1/audio/transcriptions` doesn't ship on Ray; the raw-audio route does." If it passed, change nothing.

- [ ] **Step 11: Write the failing unit test `tests/unit/test_task_app.py`**

```python
"""init's task apps (study 6.1), offline: every Ray catalog task renders a complete app on the runtime, its examples
validate, and plan's bundle carries the deployed contract."""

import ast
import json

import pytest

from gpubox.contracts import catalog
from gpubox.serve_runtime.contract import dumps
from gpubox.ship.bundle import build
from gpubox.templates.render import render_task_app, runtime_sha256, runtime_warning

CAT = catalog.load()
RAY_TASKS = sorted(t for t, s in CAT.tasks.items() if "ray" in s.engines and t != "custom")


@pytest.mark.parametrize("task", RAY_TASKS)
def test_every_ray_task_renders_a_complete_isolatable_app(tmp_path, task):
    render_task_app(tmp_path, task=task, deployment="dep-1a2b3c")
    app = tmp_path / "app"
    tree = ast.parse((app / "deployment.py").read_text())
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert {"load", "predict", "App"} <= names and "NotImplementedError" not in (app / "deployment.py").read_text()
    assert json.loads((app / "gpubox_serve" / "VERSION").read_text())["sha256"] == runtime_sha256()
    assert not (app / "code" / "requirements.txt").exists()
    contract = CAT.contract(task, "ray", deployment="dep-1a2b3c")
    for r in contract.routes:
        if r.schema:
            assert (app / "schemas" / f"{r.schema}.json").is_file()
        if r.example:
            assert (tmp_path / "examples" / r.example).stat().st_size > 0
    bundle = build(app, extra={"contract.json": dumps(contract.to_dict())})
    assert "contract.json" in bundle.files and "gpubox_serve/ingress.py" in bundle.files


def test_an_edited_runtime_copy_is_a_plan_warning(tmp_path):
    render_task_app(tmp_path, task="fill-mask", deployment="dep-1a2b3c", mask="<mask>")
    assert "<mask>" in (tmp_path / "examples" / "fill-mask.json").read_text()
    assert runtime_warning(tmp_path) is None
    (tmp_path / "app" / "gpubox_serve" / "ingress.py").write_text("# edited\n")
    (tmp_path / "app" / "gpubox_serve" / "VERSION").write_text(json.dumps({"sha256": "0" * 64}))
    assert runtime_warning(tmp_path)["code"] == "runtime-changed"
```

Rewrite `tests/unit/test_skeleton.py` for the skeleton on the runtime. Keep `test_init_writes_the_skeleton_and_keeps_files_the_user_edited`, `test_the_skeleton_names_no_model_and_marks_what_the_agent_writes`, `test_until_it_is_written_load_says_what_to_edit`, `test_the_copy_asks_ray_for_the_gpus_gpubox_gave_it` and `test_the_skeleton_ships_no_bytecode_a_local_run_left`, which read the file's text and AST. Delete the cases whose behaviour moved into the runtime: `test_route_comes_from_custom_attributes`, `test_honest_loading_before_the_body_is_read`, `test_a_route_is_one_handler_added_to_routes`, `test_json_bodies_arrive_parsed_and_any_other_body_as_its_bytes`, `test_a_failing_predict_is_a_500_with_its_cause_not_a_load_failure`, `test_a_result_json_cant_encode_is_predict_failed_with_its_cause` and `test_replies_json_bytes_or_a_response_of_its_own`. `tests/unit/test_serve_runtime.py` covers each. Add:

```python
def test_the_skeleton_runs_on_the_runtime_and_init_copies_it(tmp_path):
    from gpubox.templates.render import render_app, runtime_sha256

    render_app(tmp_path)
    text = (tmp_path / "app" / "deployment.py").read_text()
    assert "Runtime.from_app(APP, load=load, predict=predict, handlers=HANDLERS" in text
    assert json.loads((tmp_path / "app" / "gpubox_serve" / "VERSION").read_text())["sha256"] == runtime_sha256()
```

(the Task 1 route-grammar cases move with `test_route_comes_from_custom_attributes` to `tests/unit/test_routes.py`, which tests `route_of` already). The kept tests change with the skeleton:
  - `_module()` becomes `app_module(tmp_path)` after `render_app(tmp_path)`. The skeleton now imports `gpubox_serve`, which only a rendered app has, so the tests take `tmp_path`.
  - `test_the_skeleton_names_no_model_and_marks_what_the_agent_writes` asserts `"def predict(model, call)"` and `"route=<path>"` where it asserted the payload signature and the header name. The header is the runtime's now.
  - `test_the_copy_asks_ray_for_the_gpus_gpubox_gave_it` also sets `GPUBOX_CPUS=2`. It asserts `module["CPUS"] == 2.0` and `"num_cpus"` in the decorator (PS4: the replica asks Ray for the IC's reserved cores).

- [ ] **Step 12: The served-skeleton test on the runtime.** Add to `tests/helpers.py`:

```python
def app_module(app_dir: Path) -> dict:
    """app/deployment.py as a module, minus `from ray import serve`, the class decorator and `app = App.bind()` (the
    container has Ray, the test environment doesn't), with app/ on sys.path so `gpubox_serve` imports."""
    import ast
    import sys

    code = app_dir / "app" / "deployment.py"
    tree = ast.parse(code.read_text(encoding="utf-8"))
    keep = []
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module == "ray":
            continue
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "app" for t in n.targets):
            continue
        if isinstance(n, ast.ClassDef):
            n.decorator_list = []
            for f in n.body:  # @serve.batch needs Ray at class creation: the method runs undecorated here
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    f.decorator_list = [d for d in f.decorator_list if not ast.unparse(d).startswith("serve.")]
        keep.append(n)
    sys.path.insert(0, str(app_dir / "app"))
    for name in [m for m in sys.modules if m == "gpubox_serve" or m.startswith("gpubox_serve.")]:
        del sys.modules[name]  # each app's own copy
    try:
        module: dict = {"__file__": str(code)}
        exec(compile(ast.Module(body=keep, type_ignores=[]), str(code), "exec"), module)  # noqa: S102  gpubox's app
        return module
    finally:
        sys.path.remove(str(app_dir / "app"))
```

In `tests/integration/local/test_skeleton_served.py`, replace `_written` with four steps:
  - render the skeleton into `tmp_path` (`render_app`)
  - write `load`/`predict` bodies into its `deployment.py`, with the same `LOAD`/`PREDICT` text replacement
  - write `contract.json` next to it (`dumps(catalog.load().contract("custom", "ray", deployment="dep-1a2b3c").to_dict())`)
  - call `app_module(tmp_path)`

`Served` keeps playing the two hops this environment lacks, now as the Ray image does them. It runs the replica's constructor in a thread, because Serve marks a replica running only when its constructor returns, and holds requests meanwhile. A request that waits `ADAPTER_TIMEOUT_S` (0.5 s here, `RAYSERVE_BACKEND_TIMEOUT` 58 s in the image) without a constructed replica gets the adapter's own answer, 504 `{"error": "Request timeout"}` (aws/deep-learning-containers `scripts/docker/ray/sagemaker_serve.py`, its `httpx.TimeoutException` branch). Once the replica is constructed, `Served` calls `replica.__call__`. `send` keeps building SageMaker's ModelError message from the reply. The slow-load tests stay, on the runtime's answers:
  - `test_the_smoke_waits_while_a_slow_model_loads_then_passes`: the progress lines say "it is still loading" (Task 14's `timeout` cause), `attempt >= 2`, then the same reply checks
  - `test_past_the_deadline_the_smoke_fails_saying_how_long_it_waited`: the code is `timeout`, and the cause names the deadline
  - `test_a_load_that_raised_ends_the_smoke_at_once_with_its_cause` keeps its assertions (500 load-failed, read by `classify` as Task 14 changed it), with a `FileNotFoundError` so no retry slows it
  - `test_an_unknown_route_and_an_unencodable_result_end_it_at_once` keeps its assertions on the runtime's bodies (`error_type` `unknown-route` with `/predict` in the message, and `predict-failed` with `TypeError`)
  - add `test_an_unwritten_app_is_501_and_the_smoke_stops_at_once` (the skeleton as init wrote it: 501 `not-implemented`, `wait_served` raises at once with code `ModelError`).

In `tests/integration/aws/test_t2_skeleton.py`, `test_the_generic_skeleton_written_deploys_waits_for_its_load_and_serves_json_and_bytes` keeps its name and its wait. Its load sleeps past the adapter's 58 s, so the smoke's first answer is the real 504 through SageMaker's ModelError. The test asserts that the deploy's smoke events show the wait (a progress line with "still loading") before the JSON and bytes checks. In `test_a_start_whose_load_outlasts_the_scale_in_window_stops_inside_it`, `e.value.code == "model-loading"` becomes `e.value.code in WAITING`. The first test stays in `LONG` under its name (`tests/integration/aws/conftest.py` lists it).

- [ ] **Step 13: The OIP fixture app `tests/fixtures/apps/oip_linear/deployment.py`**: the oip-v2 task app with `predict` written: `y = 2x + 1` on FP32 tensors:

```python
"""The oip-v2 contract's fixture app (task-endpoints study 6.5): y = 2x + 1 on one FP32 tensor, no model."""

import os
from pathlib import Path

from gpubox_serve.ingress import Runtime
from gpubox_serve.stubs import oip as stub
from ray import serve

APP = Path(__file__).resolve().parent
SETTINGS = {"task": "oip-v2", "pipeline_task": "", "deployment": os.environ.get("GPUBOX_DEPLOYMENT", "dep"), "max_time_s": 55}


def load(weights):
    return None


def predict(model, call):
    if call.route.shape == "oip.metadata":
        return stub.predict(model, call, SETTINGS)
    x = call.doc["inputs"][0]
    return {"model_name": SETTINGS["deployment"], "outputs": [
        {"name": "y", "shape": x["shape"], "datatype": "FP32", "data": [2 * v + 1 for v in x["data"]]}]}


@serve.deployment(max_ongoing_requests=16)
class App:
    def __init__(self):
        self.runtime = Runtime.from_app(APP, load=load, predict=predict)

    async def __call__(self, request):
        return await self.runtime.handle(request)


app = App.bind()
```

- [ ] **Step 14: Write `tests/integration/hub/test_stubs_inprocess.py`** (network, the `models` group): every Ray T1 fixture, in process. The stubs and the runtime come from `gpubox.serve_runtime` itself, so the coverage gate counts them. An app's copied `gpubox_serve/` is outside the measured source. One test serves the rendered app's own copy to show that it is the same code. `tests.helpers.app_module` drops the methods' `serve.*` decorators too (Step 12: `@serve.batch` needs Ray at class creation).

```python
"""Every Ray task's default stub on its fixture model (study 6.5, T1): the files plan stages at the pinned sha, the
app init renders (contract.json, schemas, examples), the runtime as a real ASGI app, each route's catalog example,
OpenAI's multipart transcription, a clip past 30 s, the OIP contract, and 32 requests at once (PS4). The stubs and
the runtime are gpubox.serve_runtime's own, so coverage counts them; one test serves the app's copy."""

import asyncio
import importlib
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from gpubox.contracts import catalog
from gpubox.contracts.select import select
from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import choose_task, staged_bytes
from gpubox.serve_runtime.contract import dumps
from gpubox.serve_runtime.ingress import Call, Runtime
from gpubox.templates.render import render_task_app, stub_module, task_settings
from tests import engines_local
from tests.helpers import app_module

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
OIP_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/apps/oip_linear/deployment.py"
CAT = catalog.load()
DEP = "dep-1a2b3c"
SHAPES = {
    "text-classification": lambda b: isinstance(b, list) and "label" in b[0],
    "token-classification": lambda b: isinstance(b, list) and {"word", "score"} <= set(b[0]),
    "zero-shot-classification": lambda b: b[0]["label"] in {"sports", "politics"},
    "fill-mask": lambda b: "token_str" in b[0],
    "question-answering": lambda b: b["answer"] and 0 <= b["start"] < b["end"],
    "summarization": lambda b: b[0]["summary_text"],
    "image-classification": lambda b: "label" in b[0],
    "zero-shot-image-classification": lambda b: b[0]["label"] in {"a red square", "a blue circle"},
    "image-feature-extraction": lambda b: isinstance(b[0][0], float),
    "object-detection": lambda b: isinstance(b, list),
    "zero-shot-object-detection": lambda b: isinstance(b, list),
    "image-segmentation": lambda b: b and "mask" in b[0],
    "image-to-text": lambda b: "generated_text" in b[0],
    "automatic-speech-recognition": lambda b: "text" in b,
    "audio-classification": lambda b: "label" in b[0],
}
MEDIA = {".png": "image/png", ".wav": "audio/wav"}


def ray_fixtures():
    out = []
    for repo, f in sorted(FIXTURES.items()):
        task = f["task"]
        if "t1" in f["use"] and not task.startswith("refused") and "ray" in CAT.task(task).engines:
            out.append(repo)
    return out


def asgi(handle) -> Starlette:
    return Starlette(routes=[Route("/{p:path}", handle, methods=["POST"])])


def rendered(task: str, tmp_path: Path, mask: str = "[MASK]") -> Path:
    render_task_app(tmp_path, task=task, deployment=DEP, mask=mask)
    (tmp_path / "app" / "contract.json").write_bytes(dumps(CAT.contract(task, "ray", deployment=DEP).to_dict()))
    return tmp_path / "app"


def served_app(repo: str, task: str, tmp_path: Path):
    """The task's stub from gpubox.serve_runtime, on the runtime, over the app init renders for the fixture."""
    sha = FIXTURES[repo]["sha"]
    files = read(fetch(repo, sha))
    app = rendered(task, tmp_path, str(files.tokenizer_config.get("mask_token") or "[MASK]"))
    stub = importlib.import_module(f"gpubox.serve_runtime.stubs.{stub_module(task)}")
    settings = task_settings(task, DEP)
    rt = Runtime.from_app(app, load=lambda w: stub.load(w, settings), predict=lambda m, c: stub.predict(m, c, settings),
                          weights=str(engines_local.weights_dir(repo, sha, tmp_path / "weights")), threads=2)
    return rt, TestClient(asgi(rt.handle)), stub, settings


def at(route: str, ctype: str = "application/json") -> dict:
    return {"content-type": ctype, "x-amzn-sagemaker-custom-attributes": f"route={route}"}


def multipart(fields: dict[str, str], audio: bytes) -> tuple[bytes, str]:
    b = "gpuboxtest"
    head = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items())
    head += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    return head.encode() + audio + f"\r\n--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


@pytest.mark.network
@pytest.mark.parametrize("repo", ray_fixtures())
def test_the_tasks_default_stub_serves_every_route(repo, tmp_path):
    sha = FIXTURES[repo]["sha"]
    meta = fetch(repo, sha)
    files = read(meta)
    sel = select(meta, files, choice=choose_task(meta, files), weights_bytes=staged_bytes(meta))
    if sel.engine != "ray":
        pytest.skip(f"{repo} runs on {sel.engine} (Task 13 covers it)")
    rt, client, _stub, _settings = served_app(repo, sel.task, tmp_path)
    assert rt.loaded.error is None, rt.loaded.error
    for r in CAT.contract(sel.task, "ray", deployment=DEP).routes:
        if not r.example:
            continue
        body = (tmp_path / "examples" / r.example).read_bytes()
        got = client.post("/invocations", content=body, headers=at(r.path, MEDIA.get(Path(r.example).suffix,
                                                                                      "application/json")))
        assert got.status_code == 200, (r.path, got.text[:500])
        if r.accept.startswith("audio/"):
            assert got.content[:4] == b"RIFF" and soundfile.info(io.BytesIO(got.content)).frames > 0
        elif sel.task in SHAPES and r.path != "/predict":
            assert SHAPES[sel.task](got.json()), (r.path, got.text[:300])


@pytest.mark.network
def test_the_rendered_app_serves_with_its_own_copy_of_the_runtime(tmp_path):
    """The app as the container imports it (its deployment.py, its gpubox_serve/ copy) answers as the package does."""
    _rt, client, _stub, _settings = served_app("dslim/distilbert-NER", "token-classification", tmp_path)
    module = app_module(tmp_path)
    module["WEIGHTS"] = str(tmp_path / "weights")
    copy = TestClient(asgi(module["App"]().__call__))
    body = {"inputs": "Ada Lovelace lived in London."}
    assert copy.post("/predict", json=body).json() == client.post("/predict", json=body).json()


@pytest.mark.network
def test_32_parallel_requests_match_the_sequential_answers(tmp_path):
    """PS4 on a real model: 32 requests at once through the one model thread each get the answer they get alone,
    and the dynamic batch (predict_batch, what @serve.batch calls in the container) gives the same answers."""
    rt, client, stub, settings = served_app("distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                                            "text-classification", tmp_path)
    texts = [f"review {i}: an {'excellent' if i % 2 else 'awful'} film" for i in range(32)]
    alone = [client.post("/predict", json={"inputs": t}).json() for t in texts]

    async def burst():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi(rt.handle)), base_url="http://t") as c:
            return await asyncio.gather(*(c.post("/predict", json={"inputs": t}) for t in texts))

    assert [r.json() for r in asyncio.run(burst())] == alone
    route = CAT.contract("text-classification", "ray", deployment=DEP).route("/predict")
    calls = [Call(route, b"", "application/json", doc={"inputs": t}) for t in texts]
    batched = asyncio.run(rt.run(stub.predict_batch, rt.loaded.model, calls, settings))
    for got, want in zip(batched, alone, strict=True):
        assert [p["label"] for p in got] == [p["label"] for p in want]
        assert all(abs(g["score"] - w["score"]) < 1e-4 for g, w in zip(got, want, strict=True))  # padding's float noise


@pytest.mark.network
def test_transcription_takes_openais_multipart_as_json_or_text_and_chunks_past_30_s(tmp_path):
    _rt, client, _stub, _settings = served_app("openai/whisper-tiny", "automatic-speech-recognition", tmp_path)
    clip = CAT.example("audio.wav")
    if CAT.contract("automatic-speech-recognition", "ray", deployment=DEP).route("/v1/audio/transcriptions"):
        as_json, ctype = multipart({"model": DEP, "response_format": "json"}, clip)
        r = client.post("/invocations", content=as_json, headers=at("/v1/audio/transcriptions", ctype))
        assert r.status_code == 200 and isinstance(r.json()["text"], str), r.text[:300]
        as_text, ctype = multipart({"model": DEP, "response_format": "text"}, clip)
        r = client.post("/invocations", content=as_text, headers=at("/v1/audio/transcriptions", ctype))
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        srt, ctype = multipart({"model": DEP, "response_format": "srt"}, clip)
        r = client.post("/invocations", content=srt, headers=at("/v1/audio/transcriptions", ctype))
        assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported-parameter"
    samples, sr = soundfile.read(io.BytesIO(clip), dtype="float32", always_2d=False)
    long = np.tile(samples, int(np.ceil(31 * sr / len(samples))))[: 31 * sr]  # past 30 s: the chunked path
    buf = io.BytesIO()
    soundfile.write(buf, long, sr, format="WAV")
    r = client.post("/invocations", content=buf.getvalue(), headers=at("/pipeline/automatic-speech-recognition",
                                                                       "audio/wav"))
    assert r.status_code == 200 and isinstance(r.json()["text"], str), r.text[:300]


def test_the_oip_contract_answers_metadata_and_the_fixture_apps_inference(tmp_path):
    """The oip-v2 stub (metadata from the settings, inference 501 until written), then the fixture app with
    inference written (y = 2x + 1) on its own copy of the runtime. No model: offline."""
    from gpubox.serve_runtime.stubs import oip

    app = rendered("oip-v2", tmp_path)
    settings = task_settings("oip-v2", DEP)
    rt = Runtime.from_app(app, load=lambda w: oip.load(w, settings), predict=lambda m, c: oip.predict(m, c, settings))
    c = TestClient(asgi(rt.handle))
    meta = c.post("/invocations", json={}, headers=at(f"/v2/models/{DEP}"))
    assert meta.status_code == 200 and meta.json()["name"] == DEP
    example = (tmp_path / "examples" / "oip-infer.json").read_bytes()
    unwritten = c.post("/invocations", content=example, headers=at(f"/v2/models/{DEP}/infer"))
    assert unwritten.status_code == 501
    (app / "deployment.py").write_text(OIP_FIXTURE.read_text())
    module = app_module(tmp_path)
    fixture = TestClient(asgi(module["App"]().__call__))
    body = {"inputs": [{"name": "x", "shape": [3], "datatype": "FP32", "data": [0.0, 1.0, 2.5]}]}
    y = fixture.post("/invocations", json=body, headers=at(f"/v2/models/{DEP}/infer")).json()["outputs"][0]
    assert y["data"] == [1.0, 3.0, 6.0] and y["shape"] == [3]
```

Add two more cases to the same file:

```python
@pytest.mark.network
def test_speech_options_it_cant_honour_are_refused(tmp_path):
    _rt, client, _stub, _settings = served_app("facebook/mms-tts-eng", "text-to-speech", tmp_path)
    voice = client.post("/v1/audio/speech", json={"input": "hi", "voice": "alloy", "response_format": "wav"})
    assert voice.status_code == 400 and voice.json()["error"]["code"] == "unsupported-parameter"
    mp3 = client.post("/v1/audio/speech", json={"input": "hi", "voice": "default"})  # OpenAI's default format
    if "MP3" in soundfile.available_formats():
        assert mp3.status_code == 200 and mp3.headers["content-type"] == "audio/mpeg"
    else:
        assert mp3.status_code == 400 and "wav" in mp3.json()["error"]["message"]


@pytest.mark.network
def test_a_head_the_weights_lack_is_load_failed_at_once(tmp_path):
    rt, client, _stub, _settings = served_app("distilbert/distilbert-base-uncased", "text-classification", tmp_path)
    assert "randomly initialised head" in (rt.loaded.error or "") and rt.loaded.attempts == 1  # permanent: no retry
    r = client.post("/invocations", json={"inputs": "hi"})
    assert r.status_code == 500 and r.json()["error_type"] == "load-failed"
```

The second case is the study's architecture check end to end: a base model whose weights lack the classification head. (The OIP test needs no network. It lives here beside the other stub tests and runs in `make test-hub`, whose coverage the gate combines. The OIP fixture app reads `GPUBOX_DEPLOYMENT`, which is unset here, so its `model_name` is `dep`. The test checks only the outputs.)

- [ ] **Step 15: The hub suite runs with the models group.** In `Makefile`, change `HUB := $(RUN) pytest -m network tests/integration/hub` to `HUB := uv run --group dev --group models pytest -m network tests/integration/hub` (the stubs' coverage comes from it, and the 95% gate combines it).

- [ ] **Step 16: Run the suites**

Run: `uv run --group dev pytest tests/unit/test_task_app.py tests/unit/test_skeleton.py tests/unit/test_serve_runtime.py tests/unit/test_bundle.py tests/unit/test_app_written.py tests/unit/test_sagemaker_render.py tests/unit/test_sagemaker_target_paths.py tests/integration/local/test_skeleton_served.py -v && uv run --group dev --group models pytest -m network tests/integration/hub/test_stubs_inprocess.py -v && make lint && make test && make test-hub`
Expected: all pass. The hub run downloads about 2 GB once into the Hub cache and takes about 15 min on CPU. A fixture whose stub fails is a finding. Fix the stub generically, or fix the catalog's `pipeline_task` (for example captioning, if the pinned library names the task `image-text-to-text`). Never fix it with a model name.

- [ ] **Step 17: Commit (main session)**

```bash
git add src/gpubox/serve_runtime src/gpubox/templates src/gpubox/ship/bundle.py src/gpubox/targets/sagemaker/target.py \
  src/gpubox/targets/sagemaker/apply.py src/gpubox/targets/sagemaker/render.py src/gpubox/cli.py src/gpubox/contracts/catalog.json tests/fixtures/apps/oip_linear \
  tests/helpers.py tests/unit/test_task_app.py tests/unit/test_skeleton.py tests/unit/test_serve_runtime.py \
  tests/unit/test_bundle.py tests/integration/local/test_skeleton_served.py tests/integration/aws/test_t2_skeleton.py \
  tests/integration/hub/test_stubs_inprocess.py tests/unit/test_no_model_specific_code.py Makefile \
  tests/unit/test_app_written.py tests/unit/test_sagemaker_render.py tests/unit/test_sagemaker_target_paths.py \
  docs/spikes/2026-10-13-te-spikes-results.md
git commit -m "feat(stubs): a default per Ray task on the contract runtime, init writes task apps, the skeleton moves over"
```

---

### Task 16: Ray DLC containers locally (T1) and T2 Ray representatives

T1 runs the task apps in the pinned Ray CPU image. The bundle is exactly what plan builds, with its `contract.json` included, and the weights sit where SageMaker mounts them. The network is an `--internal` Docker network. T1 covers the image's own `serve` entrypoint, the adapter's `/ping`, `route=` through `/invocations`, multipart, and no egress (`HF_HUB_OFFLINE=1`, nothing to fetch), on the IC's two cores (`--cpus 2`, `GPUBOX_CPUS=2`). T1 also proves PS4's concurrency in the real image with 32 requests at once. With batching, each request answers as it does alone. Without batching, Serve's backpressure answers the excess 503 at once. T1 then measures whisper-tiny on two cores, the evidence for `select.ASR_GPU_BYTES` and the CPU audio cap of 60 s. T2 then runs on one ml.c6i.xlarge endpoint. The endpoint takes four representatives in turn: a regression scorer, an image classifier, speech to text with OpenAI's multipart route, and text to speech. It calls them through the proxy, the OpenAI SDK and boto3, and then runs `down` and the sweep.

**Cost per run:** T1 $0. T2: one ml.c6i.xlarge for about 50 min, about $0.17. That is an endpoint start of about 2 min and four IC lifetimes of about 10 min (M0 (a) placed a CPU IC in 214 s). Call it $0.20.

**Files:**
- Create: `tests/integration/containers/test_t1_ray_containers.py`, `tests/integration/aws/test_t2_ray_tasks.py`, `docs/spikes/te/ray-cpu.json` (written by T1)
- Modify: `src/gpubox/targets/sagemaker/render.py` (`HF_HUB_OFFLINE=1` on isolated Ray containers), `tests/unit/test_sagemaker_render.py`, `src/gpubox/contracts/select.py` (`ASR_GPU_BYTES` from the measurement), `tests/unit/test_select.py` (pin it), `docs/verification.md`

**Interfaces:**
- Consumes: Task 15 `render_task_app`, `render_app`, `contract.dumps`, `bundles.build(root, extra)`, `tests/fixtures/apps/oip_linear`, `RAY_BATCH`. Task 13 `tests/engines_local` (`pull`, `weights_dir`, `serve(..., cpus=)`, `timed`) and the `container` tier. Task 12 `T2.retarget`, `harness.proxy`. Task 10 `T2.init_model`. Task 9 `select.ASR_GPU_BYTES`. `render.WEIGHTS_MOUNT`, `render.RAY_ENV`, `render.CPU_IC`.
- Produces: the T1 and T2 evidence for the Ray contract runtime in the pinned image. `render` sets `HF_HUB_OFFLINE=1` on isolated Ray containers.

- [ ] **Step 1: Isolated Ray containers don't try the Hub.** In `src/gpubox/targets/sagemaker/render.py` `_container`'s Ray branch, add `**({"HF_HUB_OFFLINE": "1"} if inp.isolated else {})` to `Environment`, and to `tests/unit/test_sagemaker_render.py`:

```python
def test_an_isolated_ray_app_is_told_the_hub_is_unreachable():
    iso = deploy_requests(inputs(isolated=True))
    env = next(r for r in iso if r["kind"] == "model")["request"]["PrimaryContainer"]["Environment"]
    assert env["HF_HUB_OFFLINE"] == "1"
    open_ = deploy_requests(inputs())
    assert "HF_HUB_OFFLINE" not in next(r for r in open_ if r["kind"] == "model")["request"]["PrimaryContainer"]["Environment"]
```

- [ ] **Step 2: Write `tests/integration/containers/test_t1_ray_containers.py`**

```python
"""Task apps in the pinned Ray CPU image locally (task-endpoints plan Task 16, T1, $0): the bundle as plan builds it,
extracted where SageMaker puts a Gzip model data source (/opt/ml/model), the weights at the additional data source's
mount, plan's env, an --internal network (no egress), the image's own `serve`. Read-only AWS: one
ecr:GetAuthorizationToken."""

import io
import json
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile

from gpubox.contracts import catalog
from gpubox.detect.hub import fetch
from gpubox.detect.rules import staged_bytes
from gpubox.serve_runtime.contract import dumps
from gpubox.ship.bundle import build
from gpubox.targets.sagemaker import images
from gpubox.targets.sagemaker.render import CPU_IC, RAY_ENV, WEIGHTS_MOUNT
from gpubox.templates.render import RAY_BATCH, copy_runtime, render_task_app
from tests import engines_local

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
CAT = catalog.load()
IMAGE = images.engine("ray-cpu").uri
CPUS = CPU_IC["NumberOfCpuCoresRequired"]  # the IC's reservation: Ray's num_cpus, torch's threads, docker --cpus
RAY_CPU = Path(__file__).resolve().parents[3] / "docs/spikes/te/ray-cpu.json"
CASES = {  # repo: (task, route, body file, content type)
    "HuggingFaceFW/fineweb-edu-classifier": ("text-classification", "/pipeline/text-classification",
                                             "text-classification.json", "application/json"),
    "microsoft/resnet-18": ("image-classification", "/pipeline/image-classification", "image.png", "image/png"),
    "openai/whisper-tiny": ("automatic-speech-recognition", "/pipeline/automatic-speech-recognition", "audio.wav",
                            "audio/wav"),
    "facebook/mms-tts-eng": ("text-to-speech", "/v1/audio/speech", "speech-openai.json", "application/json"),
}


@pytest.fixture(scope="module")
def docker_config(tmp_path_factory):
    path = tmp_path_factory.mktemp("docker")
    engines_local.pull(IMAGE, path)
    return path


def bundle_dir(app_dir: Path, contract: dict, dest: Path) -> Path:
    """The bundle plan uploads, extracted as SageMaker extracts a Gzip ModelDataSource."""
    b = build(app_dir / "app", extra={"contract.json": dumps(contract)})
    with tarfile.open(fileobj=io.BytesIO(b.data), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
    return dest


def run_app(app_dir, contract, weights, tmp_path, docker_config, batch: int = 1):
    """The container plan renders for a CPU IC: plan's env (Task 15: GPUBOX_CPUS, GPUBOX_BATCH and
    RAYSERVE_BACKEND_TIMEOUT) and the IC's cores."""
    code = bundle_dir(app_dir, contract, tmp_path / "code")
    env = {"GPUBOX_WEIGHTS": WEIGHTS_MOUNT, "HF_HUB_OFFLINE": "1", "GPUBOX_CPUS": str(CPUS), "GPUBOX_BATCH": str(batch),
           **RAY_ENV}
    return engines_local.serve(IMAGE, env, code, port=8080, docker_config=docker_config, cpus=CPUS,
                               extra_mounts={weights: WEIGHTS_MOUNT})


def record(key: str, value: dict) -> None:
    data = json.loads(RAY_CPU.read_text()) if RAY_CPU.exists() else {}
    data[key] = {**value, "measured": time.strftime("%Y-%m-%d")}
    RAY_CPU.parent.mkdir(parents=True, exist_ok=True)
    RAY_CPU.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


@pytest.mark.parametrize("repo", sorted(CASES))
def test_a_task_app_serves_in_the_pinned_ray_image(repo, tmp_path, docker_config):
    task, route, example, ctype = CASES[repo]
    render_task_app(tmp_path, task=task, deployment="dep-1a2b3c")
    contract = CAT.contract(task, "ray", deployment="dep-1a2b3c").to_dict()
    weights = engines_local.weights_dir(repo, FIXTURES[repo]["sha"], tmp_path / "weights")
    with run_app(tmp_path, contract, weights, tmp_path, docker_config) as base:
        body = (tmp_path / "examples" / example).read_bytes()
        r = httpx.post(base + "/invocations", content=body, timeout=120,
                       headers={"content-type": ctype, "x-amzn-sagemaker-custom-attributes": f"route={route},t=1"})
        assert r.status_code == 200, r.text[:500]  # the first request after /ping: loaded in the constructor
        if task == "text-to-speech":
            assert soundfile.info(io.BytesIO(r.content)).frames > 0
        alias = httpx.post(base + "/invocations", content=body, timeout=120,
                           headers={"content-type": ctype, "x-amzn-sagemaker-custom-attributes": "route=/predict"})
        assert alias.status_code == 200
        unknown = httpx.post(base + "/invocations", json={}, timeout=30,
                             headers={"x-amzn-sagemaker-custom-attributes": "route=/v1/embeddings"})
        assert unknown.status_code == 404 and route in unknown.text


def test_multipart_transcription_and_the_oip_fixture(tmp_path, docker_config):
    render_task_app(tmp_path / "asr", task="automatic-speech-recognition", deployment="dep-1a2b3c")
    contract = CAT.contract("automatic-speech-recognition", "ray", deployment="dep-1a2b3c").to_dict()
    repo = "openai/whisper-tiny"
    weights = engines_local.weights_dir(repo, FIXTURES[repo]["sha"], tmp_path / "w")
    audio = CAT.example("audio.wav")
    boundary = "gpuboxT1"
    form = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ndep-1a2b3c\r\n--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            ).encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    if any(r["path"] == "/v1/audio/transcriptions" for r in contract["routes"]):  # absent only if spike R1 failed
        with run_app(tmp_path / "asr", contract, weights, tmp_path / "asr-run", docker_config) as base:
            r = httpx.post(base + "/invocations", content=form, timeout=120, headers={
                "content-type": f"multipart/form-data; boundary={boundary}",
                "x-amzn-sagemaker-custom-attributes": "route=/v1/audio/transcriptions"})
            assert r.status_code == 200 and "text" in r.json()
    oip = tmp_path / "oip"
    shutil.copytree(Path(__file__).resolve().parents[2] / "fixtures/apps/oip_linear", oip / "app")
    copy_runtime(oip / "app")
    config = resources.files("gpubox.templates").joinpath("apps/skeleton/config.yaml").read_bytes()
    (oip / "app" / "config.yaml").write_bytes(config)
    schemas = Path(str(resources.files("gpubox.contracts").joinpath("schemas")))
    shutil.copytree(schemas / "oip", oip / "app" / "schemas" / "oip")
    oc = CAT.contract("oip-v2", "ray", deployment="dep-1a2b3c").to_dict()
    empty = tmp_path / "no-weights"
    empty.mkdir()
    with run_app(oip, oc, empty, tmp_path / "oip-run", docker_config) as base:
        body = CAT.example("oip-infer.json")
        r = httpx.post(base + "/invocations", content=body, timeout=60, headers={
            "content-type": "application/json",
            "x-amzn-sagemaker-custom-attributes": "route=/v2/models/dep-1a2b3c/infer"})
        assert r.json()["outputs"][0]["data"] == [3, 5, 7, 9]


def test_32_at_once_in_the_pinned_image_batch_or_back_off(tmp_path, docker_config):
    """PS4 in the real Ray image and Serve: with batching (GPUBOX_BATCH=8, as plan sets it for the throughput goal)
    32 requests at once all answer, each as it answers alone; without it the copy takes max_ongoing + max_queued (3 + 3)
    and Serve answers the rest 503 at once: backpressure, never a request held toward SageMaker's 60 s."""
    repo = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    render_task_app(tmp_path, task="text-classification", deployment="dep-1a2b3c")
    contract = CAT.contract("text-classification", "ray", deployment="dep-1a2b3c").to_dict()
    weights = engines_local.weights_dir(repo, FIXTURES[repo]["sha"], tmp_path / "weights")
    texts = [f"review {i}: an {'excellent' if i % 2 else 'awful'} film" for i in range(32)]
    attrs = {"x-amzn-sagemaker-custom-attributes": "route=/pipeline/text-classification"}
    for batch in (RAY_BATCH, 1):
        with run_app(tmp_path, contract, weights, tmp_path / f"run-{batch}", docker_config, batch=batch) as base, \
                httpx.Client(timeout=120) as c:
            def call(text):
                return c.post(base + "/invocations", json={"inputs": text}, headers=attrs)

            alone = [call(t).json() for t in texts]
            with ThreadPoolExecutor(32) as pool:
                results = list(pool.map(lambda t: engines_local.timed(lambda: call(t)), texts))
        answered = [(i, r) for i, (r, _) in enumerate(results) if r.status_code == 200]
        for i, r in answered:
            assert [p["label"] for p in r.json()] == [p["label"] for p in alone[i]]
            assert all(abs(g["score"] - w["score"]) < 1e-4 for g, w in zip(r.json(), alone[i], strict=True))
        if batch > 1:
            assert len(answered) == 32
        else:
            refused = [s for r, s in results if r.status_code == 503]
            assert len(answered) >= 6 and len(answered) + len(refused) == 32 and all(s < 5 for s in refused)


def test_whisper_tiny_on_two_cores_sizes_the_cpu_audio_cap(tmp_path, docker_config):
    """The CPU audio cap (60 s, Task 10) holds on the IC's two cores: a 60 s clip ends inside the 55 s generation
    limit. The time goes to docs/spikes/te/ray-cpu.json, the evidence select.ASR_GPU_BYTES is pinned to."""
    repo = "openai/whisper-tiny"
    render_task_app(tmp_path, task="automatic-speech-recognition", deployment="dep-1a2b3c")
    contract = CAT.contract("automatic-speech-recognition", "ray", deployment="dep-1a2b3c").to_dict()
    weights = engines_local.weights_dir(repo, FIXTURES[repo]["sha"], tmp_path / "weights")
    samples, sr = soundfile.read(io.BytesIO(CAT.example("audio.wav")), dtype="float32", always_2d=False)
    clip = np.tile(samples, int(np.ceil(60 * sr / len(samples))))[: 60 * sr]
    buf = io.BytesIO()
    soundfile.write(buf, clip, sr, format="WAV")
    attrs = {"content-type": "audio/wav",
             "x-amzn-sagemaker-custom-attributes": "route=/pipeline/automatic-speech-recognition"}
    with run_app(tmp_path, contract, weights, tmp_path / "run", docker_config) as base:
        def post(body: bytes) -> httpx.Response:
            return httpx.post(base + "/invocations", content=body, headers=attrs, timeout=120)

        assert post(CAT.example("audio.wav")).status_code == 200  # warm
        r, seconds = engines_local.timed(lambda: post(buf.getvalue()))
    assert r.status_code == 200, r.text[:300]
    size = staged_bytes(fetch(repo, FIXTURES[repo]["sha"]))
    record("asr", {"model": repo, "weights_bytes": size, "audio_s": 60, "seconds": round(seconds, 1), "cpus": CPUS})
    assert seconds < 55, f"a 60 s clip took {seconds:.0f} s on {CPUS} cores: lower Task 10's CPU audio cap"
```

Give `tests/engines_local.serve` the keyword `extra_mounts: dict[Path, str] | None = None` and add its read-only mounts to the `docker run` flags:

```python
        mounts = [f"--volume={host}:{inside}:ro" for host, inside in (extra_mounts or {}).items()]
        docker("run", "-d", "--name", name, "--network", net, "-v", f"{weights}:/opt/ml/model:ro", *mounts, *flags,
               image, *args, config=docker_config)
```

- [ ] **Step 3: Run T1**

Run: `make test-containers`
Expected: the TEI tests of Task 13 and 7 Ray tests pass. The Ray image pulls once, and the Ray half takes about 25 min. `docs/spikes/te/ray-cpu.json` has `asr`. The `/ping`-then-first-request check is the T1 view of honest loading. R2 measured the SageMaker view. A 32-at-once answer that differs from the same text alone is a finding. The finding is in the stub's `predict_batch`, or in the runtime's one model thread. It is never a tolerance to widen.

- [ ] **Step 3b: Pin `ASR_GPU_BYTES` to the measurement.** Speech decode time grows about linearly with the weights. So the largest model whose 60 s clip ends inside 55 s on the IC's cores is about `weights_bytes x 55 / seconds`, from `ray-cpu.json`'s `asr`. Set `select.ASR_GPU_BYTES` to that value, rounded down to a multiple of 100 MB. Set its comment to `# from Task 16's T1 measurement (docs/spikes/te/ray-cpu.json): a 60 s clip inside 55 s on 2 cores`. Add to `tests/unit/test_select.py`:

```python
def test_the_asr_cpu_bound_is_task_16s_measurement():
    import json
    from pathlib import Path

    from gpubox.contracts.select import ASR_GPU_BYTES

    asr = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/te/ray-cpu.json").read_text())["asr"]
    fits = asr["weights_bytes"] * 55 / asr["seconds"]
    assert fits - 100_000_000 <= ASR_GPU_BYTES <= fits
```

(If the result puts a fixture on the other side of the bound, Task 9's hub expectations for it change with it: re-run `make test-hub`.)

- [ ] **Step 4: Write `tests/integration/aws/test_t2_ray_tasks.py`**

```python
"""T2 (task-endpoints plan Task 16): Ray task apps on one ml.c6i.xlarge endpoint, four representatives in turn, through
the /r/ proxy, the OpenAI SDK and boto3, then down and the sweep. Cost: about 50 min at $0.204/h, about $0.17."""

import httpx
import openai
import pytest

from gpubox import targets
from gpubox.contracts import catalog
from gpubox.targets.sagemaker import target
from gpubox.ui.proxy import proxy_key
from tests.integration.aws import t2 as harness

CAT = catalog.load()


def deploy(approve_plan, app_dir) -> dict:
    doc = harness.plan("deploy", app_dir)
    targets.get("sagemaker").apply(doc, approve_plan(doc), harness.emitter(doc["deployment"]))
    return doc


def post(srv, dep, path, content, ctype) -> httpx.Response:
    return httpx.post(f"http://127.0.0.1:{srv.launch.port}/r/{dep}{path}", content=content, timeout=120,
                      headers={"authorization": f"Bearer {proxy_key()}", "content-type": ctype})


@pytest.mark.aws
def test_ray_task_apps_serve_their_contracts_then_down_leaves_nothing(t2, approve_plan):
    cpu = {"instance_type": "ml.c6i.xlarge"}  # one endpoint for all four: text to speech would pick a GPU by default
    dep, app_dir = t2.init_model("ray", "HuggingFaceFW/fineweb-edu-classifier", **cpu)
    prefixes: tuple[str, ...] = ()
    try:
        doc = deploy(approve_plan, app_dir)
        prefixes = harness.blob_prefixes(doc)
        model = next(r["request"] for r in doc["requests"] if r["kind"] == "model")
        assert model["EnableNetworkIsolation"] is True and doc["engine"]["network"] == "isolated"
        env = model["PrimaryContainer"]["Environment"]
        assert (env["GPUBOX_CPUS"], env["GPUBOX_BATCH"], env["RAYSERVE_BACKEND_TIMEOUT"]) == ("2", "1", "58")
        policy = next(r["request"] for r in doc["requests"] if r["kind"] == "scaling-policy")
        assert policy["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == 2.0  # perf study 2.4
        assert ("scale-out-errors" in {w["code"] for w in doc["warnings"]}) is target.RAY_SCALE_OUT_ERRORS
        with harness.proxy() as srv:
            r = post(srv, dep, "/pipeline/text-classification", b'{"inputs": "A lesson on photosynthesis."}',
                     "application/json")
            assert r.status_code == 200 and isinstance(r.json()[0]["score"], float)
            assert post(srv, dep, "/predict", b'{"inputs": "x"}', "application/json").status_code == 200
            t2.retarget(app_dir, "microsoft/resnet-18", **cpu)
            prefixes += harness.blob_prefixes(deploy(approve_plan, app_dir))
            r = post(srv, dep, "/pipeline/image-classification", CAT.example("image.png"), "image/png")
            assert r.status_code == 200 and "label" in r.json()[0]
            t2.retarget(app_dir, "openai/whisper-tiny", **cpu)
            prefixes += harness.blob_prefixes(deploy(approve_plan, app_dir))
            assert post(srv, dep, "/pipeline/automatic-speech-recognition", CAT.example("audio.wav"),
                        "audio/wav").status_code == 200
            c = openai.OpenAI(base_url=f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1", api_key=proxy_key(),
                              max_retries=0, timeout=120)
            if any(p == "/v1/audio/transcriptions" for p in target.deployed_contract(dep).paths()):
                text = c.audio.transcriptions.create(model=dep, file=("a.wav", CAT.example("audio.wav")))
                assert isinstance(text.text, str)
            t2.retarget(app_dir, "facebook/mms-tts-eng", **cpu)
            prefixes += harness.blob_prefixes(deploy(approve_plan, app_dir))
            speech = c.audio.speech.create(model=dep, input="Hello from gpubox", voice="default", response_format="wav")
            assert speech.content[:4] == b"RIFF"
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    finally:
        assert t2.reap(dep, prefixes) == []
```

- [ ] **Step 5: Run T2 (main session, real AWS)**

Run: `GPUBOX_T2=1 uv run --group dev pytest -m aws tests/integration/aws/test_t2_ray_tasks.py -v`, then the verify sweep.
Expected: 1 passed in about 50 min. No leftovers.

- [ ] **Step 6: Document** two things in `docs/verification.md`. The first is the Ray half of the T1 engine container tier, like Task 13's TEI one. `docs/spikes/te/ray-cpu.json` holds the ASR measurement that `ASR_GPU_BYTES` is pinned to. The second is "`test_t2_ray_tasks.py`: one ml.c6i.xlarge for about 50 min, about $0.17 per run".

- [ ] **Step 7: Commit (main session)**

Run: `make lint && make test`

```bash
git add src/gpubox/targets/sagemaker/render.py tests/unit/test_sagemaker_render.py tests/engines_local.py \
  tests/integration/containers/test_t1_ray_containers.py tests/integration/aws/test_t2_ray_tasks.py docs/verification.md \
  src/gpubox/contracts/select.py tests/unit/test_select.py docs/spikes/te/ray-cpu.json
git commit -m "test(ray): task apps in the pinned Ray image (T1) and four Ray tasks on a CPU IC (T2)"
```

---

### Task 17: UI: route picker, media input, typed responses

The deployment page (study 6.4, "The UI page") follows the deployed contract. It gets a route picker that sets `route=` and the route's example. TEI gets no picker, because its one route takes no `route=`. The page gets a file input for raw-media routes, which sets the content type from the file. It renders a response by its type: JSON, text, an image, an audio player, or a token stream shown as it arrives. It also gets the script panel's new shapes. There are still no per-task views. The tests run the page's DOM-free functions in Node against the Python they mirror.

**Files:**
- Modify: `src/gpubox/ui/server.py` (`page_defaults` carries the contract's routes, `GET /api/d/{deployment}/examples/{name}`, the invoke route's stream branch, the CSP), `src/gpubox/ui/static/playground.html`, `tests/integration/local/test_ui.py`, `tests/integration/local/test_ui_pages_js.py`

**Interfaces:**
- Consumes: Task 8 `deployed_contract`, `proxy.streamed`. Task 11 `open_stream`, `sse.data_of`. Task 10 `Catalog.filled`. Task 1 `routes.with_route`.
- Produces:
  - `GET /api/d/{deployment}/playground` adds `engine`, `routes` (`[{path, family, media, accept, stream, example}]`) and `takes_route` (false for TEI)
  - `GET /api/d/{deployment}/examples/{name}`: a route's example bytes (the catalog's, filled) with its content type. A name the contract doesn't list gets 404
  - `POST /api/d/{deployment}/invoke` streams `text/event-stream` for a `"stream": true` body on a vLLM streaming route
  - pure JS: `withRoute(attrs, path)` (the same string as `routes.with_route(path, attrs)`), `responseKind(type) -> "json" | "text" | "image" | "audio" | "sse" | "binary"`, `sseText(text) -> {text, events, error}`

- [ ] **Step 1: Write the failing JS tests** (append to `tests/integration/local/test_ui_pages_js.py`)

```python
@pytest.mark.parametrize(
    "attrs",
    ["", "route=/predict", "trace=on; route=/predict; lang=en", "trace=on", "route = /a ;trace=on", "a=1,b=2"],
)
def test_the_pages_route_writer_is_the_python_one(attrs):
    from gpubox.serve_runtime.routes import with_route

    got = _run("playground.html", f"console.log(JSON.stringify(withRoute({json.dumps(attrs)}, '/v1/chat/completions')));")
    assert got == with_route("/v1/chat/completions", attrs)


def test_response_kinds_and_a_recorded_token_stream():
    import base64

    parts = json.loads((REPO / "docs/spikes/te/v-stream-parts.json").read_text())["parts_base64"]
    raw = b"".join(base64.b64decode(p) for p in parts).decode()
    got = _run("playground.html", f"""
const kinds = ["application/json", "text/plain; charset=utf-8", "image/png", "audio/wav", "text/event-stream",
               "application/octet-stream"].map(responseKind);
const s = sseText({json.dumps(raw)});
const broken = sseText('data: {{"error": {{"message": "boom", "code": "ModelStreamError"}}}}\\n\\n');
console.log(JSON.stringify({{kinds, text: s.text, events: s.events, error: broken.error}}));
""")
    assert got["kinds"] == ["json", "text", "image", "audio", "sse", "binary"]
    assert got["text"] and got["events"] >= 2
    assert got["error"] == "ModelStreamError: boom"
```

(`REPO` is `Path(__file__).resolve().parents[3]`. Add it to the file if it has no such constant.)

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --group dev pytest tests/integration/local/test_ui_pages_js.py -v`
Expected: `ReferenceError: withRoute is not defined`.

- [ ] **Step 3: Add the pure functions** to `playground.html`'s pure block (before `// pure:end`):

```javascript
// route=<path> first, then the other attributes, comma-joined: serve_runtime/routes.py with_route, mirrored.
function withRoute(attrs, path) {
  const kept = (attrs || "").split(/[,;]/).map(p => p.trim())
    .filter(p => p && p.split("=")[0].trim() !== "route");
  return [`route=${path}`, ...kept].join(",");
}
function responseKind(type) {
  const t = (type || "").split(";")[0].trim().toLowerCase();
  if (t === "text/event-stream") return "sse";
  if (isJson(t)) return "json";
  if (t.startsWith("image/")) return "image";
  if (t.startsWith("audio/")) return "audio";
  if (!t || isText(type)) return "text";
  return "binary";
}
// The text of an OpenAI token stream (chat deltas or completion text), its event count, and its error event if any.
function sseText(raw) {
  let text = "", events = 0, error = "";
  for (const block of raw.replace(/\r\n/g, "\n").split("\n\n")) {
    const line = block.split("\n").find(l => l.startsWith("data:"));
    if (!line) continue;
    const data = line.slice(5).trim();
    if (data === "[DONE]") continue;
    events += 1;
    try {
      const chunk = JSON.parse(data);
      if (chunk.error) { error = `${chunk.error.code || chunk.error.type || "error"}: ${chunk.error.message || ""}`; continue; }
      for (const c of chunk.choices || []) text += (c.delta && c.delta.content) || c.text || "";
    } catch { /* a non-JSON data line is shown in the raw view only */ }
  }
  return {text, events, error};
}
```

- [ ] **Step 4: Run the JS tests**

Run: `uv run --group dev pytest tests/integration/local/test_ui_pages_js.py -v`
Expected: all pass.

- [ ] **Step 5: Write the failing server tests** (append to `tests/integration/local/test_ui.py`)

```python
def test_the_page_follows_the_deployed_contract(server, tmp_path):
    from gpubox.contracts import catalog
    from tests.helpers import deployed

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path),
                               "account": "123456789012"})
    deployed(DEP, contract=catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m")).to_dict())
    c = client(server)
    d = c.get(f"/api/d/{DEP}/playground").json()
    assert d["engine"] == "vllm" and d["takes_route"] is True
    assert [r["path"] for r in d["routes"]] == ["/v1/chat/completions", "/v1/completions"]
    assert d["routes"][0]["stream"] is True and d["routes"][0]["example"] == "chat.json"
    ex = c.get(f"/api/d/{DEP}/examples/chat.json")
    assert ex.status_code == 200 and json.loads(ex.content)["messages"]
    assert c.get(f"/api/d/{DEP}/examples/../../etc/passwd").status_code == 404
    assert c.get(f"/api/d/{DEP}/examples/image.png").status_code == 404  # not one of this contract's examples
    csp = c.get(f"/d/{DEP}").headers["content-security-policy"]
    assert "img-src 'self' data: blob:" in csp and "media-src blob:" in csp


def test_a_tei_page_takes_no_route(server, tmp_path):
    from gpubox.contracts import catalog
    from tests.helpers import deployed

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path),
                               "account": "123456789012"})
    deployed(DEP, contract=catalog.load().contract("embeddings", "tei", deployment=DEP).to_dict())
    d = client(server).get(f"/api/d/{DEP}/playground").json()
    assert d["takes_route"] is False and [r["path"] for r in d["routes"]] == ["/embed"]
```

- [ ] **Step 6: Run them to see them fail**

Run: `uv run --group dev pytest tests/integration/local/test_ui.py -k "contract or takes_no_route" -v`
Expected: `KeyError: 'engine'`.

- [ ] **Step 7: Serve the contract to the page.** In `src/gpubox/ui/server.py`:

```python
def page_routes(contract) -> list[dict]:
    return [{"path": r.path, "family": r.family, "media": list(r.media), "accept": r.accept,
             "stream": r.stream and contract.engine == "vllm", "example": r.example} for r in contract.routes]
```

In `playground_json`, after `page_defaults(...)`, add the contract (`from gpubox.targets.sagemaker.target import deployed_contract`): `doc |= {"engine": contract.engine, "routes": page_routes(contract), "takes_route": contract.engine != "tei"}`. Add the route:

```python
    async def example_route(request: Request) -> Response:
        """GET /api/d/<id>/examples/<name>: one of the deployed contract's route examples, filled (Catalog.filled)."""
        from gpubox.contracts import catalog
        from gpubox.targets.sagemaker.target import deployed_contract

        dep, name = request.path_params["deployment"], request.path_params["name"]
        try:
            _deployed(dep)
            contract = deployed_contract(dep)
        except GpuboxError as e:
            return _invoke_error(e)
        if name not in {r.example for r in contract.routes if r.example}:
            return _deny(404, "no-example", "this deployment's routes have no such example", "")
        kind = {".png": "image/png", ".wav": "audio/wav"}.get(Path(name).suffix, "application/json")
        return Response(catalog.load().filled(name), media_type=kind, headers={"cache-control": "no-store"})
```

with `Route("/api/d/{deployment}/examples/{name}", example_route, methods=["GET"])` in `routes`. Change `csp` to `... img-src 'self' data: blob:; media-src blob:; ...`. In `invoke_route`, after the header checks and before `invoke_deployment`, stream a vLLM streaming route's `"stream": true` body (the page reads it as it arrives):

```python
            from gpubox.serve_runtime.routes import normalize, route_of
            from gpubox.targets.sagemaker.target import deployed_contract

            contract = deployed_contract(dep)
            spec = contract.route(normalize(route_of(attrs) or contract.primary.path))
            wants = is_json(content_type) and spec is not None and spec.stream and contract.engine == "vllm"
            if wants and json.loads(body or b"{}").get("stream") is True:
                from gpubox.invoke.sagemaker import Endpoint, Reply, open_stream
                from gpubox.targets.sagemaker.render import names
                from gpubox.ui.proxy import new_request_id, passthrough, streamed

                clients = await run_in_threadpool(sessions.clients, dep, d.cfg.region or "", d.account)
                connected, n, rid = True, names(dep), new_request_id()
                slot = limits.enter(dep, "stream")  # the server's one Limits: the page's streams count with /r/'s
                slot.__enter__()
                try:
                    opened = await run_in_threadpool(open_stream, clients, Endpoint(n["endpoint"], n["ic"]), body,
                                                     content_type=content_type, custom_attributes=attrs,
                                                     accept=accept or None, family=spec.family, inference_id=rid)
                except BaseException:
                    slot.__exit__(None, None, None)
                    raise
                if isinstance(opened, Reply):
                    slot.__exit__(None, None, None)
                    return passthrough(opened, rid)
                return streamed(opened, rid, slot)
```

(Task 11's signatures: the deployment's cached `Clients` from `Sessions.clients`, the request ID sent as `InferenceId` and returned as `x-request-id`, and the stream's `Limits` slot, released when the stream ends. `limits` is the `proxy.Limits` the server built for `/r/` in Task 8, and the page's handler takes it the same way. A full `Limits` raises `ProxyError` 429 `proxy-busy`. The handler answers that as the page's error, with that status and `Retry-After`.)

(a `RouteError` from `normalize` here becomes the 400 `bad-request` the page already shows: catch it beside `GpuboxError` and answer `_invoke_error(GpuboxError("invoke", "bad-request", e.detail, "fix route= in CustomAttributes"))`).

- [ ] **Step 8: The page.** In `playground.html`:
  - Above the Content-Type label, add the route picker and the file input:

```html
    <label for="route" id="route-label" hidden>Route</label>
    <select id="route" hidden aria-describedby="route-hint"></select>
    <span id="route-hint" class="hint muted" hidden>The deployment's standard routes; picking one sets route= and its
      example.</span>
    <label for="file">File (image or audio routes)</label>
    <input id="file" type="file" aria-describedby="file-hint">
    <span id="file-hint" class="hint muted">Sent as the raw body, with the file's type as Content-Type. Clear it to
      send the text body again.</span>
```

  - Under the response `<pre>`, add `<img id="response-image" alt="The response image" hidden>` and `<audio id="response-audio" controls hidden></audio>`.
  - In `load()`, after the defaults, set `routes = data.routes || []; takesRoute = data.takes_route !== false;`. Fill `#route` with one `<option>` per route (text: the path, plus " (streams)" when `stream`). Show the picker, its label and its hint when `takesRoute && routes.length > 1`. Select the route that `route=` names in the defaults' CustomAttributes.
  - On `#route` change, set `$("custom-attributes").value = withRoute($("custom-attributes").value, r.path)`. Set Content-Type to the route's first media type (`application/json` for `*`). Set Accept to its `accept` unless it is JSON. Then load its example: `fetch(`${api}/examples/${encodeURIComponent(r.example)}`)`. Put JSON or text in the body. For a PNG or WAV example, keep it as `pendingFile = new File([blob], r.example, {type})` and show "example file: <name>" in the file hint. Then call `scheduleScript(0)`.
  - On `#file` change, set `pendingFile = $("file").files[0] || null`. Set Content-Type to `pendingFile.type || "application/octet-stream"`. Disable the textarea while a file is chosen.
  - In `send()`, send `pendingFile || $("body").value` as the body, and read the reply by kind. For `responseKind(type) === "sse"`, read `r.body.getReader()` chunk by chunk and decode it. After each chunk, set `$("response").textContent = sseText(all).text` (raw text in the download), then banner an `error` it reports. For `image`, set `#response-image.src` to a blob URL and show it. For `audio`, do the same with `#response-audio`. Keep `json` and `text` as today. Keep `binary` as today's download.
  - The snippet request sends `custom_attributes` as today, so the script panel's tabs follow the picked route (Task 11's shapes).

- [ ] **Step 9: Run the UI suites**

Run: `uv run --group dev pytest tests/integration/local/test_ui.py tests/integration/local/test_ui_pages_js.py tests/integration/local/test_ui_browser.py tests/integration/local/test_ui_proxy.py -v && make lint && make test`
Expected: all pass. A manual check on a real deployment then comes in Task 12's or 16's run: open `gpubox ui`, pick each route, and send its example. Note what you saw in the commit message's body.

- [ ] **Step 10: Commit (main session)**

```bash
git add src/gpubox/ui/server.py src/gpubox/ui/static/playground.html tests/integration/local/test_ui.py \
  tests/integration/local/test_ui_pages_js.py
git commit -m "feat(ui): the page follows the deployed contract: route picker, file input, images, audio, live streams"
```

---

### Task 18: SKILL.md and the docs

The agent skill and the docs say what now ships. Every task gets its standard API and its production engine, chosen by task and goal. The docs also cover the `/r/` surface for scripts and SDKs, streaming, `[engine_args]`, and the refusals with their fixes. The skill keeps every consent rule (`tests/unit/test_skill.py`). It names no model and no model library, and the guard scans `skills/` and `README.md`. It also gets a test for the new must-say lines.

**Files:**
- Create: `skills/gpubox-deploy/references/*.md` (Step 5b's playbooks)
- Modify: `skills/gpubox-deploy/SKILL.md`, `tests/unit/test_skill.py`, `src/gpubox/templates/apps/task/README.md.tmpl` (Step 5b), `README.md`, `docs/specs/2026-10-11-gpubox-interfaces.md`, `docs/specs/2026-10-11-gpubox-design.md`, `docs/research/2026-10-12-deployment-spec.md`, `docs/research/2026-10-13-task-endpoints.md` (a status note at the top), `docs/verification.md`

P6 rebase: P6 Task 5 moves the proxy key to `~/.gpubox/private/proxy-key`. P6 Task 12 makes `/r/` the broker's. After the rebase, the skill names that path, and the must-say line below changes with it.

**Interfaces:**
- Consumes: every earlier task's codes and doc keys (Tasks 8 to 17).
- Produces: docs only. The skill gets new must-say lines, pinned by `test_the_skill_explains_task_endpoints_and_the_proxy`.

- [ ] **Step 1: Write the failing test** (append to `tests/unit/test_skill.py`)

```python
def test_the_skill_explains_task_endpoints_and_the_proxy():
    body = SKILL.read_text()
    for must in (
        "the task picks the API",
        "vLLM",
        "TEI",
        "`[engine_args]`",
        "/r/<deployment>/",
        "base_url",
        "~/.gpubox/proxy-key",
        "gpubox invoke --stream",
        "contract-change",
        "engine-args-required",
        "head-mismatch",
        "pooling-required",
        "network isolated",
        "TEI-native",
        "not highly available",
        "one model per endpoint",
        "429",
    ):
        assert must in body, must
    for gone in ("engine-pending", "no vLLM, batching or token streaming"):
        assert gone not in body, gone
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_skill.py -v`
Expected: `AssertionError: the task picks the API`.

- [ ] **Step 3: Rewrite `skills/gpubox-deploy/SKILL.md`'s "What gpubox deploys today"** with:

```markdown
## What gpubox deploys today
- Any public, ungated Hugging Face model whose weights are safetensors or PyTorch files, on a private SageMaker
  endpoint in us-east-1, network isolated where gpubox writes the code (no egress), scale to zero.
- **The task picks the API, never the model.** `init` reads the Hub's task and the repo's own files and writes
  `task` in `gpubox.toml`; each task has one contract of standard routes (OpenAI's `/v1/...` for chat, completions,
  embeddings, transcription and speech; Cohere's `/v1/rerank`; TEI's `/embed`, `/rerank`, `/predict`; Hugging Face's
  `/pipeline/<task>`; Open Inference V2 for tensors; `/predict` for your own code). `plan` shows the routes.
- **The task and the goal pick the engine:** vLLM on a GPU for chat, completions, vision chat and LLM embedders and
  rerankers (continuous batching, token streaming); TEI for encoder embeddings, rerankers and classifiers (on CPU, or
  a GPU with `[scale] goal = "latency"` or `"throughput"`); gpubox's Ray contract runtime for the other tasks; your
  own Ray app for `task = "custom"`. vLLM and TEI deployments need no code: `init` writes no `app/`.
- TEI's routes are TEI-native (`/embed`, `/rerank`, `/predict`, one per deployment, no `route=`), not
  OpenAI-compatible: for an OpenAI `/v1/embeddings` on an encoder, set `engine = "vllm"` in `gpubox.toml` (a GPU).
- **One model per endpoint, one copy on one instance, scaling to zero when idle: not highly available.** A cold start
  takes about 7 min on CPU and 15 min on a GPU; an update takes the deployment down for the minutes plan's `scale`
  line names, and doesn't roll back. Packing several models onto one endpoint comes later. Say this before the human
  relies on a deployment for anything that must stay up.
- A full copy refuses rather than queues past the 60 s reply cap: TEI answers 429 (`Overloaded`), a Ray app 503, the
  local proxy 429 `proxy-busy` with `Retry-After`. Callers retry with backoff; a batch over a route's limit (plan and
  `GET /r/<deployment>/` show it) is the engine's own error (TEI: 422), not a retry.
- Engine settings that depend on the model family (vLLM's tool-call or reasoning parser, `hf_overrides` for an LLM
  reranker, TEI's pooling) go in `[engine_args]` in `gpubox.toml`, from the model card. Only the flags on gpubox's
  list are accepted; plan and consent show them.
- `init` and `plan` refuse what would serve wrong answers, each with a `fix`: `head-mismatch` (the weights lack the
  task's head, so a random one would answer), `pooling-required` and `pooling-unsupported` (an embedder whose pooling
  is unknown or not one the engine runs), `module-unsupported`, `engine-args-required` (an LLM reranker without
  `hf_overrides`), `quantized-needs-vllm`, `remote-code`, `tokenizer-needs-sentencepiece`, `task-refused` (with the
  reason), and `model-not-found`, `no-weights`, `model-too-large`. Relay the `fix` and stop; for `engine-args-required`
  read the model card and the engine's docs, then set `[engine_args]` and plan again.
- A gated repo inits with a `gated-repo` warning, and `plan` refuses it. Stop there.
- A Ray task app is complete as `init` writes it; for `task = "custom"`, `plan` refuses `app-not-written` until you
  write `app/deployment.py`. A custom app whose model is an LLM gets the `generic-app-on-gpu` warning: relay it, and
  suggest `task = "chat"` (vLLM) unless the human wants their own code.
- Amazon Bedrock may already host the model, with nothing to deploy: say so, and let the human choose.
```

- [ ] **Step 4: Update the Deploy steps.** In step 1, replace the `app/` bullet with "`app/`: for a Ray task, the task's app on gpubox's contract runtime (complete); for `custom`, the generic app you write; none for vLLM and TEI". Replace the `task` bullet with "`task`: the task kind that picks the API (edit it to change the contract; plan shows a `contract-change` warning when the routes change after a deploy)". Add to step 1's JSON list "`engine` (`vllm`, `tei` or `ray`) and `routes`". In step 2, start with "Only for `task = "custom"` (and only if a Ray task's default doesn't fit the model): ...". Change the `predict(model, payload)` and `ROUTES` text to the runtime's: "`predict(model, call)` answers one request: `call.doc` is the parsed JSON body, `call.body` the raw bytes, `call.route.path` the route. More routes go in `[invoke] routes` in `gpubox.toml`, each with a function in `HANDLERS` if it needs its own." In step 3, add: "and the engine lines: `task` and its reason, `engine` with its version, accelerator and network, `routes`, vLLM's `max_model_len` and KV estimate, `[engine_args]`; relay `reasoning-max-len`, `vllm-cpu-cores`, `tei-normalizes` and `contract-change` warnings verbatim."

- [ ] **Step 5: Update "Calls, logs and status"** with:

```markdown
- `gpubox invoke --stream --dir <dir> --data '<body>'` prints a vLLM route's reply as server-sent events while it is
  generated (the body needs `"stream": true`; no `--json`). Without `--stream`, a reply must come within 60 s: for a
  long generation, stream it.
- Scripts and SDKs call a deployment through `gpubox ui`'s local `/r/<deployment>/<route>` surface on 127.0.0.1, with
  `Authorization: Bearer <key>` (the key is in `~/.gpubox/proxy-key`; the human rotates it with
  `gpubox ui --rotate-key`). An OpenAI SDK takes `base_url="http://127.0.0.1:8000/r/<deployment>/v1"`; `model` is the
  deployment ID or the Hub ID. `GET /r/<deployment>/` lists the routes, their limits and whether they stream. It
  answers in the route's own error shape, never wakes a deployment at 0 copies (409 `zero-copies`), refuses browser
  pages, and refuses media URLs (send `data:` URLs: the deployment has no egress). Give the human this, not
  credentials; never read the key file into a chat.
```

Change the `gpubox ui` bullet to say that the page has a route picker and a file input for image and audio routes. The page renders images, audio and token streams. The script panel adds OpenAI SDK, HTTP and streaming code where the route has them.

- [ ] **Step 5b: Guide the agent to write and speed up the app (human, 2026-10-15: "it is better to guide the model instead of provide boilerplate. we can have default script and template to optimize, but we shouldn't need to be rigid on model").** Write the failing test first. Add a `test_the_skill_guides_writing_the_app` to `tests/unit/test_skill.py`. It requires the must-say lines "a starting point", "keep `app/gpubox_serve/`" and "measure before and after". It also requires that SKILL.md links every file under `skills/gpubox-deploy/references/`, and that each of those files passes the model-name guard. Then:
  - In SKILL.md, add a short section "Write and speed up the app". The Ray app `init` writes works as written, but it is **a starting point**. For a model that matters, rewrite `load()` and `predict()` (or `predict_batch()`) in `app/deployment.py` for that model. Keep `app/gpubox_serve/` (the routes, limits, schema and media checks are the safety rail) and its helpers (`checked_load`, the per-call deadline). **Measure before and after** with `gpubox invoke` on `examples/` and the plan's sizing line. Never trade correctness for speed: compare outputs on the examples. A model the defaults refuse, or a task outside the catalog, is yours to write (`task = "custom"`).
  - `skills/gpubox-deploy/references/`: one generic playbook per task family (text encoders and classifiers, token tasks, generation and seq2seq, speech in, speech out, vision, vision-language). Each playbook is one page. It says what usually costs time in the default path. It then says what to try in order (direct model call instead of the pipeline, batching via `predict_batch`, bf16/fp16 on GPU, the attention implementation, `torch.inference_mode`, warm-up in `load()`, bounded tokenization, an exported or compiled model where the family supports it). It gives the time bounds to keep, and how to check quality didn't move. Write the playbooks with the ml-review skill and cite its wiki. Use no model or model-library names (the guard).
  - `src/gpubox/templates/apps/task/README.md.tmpl`: one line under the title: "This app is a working starting point: rewrite `load()` and `predict()` in `app/deployment.py` for this model; keep `app/gpubox_serve/`." (Update the render test that pins the README.)

- [ ] **Step 6: Run the skill tests and the guard**

Run: `uv run --group dev pytest tests/unit/test_skill.py tests/unit/test_no_model_specific_code.py -v`
Expected: pass. (A guard hit in SKILL.md is a model or library name: say "the Hub library" or the engine's name.)

- [ ] **Step 7: The docs.** Make these edits, each a section of its own, in the style the file already has:
  - `docs/specs/2026-10-11-gpubox-interfaces.md`: add a section "Task contracts and the `/r/` surface". It covers `gpubox.toml`'s `task`, `engine`, `[engine_args]`, `[scale] goal` and `[invoke] routes`. It covers the plan doc's `contract`, `engine` and `selection` keys, with the hashed/not-hashed rule from Task 10. It covers the `init` doc's `engine` and `routes`, `gpubox invoke --stream` and `gpubox ui --rotate-key`. It covers the `/r/` request and error rules (Task 8's `checked` order, `STATUS` and `RETRY_AFTER` tables, `x-should-retry`). It covers `GET /r/<deployment>/` and `/v1/models`. It gives one line for each new error and warning code from Tasks 8 to 17.
  - `docs/research/2026-10-12-deployment-spec.md`: in 3.1, mark the `vllm` and `tei` rows as shipped (AL2023 vLLM DLC pinned by digest, `tei-cpu` and `tei-cuda`). Keep `huggingface-vllm` as the documented, never-selected fallback. In 2.3, add the engine env rules (`SM_VLLM_*`, TEI's env, `FORBIDDEN_ENV`). In 9.1, state the isolation for engine deployments and Ray catalog apps, and say "no egress", not "no credentials".
  - `docs/specs/2026-10-11-gpubox-design.md`: in the engines section, add the selection rule (task and goal, never model), the contract runtime and the `/r/` surface. Add the availability statement: one copy, one instance, no rollback, and packing later. Link this plan.
  - `docs/research/2026-10-13-task-endpoints.md`: a status line under the title: "Built by `docs/plans/2026-10-13-task-endpoints-production.md` (production ruling of 2026-10-13: vLLM and TEI for their tasks; no Ray chat, completion or embedding stubs)."
  - `README.md`: write the "what it deploys" paragraph from Step 3's first three bullets, shortened. Add the `/r/` surface with the OpenAI SDK line.
  - `docs/verification.md`: add the tiers Tasks 13 and 16 added (T1 engine containers, `make test-containers`, with Docker and the `models` group). Add the `aws_gpu` tests and their costs. Add `make coverage` with the containers suite, and the `models` group in the hub and aws suites. Add the measured rates the unit tests pin (`docs/spikes/te/tei-throughput.json`, `ray-cpu.json`).

- [ ] **Step 8: Run the gates**

Run: `make lint && make test`
Expected: pass (the guard scans `README.md` and `skills/`).

- [ ] **Step 9: Commit (main session)**

```bash
git add skills/gpubox-deploy/SKILL.md tests/unit/test_skill.py README.md docs/specs docs/research docs/verification.md
git commit -m "docs: task-typed endpoints, engines by task and goal, the /r/ surface, streaming, in the skill and specs"
```

---

### Task 19: Full run: guard, coverage, cost table, progress

Every gate on the finished branch, the whole AWS suite once with its cost recorded, and the progress note.

**Files:**
- Modify: `docs/progress.md`, `docs/verification.md` (the measured costs), `docs/product-decisions.md`. In `docs/product-decisions.md`, each answered one of D1 to D7 goes in a decided section. Each unanswered one gets a line under "Pending" with the default this branch built. Any spike decision that needs the human goes there too.

**Interfaces:**
- Consumes: everything above.
- Produces: the branch ready for the human's review.

- [ ] **Step 1: The offline gates**

Run: `make lint && make test && make test-tooling`
Expected: all pass. `tests/unit/test_no_model_specific_code.py` passes with only the `ALLOWED` and `VENDORED` entries these tasks added. List them in the progress note.

- [ ] **Step 2: The drift checks**

Run: `uv run --group dev --group spike python scripts/probe_engines.py check && uv run --group dev --group spike python scripts/bump_schemas.py check`
Expected: `no drift` twice (the pinned images and the vendored schemas are what the lock and `SOURCES.json` say).

- [ ] **Step 3: The network suites**

Run: `make test-hub` (now with the `models` group) and `make test-containers` (the T1 engine containers: Tasks 13 and 16)
Expected: all pass.

- [ ] **Step 4: The AWS suite, once, with the verify sweep (main session, real AWS)**

Run: `make test-aws`. It runs the existing T2 tests and the new ones: `test_t2_plan_engines.py`, `test_t2_vllm.py` and the GPU half of `test_t2_tei.py` one at a time under `gpu.lock`, and the CPU tests in parallel. Then confirm the sweep printed no leftovers.
Before it (Task 12 fix round 1, M4): `test_t2_vllm.py` reads `gpubox status --serving`, which is one InvokeEndpoint on status's session. If the P6 rebase has landed, its carry must have given that session `sagemaker:InvokeEndpoint` first. Otherwise the run fails at `check_status_serving`, about 20 min in. The test ends with `assert findings == []`. A `FINDING` line it printed is a result to report, not a reason to rerun (vLLM's behaviour behind a client that left, the reranker's order, the encoder's similarity order, the hang-up's quiet window, the ITL counter's calibration, Qwen3 thinking past its cap).
Expected: all pass. Expected cost of the new tests: vLLM about $1.60 (up to $2.15 with a slow GPU start, and Task 11's stream T2 is merged into it), TEI about $0.73 (up to $0.80), Ray about $0.17 (up to $0.20), the crash-loop apply path about $0.05, and plans $0. The total is about $2.55, up to about $3.20. There are no detailed-observability metrics, because every endpoint config sends `EnableDetailedObservability: False` (Task 12 fix round 1). The existing suite adds what `docs/verification.md` lists for it. Read the endpoint minutes from the run's events. Record the measured figures in `docs/verification.md`.

- [ ] **Step 5: Coverage**

Run: `make coverage`. It combines every suite: unit, local, hub, containers and aws. It runs AWS again, so run it instead of Step 4 when you want both: it costs the same once.
Expected: every file, the total lines and the total functions at 95% or more (`tests/covgate.py`). A file under 95% gets real tests, never a broad `# pragma: no cover`.

- [ ] **Step 6: The progress note.** Add a dated entry to `docs/progress.md`. It says what shipped: the task catalog, engines by task and goal, vLLM and TEI presets, the Ray contract runtime and stubs, the `/r/` surface, streaming, and the UI. It gives the spike results and their decisions (V: isolation, `route=`, ModelError keys, PayloadPart splits, TEI CUDA. R1/R2: multipart, the 60 s and response-size findings, scale-out errors). It gives the measured T2 costs and the guard entries added. It says what is left: EKS `/r/` mapping (M4), vLLM-Omni, async long jobs, and the Ray `/ping` upstream fix. The issue text for that fix is in `docs/spikes/te/upstream-ray-ping.md`, and only the human files it, after the employer check. If a spike result needs a human decision, add it under "Pending" in `docs/product-decisions.md` in one line (for example TEI CUDA failed, or a gated vLLM route answered 2xx).

- [ ] **Step 6b: The decisions.** Work through D1 to D7 (Human decisions, above). If the human answered one, the answer is in `docs/product-decisions.md` in a decided section, dated, and the code matches it. If not, add one line under "Pending": "D<n> (task-endpoints plan): <the question in a sentence>; built with the default: <the default>; changing it means <the task and file that change>". D6's Pending line on the AL2023 pooling reranker path moves to decided only on the human's word.

- [ ] **Step 7: Commit (main session)**

```bash
git add docs/progress.md docs/verification.md docs/product-decisions.md
git commit -m "docs(progress): task-typed endpoints, production grade: what shipped, spike decisions, measured T2 cost"
```

---

## Self-review

Checked against the study's 7.1 and 7.2 slices, as the production ruling revised them, and the task's list:

- **Route grammar** (study 2.3): Task 1. The proxy and runtime use it (Tasks 8, 14). The UI mirrors it (Task 17).
- **Task catalog and detection order** (2.2, 3, 4.3): Tasks 6 and 7. Selection and refusals: Task 9.
- **Ray contract runtime** (6.2: allowlist, schemas, honest loading, error envelopes, limits): Task 14. Stubs per task (6.3): Task 15. The pinned image: Task 16.
- **vLLM preset** (AL2023 DLC by digest, chat, completions, vision chat, LLM embedders and rerankers, streaming, sizing, forbidden settings, version floor): pins Task 2, evidence Task 3. Selection and sizing: Task 9. Render and plan: Task 10. Streaming: Task 11. T2: Task 12.
- **TEI preset** (CPU and GPU, native contract, selected by task and goal): Tasks 2, 3, 9, 10, 13.
- **Engine selection by task and goal, shown at plan and consent, with `[engine_args]` as data**: Tasks 5, 9, 10.
- **`/r/` proxy** (bearer key, browser refusal, error mapping per family, limits, OpenAI `base_url`): Task 8. Streaming through it: Task 11.
- **init, plan, consent, UI, SKILL.md, docs**: Tasks 10, 15, 17, 18.
- **Fixtures, T0/T1/T2, GPU T2, spikes R1/R2**: Tasks 3, 4, 7 (fixtures), 12, 13, 15, 16.
- **The study's refusals**: weight formats (`no-weights`, existing), quantization (`quantized-needs-vllm`, `quantization-unsupported`), architecture (`head-mismatch`, `architecture-unsupported`, `checked_load` at load), tokenizer files (`tokenizer-needs-sentencepiece`), embedding modules (`pooling-required`, `pooling-unsupported`, `module-unsupported`), refused tasks (`task-refused`), remote code (`remote-code`), media URLs (`remote-url`, Tasks 8 and 14).
- **Production operation** (the review round's "everything production grade"):
  - Concurrency: one model call at a time on one model thread, with torch's threads = the IC's cores (Task 14), Ray `num_cpus`, `@serve.batch` only where PS4 measured it pays, and `max_ongoing`/`max_queued` backpressure (Task 15). Tasks 14 and 15 prove it with 32 requests at once in process, and Task 16 proves it in the pinned image. The proxy has its own per-deployment limits and cached clients (Task 8).
  - The 60 s reply cap: vLLM's default output cap comes from the measured decode rate (Tasks 3, 9, 10). TEI's batch limit and in-flight cap come from the measured rate, and count TEI's permit per input (Tasks 10, 13). The Ray adapter's timeout is 58 s, and the smoke reads it as "still loading" (Tasks 14, 15). Every route has its own input limits (Tasks 7, 14, 15).
  - Starts and failures: the IC start watch and per-engine deadlines (Task 10). Load retries with a bounded replica restart (Task 14). Honest loading, with the slow-load smoke kept (Tasks 14, 15). `app-not-written` kept on the runtime skeleton and for unfit models (Task 15).
  - Availability stated, not implied: one copy, one instance, downtime and no rollback on update, cold start, one model per endpoint (Tasks 10, 18, and D3).
  - Observability: request IDs end to end (Task 8). The Ray runtime's error lines with SageMaker's InferenceId (Task 14). vLLM serving metrics with their cost (Task 20, D7).
  - Quality: no output-changing default (dtype kept, fp8 KV and similar behind the eval gate, Task 9). Parity against the reference libraries for every TEI shape, vLLM's embeddings and every Ray stub (Tasks 3, 13, 15).
  - Evidence pins: every measured constant (`REF_IPS`, `ASR_GPU_BYTES`, the decode calibration, `RAY_SCALE_OUT_ERRORS`, `DETAILED`/`SERVING`) has a unit test that reads its spike or T1/T2 record.
  - Gates: the lint changes (`scripts/` ignores, pyrefly ignores, `.tmpl` in the guard). The `container` tier with its own coverage file. The stubs measured through `gpubox.serve_runtime` itself. Every existing test each task breaks, listed with its new expectations.

Type and name consistency was checked across tasks. Tasks 8 to 17 read the `Contract`/`RouteSpec` fields (Task 7). Tasks 10 and 15 read `Selection` (Task 9). `build_plan`, consent and the UI read `TargetPlan.contract/engine/selection` (Tasks 8, 10). Tasks 12 and 17 call `Stream`/`open_stream` (Task 11). Tasks 13 and 16 call `T2.init_model` (Task 10) and `T2.retarget`/`harness.proxy` (Task 12). Task 16 extends `tests/engines_local` (Task 13: `pull`, `serve(..., cpus=, extra_mounts=)`, `timed`, `inputs_per_second`, `record_throughput`). Task 13 measures and pins `engine_env.tei_sizes`, `REF_IPS` and `REF_BYTES` (Task 10). Task 15's template, stubs and tests use `Runtime.from_app(..., batch=, threads=, **load_opts)`, `Runtime.run`, `Loaded.attempts/retryable/restarts`, `loading.PermanentLoadError` and `invoke.sagemaker.STILL_STARTING` (Task 14). Plan, Task 15's hub tests and Task 16 read `render.stub_module`, `task_settings`, `task_batches` and `RAY_BATCH` (Task 15). Task 12 asserts `render.DETAILED` and `status.SERVING` (Task 20).

## Review notes

The review round's 50 findings (16 high, 20 medium, 14 low) are applied in place, the low ones too, except where noted here. Each line says what was declined or done differently, and why.

- **Finding 5 (Ray batch limits on every route), in part.** Declined: `max_client_batch_size` on the HF-spec Ray routes and a test that 1,000 inputs get 413. The vendored HF input schemas take one string per request (verified: `text-classification/input.json` has `inputs: {type: string}`). An array is therefore a 400 `invalid-request` before the model runs, and a batch limit there could never apply (finding 39 says the same). Applied instead: `max_input_length` on every Ray text route, question answering's question and context lengths with a 32-window cap and 8-window forward passes, the existing pixel and audio-length caps, and `check_limits` unit tests (Tasks 7, 14, 15).
- **Finding 8 (updates are an outage), in part.** Declined for v1: a rolling `UpdateInferenceComponent` with auto-rollback, or a second IC under a new name. Both need a second instance during the update (`MaxInstanceCount` 2), and the account's g6 endpoint quota is 1. Applied the finding's minimum: plan and consent say how long an update takes the deployment down, and that it doesn't roll back (`update_warning`, the `scale:` line). Task 12 measures the downtime. D3 puts the rest to the human.
- **Finding 10 (one copy, scale to zero), in part.** Applied: the per-engine scaling targets (vLLM from sizing, TEI 12, Ray 2 or 8) and the plain statement at plan and consent. Declined: horizontal scale and a warm instance in this plan (M1b's presets, D3). Also declined: having the proxy wake a deployment at zero copies. That stays the M0 (b) rule: a refused call fires the wake alarm and starts billing, and `gpubox start` asks for consent.
- **Finding 0 (Ray batching), one detail.** Batching covers text, token and audio classification, fill-mask and image classification (`pipeline.BATCHABLE`). Image features and detection stay one call at a time in v1. Image features is its own stub with no batch path yet, and detection and segmentation take per-call thresholds. Calls with equal parameters could join later, once T1 shows the gain. The finding's alternative of a tokenizer per worker was not taken: one model thread (PS4's measured winner) removes the shared-tokenizer race and the thread oversubscription together.
- **Finding 3 (encoder default engine).** The plan does not decide it: it is the human's (D1). Both paths are built and tested. The default is TEI-native, and init, plan, consent and the skill label it "not OpenAI-compatible". `engine = "vllm"` is named as the opt-in. `not-this-engine` never surfaces, because `engine-not-for-model` lists the engines that serve the model.
- **Finding 2 (vLLM's always-on routes), option choice.** The plan records and tests them: an exact 404 for every dev-gated route, and recorded behaviour for the always-on ones. The plan defaults to "accept and document". The own-image allowlist and the native OpenAI path are D2's alternatives, and the human's call.
- **Finding 12 (tool calls), in part.** Applied: init proposes the reasoning parser from vendored data (a `model_type` match in `engines/vllm.json`), plan shows it, T2 checks no `<think>` in content, and plan warns `tools-off` ("tool calls answer 400 until `[engine_args]` sets a parser"). Declined: proposing a family-independent tool parser by default. The pinned vLLM 0.30's parser registry is per model family, and Task 2's probe hasn't shown a generic one that works with an arbitrary template. A wrong parser silently drops tool calls, which is worse than the 400.
- **Finding 14 (vLLM CPU starvation on g6.xlarge).** Applied as the finding asks: the "recommended, not enabled" row, and the measured penalty in the warning. Allowlisting ml.g6.2xlarge is the human's (D4).
- **Finding 20 (Graviton vLLM CPU image).** The docstring is corrected. Serving small LLMs on Graviton is the human's (D5), and gpubox refuses it (`engine-needs-gpu`) until then.
- **Finding 21 (several models per instance).** Stated as a limitation in SKILL.md, the design spec and plan's availability line. Packing several ICs on one endpoint is a later item, because it changes quotas and consent. It is not built here.
- **Finding 24 (stub coverage), alternative taken.** The in-process tests import `gpubox.serve_runtime` directly (the finding's first option) instead of a coverage path alias for the copied `gpubox_serve`. One test still serves the rendered app's own copy, to prove it is the same code.
- **Finding 26 (honest loading vs the smoke), alternative taken.** The runtime keeps loading in the constructor, because Serve holds early requests. The smoke treats the Ray adapter's 504 and SageMaker's container timeout as "still loading" (`STILL_STARTING`, pinned to spike R2's record). It does not return to a background load that answers 503. The slow-load tests stay, locally and in T2.
- **Finding 46 (T1 credentials and markers), alternative taken.** The T1 container tests keep one read-only ECR login, through the identity-pinned RO session. They move to their own `container` tier with a make target and coverage file. They do not pull from public mirrors: the pinned digests are the ECR ones plan renders.
- **Verified against sources and corrected beyond the findings.** TEI 1.9.4 answers a batch over `MAX_CLIENT_BATCH_SIZE` with 422 (`Validation`), not 413. It takes a permit per input, so `MAX_CONCURRENT_REQUESTS` counts inputs (`router/src/http/server.rs`, `core/src/infer.rs`). Review Focus 3, Tasks 10 and 13 follow this, and a small cap can no longer refuse a full client batch. The Ray adapter posts every `/invocations` to Serve's `/`. It answers its own timeout as 504 `{"error": "Request timeout"}` (`aws/deep-learning-containers` `scripts/docker/ray/sagemaker_serve.py`). The runtime skeleton would have silently disabled I1's `app-not-written` gate, because it hands `load` to the runtime instead of calling it. Task 15 keeps the gate. `MetricsConfig.EnableDetailedObservability` and `ContainerMetricsConfig` exist in the pinned botocore's SageMaker model. TEI serves `/metrics` on its HTTP port as well as its Prometheus port 9000.

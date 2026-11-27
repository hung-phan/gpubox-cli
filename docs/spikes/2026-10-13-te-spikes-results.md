# Task-endpoints spikes V and R (results, 2026-10-14)

Spike V (Task 3): vLLM and TEI on an isolated GPU IC, from here to V's "Not filed". Spike R (Task 4): R1 and R2 on a
Ray CPU IC, in the last section ([Spike R](#spike-r-r1-and-r2-on-a-ray-cpu-ic-task-4)).

Real runs in the GPU test account (`<test-account>`, us-east-1) on one ml.g6.xlarge endpoint (NVIDIA L4, compute
capability 8.9, driver 580.178.04: `endpoint_plugins.gpu`) with `al2023-ami-sagemaker-inference-gpu-4-1`, the pinned
vLLM 0.30.0 image (`sha256:64fa565e…c63c4f`) and the pinned TEI 1.9.4 CUDA image (`sha256:ffc30588…c7783f881`).

**How to read this doc.** Every number and fact cites the field of `docs/spikes/te/*.json` that records it (`v.json`
unless named). Three other kinds of statement are labelled:
- **per the pinned source**: read from the image's code (Task 2's copy), not measured;
- **inferred**: a conclusion from recorded values;
- **observed in the live log, not recorded**: seen in the IC's CloudWatch log during the run (read-only), and gone
  with the log group at teardown. Treat these as leads, not evidence.

- **Evidence:** `v.json` (every check, redacted), `v-stream-parts.json` (the first 40 `PayloadPart`s of a real stream),
  `v-stream-raw.json` (the raw HTTP chunks of a whole event stream), `v-capacity.json` (run 4's capacity failure).
- **`v.json` was assembled across runs, and some fields were edited by hand.** Each hand edit is listed, with why, in
  `v.json` `hand_edited`; static facts added by hand are under `hand_recorded`. The harness now does what those edits
  did (fix round 1), except the restored and hand-recorded values.
- **Harness:** `tests/spike/te/test_v_engines_gpu.py` with its helpers in `tests/spike/te/v.py`. The offline self-tests
  are in `test_v_offline.py`: no mocks, so the AWS wrappers are thin and what they decide is in pure functions, tested on
  what the runs recorded (response bytes, log lines, error dicts, the R53 copies' envs). `tests/spike/sm.py` holds the
  request builders, checked against botocore's model in `tests/spike/test_sm_requests.py`, and `describe_gone`.
- **Rendering** (from the code: `v.py` `vllm_env`, `TEI_ENV`, `sm.py` request builders; per IC, only the R53 copies'
  env names are recorded, `r53.envs`):
  - Every Model and the endpoint config had `EnableNetworkIsolation`.
  - Weights were the primary `S3Prefix` `ModelDataSource` at `/opt/ml/model`.
  - Every IC had `DataCacheConfig`, and the endpoint config had `MetricsConfig`.
  - The vLLM env was gpubox's: `SM_VLLM_*`, `VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK`, `HF_HUB_OFFLINE=1`,
    `OPT_OUT_TRACKING=true` (the image's telemetry switch, r0.json) and `STANDARD_AUTO_INSTALL_REQ=false`. There was no
    `CUSTOM_*`, `SUPERVISOR_*`, `PROCESS_*` or `SAGEMAKER_*` env.
  - vLLM's arguments line (`a.log.server_args`) shows `--port 8080 --gpu-memory-utilization 0.90 --max-model-len 8192
    --model /opt/ml/model --served-model-name <deployment> Qwen/Qwen3-0.6B`. The image's start script then adds
    `--middleware sagemaker_serve.SageMakerRouteMiddleware`, which that line doesn't show (per the pinned source).
- **Reach:** only SigV4 `InvokeEndpoint`/`InvokeEndpointWithResponseStream`. Nothing was public.
- **Runs** (`runs`). Each later run reruns only the sections named in `GPUBOX_SPIKE_V_SECTIONS`:
  - **Run 1** (`m0tev-c79a6d`, 03:12–04:20Z) did (a), (a2) with D2's generate routes, and R53. Its (b) to (d) failed
    on two spike bugs, not on the engines (Deviations, below).
  - **Run 2** (04:43Z, `runs[1]`, recorded by hand) stopped in fixture setup: the credential process couldn't allocate
    under the probe memory cap. Nothing was created.
  - **Run 3** (`m0tev-b74bfc`, 04:44–05:46Z) did (b), (b2), (c), (c-r53) and (d). Passed.
  - **Run 4** (`m0tev-53d960`, from 05:49Z) reran (b), because run 3's `/v2/embed` call didn't validate (D2, below). It
    hit `InsufficientInstanceCapacity` (`v-capacity.json`).

| Check | Result | Key number |
|---|---|---|
| Isolation | every IC served isolated | 10 ICs |
| `route=` | dev-gated routes absent; **`/metrics` reachable** | 7 × 404; `/metrics` 200 |
| D2 | **6 of 7 routes PASS as measured**; `/v2/embed` unvetted, accepted by R59 on the source evidence | chat after the calls 200 in 0.44 s, no restart |
| ModelError | 424 with `OriginalStatusCode`, `OriginalMessage`, `LogStreamArn` | bad `max_tokens`: original 400 |
| Decode | measured on ml.g6.xlarge | **139.3 tok/s c1, 1017.5 tok/s c8** |
| 60 s | SageMaker answers at 60 s, and vLLM stops the work | 32/32 → 424, original 0, at 60.4–60.6 s |
| Streaming | events split across parts; IC deletion **drained** a stream | 1/97 and 56/7035 parts mid-event |
| CPU reservation | 3 cores place, no gain | c8 989.3 vs 1017.5 tok/s |
| R53 | requirements stopped by `STANDARD_AUTO_INSTALL_REQ=false`; **`model.py` still runs**; `SAGEMAKER_MODEL_PATH=/srv` (with the install off too) stopped it and served | 3 planted copies |
| Pooling (b) | 1024-dim, norm 1.0; token-ID arrays embedded | token IDs 200 |
| Encoder on vLLM (b2) | serves | 384-dim; parity pending Task 7 |
| TEI CUDA (c) | serves on the L4 (compute capability 8.9) | 384-dim; IC start 290 s |
| Transcription (d) | serves; `model` not needed | 200 with and without `model` |
| Observability | SageMaker's own metrics only | 23 metric names, no engine metric |
| Cost | 4 runs (one created nothing, one hit capacity) | **$3.13** upper bound |

`v.json` `status` is `failed`, and `failed_checks` lists one check, "D2 (R35) pooling": `/v2/embed` is unvetted (`open`).
R59 accepted it on the source evidence, so D2 is PASS by ruling, not by measurement.

## Isolation

Every IC served with `EnableNetworkIsolation` on the Model and the endpoint config (`sm.py`'s builders; every section's
first 200 is recorded). `HF_HUB_OFFLINE=1` is in every container's env by the code (`v.py` `QUIET`, `TEI_ENV`); per IC
it is recorded only for the R53 copies (`r53.envs`). So the presets render isolated and serve. The ICs were (a), (a2)
and the three R53 copies in run 1, and (b), (b2), (c), (c-r53) and (d) in run 3.

## Honest `/ping`

`honest_ping_s` is the first 200 after the IC is InService: (a) 0.5 s (M0 (j) saw 0.5 s), (b) 0.5 s, (b2) 0.3 s, (c) 0.3 s,
(c-r53) 0.3 s, (d) 1.0 s. IC start, from CreateInferenceComponent to InService with the data cache on (`*.ic_s`,
`r53.*.start_s`), was 397 s for (a) and (a2) and 369–389 s for the R53 copies. The endpoint was InService in 152 s
(`runs[0].endpoint_s`).

## `route=`

- `route=/v1/chat/completions,trace=1` reached chat (`a.honest_ping_s`). The middleware reads `route=(/[^\s,]+)` and
  stops at `,` (per the pinned source).
- With no `route=` (`a.no_route`), `/invocations` dispatched the chat body to chat (200).
- **Dev-gated routes** (`a.dev_gated`): every one answered exactly **404** from the container (`OriginalStatusCode`).
  SageMaker's own status is 424 `ModelError` (`a.dev_gated_sagemaker_status`). The routes are `/sleep`, `/wake_up`,
  `/collective_rpc`, `/reset_prefix_cache`, `/server_info`, `/v1/load_lora_adapter` and `/start_profile`. They are
  absent, not registered and refusing.
- **GET routes through `route=`** (`a.observe`): `/v1/models` answered 405, `POST /ping` 200, and **`/metrics` 200**.
  The middleware keeps the method, so these arrive as POST (per the pinned source). `/metrics` is reachable by any
  principal with `sagemaker:InvokeEndpoint`. Its body wasn't recorded: in the pinned source it is vLLM's Prometheus
  exposition. R60 covers it.
- The always-on routes are D2, below.

## D2: the 7 always-on vLLM routes (R55), against R35's PASS rule

The routes ran on the copy after the cut stream (R16): the 3-core chat copy (a2) for the generate routes
(`always_on.generate`), and the LLM-embedder copy (b) for the pooling routes (`always_on.pooling`). Before the calls, a
chat (or embedding) request carried a canary. No answer contained it, nor `/opt/ml`, `AWS_`, `SM_VLLM_` or an ARN
(`calls.*.foreign`: all empty).

| Route | Call(s) | What it did | Cost or serving state | Data | Verdict |
|---|---|---|---|---|---|
| `/scale_elastic_ep` | `{"new_data_parallel_size": 1, "drain_timeout": 5}` | 200 `{"message":"Scaled to 1 data parallel engines"}`; one log line matched "skipping scale" (`scale_skipped_log_lines: 1`): a **no-op** | none | none | PASS |
| `/scale_elastic_ep` | `{"new_data_parallel_size": 2, "drain_timeout": 5}` | container **500** "Scale failed": **refused** (per the pinned source, a DP=1 engine client has no elastic EP and fails before setting any state) | none: `/is_scaling_elastic_ep` stayed false and chat answered | none | PASS |
| `/is_scaling_elastic_ep` | `{}` | 200 `{"is_scaling_elastic_ep":false}`: read-only | none | a boolean | PASS |
| `POST /ping` | `{}` | 200, empty | none | none | PASS |
| `/generative_scoring` | a query, two items, two label token IDs | 200, two scores: inference | none (per-request GPU work, no new resource) | its own scores | PASS |
| `/v1/chat/completions/batch` | two conversations, `max_tokens` 8 | 200, one choice per conversation: inference | none; but one request carries N conversations, so Task 8's output cap and timeout reasoning must count conversations | its own completions | PASS |
| `/v1/messages/count_tokens` | one Anthropic-shape message | 200 `{"input_tokens":10,…}` | none | a count | PASS |
| `/v2/embed` | run 3: `texts` ×2, `input_type: "search_document"` | container **400** "Unsupported input_type 'search_document'. Supported values: document, query". The route is registered and validates `input_type` against the model's prompt names; the body didn't validate | none: embeddings after it 200 in 0.32 s, no restart, 1 instance | none | **unvetted** (`pooling_verdict.unvetted`); accepted by R59 |

Around the generate calls (`always_on.generate`): chat after them answered **200 in 0.44 s** (`chat_after`). vLLM's start
lines in the IC log didn't change (4 before, 4 after), so nothing restarted, and the endpoint kept 1 instance.
`generate_verdict`: **PASS**, with nothing unvetted.

Around the pooling calls (`always_on.pooling`, run 3): `/v1/embeddings` after them answered 200 in 0.32 s, the start lines
stayed at 2, and there was 1 instance before and after. `pooling_verdict`: **not pass**, with `unvetted: ["/v2/embed"]`.
In fix round 1 the verdict counts a route only if a call to it was answered or refused; a 400/422 means the body didn't
validate. The verdict was recomputed from the recorded calls (`hand_edited`). Run 3 recorded a vacuous pass.

**D2: PASS for 6 of the 7 routes, as measured.** Every call to `/scale_elastic_ep`, `/is_scaling_elastic_ep`,
`POST /ping`, `/generative_scoring`, `/v1/chat/completions/batch` and `/v1/messages/count_tokens` was refused or a no-op
(the inference routes change nothing). Chat answered after them, nothing restarted and no foreign data came back.
`/v2/embed` has no answered or refused call. **R59 accepted it on the source evidence**: per the pinned source its
handler is `/v1/embeddings`'s (`vllm/entrypoints/pooling/embed/api_router.py`). It also validated its input, and the copy
kept serving. Task 12's T2 makes one well-formed `/v2/embed` call (R59). Under R36 and R60, the always-on routes and
`/metrics` go into plan, consent and SKILL as reachable by any principal with `sagemaker:InvokeEndpoint`.

## Served names

Both the deployment ID and the Hub ID worked as `model` (200 each, `a.served_names`). `gpt-4o` got the container's **404**
"The model `gpt-4o` does not exist." (`a.served_names_gpt4o`; SageMaker 424 `ModelError`). Task 8's model check answers
that case itself.

## ModelError

`max_tokens` 100000, past `max_model_len` 8192, is refused up front, not clamped (`a.model_error`): SageMaker
**424 `ModelError`**, `OriginalStatusCode` **400**, and `OriginalMessage` `{"error":{"message":"max_tokens=100000 cannot be
greater than max_model_len=max_total_tokens=8192. …","type":"BadRequestError","param":"max_tokens","code":400}}`.

The botocore response keys (`model_error_response_keys`) are `Error`, `LogStreamArn`, `Message`, `OriginalMessage`,
`OriginalStatusCode` and `ResponseMetadata`. Task 8's `restore` reads `OriginalStatusCode` and `OriginalMessage`. It never
returns:
- `LogStreamArn`: an ARN, which carries the account ID; the harness records only its presence;
- `Message`: "Received client error (404) from <container host> with message …", which names the container host
  (`a.served_names_gpt4o.message`).

## Decode rate

`a.decode` (Qwen3-0.6B, 256-token completions, measured on ml.g6.xlarge with 1 reserved core): **139.3 tok/s at
concurrency 1, 1017.5 tok/s at concurrency 8**. With 3 reserved cores (`a2.decode`): 138.4 and 989.3. Task 9's
`sizing.non_stream_tokens` calibrates its estimate with these, labelled "measured on ml.g6.xlarge".

Observed in the live log, not recorded: a single long stream slowed from about 153 to about 114 tok/s over 8000 tokens,
in the engine's stats lines.

## 60 s under load

`timeout_storm`: 32 parallel non-streaming 7000-token chat requests. **All 32 passed 60 s, and none succeeded.**
SageMaker answered each at 60.4–60.6 s with **424 `ModelError`**, `OriginalStatusCode` **0**, and `OriginalMessage` "Your
invocation timed out while waiting for a response from container <host>. Review the latency metrics for each container
in Amazon CloudWatch, resolve the issue, and try again." (`sample_error`). Task 8 maps that, status 0 plus this message,
to 504 `timeout` with "set stream: true".

`after_storm`: **vLLM stopped the abandoned requests.**
- `engine_stats` shows 32 running from the storm's start to 58 s, then **0 at 68 s**. Generation was 2339 tok/s at the
  start, falling to 797.
- Short requests 10 s after the storm answered in 0.32–0.39 s (`latencies_s`), the baseline.
- `aborted_log_lines` is 0: per the pinned source, vLLM logs aborts only with `--enable-log-requests`, which gpubox
  doesn't set.
- Inferred: SageMaker ends the container request at 60 s, and vLLM's request cancellation stops the work. So a
  non-streaming request that times out frees the GPU at once, and the output cap is about the reply fitting in 60 s, not
  about a runaway generation.

`long_stream`: the same 7000-token request, streamed, **completed** in 52.7 s (7035 parts, `[DONE]`).

## Streaming

- `stream` (128 tokens): 97 `PayloadPart`s, the first at 0.46 s. **1 part didn't end on an event boundary**, and in the
  7000-token stream 56 of 7035 didn't (`long_stream`). SSE events do split across parts, so Task 11's joiner is
  required. `v-stream-parts.json` holds the first 40 parts of the short stream.
- `stream_error` (a bad streamed request): it fails **at the start**, with the same 424 `ModelError` (original 400),
  before any part.
- `cut_stream`: the IC was deleted 0.31 s into a 7000-token stream. **SageMaker drained it:** the stream ran to `[DONE]`
  in 52.9 s, with no exception and no error event (`ended: complete`, `done_seen: true`, `error_event: false`).
  DeleteInferenceComponent took 107 s in all (`a.drop_s`). Observed in the live log, not recorded: vLLM logged its
  shutdown after the stream's end.
- So a stream doesn't break when its IC is deleted, and there is no cut recording. `v-stream-raw.json` has the whole
  short stream in `ok` (68 HTTP chunks, `a.raw_ok.chunks`) and `cut: []` with a `cut_note`. That note was written in
  fix round 1 by `v.raw_fixture` from `a.cut_stream`; see its `hand_edited` field (run 1's harness wrote the whole
  drained stream as `cut`).
- R62 covers Task 11. Inferred: in-flight streams finish before a deleted IC's container stops, which is what `stop`
  and `update` see.

## CPU reservation

`a2.placed` is **true**: 3 reserved cores placed on ml.g6.xlarge (`a2.ic_s` 397 s). `a2.decode` was 138.4 / 989.3 tok/s
against `a.decode` 139.3 / 1017.5: **no gain** (c8 −2.8%). The 1-core reservation stays, and plan's `vllm-cpu-cores`
warning says the copy is capped at 1 vCPU, with the measured rate.

## R53: repo code in the model dir (security)

Three throwaway copies of the chat model were made. Each had a planted `model.py`, a `requirements.txt` (`--no-index`,
`gpubox-r53-mark==0.0.1`) and `requirements/gpubox_r53_mark-0.0.1-py3-none-any.whl`. Each file leaves one marker line in
the IC's CloudWatch log if it runs: `model.py` when it's imported, and the wheel's `.pth` at every interpreter start once
installed. Neither opens a socket, the containers were network-isolated, and both marks work offline
(`test_v_offline.py`).

| Copy | Env (`r53.envs`) | `model.py` ran (`marks.model_py`) | requirements installed (`marks.pth`) | Serves (`chat`) |
|---|---|---|---|---|
| ctrl | the image's defaults (`STANDARD_AUTO_INSTALL_REQ` unset = true) | **yes**: 1, in the API server (`(APIServer pid=65) … model.py ran`, `log_lines`) | **yes**: the `.pth` ran 16 times, in 4 processes (pids 64, 65, 100, 101 in `log_lines`) | 200 |
| gpubox | `STANDARD_AUTO_INSTALL_REQ=false`, no `CUSTOM_*`/`SUPERVISOR_*` | **yes**: 1 | no: 0 (`install_disabled` 1: "Automatic requirements installation disabled") | 200 |
| empty | the gpubox copy's env + `SAGEMAKER_MODEL_PATH=/srv` | **no**: 0 | no: 0 (`install_disabled` 1) | 200 |

**R53 verdict** (`r53.verdict`, recomputed in fix round 1 by the fixed `r53_verdict`):
- **The marks work.** The control ran both files (`marks_work`).
- **`STANDARD_AUTO_INSTALL_REQ=false` stops the requirements install.** The gpubox copy installed nothing where the
  control installed (`requirements_blocked_by_STANDARD_AUTO_INSTALL_REQ_false`).
- **It doesn't stop `model.py`.** With `STANDARD_AUTO_INSTALL_REQ=false` and no `CUSTOM_*`, a planted
  `/opt/ml/model/model.py` still runs in the vLLM API server at start (`model_py_runs_with_gpubox_settings`). Per the
  pinned source, the hosting library's bootstrap imports it whatever the env.
- **`SAGEMAKER_MODEL_PATH` at an empty directory stops `model.py`, and the copy still serves.** This was shown with
  `STANDARD_AUTO_INSTALL_REQ=false` also set (`model_py_stopped_by_SAGEMAKER_MODEL_PATH`,
  `empty_copy_also_sets_STANDARD_AUTO_INSTALL_REQ_false`, `empty_model_path`).
  - That copy says nothing about requirements on its own: the install was already off there. Per the pinned source,
    the library would look for `requirements.txt` in that directory too, but V didn't test that alone.
  - vLLM still loads the weights from `/opt/ml/model` (`SM_VLLM_MODEL`).
  - `/srv`, `/mnt` and `/media` exist and are empty in the image (`r53.dirs_seen`, listed by the planted code).
- **Task 10 renders both settings either way:** `SAGEMAKER_MODEL_PATH=/srv` and `STANDARD_AUTO_INSTALL_REQ=false`.
  Staging still ships no `*.py`, no `requirements.txt` and no `requirements/`.
- **TEI (c-r53):** the same three planted files, in a copy of bge-small on TEI CUDA, left **no mark** (`c_r53.marks`:
  all 0), and it served 384-dim embeddings. **But there is no log-readability control:** run 3 read no TEI log line at
  all (`c_r53.log_head` is empty), so the absence is unconfirmed. The harness now records `log_readable` (TEI logs
  "Ready"). The image config shows a `./entrypoint.sh` and five router binaries (`hand_recorded.tei_cuda_image_routers`);
  whether any Python runs at its start isn't recorded. For TEI, R53's staging rule carries the weight.

## vLLM endpoint plugins (`attach_endpoint_plugins`)

r0.json's `endpoint_plugins` (`inventoried: false`) can be resolved (R65):
- **No endpoint plugin is installed in the pinned image.** The planted `model.py` listed every `vllm.*` entry-point
  group in the running container (`endpoint_plugins.entry_points`), and there is no `vllm.endpoint_plugins` group.
- `VLLM_PLUGINS` is unset in gpubox's containers (`endpoint_plugins.VLLM_PLUGINS`: null). Per the pinned source,
  endpoint plugins load only when `VLLM_PLUGINS` names them. R58's env allowlist keeps it unset.
- The only plugin group is `vllm.general_plugins`: `lora_filesystem_resolver` and `lora_hf_hub_resolver` (vLLM's own),
  and `modelexpress` (`modelexpress:register_modelexpress_loaders`, an entry point from outside vLLM). Per the pinned
  source, general plugins load in every vLLM process when `VLLM_PLUGINS` is unset, and they add no route.

## Pooling (LLM embedder, b)

(b) served Qwen3-Embedding-0.6B on vLLM's pooling runner (run 3; `b.ic_s` 366 s, first 200 0.5 s after InService):
- `b.embeddings`: **200, 1024 dims, norm 1.0**, so the output is normalized (inferred: vLLM applied the
  sentence-transformers Normalize module).
- `base64_status` 200.
- **`token_ids_status` 200:** vLLM embeds token-ID arrays (`input: [[1, 2, 3]]`) silently, so Task 8's proxy refuses
  integer arrays on `/v1/embeddings`.
- `b.prompt` is the model's query prompt: "Instruct: Given a web search query, retrieve relevant passages that answer the
  query\nQuery:". vLLM's `/v1/embeddings` doesn't apply it (per the pinned source), so the caller prepends it
  (`b.query_with_prompt`, which the parity test compares with the reference; Task 9's `embedding-prompts` warning).
- `/v2/embed` reads the prompt names: its `input_type` must be one of the model's prompts, `document` or `query`
  (`always_on.pooling`). Whether its `query` vector equals the prompted `/v1/embeddings` one was to be measured in run 4
  (`b.v2_embed_query`), which hit capacity.
- Chat on the pooling copy: container 404 (`chat_on_pooling_container_status`).

## Encoders on vLLM (D1, b2)

(b2) served the standard `/v1/embeddings` for `BAAI/bge-small-en-v1.5` on vLLM's pooling runner: **384-dim vectors** for
the three texts (`b2.embeddings`, `b2.vectors`), 0.3 s after InService (`b2.ic_s` 336 s). `engine = "vllm"` on an
encoder embedder serves.

Parity isn't decided yet. `tests/integration/hub/test_vllm_prompt_parity.py` needs Task 7's `tests/fixtures/models.json`,
and it skips, naming the file, until that exists (R64). The spike staged `main` = `5c38ec7c…` (`staged`). If the cosine
lands between 0.995 and 0.999, ask the human (the brief's rule).

## TEI CUDA on an IC (c)

**(c) passed.** TEI 1.9.4's CUDA image served on an L4 IC: `{"inputs": ["hello", "world"]}` returned **384-dim**
embeddings (`c.embed`), and the first 200 came 0.3 s after InService (`c.ic_s` 290 s). A 33-input batch got the
container's **422** "batch size 33 > maximum allowed batch size 32" (`c.over_batch`; SageMaker 424 `ModelError`).
- **Compute capability:** the GPU is an NVIDIA L4, **8.9** (`endpoint_plugins.gpu`, from `nvidia-smi` in the planted
  `model.py`, run 1).
- **Router builds:** the image ships builds for 75, 80, 90, 100 and 120, and an entrypoint that picks one
  (`hand_recorded.tei_cuda_image_routers`, from its config history). Which build ran isn't recorded.
- **Observed in the live log, not recorded:** these TEI start-up details are leads for Task 13, not evidence. `c.log_head`
  and `c_r53.log_head` are empty, because run 3's helper read only the first `FilterLogEvents` page, which can be empty.
  That is fixed and tested (`v.page_events`, in `test_v_offline.py`). The details:
  - TEI logged "Starting Bert model on Cuda(CudaDevice(DeviceId(1)))".
  - About 3 min 13 s passed with no log line between that and "Warming up model", in both TEI ICs. It is inside the IC
    start figure above.
  - Its args showed dtype Float32, 1 tokenization worker and 512 tokens per request.
  - It warned that `hidden_act=gelu` runs as the GeLU tanh approximation, not exact GeLU, "which might lead to subtle"
    numeric differences. Task 13's parity check should look for this rather than assume it.

So `tei-cuda` stays in `engines.lock.json` and `images.FAMILIES["tei"]`, and no `tei-gpu-unverified` warning is needed.

## Transcription on vLLM (d)

**(d) passed.** `openai/whisper-large-v3-turbo` on vLLM, through `route=/v1/audio/transcriptions`, with the multipart form
passed verbatim: **200**, "He hoped there would be stew for dinner, turnips and carrots and bruised potatoes, and fat
mutton pieces to be ladled out in thick, peppered, flour-fattened sauce." (`d.transcription`; first 200 1.0 s after
InService, `d.ic_s` 381 s).
- **R14:** the same form **without `model`** also got **200**, with the same text (`d.without_model`). vLLM 0.30 doesn't
  need `model` in the form, so Task 7's `transcription.multipart` sends none and Task 10 doesn't add the deployment ID.
- Task 7's `automatic-speech-recognition` row lists vLLM first, for GPU deployments.

## Detailed observability

`observability` is the union of runs 1 and 3 (`runs[*].observability`). Each run saw the same 23 metric names, for the
vLLM ICs and TEI's alike:
- `/aws/sagemaker/Endpoints`: CPUReservation, CPUUtilization, CPUUtilizationNormalized, DiskUtilization,
  GPUMemoryUtilization, GPUMemoryUtilizationNormalized, GPUReservation, GPUUtilization, GPUUtilizationNormalized,
  MemoryReservation and MemoryUtilization (dimensions EndpointName and VariantName);
- `/aws/sagemaker/InferenceComponents`: CPUUtilizationNormalized, GPUMemoryUtilizationNormalized,
  GPUUtilizationNormalized and MemoryUtilizationNormalized;
- `AWS/SageMaker`: ConcurrentRequestsPerCopy, Invocation4XXErrors, Invocation5XXErrors, InvocationModelErrors,
  Invocations, InvocationsPerCopy, ModelLatency and OverheadLatency.

**No engine metric arrived:** no vLLM name (`vllm:*`) and no TEI name, in any namespace, with a dimension naming this
run's endpoint or ICs.

Observed in the live log, not recorded: the vLLM container's access log showed `GET /metrics` requests from a 169.254.x.x
address, on the host's side, during run 1's (a2). What sends them, and what happens to the result, isn't recorded and
isn't visible in `ListMetrics`.

Without a control endpoint lacking `MetricsConfig`, V can't tell which of the 23 names detailed observability adds. R61
turned D7 off by default and has `status` read `/metrics` itself through `route=` (the recorded fact is `a.observe`'s
200). `DETAILED` stays empty.

## Cost

Rate: **$1.1267/h**, ml.g6.xlarge SageMaker Hosting, us-east-1 on-demand (AWS Pricing API, read 2026-10-14 before the
first create; `rate_usd_h`). The estimate then was 120 endpoint minutes, $2.25 (`cost_estimate`).

| Run | Sections | Endpoint minutes, CreateEndpoint to teardown (`runs[*].endpoint_minutes`) | Cost, upper bound (`runs[*].cost_usd`) |
|---|---|---|---|
| 1 `m0tev-c79a6d` | all; (b)–(d) failed on spike bugs | 67.0 | $1.26 |
| 2 | none (fixture setup failed before any create) | 0 | $0 |
| 3 `m0tev-b74bfc` | (b), (b2), (c), (c-r53), (d) | 61.5 (803 s of it the endpoint Creating, `runs[2].endpoint_s`) | $1.15 |
| 4 `m0tev-53d960` | (b) | 38.6, all of it Creating, then `InsufficientInstanceCapacity` (`v-capacity.json`) | $0.72 |
| **Total** | | **167.1** (`endpoint_minutes`) | **$3.13** (`cost_usd`) |

Inferred: the bound bills from CreateEndpoint, but SageMaker bills the instance from about InService. So run 4, which
never provisioned an instance, likely cost $0, and runs 1 and 3 about $1.21 and $0.90: about **$2.1** billed.

## Cleanup

Every run tore down in `finally` (`sm.teardown`, the reaper; `runs[*].leftovers` is `[]` for each). The verify sweep found
nothing after each run that created something: after run 1 (the controller, 04:22Z), run 3 (05:47Z) and run 4 (06:30Z),
it printed `verify: no test-* resources left` and `{"found": [], "left": []}` (`hand_recorded.verify_sweeps`). Run 2
created nothing.

## Deviations from the brief

- **R15's data-cache field (R63):** `DataCacheConfig` is a member of `InferenceComponentSpecification` only (botocore 1.43
  model; gpubox's `render.py` puts it there; `CreateEndpointConfig` refuses it, tested offline). So `data_cache` is a
  `create_ic` keyword, passed through `create_ic_placed`. Isolation and `MetricsConfig` are on `create_model` and
  `create_endpoint_config`, as R15 says, never on the IC.
- **Spike bugs that cost run 1's sections (b) to (d):**
  - The brief's `call()` cut every body at 20,000 characters, so (b)'s two 1024-dim embeddings didn't parse.
  - The section helper tracked live ICs by name, while every IC reused the run's name. So (b)'s IC wasn't dropped, and
    every later create met "already existing".
  - Fixed, with offline tests that catch both bugs again: full bodies (`v.body_text`, on run 1's recorded 23,725-byte
    stream body; records are clipped only when stored), ICs named per section from one table (`IC_SUFFIXES`, each
    with its own log group), and live ICs counted by position.
- **Always-on routes:** R16 puts the cut stream before them, and the cut deletes (a)'s IC, so D2 ran on (a2)'s copy and
  (b)'s. `always_on` is top-level in `v.json` (R35 reads it there), with `generate`, `pooling` and their verdicts.
- **R53:** the gpubox env also carries `OPT_OUT_TRACKING=true` (plan's Task 10 `vllm_env` sets the image's switch).
- **Additions:**
  - `/scale_elastic_ep` was also called with size 2, a size the copy can't reach.
  - D2 records restarts, instance count and a canary.
  - R14's call without `model`.
  - TEI on a planted copy (c-r53).
  - `a.after_storm.engine_stats`.
- **Evidence from an older harness, left as recorded:**
  - (a) and (a2) ran under one IC name and one log group, so `always_on.generate.before.starts` is 4: (a)'s 2 start
    lines plus (a2)'s 2, while `a.log.starts` is 2. Before equals after, so the no-restart check holds.
  - `always_on.pooling` holds run 3's single `/v2/embed` call. Today's harness sends four: `document`, `query`, none,
    and the bad one last.
  - `c.log_head` and `c_r53.log_head` are empty, and `c_r53` has no `log_readable`.
  - Run 1's `v-stream-raw.json` `cut` was the whole drained stream. It was emptied by hand, as `hand_edited` says.

## Not filed

The evidence for D2 goes to the human. Nothing is reported upstream: no outreach until the employer check.

## Spike R: R1 and R2 on a Ray CPU IC (Task 4)

One real run, `m0ter-ceeeab` (started 07:43:43Z, `started`; its end isn't recorded), in the test account (`<test-account>`, us-east-1): one ml.c6i.xlarge
endpoint with `MaxInstanceCount` 2, the pinned Ray CPU image (`serve-ml-sagemaker-cpu-v1.5.0`, Ray 2.59.0,
`sha256:1034b43d…aa4cb2d`, `image`) and the probe app (`tests/spike/te/apps/probe`: stdlib, starlette and ray only, no
`code/requirements.txt`; its constructor sleeps 90 s, `load_s`). Each IC reserved 2 cores and 4096 MB, so a second copy
needs the second instance (`ic`). Passed (`status`).

- **Evidence:** `docs/spikes/te/r.json`, redacted. Every number below cites its field; facts read from the image's
  source are marked **per the source**, and conclusions from recorded values **inferred**. Times named "container" are
  the probe's own clock (`copies_seen`) or the IC log's (`ic.*.log`); "client" times are this machine's.
- **Harness:** `tests/spike/te/test_r_ray_cpu.py`, its helpers in `tests/spike/te/r.py` (reusing spike V's `multipart`,
  `error_record`, `cost_usd` and log reader), and offline self-tests in `tests/spike/te/test_r_offline.py`: the probe's
  own parser run from its source, and every summary and decision line recomputed from `r.json`.
- **Order:** IC `probe` (the image's default `RAYSERVE_BACKEND_TIMEOUT`, 300 s per the source): its start, R1, R2 (i)
  to (iii), then a scale-out to 2 copies. IC `b58` (the same app with `RAYSERVE_BACKEND_TIMEOUT=58`, as Task 15 renders
  every Ray container): its start and the 70 s calls (`r2.backend_58`).
- **Reach:** only SigV4 `InvokeEndpoint`/`InvokeEndpointWithResponseStream`. Nothing was public.

| Check | Result | Key number |
|---|---|---|
| R1 multipart | reached the app unchanged | 10,493 bytes, same sha256, both fields, boundary intact |
| R2 (i) buffered reply on the stream API | **not one part** | 100,000 bytes in 14 parts, at most 8,192 each |
| R2 (ii) 70 s reply | InvokeEndpoint 424 at 60 s; **the stream API completed** | stream 200 at 70.1 s |
| R2 (ii) abandoned work | default timeout: **ran to the end**; `RAYSERVE_BACKEND_TIMEOUT=58`: **cancelled** | finished 2 / cancelled 2 |
| R2 (iii) reply size | **26 MB passed on both APIs** | 6,291,456 kept as the promise |
| R2 (iv) at IC start | the first call waited on the constructor and failed | 1 of 24 non-200 (424, original 0, at 60.4 s) |
| R2 (iv) at scale-out | no error; one call waited 49.1 s on the new copy | 0 of 173 non-200 |
| R2 (iv) with 58 s | the first call got the adapter's 504 | 1 of 30 non-200 (424, original 504, at 58.3 s) |
| `/ping` | healthy while the constructor still ran | first health check 84.7 and 86.5 s before the app was ready |
| ModelError on CPU | 424 with the container's status and body | 400, 413, 500 |
| InferenceId | reaches the container | `x-amzn-sagemaker-inference-id`, same value |
| Cost | one run | **$0.18** upper bound |

### R1: multipart through InvokeEndpoint

`r1`: a 10,493-byte `multipart/form-data` body (`sent_bytes`: a text field `model` and a 10,240-byte `file` part with
every byte value, lone CR and LF included) reached the app **unchanged**:
- `same_bytes`, `same_sha256` and `same_content_type` are true: the body's SHA-256 in the app is the one sent, and the
  app's `Content-Type` is `content_type_sent`, boundary included (`content_type_seen`).
- `fields`: the probe's stdlib email parser found both parts, `model` (text/plain, 1 byte) and `file` (`a.wav`,
  audio/wav, 10,240 bytes). `test_r_offline.py` runs the probe's own parser on the same form here and gets the same
  fields.
- The only `X-Amzn-SageMaker-*` header the app got was `x-amzn-sagemaker-custom-attributes` (`r1.headers`).

**Decision:** multipart passes (`decisions.multipart_passes`), so `/v1/audio/transcriptions` ships on Ray in Task 15
(its Step 10 changes nothing).

### R2 (i): a buffered reply through the stream API

`r2.one_part`: a 100,000-byte reply, which the Ray adapter buffers whole before answering (per the source:
`sagemaker_serve.py` returns `response.content`), came back as **14 `PayloadPart`s**, the first at 0.53 s
(`first_part_s`), sized 343, 2048, then 8192 bytes (`part_bytes`). Every size test split the same way: at most 8,192
bytes a part (`r2.sizes.*.stream.part_bytes.max`). A 14-byte reply after 70 s came as one part
(`r2.slow_70s.stream.parts`).

Inferred: SageMaker forwards what it has read, up to 8 KiB a part, whether or not the container streams. A caller of
the stream API must join parts even for a buffered Ray reply (Task 11's joiner already does).

### R2 (ii): a reply that takes 70 s

`r2.slow_70s` (image default, 300 s adapter timeout):
- `non_stream`: InvokeEndpoint answered **424 `ModelError`, `OriginalStatusCode` 0** at 60.32 s, with SageMaker's
  "Your invocation timed out while waiting for a response from container <host>…" (`original_message`), as spike V saw
  on vLLM.
- `stream`: InvokeEndpointWithResponseStream **completed: 200 at 70.1 s**, one part (the whole 14-byte body), first byte
  at 70.1 s. A buffered response longer than 60 s completes under the stream API's limit.
- `app_state`: **finished 2, cancelled 0**. The sleep whose caller SageMaker had answered at 60 s ran to its end:
  with the adapter's default timeout, the replica keeps working on a request nobody waits for.

`r2.backend_58.slow_70s` (`RAYSERVE_BACKEND_TIMEOUT=58`):
- `non_stream`: **424, `OriginalStatusCode` 504**, `OriginalMessage` `{"error": "Request timeout"}`, at 58.3 s: the
  adapter's own answer (per the source: its `httpx.TimeoutException` branch).
- `stream`: the same 424/504 **at the start** of the stream (`error_at: start`) at 58.08 s: no part.
- `app_state`: **finished 0, cancelled 2**. When the adapter gave up, Serve cancelled both sleeps (the probe counted
  `asyncio.CancelledError`). The IC log has the adapter's "Timeout proxying to Ray Serve" line for each of the three
  58 s answers, the start's first call included (`ic.b58.log.lines`).

**Decisions:** with Task 15's `RAYSERVE_BACKEND_TIMEOUT=58`, nothing on Ray runs past 58 s on either API, and an
abandoned request stops (`decisions.abandoned`: `ran-to-end` by default, `cancelled` at 58 s). That is what Task 15
renders. The stream API's completion past 60 s (`decisions.stream_past_60s`) is recorded for a later long-job shape
(study 7.2), not for this plan.

### R2 (iii): the response-size ceiling

`r2.sizes`: 6,291,456 (the promise, a control), 7,000,000, 20,000,000 and 26,000,000 bytes each came back **200 on both
APIs**, the whole size (`bytes`). InvokeEndpoint took 0.28–0.97 s (`invoke.s`); the stream API sent 769, 855, 2,442 and
3,174 parts (`stream.parts`).

**Decision:** the largest size tested passed on both APIs (`decisions.response_cap.largest_200`: 26,000,000 each), so
gpubox keeps **6,291,456 bytes as its promise** (`decisions.response_cap.cap`); Task 7's route limits stay. Bigger
replies pass today, but the API reference documents 6 MB, and gpubox doesn't promise what AWS doesn't.

### R2 (iv): what a caller sees while a copy loads

A watch called `/echo` every 2 s, one call at a time, and recorded each answer (`timeline`) and each copy's constructor
start and end (`copies_seen`, container clock).

- **At IC start** (`r2.start_errors`, 120 s from InService, polled every 3 s): the IC was InService 207.2 s after create
  (`ic.probe.in_service`), **73.4 s before its constructor finished** (`ready_after_in_service_s`). The first call
  waited **60.41 s and got 424 `ModelError`, `OriginalStatusCode` 0** (SageMaker's container timeout,
  `first_errors["424/0"]`). The second waited 11.19 s and got 200 (`slow_200`: 1): it sat in Serve's queue until the
  constructor returned. The other 22 answered in 0.09 s. **1 of 24 non-200 (share 0.042).**
- **At scale-out** (`r2.scale_out_errors`): the watch started right after the CopyCount 2 request (`t0_epoch`,
  07:54:06Z), and its times count from there. The second copy needed the second instance; `CurrentCopyCount` read 2
  at 327.5 s (`copies_reached_s`), **83.7 s before the new copy's constructor finished**
  (`ready_after_in_service_s`). The 15 calls of the next 34.5 s went to the old copy. The first call routed to the new
  copy (at 362.0 s) **waited 49.14 s and got 200**; every later call went to it and answered in about 0.08 s. **0 of
  173 non-200 (share 0)**, with one 200 that waited (`slow_200`: 1).
  - Inferred: SageMaker began routing to the new copy about 41 s after its constructor started (copy times and the
    timeline), so with a 90 s load a request waited at most about 49 s, inside 60 s. A load longer than about 100 s
    would have made that call a 424, as the IC start's first call was. One scale-out, one sequential caller: this is
    one observation, not a bound.
- **With `RAYSERVE_BACKEND_TIMEOUT=58`** (`r2.backend_58.start_errors`): InService 214.1 s after create, 59.0 s before
  the constructor finished. The first call got **424, `OriginalStatusCode` 504, `{"error": "Request timeout"}` at
  58.34 s** (`first_errors["424/504"]`); the rest 200 in 0.09 s. **1 of 30 non-200 (share 0.033).**
- **What `/ping` reported** (`ic.*.log`, container log times): the entrypoint printed "Ray Serve is ready!" 2.0 s
  (probe) and 1.9 s (b58) after the constructor started, and the adapter passed its first health check 5.3 s and 3.5 s
  after it (`first_health_check`): **84.7 s and 86.5 s before the app was ready**. Per the source, the adapter's
  `/ping` asks Serve's `/-/healthz`, which on the head node is 200 once the route table has a route
  (`proxy_router.py` `ready_for_traffic`), whether or not a replica is running. The scale-out copy's log lines all
  carry one batched timestamp, so its times come from the probe's clock instead.

What a request that waits on a loading copy gets (`decisions.loading_answers`): **424 `ModelError` with
`OriginalStatusCode` 0** (SageMaker's container timeout) under the image's default timeout, and **424 with
`OriginalStatusCode` 504 and `{"error": "Request timeout"}`** under `RAYSERVE_BACKEND_TIMEOUT=58`
(`decisions.loading_answers_backend_58`). Both messages match the `STILL_STARTING` pattern Task 14 writes (checked on
the recorded text); so do the 70 s calls' answers, which is why its message says "still loading, or the request runs
longer than 60 s".

**Decisions:**
- Task 14's smoke treats both answers as "still loading" until `STARTUP_S`. Its unit test reads
  `r2.start_errors.first_errors` and `r2.scale_out_errors.first_errors` (here only `424/0`); gpubox's own rendering
  answers `424/504`, which is in `r2.backend_58.start_errors.first_errors`.
- The share of non-200s while a copy loaded is above 0 at IC start (1 of 24; 1 of 30 at 58 s) and 0 at scale-out (0 of
  173; `decisions.scale_out_errors` is false). **Ruled by R67** (pre-flight section 9): the cause, `/ping` healthy
  about 85 s before the app, showed at every copy start, so the warning, renamed `copy-start-errors`, is on for every
  Ray deployment whatever the scale-out share, and Task 14's test reads both of R's `start_errors` records. No
  rerun.
- `docs/spikes/te/upstream-ray-ping.md` has the evidence for the upstream fix.

### ModelError on CPU

`r2.model_errors`: the probe's `/fail` answered 400, 413 and 500, and InvokeEndpoint gave each as **424 `ModelError`**
with `OriginalStatusCode` 400, 413 and 500 and `OriginalMessage` the probe's own body
(`{"error":"probe failure 400","error_type":"probe"}`). The botocore response keys (`response_keys`) are `Error`,
`LogStreamArn`, `Message`, `OriginalMessage`, `OriginalStatusCode` and `ResponseMetadata`, as spike V saw on vLLM; the
record keeps only whether a `LogStreamArn` came back (`has_log_stream_arn`), and `message` names the container host and
the account, redacted. Each is cut to 300 characters after redaction; where the cut falls inside the account ID it
keeps only the start of the placeholder (`in account <account`, in the four `model_errors` messages; fix round 1). The 500 through the stream API fails at the start the same way (`r2.model_errors_stream`).
Task 8's `restore` test reads these when V's record is missing.

### InferenceId

`r2.headers_seen`: with `InferenceId` set, the app got `x-amzn-sagemaker-custom-attributes` and
**`x-amzn-sagemaker-inference-id`**, and its value was the one sent (`r2.inference_id`: `echoed` equals `sent`).
Without it, only the first (`r1.headers`): SageMaker passes no request ID of its own. So Task 14's runtime logs the
header on every error line, and `gpubox logs --request-id` (Task 8, which sends its request ID as `InferenceId`) finds
a Ray request's lines.

### Cost (R)

Rate: **$0.204/h**, ml.c6i.xlarge SageMaker Hosting, us-east-1 on-demand (AWS Pricing API, read 2026-10-14 before the
first create; `rate_usd_h`). Estimate then: 45 endpoint minutes plus 20 of a second instance, $0.22
(`cost_estimate`). Measured: 32.3 endpoint minutes, CreateEndpoint to teardown (`endpoint_minutes`), plus 22.0 minutes
for the second instance from the scale-out request to teardown (`second_instance_minutes`): **$0.18** upper bound
(`cost_usd`). One run; no rerun.

### Cleanup (R)

The run tore down in `finally` (`sm.teardown`; `leftovers` is `[]`). The verify sweep afterwards
(`uv run --group dev --group spike python -m tests.reaper.reap --verify`; its time isn't recorded) printed `verify: no test-* resources
left` and `{"found": [], "left": []}`.

### Deviations from the brief (R)

- **`start_errors` is under `r2`:** the brief's test wrote it at the top level, but its Interfaces and Task 14's unit
  test read `r2.start_errors`.
- **Never retried, for real:** botocore's `retries={"max_attempts": 1}` counts retries, so it allows two attempts
  (verified offline: it resolves to `total_max_attempts` 2). R's client sets `total_max_attempts: 1`
  (`test_a_call_is_never_retried`). Spike V's `v.RT`, gpubox's `invoke/sagemaker.py` `RUNTIME` and the plan's
  `STREAM` use the same `max_attempts: 1`; they aren't changed here (R66 rules that they change).
- **A control size:** 6,291,456 was added before 7, 20 and 26 MB, so the promise itself is measured on both APIs.
- **The `b58` IC:** Task 15's `RAY_ENV` cites R2 for the adapter's 504 at 58 s, which the brief's run (the image's
  300 s default) couldn't show. A second IC with `RAYSERVE_BACKEND_TIMEOUT=58` measured its start and the 70 s calls,
  in the same run, after the first IC was deleted (`ic.probe.drop_s` 153.7 s).
- **The scale-out window** runs until 120 s past the call that saw 2 copies (at most 30 min), not a fixed 600 s: M0 (i)
  took 372 s to place a second copy, which 600 s would have cut into the load. It took 327.5 s here, and the window
  445.9 s.
- **`first_errors` is keyed by status and container status** (`424/0`, `424/504`): both answers are 424.
- **The probe also reports** which copy answered, its constructor times and the `InferenceId` value, writes a log line
  when its constructor starts and ends, and `/state` names the copy. The IC wait polls every 3 s (`sm.wait_ic`: 15 s),
  to time InService against the constructor.
- **R1 is one call** (the brief made the same call twice), and the stream API's answer to a container 500 is added.
- **Files:** the helpers and their offline self-tests (`r.py`, `test_r_offline.py`) are new, in spike V's pattern.

### Not filed (R)

`docs/spikes/te/upstream-ray-ping.md` is the issue text. Nothing is filed upstream: the human files it after the
employer check.

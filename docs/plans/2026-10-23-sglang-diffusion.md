# SGLang for diffusion models: video and image generation on every GPU of a node (plan, 2026-10-23)

**Revision 1 (2026-10-23).** This revision follows `.scratch/sdd/2026-10-23-sglang-diffusion/plan-review.md`
(1 Critical, 12 Important, 16 Minor) and the main session's rulings on it (below, "Rulings"). Each fix has a named
test that fails without it.
- **C1:** `fit_error` sizes sglang through `engine_render` (`sglang_layout`), never the generic one-GPU `check_fit`.
  `engine_render` takes the staged list. Test: `test_fit_error_sizes_sglang_by_its_own_layout`.
- **I1:** "sglang" joins `render.ENGINE_FAMILIES` (code-free weights prefix, engine lint). Its `_container`
  branch comes first. Test: `test_sglang_weights_take_the_code_free_prefix_and_the_engine_lint`.
- **I2:** no `forbidden()` change. Test: the Ray one-prefix render's `PYTHONPATH` still lints
  (`test_ray_deps_pythonpath_still_lints`).
- **I3:** `UPDATE_DOWN_MIN[("sglang", "gpu")]`, `UPDATE_DOWN_ESTIMATED` and `RANKLESS`. This revision drops the
  target-1.0 claim. Test: `test_sglang_plans_its_availability_and_update_lines`.
- **I4:** `cli.ENGINE_PRESETS` gains "sglang". Test: `test_init_writes_no_app_for_an_sglang_model`.
- **I5:** FSDP means `--dp-size` 1. Test: `test_fsdp_runs_one_replica`.
- **I6:** gpubox refuses a repo that SGLang serves through a start-time overlay download
  (`sglang-needs-overlay`). Test: `test_an_overlay_repo_is_refused`.
- **I7:** the adapter asks SGLang for PNG and sweeps everything it and SGLang write. Tests:
  `test_image_jobs_ask_for_png`, `test_the_sweep_removes_every_old_file`.
- **I8:** this revision drops the planned smoke check. The T2 asserts the ping's pipeline.
- **I9:** goal maps to SGLang's `auto` (cost to `memory`). The card says "fits on the GPUs". It also states SGLang's
  own placement rule and the activation limit. Test: `test_goal_picks_auto_except_cost`.
- **I10:** `serve(host, port)`. Tests bind 127.0.0.1 and use no network namespace.
- **I11:** the container tier runs the adapter under coverage inside the DLC, and its data joins the gate. If that or
  the CPU generation gate fails, Task 3 stops for the human.
- **I12:** the image leg is part of the T2 (p4d, layout A). One cost figure covers both legs.
- **Minors** M1-M16 appear where they belong (named inline as "(Mn)"), and the re-review's N1-N6 the same way
  ("(Nn)").

**Ask (human, 2026-10-23, relayed after the MiniMax-H3 trial):** an SGLang engine for diffusion models (text to
video, image to video, text to image), the way gpubox serves LLMs with vLLM. The trial ran MiniMax-H3 as `task =
"custom"` on ml.p4d.24xlarge with diffusers group offload onto one A100: 957 s for a 5 s clip, 7008 s (about $49) for
14.4 s from a photo, 7 of 8 GPUs idle.
**Design:** `docs/product-decisions.md`, "SGLang for diffusion models (proposed, main session)". **Research:**
`docs/research/2026-10-23-sglang-diffusion.md` (cited, and named "research §N" below). R2-R10 are this plan's rulings.

**Base:** `main` at 481fe03. Line numbers below are main's at 481fe03. Implementers follow `.scratch/sdd/rules.md`.

---

## Goal

`gpubox plan` picks `engine = "sglang"` for a Hub repo whose diffusion pipeline SGLang 0.5.22 serves natively. It
splits the instance's GPUs the way SGLang's own measurements recommend: each video job gets every GPU, and image
replicas fill the node. It then deploys AWS's SGLang SageMaker DLC with gpubox's adapter in front of `sglang serve`.
Calls are jobs: `gpubox invoke --job --output clip.mp4` submits, waits and fetches. gpubox builds and pushes no
image, and no model gets its own code. One p4d T2 (a video leg and an image leg) proves it.

## Spec

**What plan does for an sglang task** (tasks `text-to-video`, `image-to-video`, `text-to-image`):
1. **Detection (Task 2):** the repo's `model_index.json` `_class_name` names a native SGLang pipeline, or the repo ID
   matches SGLang's non-diffusers pattern table. Both come from `engines/sglang.json` (Task 1). Any other repo gets
   `engine-not-for-model`, with today's custom-code fix. A quantized checkpoint (the repo's `config.json` or the
   DiT's) gets `sglang-quantized`. A repo that SGLang completes with an overlay repository it downloads at start
   gets `sglang-needs-overlay`.
2. **Sizing (Task 4):** stored safetensors bytes per top-level folder (HubMeta.files, staged files only). The DiT is
   the `transformer*` folders, or half the total when none is staged. The DiT's heads come from
   `transformer/config.json`.
3. **Layout (Task 4):** one IC copy holds the instance (k = 1: a job's state lives in its copy). Inside it SGLang
   runs `replicas` engines of `gpus` GPUs each (`--num-gpus replicas x gpus`, `--dp-size replicas`). The default
   `gpus` for video is every GPU. For images it is the fewest that fit without FSDP. The `gpus` key overrides it.
   FSDP comes on when the DiT is over half of one GPU's memory, and then one replica runs (`--dp-size` 1). Heads
   that don't divide by `gpus` get an explicit Ulysses x ring split. When only host memory holds the weights, plan
   warns (`sglang-offload`). When nothing holds them, plan raises `model-too-large` (the walk skips the type, as for
   vLLM).
4. **Scale (Task 4):** at most one instance (`jobs-one-instance` refuses `[scale] max` above 1). Scale to zero as
   today.
5. **The container (Tasks 3, 4):** the pinned DLC. The adapter bundle is the primary data source at `/opt/ml/model`.
   The weights sit on the `weights` channel (`render.WEIGHTS_MOUNT`) under the code-free prefix, network isolated.
   `PYTHONPATH=/opt/ml/model` and `SGLANG_PLUGINS=gpubox` make the DLC's `python3 -m sglang.launch_server` load
   gpubox's plugin, which runs the adapter in that process. The adapter answers `/ping` and `/invocations` on 8080 and
   runs `sglang serve` on 127.0.0.1:30010.
6. **The adapter's protocol (Task 3):** `/invocations` takes a JSON object with `op`:

   | op | body | reply |
   |---|---|---|
   | `ping` (also `{}`) | | 200 `{"ok": true, "pipeline", "task_types", "num_gpus", "replicas", "output": "video"\|"image"}`. 503 `{"error": "loading"}` |
   | `submit` | `prompt`, and any of `negative_prompt`, `size` ("WxH"), `width`, `height`, `seconds`, `num_frames`, `fps`, `seed`, `num_inference_steps`, `guidance_scale`, `task_type`. Also `images` (base64 JPEG or PNG, at most 4) and `extra` (the model's own fields) | 200 `{"id", "status": "queued"}`. 429 `busy` past the queue cap |
   | `status` | `id`, `wait` (0-50 s, default 0) | 200 `{"id", "status": "running"\|"done"\|"failed", "parts", "bytes", "media_type", "inference_time_s", "error"}`. 404 `job-gone` |
   | `fetch` | `id`, `part` | 200 `{"id", "part", "parts", "media_type", "b64"}` (4 MiB raw a part). 409 until done |
   | `delete` | `id` | 200 `{"id", "deleted": true}` |

   Errors are `{"error": "<code>", "message"}` with a 4xx or 5xx. SGLang's video jobs have no running state of
   their own (queued, then completed or failed), so a job is `running` from submit until it ends. `gpubox:image:<i>`
   in `extra` names the i-th image. Videos are MP4, images PNG.
7. **Output (Task 5):** the card's engine, `layout:`, `placement:` and `jobs:` lines. The warnings `sglang-offload`
   and `sglang-settings-by-family`. `gpubox invoke --job`.

**Out of scope (named):** image-to-image and SGLang's `/v1/images/edits`. The diffusers backend fallback. Quantized
checkpoints. Overlay repositories. More than one instance (stateful sessions, a later slice). Per-component dtype
reading (sizes are stored bytes). Activation sizing (the card states the limit). The model's own residency threshold
(the card states SGLang's rule). Dynamic batching. LoRA routes (never reachable). The dashboard and the `/r/` proxy
beyond today's pass-through. EKS. vLLM-Omni. A build-and-push image path (the fallback if H1 changes, see Rulings).

## Global Constraints

- **No model-specific code.** Nothing in `src/gpubox`, `skills` or `frontend/src` names a model or a model library
  (`tests/unit/test_no_model_specific_code.py`). Detection keys on `model_index.json` and the vendored
  `engines/sglang.json` (VENDORED), never on `library_name` ("diffusers" is a guarded library name). Fixtures name
  models only under `tests/`. `MODEL_NAMES` gains "wan", "z-image" and "zimage" (Task 1, M13). Prose never writes
  "WAN" for a network (the guard matches it).
- **No mocks.** Pure logic gets plain unit tests (the adapter's validation, the layout, the job loop over a `send`
  callable). The Hub, AWS, SGLang and containers are only ever real. No stand-in SGLang server.
- **Coverage ≥ 95 %** per file, total line and function. It combines the unit, local and container suites (`make
  coverage-offline`, `make coverage-finish`). The adapter's lines inside the DLC count through an in-container
  coverage run (Task 3). No `pragma: no cover` for reachable lines. If the adapter can't reach 95 % this way, Task 3
  stops and the main session takes it to the human (ruling I11).
- **Lint gate:** `make lint` (ruff + pyrefly) runs before every commit. `make test` stays green.
  `sglang_adapter/*.py` must also parse as Python 3.12 (the DLC's), held by a unit test.
- **Exposure (builder-security):** the adapter's bind host is the module constant `BIND = "0.0.0.0"`. Only `main()`
  inside the SageMaker container uses it, and that container publishes no port. SageMaker's signed `InvokeEndpoint`
  (IAM, SigV4) is the gate, and the copy is network isolated. `GPUBOX_SGLANG_BIND` may override the bind host.
  gpubox's render never sets it. SGLang binds 127.0.0.1 only. Every test passes `127.0.0.1` (ruling I10: no
  network-namespace exception). Container tests use `--network none` and no `-p`. gpubox invents no auth. The adapter
  never forwards a caller's path, URL or unknown field to SGLang. SGLang's other routes (LoRA, image edits,
  profiling) are unreachable through it.
- **No start-time Hub download, ever** (ruling I6): engines run with `HF_HUB_OFFLINE=1`. gpubox stages anything
  SGLang would fetch at start, or refuses it at plan.
- **No account info in git** (`docs/working-rules.md`): no account IDs, ARNs, profiles or names in files. The DLC
  registry account in `engines.lock.json` is AWS's public DLC account, as for vLLM.
- **AWS:** none in Tasks 1-5 (Task 1 reads public ECR anonymously). Task 6 runs in us-east-1 only, under `gpu.lock`
  (`aws_gpu`), with teardown verified. Nothing public.
- **Commands:** Filter output with rg, grep or tail. Never read a large file or output whole.
  Scratch goes in `<worktree>/.scratch/<agent>/`, and its agent deletes it. Never use `/tmp` on this
  machine.
- **Skills** are short plain procedures (`docs/working-rules.md`). Every doc change lands with its code.
- **Smallest change:** make the smallest change that does the whole job. Reuse the vLLM engine's structure.

## Rulings

**The main session's (2026-10-23, reversible):**
- **H1, the image path:** no build. Pin AWS's SGLang 0.5.22 Ubuntu SageMaker DLC by digest. Ship the adapter as a
  gpubox-built code bundle. Hand over through an SGLang plugin entry point (research §4, table A). If the human
  later prefers build and push (table B), the plan changes as follows. Task 1's lock entry becomes a base digest.
  Task 3 adds a Dockerfile and a `gpubox image build`. The bootstrap stack gains a `gpubox/sglang-diffusion`
  repository and push rights. Task 4's render takes the pushed digest as an own image. Every other task stands.
- **The jobs model:** one instance per sglang deployment (0 or 1 instances). A job dies on scale-in, the warm
  window's end, an update or a crash. The card says so.
- **The CPU gate's fixture:** SGLang's own CI fixture `yujiepan/stable-diffusion-3-tiny-random` (9 MB, downloaded in
  tests, never committed). Its card names no licence, accepted for a test download.
- **C1:** for sglang, `fit_error` calls `engine_render` with `p.selected` instead of the generic `check_fit`.
- **I5:** when FSDP is on, `--dp-size` is 1. Replicas (SGLang's data-parallel engines inside the one copy) fill the
  node only when no FSDP is needed. The IC copy count stays 1 either way: a job's state lives in its copy.
- **I6:** plan refuses a model whose pipeline needs an overlay repo (`sglang-needs-overlay`). The planner checked
  staging it and does not take it. SGLang can read a local overlay (`model_overlay.py:459-466`, with the registry
  overridden by `SGLANG_DIFFUSION_MODEL_OVERLAY_REGISTRY`, `python/sglang/utils.py:34-46`). But an overlay's
  manifest may name a custom materializer, a `.py` SGLang executes at start (`model_overlay.py:519-553`), and engine
  weights stay code-free (R53).
- **I9:** no `speed` mapping. Goal `cost` gives `memory`, and every other goal gives SGLang's `auto`. The card says
  the weights fit on the GPUs. It also says that SGLang's auto mode places each component, and that auto offloads
  the DiT unless each GPU has the model's own minimum free. It states that gpubox doesn't size a job's activations.
- **I10:** the bind-host fix. Tests pass 127.0.0.1.
- **I11:** no exception to the 95 % per-file gate. The container tier counts (Task 3, step 8).
- **I12:** the image leg is a required part of the T2, on ml.p4d.24xlarge with layout A only. ml.g6e.xlarge isn't
  among the test account's allowed types, and adding it is the human's call. The T2's one cost figure covers both
  legs. The main session asks the human for it when the code is ready.
- **I1-I4, I7, I8 and every Minor:** as the review proposes.

**The planner's (the main session may reverse):**
- **R2, one copy and one instance:** as the jobs model above. Stateful sessions (same instance) are the later way to
  more instances.
- **R3, native pipelines only,** BF16/FP16 checkpoints only (SGLang's own native limit, research §2), with SGLang's
  own fallbacks pinned off (`--model-type diffusion --backend sglang`, M3).
- **R4, the adapter's allowlist:** SGLang's generic fields only (Spec 6), with ranges. `extra` passes only when no
  string inside it is a path or a URL. No key in it may be one of SGLang's path, output or count fields
  (research §4's hazard list). Images are base64 only.
- **R5, sizing on stored bytes:** an fp32 DiT counts double what SGLang serves (shortcut, upgrade: read each
  component's safetensors header). `FSDP_SHARE` 0.5, `RESIDENT_SHARE` 0.85 and `HOST_SHARE` 0.8 are opinions, named
  constants with "(opinion)".
- **R6, the layout rule** (research §3, SGLang's measured guidance, not gpubox's): video runs one replica over every
  GPU. Images use the fewest GPUs that fit without FSDP, and replicas fill the node. `gpus` overrides per replica.
- **R8, outputs and the queue:** the adapter keeps a finished output until `delete`, or one hour after it finished
  (`KEEP_S`). Its sweep removes every file under its output and upload directories older than that, SGLang's own
  copies too. It caps unfinished jobs at `2 x replicas` (`QUEUE_PER_REPLICA`, opinion).
- **R9, T2 selection:** the shared files this slice touches (`cli.py`, `target.py`, `render.py`, `select.py`,
  `consent.py`) make the selector pick many SageMaker T2s. As in M4a, none of them reruns. The shared changes get
  unit and local tests, and the 95 % gate uses main's carried aws data. Only Task 6's T2 runs.
- **R10, the CPU generation gate (Task 3, step 7):** Task 3 gives SGLang's CPU platform up to 30 min. It tries the
  tiny fixture in the DLC on this machine. If it serves the fixture, its op-flow test stays and covers the adapter's
  SGLang half. If not, Task 3 records the FINDING and stops when the adapter is below 95 % (ruling I11).

---

## Map: what changes where (main at 481fe03)

| file:line | today | change (task) |
|---|---|---|
| `src/gpubox/engines.lock.json` | 8 entries | `sglang` entry (1) |
| `src/gpubox/engines/__init__.py` | `TeiCaps`, `VllmCaps` | `SglangCaps`, `sglang()`, `pipeline_of`, `by_name`, `needs_overlay` (1) |
| NEW `src/gpubox/engines/sglang.json` | | the vendored contract: pipelines, the non-diffusers table, registered Hub IDs, overlay source IDs, flags, version, image, seal (1) |
| `scripts/probe_engines.py`, `scripts/bump_engines.py` | vLLM and TEI | the sglang reader (AST only) and its mirror (1) |
| `src/gpubox/targets/sagemaker/images.py:17` `FAMILIES` | ray, tei, vllm | `"sglang": {"gpu": "sglang"}` (1) |
| `tests/unit/test_no_model_specific_code.py:29`, `:162` | | `MODEL_NAMES` + "wan", "z-image", "zimage". `VENDORED` + sglang.json (1) |
| `src/gpubox/contracts/catalog.json:86-95` | t2i, t2v, i2v refused | three tasks with an sglang `/jobs` route. image-to-image and any-to-any stay refused (2) |
| NEW `src/gpubox/contracts/examples/jobs-ping.json` | | the route's example (2) |
| `src/gpubox/detect/configs.py:26` `JSON_FILES` | | + `model_index.json`, `transformer/config.json`, `RepoFiles.model_index` and `.dit_config` (2) |
| `src/gpubox/contracts/select.py:996` `select`, `:141` `Selection` | ray, tei, vllm | `_sglang`, engine "sglang" (2) |
| `src/gpubox/config.py:90` `ENGINES` | ray, tei, vllm | + "sglang" (2) |
| `src/gpubox/cli.py:430` `ENGINE_PRESETS` | tei, vllm | + "sglang": init writes no `app/` (2, I4) |
| `src/gpubox/contracts/engine_args.py:20` | VLLM, TEI | `SGLANG` allowlist (six keys), `SGLANG_FORBIDDEN` (2) |
| NEW `src/gpubox/sglang_adapter/{__init__,adapter,hook}.py` | | the adapter and the plugin (3) |
| `src/gpubox/ship/bundle.py:205` `build_files` | | `adapter_bundle()` builds the deterministic adapter bundle with it (3) |
| `src/gpubox/targets/sagemaker/logs.py:45`, `:57` | | `ENGINE_FATAL["sglang"]`, the adapter's start line (3, M6) |
| `pyproject.toml` `[tool.coverage.paths]`, `Makefile:54`, `:205-219` | | the in-container path map. `COV_SGLANG_T1` in the combines (3, I11) |
| `src/gpubox/contracts/sizing.py` | vLLM, TEI | `DiffusionSize`, `diffusion_size`, `sp_split`, `per_gpu`, the three shares (4) |
| `src/gpubox/targets/sagemaker/target.py:932-1081` | `EngineRender`, `engine_render` | `SglangLayout`, `sglang_layout`, the sglang branch, a `staged` parameter. `EngineRender.sglang` (4) |
| `target.py:562-585` `fit_error`, `:2140` `plan_deploy`'s `engine_render` | `check_fit` for every engine | sglang through `engine_render(..., staged=p.selected)` (4, C1) |
| `target.py:185` `check_gpus`, `:2031` `plan_deploy`, `:1423` `plan_warnings` | | sglang takes `gpus`. `jobs-one-instance`. The two warnings (4) |
| `target.py:220-223` `UPDATE_DOWN_MIN`, `UPDATE_DOWN_ESTIMATED`, and `:2340` `RANKLESS` | no sglang | `("sglang", "gpu")`: 12, estimated. `RANKLESS` + "sglang" (4, I3) |
| `src/gpubox/targets/sagemaker/engine_env.py:98`, `:174` | | `sglang_env` and ENGINE_ENV_NAMES (no `forbidden()` change: I2) (4) |
| `src/gpubox/targets/sagemaker/render.py:115`, `:313-319` | `ENGINE_FAMILIES = ("tei", "vllm")` | + "sglang". A `_container` sglang branch before the `ENGINE_FAMILIES` one: bundle primary, weights channel (4, I1) |
| `target.py:1506` `engine_doc`, `src/gpubox/consent.py:1134` `engine_lines` | | `layout`/`jobs` doc and the layout, placement and jobs lines (5) |
| `src/gpubox/invoke/sagemaker.py`, `src/gpubox/cli.py:1713` `invoke` | | `run_job`, `--job` and `--image` (5) |
| docs and skills | | `skills/gpubox-deploy/references/diffusion.md` (NEW), `SKILL.md`, `engines.md`, `own-images.md:44-48`, `calling.md`, `docs/specs/2026-10-11-gpubox-interfaces.md`, `docs/verification.md` (5, 6) |
| NEW `tests/integration/aws/test_t2_sglang.py`, and `src/gpubox/targets/sagemaker/instances.json` p4d `tested` | | the T2 (both legs). "sglang" in p4d's `tested` after it passes (6, M16) |

**Unchanged on purpose:** the vLLM, TEI, Ray and own-image paths. `render.per_instance` (k = 1 falls out of an IC
that reserves every GPU). The walk (`ranked_types`: cheapest type that fits). The bootstrap stack. The weights
staging rules (`ship.weights`, code-free). `forbidden()` and `FORBIDDEN_ENV` (I2: plan refuses `[env]` for engines,
`target.py:1932-1940`, and `PYTHONPATH` is a reserved name, `config.py:78-81`). `wants_one_prefix` (already false
for sglang, `target.py:1364-1367`, M16). `observed()` (it also needs `family in detailed`).

---

## Task 1: the pin and SGLang's data

**Files:** `src/gpubox/engines.lock.json`, NEW `src/gpubox/engines/sglang.json`, `src/gpubox/engines/__init__.py`,
`src/gpubox/targets/sagemaker/images.py`, `scripts/probe_engines.py`, `scripts/bump_engines.py`,
`tests/unit/test_no_model_specific_code.py`, NEW `tests/unit/test_engines_sglang.py`, and the existing lock tests
(`rg -l "engines.lock" tests/unit`).

**Interfaces:**
```python
# engines.lock.json, "sagemaker":
"sglang": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/sglang@sha256:a06e65cab2acbc14fbede521a8b2939a3504849ae7fe2c6e6526810d6967daad",
           "tag": "0.5.22-gpu-py312-cu130-ubuntu24.04-sagemaker", "family": "sglang", "version": "0.5.22",
           "accelerator": "gpu", "ami": "al2023-ami-sagemaker-inference-gpu-4-1",
           "public_mirror": "public.ecr.aws/deep-learning-containers/sglang",
           "cc": ["8.0", "8.6", "8.9", "9.0", "10.0", "10.3", "12.0"]}
# engines/__init__.py
@dataclass(frozen=True)
class SglangCaps:
    version: str
    pipelines: frozenset[str]        # native pipeline_name values, DiffusersPipeline (the fallback) left out
    non_diffusers: dict[str, str]    # registry.KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS, as SGLang has it
    hub_ids: frozenset[str]          # lower-cased Hub IDs register_configs names (settings chosen by name)
    overlay_ids: frozenset[str]      # model_overlay.BUILTIN_MODEL_OVERLAY_REGISTRY's source IDs (I6)
    telemetry_opt_out: str           # the DLC's opt-out env name (OPT_OUT_TRACKING; "" when the image has none)
def sglang() -> SglangCaps: ...
def pipeline_of(caps: SglangCaps, repo: str, class_name: str) -> str | None: ...
    # SGLang's order (registry.get_model_info): a non_diffusers pattern match on the repo first (a pattern with "/"
    # matches the whole ID or its short name, one without is a substring), then class_name in pipelines; else None
def by_name(caps: SglangCaps, repo: str) -> bool: ...
    # registry._get_config_info steps 1-2: the ID is registered, or a registered short name is in the repo's short name
def needs_overlay(caps: SglangCaps, repo: str) -> bool: ...
    # model_overlay.resolve_model_overlay_target: the ID itself, or (a local dir) its short name equal to a source's
```
`sglang.json` also carries `flags` (the serve flags' dests), read by one unit test only (M8), never at run time.

**Steps:**
1. The lock entry above, with the `source` text extended by one sentence. sglang is AWS's Ubuntu SGLang SageMaker DLC
   (upstream `lmsysorg/sglang:v0.5.22` plus AWS's CVE pins). The planner read its digest 2026-10-23 from the public
   mirror (anonymous). It uses the same repository and digest in every region as the other DLCs (M2c). But no one
   tested it outside us-east-1 (M16), and no one tests it until Task 6. `cc` comes from SGLang's AOT kernel build
   list (`python/sglang/kernels/aot/CMakeLists.txt`, sm_80 and up). The `regions` map needs nothing: 763104351884 is
   the DLC account in both regions.
2. `images.FAMILIES["sglang"] = {"gpu": "sglang"}`. On a CPU type `images.variant` answers `engine-unavailable` for a
   family other than vllm (`images.py:102-117`). Plan never reaches it for sglang, because `select._sglang` refuses a
   CPU type first (Task 2, M7). `hardware_problem` refuses a GPU below cc 8.0 (g4dn) from `cc`.
3. `scripts/probe_engines.py`: `SGLANG_KEYS = ("sglang",)`. `write` pulls the pinned DLC from the public mirror (no
   ECR token: anonymous), copies `/sgl-workspace/sglang/python/sglang/multimodal_gen/` and
   `/usr/local/bin/bash_telemetry.sh` out with `docker cp` (no process runs), and reads source text only:
   - `runtime/pipelines/**/*.py`: every class-level `pipeline_name = "<s>"` assignment (ast), minus
     `DiffusersPipeline`
   - `registry.py`: the `KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS` dict literal (ast.literal_eval)
   - `runtime/utils/model_overlay.py`: the keys of `BUILTIN_MODEL_OVERLAY_REGISTRY` (ast.literal_eval)
   - `configs/pipeline_configs/*.py`: every `register_configs(..., hf_model_paths=[...])` list of string literals
   - `runtime/server_args/server_args.py`: the `ServerArgs` dataclass's annotated field names (`flags`)
   - the telemetry script's opt-out variable (`OPT_OUT_TRACKING`, the review's reading, "" when none).
   It writes `engines/sglang.json` with these keys: `v`, `version` (the lock's) and `image` (the lock's uri). It also
   writes `source` (the files read, with `SGLANG_BUILD_COMMIT` from the image config) and `python` (the writer's, as
   vllm.json). It adds `sha256` over the rest (the vllm.json seal, `sha256_covers` as it states). `check` re-seals
   and holds `image` to the lock.
4. `scripts/bump_engines.py`: sglang's `public_mirror` key is all it needs. Confirm that `check` lists sglang. Also
   confirm that it proposes a newer `0.5.*-gpu-py312-cu130-ubuntu24.04-sagemaker` tag when one exists. A bump also
   reruns Task 3's container tests (the hand-over) before the digest moves (the docstring says so).
5. `engines.sglang()` loads and caches `sglang.json`. `pipeline_of`, `by_name` and `needs_overlay` work as the
   interfaces say.
6. The guard: `VENDORED` gains `("src/gpubox/engines/sglang.json", "SGLang's native pipelines, its non-diffusers and
   overlay model tables and registered Hub IDs in the pinned DLC")`; `MODEL_NAMES` gains "wan", "z-image" and
   "zimage".

**Tests (pure unless marked):**
- `test_the_lock_pins_sglang_by_digest`: the entry's uri matches `images.DIGEST_URI`. Family "sglang", version
  "0.5.22", accelerator "gpu". `images.engine("sglang").ami == images.GPU_4_1`. `cc` as above.
  `images.for_instance("ml.p4d.24xlarge", "sglang").key == "sglang"`.
- `test_sglang_has_no_cpu_variant_and_needs_cc_8`: `images.variant("sglang", "cpu")` raises `engine-unavailable`
  (M7). `ml.g4dn.xlarge` (7.5) gets a hardware refusal naming 7.5.
- `test_sglang_json_is_sealed_and_names_the_locked_image`: the seal recomputes. `image` equals the lock uri.
- `test_the_pinned_pipelines`: `{"WanPipeline", "ZImagePipeline", "StableDiffusion3Pipeline", "MiniMaxH3Pipeline"}
  <= caps.pipelines`; `"DiffusersPipeline" not in caps.pipelines`; `caps.version == "0.5.22"`; `caps.overlay_ids`
  has six IDs. `caps.telemetry_opt_out == "OPT_OUT_TRACKING"`.
- `test_pipeline_of_follows_sglangs_order`: `pipeline_of(caps, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "WanPipeline") ==
  "WanPipeline"`; for the first `caps.non_diffusers` key with a "/", a repo of that ID in upper case with class
  `"XModularPipeline"` gives its pipeline. `pipeline_of(caps, "acme/x", "StableDiffusionPipeline") is None`.
  `pipeline_of(caps, "acme/x", "") is None`.
- `test_by_name_matches_sglangs_short_names`: `by_name(caps, "Wan-AI/Wan2.2-TI2V-5B-Diffusers")`.
  `by_name(caps, "acme/Wan2.2-TI2V-5B-Diffusers-ft")` (a registered short name inside). Not
  `by_name(caps, "acme/my-video-model")`.
- `test_needs_overlay_matches_ids_and_short_names`: every `caps.overlay_ids` ID is true. `"acme/" + its short name`
  is true (the basename rule, `model_overlay.py:182-195`). `"acme/x"` is false.
- `test_the_allowlist_is_made_of_pinned_flags` (M8): `set(engine_args.SGLANG) <= set(sglang.json["flags"])`
  (written in Task 2's tests file once `SGLANG` exists).
- `test_the_probe_reads_source_text_only`: the reader runs on a tmp tree of four hand-written files. They are a
  pipeline class with `pipeline_name = "APipeline"`, a registry with a two-entry pattern dict, an overlay module
  with a one-entry registry, and a pipeline config calling `register_configs(hf_model_paths=["Org/A-Model"])`. The
  reader returns exactly those values. It refuses a file with a syntax error and names it.
- `test_the_guard_names_wan_and_z_image`: planted "Wan2.2", "Z-Image" and "ZImagePipeline" lines in a tmp product
  file are found, and "wanted" and "swan" are not.
- **Network:** `uv run --group dev --group spike python scripts/probe_engines.py check` passes (anonymous reads).

**Acceptance:** lint and unit green. `probe_engines.py check` green. The guard green. Per-file coverage of
`engines/__init__.py` and `images.py` ≥ 95 %.

---

## Task 2: the tasks, detection and selection

**Files:** `src/gpubox/contracts/catalog.json`, NEW `src/gpubox/contracts/examples/jobs-ping.json`,
`src/gpubox/detect/configs.py`, `src/gpubox/contracts/select.py`, `src/gpubox/config.py`, `src/gpubox/cli.py`
(`ENGINE_PRESETS`), `src/gpubox/contracts/engine_args.py`, NEW `tests/unit/test_select_sglang.py`, the catalog and
engine-args tests (`rg -l "refused" tests/unit/test_catalog*.py`, `tests/unit/test_engine_args.py`),
`tests/integration/local/test_cli_scaffold.py` (init), and NEW fixture files (below).

**Fixture files** (test data, Apache-2.0, the Hub's bytes at the sha in the path, the two files only):
- `tests/fixtures/configs/Wan-AI--Wan2.2-TI2V-5B-Diffusers@b8fff73/{model_index.json,transformer/config.json}`
  (`WanPipeline`, 24 heads, 30 layers)
- `tests/fixtures/configs/Wan-AI--Wan2.1-T2V-1.3B-Diffusers@0fad780/{...}` (`WanPipeline`, 12 heads)
- `tests/fixtures/configs/Tongyi-MAI--Z-Image-Turbo@f332072/{...}` (`ZImagePipeline`, `n_heads` 30)
- `tests/helpers.py`: their staged-file lists as `(path, bytes)` tuples summing per folder to the research's sizes.
  Wan2.2: transformer 19_999_234_632, text_encoder 11_361_851_208, vae 2_818_777_808. Z-Image: transformer
  24_619_690_888, text_encoder 8_044_982_000, vae 167_666_902. It also holds `DIT56_COMBINED_144GB`, a hand-built
  shape: one folder `part/` of 144_016_376_436 bytes and a `transformer/config.json` dict
  `{"num_attention_heads": 56}`. Its name states its shape (the motivating repo's licence is "other", so nothing of
  it is copied).

**Interfaces:**
```json
"text-to-video": {"hub": ["text-to-video"], "engines": {"sglang": [
  {"path": "/jobs", "family": "jobs", "shape": "gpubox.jobs", "media": "json", "example": "jobs-ping.json",
   "limits": {"part_bytes": 4194304, "max_wait_s": 50, "max_images": 4}}]}},
"image-to-video": {"hub": ["image-to-video", "image-text-to-video"], "engines": {"sglang": [ ...the same... ]}},
"text-to-image": {"hub": ["text-to-image"], "engines": {"sglang": [ ...the same... ]}}
```
```python
# detect/configs.py
JSON_FILES += ("model_index.json", "transformer/config.json")
RepoFiles.model_index -> dict; RepoFiles.dit_config -> dict
# select.py
def _sglang(task: str, meta: HubMeta, files: RepoFiles, args: dict, instance_type: str) -> Selection: ...
# engine_args.py (M10: the six keys a user has a reason to set)
SGLANG = {"model_variant": TEXT, "model_id": TEXT, "performance_mode": TEXT, "use_fsdp_inference": BOOL,
          "ulysses_degree": INT, "ring_degree": INT}
SGLANG_FORBIDDEN = {"model_path", "host", "port", "output_path", "input_save_path", "served_model_name",
                    "num_gpus", "dp_size", "backend", "model_type", "strict_ports", "lora_path",
                    "prompt_enhancer_config", "pe_server_url", "srt_encoder_url", "otlp_traces_endpoint",
                    "enable_metrics", "webui"}
# cli.py
ENGINE_PRESETS = ("tei", "vllm", "sglang")
```

**Steps:**
1. Catalog: the three tasks above. Remove their three `refused` entries. Keep `image-to-image`, `any-to-any` and
   `video-text-to-text` refused. `jobs-ping.json` is `{"op": "ping"}`, the route's example (the deploy smoke posts
   it). The submit bodies live in the skill (Task 5), not in examples.
2. `JSON_FILES` and the two `RepoFiles` properties. A repo without them reads `{}` (no new Hub call: they come with
   the small files plan already reads).
3. `select._sglang`:
   - `caps = engines.sglang()`. Then `pipeline = engines.pipeline_of(caps, meta.repo, files.model_index.get("_class_name",
     ""))`.
   - None: `engine-not-for-model`, cause `"SGLang {caps.version} has no native pipeline for {class or 'this repo'}"`,
     fix the task's old refused text (own code on a GPU: `task = "custom"`, a diffusion library in
     requirements.txt), escaped with `shown`.
   - `engines.needs_overlay(caps, meta.repo)`: `sglang-needs-overlay` ("SGLang completes this model with a companion
     repository it downloads at start, which a network-isolated copy can't. Serve it as your own code (task =
     \"custom\")") (I6).
   - quantized: `quant_method(files)` non-empty, or `quant_method` on `files.dit_config` (diffusers keeps
     `quantization_config` in the DiT's config, M12). Or the repo name has `-4bit`, `-awq` or `-gptq` (SGLang's own
     test). Then `sglang-quantized` ("SGLang serves BF16 and FP16 diffusion checkpoints natively. Use the unquantized
     repo").
   - a named CPU type: `engine-needs-gpu`.
   - `Selection(task, "sglang", "gpu", reason=f"SGLang serves the repo's {pipeline} natively", ...)`. When
     `not engines.by_name(caps, meta.repo)` and no `[engine_args] model_id`, plan adds the warning
     `sglang-settings-by-family`: "SGLang didn't register {repo} by name, so it picks {pipeline}'s settings by
     family. If outputs look wrong, set [engine_args] model_id to the base model's name".
   - `select()`'s `try_one` routes `e == "sglang"` to it. `knobs.check("sglang", args)` runs first.
4. `config.ENGINES` gains "sglang". `Selection.engine`'s comment says so. `cli.ENGINE_PRESETS` gains "sglang", so
   `gpubox init` writes no `app/`, stages no code files (`cli.py:638`) and writes the contract's example (I4).
5. `engine_args`: `SGLANG` and `SGLANG_FORBIDDEN`. `num_gpus` and `dp_size` refuse with the fix "set gpus in
   gpubox.toml". `performance_mode` takes auto, speed, memory or manual. Values render as one token (the module's
   rule). No run-time flags check (M8): a key off the allowlist gets today's `engine-arg-not-allowed`.

**Tests:**
- `test_a_native_video_pipeline_selects_sglang`: the Wan2.2 fixture's files with `pipeline_tag` "text-to-video":
  task "text-to-video", engine "sglang", accelerator "gpu", reason contains "WanPipeline", no warnings.
- `test_the_image_text_to_video_tag_is_image_to_video`: a HubMeta with `pipeline_tag` "image-text-to-video" chooses
  task "image-to-video".
- `test_a_pattern_repo_selects_its_pipeline`: the first `caps.non_diffusers` ID with a "/" that isn't an overlay
  source, with class `"XModularPipeline"`, selects sglang with that pipeline in the reason.
- `test_an_overlay_repo_is_refused` (I6): each `caps.overlay_ids` ID with the Wan2.2 files: `sglang-needs-overlay`.
- `test_a_pipeline_sglang_lacks_is_refused_with_the_custom_fix`: class "StableDiffusionPipeline": SelectionRefused
  `engine-not-for-model`, the fix contains `task = "custom"`.
- `test_a_quantized_diffusion_checkpoint_is_refused`: a repo named "acme/x-4bit" with the Wan2.2 files, and the
  Wan2.2 files with `{"quantization_config": {"quant_method": "fp8"}}` added to `transformer/config.json` (M12):
  both `sglang-quantized`.
- `test_a_fine_tune_under_another_name_warns`: "acme/my-video-model" with the Wan2.2 files: the warning
  `sglang-settings-by-family` naming `model_id`. With `[engine_args] model_id = "Wan2.2-TI2V-5B-Diffusers"`, none.
- `test_image_to_image_stays_refused`: `task-refused`.
- `test_sglang_engine_args`: `model_variant = "fl2va"` passes. `output_path` refused (forbidden). `num_gpus = 2`
  refused with "set gpus". `performance_mode = "fast"` refused naming the four values. `attention_backend` refused
  as not allowed (M10).
- `test_engine_sglang_loads_from_gpubox_toml`: a v 3 file with `engine = "sglang"` loads. `engine = "sglng"` is
  refused listing the four engines.
- `test_init_writes_no_app_for_an_sglang_model` (I4, local, offline: the fixture's files as `init`'s detection input,
  as the existing init tests feed theirs): no `app/`, no `requirements.txt`, `[invoke]` is the ping example, no
  `skeleton_sha256`.
- The catalog tests: the three tasks have an sglang route `/jobs` and no refused entry. The refused list is the rest.

**Acceptance:** lint, unit and `make test-local` green. The guard green (no model name in `src`). Coverage of
`select.py`, `engine_args.py`, `configs.py` ≥ 95 %.

---

## Task 3: the adapter, its plugin, its bundle and its coverage

**Files:** NEW `src/gpubox/sglang_adapter/__init__.py`, `adapter.py`, `hook.py`, `src/gpubox/ship/bundle.py`,
`src/gpubox/targets/sagemaker/logs.py` (M6), `pyproject.toml` (`[tool.coverage.paths]`), `Makefile`
(`COV_SGLANG_T1`), NEW `tests/unit/test_sglang_adapter.py`, NEW `tests/integration/local/test_sglang_adapter_process.py`,
NEW `tests/integration/containers/test_t1_sglang.py`, `tests/engines_local.py` (an anonymous public-mirror pull),
and `tests/unit/test_logs.py`.

**The adapter's rules** (`adapter.py` uses the standard library, plus Pillow imported inside the image function only
(M16). It uses relative imports and no gpubox import. It uses Python 3.12 syntax. It runs as `gpubox_sglang` in the
DLC and as `gpubox.sglang_adapter` in tests):
- **Constants** (M11): `PART = 4 * 2**20`, `WAIT_MAX_S = 50`, `MAX_IMAGES = 4` (a unit test holds them equal to the
  catalog route's `limits`). Then `BODY_MAX = 6 * 2**20`, `KEEP_S = 3600`, `QUEUE_PER_REPLICA = 2`,
  `BIND = "0.0.0.0"`, `PORT = 8080` and `SGLANG = "http://127.0.0.1:30010"`.
- **`main()`:** read `GPUBOX_WEIGHTS`, `GPUBOX_MODEL_ID`, `GPUBOX_SGLANG_OUTPUT` (video or image) and
  `GPUBOX_SGLANG_ARGV` (a JSON array of strings, gpubox's flags, whose `--dp-size` gives `replicas`, else 1, M11).
  Make the repo-named link (research §2: `/tmp/gpubox-model/<org>/<name>` → the weights, in the copy's own `/tmp`).
  Start
  `sglang serve --model-type diffusion --model-path <link> --backend sglang --strict-ports true --host 127.0.0.1 --port
  30010 --output-path <OUT> --input-save-path <IN> <argv>` (M3) with `cwd` an empty directory
  `/tmp/gpubox-sglang/cwd` (M2), `GPUBOX_SGLANG_CHILD=1` and `PYTHONPATH` removed from its env, its stderr piped.
  Print `gpubox-sglang: starting sglang serve <argv as JSON>` to stderr, flushed (M4). If the spawn itself fails
  (`OSError`, e.g. no `sglang` on `PATH`), print the exit line below with code 127. The error is its last line. Then
  return 1 (N4). A reader thread re-emits each
  child stderr line to stderr and keeps the last. When the child exits, the thread prints `gpubox-sglang: sglang serve exited
  <code>: <the last line, at most 300 characters>` and shuts the server down; `main()` then returns 1, so the process
  exits through `sys.exit` (atexit runs: coverage saves, M4, I11) and SageMaker replaces the copy. With inference
  components SageMaker doesn't replace an instance on a failing ping (research §4, N6), so this exit is the only heal.
  Then `serve(os.environ.get("GPUBOX_SGLANG_BIND", BIND), PORT)`. `OUT` and `IN` are under `/tmp/gpubox-sglang/`.
- **`serve(host, port)`:** the HTTP half alone (a `ThreadingHTTPServer`), so a test runs it on 127.0.0.1 with no
  SGLang (every `/health` read then fails: loading) (I10).
- **`/ping`, GET and POST** (M5): 200 when SGLang's `/health` answers 200 within 1 s, else 503 `{"error":
  "loading"}`. `POST /invocations`: body at most `BODY_MAX` (413 over), a JSON object (400; a `RecursionError` from
  `json.loads` is a 400 too, M2), `op` one of the five (400, default `ping`). Every other path 404.
- **`submit`:** validate, then 503 `loading` if SGLang isn't ready, then refresh the unfinished jobs' states from
  SGLang (M11) and answer 429 `busy` at `QUEUE_PER_REPLICA x replicas` unfinished jobs. Fields and ranges: `prompt`
  1-10000 characters when given (SGLang refuses a missing prompt where its pipeline needs one). `negative_prompt` ≤
  10000. `size` `^\d{2,5}x\d{2,5}$` and ≤ 4096 x 4096. `width`, `height` 16-4096. `seconds` 1-60. `num_frames`
  1-1000. `fps` 1-120. `seed` 0 to 2^31-1. `num_inference_steps` 1-200. `guidance_scale` 0-50 (a number, never a
  bool). `task_type` one of the server's `supported_task_types`. `images`: at most `MAX_IMAGES`, each base64
  decoding to a JPEG or PNG Pillow opens, at most 4096 x 4096, re-encoded to `IN/<uuid>.png`. The first image is
  `input_reference` unless `extra` names it. `extra`: a JSON object, depth ≤ 16, merged at the top level after the
  generic fields (the adapter refuses a generic key in it). Placeholders `gpubox:image:<i>` become the i-th image's
  path. The adapter refuses any other string that starts with `/`, `.` or `~`, contains `..`, `/` or `://`, or
  starts with `file:`. It names that string's JSON path (a bare relative path such as `etc/hosts` holds a `/`, M2). It
  refuses keys in `REFUSED_KEYS` anywhere (research §4's
  hazard list: `output_path`, `input_reference`, `reference_url`, `video_path`, `video_url`, `perf_dump_path`,
  `upscaling_model_path`, `frame_interpolation_model_path`, `diffusers_kwargs`, `model`, `n`,
  `num_outputs_per_prompt` (M2), `response_format`, `output_format`, `background` (I7), `extra_body`, `extra_json`,
  `extra_params`, `profile`, `output_file_name`). It also refuses unknown top-level keys (400 naming
  them).
- **Video:** `POST /v1/videos` (JSON) with that body. The job ID is SGLang's. **Image:** a worker thread posts
  `/v1/images/generations` with `response_format` `b64_json`, `output_format` `png` (SGLang's default is JPEG,
  `entrypoints/openai/utils.py:221-229`, I7) and `n` 1 (a 3600 s timeout). It writes the decoded image to
  `OUT/<id>.png`. The ID is the adapter's (`img_<uuid hex>`). Each SGLang call is one small function (I11).
- **`status`:** a caller's `id` must match `^[A-Za-z0-9_-]{1,128}$` before it goes into a URL (M2). Video from `GET
  /v1/videos/{id}` (`queued` → `running`, `completed` with a `file_path` → `done`, `failed` → `failed` with
  `error.message` cut to 2000 characters, and 404 → `job-gone`: "the copy restarted or the job expired: submit
  again"). Image status comes from the adapter's table. `wait` long-polls: re-read every 2 s until the status
  changes or `wait` passes. `parts = ceil(bytes / PART)`, `media_type` `video/mp4` or `image/png`.
- **`fetch`:** reads `part` from the job's file only if its real path is under `OUT` (M2). 409 `not-done` before
  `done`, 400 for a part out of range.
- **`delete`:** removes the file, then `DELETE /v1/videos/{id}` (video) or the table entry. A sweep on each call
  removes every file under `OUT` and `IN` whose mtime is older than `KEEP_S`. It keeps the files an unfinished job
  references (its input images, which the table knows, N5). It also removes the table entries whose files it removed
  (I7: SGLang keeps its own image copies under `OUT`).

**`hook.py`:** `main()`: return at once if `GPUBOX_SGLANG_CHILD` is set, else `raise SystemExit(adapter.main())`.
The adapter runs in the `launch_server` process, so no `exec` loses coverage data or buffered output. `load_plugins()`
catches `Exception` only (`srt/plugins/__init__.py:129-136`), so the `SystemExit` ends the process and the LLM
server never parses its flags. It is the `sglang.srt.plugins` entry point `gpubox`.

**The bundle** (`bundle.adapter_bundle() -> Bundle`, through `build_files`): `gpubox_sglang/__init__.py`,
`gpubox_sglang/adapter.py`, `gpubox_sglang/hook.py` (copies of the package's three files),
`gpubox_sglang-1.dist-info/METADATA` (`Metadata-Version: 2.1`, `Name: gpubox-sglang`, `Version: 1`) and
`gpubox_sglang-1.dist-info/entry_points.txt` (`[sglang.srt.plugins]` / `gpubox = gpubox_sglang.hook:main`). It uses
fixed mtimes and order, so the same gpubox gives the same sha256 (it is in the consent hash as any bundle).

**The log lines** (M6): `logs.ENGINE_FATAL["sglang"] = (re.compile(r"gpubox-sglang: sglang serve exited"),)`.
`START_LINES` gains `"gpubox-sglang: starting sglang serve"`.

**Steps:**
1. `adapter.py`'s pure functions first (`request`, `placeholders`, `status_of`, `parts`, `argv`, `model_link`,
   `Jobs`), then the SGLang calls (one function each), `serve` and `main`.
2. `hook.py`.
3. `adapter_bundle()`.
4. The log lines.
5. Unit tests.
6. The local process tests.
7. The container tests, then the CPU generation gate (R10).
8. Coverage inside the container (I11): `tests/engines_local.py` gets a helper that runs once per session. It
   installs the dev group's own `coverage` version for the DLC's Python into `build/t1-sglang/site` (`uv pip install --target ...
   --python-version 3.12 --python-platform x86_64-manylinux_2_28 --only-binary :all: coverage==<the locked
   version>`; the dev venv's own wheel is for its Python, not 3.12) and writes `build/t1-sglang/site/sitecustomize.py`
   (`import coverage; coverage.process_startup()`) and an rc file (`[run] source = /opt/ml/model/gpubox_sglang,
   data_file = /cov/out/containers-sglang.coverage, branch = true, parallel = true, sigterm = true`; `branch` as
   gpubox's own `[tool.coverage.run]`, `pyproject.toml:152`, else combining fails, N1). Each container test runs the
   DLC as root, as SageMaker does (its SGLang state is under `/root`, N2), with `-v build/t1-sglang:/cov`,
   `PYTHONPATH=/opt/ml/model:/cov/site` and `COVERAGE_PROCESS_START=/cov/coveragerc`. The session's teardown first
   gives the data files to this user (`docker run --rm --network none -v build/t1-sglang:/cov --entrypoint chown
   <image> -R <uid>:<gid> /cov/out`, N2), then combines `/cov/out` into
   `build/containers-sglang.coverage` (`COV_SGLANG_T1`), which `coverage-finish` joins with `$(wildcard ...)` like the
   other suites. `pyproject.toml` maps the paths: `[tool.coverage.paths] sglang_adapter =
   ["src/gpubox/sglang_adapter/", "/opt/ml/model/gpubox_sglang/"]`. If coverage can't start in the DLC's Python,
   stop and report (ruling I11).

**Tests, unit (`tests/unit/test_sglang_adapter.py`):**
- `test_submit_builds_sglangs_body_from_the_allowlist`: `{"op": "submit", "prompt": "a cat", "size": "1280x704",
  "num_frames": 25, "num_inference_steps": 8, "seed": 7}` gives exactly those five fields; adding `"output_path":
  "/etc"` is a 400 naming `output_path`; `"n": 2` a 400; `"seed": true` a 400; `"size": "99999x2"` a 400.
- `test_images_become_the_adapters_own_files`: the catalog's `image.png` as base64 gives `input_reference` under
  the upload dir, a PNG Pillow opens. A GIF, non-base64 text and a 5000 x 10 PNG are 400s. Five images a 400.
- `test_extra_takes_placeholders_and_refuses_paths_and_urls`: `{"task": "fl2va", "conditions": [{"type": "image",
  "uri": "gpubox:image:0", "role": "keyframe", "frame_index": 0}], "target": {"duration_seconds": 14.4}}` passes with
  the uri replaced by image 0's path. `"/etc/passwd"`, `"./x"`, `"etc/hosts"`, `"a/../b"`, `"file:x"`,
  `"https://x"`, `"s3://b/k"`, and `"gpubox:image:3"` with one image are 400s naming their JSON path
  (`extra.conditions[0].uri`). `{"num_outputs_per_prompt": 4}`, `{"output_format": "jpeg"}` and `{"output_path":
  "x"}` nested at depth 3 are 400s; depth 17 is a 400; `extra` with `"prompt"` is a 400 (a generic key). A body
  nested 100000 deep is a 400, not a crash.
- `test_image_jobs_ask_for_png` (I7): the image request body has `"output_format": "png"`, `"response_format":
  "b64_json"`, `"n": 1`.
- `test_status_maps_sglangs_job`: `{"status": "queued"}` → running. `{"status": "completed", "file_path": f}` with f
  of `PART + 1` bytes → done, parts 2, bytes PART + 1. `{"status": "failed", "error": {"message": "x" * 5000}}` →
  failed with a 2000-character error. An `id` of `"../health"` is a 400.
- `test_fetch_rebuilds_the_file`: the decoded parts of a 9 MiB file joined equal it. Part 3 is a 400. A running job's
  fetch is a 409. A job whose file path resolves outside `OUT` is a 400.
- `test_the_queue_caps_unfinished_jobs`: replicas 1: the third unfinished submit is a 429 `busy`. After one finishes,
  the next is accepted. Argv with `--dp-size 8` gives a cap of 16.
- `test_the_sweep_removes_every_old_file` (I7): files under `OUT` and `IN` (the table's and others) with mtimes older
  than `KEEP_S` go, newer ones stay. An old input image of an unfinished job stays (N5). `delete` removes at once.
- `test_argv_and_the_repo_named_link`: env `GPUBOX_SGLANG_ARGV='["--num-gpus","8"]'`, `GPUBOX_MODEL_ID=
  "Wan-AI/Wan2.2-TI2V-5B-Diffusers"`: argv is `["sglang", "serve", "--model-type", "diffusion", "--model-path",
  "/tmp/gpubox-model/Wan-AI/Wan2.2-TI2V-5B-Diffusers", "--backend", "sglang", "--strict-ports", "true", "--host",
  "127.0.0.1", "--port", "30010", "--output-path", OUT, "--input-save-path", IN, "--num-gpus", "8"]`. The link
  resolves to the weights dir. An argv that isn't a JSON array of strings refuses at start.
- `test_the_adapters_limits_match_the_catalog` (M11): `PART`, `WAIT_MAX_S`, `MAX_IMAGES` equal the route's `limits`.
- `test_the_adapter_parses_as_python_3_12`: `ast.parse(source, feature_version=(3, 12))` for the three files.
- `test_the_hook_returns_in_the_child`: with `GPUBOX_SGLANG_CHILD=1`, `hook.main()` returns None.
- `test_the_bundle_is_deterministic_and_registers_the_plugin`: two `adapter_bundle()` calls give one sha256. Its names
  are exactly the five. `entry_points.txt` is the two lines. `importlib.metadata.entry_points(group=
  "sglang.srt.plugins")` on a `sys.path` holding the extracted bundle (a tmp dir) finds `gpubox` →
  `gpubox_sglang.hook:main`.
- `test_the_start_watch_knows_the_adapters_lines` (M6): `fatal_line(["gpubox-sglang: sglang serve exited 1:
  torch.OutOfMemoryError: CUDA out of memory"], "sglang")` returns it; the start line is in `START_LINES`.

**Tests, local (`tests/integration/local/test_sglang_adapter_process.py`, on 127.0.0.1):**
- `test_the_adapter_exits_with_a_fatal_line_when_sglang_cannot_start`: `python -m gpubox.sglang_adapter.adapter` with
  `GPUBOX_SGLANG_BIND=127.0.0.1`, a free port (env `GPUBOX_SGLANG_PORT`, read only by `main()`: add it beside the
  bind override) and a `PATH` that has no `sglang`. The process exits 1 within 10 s. Its stderr has the start line
  and ends with a line starting `gpubox-sglang: sglang serve exited`. `logs.fatal_line` finds it.
- `test_the_adapter_refuses_bad_bodies_before_sglang`: `serve("127.0.0.1", <free port>)` in a thread, no SGLang
  process at all (so SGLang is loading). Then a 7 MiB body is 413, `not json` 400, `{"op": "x"}` 400, a submit with an
  `extra` path 400, a valid submit 503 `loading`, `GET /ping` and `POST /ping` 503, `GET /foo` 404.

**Tests, container (`tests/integration/containers/test_t1_sglang.py`, marked `container` and `network`):** the pinned
DLC by digest from the public mirror (anonymous). The bundle extracted at `/opt/ml/model`. The Wan2.2 fixture's small
files only (configs, no weights) at `render.WEIGHTS_MOUNT`. The env that Task 4's `engine_render` gives for
`ml.p4d.24xlarge`. Until Task 4 lands, the test holds the same dict, and then the call replaces it. Plus step 8's
coverage settings. `docker run --network none <image> serve`, no published port. Probes by `docker exec <c> python3
-c '<urllib call to 127.0.0.1:8080>'`.
- `test_the_dlc_hands_over_to_the_adapter`: within 180 s the log has `gpubox-sglang: starting sglang serve` with
  `"--num-gpus", "8"` and `--model-path /tmp/gpubox-model/Wan-AI/Wan2.2-TI2V-5B-Diffusers`. `/ping` answers 503 while
  SGLang runs. The container exits non-zero within 600 s (no GPU, no weights). `logs.fatal_line(lines, "sglang")`
  returns the adapter's exit line. The log has no `launch_server` argument error (the LLM server never parsed its
  flags).
- `test_the_image_imports_what_the_adapter_and_sglang_need`: `docker run --network none --entrypoint python3
  <image> -c "import PIL, diffusers, sglang.multimodal_gen.registry"` exits 0 (AWS's `diffusers>=0.38.0` pin didn't
  break SGLang's import).
- `test_the_adapter_refuses_before_sglang_answers`: the local refusals again inside the DLC (its Python 3.12).

**Step 7, the CPU generation gate (R10):** stage `yujiepan/stable-diffusion-3-tiny-random` at
`abcdbb999b2d30c35d03efdce0be981e1efac0a4` (9.2 MB, SGLang's own CI fixture) at the weights mount, task
text-to-image, `GPUBOX_SGLANG_ARGV='["--num-gpus","1"]'`. Then see whether SGLang's CPU platform serves it in the DLC.
- If it does within 30 minutes of trying: `test_a_cpu_generation_runs_every_op`. That test submits, reads status with
  `wait` 30 until done, and fetches every part. The joined bytes start with the PNG signature and Pillow opens them.
  It then deletes the job, and a second status is `job-gone`. It runs the adapter's SGLang half under step 8's
  coverage.
- If it doesn't: no test, and the report records the first fatal line as a FINDING. If `sglang_adapter/adapter.py` is
  then below 95 % with unit, local and container data combined, Task 3 stops. The main session then takes it to the
  human (ruling I11). Nothing else may stand in for SGLang.

**Acceptance:** lint, unit and `make test-local` green. `make test-containers` green with the container cases.
`make coverage-offline` then `make coverage-finish` show `sglang_adapter/*.py`, `bundle.py` and `logs.py` ≥ 95 %
with the container data joined.

---

## Task 4: sizing, the layout, the env and the render

**Files:** `src/gpubox/contracts/sizing.py`, `src/gpubox/targets/sagemaker/target.py`,
`src/gpubox/targets/sagemaker/engine_env.py`, `src/gpubox/targets/sagemaker/render.py`,
`src/gpubox/targets/sagemaker/apply.py` (the adapter bundle's upload with the existing bundle upload, only if
`plan_deploy`'s `Prepared` doesn't already carry it), NEW `tests/unit/test_sglang_layout.py`, the render tests
(`tests/unit/test_render*.py`), and `tests/unit/test_instance_walk.py`.

**Interfaces:**
```python
# sizing.py
FSDP_SHARE = 0.5       # FSDP when the DiT is over this share of one GPU's memory (opinion)
RESIDENT_SHARE = 0.85  # what a replica's weights may take of each GPU; the rest is activations (opinion)
HOST_SHARE = 0.8       # what offloaded weights may take of the instance's memory (opinion)
HEAD_KEYS = ("num_attention_heads", "n_heads", "num_heads")
@dataclass(frozen=True)
class DiffusionSize:
    total: int          # the staged *.safetensors bytes, as stored
    dit: int            # the transformer* folders' bytes; total // 2 when none is staged (opinion)
    heads: int | None   # the first positive HEAD_KEYS value in transformer/config.json
def diffusion_size(staged: Sequence[tuple[str, int]], dit_config: dict) -> DiffusionSize: ...
def sp_split(heads: int | None, n: int) -> tuple[int, int] | None: ...
    # None when heads is unknown, n == 1 or heads % n == 0 (SGLang's own split is legal); else (u, n // u), u the
    # largest divisor of n that divides heads. shortcut: ring replaces SGLang's auto CFG parallel for CFG models whose
    # heads divide n / 2; upgrade: vendor each sampling class's CFG default (M1)
def per_gpu(size: DiffusionSize, n: int, fsdp: bool) -> float: ...  # (dit / n if fsdp else dit) + (total - dit) / n
# target.py
@dataclass(frozen=True)
class SglangLayout:
    gpus: int                       # a replica's GPUs
    replicas: int                   # --dp-size; gpus x replicas GPUs in use; 1 whenever fsdp (I5)
    split: tuple[int, int] | None   # (ulysses, ring) gpubox sets; None: SGLang's own (CFG parallel, then Ulysses)
    fsdp: bool
    fits: bool                      # the weights fit on the replica's GPUs (False: offload, warning sglang-offload)
    mode: str                       # --performance-mode
    why: str                        # the card's reason, one clause
def sglang_layout(instance: str, size: sizing.DiffusionSize, *, video: bool, goal: str,
                  gpus: int | str | None, raw_args: dict) -> SglangLayout: ...
    # raw_args: cfg.engine_args as the TOML gives them (bools and ints, not engine_args.check's strings, M9);
    # model-too-large when nothing holds it, gpus-dont-split for a user split that doesn't multiply to gpus
# engine_env.py
def sglang_env(sel: Selection, layout: SglangLayout, *, deployment: str, model: str, revision: str,
               args: dict[str, str]) -> dict[str, str]: ...
# target.engine_render gains: staged: Sequence[tuple[str, int]] = ()   (C1); EngineRender gains: sglang: SglangLayout | None = None
```

**The rule** (`sglang_layout`, I5, I9):
- `G` = the type's GPUs, `mem` = one GPU's `memory_gb x 1e9`, `host` = `memory_gib x 2**30`.
- `fsdp(n)` = `raw_args["use_fsdp_inference"]` when set, else `n > 1 and dit > FSDP_SHARE x mem`.
- `fits(n)` = `per_gpu(size, n, fsdp(n)) <= RESIDENT_SHARE x mem`.
- How plan picks `n` and `replicas`:
  - an int `gpus`: `n = gpus` (`too-many-gpus` above `G`, as today). `replicas = 1` if `fsdp(n)`, else `G // n`
  - `"all"`: `n = G`, `replicas = 1`
  - unset, video: `n = G`, `replicas = 1`
  - unset, image: the fewest of the powers of two up to `G` with `fits(n)` and not `fsdp(n)`, `replicas = G // n`.
    When every fitting `n` needs FSDP, `n = G` and `replicas = 1` (one FSDP replica over the node: SGLang's FSDP mesh
    spans the whole world, `server_args.py:969`, so FSDP never runs beside replicas).
- No fit at the chosen `n`: offload (`fits` False, the warning) if `total <= HOST_SHARE x host`, else `model-too-large`
  ("about {total} GB as stored. A replica of {n} GPUs holds {RESIDENT_SHARE x mem x n} GB and the host
  {HOST_SHARE x host} GB"). The offload check reads the instance's memory, while the IC reserves only its share
  (`render.gpu_ic`). The reservation is a scheduling minimum, not a limit (the trial's group offload used more), M16.
- `split` (M1): the user's `ulysses_degree` and `ring_degree` when either is set. One alone takes the other as
  `n // it` (`gpus-dont-split` when it doesn't divide `n`). Both must multiply to `n` (`gpus-dont-split` naming
  them). Else `sp_split(heads, n)`.
- `mode` = `raw_args["performance_mode"]`, else `"memory"` for goal `cost` and `"auto"` for every other goal (I9).
- `why`: video gives "video: each job over every GPU of its replica". Image gives "images: a replica on the fewest
  GPUs that hold it, replicas fill the instance". `split` adds "Ulysses {u} x ring {r}: the DiT's {heads} heads don't
  split {n} ways". FSDP adds "FSDP shards the {dit} GB DiT over the {n} GPUs, one replica".

**The env** (`sglang_env`, with every name in ENGINE_ENV_NAMES, which lint holds for engine families, I1):
- `GPUBOX_MODEL_ID`, `GPUBOX_REVISION`, `GPUBOX_WEIGHTS` (`render.WEIGHTS_MOUNT`), `GPUBOX_SGLANG_OUTPUT` (video for
  text-to-video and image-to-video, image for text-to-image)
- `GPUBOX_SGLANG_ARGV` (JSON): `--num-gpus {gpus x replicas}`, `--dp-size {replicas}` above 1, `--ulysses-degree u
  --ring-degree r` for a split, `--use-fsdp-inference true` when fsdp and the user didn't set it, `--performance-mode
  {mode}`, `--served-model-name {deployment}`, then each `[engine_args]` key as `--{key with -}` and its value
  (`true`/`false` for bools), the user's key replacing gpubox's
- `PYTHONPATH=/opt/ml/model`, `SGLANG_PLUGINS=gpubox`, `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and
  `OPT_OUT_TRACKING` (`engines.sglang().telemetry_opt_out`) set to `true`. `GPUBOX_SGLANG_BIND` and
  `GPUBOX_SGLANG_PORT` are never written.

**Steps:**
1. `sizing`: the three shares, `HEAD_KEYS`, `DiffusionSize`, `diffusion_size` (only `*.safetensors` among the staged
   files, where a folder is the path's first component), `sp_split` with its shortcut comment, and `per_gpu`.
2. `target.sglang_layout` and `SglangLayout`.
3. `engine_render`: the `staged` parameter (C1). The sglang branch: `size = sizing.diffusion_size(staged,
   files.dit_config)`, `layout = sglang_layout(..., raw_args=dict(cfg.engine_args))`, `env =
   engine_env.sglang_env(...)`, `ic = render.gpu_ic(instance, G)` (k = 1), `startup, target =
   render.ic_settings("sglang", "gpu", 0)` (the default target: at k = 1 and at most one copy it changes nothing, I3),
   `isolated = True`, `EngineRender.sglang = layout`. `plan_deploy`'s call (`target.py:2140`) passes
   `staged=p.selected`.
4. `fit_error` (C1, `target.py:562-585`): for sglang, skip `check_fit` and call `engine_render(p.sel, cfg, p.files,
   instance=t, weights_bytes=p.size, staged=p.selected, ...)`, as the vLLM branch calls it. The walk already skips
   its `model-too-large` and `gpus-dont-split`. rg every other `check_fit(` call (`target.py:575`, `:1016`) and
   confirm none runs for sglang.
5. `check_gpus` (`target.py:185`): sglang takes `gpus`. `plan_deploy`: refuse `[scale] max > 1` for sglang
   (`jobs-one-instance`: "a job's state lives in its copy, so an sglang deployment runs on one instance. Remove
   [scale] max").
6. The family tables (I3): `UPDATE_DOWN_MIN[("sglang", "gpu")] = 12` (vLLM's, unmeasured, and the T2's `start_s`
   replaces it) with the key in `UPDATE_DOWN_ESTIMATED`. `RANKLESS` gains "sglang", with a note beside `VLLM_NOTE`
   ("an sglang deployment's sizing is plan's own (gpubox plan). The recommender ranks non-generative tasks").
7. `plan_warnings`: `sglang-offload` when not `fits` ("the model (about {total} GB as stored) doesn't fit the
   instance's GPUs. SGLang streams it from host memory each step, which is much slower. Name a type with more GPU
   memory (instance_type) to keep it on the GPUs"). Then the selection's `sglang-settings-by-family`, and
   `instance-billed-whole` when `gpus x replicas < G` (today's warning).
8. `render` (I1): `ENGINE_FAMILIES = ("tei", "vllm", "sglang")`, so `Inputs.code` is false (the code-free weights
   prefix, `render.py:242`) and `lint` holds isolation and the env allowlist (`render.py:1392, 1405-1413`). In
   `_container`, a branch for `inp.engine.family == "sglang"` before the `ENGINE_FAMILIES` branch (`render.py:319`):
   `{"Image", "Environment": inp.env, "ModelDataSource": the adapter bundle (S3Object, Gzip, bundles/<sha>.tar.gz),
   "AdditionalModelDataSources": [the weights channel]}`, the image family's `[code]` shape (`render.py:333-339`).
   `plan_deploy` passes the adapter bundle as the deployment's bundle (`Prepared`). rg every `ENGINE_FAMILIES` use
   (`render.py:115, 242, 319, 420, 1392, 1405`, `target.py:1569`) and list in the report how each treats sglang.

**Tests (pure. The numbers come from the research, and `memory_gb` from `instances.json`: A100 42.94967296, L40S
47.999614976, L4 23.999807488):**
- `test_fit_error_sizes_sglang_by_its_own_layout` (C1): `fit_error` for the Wan2.2 fixture on ml.p4d.24xlarge is
  None (the generic check would refuse 34.18 GB x 1.5 against one A100). For Z-Image on `ml.g6e.xlarge` it is None.
  For `DIT56_COMBINED_144GB` on `ml.g6e.xlarge` it is `model-too-large`.
- `test_wan_5b_on_p4d_runs_one_replica_over_every_gpu`: video, unset: gpus 8, replicas 1, split None, fsdp False
  (19_999_234_632 ≤ 21_474_836_480), fits (per GPU 21_771_813_259 ≤ 36_507_222_016), mode "auto". Argv exactly
  `["--num-gpus", "8", "--performance-mode", "auto", "--served-model-name", DEP]`.
- `test_sp_split`: (12, 8) → (4, 2). (30, 8) → (2, 4). (30, 4) → (2, 2). (7, 8) → (1, 8). (24, 8), (56, 8),
  (None, 8), (12, 1) → None.
- `test_twelve_heads_get_ulysses_four_ring_two`: the Wan2.1 fixture's config (12 heads) and Wan2.2's sizes on p4d:
  split (4, 2). Argv has `--ulysses-degree 4 --ring-degree 2`. The why names 12 heads.
- `test_z_image_on_p4d_fills_the_node_with_replicas`: image, unset: gpus 1, replicas 8, per GPU 32_832_339_790,
  fits. Argv `["--num-gpus", "8", "--dp-size", "8", ...]`.
- `test_fsdp_runs_one_replica` (I5): Z-Image with `gpus = 8`: split (2, 4), fsdp True (24_619_690_888 >
  21_474_836_480), per GPU 4_104_042_473.75, replicas 1, argv `--num-gpus 8`, no `--dp-size`, `--use-fsdp-inference
  true`. A hand-built image shape whose DiT is 30 GB (fits only from n = 2 with FSDP) on p4d, unset: n 8, replicas
  1. The same shape with `gpus = 2`: replicas 1 and the warning `instance-billed-whole`.
- `test_the_combined_shape_shards_its_dit_on_p4d`: `DIT56_COMBINED_144GB`: dit 72_008_188_218, fsdp True, per GPU
  18_002_047_054.5, split None. With `[engine_args] model_variant = "fl2va"` the argv ends `--model-variant fl2va`.
- `test_offload_when_only_host_memory_holds_it`: the same shape on `ml.g6e.8xlarge` (one L40S, 256 GiB): not fits
  (144_016_376_436 > 40_799_672_729.6), offload (≤ 219_902_325_555.2), mode "auto", warning `sglang-offload`.
- `test_nothing_holds_it_is_model_too_large`: the same shape on `ml.g6e.xlarge` (32 GiB host). And Z-Image on
  `ml.g6.xlarge` (32_832_339_790 > 20_399_836_364.8 GPU, > 13_743_895_347.2 host).
- `test_the_walk_picks_the_cheapest_type_that_holds_it`: Z-Image with no `instance_type` skips `ml.g6.xlarge` and
  picks a one-L40S type (`ml.g6e.xlarge` unless a cheaper catalog row holds it: the test reads the catalog).
- `test_gpus_sets_a_replicas_gpus`: Wan2.2 video on p4d: `gpus = 4` → replicas 2, argv `--num-gpus 8 --dp-size 2`.
  `gpus = 3` → replicas 2, `--num-gpus 6`, warning `instance-billed-whole`. `gpus = "all"` for Z-Image → 1 x 8.
  `gpus = 9` → `too-many-gpus`.
- `test_goal_picks_auto_except_cost` (I9): balanced, latency and throughput → "auto". cost → "memory". The offload
  layout at balanced → "auto". `[engine_args] performance_mode = "speed"` wins.
- `test_the_users_split_and_fsdp_win` (M1, M9): `ulysses_degree = 2`, `ring_degree = 4` → split (2, 4) on Wan2.2.
  `ulysses_degree = 2` alone → (2, 4). `ulysses_degree = 3` → `gpus-dont-split`. `ulysses_degree = 2, ring_degree =
  2` at 8 GPUs → `gpus-dont-split`; `use_fsdp_inference = false` (a TOML bool) on the combined shape → fsdp False
  (and so not fits on p4d: offload).
- `test_sglang_weights_take_the_code_free_prefix_and_the_engine_lint` (I1): `render.deploy_requests` for Wan2.2 on
  p4d: the weights URI is the code-free prefix (`-nocode`, as vLLM's). `ModelDataSource` is `bundles/<adapter
  sha>.tar.gz` (S3Object, Gzip), `AdditionalModelDataSources` the weights (S3Prefix, None), no `DataCacheConfig`,
  `EnableNetworkIsolation` true, the image the lock's uri, the AMI gpu-4-1. `render.lint` passes, and refuses the
  same requests with `EnableNetworkIsolation` false or an extra env name. The IC reserves 8 GPUs and
  `render.per_instance == 1`.
- `test_ray_deps_pythonpath_still_lints` (I2): a v 3 Ray one-prefix render with vendored deps
  (`PYTHONPATH=/opt/ml/model/deps`) passes `render.lint` unchanged.
- `test_sglang_plans_its_availability_and_update_lines` (I3): `availability` and `update_warning` for an sglang
  render on p4d don't raise and say about 12 min, estimated.
- `test_more_than_one_instance_is_refused`: `[scale] max = 2` → `jobs-one-instance`. The default and `max = 1` plan.
- `tests/unit/test_multi_gpu.py`, `test_instance_walk.py`: nothing moves for vLLM, TEI or Ray (run them, change none).

**Acceptance:** lint, unit and `make test-local` green. Task 3's container test now takes its env from
`engine_render` and passes. Coverage of `sizing.py`, `target.py`, `engine_env.py`, `render.py` ≥ 95 %.

---

## Task 5: the card, `gpubox invoke --job` and the docs

**Files:** `src/gpubox/targets/sagemaker/target.py` (`engine_doc`), `src/gpubox/consent.py` (`engine_lines`),
`src/gpubox/invoke/sagemaker.py`, `src/gpubox/cli.py`, NEW `skills/gpubox-deploy/references/diffusion.md`,
`skills/gpubox-deploy/SKILL.md`, `references/engines.md`, `own-images.md`, `calling.md`, and
`docs/specs/2026-10-11-gpubox-interfaces.md`. Tests: where `engine_lines` is tested
(`tests/unit/test_plan_engine_lines.py`), NEW `tests/unit/test_invoke_job.py`,
`tests/integration/local/test_cli_sagemaker.py`, `tests/unit/test_skill*.py` (the skill's link checks).

**Interfaces:**
```python
# engine_doc: doc["layout"] = {"copies": 1, "gpus": n, "replicas": r, "split": [u, r] | None, "fsdp": bool,
#   "fits": bool, "mode": str, "link": "nvlink" | "pcie", "gpu_gib": float, "why": str}; doc["jobs"] = {"max_instances": 1,
#   "part_bytes": 4194304, "queue": 2 * r, "keep_s": 3600}   (not hashed: the env and IC carry them)
# invoke/sagemaker.py
def run_job(send: Callable[[dict], dict], body: dict, out: Path, *, wait_s: int = 45, deadline_s: float = 4 * 3600,
            now: Callable[[], float] = time.monotonic) -> dict: ...
    # submit (or resume when body has "id" and no "prompt"), status with wait until done or failed, fetch every part
    # into out + ".part", check the bytes, rename to out, delete; returns {"id", "status", "bytes", "output",
    # "media_type", "job_s"}; a failed job raises the job's error (class "model", code "job-failed")
```
CLI: `gpubox invoke --job --output <file> [--force] (--data '<json>' | --file <body.json>) [--image <path>]...`:
`--job` needs `--output`. `--image` (repeatable, at most 4, JPEG or PNG by magic bytes) adds base64 entries to the
body's `images`. The images together are at most 4.4 MiB raw (base64 grows them by a third and the body stays under
SageMaker's 6 MB, M15). Each call goes through `invoke_with` (its errors: `zero-copies`, `waking`, ...). Ctrl-C prints
the job ID and the resume line (`--data '{"id": "<id>"}'`).

**Steps:**
1. `engine_doc` and `engine_lines` (I9: "fits on the GPUs", SGLang's own placement, the activation limit):
   - engine line as vLLM's: `engine:   sglang 0.5.22 on GPU (8 of the instance's 8 GPUs), network isolated; SGLang
     serves the repo's WanPipeline natively`.
   - `layout:   1 copy x 8 GPUs (NVLink): video: each job over every GPU of its replica; the weights fit on the GPUs
     (SGLang picks CFG parallel and Ulysses)`.
   - images: `layout:   1 copy x 8 GPUs (NVLink): 8 replicas x 1 GPU: images: a replica on the fewest GPUs that hold
     it, replicas fill the instance; the weights fit on the GPUs`.
   - a split adds `; Ulysses 4 x ring 2: the DiT's 12 heads don't split 8 ways`, and FSDP adds `; FSDP shards the 72.0 GB DiT
     over the 8 GPUs, one replica`; not `fits` says `; the weights don't fit on the GPUs: SGLang streams them from
     host memory (sglang-offload)`.
   - `placement:` for mode auto (N3: SGLang compares a GPU's least free memory in GiB, `platforms/cuda.py:705`, and
     keeps only the model's `keep_resident_components` above it, `auto_tune.py:240-300`): `SGLang's auto mode keeps
     the DiT on the GPUs only when each GPU has at least the model's own minimum free (by default 45 GiB for images,
     120 GiB for video; gpubox doesn't read the model's own); each GPU here has 40.0 GiB in all; else it streams the
     DiT from host memory each step (slower). Other components move in when needed. [engine_args] performance_mode =
     "speed" keeps everything on the GPUs (a large job may then run out of memory)`. The GiB figure is
     `doc["layout"]["gpu_gib"]`, the type's `memory_gb x 1e9 / 2**30` (A100 40.0, L40S 44.7). Mode memory:
     `SGLang's memory mode streams components from host memory (goal cost: slower, least GPU memory)`. A user's speed
     or manual: `[engine_args] performance_mode = "<m>" places the components`. Shortcut comment: the line states
     SGLang's default minimums, not the model's own. Upgrade: vendor each registered config's
     `keep_resident_min_available_gb`.
   - `jobs:     calls are jobs (gpubox invoke --job): submit answers at once, status and fetch read the result in 4
     MiB parts; one instance at most; at most 2 jobs waiting or running; gpubox sizes the weights, not a job's
     activations, so a long or high-resolution video can run out of GPU memory, which fails the job or restarts the
     copy; a job dies when its copy stops, restarts or scales in, or the warm window ends`.
   - every field escaped with `_s`.
2. `run_job` and the CLI flags.
3. Docs, in the same change:
   - `references/diffusion.md` (plain procedure, no jargon): which models (video and image generation from the
     Hub). Plan picks the engine and the split, and `gpus` changes a replica's GPUs. Name a multi-GPU type for faster
     jobs. Calling: `gpubox invoke --job --output clip.mp4 --data '{"prompt": "...", "num_frames": 25}'`, `--image
     photo.png` for image to video, the fields; model-specific fields go in `extra` with `gpubox:image:0` for an
     image. A job dies when the copy stops, scales in or the warm window ends. So keep `gpubox invoke --job`
     running (it keeps the copy busy), and keep the warm window longer than the job. One instance. The six `[engine_args]`
     keys. If outputs look wrong, set `model_id`.
   - `SKILL.md`: one line under the playbooks: `[video and image generation](references/diffusion.md)`.
   - `engines.md`: sglang in the engine list. `own-images.md:44-48`: the long-jobs procedure points to gpubox's
     adapter protocol as the one to copy. `calling.md`: `--job`.
   - interfaces doc: engine `sglang`, the three tasks, the protocol table (Spec 6), the refusals
     (`engine-not-for-model`, `sglang-quantized`, `sglang-needs-overlay`, `jobs-one-instance`) and warnings.

**Tests:**
- `engine_lines` on the Wan2.2 p4d doc gives the engine, layout, placement and jobs lines above exactly. The Z-Image
  doc gives its layout line. The 12-head and combined-shape docs give their clauses. The offload doc gives its
  clause. The cost-goal doc gives its placement line. An L40S doc's placement line says 44.7 GiB (N3). A doc with no
  `layout` key has no layout or placement line.
- `test_run_job_drives_the_ops` (pure, a scripted `send`): replies submit → `{"id": "v1", "status": "queued"}`,
  status → running, running, done (parts 3, bytes 9 MiB + 1), three fetches → the output file has the bytes, then
  delete. The sent bodies are exactly submit, status x3 with `wait` 45, fetch 0-2, delete.
- `test_run_job_resumes_from_an_id`: body `{"id": "v1"}` starts at status.
- `test_run_job_reports_a_failed_job`: status failed with `error` → `job-failed` carrying the message. No output
  file stays behind (`.part` removed).
- `test_run_job_refuses_short_parts`: joined bytes ≠ `bytes` → an error, no output file.
- `test_run_job_stops_at_its_deadline`: a `now` past `deadline_s` raises with the job ID in the message.
- local CLI: `--job` without `--output` is refused. `--image` on a text file, five `--image`s and two 2.5 MiB images
  (over 4.4 MiB together) are refused. An existing output without `--force` is refused (today's rule). All of this
  happens before any AWS call (offline tier).
- the skill tests: `diffusion.md` linked from `SKILL.md`. No model name in it (the guard).

**Acceptance:** lint, unit and `make test-local` green. `rg -n "vLLM-Omni decision" src skills` finds nothing.
Coverage of `consent.py`, `invoke/sagemaker.py`, `cli.py` ≥ 95 %.

---

## Task 6: the T2 on SageMaker (written by an implementer, run by the main session after the human approves the cost)

**Files:** NEW `tests/integration/aws/test_t2_sglang.py` (`aws`, `aws_gpu`, holding `aws_instances(2)` as
`test_t2_fill_node.py` does), `tests/integration/aws/conftest.py` (`LONG`), `tests/fixtures/models.json`
(`Wan-AI/Wan2.2-TI2V-5B-Diffusers` at `b8fff7315c768468a5333511427288870b2e9635`, task "text-to-video", use ["t2"],
and `Tongyi-MAI/Z-Image-Turbo` at `f332072aa78be7aecdf3ee76d5c247082da564a6`, task "text-to-image", use ["t2"]. Both
are Apache-2.0, not gated, read 2026-10-23), `docs/verification.md` (the T2 and its cost), and NEW evidence
`docs/spikes/te/sglang.json` (with `GPUBOX_SPIKE_RECORD=1`). After a pass, `instances.json` p4d `tested` gains
"sglang" (else `engine-not-run` warns forever, M16).

**Two legs, both required (ruling I12), in order:** the image leg runs only when the video leg passed in the same
run. The video leg sets a module flag at its end. So a failure costs one leg's worst case, not two.

**Leg 1, video: `test_sglang_video_jobs_on_every_gpu_then_down_leaves_nothing`.**
1. **Offline**, before any AWS call: plan's selection on the Hub's small files (engine sglang, pipeline
   `WanPipeline`). Then `fit_error` None on ml.p4d.24xlarge (C1), the layout (gpus 8, replicas 1, no split, no FSDP)
   and the argv.
2. **Read-only pre-checks:** `harness.REGION` is us-east-1. Service Quotas `L-09F79647` has 1 free (the T2 holds 2
   instance slots, so 2 when the plan's surge needs one). The standing check finds no endpoint of ours. Staging goes
   to a disk path (the TP T2's `scratch_refusal`).
3. **Plan** (the app: `gpubox init` with the fixture at its sha (no `app/`, I4), `instance_type =
   "ml.p4d.24xlarge"`, `wake` and `warm_window` as the TP T2's, `startup_timeout = "30m"`). Hard asserts, what gpubox
   controls:
   - the Model's image is the lock's uri, `InferenceAmiVersion` gpu-4-1, network isolated
   - `ModelDataSource` is the adapter bundle, the weights on the `weights` channel under the code-free prefix
   - env `GPUBOX_SGLANG_ARGV` == `["--num-gpus", "8", "--performance-mode", "auto", "--served-model-name", dep]`,
     `PYTHONPATH` `/opt/ml/model`, and `SGLANG_PLUGINS` `gpubox`
   - the IC reserves 8 GPUs, `render.per_instance == 1`, `MaxInstanceCount` ≤ 2
   - the card's `layout:`, `placement:` and `jobs:` lines start as Task 5's.
4. **Deploy**, approved through the harness, to serving (`wait_in_service`, IC `CurrentCopyCount == 1`). Record
   `start_s`. Then `gpubox invoke --data '{"op": "ping"}'`: `pipeline` is `WanPipeline` and `num_gpus` 8 (I8). From
   `gpubox logs` (filtered with rg) record SGLang's split line (`Automatically enabled CFG parallel` or
   `Automatically set ulysses_degree`), its placement lines (performance mode, offload or FSDP) and the first error
   line, if any.
5. **Jobs**, each through `gpubox invoke --job --output <scratch>/<name>`, timing each:
   - J1, text to video: `{"prompt": "A red fox runs through fresh snow at dawn", "size": "1280x704", "num_frames":
     25, "num_inference_steps": 8, "seed": 1}`: an MP4 (`ftyp` at byte 4, more than 10 kB)
   - J2, image to video: the same with `--image` the catalog's `image.png`: an MP4
   - J3, the model's full shape: `{"prompt": "...", "size": "1280x704", "num_frames": 121, "num_inference_steps": 50,
     "seed": 2}` (an empty request would give 96 frames, `fps 24 x seconds 4`, M14): an MP4. Record
     `inference_time_s` (the number to set beside the trial's)
   - J4, the queue: three submits at once (raw `gpubox invoke --data`), each `{"prompt": "...", "size": "1280x704",
     "num_frames": 9, "num_inference_steps": 4}` (M14): two accepted, the third 429 `busy`. Both finish
   - J5, through SageMaker: an `extra` with `"/etc/passwd"` is a 400 relayed by `gpubox invoke`. `status` of
     `"nope_0"` is a 404 `job-gone`
   - the outputs stay in scratch only long enough to check, then the test deletes them (no media in the repo).
6. **FINDINGs**, asserted empty after cleanup (`harness.finding`). They are a start that fails (apply's start watch,
   the adapter's fatal line), a job that fails, or an MP4 without `ftyp`. Also J3 slower than 1800 s, or
   `CurrentInstanceCount` other than 1.
7. **Down and verify:** `gpubox down`, the receipt and `harness.down_record`. DescribeEndpoint NotFound, no IC and no
   endpoint config. `gone_prefixes` shows the bundle's and weights' leases released as the receipt says. Then the
   standing check and the reaper. On any exception the harness's finally-down runs first.

**Leg 2, images: `test_sglang_image_replicas_fill_the_node_then_down_leaves_nothing`.** Z-Image-Turbo on
ml.p4d.24xlarge, layout A only (I12):
1. Offline: engine sglang, `ZImagePipeline`, gpus 1, replicas 8, argv `["--num-gpus", "8", "--dp-size", "8",
   "--performance-mode", "auto", "--served-model-name", dep]`.
2. Pre-checks, plan asserts, deploy and the ping (`pipeline` `ZImagePipeline`, `replicas` 8) as leg 1.
3. Jobs: one alone, timed. Then 8 submitted at once (the cap is 16), all done. Each output starts with the PNG
   signature (`\x89PNG\r\n\x1a\n`) and Pillow opens it (I7). Record the wall time of the 8 against the one alone
   (the replicas fill the node).
4. FINDINGs, down and verify as leg 1.

**Evidence** (`docs/spikes/te/sglang.json`, no account information): `{"at", "region", "instance_type", "sglang":
"0.5.22", "image_digest", "video": {"fixture": {"model", "sha"}, "start_s", "split_line", "placement_lines", "jobs":
[{"name", "params", "job_s", "inference_time_s", "bytes"}], "queue": {"accepted": 2, "busy": 1}}, "image":
{"fixture", "start_s", "one_s", "eight_s", "jobs"}, "cost": {"rate_usd_h": 25.2513, "endpoint_minutes", "usd"}}`.

**Cost** (ml.p4d.24xlarge $25.2513/h = $0.421/min, billed whole. Staging 34 GB and 33 GB through this machine comes
first and is unbilled, about 6-10 min each, then cached in `weights/`):

| step | minutes | $ |
|---|---|---|
| leg 1: launch, the DLC pull (15.8 GB, 2.4 min in the trial), the 34 GB weights, SGLang's load | about 16 | 6.7 |
| leg 1: jobs J1-J5 (J3, 121 frames at 50 steps, is the long one) | about 12 | 5.1 |
| leg 1: down | about 3 | 1.3 |
| leg 2: deploy 16, jobs 4, down 3 | about 23 | 9.7 |
| **the T2, typical** | **about 54** | **about 23** |
| a start that fails and is held until its IC leaves Creating (`render.ic_deadline`: 1800 + 1800 + 300 s), plus launch and down | about 73 for that leg | about 31 for that leg |
| **the T2, worst case:** leg 1 passes (31 min), then leg 2's start fails (73 min) | **about 104** | **about 44** |

Leg 1's start failing instead costs about $31 and skips leg 2. One p4d at a time, wall time about 1 h 15 min.

**Tests in `tests/unit/` for the T2's pure helpers:** the evidence shape's builder, and the `ftyp` and PNG checks.
Also the plan-assert helper on a plan built offline (as Task 4's render test builds one).

**Acceptance:**
- Offline: lint and unit green. `pytest --collect-only` collects both legs. `pytest
  tests/integration/aws/test_t2_sglang.py -k offline` runs both legs' step 1 (a network test, by path).
- The main session runs both legs in us-east-1 and checks that nothing is left: the receipts, a read-only
  DescribeEndpoint, the standing check and the reaper. Then `docs/progress.md`, `docs/verification.md`'s cost line,
  `instances.json`'s `tested` and the decision's result line land with the evidence.

---

## Risks and open questions (each with a recommended answer)

1. **The plugin hook can stop firing** if an AWS rebuild changes the DLC's entrypoint or SGLang moves
   `load_plugins()` after argument parsing. The copy would then start the LLM server and fail. **Recommend:** Task
   3's container test pins it per digest. `bump_engines.py`'s proposals rerun it before a digest moves. The adapter's
   missing start line plus the LLM server's argument error is a fatal start (the start watch stops it at once). The
   build-and-push path (H1's B) is the fallback, not built now.
2. **SGLang picks a model's settings by path name** (research §2). The repo-named link covers Hub repos SGLang
   registered. A fine-tune under another name gets a family's settings. **Recommend:** the
   `sglang-settings-by-family` warning, the `model_id` override and the T2's ping check. gpubox cannot detect a wrong
   family default within the right pipeline (resolution, flow shift). So the skill tells the agent to set
   `model_id` when outputs look wrong.
3. **Jobs are fragile by design:** they live in memory, in one copy. A crash, an OOM at a large video size (gpubox
   doesn't size activations), or an update loses them. So does a scale-in with no poller, or the warm window's end.
   One instance caps throughput. With inference components SageMaker doesn't replace an instance on a failing ping
   (research §4). So nothing heals a hung SGLang that never exits, until a stop or an update (M5). **Recommend:** the card and the
   skill say so. `gpubox invoke --job` keeps one status call in flight (the copy stays busy). The adapter exits when
   SGLang does. Stateful sessions come later for more instances.
4. **A100 is "enabled, not benchmarked"** in SGLang, and AWS pins `diffusers>=0.38.0` over SGLang's `0.37.0`.
   **Recommend:** Task 3's import test and the T2. If the T2 fails on A100 for a kernel reason, the finding decides
   between an H100 T2 (ml.p5, no quota checked) and refusing cc 8.0.
5. **SGLang's auto mode may offload the DiT on 40 GB A100s** (its minimum free is 60 GB for Wan configs,
   `configs/pipeline_configs/wan.py:109`). That makes the T2's video slower than resident weights would be.
   **Recommend:** keep SGLang's default (ruling I9). The card says so. The T2 records SGLang's placement lines, and
   `[engine_args] performance_mode = "speed"` stays the user's choice.
6. **Stored-byte sizing overestimates fp32 DiTs** (Wan2.2-TI2V-5B's 20 GB serves as 10 GB), so the cheapest-type pick
   can skip a type that would hold it. **Recommend:** accept in this slice (shortcut comment). Reading each
   component's safetensors header is a small follow-up when a user hits it.
7. **The adapter's SGLang half may not reach 95 % offline** if SGLang's CPU platform can't serve the tiny fixture
   (the DLC's torch is a CUDA build). **Recommend:** ruling I11: Task 3 stops and the main session asks the human. No
   stand-in, no pragma.
8. **The H3 trial itself isn't the T2** (licence "other", 144 GB staging, a long job). **Recommend:** after merge the
   human reruns their trial with `engine = "sglang"`, `gpus` unset, `[engine_args] model_variant = "fl2va"` and their
   `model_files`. gpubox plans FSDP over the 8 A100s (the combined-shape test). Their cost.

## Sources

- `docs/research/2026-10-23-sglang-diffusion.md` and its sources. Those are SGLang v0.5.22 at `baa9bef`, AWS DLC
  docs and repository, and Docker Hub and public ECR, read anonymously 2026-10-23. Also SageMaker docs, the Hub at
  the fixtures' shas, and the ml-review wiki.
- `.scratch/sdd/2026-10-23-sglang-diffusion/plan-review.md` (the review this revision answers) and SGLang
  v0.5.22's `runtime/utils/model_overlay.py`, `python/sglang/utils.py`, `runtime/server_args/{server_args,
  auto_tune}.py`, `runtime/entrypoints/openai/utils.py`, `cli/serve.py` (read for the rulings above).
- gpubox at main 481fe03: the files in the map.
- `docs/plans/2026-10-23-vllm-layout.md` (the structure this plan reuses).

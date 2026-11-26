# SGLang for diffusion models: research for a gpubox engine (2026-10-23)

**The ask (human, 2026-10-23, relayed):** an SGLang engine for diffusion models, the way vLLM serves LLMs. It must
do text to video, image to video and text to image. The ask follows their MiniMax-H3 trial. That trial served a
33 B audio and video DiT, task `custom`. It ran their own Ray app on diffusers' ModularPipeline, with group offload
onto one A100 of an ml.p4d.24xlarge, and 7 of 8 GPUs idle. In that trial a 5 s clip took 957 s, and a 14.4 s clip
from a photo took 7008 s, for about $49.

**Method.** The sources were the SGLang source at the v0.5.22 tag (a shallow sparse clone, commit `baa9bef`, tagged
2026-10-15), and its docs at that tag. They were also Context7 (`/sgl-project/sglang`, main), AWS's DLC docs and
repository, and anonymous registry reads. The registry reads used Docker Hub's tag API and public ECR's manifest
API, with no push and no login. The last sources were the Hugging Face Hub's model API, SageMaker's docs and the
ml-review wiki. No AWS call. This research read the human's own-image draft
(`<home>/gpubox-try/minimax-h3-sglang/`) as a reference only. Line numbers are the tag's.
**Revision 1** (after the plan review, same day, same sources) adds what is marked "revision 1". The additions are
overlays, the pinned server kind, FSDP with replicas, auto mode's placement rule, the image format, the video
defaults and SageMaker's ping rules. In revision 1, "resident" (gpubox's weights check) became "fits".

**Findings that change the lead's premises.**
1. **AWS already publishes SGLang 0.5.22 for SageMaker in its own ECR**, built on the same upstream image:
   `763104351884.dkr.ecr.<region>.amazonaws.com/sglang:0.5.22-gpu-py312-cu130-ubuntu24.04-sagemaker`
   ([AWS available images](https://aws.github.io/deep-learning-containers/reference/available_images/)). SageMaker
   can pull it as it pulls the vLLM DLC today. The image itself needs no build and no push.
2. **But neither image serves diffusion on SageMaker as shipped.** The DLC's entrypoint runs
   `python3 -m sglang.launch_server` (the LLM server), and the diffusion server has no `/ping` or `/invocations`
   (section 4). Something of gpubox's must run in front of `sglang serve`. Section 4 compares the two ways in: a
   **plugin hook through the code bundle (no build)**, or a **built image pushed to the user's ECR**.
3. **SGLang picks a model's settings by its path's name**, so a model mounted at `/opt/ml/model` can get a sibling
   model's settings (section 2).

---

## 1. What SGLang Diffusion is

- SGLang Diffusion is SGLang's built-in image and video engine. It ships in the same `sglang` package, behind
  `sglang generate` and `sglang serve`, with native pipelines, a diffusers backend fallback and an OpenAI-style HTTP
  server (`docs/docs/sglang-diffusion/index.mdx`). The wiki lists it as SGLang's diffusion path
  (wiki: ml-libraries/sglang §"2. Key Concepts / Model Support", §"6. Decision Table").
- **Native pipelines at v0.5.22:** 61 `pipeline_name` values under `multimodal_gen/runtime/pipelines/` (static grep
  of `pipeline_name = "..."`), among them `WanPipeline`, `WanImageToVideoPipeline`, `HunyuanVideoPipeline`,
  `LTX2Pipeline`, `FluxPipeline`, `Flux2Pipeline`, `QwenImagePipeline`, `ZImagePipeline`, `StableDiffusion3Pipeline`,
  `SanaPipeline`, `SanaVideoPipeline`, `MiniMaxH3Pipeline`, `MOVAPipeline` and a generic `DiffusersPipeline`. The
  cookbook has 26 model families (`docs/cookbook/diffusion/`).
- **Task types** (`configs/task_type.py`): T2V, I2V, TI2V (text and image to video), T2I, I2I, TI2I, V2V, F2V, I2M
  (mesh) and VLA_ACTION. A pipeline config declares one (Wan2.2-TI2V-5B: `ModelTaskType.TI2V`,
  `configs/pipeline_configs/wan.py:245-247`).
- **How a model runs** (wiki: ml-architectures/diffusion §"Latent Diffusion"): the text encoder or encoders run
  once. The DiT runs once per denoising step. It runs twice per step with classifier-free guidance (wiki:
  ml-architectures/diffusion §"Classifier-Free Guidance (CFG)"). The VAE decoder runs once, and a video VAE runs
  once per temporal chunk (`deployment_cookbook.mdx`, "Which components to stream"). The DiT is where time and
  parallelism go.
- **Wiki gap:** the wiki has no page on diffusion serving parallelism (sequence parallel, Ulysses, ring, CFG
  parallel). Everything on it below is from SGLang's own docs and source.

## 2. Detecting what SGLang serves, generically

**How SGLang resolves a model** (`multimodal_gen/registry.py`):
- **The pipeline class** (`get_model_info`, :564-700): SGLang looks for a known non-diffusers model first
  (`get_non_diffusers_pipeline_name`, :708-727). That check uses the table
  `KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS`, :175-194. It matches on the path's last component or on an HF
  cache fragment. Else SGLang looks up `model_index.json`'s `_class_name` in the registry of native pipelines. A
  class with no native pipeline uses the diffusers backend instead, under `--backend auto` (the default). A path
  with `-4bit`, `-awq` or `-gptq` in it does the same ("the native sglang-diffusion engine currently only supports
  BF16/FP16", :606-615).
- **The settings** (`_get_config_info`, :391-499): SGLang uses an explicit `--model-id` first, matched by short
  name. Else it uses an exact registered Hub path. Else it uses the longest registered short name contained in the
  path's last component. Else it uses an HF cache fragment (`models--org--repo`). Else **family detectors** run on
  the path and on `_class_name`. The first detector that matches wins ("More than one model name is matched, using
  the first matched").
- **The trap, measured on the fixture:** Wan2.2-TI2V-5B is registered by Hub path only (`wan.py:519-525`), while the
  generic `"wanpipeline" in hf_id` detector belongs to the Wan2.1 T2V 1.3B config (`wan.py:462-466`). When it is
  mounted at `/opt/ml/model` (short name `model`), the 5B model would get the 1.3B's settings (resolution, flow
  shift, sampling defaults). MiniMax-H3 is worse. Its `model_index.json` says `MiniMaxH3ModularPipeline`, which is
  not a native pipeline name. SGLang finds `MiniMaxH3Pipeline` only through the path pattern `minimaxai/minimax-h3`.
- **The generic fix:** give SGLang a model path whose last component is the Hub repo's name: a symlink
  `/tmp/gpubox-model/<org>/<name>` to the weights mount (gpubox already passes `GPUBOX_MODEL_ID`). Both the short-name
  rules and the pattern table then see what they would see for a Hub download. A fine-tune under another repo name
  still falls to the detectors. SGLang's own `--model-id` (the base model's short name) is the user's override. The
  server reports what it resolved in `GET /v1/models` (`pipeline_name`, `task_type`, `supported_task_types`,
  `api/openai_api.mdx`, "Discover the served model").
- **Overlays (revision 1):** a companion "overlay" repository completes six source repos at start
  (`runtime/utils/model_overlay.py:28-57`, `BUILTIN_MODEL_OVERLAY_REGISTRY`). H3's FastVideo and OpenVDN variants
  are among the six. SGLang downloads the overlay from the Hub. SGLang can read a local overlay instead. A local
  source dir matches by basename, :182-189. SGLang accepts a local overlay path, :459-466. The variable
  `SGLANG_DIFFUSION_MODEL_OVERLAY_REGISTRY` can replace the registry (`python/sglang/utils.py:34-46`). But an
  overlay's manifest may name a custom materializer, a `.py` that SGLang executes
  (`_run_overlay_custom_materializer`, :519-553). A network-isolated copy with code-free weights can serve neither
  way, so gpubox refuses these repos at plan (`sglang-needs-overlay`).
- **Pinning the server kind (revision 1):** `sglang serve`'s `--model-type` defaults to `auto`. Auto starts the LLM
  server instead when diffusion detection fails (`cli/serve.py:24-52, 158`). `--backend` also defaults to `auto`,
  which uses diffusers instead (`server_args.py:3224-3230`). gpubox passes
  `--model-type diffusion --backend sglang`, so a detection gap fails at start instead of running another server.

**What gpubox can read from the Hub without model-specific code** (the guard test stays green):
- `model_index.json` `_class_name` against the vendored list of SGLang's native pipeline names (the vLLM pattern:
  `engines/vllm.json` vendors vLLM's architectures and is VENDORED in the guard).
- The repo ID against SGLang's own non-diffusers pattern table, vendored the same way (engine data, not model code).
- The Hub's `pipeline_tag` for the task: `text-to-video`, `image-to-video`, `text-to-image`. MiniMax-H3 is tagged
  `image-text-to-video` (Hub API, read 2026-10-23).
- The DiT's head count from `transformer/config.json` (diffusers' layout): `num_attention_heads` (Wan, Flux, Qwen-Image,
  H3) or `n_heads` (Z-Image). Heads decide which sequence-parallel degrees are legal (section 3).
- The component sizes from the Hub's file list (bytes per top-level folder). The Hub's `safetensors.parameters`
  count is not the pipeline's count. It gave 4.9998 B F32 for Wan2.2-TI2V-5B (the transformer only) and 33.1 B BF16
  for H3. So per-dtype counts can't size a diffusers repo.
- "diffusers" is a library name in the guard's `MODEL_NAMES`: detection keys on `model_index.json`, never on
  `library_name`.

## 3. The serve flags, and how to size them

**The axes** (`docs/docs/sglang-diffusion/parallelism.mdx`):
- `num_gpus = cfg_parallel_degree × tp_size × sp_degree`, with `sp_degree = ulysses_degree × ring_degree`.
  `--dp-size N` adds N full replicas on `num_gpus / N` GPUs each. The replicas sit behind one HTTP server that
  round-robins generation requests (`scheduler_client.py:135-141`), so job state stays in one process. FSDP and
  `--dp-size` don't mix. SGLang enables its FSDP path only at `dp_size == 1` ("with data parallelism the FSDP mesh
  would span the replicas", `server_args.py:966-970`). So a layout with FSDP runs one replica (revision 1).
- **Constraints:** `heads % tp == 0` and `(heads / tp) % ulysses == 0`. Ring adds no head constraint. But ring needs
  a backend with ring rotation (`fa`, auto-selected) and a sequence that divides by `ulysses × ring`. The launcher
  checks `num_gpus` against the product and fails fast.
- **Measured guidance (SGLang's):** use CFG parallel first for CFG models (one combine per step, "the most reliable
  multi-GPU speedup observed so far"). For long video, use Ulysses up to the head limit, then ring. TP beyond 2
  rarely helps image DiTs. Keep Ulysses inside one NVLink node (`parallelism.mdx`, "Choosing a configuration",
  `deployment_cookbook.mdx`, "Interpreting The Levers"). The wiki's serving rule agrees for TP: all-reduce per layer
  needs NVLink (wiki: ml-training/inference-optimization §"7.3 Tensor / Pipeline / Expert Parallelism at Serving
  Time").

**What SGLang decides by itself with only `--num-gpus N`** (`server_args.py:1585-1720`, `_adjust_parallelism`):
- SGLang enables CFG parallel automatically (`performance_mode != "manual"`, no SP flags set, the model's default
  sampling uses CFG, the deployment config allows it).
- `sp_degree` takes the remaining GPUs. At sp 2 it becomes K/V-gather. Above that, `ulysses_degree = sp_degree`.
- So `--num-gpus 8` gives CFG 2 × Ulysses 4 on Wan, and Ulysses 8 on a CFG-distilled model such as H3. Either is
  legal whenever the heads divide by N (N/2 then divides them too). When they don't, the auto choice fails at start
  (Wan2.1-1.3B's 12 heads or Z-Image's 30 at N = 8). The caller must then split the degrees. Use the largest Ulysses
  degree that divides both N and the heads, and ring for the rest (12 heads: Ulysses 4 × ring 2. 30 heads: Ulysses
  2 × ring 4). Any SP flag disables auto CFG.

**Memory: FSDP, offload and the performance modes** (`deployment_cookbook.mdx`, CLI `api/cli.mdx`):
- Sequence parallel replicates the DiT on every GPU. `--use-fsdp-inference true` shards it and all-gathers each block
  during forward (wiki: ml-training/data-parallel §"3 · FSDP": each rank holds 1/N of the parameters and all-gathers
  before each layer). This is what puts H3's 66 GB DiT on 40 GB A100s, as the human's draft found. FSDP is useless on
  one GPU.
- `--performance-mode` (default `auto`, `auto_tune.py:99`): `auto` checks the least-free selected GPU, in GiB
  (`platforms/cuda.py:705`). It keeps the model's `keep_resident_components` (the DiT, for images) on the GPUs only
  when that GPU has the model's own minimum free (`keep_resident_min_available_gb`, `auto_tune.py:240-300`). Else it
  offloads them. The defaults are 45 GiB for image models and 120 GiB otherwise (`auto_tune.py:109-111, 150-156`).
  Configs set their own: Wan 60 (`configs/pipeline_configs/wan.py:109`), Z-Image 30, Qwen-Image and LTX-2 70, H3
  120, MOVA 130. So on a 40 GB A100, auto offloads the DiT of every video model listed, whatever its size. SGLang
  enables FSDP or CFG only on validated paths where FSDP can replace DiT offload (`auto_tune.py:904-922`). `speed`
  keeps everything on the GPUs and may OOM. `memory` offloads (`:159-206`). `manual` leaves every flag to the
  caller. Explicit flags win over the mode. gpubox keeps SGLang's `auto` and states this rule on the card
  (revision 1). `cost` maps to `memory`.
- Residency per component: `resident`, `component-offload`, `snapshot-offload`, `layerwise-offload`
  (`--component-residency`, or the older `--dit-cpu-offload`, `--text-encoder-cpu-offload`, `--vae-cpu-offload`,
  `--dit-layerwise-offload`). Layerwise offload streams the DiT's layers each step. It is what let the human's
  diffusers trial run on one GPU, and why that trial was slow. On fast cards the transfer often hides behind
  compute. But a 50-layer DiT at 1.4 GB a layer moves 66 GB a step ("When not to bother").
- `--encoder-parallel auto` (the default, `server_args.py:375`) TP-folds a text encoder wide enough to benefit across
  the replica's GPUs.
- **Activations are the unknown:** the cookbook says video DiT residency "remains model- and workload-specific
  because frame count and resolution change its peak memory substantially". gpubox can size weights, not a request's
  activations.

**A sizing rule gpubox can apply from Hub data (opinions marked):**
- Served bytes ≈ stored bytes per component (shortcut: an fp32-stored component, common for DiTs, counts double
  what SGLang serves in bf16. Reading each file's safetensors header would fix it).
- The DiT is the `transformer*` folders. With none staged (H3's combined partitions), it is half the staged bytes
  (opinion).
- Use FSDP when N > 1 and the DiT exceeds half of one GPU's memory. Opinion: the replicated DiT would leave too
  little for the encoders' share and the activations.
- The weights fit when `DiT/N (FSDP) or DiT, + the rest/N (encoder folding)` ≤ 0.85 × one GPU's memory (opinion).
  Else offload, when the whole model fits 80 % of host memory (warn: much slower). Else the model is too large.
  "Fits" is gpubox's check on the weights. Where each component then lives is SGLang's auto mode (above), so a model
  that fits may still have its DiT offloaded.
- Checked against the fixtures: Wan2.2-TI2V-5B on p4d (A100 42.95 GB): DiT 20.0 GB, no FSDP (≤ 21.5), 21.8 GB a GPU,
  fits. Z-Image-Turbo: 32.8 GB on one A100, fits. The H3 partition (144.0 GB): DiT 72 GB → FSDP, 18.0 GB a GPU over
  8, fits.

**Layout (what the human asked for, "7 of 8 GPUs sat idle"):**
- Video (long sequences, few long jobs): one replica over every GPU (the auto CFG/Ulysses split above), to cut the
  time of each job.
- Images (short sequences: a 1024² image is about 4K tokens): one replica on the fewest GPUs that fit. Then add
  `--dp-size` replicas to fill the node ("Z-Image: single-GPU no-offload was faster than FSDP/SP in the tested
  setting", `deployment_cookbook.mdx`, "Current Benchmark Takeaways").
- Both are SGLang's own measured guidance applied generically, not gpubox measurements. A100 is "enabled but not
  benchmarked" in SGLang (the human's draft README). The kernels are built for sm_80
  (`python/sglang/kernels/aot/CMakeLists.txt:199-200`), and FlashAttention supports sm80/86 (:381-409).

**Other flags gpubox needs to set:** `--output-path`, `--input-save-path`, `--served-model-name`, `--host
127.0.0.1`, `--port`, and (revision 1) `--model-type diffusion`, `--backend sglang` (section 2) and `--strict-ports
true` (fail rather than move to another port, `server_args.py:3054-3058`). Without `--output-path`, a video job
fails at the end: "Video output could not be published: no output_path is configured and cloud storage upload is
disabled", `video_api.py:409-414`. Its default is the relative `outputs/`,
`server_args.py:581`. The process runs with an empty working directory, since relative defaults resolve
against it. Model-specific switches stay the user's: `--model-variant` (H3's `fl2va` / `ref2va`), `--model-id`.
- **The video defaults:** an empty `/v1/videos` request gets `fps 24 × seconds 4 = 96` frames
  (`entrypoints/openai/utils.py:62-63`, `video_api.py:237-243`). It does not get the model's own shape
  (Wan2.2-TI2V-5B: 121 frames at 1280x704, 50 steps). So a test that wants the full shape sets the shape itself.

## 4. The API, and what sits in front of it on SageMaker

**SGLang's diffusion HTTP API** (`runtime/entrypoints/openai/`, `api/openai_api.mdx`):
- `POST /v1/videos` (`video_api.py:473`): JSON or multipart. Generic fields (`protocol.py:120-172`): `prompt`,
  `negative_prompt`, `size` ("1280x704") or `width`/`height`, `seconds`, `num_frames`, `fps`, `seed`,
  `num_inference_steps`, `guidance_scale`, `task_type`, `input_reference` (image), `n`. It returns at once with
  `{"id", "status": "queued", ...}` and runs the job in the background (`_start_video_job`). Model-specific fields
  (H3's `task`, `conditions[{type, uri, role, frame_index}]`, `target{short_edge, aspect_ratio, duration_seconds}`,
  `configs/sample/minimax_h3.py:56-70`) are forwarded only when the active model declares them.
- `GET /v1/videos/{id}` (:834): `status` is `queued`, then `completed` or `failed` (:327, :418, :448), with
  `file_path`, `error`, `inference_time_s`, `peak_memory_mb`. `GET /v1/videos/{id}/content` (:884) serves the MP4
  file. `DELETE /v1/videos/{id}` drops the entry (not the file).
- `POST /v1/images/generations` (`image_api.py:259`) is **synchronous**: it returns the image when it is done,
  `response_format` `b64_json` or `url`. `n` is capped at 10. Its format is JPEG unless the request names one
  (`choose_output_image_ext`, `entrypoints/openai/utils.py:221-229`). So a front end that promises PNG sends
  `output_format: "png"`. SGLang also writes its own copy of each image under `--output-path`.
- `GET /v1/models` reports the resolved pipeline and tasks. `GET /health` is 200 when ready (503 during server
  warmup). `GET /liveness` is 200 while the process is up (`http_server.py:180-186`).
- **Fields that are trust-boundary hazards if a front end forwards them:** `output_path` (a per-request output
  directory, :726-735). `input_reference` as a JSON string, which SGLang uses as a local path as is
  (`_resolve_image_path`, :225-233). `reference_url` and `video_url`, which SGLang fetches. `video_path`,
  `perf_dump_path`, `upscaling_model_path`, `frame_interpolation_model_path`, `diffusers_kwargs` and H3's condition
  `uri`s (local paths or URLs). The count fields `n` and `num_outputs_per_prompt` (a request's output count, a cost
  multiplier). The server also answers LoRA routes (`POST /v1/set_lora` loads any path or repo) and
  `POST /v1/images/edits`. A front end must build SGLang's request itself from an allowlist. It must never forward
  the caller's JSON.

**SageMaker's contract** (`skills/gpubox-deploy/references/own-images.md`, [inference
options](https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model-options.html)):
- The container listens on 8080, answers `GET /ping` and `POST /invocations`, starts as `docker run <image> serve`.
  The ping must answer within 2 s, and the doc names `POST /ping` too. With inference components SageMaker doesn't
  replace an instance whose ping fails. So after a copy is ready, only its process exiting heals it. `/opt/ml/model`
  is read-only to the container ([custom inference
  code](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html), revision 1).
- A real-time reply must come within 60 s (8 min streamed). Payloads go up to 25 MB by the current doc, and 6 MB by
  the FAQ. So gpubox keeps to 6 MB (`calling.md`).
- **The long-jobs procedure** (`own-images.md:44-48`): answer `/invocations` at once with a job ID. Run the job in
  the background. Answer a status call and a fetch call. With more than one copy, a status call may reach another
  copy (`gpus = "all"`, `max` 1, or state in S3). The job dies if the deployment stops or the warm window ends. The
  human's draft implements exactly that: ops `ping`, `submit`, `status`, `fetch`, and the MP4 in 4 MiB raw parts
  (base64 keeps a reply under 6 MB).
- **Asynchronous inference** (SageMaker's queued endpoints) would take 1 GB payloads. But processing is capped at
  one hour (same page). The result also goes to S3, which gpubox's runtime role can't write (decision R18). The
  7008 s H3 clip would not fit. Not an option.

**The images** (anonymous reads, 2026-10-23):

| | upstream | AWS DLC (Ubuntu, SageMaker) |
|---|---|---|
| reference | `lmsysorg/sglang:v0.5.22` | `763104351884.dkr.ecr.<region>.amazonaws.com/sglang:0.5.22-gpu-py312-cu130-ubuntu24.04-sagemaker` (public mirror `public.ecr.aws/deep-learning-containers/sglang`) |
| digest | index `sha256:e3a4f06001a29542fc4a8638536d9ffc5eb9c9942b08603c09b19a56eae4a1ae`, linux/amd64 `sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e` | `sha256:a06e65cab2acbc14fbede521a8b2939a3504849ae7fe2c6e6526810d6967daad` (a single amd64 manifest) |
| size (compressed) | 15.62 GB (amd64) | 15.77 GB, 84 layers |
| build | `docker/Dockerfile`, `BUILD_TYPE=all` (includes the `diffusion` extra, `pyproject.toml:113-134, 198-203`), ffmpeg | `FROM lmsysorg/sglang:v0.5.22` plus CVE pins (`diffusers>=0.38.0`, `starlette>=1.3.1`, ...), EFA, an apt upgrade and the SageMaker entrypoint ([Dockerfile](https://github.com/aws/deep-learning-containers/blob/main/docker/sglang/Dockerfile), [image config](https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/sglang/sagemaker-ubuntu.yml): `enable_soci: true`) |
| CUDA, driver | CUDA 13.0.3, cuDNN 9.14, NCCL 2.28.3, Python 3.12. `NVIDIA_REQUIRE_CUDA=cuda>=13.0`, so a 580 driver: SageMaker's `al2023-ami-sagemaker-inference-gpu-4-1` | the same (its env shows `SGLANG_BUILD_COMMIT=baa9bef...`, the tag's commit) |
| entrypoint | none (`CMD ["/bin/bash"]`) | `/usr/bin/serve` = `scripts/docker/sglang/sagemaker_entrypoint.sh`: `SM_SGLANG_*` env to flags, then `exec python3 -m sglang.launch_server` on 0.0.0.0:8080 |

- **Neither serves diffusion as shipped.** `python -m sglang.launch_server` is the LLM (srt) server. Only `sglang
  serve` dispatches to diffusion (`python/sglang/cli/serve.py:103-144`). The srt server has `/ping` and
  `/invocations` (chat completions, `srt/entrypoints/http_server.py:2123-2130`). The diffusion server has neither.
  SGLang's own `docker/sagemaker.Dockerfile` and `docker/serve` are the same LLM-only script.
- AWS's other SGLang images (`server-sagemaker-cuda-v1.x`, Amazon Linux) are built for sm_90, sm_100 and sm_103 only
  ([AWS SGLang overview](https://aws.github.io/deep-learning-containers/sglang/)): no A100. The Ubuntu one uses the
  upstream build, which has sm_80. The HF SGLang DLC is 0.5.8, too old.
- **What gpubox has today:** own images (`own-images.md`: a `gpubox/*` ECR repo in the account, pinned by digest,
  pulled by the runtime role's `PullOwnImages`) and pinned AWS DLCs (`engines.lock.json`). gpubox "never builds,
  pushes or deletes an image" (`own-images.md:4`). There is no build code. The Ray path already ships gpubox's own
  runtime package into a container (`app/gpubox_serve/`, `serve_runtime/__init__.py`). A v1/v2 Ray app's bundle is
  the primary data source at `/opt/ml/model`, with the weights on a second channel (`render.py:395-420`).

**Two ways to put gpubox's front end in front of `sglang serve`:**

| | A. Plugin hook, no build (recommended) | B. Build and push |
|---|---|---|
| how | Pin the AWS DLC by digest in `engines.lock.json`. Ship the front end as a small code bundle at `/opt/ml/model` (weights on their channel, as a Ray v2 app). Set `PYTHONPATH=/opt/ml/model`. Add a `*.dist-info/entry_points.txt` that registers the front end in SGLang's `sglang.srt.plugins` group. `launch_server`'s `__main__` calls `load_plugins()` before it parses any flag (`launch_server.py`, `srt/plugins/__init__.py:104-142`: entry points found on `sys.path`, `SGLANG_PLUGINS` restricts them by name). The plugin runs the front end in that process and ends it with `SystemExit`. `load_plugins()`'s `except Exception` (:129-136) lets `SystemExit` through, so the LLM server never parses its flags. The front end starts `sglang serve` on 127.0.0.1. | `FROM` the pinned digest, add the front end and an ENTRYPOINT, `docker build`, create `gpubox/sglang-diffusion` in the user's ECR, push, pin the pushed digest. |
| new infra | none: no ECR repo, no push rights, no bootstrap change | an ECR repository and push rights in the stack (a bootstrap bump), a builder (Docker) on the user's machine |
| first deploy | the DLC pull SageMaker already does (2.4 min in the trial) | about 31 GB through the user's machine (pull 15.8 GB, push 15.8 GB: ECR can't mount layers across accounts). 45-110 min at 20-50 Mbit/s up. Then the same SageMaker pull |
| updates | the DLC digest moves with `scripts/bump_engines.py`. The front end moves with gpubox | a rebuild and push per user per bump. The user must keep the pushed digest (`image-keep-digest`) |
| product decision | keeps "gpubox never builds, pushes or deletes an image" | reverses it |
| risk | relies on the DLC's entrypoint running `python3 -m sglang.launch_server` and on `load_plugins()` coming first. A container test pins both per digest | the user's machine and network. An image per user to keep |

Both run the same front end. A's hook is SGLang's documented extension point plus Python's standard discovery of
distributions on `sys.path`. The hook is unusual, because the plugin replaces its host process. So it gets its own
container test and a fatal log line when it does not run.

## 5. Limits

- **Concurrency:** one request at a time per replica. Dynamic batching is opt-in (`dynamic_batching.mdx`:
  "disabled by default with `--batching-max-size 1`"). With `--dp-size N`, N jobs run at once. No queue cap flag
  exists (none in `api/cli.mdx`). Queued jobs wait in memory, so a front end must cap them.
- **A restart loses every job:** the job table is an in-memory dict (`stores.py`, `VIDEO_STORE`), and outputs are
  files in the container. A crash, an OOM, a replaced copy or an update loses queued and running jobs.
- **Routing:** SageMaker sends each call to any copy of any instance. Job state lives in one process, so one copy
  per instance and one instance at most is the only safe shape today. SageMaker's stateful sessions route a
  session's calls "to the same ML instance" ([stateful
  sessions](https://docs.aws.amazon.com/sagemaker/latest/dg/stateful-sessions.html)). They are a later way to allow
  more instances (one copy each). They are unverified with inference components.
- **Scale to zero:** a job runs with no call in flight once `submit` returned. So gpubox's idle scale-in (target
  tracking on `ConcurrentRequestsPerCopy`) sees an idle copy, and it may take that copy mid-job. A caller that keeps
  one long-polled status call in flight keeps the metric above 0. The warm window ends the deployment a fixed time
  after it wakes, whatever the traffic (`own-images.md:47-48`). So the window must outlast the job.
- **Output size:** an MP4 of a few seconds at 720p is a few MB to tens of MB. Parts of 4 MiB raw (5.6 MB base64)
  keep each reply under 6 MB, as the human's draft does.
- **Disk:** outputs persist in `--output-path` until removed (SGLang's own image copies too). Uploads persist in
  `--input-save-path`. The front end must expire everything under both.
- **Activations aren't sized:** a long or high-resolution video can exhaust the GPU memory at a size the weights
  check passed (section 3). Then the job fails, or the copy restarts.

## 6. Fixtures

| use | model | licence | sha | size | why |
|---|---|---|---|---|---|
| T2, video (required) | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Apache-2.0, not gated | `b8fff7315c768468a5333511427288870b2e9635` | 34.18 GB (transformer 20.00, text_encoder 11.36, vae 2.82) | `WanPipeline`, TI2V: text to video and image to video on one deployment. 24 heads (Ulysses 8 legal), 30 layers. Registered by path only, so it tests the repo-named path. Its weights fit one A100 (SGLang's auto mode may still offload its DiT: Wan's minimum is 60 GB free) |
| T2, image (required leg, revision 1) | `Tongyi-MAI/Z-Image-Turbo` | Apache-2.0, not gated | `f332072aa78be7aecdf3ee76d5c247082da564a6` | 32.83 GB (transformer 24.62, text_encoder 8.04, vae 0.17) | `ZImagePipeline`, text to image, 8 steps. 30 heads (`n_heads`): at 8 GPUs a Ulysses 2 × ring 4 split and FSDP (24.6 GB > 21.5). One GPU per replica by default, so 8 replicas (with `gpus = 8`, FSDP and so one replica) |
| unit only | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Apache-2.0 | `0fad780a534b6463e45facd96134c9f345acfa5b` (read 2026-10-23) | 28.94 GB | 12 heads: Ulysses 4 × ring 2 at 8 GPUs. Its `model_index.json` and `transformer/config.json` only |
| T1, CPU (if SGLang's CPU platform serves it) | `yujiepan/stable-diffusion-3-tiny-random` | none on its card | `abcdbb999b2d30c35d03efdce0be981e1efac0a4` | 9.2 MB | SGLang's own CI uses it at this sha (`test/single_test_file/test_encoder_fold_srt_2_gpu.py:22-23`). Downloaded at test time, never committed |

- The human's MiniMax-H3 (licence "other", 498 GB, the FL2VA partition 144.0 GB) is not a fixture. The guard and the
  licence ruling keep its files out of the repo. A hand-built shape (one 144 GB folder, 56 heads) covers its sizing.
- One p4d, two legs (video, then images). p4d is the only multi-GPU NVLink type in the test account's caps.
  ml.g6e.xlarge, the cheaper type for one image replica, isn't among the account's allowed types.

## 7. Not now: vLLM-Omni

vLLM-Omni serves the same models. AWS publishes `vllm:omni-sagemaker-cuda-v1.8` (vLLM-Omni 0.29.0rc1), and HF
publishes `huggingface-vllm-omni:0.20.0` (AWS available images). But per the lead, the published images predate the
code these models need. So gpubox can't pin it today. Noted, not planned.

## Sources

- **SGLang v0.5.22** (https://github.com/sgl-project/sglang/tree/v0.5.22, commit
  `baa9befa381511cd4d56f83980951e5a45fffc6d`): `python/sglang/multimodal_gen/registry.py`,
  `.../runtime/server_args/server_args.py`, `.../runtime/entrypoints/openai/{video_api,image_api,protocol,stores}.py`,
  `.../runtime/entrypoints/http_server.py`, `.../runtime/scheduler_client.py`, `.../configs/task_type.py`,
  `.../configs/pipeline_configs/wan.py`, `.../configs/sample/{wan,minimax_h3}.py`,
  `.../runtime/pipelines_core/stages/model_specific_stages/minimax_h3/video_adapter.py`,
  `python/sglang/{launch_server.py,cli/serve.py,srt/plugins/__init__.py,srt/entrypoints/http_server.py}`,
  `python/pyproject.toml`, `python/sglang/kernels/aot/CMakeLists.txt` and
  `docker/{Dockerfile,sagemaker.Dockerfile,serve}`. Revision 1 also used
  `.../runtime/utils/model_overlay.py`, `python/sglang/utils.py`, `.../runtime/server_args/auto_tune.py`,
  `.../runtime/entrypoints/openai/utils.py`, `.../configs/pipeline_configs/*.py` (`keep_resident_min_available_gb`).
- **SGLang docs at the tag:** `docs/docs/sglang-diffusion/{index,compatibility_matrix,deployment_cookbook,parallelism,
  dynamic_batching}.mdx`, `.../api/{openai_api,cli}.mdx`, `docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx`. Context7
  `/sgl-project/sglang` (main) agrees on the video and image routes.
- **Docker Hub:** https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/v0.5.22 (read 2026-10-23, updated
  2026-10-16).
- **AWS DLC:** https://aws.github.io/deep-learning-containers/reference/available_images/,
  https://aws.github.io/deep-learning-containers/sglang/, .../sglang/deployment/sagemaker/, .../sglang/configuration/.
  Also https://github.com/aws/deep-learning-containers (`docker/sglang/Dockerfile`,
  `scripts/docker/sglang/sagemaker_entrypoint.sh`, `.github/config/image/sglang/sagemaker-ubuntu.yml`,
  `docs/src/data/sglang/0.5.22-gpu-sagemaker.yml`). Also the public ECR manifest of
  `deep-learning-containers/sglang:0.5.22-gpu-py312-cu130-ubuntu24.04-sagemaker`, read anonymously 2026-10-23.
- **SageMaker:** https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model-options.html,
  https://docs.aws.amazon.com/sagemaker/latest/dg/stateful-sessions.html,
  https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html (via the plan review).
- **Hugging Face Hub API**, read 2026-10-23: the four fixtures and MiniMaxAI/MiniMax-H3 at the shas above
  (file sizes, `model_index.json`, `transformer/config.json`, card licence, gating).
- **Wiki (ml-review):** ml-architectures/diffusion §"Classifier-Free Guidance (CFG)", §"Latent Diffusion".
  ml-training/data-parallel §"3 · FSDP". ml-training/inference-optimization §"3. Hardware", §"7.3".
  ml-libraries/sglang §"2. Key Concepts", §"6. Decision Table". Gap: diffusion serving parallelism.
- **gpubox at main 481fe03:** `skills/gpubox-deploy/references/own-images.md`, `src/gpubox/engines.lock.json`,
  `src/gpubox/targets/sagemaker/{render,target,engine_env,images,logs}.py`, `src/gpubox/serve_runtime/__init__.py`.

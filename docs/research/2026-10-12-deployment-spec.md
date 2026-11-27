# gpubox deployment spec: `gpubox.toml` v2 (2026-10-12)

Status: the human adopted v2 on 2026-10-12 (see [product-decisions](../product-decisions.md)). Spikes A–D passed the same day, and section 9.1 has three corrections from them. Since then the task-endpoints plan built the `vllm` and `tei` rows of 3.1, the engine containers' env rules (2.3) and the isolation that 9.1 asks for. The rest isn't built yet.

**Inputs:**
- three research lenses. Lens 1 is hosted surfaces (HF Spaces, HF Inference Endpoints, SageMaker, Bedrock, Replicate, Modal). Lens 2 is open-source packaging (Truss, Cog, BentoML, Ray, KServe, dstack, SkyPilot). Lens 3 is SageMaker mechanics. A verifier checked each lens adversarially. This doc uses the corrected claims and drops the refuted one.
- the current code on branch `m1a-part-b` and the specs.

**Binding human direction (2026-10-12):**
- "remember the idea is to host any model, and the UI is to allow us to build a simple script to invoke them. Invocation can be done with sagemaker or boto or bedrock itself, so don't build anything that is too specific. For testing, it is ok"
- "It would be really similar to huggingface spaces, inference endpoint, sagemaker, etc. the idea is to make it simple, allow user to specify container, dependencies etc"

**Conventions:**
- `[key]` points to section 11.
- (inferred) marks my reasoning from sources. (unverified) marks a claim nobody checked. (opinion) marks a design choice.
- Local evidence is cited by path.

## 1. Summary

**What every hosted surface reduces to.** HF Spaces, HF Inference Endpoints, SageMaker, Replicate and Modal all use the same six parts [hf-cfg][hf-api][sm-cd][cog][modal-img]. The parts are weights, a runtime (an engine or your own image), code with its Python deps, hardware, scaling, and plain env. Everything else is an escape hatch, and each product picks different ones. gpubox v1 already has weights (`model`, `revision`), hardware (`instance_type`) and scaling (`idle`). It lacks the runtime choice, code entry, deps and env (`src/gpubox/config.py`, `APP_KEYS`).

**The proposal (opinion).** `gpubox.toml` v2 adds a small set of keys:
- `engine` *or* `image`: an AWS DLC family by short name, or your own ECR image. Plan pins either one to a digest.
- `model_files`: optional globs that pick which Hub files are staged, for formats gpubox's default selection skips (GGUF, ONNX and others).
- `[code]`: a directory, a Ray Serve entrypoint and a requirements file. All three have defaults, so the table is optional.
- `[env]`: plain, non-secret strings.
- `network`: `open` or `isolated`.
- `startup_timeout`.
- `[invoke]`: defaults for the generic invoke page and the script panel: body, content type, accept and the raw SageMaker `CustomAttributes` string.

`template` stops being a runtime input. It becomes a record of the preset `init` used.

**The three ways to start.** Each starts with one command, so no one writes `gpubox.toml` from scratch. Later edits are optional, such as `instance_type` for a GPU (critic pass, section 12):

| Start | Command | What gpubox writes | Runtime |
|---|---|---|---|
| A Hub model ID | `gpubox init <model-id>` (or `deploy <model-id>`) | For every model, the start-2 skeleton with `model` already set, generic `[invoke]` defaults and an example request, and one line saying "edit `app/deployment.py` and `app/code/requirements.txt` to load and call `<model>`". No model has a preset (human, 2026-10-13). gpubox records the task kind (`pipeline_tag`) as `task`, a hint. Until 2026-10-13 this row read "an editable app from a preset ... with no preset (today, anything but GLiNER2), the skeleton" | `engine = "ray"`, CPU or CUDA by instance type. TEI and vLLM presets, keyed on generic task metadata, wait for the template-breadth gate |
| Your own code and deps | `gpubox init --blank`, or set `[code].dir` to your repo | A Ray Serve skeleton with gpubox's honest-loading pattern and an empty `requirements.txt` | `engine = "ray"`, CPU or CUDA by instance type |
| Your own container | `gpubox init --image <ecr-uri> [--model <id>]` (or `deploy --image <ecr-uri>`) | A v2 `gpubox.toml` with `deployment`, `app`, `image` and, when given, `model`. No `app/` | Your image, which must meet SageMaker's container contract (section 3.3) |

The `deployment` ID has 6 random hex digits chosen at `init` (interfaces 5.7), so no start mode may ask the user to write the file by hand.

**Rules that keep the gpubox contract:**
- **Deps.** They're resolved and vendored on the user's machine at `plan`, shipped as a content-addressed artifact, and never fetched from PyPI at wake. This keeps network isolation possible (section 4).
- **No image builds in M1b.** System packages mean "bring an image". An opt-in, in-account CodeBuild path is proposed for v1.1, not now (section 3.8).
- **No secrets inside containers in v2.** `[env]` is plain and visible to anyone who can describe the Model [sm-cd].
- **Invocation stays generic:** bytes, a content type and an optional, opaque `CustomAttributes` string. gpubox's own Ray apps read `route=` from it, which is a convention and not a platform feature. Snippets are generated per target kind: SageMaker runtime, Bedrock or Bedrock imported model (section 6).
- **Consent covers every new field.** Plan shows each one, the plan hash covers each one, and the receipt records what ran (section 7).

**Proposed changes to decided items** (the critic pass found three, not one):
1. **Where deps are vendored.** The human decided "vendor Ray dependencies in v1" through the Processing stager [pd]. This doc proposes building the vendored layer on the user's machine instead (`pip`/`uv` with `--platform`/`--python-platform` [pip-install][uv-lambda]). That needs no billed AWS job and no processing quota. The design spec already lists an M1a doc item for this (spec 13). It reads "how hash-locked requirements are compiled on the user's machine (the tool and the per-image constraint files)". The goal, no pip from PyPI at wake, stays the same. Question 2 asks the human.
2. **What `gpubox-runtime` may pull.** Spec 7 and the 2026-10-11 hosting decision say "AWS Deep Learning Containers only" and "image pulls from the DLC registries" [pd]. The 2026-10-12 decision ("an AWS DLC engine or their own image") already opens this. The `PullOwnImages` grant (3.6) is the change to the runtime role. Question 4 asks when.
3. **A third bootstrap role, later.** Bedrock Custom Model Import needs a service role that bedrock.amazonaws.com assumes to read the weights (`CreateModelImportJob` requires `roleArn` [cmi-api][br-role]). The "one stack, two roles" decision [pd] doesn't cover it. This lands only with CMI (v1.1, or with LLM fine-tuning), and question 9 asks about it.

## 2. What the user writes

### 2.1 The schema

```toml
v = 2                                  # required; v1 files still load (2.7)
deployment = "my-app-3fa9c2"           # set by init; never edit
app = "my-app"                         # the gpubox:app tag value
target = "sagemaker"                   # default; sagemaker | eks | bedrock | bedrock-import | together | fireworks | groq
region = "us-east-1"                   # default: ~/.gpubox/config.toml [aws] region
# template = "<preset>"               # optional provenance: a preset an older init used; plan ignores it
task = "text-generation"               # optional: the Hub's pipeline_tag init found; a hint, never a code path

model = "org/model"                    # optional Hugging Face repo ID; "" or absent = no weights
revision = "<40-hex sha>"              # init writes the commit sha it read (2026-10-13); "main" still pins in plan
# model_files = ["*Q4_K_M.gguf"]       # optional globs; replace gpubox's default file selection (2.2)

engine = "ray"                         # exactly one of engine or image
# image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server:v3"
# gpu_ami = "al2-ami-sagemaker-inference-gpu-3-1"   # image only, when plan can't choose one

instance_type = "ml.c6i.xlarge"        # allowlisted; default: first type with quota for the runtime
idle = "on"                            # on: scale to zero; off: keep one copy warm
startup_timeout = "30m"                # weights download plus first healthy /ping; 1m to 60m
network = "open"                       # open | isolated
# later: max_instances = 1             # M2 (2.2)

[code]                                 # optional table; these are the defaults (engine = "ray" only)
dir = "app"                            # bundled as content-addressed tar.gz to /opt/ml/model; must exist
entrypoint = "deployment:app"          # Ray Serve import path; not used when <dir>/config.yaml exists (2.3)
requirements = "requirements.txt"      # beside gpubox.toml, else <dir>/requirements.txt; vendored into gpubox.lock
# system_packages = []                 # reserved for builds (v1.1); refused today

[env]                                  # plain, non-secret strings, shown at consent
LOG_LEVEL = "info"

[invoke]                               # defaults for gpubox invoke, the UI request editor and snippets
content_type = "application/json"
accept = "application/json"
custom_attributes = "route=/predict"   # raw InvokeEndpoint CustomAttributes (opaque, <= 1024 chars)
example = "examples/request.json"      # default request body (any bytes)
# later: stream = false                # InvokeEndpointWithResponseStream (M2)

[eks]                                  # target = "eks" only; unchanged from v1 (M4 gate)
context = "my-cluster"
namespace = "ml-apps"

[bedrock]                              # target = "bedrock" only (a provider target: nothing is deployed)
# model_id = "<bedrock model id>"      # overrides the HF-ID-to-Bedrock map (targets/provider/models.json)
```

TOML needs every top-level key before the first table. The loader keeps today's unknown-key rejection, so the file still can't carry consent, credentials or keys (`src/gpubox/config.py`). Every path is relative to the directory that holds `gpubox.toml`.

### 2.2 Field reference

"Refused" means plan stops with a fix hint. EKS columns describe M4, which is gated on two design-partner asks [pd].

| Field | Type | Default | SageMaker | EKS (M4) | Bedrock | Lands |
|---|---|---|---|---|---|---|
| `v` | int | required | 2 | 2 | 2 | M1b |
| `deployment`, `app` | str | set by `init` | names and tags (interfaces 5.7) | names and labels | import job name and tags | today |
| `target` | enum | `sagemaker` | | | `bedrock`: a provider deployment, as in v1 (interfaces 8). `bedrock-import`: Custom Model Import (CMI) | today. `bedrock-import` lands with CMI |
| `region` | str | `config.toml` | yes | n/a (kube context) | yes. CMI runs in 4 regions [cmi] | today |
| `template` | str | none | provenance only | same | none | M1b (role changes) |
| `model` | HF repo ID or `""` | `""` | staged to `weights/`. With a code bundle it mounts as the `weights` channel (M0 (d)). Without one (`image` with no `[code].dir`, env-only engines) it is the primary `ModelDataSource` (`S3Prefix`, uncompressed) at `/opt/ml/model`, SageMaker's own convention [sm-uncompressed][sm-byoc]. Either way the path is in `GPUBOX_WEIGHTS` | S3 or Hub in the pod (spec 4) | `bedrock`: mapped to a Bedrock model ID through `models.json`, and nothing is deployed. `bedrock-import`: the CMI source, staged to S3 first [cmi-api] | today |
| `revision` | str | the commit sha `init` read (a hand-written `main` or tag is pinned to a sha in plan) | pinned sha | same | same | today |
| `model_files` | list of globs | gpubox's selection (`ship/weights.py`: configs, tokenizers, safetensors, else one pickled format. It drops `.gguf`, `.onnx`, `.h5` and export folders) | passed as `allow_patterns` to the stager. Plan lists every file and the total size | same | same (`bedrock-import`) | M1b |
| `engine` | `ray` \| `tei` \| `vllm`, or a variant key | none (one of `engine`/`image` required) | the digest from `engines.lock.json`, plus its AMI | an EKS image per family | refused | M1b: `ray`. `tei`/`vllm`: template-breadth gate |
| `image` | ECR URI (tag or digest) | none | `PrimaryContainer.Image`, pinned to a digest (3.4) | pod image, which must contain Ray (inferred) | refused | proposed M1b, after isolation (question 4) |
| `gpu_ami` | `InferenceAmiVersion` value [botocore] | chosen by plan (3.7) | `ProductionVariant.InferenceAmiVersion` | n/a | refused | with `image` |
| `instance_type` | allowlisted str | first allowlisted type with quota for the runtime | `InstanceType` | refused (use `[eks] node_selector`) | refused | today |
| `idle` | `on` \| `off` | `on` | scalable target min 0 or 1 | Serve `min_replicas` 0 or 1 | refused (CMI scales itself [host]) | today. `off` lands in M1b |
| `startup_timeout` | duration, 1m to 60m | `30m` | both IC `StartupParameters` (60–3600 s [sm-icsp]) | the `ready` wait deadline | n/a | M1b |
| `network` | `open` \| `isolated` | `isolated` for `v = 3` files (R4) | `EnableNetworkIsolation` on the Model and the endpoint config [botocore] | refused. gpubox applies no NetworkPolicy (spec 7) | n/a | M1b, after spike B |
| `[code] dir` | path | `app` with `engine`, and unset with `image` | bundle at `/opt/ml/model` | zip `working_dir` or ConfigMap | refused | today (implicit) |
| `[code] entrypoint` | `module:attr` | `<dir>/config.yaml` when it exists, else `deployment:app` | `SM_RAYSERVE_APP` [ray-entry] | `serveConfigV2` `import_path` | refused | M1b |
| `[code] requirements` | path: `requirements.txt`, `pyproject.toml`, `uv.lock` or `pylock.toml` | `requirements.txt` beside `gpubox.toml`, else `<dir>/requirements.txt`. gpubox never auto-detects it with `image` | vendored `deps` channel (4.2) | vendored, or locked `runtime_env` | refused | M1b |
| `[code] system_packages` | list | `[]` | refused until builds | refused | refused | reserved (v1.1) |
| `[env]` | str to str | `{}` | `Environment` [sm-cd] | `runtime_env.env_vars` | refused | M1b |
| `[invoke] content_type`, `accept` | MIME | `application/json`, none | `ContentType`, `Accept` [sm-inv] | proxy | `contentType`, `accept` [br-invoke] | M1b |
| `[invoke] custom_attributes` | str, at most 1024 characters [sm-inv] | none (`init` writes `route=/predict`) | `CustomAttributes`, sent as is | the same string in the gate proxy | n/a | M1b (replaces `playground.json` `route`. `gpubox invoke --route X` stays as sugar for `route=X`: it replaces only that pair) |
| `[invoke] example` | path | none | default body | same | same | M1b |
| `[invoke] stream` | bool | `false` | `InvokeEndpointWithResponseStream` [sm-invs] | SSE | `InvokeModelWithResponseStream` | M2 |
| `[eks]` | table | none | refused | as v1 | refused | M4 |
| `[bedrock] model_id` | Bedrock model ID | from `models.json` | refused | refused | `bedrock` only: a foundation model through the provider path | M2 |
| `max_instances` | int | 1 | `MaxInstanceCount` and IC max copies (M0 (i) proved 2 x 2) | worker `maxReplicas` | refused | M2 |

### 2.3 Validation rules

- **Runtime.** Exactly one of `engine` or `image` is set.
- **Weights.**
  - `model_files` needs `model`. Each glob must match at least one file at the pinned sha, or plan stops and lists the repo's files.
  - Without `model_files`, a repo whose only weights are formats the default selection drops (`.gguf`, `.onnx`, `.h5`, `.msgpack`, `.tflite`) stops plan with the formats found and the fix "set `model_files`". It doesn't silently stage configs only.
- **Code.**
  - `engine = "ray"` needs the code directory (`[code].dir`, default `app`) to exist. The `[code]` table itself is optional.
  - `image` with `[code].entrypoint` or `[code].requirements` is refused: your image decides what runs, and gpubox can't know its Python version. `[code].dir` with `image` is allowed. The bundle then mounts at `/opt/ml/model` and the weights move to the `weights` channel. Without `[code].dir`, the weights are at `/opt/ml/model`, as HF IE mounts the repo at `/repository` [ie-custom].
  - `[code].entrypoint` together with an `app/config.yaml` is refused, because the Ray DLC prefers `config.yaml` [ray-entry].
  - A `config.yaml` whose `runtime_env` sets `pip`, `uv`, `conda`, `working_dir` or `py_modules` is refused: they install at start or need remote URIs [ray-rtenv]. `env_vars` is allowed.
  - A bundle that contains `code/requirements.txt` is refused, because the Ray DLC pip-installs that file from PyPI at every start [ray-entry]. The fix: move it to `requirements.txt` and gpubox vendors it.
- **`[env]`.**
  - Keys match `[a-zA-Z_][a-zA-Z0-9_]*`, and values are at most 1024 characters [botocore].
  - Up to 90 user entries. SageMaker's cap is 100 per container [sm-cd], and gpubox keeps 10 for its own (opinion).
  - The 32 KB total cap is checked [sm-cd].
  - Reserved and refused for every runtime: `GPUBOX_*` and `AWS_*`.
  - Reserved and refused with `engine` only, because gpubox owns those containers' env: `SAGEMAKER_*`, `PYTHONPATH`, `SM_RAYSERVE_APP`, `RAYSERVE_BACKEND_URL` (it would point the DLC adapter's proxy somewhere else [ray-serve]) and `CA_REPOSITORY_ARN`. That last one would switch pip to CodeArtifact, which the runtime role can't reach [ray-sm].
  - With `image`, `SAGEMAKER_*` and `PYTHONPATH` are allowed: they're how many SageMaker-compatible servers are configured, for example `SAGEMAKER_MODEL_SERVER_WORKERS` and `SAGEMAKER_MODEL_SERVER_TIMEOUT` in AWS's inference toolkit [sm-toolkit-env].
  - The existing secret lint applies (`SECRET_ENV` and `SECRET_VALUE` in `targets/sagemaker/render.py`).
- **The engine containers' env (built, task-endpoints Tasks 10 and 13, `targets/sagemaker/engine_env.py`).** No `[env]` reaches them yet. gpubox writes their env itself.
  - **Allowlist only:** `ENGINE_ENV_NAMES` is every name gpubox writes on a vLLM or TEI container. `render.lint` refuses any other name there. Nothing from `gpubox.toml` reaches that env. `[engine_args]` keys must be on the chosen engine's allowlist (`contracts/engine_args.py`). `engine_args.merge` writes the keys gpubox derives itself once: `max_model_len`, the generation config's output cap, `dtype` and TEI's pooling.
  - **vLLM (`SM_VLLM_*`):** AWS's image turns each `SM_VLLM_<NAME>` into `--<name>` (`"true"` a bare flag, `"false"` none, a JSON array one token per item). gpubox writes `SM_VLLM_MODEL=/opt/ml/model`, because the weights are the Model's primary data source. It writes `SM_VLLM_SERVED_MODEL_NAME` with the deployment ID and the Hub ID, so either works as `model`. It sets `SM_VLLM_GPU_MEMORY_UTILIZATION=0.90` explicitly, so the KV estimate and the engine agree. It writes `SM_VLLM_RUNNER` for the pooling runner. It writes `SM_VLLM_PERFORMANCE_MODE` from the goal (`latency` interactivity, `throughput` throughput). It also writes the `[engine_args]` flags. Beside them it writes `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`, `HF_HUB_OFFLINE=1`, and `SAGEMAKER_MODEL_PATH=/srv` with `STANDARD_AUTO_INSTALL_REQ=false`. The reason: the image's hosting library imports `<SAGEMAKER_MODEL_PATH>/model.py` at start whatever `--trust-remote-code` says, and its supervisor pip-installs `<dir>/requirements.txt` (R53). In spike V a planted `model.py` in that empty directory didn't run, and the install stopped.
  - **TEI:** gpubox writes `HF_MODEL_ID=/opt/ml/model`, `HF_HUB_OFFLINE=1`, `MAX_BATCH_TOKENS=16384` and `AUTO_TRUNCATE=true`. It sizes `MAX_CLIENT_BATCH_SIZE` and `MAX_CONCURRENT_REQUESTS` so a full queue is about 50 s of work at the measured rate (`QUEUE_S`, `REF_IPS`). TEI answers 429 early, never past SageMaker's 60 s. The queue counts inputs, and is never under one full batch. It sets `RAYON_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` at the CPU IC's 2 cores, because MKL sizes its team to the CPUs it sees, never the IC's quota. It writes `DTYPE` where the checkpoint and the accelerator need one, and `TASK=sentence-similarity` for `/similarity`. It writes the `[engine_args]` keys upper-cased (`POOLING`, `DEFAULT_PROMPT_NAME` and the rest). TEI binds `/invocations` to one route at startup.
  - **Never, on any container gpubox renders (`FORBIDDEN_ENV`, matched whole):** vLLM's dev-mode, runtime-LoRA, profiler, plugin and Cohere-API switches. `API_KEY`, `HF_TOKEN`, `HF_API_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `TRUST_REMOTE_CODE`. The families that change what an image runs (`CUSTOM_*`, `PROCESS_*`, `SUPERVISOR_*`, `STANDARD_*`, `SAGEMAKER_*`), except `NO_MODEL_CODE`'s two names at exactly its values. gpubox also refuses the vLLM flags that `engine_args.FORBIDDEN` names (`trust_remote_code` and the like) as `SM_VLLM_*`. These are security settings and code paths, never user settings (R53, R55).
- **Bedrock.** `target = "bedrock"` and `target = "bedrock-import"` refuse `engine`, `image`, `[code]`, `[env]`, `instance_type`, `idle`, `network` and `startup_timeout`. `bedrock` deploys nothing and keeps its v1 provider meaning. `bedrock-import` creates a billed imported model, so it is a separate target and never a fallback of `bedrock`.
- **EKS.** `target = "eks"` refuses `instance_type` and `network = "isolated"`, as v1 does for `instance_type`.

### 2.4 Minimal examples

**A Hub model ID** (`gpubox init org/model` writes this, the `--blank` skeleton in `app/` and `examples/request.json`,
for every model. As built on 2026-10-13, in a v1 file):
```toml
v = 2
deployment = "model-3fa9c2"
app = "model"
model = "org/model"
task = "text-generation"           # the Hub's pipeline_tag: a hint; plan sizes hardware from it, it selects no code
engine = "ray"
[invoke]
content_type = "application/json"
accept = "application/json"
custom_attributes = "route=/predict"
example = "examples/request.json"
```

Until 2026-10-13 this example was the GLiNER2 preset's (`template = "gliner2"`). No model has a preset now.

**Own code with deps on a GPU** (`gpubox init --blank`, then edit):
```toml
v = 2
deployment = "my-ranker-9b1d20"
app = "my-ranker"
engine = "ray"                     # ml.g6.xlarge selects ray-cuda and gpu-3-1
instance_type = "ml.g6.xlarge"
network = "isolated"
# app/deployment.py defines `app`; requirements.txt beside gpubox.toml is vendored
```

**Own container** (`gpubox init --image 123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server:v3 --model BAAI/bge-small-en-v1.5`, then add `[env]`):
```toml
v = 2
deployment = "my-server-4c2e11"
app = "my-server"
image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server:v3"
model = "BAAI/bge-small-en-v1.5"   # optional: staged to /opt/ml/model; path also in GPUBOX_WEIGHTS
[env]
MAX_BATCH = "16"
```

**Own container serving a GGUF file** (a llama.cpp-style server image, where the default selection would stage no weights):
```toml
v = 2
deployment = "qwen-gguf-7d0e55"
app = "qwen-gguf"
image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/llama-server:b5000"
model = "Qwen/Qwen3-4B-GGUF"
model_files = ["*Q4_K_M.gguf"]
```

**Bedrock** (not a start mode, a target). `target = "bedrock"` calls a model Bedrock already hosts, as in v1. Custom Model Import is its own target and lands with LLM fine-tuning or v1.1 [pd]:
```toml
v = 2
deployment = "qwen3-4b-1a2b3c"
app = "qwen3-4b"
target = "bedrock-import"
model = "Qwen/Qwen3-4B"            # imported with Custom Model Import (weights only)
```

### 2.5 What we copied, and from where

| Idea | Source | gpubox form (opinion) |
|---|---|---|
| A named engine, or a custom image URL with the platform's contract | HF IE `custom_image` keyed by engine, or `{url, port, healthRoute}` [hf-api] | `engine` or `image`. Port and health are fixed by SageMaker, so there are no keys for them (2.6) |
| A pass-through image with no rebuild | Truss `docker_server.no_build`: the image is copied as is, with no path remapping [truss-server] | `image`, used unmodified. Plan pins the digest |
| A requirements list or file, mutually exclusive, accepting several lock formats | Truss `requirements` / `requirements_file` (txt, pyproject, uv.lock) [truss-cfg]. Cog `python_requirements` [cog] | `[code].requirements`: one path, four formats |
| System packages as a declared list | Cog and Truss `system_packages` [cog][truss-cfg]. Spaces `packages.txt` [hf-deps] | Reserved. Refused until builds exist (3.8) |
| Repo files mounted at a fixed path | HF IE `/repository` [ie-custom]. SageMaker `/opt/ml/model` [sm-byoc] | `model` staged to `/opt/ml/model` when there's no code bundle, else to the `weights` channel (M0 (d)). The path is in `GPUBOX_WEIGHTS` either way |
| A file subset of a Hub repo | Spaces `preload_from_hub: "repo file1,file2"` [hf-cfg]. `huggingface_hub` `allow_patterns` | `model_files` globs |
| Startup timeout | Spaces `startup_duration_timeout`, default 30 min [hf-cfg]. Truss `load()` 30 min [truss-impl] | `startup_timeout`, default 30m, which maps 1:1 to SageMaker's 60–3600 s [sm-icsp] |
| Plain env versus secrets | Spaces variables are public and secrets private [hf-ovw] | `[env]` only. Secrets are out (section 5) |
| Per-request secrets | Replicate's `Secret` input type [rep-secret] | The recommended pattern for scripts (section 5) |
| An honest load state | Cog `/health-check` with STARTING, READY and SETUP_FAILED [cog-http]. HF IE `/health` returning 503 until ready [ie-custom] | gpubox's existing 503 `loading` and 500 `load-failed` bodies (Ray templates), and an honest `/ping` for own images (6.2) |
| Scale to zero as a number | HF IE `scale_to_zero_timeout` [hf-api]. Modal `scaledown_window` [modal-cold] | Not copied. `idle = on/off`, and consent shows the *measured* tail (14.7 min to 0 copies, 27.4 min to 0 instances on CPU, M0 (b)). SageMaker's tail comes from target tracking, not one knob |

### 2.6 Left out on purpose

| Left out | Seen in | Why (opinion unless sourced) |
|---|---|---|
| `python_version`, `cuda`, `gpu: true` | Cog [cog], Spaces [hf-cfg] | These are properties of the DLC image. The Ray DLC is Python 3.13 [ray-pyproject]. GPU follows `instance_type` |
| `port`, `health_route`, `command`, `args` | HF IE [hf-api], Truss `docker_server` [truss-cfg] | SageMaker fixes `serve`, port 8080, `/ping` and `/invocations` [sm-byoc]. `ContainerDefinition` has no command, entrypoint or port field [botocore]. KubeRay on EKS fixes Serve's port too. A v1.1 shim could add them (3.8) |
| `secrets` | HF IE [hf-api], Spaces [hf-ovw], Truss [truss-cfg] | `gpubox-runtime` can't read secrets by design (spec 7), and AWS warns against sensitive env [sm-cd] |
| `build_commands`, Cog `run` | [truss-cfg][cog] | Arbitrary build scripts. Never in this form. If builds come, they're a fixed recipe (3.8) |
| `base_image`, a Dockerfile | Truss, BentoML [truss-cfg][bento-build] | Needs builds (v1.1). Until then, build it yourself and use `image` |
| `min_replica`/`max_replica`, scaling metric and threshold | HF IE [hf-api], dstack and SkyPilot [dstack][sky] | Scale to zero is the product. `idle off` is min 1. `max_instances` comes in M2 |
| Visibility (`public`, `authenticated`, `private`) | HF IE [hf-api][ie-sec] | Private only. HF's own terms disagree across pages [ie-sec][ie-cfg], so gpubox doesn't borrow them |
| A list of weight sources, adapters | Truss `weights` [truss-cfg], KServe `storageUris` [kserve-multi] | One `model` for now. Later: `s3://` sources and adapters as native adapter ICs (`BaseInferenceComponentName` [sm-ics]) instead of spending AMDS slots (5 max [sm-cd]) |
| Resources (CPU, memory, GPUs per copy) | Truss `resources` [truss-cfg], dstack [dstack] | IC reservations aren't caps, and bigger ones caused placement failures in M0. The M0 sizing rule stays (spec 5). Possibly M2 |
| `volume_gb` | | `VolumeSizeInGB` behavior on NVMe instance-store types is unverified [sm-lmi] |
| VPC config | `CreateModel.VpcConfig` [botocore] | The endpoint is already private through IAM (spec 6). A VPC adds ENIs and private-registry machinery [sm-priv] |
| `sdk`, `app_file`, `app_port`, hardware flavors | Spaces [hf-cfg] | UI-runtime concepts that don't apply |

### 2.7 Back-compat and migration

| v1 key | v2 meaning |
|---|---|
| `v = 1` | Still loads. Plan maps it as below and prints the v2 file it implies. `gpubox init --upgrade` writes that file (local only, with no cloud effect) |
| `template = "<any>"` | Provenance only, and it still loads (an older file says `template = "gliner2"`, test-covered): `engine = "ray"`, CPU or CUDA by instance family (2026-10-13: `engines.lock.json` has no `templates` map any more), `[code] dir = "app"`, entrypoint from `app/config.yaml` |
| `app/code/requirements.txt` | v1 behavior is kept for v1 files only: online pip at every wake [ray-entry]. Plan says "needs network at wake (v1 file)". `--upgrade` moves the file to `requirements.txt`, and gpubox vendors it |
| `model`, `revision`, `target`, `region`, `instance_type`, `idle`, `[eks]` | unchanged |
| `playground.json` | Still read for `route` (as `custom_attributes = "route=<route>"`), `input_schema` and examples. `[invoke]` wins when both exist. `init` writes none since 2026-10-13. Test fixtures keep their own views [pd] |
| `target = "bedrock"` | unchanged: a provider deployment through `models.json` (interfaces 8). It never becomes an import |

The upgrade changes the bundle (no `code/requirements.txt`) and adds a `deps` channel. That makes a new Model, so the next deploy is a Model change. In M1a that means an IC recreate (spec 4, Redeploy), and plan shows it. Deployment IDs, names and tags don't change.

## 3. Containers

### 3.1 The engine catalog

Users write a family, or none: since the task-endpoints plan, plan selects the family by the task and the `[scale] goal`, never by the model ([interfaces 9.1](../specs/2026-10-11-gpubox-interfaces.md)). Plan picks the variant from the instance's accelerator. Each variant is a digest-pinned entry in `engines.lock.json`, with its AMI.

| Family | Variants (lock key: AMI) | Needs | Contract | Status |
|---|---|---|---|---|
| `ray` | `ray-cpu`: none. `ray-cuda`: `al2-ami-sagemaker-inference-gpu-3-1` | `[code]` | `/invocations` is proxied to Serve `/`, with the `X-Amzn-SageMaker-*` headers forwarded. `/ping` checks only Serve's `/-/healthz` [ray-serve]. No streaming [host] | CPU proven (M0 (a)). GPU proven (M0 (e)). Shipped for the catalog's other tasks on gpubox's contract runtime (task-endpoints Tasks 14 and 15) and for `task = "custom"` |
| `tei` | `tei-cpu` (TEI 1.9.4 CPU image): none. `tei-cuda` (TEI 1.9.4 CUDA image): `al2023-ami-sagemaker-inference-gpu-4-1` | `model`, no code. Also selection's TEI checks (model type, head, pooling, tokenizer) | TEI-native: one route bound at startup (`/embed`, `/embed_sparse`, `/rerank`, `/predict` or `/similarity`), with no `route=`. gpubox ui's `/r/` translates OpenAI `/v1/embeddings` and Cohere `/v1/rerank` to it (decision D1). | **Shipped** (task-endpoints Tasks 10 and 13): both pinned by digest in `engines.lock.json`. They serve encoder embeddings, rerankers and classifiers, on CPU by default or a GPU with a GPU goal |
| `vllm` | `vllm`: AWS's AL2023 vLLM SageMaker DLC (`server-sagemaker-cuda-v2.6`, vLLM 0.30.0), gpu-4-1. `huggingface-vllm` stays in the lock as the documented fallback, marked `fallback` and never selected [pd] | `model`, and env `SM_VLLM_*` (2.3) | OpenAI routes, each sent with `route=<path>` (the AL2023 image's route middleware, spike V), where `,` separates attributes. Real token streaming through InvokeEndpointWithResponseStream (M0 (j), spike V). | **Shipped** (task-endpoints Tasks 10 to 12): pinned by digest in `engines.lock.json`. It serves chat, completions, vision chat, LLM embedders and rerankers, and speech to text that needs a GPU, on ml.g6.xlarge |
| Pending human decisions | WhisperX, vLLM-Omni, llama.cpp CPU [pd] | | | not proposed here |

Compressed image sizes, measured from public ECR at the pinned digests: Ray CPU 4.71 GB, Ray CUDA 6.89 GB, AL2023 vLLM 9.9 GB [ecr-pub].

The Ray CUDA image config has `User` unset (root), `Entrypoint [sagemaker_entrypoint.sh]`, `Cmd [serve]`, `ExposedPorts 8080` and arch amd64 [ecr-pub]. It also carries the label `com.amazonaws.sagemaker.capabilities.accept-bind-to-port=true` [ray-docker].

### 3.2 Variant resolution

- **Instance type, explicit:** an allowlisted GPU type picks the GPU variant, and a CPU type picks the CPU one.
- **Instance type, unset:**
  - For a family with a CPU variant, plan picks the first CPU type with quota, as today (interfaces 5.8).
  - For `vllm`, it picks `ml.g6.xlarge`.
  - For `image`, it picks the first CPU type with quota. A GPU type must be set explicitly.
- **Explicit variant:** `engine = "ray-cuda"` is accepted, but it must match the instance's accelerator. Otherwise plan stops.
- **What the plan hash covers:** the resolved digest and AMI, not the family name.

### 3.3 Own image: the contract and what plan checks

**SageMaker's contract:**
- It runs `docker run <image> serve`.
- The server listens on 8080 for `POST /invocations` and `GET /ping`.
- It must accept a socket within 250 ms and answer within 60 s. Each `/ping` times out after 2 s.
- It should run as root, and use an exec-form ENTRYPOINT (recommended).
- `tini` can't be the entrypoint, and NVIDIA drivers must not be bundled.

All of this is in [sm-byoc]. Streaming responses get 8 minutes [sm-opts]. The startup health window is 8 minutes by default, and both classic variants and ICs can raise it to 3600 s [sm-pv][sm-icsp].

Two failure modes matter:
- An IC endpoint isn't auto-replaced when `/ping` fails [sm-byoc].
- A crash-looping IC stays `Creating` (M0 (f)).

So a bad image bills until gpubox's deadline: the startup timeout plus 5 min (interfaces 5.9).

**What plan checks.** gpubox reads the image config read-only (3.4) and checks:

| Check | Why | Source of truth | Result |
|---|---|---|---|
| A `linux/amd64` manifest exists | the allowlist is amd64 only. HF IE and Modal also require amd64 [ie-custom][modal-exist] | config `architecture`, `os`. For an index, the amd64 child | stop |
| Same region, `gpubox/*` repo in this account (3.5) | SageMaker needs ECR in the Model's region [sm-cd]. IAM scope | the URI | stop |
| Entrypoint is exec-form, or `serve` is on PATH | SageMaker passes `serve` as the command [sm-byoc] | config `Entrypoint`/`Cmd` | warn if `Entrypoint` is empty |
| `ExposedPorts`, when listed, include 8080 | HF IE images often use 8000 and Spaces 7860 [ie-custom][hf-cfg] | config `ExposedPorts` | warn |
| `User` is empty, root or 0 | SageMaker expects root [sm-byoc]. Docker Spaces run as uid 1000 [hf-docker] | config `User` | warn (expected, not enforced, by SageMaker) |
| The entrypoint isn't `tini` | [sm-byoc] | config `Entrypoint[0]` | warn |
| CUDA requirement versus AMI (3.7) | an image whose CUDA needs exceed the driver doesn't start [nv-req] | config env `NVIDIA_REQUIRE_CUDA`, `CUDA_VERSION` | pick the AMI, or stop and ask for `gpu_ami` |
| Size and age | pull time. Patching is yours | `imageSizeInBytes`, `imagePushedAt` [botocore] | shown. Warn above 10 GB compressed (opinion) |

**What gpubox gives an image:**
- **No `[code].dir` (the common case):** the weights sit at `/opt/ml/model`, as the primary `ModelDataSource` with `S3DataType = S3Prefix` and `CompressionType = None` [sm-uncompressed]. That path is writable for a root container on an IC, and read-only for uid 1000 in spike C. gpubox relies on neither (spec 9.1). Existing SageMaker-compatible images that read `/opt/ml/model` then work unchanged. The Model has no `AdditionalModelDataSources`, so the Task 8 finding doesn't block `DataCacheConfig` (`render.py`). Whether caching helps here is for spike C (inferred).
- **With `[code].dir`:** the code bundle at `/opt/ml/model` and the weights at `/opt/ml/additional-model-data-sources/weights`, the same mounts the Ray templates get (`targets/sagemaker/render.py`).
- **Env:** `GPUBOX_MODEL_ID`, `GPUBOX_REVISION`, `GPUBOX_WEIGHTS` (whichever path applies) and `[env]`.

Why not always use the `weights` channel: AWS describes `AdditionalModelDataSources` as data "in addition to the one that you specify for ModelDataSource" [sm-amds]. A Model with channels but no primary source is undocumented (unverified), and it moves weights away from the path most SageMaker servers expect.

CustomAttributes reach the container as the `X-Amzn-SageMaker-Custom-Attributes` header [sm-inv]. SageMaker strips other request headers [sm-byoc].

**Portability gotcha.** An image built for HF IE or Spaces (non-root, port 8000 or 7860, no `serve` handling) won't start unchanged. The docs give a three-line fix: `USER root`, listen on 8080, and accept `serve` as the first argument (opinion).

### 3.4 Digest pinning

1. **Plan resolves a tag to a digest** with read-only `ecr:DescribeImages`, which returns `imageDigest`, `imageSizeInBytes`, `imagePushedAt` and `imageManifestMediaType` [botocore]. It then reads the manifest with `ecr:BatchGetImage`, and the config blob with `ecr:GetDownloadUrlForLayer`. Whether that call serves config blobs is unverified, so spike C checks it.
2. **Multi-arch indexes.** If the digest is an index, plan pins the `linux/amd64` child manifest's digest. Whether SageMaker accepts an index digest is undocumented [sm-mech-v].
3. **The render** always uses `repo@sha256:...`. That matches today's `DIGEST_URI` rule in `targets/sagemaker/images.py`. AWS's private-registry page also recommends the digest form [sm-priv].
4. **The plan hash** covers the digest. A moved tag gives a new plan and a new consent.
5. **Receipt readback.** The receipt records `DescribeModel` `PrimaryContainer.Image`. An IC's `DeployedImage` readback is documented on the summary shape [sm-icsum], but it's unverified for Model-based ICs, so spike C checks it.
6. **Docs recommend tag-immutable repositories** (opinion).

### 3.5 Where images may live

| Tier | Where | IAM | When |
|---|---|---|---|
| AWS DLC accounts | 763104351884 and 683313688378, digest-pinned in the lock | runtime `PullDlcImages` today (`bootstrap/gpubox.yaml`) | today |
| AWS DLCs outside the lock, through `image` (for example a DJL LMI or PyTorch inference DLC) | the same two accounts, by digest | already covered by `PullDlcImages`. Plan's digest and config reads on those repos are unverified for the operator role | not proposed. Question 12 (opinion: it gives "specify a container" without Docker, but it restores images the hosting review cut, unsupported) |
| Your repos, same account and region | `arn:aws:ecr:<region>:<account>:repository/gpubox/*` | new runtime `PullOwnImages`, and operator `ReadOwnImages` (3.6) | proposed M1b, after isolation |
| Admin-listed extra repos, such as a central registry account | bootstrap parameter `ImageRepositoryArns` (not built: ruling R11 hard-codes the same-account `gpubox/*`) | the same statements extended. A cross-account repo also needs a repository policy naming `gpubox-runtime` [ecr-repo-policy] | later |
| Public registries (Docker Hub, GHCR, public ECR) | not directly. SageMaker can pull Docker Hub only with a VPC that has an internet path [sm-priv], which breaks private-only | none | never directly. Mirror into `gpubox/*` yourself (`crane copy`, or `docker pull` then `push`) |
| ECR pull-through cache | admin option. Docker Hub and GHCR upstreams need a Secrets Manager secret [ecr-ptc] | the first pull needs `ecr:BatchImportUpstreamImage` [ecr-ptc-iam] | unverified with SageMaker. Not proposed |
| A private VPC registry | `ImageConfig.RepositoryAccessMode=Vpc`, a VpcConfig, a public-CA TLS cert, and a Lambda when the registry needs auth [sm-priv] | Lambda invoke and a VPC endpoint | never in v1 |

### 3.6 IAM additions to the bootstrap stack (as built in 0.10.0-draft; the draft numbered it 0.7)

```yaml
# gpubox-runtime: pull your own images too. Bucket, DLC, logs and metrics are unchanged.
- Sid: PullOwnImages
  Effect: Allow
  Action: [ecr:BatchCheckLayerAvailability, ecr:GetDownloadUrlForLayer, ecr:BatchGetImage]
  Resource: !Sub "arn:${AWS::Partition}:ecr:${AWS::Region}:${AWS::AccountId}:repository/gpubox/*"  # hard-coded (ruling R11)
# gpubox (operator): read-only, so plan can pin digests and read the image config.
- Sid: ReadOwnImages
  Effect: Allow
  Action: [ecr:DescribeImages, ecr:BatchGetImage, ecr:GetDownloadUrlForLayer]  # no DescribeRepositories: no gpubox call needs it
  Resource: !Sub "arn:${AWS::Partition}:ecr:${AWS::Region}:${AWS::AccountId}:repository/gpubox/*"
```

**Not added:**
- No ECR push for the operator in M1b. The user pushes with their own credentials, so gpubox never writes images.
- No ECR delete. `down` never deletes your images. The receipt lists them, at $0.10 per GB-month [ecr-price].

**Optional bootstrap parameters (built):**
- **`AllowedInstanceTypes`:** turns the allowlist into IAM through `sagemaker:InstanceTypes` on `CreateEndpointConfig` [sm-svcref].
- **`RequireNetworkIsolation`** (default false): Deny `CreateModel` and `CreateEndpointConfig` with `BoolIfExists: {sagemaker:NetworkIsolation: "false"}`. A plain `Bool` Deny would miss requests that omit the field. AWS's own example uses an Allow with `Bool true` [sm-iam-iso]. Spike D passed (`docs/spikes/ds/d.json`: allowed for true, explicitDeny for false and for omitted, on both actions).

**Residuals that stay documented, not hidden:**
1. **Repository policies.** One that grants the `sagemaker.amazonaws.com` principal is a second pull path [sm-pipe-trouble]. It's shown for inference pipelines. Whether it applies to ICs is unverified. So plan also checks the image's account and repo itself (gpubox-enforced).
2. **The stack grants `UpdateInferenceComponent` (0.10.0-draft). P6 had dropped it, and Task 17A's update in place calls it.** It sits in `ChangeOnlyOwnNamedTagged`, so it reaches only `gpubox-*` ICs that carry `gpubox:app`. But it has no condition keys, and its only resource is the IC [sm-svcref]. So IAM can't limit which Model an update names (`Specification.ModelName`), or an inline `Container`. An operator session can therefore point a tagged gpubox IC at any existing Model in the account and region. That includes an open-network Model made before `RequireNetworkIsolation` was turned on, and the isolation guard (a deny on CreateModel and CreateEndpointConfig) doesn't see it. Two things bound it. The gpubox CLI only updates an IC to a gpubox-rendered, isolated Model. An inline container is ECR-only [sm-icc], and `gpubox-runtime` would still pull it, so `PullOwnImages` and `PullDlcImages` bound it (inferred). The create path is a residual too. `CreateInferenceComponentOwnNames` is scoped by its endpoint's and IC's `gpubox-*` names and the region only, so IAM can't limit which Model a create names. 0.10.0-draft's `ArnLike sagemaker:ModelArn` on `model/gpubox-*` refused gpubox's own Model on real AWS (measured 2026-10-17: AccessDenied at `create-ic`, implicitDeny in the simulator), so it is gone. gpubox always names its own `gpubox-<id>-<hash>` Model. So the residual is an operator session that creates a gpubox IC which names another Model in the account. That other Model can be an open-network one. It can also be an inline container, bounded by the pulls as above. Whether an isolated endpoint config forces isolation on an IC whose Model is open is unverified.
3. **`ReadOwnImages` lets the operator read whole images.** `ecr:GetDownloadUrlForLayer` can't be scoped to config blobs, so the operator role, and any agent that uses it, can download every layer in `gpubox/*`. Docs say: never bake secrets into images (the runtime role, and so every container, can pull them anyway). Plan treats the config read as best effort: if it's denied, plan skips the config checks with a warning, and a GPU image then needs `gpu_ami`. P6 salvage removed the agent role, so plan runs as the one operator role, which holds these reads (`ReadOwnImages`).
4. **One runtime role (decided: the human, 2026-10-16). `gpubox-runtime` reads the whole bucket** (`ReadArtifacts` on `${Bucket.Arn}/*`, `bootstrap/gpubox.yaml`). With `image` and `network = "open"`, your image's code holds credentials that read every app's weights, bundles and `deps`. That code includes its third-party packages. The code also has egress [sm-iso]. That is today's posture for DLCs too, but an own image widens who wrote the code. Plan warns on `image` with `network = "open"`. Question 7 asks whether `image` should default to `isolated`. A per-prefix runtime scope can't help, because SageMaker downloads every app's artifacts with the one execution role [sm-iso] (inferred). The whole reach: every gpubox app's weights, bundles and deps, and every `gpubox/*` image (`PullOwnImages`). With the network open it also reaches any SageMaker log group in the account, so another deployment's log lines could be forged (`own_image.SHARED_ROLE`, `target.OPEN_WARNING`).
5. **Bedrock Custom Model Import needs a third role.** `CreateModelImportJob` requires a `roleArn` that bedrock.amazonaws.com assumes to read the weights [cmi-api][br-role]. `gpubox-runtime` trusts only sagemaker.amazonaws.com. So `bedrock-import` needs three things. First, a `gpubox-import` role (trust `bedrock.amazonaws.com` with `aws:SourceAccount` and `aws:SourceArn` on `model-import-job/*` [br-role], `s3:GetObject` and `s3:ListBucket` on `weights/*` only). Second, operator `iam:PassRole` on it to bedrock.amazonaws.com. Third, operator `CreateModelImportJob`, `GetModelImportJob`, `GetImportedModel`, `DeleteImportedModel` and `InvokeModel` on imported models. Not in 0.7. It lands with CMI (question 9).

### 3.7 GPU AMI selection

- **Engines:** the AMI comes from the lock, next to the digest (spec 4).
- **Own GPU images:** plan evaluates the image's `NVIDIA_REQUIRE_CUDA` as NVIDIA defines it. Space-separated clauses are ORed, and comma-separated constraints are ANDed [nv-req].
  - Each AMI is tested as a pair of driver branch and CUDA version [sm-pv]: `gpu-2`/`gpu-2-1` (535, CUDA 12.2), `gpu-3-1` (550, 12.4) and `al2023` `gpu-4-1` (580, 13.0). Plan tries them in the order gpu-3-1, then gpu-4-1 (opinion: the AWS-CI-tested pair, spec 4).
  - `CUDA_VERSION` is only a fallback heuristic.
  - If neither variable is present, plan stops and asks for `gpu_ami`.
- **Why OR semantics matter:** gpubox's own Ray CUDA image is CUDA 12.9, but it lists `brand=tesla,driver>=550,driver<551` as an alternative. That's why it ran on gpu-3-1 [ecr-pub] (M0 (e)). A naive "image CUDA above AMI CUDA, so refuse" rule would refuse gpubox's own engine.

### 3.8 In-account image builds (CodeBuild): later, opt-in

**Recommendation (opinion): later (v1.1), opt-in. Not now, and not never.**

**Why not now:**
- The human's M1b gate is own code first [pd]. Own images already cover system packages, because the user builds and pushes with their own Docker.
- Builds add a privileged CodeBuild project, ECR writes, storage costs and a patch gap.
- A derived DLC image copies all 4.7–6.9 GB of base layers into the user's registry. ECR blob mounting shares layers only within one registry [ecr-blob] [ecr-pub].
- The derived image also stops getting the DLC's twice-weekly rebuilds unless gpubox rebuilds it [host].
- Demand evidence is narrow. In a 25-file sample of public `cog.yaml` files that list `system_packages`, 20 listed OpenCV's GL runtime libraries and 5 listed ffmpeg (medium confidence, small sample) [oss-lens]. The Ray DLC already builds FFmpeg from source and pins `opencv-python` [ray-docker][ray-pyproject]. Whether `import cv2` works there without libGL is unverified, and spike A checks it for $0.
- Swapping in `opencv-python-headless` inside the DLC would clash with its `opencv-python` (only one cv2 package may be installed) [oss-lens].

**Why not never:** "specify the container" without Docker on the user's machine is a real HF Spaces feature [hf-docker], and some users will want it.

**If built, the shape** comes from the mechanics lens, corrected by its verifier:
- **Bootstrap:** `EnableBuilds=false` by default. It creates a tag-immutable `gpubox` ECR repo with a lifecycle policy. It also creates one static CodeBuild project, `gpubox-build`. That project has a fixed buildspec, privileged mode (needed for Docker builds [cb-env]), a 30-minute timeout, and a source under `s3://<bucket>/build-contexts/`.
- **Build role:** it pulls DLCs, pushes to `gpubox` only, and reads build contexts. It gets no weights, no SageMaker and no secrets.
- **Operator:** `codebuild:StartBuild` on that one project.
  - Deny if any of these overrides is present: `source.buildspec`, `environment.image`, `serviceRole`, `environment.type`, environment variables, secondary sources, registry credentials, or fleet. Without the `environment.type` deny, a `LINUX_GPU_CONTAINER` override at $0.30/min, or an ARM image build, would be reachable [cb-keys][cb-price].
  - Use `Null` guards, so a plain StartBuild isn't denied by an absent key.
- **Cost:** general1.medium is $0.01/min and large $0.02/min, both in us-east-1 [cb-price]. That's about $0.10–0.60 per build, and plan shows the worst allowed type × timeout as the maximum. Storage is about $0.50–0.70 a month per CUDA-derived image [ecr-price].
- **Daemonless tools:** Kaniko is archived [kaniko]. `crane append` adds file layers with no daemon but can't run apt. Setting ENTRYPOINT or USER also needs `crane mutate` [crane]. That's enough for a v1.1 HTTP-contract shim (a static binary that maps `/ping` and `/invocations` to the image's own port and routes), but not for `system_packages`.

## 4. Dependencies

### 4.1 Mechanism per runtime

| Runtime | Python deps | System packages | At wake |
|---|---|---|---|
| `ray` (CPU, CUDA) | `[code].requirements`, resolved against the image's freeze, vendored on the user's machine, shipped as `deps/<sha256>.tar.gz` | refused. Use `image` | no pip, no network (4.3) |
| `tei`, `vllm` | none. These are env-only engines | refused | nothing to install |
| `image` | inside your image | inside your image | whatever your image does. Under `network = "isolated"` it gets no egress [sm-iso] |
| v1 files (M1a) | `app/code/requirements.txt`, pip from PyPI at every start. A failure exits the container [ray-entry][ray-serve] | n/a | needs egress. It can't be isolated |

### 4.2 How vendoring works (proposed)

1. **Inputs.** `requirements.txt`, `pyproject.toml` `[project].dependencies`, `uv.lock` (exported) or `pylock.toml`.
   - PEP 751 is final [pep751], but pip's `pylock.toml` support is still experimental [pip-lock]. So gpubox reads it through uv, never through pip inside the DLC.
2. **The engine's freeze.** The Ray DLC installs its Python packages with `uv sync --frozen` from `docker/ray/uv.lock` [ray-docker][ray-uvlock]. The bump script records, per digest in `engines.lock.json`:
   - that lock's hash, shipped as a constraints file
   - the Python version (3.13 [ray-pyproject])
   - the platform tag.

   Spike A confirms the image's real `pip freeze` and glibc match. Whether main's lock equals the pinned v1.5.0 digest is unverified. The verifier found main is the v1.5 source commit [oss-lens].
3. **Resolve.** `uv pip compile --python-version 3.13 --python-platform <tag> -c <engine freeze> --generate-hashes` [uv-res]. A pin that conflicts with the freeze (for example `transformers==4.51`) stops plan: "use the engine's version, or bring an image".
4. **Vendor.** Install only the packages the image doesn't already provide, wheels only, into a directory:
   - `uv pip install --python-platform ... --python 3.13 --target <dir>`. AWS Lambda layers use this pattern [uv-lambda].
   - Or `pip install --target <dir> --platform ... --python-version 3.13 --only-binary=:all:` [pip-install].
   - Image-provided packages (torch, transformers, numpy and the rest of the freeze) are never shipped, so nothing shadows them [host].
5. **Package.** gpubox's deterministic tar writer packs the directory as `deps/<sha256>.tar.gz`. It's the same writer as code bundles: sorted entries, zeroed times, kept exec bits, symlinks refused (`ship/bundle.py`). Wheels can't hold symlinks, so this costs nothing (inferred).
6. **Mount.** It mounts as a second `AdditionalModelDataSources` channel, `deps` (`S3Object`, `Gzip`, 2 of 5 channels [sm-cd]). The Model `Environment` sets `PYTHONPATH=/opt/ml/additional-model-data-sources/deps`. The DLC entrypoint prepends its own paths to an existing `PYTHONPATH` [ray-entry], so the final order is user code, then vendored deps, then the image's site-packages.
   - **Superseded (M1b Task 15, the old path deleted in Task 20):** the deps ride the model's one S3 prefix under `gpubox-deps/`, with `PYTHONPATH=/opt/ml/model/gpubox-deps`. No plan renders a `deps` channel or blob of its own. `down` still removes one an older ledger names.

**Why not the code bundle?** The code bundle stays small (50 MiB cap, `ship/bundle.py`), so a code-only edit doesn't re-upload deps.

**What doesn't change:** no IC sets `DataCacheConfig` (spike K2, 2026-10-18). Before spike K2, AMDS already turned it off (Task 8 finding). The `deps` channel changes nothing there.

**Unproven pieces (spike B):**
- Gzip on an AMDS channel. Only `S3Prefix`/`None` is proven, for the weights channel [sm-s3mds] (M0 (d)).
- Exec bits after SageMaker's untar.
- `PYTHONPATH` from `Environment` reaching Serve replicas. Replicas already import `deployment` from `/opt/ml/model` through the entrypoint's `PYTHONPATH` (M0 (a)), so this is likely (inferred).
- `.pth` files. They're processed only in site directories [py-site], so a vendored package that relies on one breaks on `PYTHONPATH`. Plan scans the vendored tree for `.pth` files and stops with the package name (opinion). The fallback below handles them.

**Fallback if the tree fails spike B (needs the human, question 3): a wheelhouse plus offline pip at wake.**
- Ship the wheels as an `S3Prefix` channel, a channel type already proven (M0 (d)).
- gpubox writes `code/requirements.txt` with `--no-index`, `--find-links /opt/ml/additional-model-data-sources/deps`, `--only-binary :all:` and `--require-hashes`. pip accepts all four inside a requirements file [pip-req].
- The DLC's own `pip install -r` then installs offline [ray-serve].
- gpubox's fine-tuning spike S1 already proved this shape under network isolation on a training job. A `deps` channel of wheels installed with pip in 1.2 s (exit code 0), while PyPI DNS failed and the container had no credentials (`.worktrees/ft-spikes/docs/spikes/ft/s1.json`). That holds for a training job. An isolated inference component does get credentials (spike B, 9.1).
- The cost is seconds of pip at each wake, against a 6.1 min CPU wake and a 14.7 min GPU wake (M0 (b), (j)).
- It relaxes the decided "nothing runs pip on wake" [pd], so it isn't the default.

**Packages with no wheel for the platform:** plan stops and names the package. Fixes: pin a version that has wheels, or bring an image. A pure-Python sdist could be built locally into a `py3-none-any` wheel (opinion, a later refinement). The Processing stager [pd] stays the documented later path for sdists that need compiling.

### 4.3 What happens at wake

| Step | v1 (M1a) | v2 vendored |
|---|---|---|
| Artifacts | bundle (Gzip) and weights (S3Prefix) | bundle, weights and `deps` (Gzip) |
| Before Ray starts | `pip install -r code/requirements.txt` from PyPI. A failure exits [ray-entry][ray-serve] | nothing. No `code/requirements.txt` exists |
| Network | PyPI egress needed | none. `network = "isolated"` is possible |
| Load | the app reads `GPUBOX_WEIGHTS` | same. With `isolated`, gpubox also sets `HF_HUB_OFFLINE=1` so libraries fail fast instead of retrying the Hub [hf-env] (opinion) |

M0 (a)'s 199 s IC start included the runtime pip, and M0 (e)'s 198 s included pip installing `diffusers`. Spike B measures the change.

### 4.4 Limits (opinion until spike B measures extraction time)

| Artifact | Limit |
|---|---|
| Code bundle | 50 MiB (today, `ship/bundle.py`) |
| `deps` artifact | warn above 500 MB compressed, stop above 4 GiB. Tuned by spike B. CUDA wheels of torch size are excluded, since torch is in the freeze |
| `[env]` | 90 user entries, 1024 characters per value, 32 KB total [sm-cd][botocore] |
| Channels | `weights` and `deps` use 2 of 5 [sm-cd]. Names match `[A-Za-z0-9.\-_]+`, 1 to 64 characters [sm-amds] |

### 4.5 Lockfile and hashes

- **`gpubox.lock`** sits beside `gpubox.toml`, as JSON. Users commit it, and agents can read it. Per engine digest it records:
  - the input file's hash
  - the engine freeze hash, Python version and platform tag
  - every shipped wheel with its sha256
  - the packages taken from the image
  - the `deps` artifact sha256.
- **Plan** writes or refreshes it locally (like `uv lock`, with no cloud write). It reuses the file when its inputs match.
- **Wheel downloads** are cached under `~/.gpubox/cache/wheels/`, keyed by hash.
- **The plan hash** covers the lock hash and the artifact hash. `apply` refuses to upload bytes that differ, the existing content-addressed rule (`ship/bundle.py`).
- **Per image, not per input.** Training images are Python 3.12 and the Ray serving image is 3.13 [ft]. So one `requirements.txt` gives one lock entry per image. M1c reuses this.

### 4.6 What plan shows

```
deps        vendored; needs network at wake: no
  input     requirements.txt (sha256:3f9a…)  ->  gpubox.lock (12 packages, hashes checked)
  image     ray-cpu v1.5.0 (sha256:1034b43d…), Python 3.13, <platform tag>
  provided  torch 2.10.0, transformers 5.19.0, numpy 2.5.3   (from the image, not shipped)
  shipped   gliner2 2.1.0, peft …   (9 wheels, 14.2 MB compressed)
  artifact  s3://<bucket>/deps/<sha256>.tar.gz   new | reused
```

The numbers above are illustrative.

## 5. Env and secrets

**Plain env (`[env]`):**
- Plan shows every key and value. Values go into the plan hash and the ledger.
- Env is visible to anyone with `sagemaker:DescribeModel`, which the operator role holds on `*` (`Reads` in `bootstrap/gpubox.yaml`) [sm-describe]. The docs say so.
- Limits and reserved keys are in 2.3. The existing secret lint refuses keys like `*TOKEN*` and `*SECRET*`, and values like `hf_…` or `AKIA…` (`render.py`).
- Engine knobs, such as vLLM's `SM_VLLM_*`, go through `[env]` as raw env. HF IE curates a validated subset per engine [ie-vllm]. gpubox can add per-engine known-key warnings when the TEI and vLLM presets land (opinion).

**Secrets: none inside containers in v2 (opinion).** This is consistent with "the runtime role can't read secrets" (spec 7, proven in M0 (h)):
- SageMaker has no secret-reference field. `ContainerDefinition` says "Don't include any sensitive data in your environment variables" [sm-cd]. ECS, by contrast, has `secrets.valueFrom` [ecs-secrets].
- Network isolation gives the container no egress (no DNS, no route out) [sm-iso]. **Correction from spike B:** on an inference component the isolated container still gets the runtime role's temporary credentials. It reads them from the credentials endpoint. With no route out, it can't use them against AWS. But code in the container could return them, or anything they read, in a response body (9.1).
- The one load-time secret gpubox knows about, the HF token for gated weights, never enters the container. The M2 stager stages those weights first (spec 7).

**The safe pattern for scripts: per-request secrets.** Replicate passes secrets as per-request inputs [rep-secret]. With gpubox, the user's own script reads its secret from wherever it lives, with the user's own credentials, and sends it in the request body. The container uses it for that request only, and gpubox never sees or stores it. Prefer the body over CustomAttributes, which is limited to 1024 characters [sm-inv] (opinion). gpubox never enables data capture, which would store bodies (opinion).

**If a real user needs a load-time secret, two scoped exceptions** (not recommended now, question 6):
1. **A secret-file channel.** The human writes `secrets/<deployment>/…` to the bucket with a printed command that reads stdin, as for the HF token (spec 7). It mounts read-only as a third AMDS channel. It works under isolation, because SageMaker downloads the file with the execution role [sm-iso]. The bootstrap would deny the operator role `s3:GetObject` on `secrets/*`, so agents can't read it *directly*. Three limits, which the docs must state:
   - `gpubox-runtime` must read `secrets/*` for SageMaker to mount it. So with `network = "open"`, every app's container holds credentials that read **every** app's secrets, not just its own (3.6 residual 4).
   - The operator can create a Model that mounts any bucket prefix, including another app's `secrets/`. Its code can then print the file to logs the operator reads. Consent is the only guard, and it's a boundary only with MFA or P6 (spec 7, [pd]).
   - Isolation (`network = "isolated"`) narrows the first limit but doesn't close it. The container still has credentials (spike B, 9.1). It can't reach S3 with them, but SageMaker mounts only this app's channels, and code in the container could echo the credentials in a reply. So this exception would require `isolated` and also a per-app runtime scope (9.1, question 14).
2. **A second runtime role,** `gpubox-runtime-secrets`, with `GetSecretValue` on `gpubox/apps/*`. It forces `network = "open"`, and every app on that role can read every app's secret. Per-app roles would need `iam:CreateRole`, which the operator should never get [sm-mech-v].

**On EKS** (M4), secrets are native: a `secretKeyRef` by name, and gpubox never reads the value (spec 7).

## 6. Invocation and the UI script panel

### 6.1 The generic contract (SageMaker)

| Part | Rule | Source |
|---|---|---|
| Call | `InvokeEndpoint` with `EndpointName` and `InferenceComponentName` | [sm-inv] |
| Request | raw bytes, a `ContentType` (gpubox's default is `application/json`), an optional `Accept`, and optional `CustomAttributes` (opaque, at most 1024 characters) | [sm-inv] |
| Size | the API reference caps the body at 6,291,456 bytes, request and response [sm-inv][botocore]. Two developer-guide pages say 25 MB [sm-adapt][sm-opts]. gpubox keeps 6,291,456 until spike C settles which applies | |
| Response | raw bytes and their `Content-Type`. A container error comes back as 424 `ModelError` carrying the container's body (M0 (d)) | [sm-inv] |
| Time | 60 s per response, 8 minutes for streaming | [sm-byoc][sm-opts] |
| Streaming | `InvokeEndpointWithResponseStream`, with the same identifiers. It works on an IC with vLLM (M0 (j)). The Ray DLC adapter doesn't stream [host] | [sm-invs] |
| Routes | none at the platform level: one `/invocations`. The Ray DLC proxies it to Serve `/` [ray-serve] | |

### 6.2 Conventions gpubox adds (all optional for own images)

- **`route=` in CustomAttributes.** gpubox's generic Ray skeleton dispatches on it (`templates/apps/skeleton/deployment.py`, its `ROUTES`). The GLiNER2 test fixture does too. It is a gpubox convention inside one opaque string, not an HTTP path: SageMaker sends every call to `/invocations` [sm-byoc]. So the spec key is the raw `[invoke].custom_attributes`. An own image may put anything there or nothing (opinion: a key named `route` would suggest path routing that SageMaker doesn't do).
- **Honest loading.**
  - Ray apps answer 503 `{"error":"loading"}` while the model loads, and 500 `{"error":"load-failed","detail":…}` if it never will. `gpubox invoke` and the UI already recognize both (spec 4).
  - Own images should instead keep `/ping` non-200 until loaded. SageMaker then holds the IC out of `InService` until the startup timeout [sm-byoc].
  - The Ray DLC can't do that: `/ping` only checks Serve's healthz, which returns 200 once routes register, before replicas load [ray-serve][ray-proxy].

### 6.3 Snippets from the spec

The script panel reads two inputs:
- **The deployed record,** for identifiers (`snippets.invocation(cfg)`, never ARNs, account IDs or credentials, spec 6).
- **`[invoke]`,** for body, content type, accept and custom attributes.

Each target kind has one generator (`src/gpubox/snippets.py`, Task 12). Nothing else is target-specific.

| Kind | APIs in the snippet | Identifiers shown | Spec fields used | Lands |
|---|---|---|---|---|
| `sagemaker` | boto3 `sagemaker-runtime.invoke_endpoint`, AWS CLI `invoke-endpoint`, SageMaker SDK 3 `Endpoint.invoke` (built in Task 12) | region, endpoint name, IC name | `content_type`, `accept`, `custom_attributes` (as `CustomAttributes`), `example`. With `stream`, `invoke_endpoint_with_response_stream` | M1a. `accept` and `stream` land later |
| `bedrock-import` | boto3 `bedrock-runtime.invoke_model`. The snippet resolves the model ARN by name with `bedrock.get_imported_model(modelIdentifier=<name>)`, so the panel never shows an ARN [br-getimp][br-invoke]. It sets botocore retries for `ModelNotReadyException` while a model restores [cmi-invoke] | region, imported model name | `content_type` (always JSON [br-invoke]), `example`. OpenAI chat bodies are accepted for models imported after 2025-11-11 [cmi-invoke] | with CMI |
| `bedrock` (foundation model) | boto3 `invoke_model`, or `converse` for chat models | region, model ID | `example` | M2 |
| `eks` | `gpubox invoke` only. The Serve gate key never leaves gpubox (spec 7) | deployment ID | `example`, `custom_attributes` | M4 |

Two notes:
- **P6 effect.** Snippets name the `gpubox` profile today (`PROFILE` in `snippets.py`). When P6 lands, they name the invoke-only profile [pd].
- **Wake warning.** Every snippet keeps today's header: a direct call at 0 copies wakes the deployment and starts billing (M0 (b)).

### 6.4 What changes in the UI

- The generic invoke page (Task 12) takes its defaults from `[invoke]`, falling back to `playground.json`.
- `input_schema` checks stay optional. Per-task views stay test fixtures [pd].
- No per-model code goes into the UI for start modes 2 and 3 (human direction).

## 7. Plan, consent and receipt

### 7.1 Per field

| Field | Plan and consent show | In the plan hash | Receipt and teardown |
|---|---|---|---|
| `engine` | family to variant, digest, tag, AMI, compressed size | digest, AMI | the digest that ran |
| `image` | `repo@digest` (resolved from a tag), pushed date, arch, size, user, entrypoint, ports, CUDA to AMI, warnings, "patching this image is your job" | digest, AMI | the digest that ran (`DescribeModel`, or `DeployedImage` if spike C confirms it). `down` doesn't delete your image. The receipt lists it with its storage rate [ecr-price] |
| `[code]` | bundle hash, files, size, entrypoint | bundle hash | ledger `blob`, shared-object rule (spec 4) |
| `requirements` | 4.6 | lock and `deps` artifact hashes | ledger `blob`, shared-object rule |
| `[env]` | every key and value | yes | none |
| `network` | open or isolated, with consequences. No egress, and the container still holds runtime credentials it can't use outbound (spike B). Changing it recreates the endpoint, with the outage shown | yes | the mode that ran |
| `startup_timeout` | value, plus "a failing container bills up to timeout + 5 min × $/h before gpubox reports it" (interfaces 5.9, M0 (f)) | yes | none |
| `instance_type`, `idle` | as today | as today | as today |
| `model_files` | every staged file with its size, the total, and the formats left out | the file list (already in the `weights` request, `render.py`) | ledger `blob`, shared-object rule |
| `[invoke]` | not shown itself (no cloud effect). Plan shows the smoke request derived from it as a summary: content type, Accept, CustomAttributes, body size and sha256, never the body | the smoke request: its headers, and its body through the sha256 | the `smoke` event |
| `target = "bedrock-import"` + `model` | import job, the `gpubox-import` role (3.6 residual 5), architecture, size and region checks, CMU price per minute billed in 5-minute windows [host] | yes | `DeleteImportedModel`. The receipt is in CMU-minutes |

**Plan checks for Bedrock imports** (`bedrock-import`) [cmi]:
- **Architecture:** Llama, Mllama, Mistral, Mixtral, Flan-T5, GPTBigCode, Qwen2, Qwen2.5, Qwen2-VL and Qwen2.5-VL. Qwen3 only as `Qwen3ForCausalLM`/`Qwen3MoeForCausalLM`. GPT-OSS in us-east-1 only.
- **Size and context:** under 200 GB for text and 100 GB for multimodal. Context under 128K.
- **Embeddings:** not supported.

### 7.2 Redeploy classification (spec 4, extended)

| Change | Path |
|---|---|
| bundle, `deps`, `[env]`, `engine` or `image` digest | new Model, so a Model swap (M1a: recreate the IC) |
| `startup_timeout` | new IC spec (M1a: recreate the IC) |
| `instance_type`, `network`, AMI | new endpoint config: `down` then deploy in M1a (spec 4), with the outage shown |
| `idle` | runtime change through Application Auto Scaling |
| `model_files` | new weights prefix contents and file list, so a new Model (M1a: recreate the IC) |
| `[invoke]`, `template` | nothing to apply |

### 7.3 IAM-enforced versus gpubox-enforced

| Rule | Enforced by |
|---|---|
| Which images can be pulled | IAM: `gpubox-runtime`'s ECR scope (DLC accounts and `gpubox/*`). Residuals in 3.6. gpubox also checks the URI. Note that IAM allows *any* DLC repo. Only gpubox's URI check limits `image` to `gpubox/*` (question 12) |
| Digest form, amd64, same region, the contract warnings, CUDA to AMI | gpubox |
| Instance types | gpubox allowlist today. IAM too, with the optional `AllowedInstanceTypes` parameter |
| Network isolation | gpubox. IAM too, with the optional `RequireNetworkIsolation` parameter (`BoolIfExists`) |
| No secrets in env, and the env limits | gpubox (IAM can't see env). AWS validates the limits too [botocore] |
| Deps: no shadowing, wheels only, hashes | gpubox |
| Container code can't write S3 or read secrets | IAM: `gpubox-runtime` (M0 (h)) |
| Consent covers every field | gpubox: the plan hash. MFA on the operator role, or P6, makes it a boundary (spec 7, [pd]) |

## 8. Roadmap fit

### 8.1 M1b own-code block (now; the human's order [pd])

1. **`init --blank`, plus the v2 loader and writer.** v1 still loads. This adds `[code]`, `[env]`, `startup_timeout`, `[invoke]` and `model_files`. `engine` accepts `ray` only. `tei` and `vllm` are reserved, with "lands with template breadth". `init <model-id>` for a model with no preset falls back to the `--blank` skeleton with `model` set (no new template, so the breadth gate doesn't block it). **Done in part 2026-10-13:** `init <model-id>` writes the `--blank` skeleton for every model, and the v1 loader takes `[invoke]` and `task` (`template` is provenance only).
2. **Vendored deps,** built locally: `gpubox.lock` and the `deps` channel (section 4). This needs spike A ($0) first and spike B to pick the mount.
3. **Ray CUDA on GPU:** family resolution to `ray-cuda` and gpu-3-1 from the lock. Spike E runs vendored `diffusers` under isolation on GPU.

Then, as decided: `idle on|off` and `doctor`. `doctor` also reports the bootstrap version, isolation support and image-pull scope.

Then network isolation as a tested option (`network = "isolated"`, spike B, hosting spikes 7 and 13 [host]).

Then, as proposed (question 4): `image =` and `gpubox init --image <uri>` (or `deploy --image`) with bootstrap 0.7 (3.5, 3.6), behind spike C, with the weights at `/opt/ml/model` (3.3). It isn't template breadth, so the interview gate doesn't block it (opinion). It is the human's literal ask: "allow user to specify container".

### 8.2 Later

| Item | When |
|---|---|
| TEI and vLLM presets (`engine = "tei"`/`"vllm"`), more templates | after 8 interviews [pd] |
| `max_instances`, `[invoke] stream`, Bedrock foundation models | M2 |
| `s3://` weight sources, adapters as native adapter ICs [sm-ics] | on a user ask (question 10) |
| CodeBuild builds, `system_packages`, the HTTP-contract shim | v1.1, opt-in (3.8) |
| An HF `handler.py` (`EndpointHandler`) adapter on the Ray engine | later (opinion). The OSS lens's count was refuted: there are a few hundred GitHub `handler.py` files with `class EndpointHandler`, and at least 138 Hub repos tagged `endpoints-template` [oss-lens] |
| EKS mapping of these keys (2.2) | M4 gate |
| Bedrock Custom Model Import | when LLM fine-tuning is built, else v1.1 [pd] |

### 8.3 Effect on Part B Task 16 (docs only)

Task 16 makes the docs match M1a's code (the Part B plan, Task 16). This proposal changes none of that code. Task 16 should:
- **Document v1 as built.** Add one line in interfaces 5.2: "v2 is proposed in `research/2026-10-12-deployment-spec.md`; not built". Don't spec v2 there before the human approves.
- **State M1a's real behavior.** The hero pip-installs `code/requirements.txt` from PyPI at every wake, needs egress, and exits if pip fails [ray-entry][ray-serve]. So the skill and docs promise no isolation.
- **Reword interfaces 6.1–6.3** for the generic invoke page: `playground.json` supplies route, an optional `input_schema` and examples. Per-template views are test fixtures only [pd].
- **Keep `skills/gpubox-deploy/SKILL.md` to M1a.** `init <model-id>` and the hero only. No `--blank`, `image` or isolation.
- **List this doc** in `docs/README.md` with the other research.

### 8.4 Effect on M1c (training)

Training reuses the same pieces, with no new spec concepts:
- `[code].requirements`, then `gpubox.lock`, then a vendored `deps` channel built per training image. Training images are Python 3.12 [ft], and S1 proved a deps channel offline under isolation (`ft/s1.json`).
- `[env]`.
- `network = "isolated"`, the training default [ft].
- The engine catalog, with a `sagemaker-training` section in `engines.lock.json` (opinion).
- `image` later.

The `[train]` table sketched in the fine-tuning doc [ft] sits beside these keys.

## 9. Spikes

Every AWS spike follows the same rules (working rules, `docs/verification.md`):
- it runs in <test-account>
- it's tagged `gpubox:app=test-<run>`. The harness creates it, and the reaper tears it down with a verify sweep
- nothing is public
- endpoints are deleted right after each test, so there's no idle tail.

Prices are us-east-1 static rates: ml.c6i.xlarge $0.204/h and ml.g6.xlarge $1.1267/h (interfaces 5.8).

| # | Question | Setup | Cost | Pass criteria |
|---|---|---|---|---|
| A | What is inside the pinned Ray images? | **Local only, no AWS account.** Pull the pinned CPU and CUDA digests anonymously from public ECR [ecr-pub]. Run `python -V`, `ldd --version`, `pip freeze`, `python -c "import cv2"`, and check for `sitecustomize` and a writable site-packages | $0 | Digest equals `engines.lock.json`. Python, glibc (giving the platform tag) and the freeze hash are recorded per digest, and the freeze matches `docker/ray/uv.lock` [ray-uvlock]. The `cv2` result is recorded |
| B | Do vendored deps serve on a Ray CPU IC under network isolation, and how should they mount? | GLiNER2 hero, bundle without `code/requirements.txt`. Variant 1: `deps` tree as a Gzip AMDS channel plus `PYTHONPATH`. Variant 2: a wheelhouse `S3Prefix` channel plus a generated `--no-index` `code/requirements.txt`. `EnableNetworkIsolation` on the Model and the endpoint config, 20 env entries, `startup_timeout` 600 s, as the operator role. Then one mismatched-isolation create | ~$0.15 | Both variants, or one, serve 200 with the same body as M1a. No PyPI access in the logs. In-container probes: no credentials, DNS fails. Exec bits and a `.pth` probe are recorded. IC start time is compared with M0 (a)'s 199 s. Env above 16 entries is accepted (the 16-vs-100 doc conflict [sm-icc]). The mismatch result is recorded [sm-mech-v]. Nothing left |
| C | Does an own image work end to end with the scoped grant? | Build a ~100 MB `python:3.13-slim` image locally with a 40-line stdlib server (8080, `/ping`, `/invocations` echoing sizes). The harness creates `gpubox/test-byoc-<run>` and pushes. A test stack carries the 0.7 `PullOwnImages` and `ReadOwnImages`. Plan by tag, with `model` set and no `[code].dir`, so the weights are the primary `S3Prefix` `ModelDataSource` at `/opt/ml/model` (3.3), with `DataCacheConfig` on. Variant: `USER 1000` with `EXPOSE 7860`. Also a Model pointing at a repo outside `gpubox/*` | ~$0.15, ECR under $0.01 | Plan pins the digest, reading the config blob with `GetDownloadUrlForLayer`. The IC serves, and the server lists the staged files under `/opt/ml/model`. Whether `CreateInferenceComponent` accepts `DataCacheConfig` here is recorded. `DescribeInferenceComponent` digest readback is recorded. The foreign repo is denied, and its error text and time spent `Creating` are recorded for the classifier. Bodies of 6,291,456 B, 6,291,457 B and 20 MB settle the payload limit [sm-inv][sm-adapt]. The non-root result is recorded. The reaper deletes the repo too, and the harness gains ECR repos in its sweep |
| D | Do the proposed IAM guards behave as designed? | IAM policy simulator on the 0.7 template, like `test_t2_scaling_iam.py`: `RequireNetworkIsolation` with the field true, false and omitted. Then `AllowedInstanceTypes`. Then the `ReadOwnImages` scope | $0 | Omitted and false are denied, true is allowed. Off-list instance types are denied. ECR reads outside `gpubox/*` are denied |
| E | Ray CUDA with vendored GPU deps under isolation | SD 1.5 on ml.g6.xlarge with gpu-3-1, `diffusers` vendored (hosting spike 13, GPU half [host]). Optional: an own CUDA image to test the `NVIDIA_REQUIRE_CUDA` AMI pick | ~$0.60–1.20. The endpoint can take 27 min for capacity (M0 (e)) | Serves a PNG with no pip at wake. The AMI is chosen as 3.7 predicts. Nothing left |
| F | Later, only if builds are approved: CodeBuild time and storage for a Ray-CUDA-derived image | A static `gpubox-build` project with one `dnf install` | ~$0.30–0.60, plus storage until deletion | Minutes and GB are recorded against the 10–20 min estimate [host]. The operator can't override the buildspec, image, type or role |

A to D cost about $0.30 in all. E runs when M1b reaches Ray CUDA.

### 9.1 Results of spikes A–D (2026-10-12)

All four passed for about $0.11 (cap $1). Evidence and the full write-up are in `docs/spikes/2026-10-12-ds-spikes-results.md` and `docs/spikes/ds/` on branch `ds-spikes` (they reach main when that branch merges). The design holds. These are the corrections and the facts M1b's plan needs:

**Corrections:**
1. **Isolated inference containers do get credentials (B).** Both the Ray DLC and an own image reached the credentials endpoint and got the `gpubox-runtime` role's temporary credentials. There was no DNS and no route out, so "no egress" holds, but "no credentials" doesn't. User docs, plan output and SKILL.md must say "no egress", never "no credentials". The residual: code in the container can read every app's artifacts with those credentials only through the channels SageMaker mounted (no route to S3). But it could still put the credentials themselves in a reply. Question 14 asks about a per-app runtime role.
   - **Built (task-endpoints Tasks 10, 13 and 15, `target.isolated_for`):** every engine deployment (vLLM, TEI) and every Ray catalog app with no `app/code/requirements.txt` is network isolated. It has `EnableNetworkIsolation` on the Model and the endpoint config, and `HF_HUB_OFFLINE=1`, so nothing tries to fetch. `render.lint` refuses an engine deployment without it. A `custom` app, and an app that installs packages at start, keeps the network. Plan, consent and SKILL.md say `network isolated (no egress)`, as this correction asks. The containers still get the runtime role's credentials.
2. **The 6 MiB request limit isn't enforced on IC endpoints (C).** Bodies of 6,291,457 B and 20 MB returned 200. gpubox should warn above 6 MiB, not refuse, and promise neither way. The real ceiling wasn't measured.
3. **Other AWS DLCs through `image` (question 12) need operator ECR reads on the DLC accounts (D).** 0.7 doesn't have them: reads outside `gpubox/*` are denied, including account 763104351884. The alternative is to require a digest and skip the image-config checks.

**Facts for M1b:**
- **Vendoring (A):** both pinned Ray images run Python 3.13.12 on glibc 2.34, so the vendor target is `manylinux_2_34_x86_64`. The constraints file is the image's measured `pip freeze` per digest, not the DLC repo's `uv.lock`, because 3 packages are installed outside it.
  - Drop `bin/` from a `uv --target` tree, since its shebangs point at this host's interpreter.
  - pip's `--platform` needs every manylinux tag spelled out.
  - `import cv2` is broken in both images (`libxcb.so.1`). A vendored `opencv-python-headless` fixes it.
- **Mounting deps (B):** a Gzip `deps` tree on an extra data channel plus `PYTHONPATH` served in 225.6 s. An offline wheelhouse plus a generated `--no-index` requirements file served in 215.0 s. Exec bits survive, `.pth` files aren't processed, and 20 env entries were accepted.
  - An IC whose Model and endpoint config disagree on isolation fails at once with a `ValidationException`.
- **Own images (C):**
  - Plan by tag works as the operator, through `GetDownloadUrlForLayer`.
  - An index (manifest-list) digest is accepted.
  - A non-root `USER 1000` / `EXPOSE 7860` image serves.
  - A foreign repo is denied at plan, and `CreateModel` refuses it in 0.6 s without billing.
- **Receipts:** `DescribeInferenceComponent` returns no container, so there's no `DeployedImage`. Receipts read the digest from `DescribeModel`.
- **Weights as the primary source (C):** with the weights at `/opt/ml/model`, `DataCacheConfig` is accepted when there are no extra data channels. `/opt/ml/model` is **writable** for root containers on ICs, so section 3.3's "read-only" is wrong. gpubox must not rely on it.
- **IAM guards (D):** the simulator and real calls agree:
  - isolation false or omitted is denied
  - off-list and mixed instance types are denied
  - neither role can push or delete images.
- **Teardown speed:** deleting ICs one at a time takes about 2.5 min each while the endpoint bills. M1b's `down` should delete them in parallel.

## 10. Questions for the human

1. Adopt `gpubox.toml` v2 as the M1b format? v1 still loads, and `init` writes v2.
2. Build vendored deps on the user's machine instead of the Processing stager? That's no billed job and no processing quota. Packages with no wheel then stop plan.
3. If spike B fails the vendored tree, may the fallback run an *offline* pip at wake (no PyPI, seconds per wake)? It relaxes "nothing runs pip on wake".
4. Own images (`image =`): add them in M1b after network isolation (same-account `gpubox/*` ECR repos, bootstrap 0.7), or wait for v1.1?
5. Image builds (CodeBuild, `system_packages`): later as a v1.1 opt-in, or never?
6. Secrets: none in containers in v2, with per-request secrets from your own script. Agree? Or design one of the two exceptions in section 5 now?
7. Make `network = "isolated"` the default once spike B passes? And for `image` deployments in any case? gpubox stages the weights, and an own image's code otherwise holds credentials that read the whole bucket (3.6 residual 4).
8. `template` becomes provenance only. Agree?
9. Bedrock: keep `target = "bedrock"` as v1's provider target (a model Bedrock already hosts, through `models.json` or `[bedrock] model_id`, with nothing deployed)? And make Custom Model Import a separate `target = "bedrock-import"` that needs a third bootstrap role, `gpubox-import` (3.6 residual 5)? (Critic change: the draft had `target = "bedrock"` plus `model` mean an import, which would turn a v1 no-resource config into a billed import.)
10. Weight sources beyond the Hub (`s3://`, a local directory, LoRA adapters): wait for a user ask?
11. Run spikes A to D now (about $0.30, including an ECR repo created and deleted in <test-account>)? E would run when M1b reaches Ray CUDA.
12. Should `image` also accept AWS DLCs that aren't in `engines.lock.json` (for example DJL LMI or the PyTorch inference DLC), by digest and unsupported? IAM already allows those pulls (`PullDlcImages`). It gives "specify a container" without Docker, but brings back images the hosting review cut [pd].
13. "Host any model" meets a 3-type allowlist (ml.c6i.xlarge, ml.c7i.xlarge, ml.g6.xlarge with one 24 GB L4, interfaces 5.8). Widen it for own images, for example with larger-memory GPU types, or keep it until a user asks?
14. (new, from spike B) Isolated containers still hold `gpubox-runtime` credentials, which can read every app's artifacts. Should own-image deployments get a per-app runtime role, scoped to that app's prefixes? The cost is that the operator needs `iam:CreateRole`/`PutRolePolicy`/`PassRole`, limited to a `gpubox-runtime-*` path with a permissions boundary. Or keep one runtime role and document the residual? Recommendation (opinion): keep one role in M1b, since isolation leaves no route out. Revisit before own images run code the user didn't write. **Decided (human, 2026-10-12):** keep one runtime role in M1b and document the residual. Revisit before own images run code the user didn't write.

## 11. Sources

**Hugging Face**
- [hf-cfg] https://huggingface.co/docs/hub/spaces-config-reference
- [hf-deps] https://huggingface.co/docs/hub/spaces-dependencies
- [hf-docker] https://huggingface.co/docs/hub/spaces-sdks-docker
- [hf-ovw] https://huggingface.co/docs/hub/spaces-overview
- [hf-api] https://huggingface.co/docs/huggingface_hub/package_reference/hf_api (checked against the huggingface_hub 2.2.0 source by the hosted-surfaces verifier. The critic read `HfApi.create_inference_endpoint` in gpubox's `.venv`: `name`, `repository`, `framework`, `accelerator`, `instance_size`, `instance_type`, `region` and `vendor` have no default)
- [hf-gguf] https://huggingface.co/api/models/Qwen/Qwen3-4B-GGUF (read 2026-10-12: only `.gguf` weight files, so `ship/weights.py` `select` keeps none)
- [hf-env] https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables (`HF_HUB_OFFLINE`, not re-read today, unverified)
- [ie-custom] https://huggingface.co/docs/inference-endpoints/engines/custom_container
- [ie-handler] https://huggingface.co/docs/inference-endpoints/guides/custom_handler
- [ie-vllm] https://huggingface.co/docs/inference-endpoints/engines/vllm
- [ie-cfg] https://huggingface.co/docs/inference-endpoints/guides/configuration
- [ie-sec] https://huggingface.co/docs/inference-endpoints/security

**Amazon SageMaker**
- [sm-cd] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ContainerDefinition.html
- [sm-cm] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateModel.html
- [sm-pv] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ProductionVariant.html
- [sm-ics] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentSpecification.html
- [sm-icc] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentContainerSpecification.html
- [sm-icsp] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentStartupParameters.html
- [sm-icsum] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentContainerSpecificationSummary.html
- [sm-amds] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_AdditionalModelDataSource.html
- [sm-s3mds] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_S3ModelDataSource.html
- [sm-describe] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeModel.html
- [sm-uncompressed] https://docs.aws.amazon.com/sagemaker/latest/dg/large-model-inference-uncompressed.html (read 2026-10-12 by the critic: an `S3Prefix` `ModelDataSource` with `CompressionType None` is downloaded to `/opt/ml/model`)
- [sm-toolkit-env] https://github.com/aws/sagemaker-inference-toolkit/blob/master/src/sagemaker_inference/parameters.py (read 2026-10-12: `SAGEMAKER_PROGRAM`, `SAGEMAKER_MODEL_SERVER_WORKERS`, `SAGEMAKER_MODEL_SERVER_TIMEOUT` and others)
- [sm-byoc] https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html
- [sm-adapt] https://docs.aws.amazon.com/sagemaker/latest/dg/adapt-inference-container.html
- [sm-opts] https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model-options.html
- [sm-inv] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html
- [sm-invs] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpointWithResponseStream.html
- [sm-priv] https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-containers-inference-private.html
- [sm-iso] https://docs.aws.amazon.com/sagemaker/latest/dg/mkt-algo-model-internet-free.html
- [sm-iam-iso] https://docs.aws.amazon.com/sagemaker/latest/dg/security_iam_id-based-policy-examples.html#sagemaker-condition-isolation
- [sm-pipe-trouble] https://docs.aws.amazon.com/sagemaker/latest/dg/inference-pipeline-troubleshoot.html
- [sm-lmi] https://docs.aws.amazon.com/sagemaker/latest/dg/large-model-inference-hosting.html
- [sm-svcref] https://servicereference.us-east-1.amazonaws.com/v1/sagemaker/sagemaker.json
- [sm-mech-v] The sagemaker-mechanics lens and its verification (2026-10-12, this workflow). It covers the IC-endpoint gaps it marked unverified: index digests, isolation matching outside Studio (https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-deploy-models.html) and per-app roles.
- [botocore] botocore 1.43.111 service models in gpubox's `.venv`, read 2026-10-12: `ContainerDefinition`, `CreateModel`, `CreateEndpointConfig` and `CreateInferenceComponent`/`UpdateInferenceComponent` members. `EnvironmentMap` max 100, key pattern and 1024 limits. `InvokeEndpoint` `Body` max 6291456. ECR `ImageDetail`. The `InferenceAmiVersion` enum.

**AWS Deep Learning Containers (Ray)**
- [ray-sm] https://github.com/aws/deep-learning-containers/blob/main/docs/ray/deployment/sagemaker.md
- [ray-entry] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_entrypoint.sh (read 2026-10-12)
- [ray-serve] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_serve.py (read 2026-10-12: `pip install -r`, CodeArtifact, `sys.exit(1)`)
- [ray-docker] https://github.com/aws/deep-learning-containers/blob/main/docker/ray/Dockerfile.cuda (read 2026-10-12: `uv sync --frozen`, the label, ENTRYPOINT and CMD)
- [ray-pyproject] https://github.com/aws/deep-learning-containers/blob/main/docker/ray/pyproject.toml
- [ray-uvlock] https://github.com/aws/deep-learning-containers/blob/main/docker/ray/uv.lock
- [ray-proxy] https://github.com/ray-project/ray/blob/ray-2.59.0/python/ray/serve/_private/proxy_router.py
- [ray-rtenv] https://docs.ray.io/en/latest/ray-core/handling-dependencies.html
- [ecr-pub] Public ECR manifests and config at the pinned digests, measured by the sagemaker-mechanics verifier on 2026-10-12: https://public.ecr.aws/v2/deep-learning-containers/ray/manifests/sha256:1034b43dc77db55e45752be37ba487e1feb0d4ed7c5ab700ed28dded9aa4cb2d and .../sha256:751de62bdcd8e76b39452dd5ef5bd3eb165ce9f22b202cb78378fc4d1ff1e343

**Bedrock**
- [cmi] https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html
- [cmi-api] https://docs.aws.amazon.com/bedrock/latest/APIReference/API_CreateModelImportJob.html
- [cmi-invoke] https://docs.aws.amazon.com/bedrock/latest/userguide/invoke-imported-model.html (read 2026-10-12)
- [br-getimp] https://docs.aws.amazon.com/bedrock/latest/APIReference/API_GetImportedModel.html (read 2026-10-12: `modelIdentifier` takes a name or an ARN)
- [br-invoke] https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html (read 2026-10-12)
- [br-role] https://docs.aws.amazon.com/bedrock/latest/userguide/model-import-iam-role.html (read 2026-10-12 by the critic: the import service role trusts bedrock.amazonaws.com, with `aws:SourceAccount` and `aws:SourceArn` conditions, and reads the model files in S3). botocore 1.43.111 lists `roleArn` as required on `CreateModelImportJob`

**ECR, IAM and CodeBuild**
- [ecr-repo-policy] https://docs.aws.amazon.com/AmazonECR/latest/userguide/repository-policy-examples.html
- [ecr-ptc] https://docs.aws.amazon.com/AmazonECR/latest/userguide/pull-through-cache.html
- [ecr-ptc-iam] https://docs.aws.amazon.com/AmazonECR/latest/userguide/pull-through-cache-iam.html
- [ecr-blob] https://docs.aws.amazon.com/AmazonECR/latest/userguide/blob-mounting.html
- [ecr-price] https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonECR/current/us-east-1/index.json
- [ecs-secrets] https://docs.aws.amazon.com/AmazonECS/latest/developerguide/secrets-envvar-secrets-manager.html
- [cb-env] https://docs.aws.amazon.com/codebuild/latest/APIReference/API_ProjectEnvironment.html
- [cb-keys] https://docs.aws.amazon.com/codebuild/latest/userguide/action-context-keys.html
- [cb-price] https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/CodeBuild/current/us-east-1/index.json
- [kaniko] https://github.com/GoogleContainerTools/kaniko
- [crane] https://github.com/google/go-containerregistry/blob/main/cmd/crane/doc/crane_append.md and https://github.com/google/go-containerregistry/blob/main/cmd/crane/doc/crane_mutate.md
- [nv-req] https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html

**Packaging and Python**
- [truss-cfg] https://github.com/basetenlabs/truss/blob/main/truss/base/truss_config.py
- [truss-server] https://docs.baseten.co/development/model/custom-server
- [truss-impl] https://docs.baseten.co/development/model/implementation
- [cog] https://cog.run/yaml/
- [cog-http] https://github.com/replicate/cog/blob/main/docs/http.md
- [rep-secret] https://replicate.com/docs/topics/models/secrets
- [bento-build] https://docs.bentoml.com/en/latest/reference/bentoml/bento-build-options.html
- [modal-img] https://modal.com/docs/guide/images
- [modal-exist] https://modal.com/docs/guide/existing-images
- [modal-cold] https://modal.com/docs/guide/cold-start
- [kserve-multi] https://kserve.github.io/website/docs/model-serving/storage/multiple-storage-uris
- [dstack] https://dstack.ai/docs/concepts/services/
- [sky] https://docs.skypilot.ai/en/latest/reference/yaml-spec.html
- [pep751] https://peps.python.org/pep-0751/
- [pip-lock] https://pip.pypa.io/en/stable/cli/pip_lock/
- [pip-req] https://pip.pypa.io/en/stable/reference/requirements-file-format/ (read 2026-10-12: `--no-index`, `--find-links`, `--only-binary` and `--require-hashes` are supported)
- [pip-install] https://pip.pypa.io/en/stable/cli/pip_install/ (read 2026-10-12: `--target` with `--platform` and `--python-version`)
- [uv-lambda] https://docs.astral.sh/uv/guides/integration/aws-lambda (via Context7, 2026-10-12)
- [uv-res] https://docs.astral.sh/uv/concepts/resolution (via Context7, 2026-10-12)
- [py-site] https://docs.python.org/3/library/site.html
- [oss-lens] The oss-packaging lens and its verification (2026-10-12, this workflow). It covers the cog.yaml sample, the EndpointHandler counts, the opencv note, and main being the v1.5 source commit.

**Local evidence**
- [pd] `docs/product-decisions.md`
- [host] `docs/research/2026-10-11-sagemaker-hosting-options.md`
- [ft] `docs/research/2026-10-12-finetuning-options.md`
- spec: `docs/specs/2026-10-11-gpubox-design.md`
- interfaces: `docs/specs/2026-10-11-gpubox-interfaces.md`
- M0: `docs/spikes/2026-10-11-m0-results.md`
- `ft/s1.json`: `.worktrees/ft-spikes/docs/spikes/ft/s1.json`
- Code on `m1a-part-b`, under `.worktrees/m1a-part-b/src/gpubox/`: `config.py`, `engines.lock.json`, `targets/sagemaker/render.py`, `targets/sagemaker/images.py`, `ship/bundle.py`, `snippets.py`, `bootstrap/gpubox.yaml`, `templates/apps/gliner2/`
- The Part B plan: `docs/plans/2026-10-11-m1a-part-b-sagemaker.md` (Task 16)

## 12. Critic pass (2026-10-12)

A critic read the whole doc against the code on `m1a-part-b`, the specs, product-decisions and AWS docs, then applied every high and medium fix in place. Low findings and decisions stay open below.

### 12.1 What the user must type, per start mode

| Start | Before this pass | After | HF for comparison |
|---|---|---|---|
| Hub model ID | 1 CLI argument, but only GLiNER2 had a preset. Any other ID was undefined | 1 CLI argument for any ungated model. Without a preset, the user then edits `app/deployment.py` (the skeleton) | HF IE's API has 8 parameters with no default: name, repository, framework, accelerator, instance_size, instance_type, region and vendor [hf-api]. Its UI supplies them |
| Own code | `init --blank`, with 0 keys on CPU and `instance_type` on GPU, plus an empty `[code]` header | the same, with no `[code]` header | Spaces: `sdk` in the README block, with `app_file` [hf-cfg] |
| Own container | 4 or 5 keys by hand, one of them `deployment`, whose random suffix only `init` makes (interfaces 5.7). Not doable | 1 CLI argument: `init --image <uri>`. `model` and `[env]` are optional | HF IE custom image: `url`, `port` and `health_route` [hf-api]. Spaces Docker: `sdk: docker`, with `app_port` defaulting to 7860 [hf-cfg] |

The loader needs four keys in the written file: `v`, `deployment`, `app`, and one of `engine` or `image`. `target` now defaults to `sagemaker`, while v1's loader requires it (`config.py`).

### 12.2 Findings and what changed

Categories: (a) not simple enough, (b) too specific, (c) security or private-only, (d) won't work on SageMaker ICs as written. Also (e) inconsistent with the specs or decisions, and (f) a missing start mode or field.

| # | Sev | Cat | Section | Finding | Fix (applied) |
|---|---|---|---|---|---|
| 1 | high | a, f | 1, 2.4 | Start 3 had no command, and `deployment` can't be written by hand | `gpubox init --image <uri> [--model <id>]` and `deploy --image <uri>` |
| 2 | high | b, f | 2.1–2.4 | The default weight selection (`ship/weights.py`) drops `.gguf`, `.onnx`, `.h5`, `.msgpack` and `.tflite`. A GGUF-only repo such as Qwen/Qwen3-4B-GGUF stages no weights [hf-gguf], so an own llama.cpp or ONNX image can't get its model | `model_files` globs (like Spaces' `preload_from_hub` file lists [hf-cfg]). Without them, plan stops and names the formats it found |
| 3 | medium | e, c | 2.1–2.7, 6.3, 7.1, Q9 | `target = "bedrock"` plus `model` was redefined as Custom Model Import. In v1 the same file means a provider deployment through `models.json` that creates nothing (interfaces 8). The file would have turned into a billed import | `bedrock` keeps its v1 meaning. The import is a separate `bedrock-import` target |
| 4 | medium | d, f | 2.2, 3.3, spike C | `image` plus `model` with no `[code]` put the weights only in an AMDS channel, with no primary `ModelDataSource`. AWS describes AMDS as data "in addition to" `ModelDataSource` [sm-amds], and the weights were away from `/opt/ml/model`, where SageMaker-compatible servers look | With no code bundle, the weights are the primary `S3Prefix` source at `/opt/ml/model` [sm-uncompressed]. Spike C checks this on an IC, along with `DataCacheConfig` |
| 5 | medium | b | 2.1, 2.2, 2.4, 2.7, 6.2, 6.3 | `[invoke].route` gave a key to gpubox's Ray convention as if it were path routing. SageMaker has only `/invocations` [sm-byoc] | The raw `[invoke].custom_attributes` (at most 1024 characters [sm-inv]). `--route` stays as sugar |
| 6 | medium | b | 2.3 | Reserving `SAGEMAKER_*` and `PYTHONPATH` for every runtime blocked the usual knobs of SageMaker-compatible servers in own images [sm-toolkit-env]. `RAYSERVE_BACKEND_URL` wasn't reserved for Ray [ray-serve] | Reservations are scoped by runtime |
| 7 | medium | c | 5 | The secret-file exception said agents can't read the secret. But `gpubox-runtime` reads the whole bucket (`bootstrap/gpubox.yaml`), so with an open network every app's container can read every app's secrets. And the operator can mount any prefix in a new Model and log it | The limits are stated, and the exception requires `isolated` |
| 8 | medium | c | 3.6 | An own image on an open network holds runtime credentials that read every app's artifacts, and it has egress [sm-iso]. The doc didn't say so | Residual 4, a plan warning, and question 7 extended |
| 9 | medium | c, e | 3.6 | `ReadOwnImages` includes `GetDownloadUrlForLayer`, so the operator, and an agent using it, can download whole images. Under P6, plan runs as the agent's plan-only profile, which would need these reads | Residual 3. The config read is best effort |
| 10 | medium | c, e | 1, 3.6 | Custom Model Import needs a service role trusted by bedrock.amazonaws.com (`roleArn` is required [br-role][botocore]). That's a third role, against "one stack, two roles" [pd] | Residual 5, listed as a change to a decided item |
| 11 | medium | e | 1 | "One proposed change to a decided item" undercounted. The runtime role's pull scope (spec 7: DLC registries only) and the third role are changes too | All three are listed |
| 12 | medium | f | 1, 2.4, 8.1 | `init <model-id>` was undefined for models with no preset, which today means every model but GLiNER2 | Falls back to the `--blank` skeleton with `model` set. This adds no template |
| 13 | medium | a | 2.1–2.4 | The examples needed an empty `[code]` header. The requirements default ("beside `gpubox.toml`") broke when `[code].dir` is your repo. Auto-detecting requirements with `image` would refuse a repo whose `requirements.txt` builds the image | `[code]` is optional, the entrypoint defaults to `deployment:app`, requirements are searched in order and never auto-detected with `image`, and paths are relative to `gpubox.toml` |

### 12.3 Left open (low, not applied)

- **`startup_timeout` with two timeouts (d).** It sets both IC timeouts, the download and then the health check, each 60–3600 s [sm-icsp]. If they run back to back, a healthy but slow start can outlast gpubox's "timeout + 5 min" deadline (interfaces 5.9, `reconcile` in `render.py`). Consent's cost bound then understates. Options: set the deadline to the sum plus 5 min, or have spike B measure.
- **Secret value lint (c).** `SECRET_VALUE` catches only `hf_` and `AKIA`/`ASIA` values (`render.py`). Add `sk-`, `ghp_`, `github_pat_`, `xox[bp]-` and `-----BEGIN`.
- **Per-request secrets in snippets (c).** Generated scripts should read a secret from env, never inline it from `[invoke].example`, which lives in a git-tracked app directory. gpubox should never log request bodies.
- **App directory listing (e).** Interfaces 5.1 lists `app/`, `gpubox.toml` and `playground.json`. v2 adds `requirements.txt`, `gpubox.lock` and `examples/`. Record this when v2 is approved, not in Task 16.
- **`gpu_ami` (b)** is a SageMaker enum in the user's file. It's kept as an escape hatch for own GPU images only.
- **New questions:** 12 (AWS DLCs outside the lock through `image`) and 13 (a 3-type allowlist against "host any model"). Questions 7 and 9 are reworded.

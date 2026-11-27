# Engines: what gpubox deploys today

- gpubox deploys any Hugging Face model the person's login can read (public, gated once they have access, or
  private). It needs safetensors or PyTorch weights, and runs on a private SageMaker endpoint in any AWS region.

## Pick a model that fits

When you suggest the model, size it before you plan:

- Weights in bf16 or fp16 take about 2 GB for every billion parameters. The Hub's file list gives the real figure.
  `gpubox init --json` lists the file names it found (`files`), not their sizes. Read the sizes from the model's
  Hub page when the parameter count is not in its name.
- The instance needs more total GPU memory than the weights, with room for the KV cache: leave about a third
  free. An 8B model (about 16 GB) fits one 24 GB GPU. A 32B model (about 65 GB) needs several, and gpubox splits
  it across the instance's GPUs itself (the plan's `layout:` line says how).
- Prefer a model anyone can download. `init --json` reports `"gated": true` when the owner must grant access first:
  tell the person, because nothing can deploy until the owner grants it.
- `gpubox recommend --dir <dir> --json` ranks types with no AWS call, so use it when the person has not named one,
  and for the rate before the account exists. It ranks a vLLM model on GPU types too. `fit_evidence` is `estimate`
  and `plan` still decides. It ranks nothing for your own image (`rows: []` with a note). `gpubox plan` refuses a
  type the model does not fit and says so.
- Every new v 3 deployment is network isolated (no egress) unless `gpubox.toml` sets `network = "open"` (plan warns what
  it opens). A v 1 or v 2 custom app keeps the network until `gpubox init --upgrade` moves it to v 3. An isolated
  container still holds the runtime role's credentials: say "no egress", never "no credentials".
- **What a deployment answers: the task picks the API, never the model.** `init` reads the Hub's task and the repo's own
  files, and writes `task` in `gpubox.toml`. Each task has one contract of standard routes, and `plan` shows them:
  OpenAI's `/v1/...` for chat, completions, embeddings, transcription and speech. Cohere's `/v1/rerank` and vLLM's
  `/v2/rerank`. TEI's `/embed`, `/rerank` and more. Hugging Face's `/pipeline/<task>`. Open Inference V2 for tensors.
  `/predict` for your own code. gpubox's jobs protocol for video and image generation.
- **The task and the goal pick the engine:**
  - vLLM on a GPU: chat, completions, vision chat, and LLM embedders and rerankers (continuous batching, token
    streaming). A small chat or completion model also runs on a Graviton CPU, slower ([the instance
    type](deploy-details.md#the-instance-type)).
  - vLLM on a GPU: speech to text that needs a GPU (a GPU instance or goal, or weights over about 400 MB). A CPU
    copy runs them in float32, too slow.
  - Ray on a GPU: speech to text that needs a GPU and that vLLM does not transcribe. A plan note says why.
  - TEI: encoder embeddings, rerankers and classifiers, on CPU. It uses a GPU with `[scale] goal = "latency"` or
    `"throughput"`, or when one full-length input takes over about 50 s on a CPU copy (a plan note says why). If goal
    `cost` or a CPU `instance_type` keeps it on CPU, plan warns `tei-input-too-slow` with the length that fits.
  - gpubox's Ray contract runtime: the other tasks. Your own Ray app: `task = "custom"`.
  - SGLang on a GPU: videos and images (text to video, image to video, text to image), when it runs the repo's pipeline
    itself. Its calls are jobs ([video and image generation](diffusion.md)).
- On EKS, AWS's Ray LLM image (Ray Serve LLM 2.58.0 over vLLM 0.26.0, CUDA 13.0) runs chat and completion models, with
  the same OpenAI routes. GPU nodes need an NVIDIA driver of 580 or later. Embeddings, rerankers and TEI stay
  SageMaker's ([EKS](eks.md)).
- An `auto_map` repo (its own model code) passes plan on TEI when TEI lists its `model_type`. TEI then runs its own
  implementation, not the repo's. Read a TEI start failure on such a repo as that mismatch: pick another model, or
  `gpubox init <model> --custom` with your own code.
- `trust_remote_code = true` (top level in `gpubox.toml`) lets a Ray app run the repo's own code: the task's Ray app
  (plan then takes it over a refusing engine) or `task = "custom"`. `gpubox init <model> --trust-remote-code` writes the
  key and the task's Ray app. The code runs with the deployment's role, so it is **the person's call**. Ask. Never set
  it yourself. It bills nothing extra.
- Plan's first warning, `runs-repo-code`, names each `.py` that runs and the pinned sha. `repo-requirements` means the
  repo lists packages: copy what its code imports into `requirements.txt` beside `gpubox.toml`.
- Plan refuses the key with an engine or `image` (`bad-config`), and when `model_files` drops a module
  (`remote-code-missing`).
- When TEI or vLLM implements the model's type itself, init leaves the key out (`trust-remote-code-unused`): that engine
  runs its own code, not the repo's. To run the repo's, add `engine = "ray"` and the key.
- **One exception, vLLM only:** a repo whose `config.json` names its own config class (`AutoConfig` in `auto_map`)
  cannot run on vLLM at all, however well vLLM lists the architecture. vLLM has to import that config class before
  it can read `config.json`, and an engine deployment stages no `.py`. Plan refuses it (`remote-code`) and the fix is
  a Ray app: `--custom --trust-remote-code`. Measured 2026-11-22, before the refusal existed: 19 minutes of
  ml.p4d.24xlarge and then "the model did not pass the ping health check". TEI reads `config.json` itself and ignores
  `auto_map`, so the same repo is fine on TEI when TEI implements the model type.
- Code in another repo (`auto_map` naming `org/repo--module.Class`) runs too, with the same key. Init with
  `--trust-remote-code` pins each such repo at its sha in `[code_repos]` (`"org/repo" = "<sha>"`). Plan refuses an
  unpinned repo (`code-repo-unpinned`, the fix gives the sha). It stages only its `.py` files and names the repo, sha
  and files in `runs-repo-code`. It refuses a file name shared with the model's files (`remote-code-clash`). No bill.
- Embeddings and rerankers also have Ray apps, used last: only when TEI and vLLM cannot run the model. (Its own code
  under `trust_remote_code = true`, or a model type neither runs.) A sentence-similarity model then becomes
  `task = "embeddings"`. They serve TEI's routes and bodies (`/embed`, `/rerank`, and `/v1/embeddings` and `/v1/rerank`
  through `gpubox ui`).
- The embeddings app pools as the repo's `modules.json` and Pooling config say (cls, mean, max, weighted mean, last
  token), and applies its `prompts` (`prompt_name`). A repo with neither file gets mean pooling, normalized, and the
  warning `embeddings-pooling-guessed`: check the model card. Other modules (Dense) are `module-unsupported`.
- The rerank app needs a 1-label `*ForSequenceClassification` head (else `head-mismatch`). It scores the tokenizer's
  (query, text) pair. If the card's own template joins the pair into one string, copy it into
  `rerank_template = "question:{query} passage:{text}"` (top level in `gpubox.toml`). A generative reranker needs
  `gpubox init <model> --custom`.
- TEI's routes are TEI-native, one per deployment, no `route=`: `/embed` for embeddings (a similarity is the cosine of
  its vectors), `/similarity` only for a sentence-similarity task, `/embed_sparse`, `/rerank`, `/predict`. They are not
  OpenAI-compatible: over InvokeEndpoint they take TEI's own bodies. Only `gpubox ui`'s `/r/` translates OpenAI
  `/v1/embeddings` and Cohere `/v1/rerank` to them for SDKs. For vLLM's own `/v1/embeddings` on an encoder, set
  `engine = "vllm"` in `gpubox.toml` (a GPU).
- **Each deployment is one model per endpoint unless `[models]` adds engine models to it (below). The default (the
  `demo` preset) is one copy on one instance, scaling to zero when idle: not highly available.** `[scale] preset` in
  `gpubox.toml` changes the instances:
  - `"warm"` keeps 1 instance around the clock.
  - `"auto"` scales `min` to `max` instances (up to 4, `min = 0` scales to zero).
  - `"fixed"` keeps `max` instances around the clock.
  - `[scale] min = N` alone keeps N instances warm (preset auto). Every keep-warm option: [Keep warm](keep-warm.md).
- `[scale] routing` picks which copy gets a request. SageMaker only, and it costs nothing on its own. It has an
  effect only with **two or more copies**. Otherwise plan warns `routing-needs-two-copies`, because the default
  maximum is one copy, then every request goes to that copy.
  - `"least-outstanding"` (default) sends each request to the copy with the fewest in flight. Right for almost
    everything.
  - `"random"` sends each request to a random copy.
  - `"prefix-aware"` sends requests that **start with the same text** to the copy that already holds that text in its
    KV cache. An LLM then skips the work of reading it again. Worth it for a long shared system prompt, a RAG
    preamble, or multi-turn chat. gpubox sets its two parameters for you. It hashes the first 4096 bytes of the
    request. Once a copy has about 1.5x its in-flight target running, the next request goes to a less busy copy.
    Example: `[scale]` with `preset = "auto"`, `max = 3`, `routing = "prefix-aware"`.
- On a multi-GPU type, plan splits the instance between copies and GPUs per copy. The `layout` line says how and why.
  Set `gpus` to change it. Plan's `scale` line says how many copies, and the card prices the most instances.
- With several copies on an instance, it adds copies under load but removes them only when idle. After 15 quiet minutes
  (or `idle_after`), all copies go at once, not one instance at a time as the load falls. On a floor, all copies above
  it go.
- A floor of 1 or more never scales to zero. It bills until `gpubox idle on` (not for a fixed count of 2 or more),
  `gpubox stop` or `gpubox down`. Plan's `scale` line says how long a cold start takes, its `time` line how long this
  deploy takes (an estimate).
- In an update, while a copy runs, it keeps serving where plan's `update` line and its `update-rolling` warning say so.
  SageMaker starts the new version on one more instance (billed about 16 min on CPU, an estimate). Once it passes its
  health check, the calls move to it in one step. If it cannot start, the current one stays serving. A warm window
  the update moved to applies, timed from the failure. gpubox rolls back a new version whose smoke fails.
- With no copy running, the update replaces the inference component and nothing serving goes down. Where plan says
  `update-downtime` for another reason (a failed component, scale to zero never armed, no quota or spare instance for
  the second one, an older stack), the update takes the deployment down for the minutes it names and does not roll
  back. Tell the person before they rely on it for anything that must stay up.
- **Several models on one endpoint (`[models]`, SageMaker only,
  [when](several-models.md)).** To share one GPU instance between engine models (a chat LLM, an embedder and a
  reranker), add up to 3 `[models.<name>]` tables beside the main model. Each has `model`, `revision` (a commit sha) and `task`, and optionally `engine` (vllm, tei
  or sglang), `engine_args`, `gpus`, `model_files` and `partition` (GPU slices, [several-models](several-models.md)).
  `instance_type` is required. A name is lowercase letters, digits
  and `-`, 1 to 31 characters. `gpubox init MODEL --instance-type TYPE --add-model NAME=REPO` (repeatable) writes them
  with pinned revisions.
- Each model gets its own inference component, scaling and smoke. One warm window, idle state and hold cover the whole
  deployment.
- Without its own `scale`, a model has the main model's min and max copies. With one, it scales on its own:
  `scale = "warm"` (a preset, as `[scale] preset`) or `scale = { min = 0, max = 3 }` (`preset`, `min` and `max` only,
  `min` alone means auto). Its copies then follow its own load. `gpubox idle on` sets every model's min to 0 (`idle off`
  back to at least 1). A model's own floor of 1 or more needs the main model's floor too (`idle = "off"`, or
  `[scale] min = 1`), because one endpoint has one idle state.
- What it bills: instances follow the copies by GPUs. They go up to the most of one model's max copies or every model's
  max copies times its GPUs over the instance's, whichever is more. The instance is released only when every model is at
  0 copies. Each model's min copies must fit one instance (`models-dont-fit`). Example: on 8 GPUs, a chat model with
  `gpus = 4` at max 1 and an embedder with `gpus = 4` and `scale = { min = 0, max = 3 }` can bill up to 3 instances.
- The instance bills whole. The card has one line per model (its engine, its GPUs of the instance's, its own copies)
  and one that splits the hourly rate by GPUs, with the unused share. Call one model with `gpubox invoke --model NAME`
  (without it, the main model).
- Plan refuses with a `fix`: `models-dont-fit` (their GPUs add up to more than the instance has: set `gpus`),
  `models-need-gpu` (a CPU type), `models-need-engine` (a model that would need a Ray app: use a pipeline app instead),
  `models-ami-mismatch` and `models-isolation-mismatch` (one endpoint runs one AMI and one network setting). Also
  `models-mode-change` (a live deployment between one model and `[models]`) and `models-endpoint-change` (another
  instance type or routing): for both, `gpubox down`, then deploy. A changed model's inference component is recreated
  while the others serve: no update in place.
- A full copy refuses rather than queues past the 60 s reply cap: TEI answers 429 (`Overloaded`), a Ray app 503, the
  local proxy 429 `proxy-busy` with `Retry-After`. Callers retry with backoff. A batch over a route's limit is the
  engine's own error (TEI: 422), not a retry. Plan's contract shows the limit. So does `GET /r/<deployment>/` in the
  person's `gpubox ui`. `/r/` refuses such a batch first, with 413 `too-many-inputs`, before any paid call.
- Engine settings that depend on the model family go in `[engine_args]` in `gpubox.toml`, from the model card: vLLM's
  tool-call or reasoning parser, `hf_overrides` for an LLM reranker, TEI's pooling. gpubox accepts only the flags on its
  list. Plan and consent show them. A Ray app takes none (`engine-args-for-ray`): its code sets its own.
- A setting that changes the model's outputs stops the plan with `eval-gate-required`, until it runs with
  `--accept-quality-risk`. Those settings are `hf_overrides`, a pooling other than the repo's, a dtype or KV-cache
  dtype. That risk is the person's to take: relay it, and add the flag only when they say so. Consent shows what they
  accepted.
- The flag goes on `gpubox plan` and on `gpubox deploy`. Deploy plans again from its own flags, and without the flag it
  stops with `eval-gate-required` too. The plan it files records the risk, so `gpubox approve` and `gpubox ui` render it
  again with the same risk, and their card shows it.
- `init` and `plan` refuse what would serve wrong answers, each with a `fix`. The codes: `head-mismatch` (the
  weights lack the task's head, so a random one would answer), `pooling-required` and `pooling-unsupported` (an
  embedder whose pooling is unknown or not one the engine runs), and `module-unsupported`. Also
  `engine-args-required` (an LLM reranker without `hf_overrides`), `quantized-needs-vllm`, `remote-code`,
  `tokenizer-needs-sentencepiece`, `task-refused` (with the reason), `model-not-found`, `no-weights` and
  `model-too-large`. Relay the `fix` and stop. For `engine-args-required`,
  read the model card and the engine's docs, then set `[engine_args]` and plan again. Every other refusal (such as
  `architecture-unsupported` or `engine-not-for-task`) carries its own `fix` too: relay it. Video and image models have
  their own ([video and image generation](diffusion.md)).
- A gated or private Hub repo works when the person's own Hugging Face login can read it. Every gpubox process reads
  their `hf auth login`, `gpubox approve` and `gpubox ui` included. `HF_TOKEN` works only if set where those
  run too. Without access, `init` and `plan` refuse `gated-repo` (a private repo: `model-not-found`). Relay the `fix`
  and stop. The person requests access in their browser (a manual approval can take days) and logs in themselves.
- The card's `access:` line names the repo's gating and licence. gpubox refuses nothing by licence, so relay the line
  and let the person decide. A deployment stages one repo and endpoints never get a token, so an app whose code loads a
  second repo at run time cannot.
- A Ray task app, `task = "custom"`, and a refused default (`default-load-unfit`, or a refusal whose fix is
  `task = "custom"`): [Write and speed up the app](write-the-app.md).
- A custom app whose model is an LLM gets the `generic-app-on-gpu` warning. Relay it and suggest `task = "chat"` (vLLM)
  unless the person wants their own code.

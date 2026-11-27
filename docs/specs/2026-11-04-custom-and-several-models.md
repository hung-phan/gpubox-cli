# Models with their own code, and several models (2026-11-04)

The human approved this on 2026-11-04: "fix all the issue and support custom model. also do as you suggest for multi-model, and pipeline and the skill".

Where it came from: gpubox deployed NVIDIA's Nemotron 3.5 Embed, Rerank and Parse on SageMaker p4d, but only as hand-written custom Ray apps (`docs/research/2026-11-03-first-user-trials.md`, progress 2026-11-04). That work exposed three frictions, and it showed two gaps:

- **Frictions:**
  - init can't write a custom app for a model it routes to an engine.
  - the `no-app` fix text doesn't say how to get an app.
  - `engine-not-run` calls Ray CUDA untested on p4d.
- **Gaps:**
  - nothing lets a deployment run a repo's own code (`auto_map`).
  - nothing puts several models on one instance.

The work has four parts, built in this order. A and B share files and go in one branch. C runs in parallel in its own branch. D comes after both. The skill changes ship with each part. The real p4d test runs once at the end, covering all four.

## A. Fixes

1. **`gpubox init MODEL --custom`.** It forces `task = "custom"` and engine Ray for any model. It writes what the generic skeleton branch already writes:
   - `app/` (deployment.py with `load()` and `predict()`, config.yaml, the `gpubox_serve` runtime copy).
   - `requirements.txt` beside gpubox.toml.
   - the staged files, with the repo's code (`code=True`).

   The accelerator comes from the Ray selection, so a big model or a GPU `--instance-type` gives a GPU. gpubox refuses it with `--blank`, `--image` and `--on bedrock`. It works for sagemaker and eks.
2. **Fix texts that the user can actually follow:**
   - The `remote-code` refusals (TEI, vLLM, Ray default app) name `trust_remote_code = true` where a Ray task app exists (part B) and `gpubox init MODEL --custom`.
   - `no-app` (`ship/bundle.py _no_app`, `targets/sagemaker/target.py code_root`) and `state.no_app_dir` say how to get an `app/`. Today "re-run gpubox init" ends in `app-dir-exists`.
3. **`engine-not-run`:** p4d gets `ray-cuda` in `scripts/sagemaker_rates.py TESTED`. It was proven 2026-11-04 by three Ray CUDA apps on ml.p4d.24xlarge. The p4d-family rows of `instances.json` are edited to match, without regenerating, because the script reads AWS.

## B. `trust_remote_code = true`: the repo's own code, by explicit opt-in

The rule so far was R53: "a Hub repo must never run code gpubox didn't choose". B keeps that as the default. B adds a per-deployment opt-in that the human chooses and the plan names, so the human is the one who chose.

1. **The key.** `trust_remote_code = true` is a top-level v3 key in gpubox.toml. It works only with a Ray app: the task's default app or `task = "custom"`. Elsewhere it is `bad-config`:
   - a declared `engine` of vllm, tei or sglang (their images run code paths gpubox can't vet, R53).
   - `image =`.
   - bedrock.
   - sagemaker-training.
2. **Selection.**
   - With the key, `_ray` no longer refuses `remote-code`.
   - When the task's engines refuse `remote-code` and the catalog has a Ray app for the task, selection takes the Ray app.
   - Without the key, the refusals stay, with the fix texts from A2.
3. **Checks before any AWS call:**
   - An `auto_map` entry that names another repo (`org/repo--module.Class`) is refused with `remote-code-other-repo`. That code would be fetched at load, and the container is offline. The fix is `--custom`, with the code copied into `app/`.
   - A `model_files` selection that drops a module `auto_map` names is refused with `remote-code-missing`.
4. **Runtime.**
   - Two env names are set only with the key, and both are reserved:
     - `GPUBOX_TRUST_REMOTE_CODE=1`.
     - `HF_MODULES_CACHE`, a writable folder: `/tmp/gpubox-modules` on SageMaker, under the Ray temp emptyDir on EKS.
   - The task app's loaders (`serve_runtime/stubs.py checked_load`, `checked_pipeline`, and the `stub_*` loaders) pass `trust_remote_code=True` when it is set.
   - The skeleton exposes a `TRUST_REMOTE_CODE` global for a custom app's own `from_pretrained`.
   - Deployments without the key are unchanged, byte for byte.
5. **Plan and consent.**
   - A `runs-repo-code` warning comes first and names the files that will run: the `.py` modules `auto_map` names, plus every other staged `.py`, and the repo at its pinned sha. Consent shows it.
   - When the repo has its own `requirements*.txt`, a `repo-requirements` warning says gpubox installs only what the `requirements.txt` beside gpubox.toml lists. That file is vendored as today, with no network at runtime.
6. **Skill.**
   - `engines.md` and `write-the-app.md` say what the key does and what it bills (nothing extra).
   - They say it runs the repo's code with the deployment's role. They also say it is **the human's call**: the agent asks, and never sets it on its own.
   - Product decision recorded.

## C. Pipeline Ray app: several models in one Ray app (one copy, one instance)

1. **Config.** `[weights.<name>]` tables, each with `model`, `revision` and optional `model_files`.
   - Only for a Ray app (`task = "custom"`).
   - `<name>` is lowercase letters, digits and `-`, 1-31 characters. At most 8 tables.
   - `gpubox init MODEL --custom --weights NAME=REPO` (repeatable) writes the tables with pinned revisions.
   - A table without a revision is refused at plan with the pinned sha in the fix.
2. **Hub read.** One `detect()` per repo, with access checks per repo (gated repos with the user's own login, as for the main model).
3. **Staging.**
   - One weights request per repo, each with its own lease and code-carrying prefix (Ray app).
   - The one prefix copies each repo to `gpubox-extra/<name>/`.
   - The digest covers the extras only when there are any, so every existing prefix keeps its digest.
   - A render without the one prefix refuses extras.
4. **Env.** `GPUBOX_WEIGHTS_OF` is a JSON map from each name to its path, and it is reserved.
   - `gpubox_serve.weights_of(name)` reads it.
   - `load(weights)` still gets the main repo.
   - EKS fetches each repo, in configmap mode and in S3 mode, and sets the same env.
5. **Plan, consent and ui** list every repo's files and sum their bytes. Time and copy cost are counted on the sum, not on the first request.
6. **Recipe** (skill `references/several-models.md`): an app/config.yaml with one Serve deployment per model and a plain ingress deployment that composes them through handles.
   - Fractional `num_gpus` must add up to the copy's `GPUS`.
   - Each model deployment uses the `gpubox_serve` Runtime.
   - The ingress awaits its handles and never blocks the model thread.
   - Routes are `/embed`, `/rerank`, `/parse` and a composed one.

## D. Several models on one endpoint: one inference component per model (SageMaker)

For an engine-served stack, for example vLLM chat plus TEI embeddings plus a TEI reranker, on one GPU instance.

1. **Config.** `[models.<name>]` tables, each with `model`, `revision`, `task`, `engine` (vllm, tei or sglang), `engine_args`, `gpus` and `model_files`.
   - Each is an extra inference component next to the main model, which can be anything a deployment is today.
   - Target sagemaker only. On EKS, several deployments already share one cluster.
   - GPU instances only.
   - At most 3 tables, a bound the session policy's 2048-character cap sets (measured in the build).
   - `gpubox init MODEL --model NAME=REPO` pins them. On `init`, `--model` exists today for `--image`, so the build picks a free option name and records it here.
2. **Names.** The build uses slot names instead (the policy measurement in the plan). The endpoint and the main IC are `gpubox-<dep>-m0`, and the extra ICs are `-m1` to `-m3`. Each extra IC has its own scalable target, policies, alarms and log group. The session policy's `[models]` variant names them with `-m?`.
3. **Render.**
   - The model, endpoint config and endpoint are made once.
   - Each model gets its own IC block.
   - The instance ceiling comes from the sum of every IC's max copies × GPUs.
   - The fit check is the sum of every IC's GPUs at min copies ≤ the instance's GPUs. Their CPU and memory shares follow the GPUs (`gpu_ic`).
4. **Lifecycle.**
   - apply, stop, start, idle, status and down act on every IC.
   - One warm window and one idle state cover the whole deployment.
   - The endpoint goes after its ICs.
   - `gpubox invoke --model NAME` picks the IC. Without it, invoke uses the main model. The ui and snippets get the same option.
5. **Plan and consent.**
   - One line per model: engine and GPUs.
   - One price line: the shared instance billed whole, with each model's share by GPUs.
   - The receipt stays endpoint-level.
6. **Skill:**
   - `engines.md` "one model per endpoint" becomes "one model per endpoint unless `[models]` adds more". The pin moves with it.
   - `several-models.md` explains when to use which:
     - separate deployments, the default.
     - `[models]`, for engine models that should share one instance.
     - a pipeline app (C), for models with their own code, or to compose calls inside the instance.

## Tests

- Unit and local tests for every branch.
- The k3d tier for C on EKS.
- At the end, real SageMaker p4d tests, one at a time, with reap clean after each:
  - A1: init `--custom` on an engine-routed model, deployed.
  - B: a remote-code model on its task's Ray app with the key.
  - C: three models in one pipeline app.
  - D: an LLM plus embeddings plus a reranker on one endpoint.

## E. Remote-code embedders and rerankers (human 2026-11-04: "address gap before you can call it is done")

The gap after A-D: `trust_remote_code` only helps a task with a Ray app, and embeddings and text-ranking had none, so remote-code embedders and rerankers needed `--custom`. Two parts, so the common repos work with only the opt-in.

1. **Ray task apps for embeddings and text-ranking.** The catalog gets `ray` as the last engine for both, so plan takes it only when TEI and vLLM refuse (with `trust_remote_code`, or a model neither serves). It serves the TEI routes and shapes, so invoke, ui, snippets and the proxy's OpenAI and Cohere translations stay the same.
   - **Embeddings:** the pooling comes from the repo's sentence-transformers files: `modules.json` and `1_Pooling/config.json` (cls, mean, max, last token) and a `Normalize` module. `config_sentence_transformers.json` `prompts` give TEI's `prompt_name`. A repo without those files gets mean pooling, normalized, and a plan warning `embeddings-pooling-guessed`.
   - **Rerank:** a `*ForSequenceClassification` head with one label, scored on (query, text) pairs, with TEI's sigmoid and `raw_scores`. Any other head is refused (`head-mismatch`): generative rerankers are the custom app's.
   - **Loading:** with the key, through the repo's own Auto class (auto_map), as the other task apps.
2. **Code in another repo** (`auto_map` `org/repo--module.Class`). With `trust_remote_code = true`, plan reads that repo too. It pins the repo to its current sha and stages its `.py` files. init writes that sha into gpubox.toml, and plan refuses an unpinned repo, as it does for `[weights]`. At load, the runtime builds a local folder: the weights linked, the code copied in, `auto_map` rewritten to the local modules. Nothing is fetched at runtime. `runs-repo-code` names that repo, its sha and its files. Without the key it stays refused.
3. **Real test:** one remote-code embedder and one remote-code reranker on their task's Ray app, with only the opt-in. At least one of them has code in another repo. The test checks the scores against the model card.

## F. Each model scales on its own (human 2026-11-04: "it should be able to scale separately as well")

Until now every model in a multi-model deployment shared one set of bounds. A pipeline app's Serve deployments all took `[scale]`, and EKS refused their own `autoscaling_config` (`eks-own-scaling`). Every `[models]` inference component inherited the main model's min and max (plan "Deferred": uniform copies).

1. **Pipeline app: per-deployment Serve autoscaling.** A Serve deployment listed in `app/config.yaml` may carry its own `autoscaling_config` (`min_replicas`, `max_replicas`, `target_ongoing_requests`). A deployment without it keeps gpubox's bounds from `[scale]`.
   - **EKS:** `autoscaling_config` lifts `eks-own-scaling`. A fixed `num_replicas` stays refused, because it never idles. Each deployment scales between its own bounds. The Ray autoscaler adds worker pods for whichever deployment needs them. The worker group's `maxReplicas` is the sum of the listed deployments' max replicas. That sum is a ceiling, and a worker bills only while it runs. The head is sized for that sum. The quota preflight and the plan.json lint check that sum. Idle is on only when every deployment's min is 0.
   - **SageMaker:** Serve already scales replicas inside one copy, within the copy's GPUs and CPUs. gpubox now reads the listed deployments' `autoscaling_config` and `ray_actor_options` from `app/config.yaml`. It refuses a deployment whose max replicas times its `num_gpus` (or `num_cpus`) can't fit the copy (`pipeline-dont-fit`). Whole copies still scale with `[scale]` on load.
2. **`[models]`: per-model bounds.** `[models.<name>]` takes `scale` as the top-level key does: a preset or `{min, max}`. Without it a model keeps the main model's bounds. Each inference component gets its own scalable target and policy bounds. The ledger keeps each slot's bounds. stop, start, idle and status act per slot, with that slot's own bounds. The instance ceiling covers every model's max copies by GPUs: `max(max_i, ceil(Σ max_i·gpus_i / G))` plus the surge. The fit check counts each model's min copies, at least one. gpubox releases the instance only when every component is at 0. Consent prints each model's bounds.
3. **Real test:** on SageMaker and on EKS, load one model of a multi-model deployment until it scales out. Show that the other models' copies or replicas stay where they were. Then down, and reap clean.

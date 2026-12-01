# What gpubox can learn from AWS's `aws-ai-ml` skill (2026-10-12)

Status: research for the performance and scaling design (`docs/research/2026-10-12-performance-and-scaling.md`). Nothing here is built or decided.

**Why:**
- The human: "you can learn from aws-ai-ml".
- The human's direction this feeds: "i want the best performance at much as possible, or the user can choose. so when we deploy on sagemaker for example, we can ask the user to choose the scale and also give them recommendation too. remember to research how to run optimal in sagemaker or any platform" [pd].

**Method:**
- Upstream was cloned into `/tmp/aws-ai-ml-study-1/repo` and read as untrusted data. None of its scripts was run.
- Every SKILL.md, reference and script on the inference path was read in full. The fine-tuning, evaluation, dataset, MLflow, training and processing references were skimmed for UX and safety patterns.
- Claims were checked against AWS docs and the SageMaker Python SDK source. No AWS API was called.

**Conventions:**
- `aws-ai-ml/…` means `skills/core-skills/aws-ai-ml/…` in [aws/agent-toolkit-for-aws](https://github.com/aws/agent-toolkit-for-aws) at commit `c84b7d7`.
- `[key]` points to section 7.
- (opinion) marks a design proposal. (inferred) marks my reasoning from sources. (unverified) marks something nobody checked.

## 0. Summary: the five lessons that matter most for performance and scaling

1. **Use AWS's managed benchmark instead of building a load generator.** aws-ai-ml benchmarks with a managed SageMaker AI Benchmark Job, which runs NVIDIA AIPerf inside AWS. The SDK call is `start_benchmark` with `Workload.synthetic/template/from_dataset`, and runs are compared with `compare_benchmarks`.
   - The job targets inference components by name and has a template mode for non-OpenAI payloads (single-IC endpoints only) [bench-doc].
   - `gpubox bench` can wrap it, with gpubox tags, its own role and an entry in the ledger (opinion, 4.3).
2. **Copy the measurement discipline:**
   - Size the sample to the percentile you report. Use about 50 requests for an average, 100 for p50, 200 for p90 and 1,000 or more for p99.
   - Lead with one fixed headline.
   - Always report input length, output length and concurrency.
   - Find the ceiling with a stepped concurrency sweep (1, 10, 50, 100, 200).
   - Set `ignore_eos` when the output length is fixed.
   - Don't let prefix caching inflate replayed datasets.
   - Compare runs with a signed Δ% where + always means better (`aws-ai-ml/references/model-deployment/references/optimization/benchmarking-guidance.md`, `interpreting-results.md`).
   - Use AIPerf's `warmup_*`, `goodput` and `request_rate`, which the skill misses (section 6).
3. **Name presets after AWS's three goals.** The goals are cost, latency (TTFT) and throughput, with "best price-performance" as the default. These are the `PerformanceTarget` values of AWS's recommendation job (`cost`, `ttft-ms`, `throughput`) [rec-start] and the suffixes of JumpStart's tested configs (`_lowest_cost`, `_lowest_latency`, `_best_price_performance`) (`aws-ai-ml/references/model-selection/references/select-for-deployment.md`, Step 5A). Every preset should be a published, self-consistent bundle the user picks, not knobs mixed by hand. aws-ai-ml has no scale dimension. gpubox adds min and max scale (opinion, 4.1).
4. **Make the recommendation deterministic and label where each number comes from.**
   - aws-ai-ml maps soft words to fixed filters ("the SAME user words always produce the SAME filter set"). It asks when a word isn't in the table.
   - It never fabricates prices ("Never estimate or fabricate cost values").
   - It flags lists that come from general knowledge.
   - gpubox's plan should rank presets in code, with each number marked as measured here, AWS-published or estimated (opinion, 4.2).
5. **Adopt the AWS recommendation job, but deploy its output gpubox's way.**
   - The job returns IC-shaped settings: image, env, instance type and count, `CopyCountPerInstance` and `MinCpuMemoryRequiredInMb` [rec-describe].
   - aws-ai-ml deploys them with `ModelBuilder.deploy(auto_approve=True)` as an always-on endpoint.
   - gpubox can feed the same settings into its own consent, scale-to-zero IC and receipt.
   - The cost: it covers LLMs only and runs in 7 Regions. It takes 30 min to 10 h of GPU time that nobody prices. It needs a new bootstrap role (opinion, 4.2).

aws-ai-ml has **no autoscaling, scale-to-zero or cold-start guidance at all** (a grep for autoscaling, scale-to-zero and `MinInstanceCount` finds nothing). It sets no engine defaults of its own and has no enforced consent, ledger or verified teardown. On those, gpubox is already ahead (section 5).

## 1. What aws-ai-ml is

| Item | Value |
|---|---|
| Repo | [aws/agent-toolkit-for-aws](https://github.com/aws/agent-toolkit-for-aws): Apache-2.0, 2,849 stars, 361 forks, created 2026-04-23, last push 2026-10-12 [gh-repo] |
| Paths | Source `skills/core-skills/aws-ai-ml`, shipped as `plugins/aws-core/skills/aws-ai-ml`. `diff -rq` finds the two copies identical |
| Version | `metadata.version: "5"` in SKILL.md. The `aws-core` plugin.json is 1.1.0 and bundles the AWS MCP Server (`uvx mcp-proxy-for-aws-cli==1.7.0 …`, with no `--read-only`) plus a `secret-safety.py` PreToolUse hook |
| Size | 118 files, about 713 KB: 1 SKILL.md router, 16 reference folders, Python scripts and `# Cell N` code templates |
| Installs | **2,958** on skills.sh as `aws/agent-toolkit-for-aws/aws-ai-ml` (fetched 2026-10-12) [skills-sh]. For scale: HF's `hf-cloud-sagemaker-*` skills have 491 to 498 each |
| Upstream vs local | Upstream HEAD is `c84b7d7` (2026-10-12). The skill last changed in `90d82f1` (2026-10-09). The local copy at `/tmp/mfit-src/aws-toolkit` is byte-identical, so **nothing changed** since the earlier session |
| Launch blog | 2026-10-05, "New agent skill: Amazon SageMaker optimized generative AI inference for your coding agent" [blog] |

**History of the skill path** [gh-commits]:

| Commit | Date | Change |
|---|---|---|
| `58b6d8f` | 2026-08-06 | Skill added |
| `651a156` | 2026-08-07 | Synced into the `aws-core` plugin |
| `904bfa1` | 2026-08-24 | `AWS_SDK_UA_APP_ID` attribution |
| `7fcb1da` | 2026-09-15 | Inference optimization: benchmark and recommendation |
| `90d82f1` | 2026-10-09 | Training and Processing jobs |

**Structure.** SKILL.md routes each intent to one reference folder ("Load only the reference folder relevant to the current user intent"). The folders on the inference path:

| Folder | Role | Files read |
|---|---|---|
| `planning/` | Plan templates. Deploy-base-model: use-case spec, model selection, environment check, deploy | all 7 |
| `use-case-specification/` | Captures "Deployment Constraints" in the user's own words | overview, `spec-for-deployment.md` |
| `model-selection/` | Hub catalog filtering, plus the **instance and config choice** for base models | overview, `select-for-deployment.md`, `model-selection.md`, 4 scripts |
| `model-deployment/` | 5 deploy pathways, plus **benchmark** (Step 0A) and **recommendations** (Step 0B) | everything: 7 refs, 7 optimization refs, 8 templates |
| `endpoint-diagnostics/` | Read-only status, metrics and logs | overview, IAM policy, `collect_diagnostics.py` |
| `sdk-getting-started/`, `directory-management/` | SDK ≥ 3.22, region, role and trust checks. Project folders | all |

- **Siblings.** It delegates to no sibling skill: every hand-off is to its own references. The `aws-core` README's skill table doesn't list `aws-ai-ml` (doc drift, minor).
- **Execution model.** It generates a notebook or a numbered script from templates on SageMaker Python SDK v3 (`ModelBuilder`, `start_benchmark`). In script mode the agent runs it with `python3` (`aws-ai-ml/references/model-deployment/references/code_output_guide.md`). gpubox cut ModelBuilder and uses boto3 [pd].
- **Attribution.** "Before running any AWS CLI command or packaged script, set `export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker`" (SKILL.md), plus `set_attribution(Attribution.SAGEMAKER_AGENT_PLUGIN)` in every template.

## 2. Performance and sizing

### 2.1 How it benchmarks an endpoint (Step 0A)

**Tooling.** A managed **SageMaker AI Benchmark Job** (`CreateAIWorkloadConfig`, then `CreateAIBenchmarkJob`). It runs NVIDIA AIPerf against the endpoint and writes `output.tar.gz` to S3 [bench-doc].
- The SDK wraps it: `Workload.synthetic(...)`, then `start_benchmark(endpoint=…, workload=…, role=…, output_path=…, inference_components=[…], wait=True)`, then `job.show_result()` (`aws-ai-ml/references/model-deployment/code_templates/optimize-benchmark.py`).
- It needs `sagemaker>=3.20.0` and runs in 7 Regions: us-east-1, us-east-2, us-west-2, ap-southeast-1, ap-northeast-1, eu-central-1 and eu-west-1 [rec-overview].

**Workload sources** (`benchmark-workflow.md` Step 3):

| Intent | Source | Notes |
|---|---|---|
| Standard check, or a load test | `Workload.synthetic` | AIPerf seeds prompts from the Sonnet dataset (SDK `workload.py`) |
| Custom (non-OpenAI) payload | `Workload.template` | Jinja2 request template plus a JMESPath `response_field`. **Single-IC endpoints only** [bench-doc] |
| "My dataset" | `Workload.from_dataset(s3)` | Schema hint: `openai-chat`, `openai-completions` or `sharegpt` |
| "My real traffic" | `from_dataset(…, custom_dataset_type="sagemaker-datacapture")` | Needs Data Capture already on: "it can't be applied retroactively" |

**Parameters and defaults:**

| Parameter | aws-ai-ml default | SDK default [sdk-workload] | Notes |
|---|---|---|---|
| Input tokens, mean and stddev | 512 / 50 | 256 / 0 | Inferred from the use case: "chat = short-to-moderate; summarization = long input" |
| Output tokens, mean and stddev | 256 / 30 | 256 / 0 | |
| `concurrency` | 1 | 1 | Closed loop: fixed in-flight requests |
| `request_count` | 100 | 100 | The skill's only stop control |
| `streaming` | (SDK) | `True` | TTFT and ITL need streaming |
| `tokenizer` | inferred from the endpoint's model | required | The API can auto-resolve it from artifacts or `HF_MODEL_ID` [bench-doc] |
| Extras through `**params` | `ignore_eos`, low `temperature` | | "When the user specifies an output-token length, set `ignore_eos=True`" |

**Load shape and sweep.** "To find the traffic ceiling, sweep `concurrency` (e.g. 1 → 10 → 50 → 100 → 200) at a fixed, representative token profile and watch where latency (esp. TTFT and p99) climbs sharply and where errors appear. That knee is the practical ceiling." Also: "Expect throughput to keep rising past the point where per-request latency becomes unacceptable — report both so the user picks the concurrency that meets their latency SLA" (`benchmarking-guidance.md`).

**Sample size and the headline** (`interpreting-results.md`):
- **Rule:** "~50 for averages, ~100 for p50, ~200 for p90, and ≥~1000 for a trustworthy p99."
- **Fixed headline:** "Serving **{concurrency}** concurrent requests, each request completes between **{p50}s (p50)** and **{tail}s ({tail})**." The tail is p99 at 1,000 or more requests, p90 at about 200 to 1,000, and dropped below about 200.
- **Second-order table:** OutputTokenThroughput avg, RequestThroughput avg, TTFT p50/p99, ITL p50, InputSequenceLength and OutputSequenceLength. "Always include InputSequenceLength and OutputSequenceLength."
- **Comparisons:** `compare_benchmarks(baseline, run, stat="avg")` gives "a signed percentage change oriented so **`+` is always better**". It rejects sweep results. Compare the individual runs instead.
- **Cost framing:** "pair OutputTokenThroughput with the instance's on-demand hourly rate (… `aws pricing get-products` — never fabricate) to express $/1M tokens."

**Caveats it teaches** (`benchmarking-guidance.md`):
- **Prefix caching:** "If you point `from_dataset` at, say, 100 records but set `request_count` to 1000, AIPerf **oversamples** … every repeat is a cache hit." Keep warmup plus measured requests at or below the number of distinct records, or disclose the repeats.
- **Speculative decoding:** use real data, not synthetic, and "Treat **temperature > 0.3 as high**".
- **Warmup:** it's an "optional refinement … if the runtime's AIPerf workload exposes a warmup control", with "~10–20 requests usually enough". The API does expose `warmup_request_count`, `warmup_duration` and `warmup_concurrency` [workload-doc]. See section 6.
- **Duration:** "The benchmark stops after it has issued **`request_count`** requests … there is **no duration-based stop** parameter". Wrong per the API, which takes `benchmark_duration` as an input (section 6).

**Cost of a benchmark.** The skill gives none. AWS docs don't say whether the job's own runner bills (unverified). The real cost is endpoint time, plus any wake if the endpoint was at zero (inferred).

**Safety gate** (`benchmark-workflow.md` Step 2): "If the endpoint was just created in this conversation, proceed. Otherwise warn that it's `InService`, suggest a dedicated copy if it serves production traffic, and ⏸ wait for explicit confirmation before sending any load (including the probe)." The format probe (`invoke-endpoint` with `max_tokens: 8`) is gated the same way.

**IAM.** `[ROLE_ARN]` comes from "the endpoint's model (`aws sagemaker describe-model` → `ExecutionRoleArn`) or the SageMaker default execution role". On a gpubox endpoint that's `gpubox-runtime`, which can't write S3 or (inferred) invoke endpoints, so a benchmark would fail there (inferred).

### 2.2 How it ranks instances and recommends a config

It has **three mechanisms**. None is the classic Inference Recommender (`CreateInferenceRecommendationsJob`).

**(a) JumpStart base models: published configs, else cheapest** (`select-for-deployment.md` Step 5A):
- **Input:** the `DescribeHubContent` document.
- **With `InferenceConfigs`:**
  - Config names follow `<use-case>_<optimization>`: `generate_best_price_performance`, `summarize_lowest_latency`, `interact_lowest_cost` and `max_context_best_price_performance`.
  - Each config carries `BenchmarkMetrics` per instance type.
  - Match the use-case prefix to the task. "Default to `best_price_performance` … unless the user expressed a preference for speed (`lowest_latency`) or cost (`lowest_cost`)."
  - Use the config's `DefaultInferenceInstanceType` and present its latency and throughput.
- **Without `InferenceConfigs`:**
  - Union `SupportedInferenceInstanceTypes` with `HostingInstanceTypeVariants`.
  - Pick the cheapest by a **static ordering**, "`g4dn` < `g5` ≈ `g6` < `g6e` < `p4d` < `p5`", and then by size, "`xlarge` < `2xlarge` < … < `48xlarge`".
  - "Always recommend the cheapest option regardless of whether it has a full config or just an image URI."
- **Hand-off:** exactly `model_id`, `instance_type` and `inference_config_name`, so deploy "deploys THAT config instead of the SDK's top-ranked default."

**(b) Fine-tuned models: pick a published hosting config** (`deploy-oss-sagemaker.md` Step 2):
- "**Right-sizing philosophy — pick a published hosting configuration, do not invent one.** … Each configuration is a self-consistent bundle: an instance type, a serving container image, the container environment (tensor-parallel degree and other LMI/vLLM knobs), and the base inference component's compute requirements."
- `mb.list_deployment_configs()` lists them, and `set_deployment_config(instance_type=…)` "raises if the instance type isn't published".
- "Recommend the **Default** config … Do NOT mix and match."
- Rough ordering comes from "instance family and GPU count (more GPUs / newer accelerator = higher throughput and cost)".

**(c) The managed AI Recommendation Job (Step 0B)** (`recommendation-workflow.md`, `recommendation-options.md`, `optimize-recommendation.py`):

| Aspect | What the skill does |
|---|---|
| Input model | OSS **base** models in HF safetensors format, either from S3 (`ModelBuilder(model_path="s3://…")`) or an ungated JumpStart model. HF Hub models are staged to S3 first with `download_huggingface_model`. "not LoRA adapters" |
| Goal (one) | `cost` ("Lowest cost per hour while meeting baseline performance"), `ttft-ms` or `throughput` |
| Candidates | Up to 3 `instance_types` (the SDK enforces `MAX_INSTANCE_TYPES = 3` [sdk-const]). "**Cost** target does not support customer-specified instance types" (unverified) |
| Optimizations | `advanced_optimization=True` by default: kernel tuning ("Up to 30% improved TTFT and throughput", unverified) and speculative decoding. The API also lists quantization [rec-create] |
| Framework | Auto, `VLLM` or `LMI` |
| Duration | "Without optimizations a job typically finishes in 30–60 min; with optimizations enabled (default) it can take 2–10 hours" |
| Data rule | Throughput plus optimization **requires** a dataset, or the job fails validation |
| Output | Ranked rows. Each has `DeploymentConfiguration` (image, env vars, instance type and count, **`CopyCountPerInstance`**, **`MinCpuMemoryRequiredInMb`**, S3 channels), `ExpectedPerformance` (metric, stat, value), `OptimizationDetails`, a `ModelPackageArn` and the backing `AIBenchmarkJobArn` [rec-describe] |
| Choosing | "**Cost target** → Recommend #1 … **Latency target** → lowest TTFT … **Throughput target** → highest OutputTokenThroughput." When the user is unsure: interactive means TTFT, batch means throughput |
| Deploy | `model_builder.deploy(recommendation_index=0, auto_approve=True)`. The package "is created **unapproved**", and `auto_approve` "bypasses manual-approval governance on the package group" |
| Price column | "⚠️ **Always** retrieve real-time pricing with `aws pricing get-products --service-code AmazonSageMaker` … If pricing cannot be retrieved, omit the column or show 'N/A'" |

**Data sources, all told:**
- Hub documents (`InferenceConfigs`, `BenchmarkMetrics`, `RecipeCollection[].HostingConfigs`)
- the managed recommendation and benchmark jobs
- the Price List API
- two static tables of its own: the family cost ordering in (a), and the Nova instance lists, which "may be outdated"

### 2.3 Engine defaults (LMI, vLLM, TGI, TEI, DJL)

It **sets none of its own**: the container and env always come from a published config or from the recommendation job. The only engine knowledge in the skill:
- **Displaying TP:** `OPTION_TENSOR_PARALLEL_DEGREE` is read from published configs for display only (`deploy-oss-sagemaker.md`).
- **LMI entrypoint:** "LMI 0.31.0 does NOT have the `vllm_async_service` entrypoint. Use `OPTION_ROLLING_BATCH=lmi-dist` instead."
- **Base IC health:** "Check `MinMemoryRequiredInMb` fits within instance memory."
- **CUDA on g5:** "a CUDA-13 vLLM image won't start on `ml.g5`, capped at CUDA 12.4. Deploy on a newer GPU family, or pick a row using the LMI framework" (`recommendation-deploy.md`). Section 6 shows that the limit is the AMI, not the family.
- **Not covered:** max batch size, max model length, `gpu_memory_utilization`, quantization choice, prefix caching or KV-cache sizing. TGI, TEI and DJL Python get no guidance.

### 2.4 Autoscaling, scale to zero, inference components and cold start

- **Autoscaling and scale to zero: absent.**
  - A grep for autoscaling, scale-to-zero, `MinInstanceCount`, `ManagedInstanceScaling`, scalable targets and `NoCapacity` finds nothing on the inference path.
  - Every SageMaker summary says: "this endpoint is billed by the hour while running, even when idle. Delete it when you're done testing" (`deploy-jumpstart-sagemaker.md`).
- **Inference components: used only for multi-adapter LoRA.** That pathway runs a base IC plus an adapter IC.
  - The JumpStart path is single-model: "Inference-component (IC) packing is not part of this contract yet."
  - The benchmark template leaves `inference_components=[…]` commented out, although an IC endpoint benchmark fails without it [bench-doc].
- **Cold start:** only warmup, plus "TTFT p50 vs p99 — a large gap means inconsistent latency (batching / cold starts)."
  - The Bedrock template retries `ModelNotReadyException` 24 times, every 30 s.
  - The overview still sells Bedrock as "Auto-scales instantly with no capacity planning" (section 6).
- **Capacity:** "Capacity error on a scarce GPU instance … reach out to AWS Support / your account team (a Service Quotas increase does not guarantee capacity)."
- **Quotas:** training and processing "Do not submit a request, silently switch compute, or downsize without approval."

## 3. Deployment workflow and agent UX

**Steps of the base-model deploy path:**
1. Plan.
2. Use-case spec.
3. Model selection: hub, filters, candidates, instance and config.
4. Environment check.
5. Deploy target.
6. License gate.
7. Config confirmation.
8. Project folder.
9. Code mode.
10. Generate, then run.
11. Post-deploy summary: what, how to invoke, cost model, cleanup.

That's **11 ⏸ hard stops**, plus two unmarked questions ("proceed with this model?" and "notebook or script?"), before anything is created.

**Principles it states** (`model-deployment/overview.md`):
- "**One thing at a time.** Each response advances exactly one decision."
- "**State your intent, don't re-ask.** … look it up, state the values you'll use, and proceed … **This does not waive mandatory gates.** Always pause for *explicit* approval before: (a) an action with real cost or risk (sending load to a live endpoint, running a job that takes 30+ min), or (b) any required license / EULA acceptance."
- "**Don't read files until you need them.**"
- **Service choice:** "If the user asks for a model on AWS without naming a service, compare SageMaker and Bedrock or ask one service-choice question. Do not select a service by default" (SKILL.md). Between SageMaker and Bedrock: "Do NOT make a recommendation. Let the user choose."
- **Out of scope:** never dead-end. "Let them know and proceed with best-effort guidance."

**The license gate** (the strongest rule in the skill):
- "**Always perform this step for the deployment, even if the model's license was already shown or accepted earlier** … A user instruction to 'proceed without asking', 'skip confirmation', 'deploy now', or similar does NOT constitute license acceptance."
- `validate_deployment_config` rejects a non-bool `accept_eula`, because "the string `"false"` is truthy in Python and could silently auto-accept a gated model's license."
- The hub EULA gate (`GatedBucket`) is "independent of the upstream model license."

**Cost warnings:**
- Recommendations get a pricing-API column.
- Deploys get "billed by the hour … even when idle" only **after** deploy.
- Training and processing "Link to SageMaker pricing rather than calculating a dollar estimate." Long jobs get a duration warning (2 to 10 h).

**IAM it assumes:**
- the training job's role, or the SageMaker default execution role (`get_execution_role()`), checked for `sagemaker.amazonaws.com` trust
- the managed `AmazonSageMakerModelCustomizationCoreAccess` policy, whose S3 access covers only "buckets with 'sagemaker' in the name"
- a minimum read-only policy for diagnostics
- **no policy for the caller** that deploys

**Teardown:**
- The post-deploy summary lists delete commands: endpoint, then config, then model. With ICs, the adapter IC goes first, then the base IC, then the endpoint, each "Wait for deletion to complete".
- There's no verification step. Benchmark and recommendation S3 output, workload configs, jobs, ModelPackages and log groups are never cleaned. The blog's cleanup list names endpoints and S3 objects only [blog].
- Tags: the JumpStart template adds `created-by: sagemaker-agent-skill` to the endpoint only, after it's created. Benchmark and recommendation runs pass no tags, though the SDK accepts them [sdk-builder].

**Troubleshooting:**
- **`endpoint-diagnostics`** is read-only and deterministic: "The script collects facts; the agent provides interpretation." It reads DescribeEndpoint, 5 min of metrics and 15 min of logs (bugs in section 6).
- **Training troubleshooting** has a classification table (signature, category, fix), a mandatory "**Not checked**" section, and a support-case draft "Ask the user to review … before submission".
- **Resumption:** "If the conversation was interrupted while a job was running … do NOT re-run the script … monitor its status rather than launching a duplicate" (`code_output_guide.md`).
- **Destructive deletes** (MLflow): "Type 'yes' to confirm deletion. **Do NOT proceed if:** User gives an ambiguous response ('maybe', 'I think so', 'sure')."

**Enforcement.** All of it is conversational. Nothing stops an agent that skips a ⏸. In script mode the agent itself runs the code.

## 4. What gpubox should copy, adapt or interoperate with

Every row is (opinion). "Gain" and "cost" are for gpubox.

### 4.1 Scale presets

| Lesson | Gain | Cost |
|---|---|---|
| Name presets after the three AWS goals, with a balanced default. For example `balanced` (= best price-performance, the default), `cheapest`, `fastest` (TTFT) and `throughput`. They map 1:1 to the recommendation job's `PerformanceTarget` and to JumpStart's config suffixes | The words match AWS's. A preset can be backed by AWS's job or tested configs with no translation | One more vocabulary to document. "Fastest" must say whether it means TTFT or end-to-end latency |
| Make each preset a **self-consistent bundle**: instance type, IC reservation, copies per instance, engine env, target-tracking value and min/max copies. The user picks a preset. The plan shows any override as "untested". This copies "pick a published hosting configuration, do not invent one" and "Do NOT mix and match" | Avoids the failure mode M0 hit: a GPU-fit instance that starves the IC on host memory (M0 (c)/(e) sizing) | Bundles need upkeep per engine and instance. Overrides need a clear "untested" path |
| **Add the scale axis aws-ai-ml lacks.** Each preset has `min` (0 = scale to zero, or 1 = warm) and `max` copies/instances, and consent shows cost at both [pd]. Wire `max_instances` (spec field, M2) to `MaxInstanceCount` and the IC's `MaxCapacity` (M0 (i) proved 2 × 2) | Meets the human's "choose the scale" directly | Max-scale cost depends on capacity and quota, so plan must read quotas per type |
| Show a preset as "measured", "AWS-published" or "estimated" | Honest. Copies the skill's banner: "⚠️ This is a preliminary list based on general knowledge" | Needs a store of measurements (bench history) |

### 4.2 The recommendation engine at `plan`

| Lesson | Gain | Cost |
|---|---|---|
| **Deterministic and table-driven.** Map the user's words ("cheap", "fast", "long context", "many users") to preset inputs through a fixed table. An unmapped word means ask. The agent passes words through. `gpubox plan` ranks in code. This copies select-for-deployment's "**Use ONLY the tables below** … the SAME user words always produce the SAME filter set". It also copies its anti-pattern note "Do not resolve ambiguous constraints yourself" | Reproducible plans, so the plan hash means something. Testable without a model | A table to maintain. Tell agents not to "help" |
| **Rank with reasons.** Inputs: weight bytes (from the staged file list), dtype, context length (`max_position_embeddings`), task, goal, quota per type, Price List rates. Show the top pick plus 2 or 3 alternatives, each with a one-line reason and its cost at min and max | The human's "give them recommendation too" | Fit math (weights plus KV cache in GPU memory) is estimated until measured. Label it so |
| **Never invent a price.** Query the Price List API in **us-east-1** (one of only 3 endpoint Regions [pricing-endpoints]), record source and `as_of` (gpubox already does: interfaces 5.2), else show "unknown". Copies "Never estimate or fabricate cost values" and fixes the skill's missing `--region` | Trustworthy consent | Pricing calls need `pricing:GetProducts` on the operator role (check the bootstrap) |
| **Use JumpStart's tested configs as a sizing oracle** when an HF model ID maps to a JumpStart model. Read-only `DescribeHubContent` on `SageMakerPublicHub` gives `InferenceConfigs[].BenchmarkMetrics` and `DefaultInferenceInstanceType`. The hosting research already lists "A sizing oracle: JumpStart's tested configs" [host] | AWS-measured latency and throughput per instance, free and read-only | JumpStart configs target LMI/DJL images with `OPTION_*` env. gpubox runs AL2023 vLLM with `SM_VLLM_*`, so only instance choice and TP apply. Env names need a map (unverified). Coverage is the JumpStart catalog only |
| **Offer the AWS recommendation job as an opt-in step**, for example `gpubox recommend` or `plan --measure` (LLMs only). gpubox already stages HF safetensors to its bucket, which is exactly what the job reads (`ModelSource.S3`). Deploy the winning row **the gpubox way**. Take `ImageUri` (digest-pinned, marked "unsupported" if outside `engines.lock.json`), `EnvironmentVariables`, `InstanceType`, `CopyCountPerInstance` and `MinCpuMemoryRequiredInMb` into gpubox's own IC. That IC keeps scale to zero, tags and a receipt. Don't use `ModelBuilder.deploy(auto_approve=True)` | Real measured numbers on real GPUs, plus kernel tuning or speculative decoding gpubox can't do itself | LLM-only and 7 Regions. 30 to 60 min, or 2 to 10 h with optimizations, of unpriced on-demand GPU. For example, three ml.g6.xlarge candidates for 10 h is about $34 at gpubox's static $1.1267/h. Larger candidates cost far more (inferred). It needs a new role SageMaker can assume (S3 read on `weights/`, write on `recommend/`), like the planned `gpubox-import` [spec]. It may register ModelPackages and S3 speculator channels, which the ledger and `down` must track and delete. Its image env may not match gpubox's IC contract (spike) |
| Show long-job durations up front, the way the skill does ("Heads up: … 2–10 hours") | Users don't wait blind | none |

### 4.3 `gpubox bench`

| Lesson | Gain | Cost |
|---|---|---|
| **Wrap the managed benchmark for OpenAI-compatible endpoints** (the vLLM template: `/invocations` takes chat bodies by shape, M0 (j)). Always pass the IC name (`BenchmarkTarget.Endpoint.InferenceComponents`), which gpubox always has. Use template mode (one IC is supported) for own-image JSON endpoints | No load generator to build. Runs next to the endpoint, so no laptop or WAN skew. Results come as AIPerf JSON with per-request `inputs.json`/`outputs.json` [bench-doc] | 7 Regions. Needs a role the job assumes, with invoke rights on `gpubox-*` and S3 write on `bench/`. `gpubox-runtime` can't do it, so a `gpubox-bench` role (bootstrap change). AIPerf is token-centric |
| **Keep a native fallback for non-LLM apps** (GLiNER2 on Ray, diffusion, TEI). Use a small closed-loop load generator through the existing SigV4 invoke path. It reports request latency p50/p90/p99, requests/s and errors. Mark it "measured from this machine" | Covers gpubox's hero (GLiNER2) and anything outside the 7 Regions | Includes client and network latency. Laptop concurrency limits apply. Whether template mode handles non-text payloads well is unverified |
| **Copy the defaults and rules.** Synthetic 512 in / 256 out (stddev 50/30), concurrency 1, 100 requests. Set `ignore_eos` when the output length is fixed. Pick the headline percentile by sample count. Always print ISL, OSL and concurrency. Report Δ% with + = better. Refuse to compare runs with different ISL/OSL/concurrency unless `--force` | Results people can compare | none (design only) |
| **Use what the API has and the skill misses.** Set `warmup_request_count` (10 to 20), so that cold start does not affect the numbers. Use `goodput` with the user's SLO (for example `"time_to_first_token:500"`) to report requests/s that meet it. Use `request_rate` for open-loop arrival tests. Use `benchmark_duration` as a stop [workload-doc] | Goodput is the number that answers "how many users at my SLA" | Small amount of glue |
| **`bench --sweep`:** concurrency 1, 10, 50, 100, 200 (cut at errors or a p99 blow-up), then report the knee. **Use the knee to set target tracking.** Today the M1a plan hard-codes `TargetValue: 5.0` on `SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution` (`docs/plans/2026-10-11-m1a-part-b-sagemaker.md`). A measured knee per preset (for example 70% of it) is a better default. The hosting research already found WhisperX runs about 1 concurrent request per copy, not 5 [host] | Autoscaling that matches what one copy can serve | One sweep per preset and model. A sweep is 5 runs |
| **Gate bench like a deploy.** It's a plan with consent and a cost line. That line holds endpoint time, plus a wake if the endpoint is at zero, plus the idle tail after it. From M0 (j) on ml.g6.xlarge: 14.7 min wake plus 25.4 min to 0 instances is about $0.75 before the run itself (inferred). When billing starts during a wake is unverified. Bench must `start`, wait for InService, then warm up. Requests at 0 copies return 400 (M0 (b)). **Drop the skill's "just created in this conversation" bypass** | Consistent with the consent contract. No surprise bills | One more consent prompt. Explain why a bench costs money |
| Tag the workload config and job (`gpubox:app`, `gpubox:deployment`), write output under the gpubox bucket, record both in the ledger, and delete both at `down` (`DeleteAIBenchmarkJob`, `DeleteAIWorkloadConfig` [bench-doc]). The receipt lists bench time | Nothing left behind, unlike aws-ai-ml | Ledger kinds plus IAM for the new resource types |
| **Cost framing:** print $/1M output tokens = price per hour ÷ (output tokens/s × 3600) × 10⁶. For example $1.1267/h at a sustained 200 tok/s is about $1.56 per 1M tokens (illustrative) | Lets users compare against Bedrock or hosted-API token prices | Valid only at the measured concurrency. Say so |

### 4.4 Engine defaults

| Lesson | Gain | Cost |
|---|---|---|
| **gpubox must own engine defaults. aws-ai-ml offers none to copy.** Put the defaults per family and instance in the preset bundle (for example `SM_VLLM_MAX_MODEL_LEN`, already 8192, and whatever the perf research picks), versioned with `engines.lock.json` | One place to review and pin | The perf research has to choose and spike them |
| When the AWS recommendation job is used, **adopt its env values** for that model and instance as a tested preset, recorded with the job ARN | Free tuning on AWS's GPUs | Its env names may be LMI-specific (unverified) |
| **Keep gpubox's AMI rules.** aws-ai-ml never sets `InferenceAmiVersion` and blames the GPU family for CUDA-13 failures. gpubox measured the real rule: cu130 images on `al2023-ami-sagemaker-inference-gpu-4-1`, CUDA 12 on gpu-3-1 (M0 (c)/(e)) | Avoids `CannotStartContainerError` with no logs | none |

### 4.5 Wake and cold start

| Lesson | Gain | Cost |
|---|---|---|
| aws-ai-ml has nothing here, and gpubox is ahead with measured idle tails and wakes (M0 (b), (j)). Borrow only warmup and the TTFT p50/p99 gap as a cold-start signal | none needed | none |
| **Make wake time a bench metric** (`bench --cold`). Measure from 0 instances to the first 200, per preset. Show the latest measured value in plan and consent ("wake from zero: about 15 min on ml.g6.xlarge, measured 2026-10-11") | Answers "how long will my demo wait", with data | One full idle cycle (about 40 min) per measurement |
| For the later Bedrock import target, copy the skill's `ModelNotReadyException` retry loop and show "restoring" as a state. CMI removes idle models and restores them on the next call [cmi-invoke] | Correct UX for CMI | none until CMI lands |

### 4.6 Consent and plan text

| Lesson | Gain | Cost |
|---|---|---|
| **A separate license gate for gated models** when gpubox supports them (M2: gated repos stop in plan today [design]). Plan shows the license name, URL and "gated: yes". Apply needs `--accept-license <id>`, recorded in the plan hash and ledger. A general approval ("yes, deploy") doesn't count. Copies "proceed … does NOT constitute license acceptance" and the strict-bool check on `accept_eula` | Legal clarity, and auditable | One more flag |
| **State, don't ask** (for the skill text): look values up, show them in the plan, ask only one question at a time. aws-ai-ml takes about 13 turns before a base deploy. gpubox should need one plan plus one consent | Fast agent UX | Defaults must be good, and plan must explain them |
| **Put the cost before the action, not after.** aws-ai-ml says "billed by the hour … even when idle" only post-deploy. gpubox's plan already prices min and max. Keep it, and add a line for bench and recommend runs | Already better. Keep it | none |
| Never switch instance types or silently downsize. gpubox already has "gpubox never switches types after consent". Keep it for presets and capacity fallbacks | Consent stays meaningful | none |
| Diagnostics output keeps a "**Not checked**" list, plus a "type yes" rule for any destructive command the skill runs | Honest triage | Small skill-text change |
| Set `AWS_SDK_UA_APP_ID=gpubox/<version>` in the CLI's boto3 sessions (as aws-ai-ml does with `AWSSkill-SageMaker`) | CloudTrail shows which calls came from gpubox. Useful for the receipt and for audits | none |

### 4.7 Routing in gpubox's SKILL.md: when to hand off to aws-ai-ml

aws-ai-ml's description matches "deploy … endpoints", "endpoint health, failures, latency, logs, metrics", so it will trigger on gpubox's turf. That's the same collision the build-vs-reuse spec fixed for huggingface-skills with `Skill(...)` deny rules [bvr].

| Request | Route | Why |
|---|---|---|
| Deploy, scale, stop/start, invoke, bench, status or logs of a gpubox deployment (`gpubox-*`) | **gpubox only** | aws-ai-ml would create untagged, always-on endpoints outside the ledger. Its diagnostics miss IC metrics and logs (section 6). Its benchmark would use `gpubox-runtime` and fail (2.1) |
| Fine-tune with SageMaker Serverless Model Customization (SFT/DPO/RLVR/RLAIF), Nova, or LoRA to Bedrock | **aws-ai-ml** until M1c covers it | Validated AWS workflows gpubox doesn't have |
| Training or Processing jobs, model evaluation, Managed MLflow | **aws-ai-ml** | Out of gpubox scope |
| Benchmark or triage an endpoint gpubox didn't create | **aws-ai-ml**, with a note that it sends real load | Not gpubox's resource |
| An AWS recommendation job, before gpubox wraps it | **aws-ai-ml** for the job. Deploy the chosen row with gpubox, by copying instance and env into `gpubox.toml` | Keeps scale to zero and the receipt |
| "Which model should I use?" (catalog search) | **aws-ai-ml** model-selection, or HF search. Then `gpubox init <id>` | Its deterministic catalog filter is good |

(opinion) Ship the routing table in gpubox's SKILL.md, plus an optional `Skill(aws-ai-ml)` deny rule that `gpubox doctor` prints. Don't block it by default.

### 4.8 Diagnostics (small)

- Copy the shape of `collect_diagnostics.py`: read-only, each step independent, and the "agent interprets" split.
- Fix its gaps in gpubox's own `status`/`logs` (opinion):
  - query by `InferenceComponentName`
  - read the per-IC log group, newest first
  - add `ConcurrentRequestsPerCopy`, `InvocationsPerCopy` and the `/aws/sagemaker/InferenceComponents` utilization metrics [cw-metrics]
- During a bench, `MetricPublishFrequencyInSeconds` can go down to 10 s [cw-metrics] (opinion: worth a spike).

## 5. Where gpubox is already better or different, and where aws-ai-ml is better

| Area | gpubox | aws-ai-ml | Better |
|---|---|---|---|
| Consent | Plan hash plus TTY or `gpubox ui`. Without a TTY a gated command exits `needs-approval`. P6 makes it a real boundary [pd] | Conversational ⏸ stops. Script mode lets the agent run the code | gpubox |
| Ledger, teardown, receipt | Ledger of every resource, a verify sweep, a cost receipt | A list of delete commands, no verification. Jobs, configs, ModelPackages and S3 output left behind | gpubox |
| Scale to zero | Default (IC at 0 copies, 0 instances), measured | Absent. "billed by the hour … even when idle" | gpubox |
| Cost before action | $/h at plan, min and max cost at consent [pd] | Pricing API for recommendation rows only. Links to pricing elsewhere | gpubox |
| Model and code breadth | Any HF ID, own code (Ray), own image, TEI, vLLM | JumpStart base models and serverless-customized LoRA only. "HuggingFace-trained, BYO container" out of scope | gpubox |
| Tags and IAM | Tags at create, scoped operator and runtime roles, IAM denials tested (M0 (h)) | Post-hoc endpoint tag only. Broad managed policy, no caller policy | gpubox |
| Private access | SigV4 through the local proxy, optional network isolation | SageMaker runtime calls from the notebook. Nothing public either | gpubox, slightly (isolation option) |
| GPU AMI, CUDA and capacity | Measured AMI rule, long capacity waits with progress (M0 (e)) | Blames the family. Advises "contact your account team" | gpubox |
| **Performance measurement** | None yet | Managed AIPerf benchmark, sweep method, comparisons, a disciplined headline | **aws-ai-ml** |
| **Instance recommendation** | First CPU type with quota from a 3-type allowlist | JumpStart tested configs, recipe hosting configs, and AWS's recommendation job with kernel tuning or speculative decoding on real GPUs | **aws-ai-ml** |
| Model selection | User supplies the ID | Deterministic Hub catalog filtering, licenses, EULA status | aws-ai-ml |
| Lifecycle breadth | Deploy (training is M1c) | Fine-tune, evaluate, MLflow, training, processing, Bedrock LoRA | aws-ai-ml |
| Distribution | Not public yet | Official AWS, 2,958 installs, a preinstalled SageMaker Studio image [blog] | aws-ai-ml |

## 6. Gaps and errors in aws-ai-ml, checked against AWS docs

| # | aws-ai-ml says or does | AWS docs say | Effect for gpubox |
|---|---|---|---|
| 1 | "there is **no duration-based stop** parameter; `benchmark_duration` in the results is *measured* (an output)" (`benchmarking-guidance.md`) | The workload spec takes `benchmark_duration` ("Duration of the benchmark in seconds"), plus `request_rate`, `max_concurrency`, `request_rate_mode` and `arrival_smoothness` [workload-doc] | Offer time-boxed and open-loop runs |
| 2 | Warmup "is not wired into the standard template … if the runtime's AIPerf workload exposes a warmup control" | The spec has `warmup_request_count`, `warmup_duration`, `warmup_concurrency`, `warmup_request_rate` and `warmup_grace_period` [workload-doc] | Warm up by default in `bench` |
| 3 | Never uses `goodput` | `goodput` takes SLOs such as `"time_to_first_token:100 inter_token_latency:10"` and reports `goodput` and `good_request_fraction` [workload-doc] | Report goodput at the user's SLO |
| 4 | Benchmark template leaves `inference_components` commented out | "If your endpoint is configured for inference components but you don't specify InferenceComponents … the job fails" [bench-doc] | Always pass the IC |
| 5 | Recommendations exclude LoRA ("not LoRA adapters") | `CreateAIRecommendationJob` has `AdapterSource` (LoRA as model packages or S3), and `OptimizeModel` includes quantization [rec-create] | The skill is behind the API |
| 6 | Speculative decoding "Improves latency but requires a compatible draft model". Kernel tuning "Improves throughput" (`interpreting-results.md`) | "goal-aligned optimizations such as speculative decoding for throughput and kernel tuning for latency". The speculator "is trained to align with the primary model's data distribution" [rec-overview][rec-start] | Label optimizations from the API's `OptimizationDetails`, not from the skill text |
| 7 | "The recommendation job does not calculate cost directly" | The overview promises results with "cost per configuration", and `cost` is "Cost per hour of the deployment configuration" [rec-overview][rec-start]. Whether `ExpectedPerformance` carries a cost row is unverified | Read the job's cost if present. Still check it with Price List |
| 8 | `aws pricing get-products --service-code AmazonSageMaker --filters ...` with no Region | The Price List API exists only at `api.pricing.us-east-1`, `eu-central-1` and `ap-south-1` [pricing-endpoints]. 5 of the 7 optimization Regions have no endpoint, so an agent using the endpoint's Region fails (inferred) | Always call Price List in us-east-1 |
| 9 | `collect_diagnostics.py` returns "recent container logs" with `filter_log_events(…, limit=100)` | "By default, the events are returned in ascending timestamp order (oldest first). To return events in descending timestamp order (newest first), set the startFromHead parameter to false" [filterlogs] | It shows the **oldest** 100 events of the 15-minute window. gpubox `logs` must read newest first and paginate |
| 10 | Diagnostics queries only `EndpointName`+`VariantName` and `/aws/sagemaker/Endpoints/<name>`, and its IAM policy grants only that log group | IC invocation metrics filter by `InferenceComponentName`, and per-copy utilization is in `/aws/sagemaker/InferenceComponents` [cw-metrics]. gpubox's spikes and reaper also handle a per-IC log group, `/aws/sagemaker/InferenceComponents/<ic>` (`tests/spike/sm.py:245`, `src/gpubox/bootstrap/gpubox.yaml:206`). AWS's log-group table doesn't list it [cw-logs] | aws-ai-ml can't diagnose gpubox's IC-only endpoints properly |
| 11 | Bedrock "Auto-scales instantly with no capacity planning … Pay per request". CMI summary: "Pay per request — no cost while idle" | CMI "optimizes the hardware use by removing the models that are not active", so a call returns `ModelNotReadyException` while it restores [cmi-invoke]. Billing is running copies × CMUs × per-minute rate, "over 5-minute billing windows" [cmi-cost] | gpubox's consent text for `bedrock-import` must say per-copy-minute, not per-request |
| 12 | "a CUDA-13 vLLM image won't start on `ml.g5`, capped at CUDA 12.4. Deploy on a newer GPU family" | `InferenceAmiVersion` `al2023-ami-sagemaker-inference-gpu-4-1` gives driver 580 and CUDA 13.0, with no instance restriction listed [pv-api]. Whether g5 accepts gpu-4-1 is unverified | The fix is the AMI (gpubox's rule), not the family |
| 13 | Static cost ordering "`g4dn` < `g5` ≈ `g6` < `g6e` < `p4d` < `p5`", cheapest first "regardless" | `ProductionVariant` also accepts ml.g7, ml.g7e, ml.p5.4xlarge, ml.p6-b200, ml.inf2 and ml.trn types [pv-api]. The order ignores them, and "cheapest" ignores fit (weights plus KV cache) (inferred) | gpubox should rank by measured or published fit and live prices, not a static order |
| 14 | Benchmark and recommendation templates pass no tags | Both APIs and `start_benchmark(tags=…)` accept tags [rec-create][sdk-builder] | Untagged jobs. Nothing for a reaper to find |
| 15 | No cost estimate for the recommendation job itself (2 to 10 h) | "no additional service fee … or use on-demand compute that is provisioned automatically" [rec-overview], so the compute is billable (inferred) | Price it at plan |
| 16 | Benchmark role from the endpoint model's `ExecutionRoleArn` | The job's role needs access "to your endpoint and output bucket" [bench-doc]. A model's runtime role often has neither (inferred) | gpubox needs a dedicated bench role |
| 17 | License table: `huggingface-vlm-qwen3-6-27b`, `-qwen3-5-27b`, `-qwen3-5-9b` and `-qwen3-5-4b` link to `Qwen/Qwen3-VL-27B`, `-9B` and `-4B` | The HF API returns 401 (not found publicly) for the Qwen3-VL-27B/9B/4B repos, and 200 with `license:apache-2.0` for `Qwen/Qwen3.6-27B`, `Qwen3.5-27B` and `Qwen3.5-9B` [hf-api] | The license names are right and the URLs wrong. Don't copy that table without checks |

Not verified: the "Up to 30% improved TTFT and throughput" figure for kernel tuning. Also not verified: "Cost target does not support customer-specified instance types". Also not verified: the 30 to 60 min and 2 to 10 h job durations, and whether the benchmark runner itself bills.

## 7. Sources

**aws-ai-ml (upstream `c84b7d7`, cloned to `/tmp/aws-ai-ml-study-1/repo`, identical to `/tmp/mfit-src/aws-toolkit`):**
- `skills/core-skills/aws-ai-ml/SKILL.md`
- `…/references/model-deployment/overview.md`
- `…/references/model-deployment/references/{deploy-jumpstart-sagemaker, deploy-oss-sagemaker, deploy-nova-sagemaker, deploy-oss-bedrock, deploy-nova-bedrock, code_output_guide, model-licenses}.md`
- `…/references/model-deployment/references/optimization/{benchmark-workflow, benchmarking-guidance, interpreting-results, recommendation-workflow, recommendation-options, recommendation-deploy, huggingface-to-s3}.md`
- `…/references/model-deployment/code_templates/{optimize-benchmark, optimize-recommendation, optimize-huggingface-to-s3, deploy-jumpstart-sagemaker, deploy-oss-sagemaker, deploy-nova-sagemaker, deploy-oss-bedrock, deploy-nova-bedrock}.py`
- `…/references/model-selection/{overview.md, references/select-for-deployment.md, references/model-selection.md, scripts/*.py}`
- `…/references/endpoint-diagnostics/{overview.md, references/minimum_iam_policy.md, scripts/collect_diagnostics.py}`
- `…/references/planning/**`, `…/references/use-case-specification/**`, `…/references/sdk-getting-started/**`, `…/references/directory-management/overview.md`
- skimmed: `…/references/{training-jobs, processing-jobs, finetuning, finetuning-technique, model-evaluation, dataset-*, manage-mlflow}/**`
- `plugins/aws-core/{.claude-plugin/plugin.json, mcp.json, README.md, com.anthropic.claude-code/hooks/hooks.json}`, `rules/aws-agent-rules.md`

**Other sources:**
- [gh-repo] `gh api repos/aws/agent-toolkit-for-aws`, 2026-10-12
- [gh-commits] `gh api 'repos/aws/agent-toolkit-for-aws/commits?path=skills/core-skills/aws-ai-ml'`
- [skills-sh] https://skills.sh/api/search?q=aws-ai-ml and https://skills.sh/api/search?q=sagemaker, fetched 2026-10-12
- [blog] https://aws.amazon.com/blogs/machine-learning/new-agent-skill-amazon-sagemaker-optimized-generative-ai-inference-for-your-coding-agent/
- [bench-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/generative-ai-inference-recommendations-benchmark.html
- [workload-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/generative-ai-inference-recommendations-workload-config.html
- [rec-overview] https://docs.aws.amazon.com/sagemaker/latest/dg/generative-ai-inference-recommendations.html
- [rec-start] https://docs.aws.amazon.com/sagemaker/latest/dg/generative-ai-inference-recommendations-get-started.html
- [rec-create] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateAIRecommendationJob.html
- [rec-describe] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeAIRecommendationJob.html
- [sdk-workload], [sdk-const], [sdk-builder] SageMaker Python SDK v3 `sagemaker-serve/src/sagemaker/serve/ai_inference_recommender/{workload.py, _constants.py, _model_builder_methods.py}` on `main` (https://github.com/aws/sagemaker-python-sdk), read 2026-10-12
- [cw-metrics] https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html
- [cw-logs] https://docs.aws.amazon.com/sagemaker/latest/dg/logging-cloudwatch.html
- [filterlogs] https://docs.aws.amazon.com/AmazonCloudWatchLogs/latest/APIReference/API_FilterLogEvents.html
- [pricing-endpoints] https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/price-changes.html (Endpoints)
- [pv-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ProductionVariant.html
- [cmi-invoke] https://docs.aws.amazon.com/bedrock/latest/userguide/invoke-imported-model.html
- [cmi-cost] https://docs.aws.amazon.com/bedrock/latest/userguide/import-model-calculate-cost.html
- CMI Regions and limits (they match the skill): https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html
- [hf-api] `https://huggingface.co/api/models/<repo>` for the Qwen repos in row 17, 2026-10-12
- Scale to zero (gpubox's existing source): https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-zero-instances.html

**gpubox context:**
- [pd] `docs/product-decisions.md`
- [spec] `docs/research/2026-10-12-deployment-spec.md`
- [host] `docs/research/2026-10-11-sagemaker-hosting-options.md`
- M0: `docs/spikes/2026-10-11-m0-results.md`
- [design] `docs/specs/2026-10-11-gpubox-design.md`
- interfaces: `docs/specs/2026-10-11-gpubox-interfaces.md`
- [bvr] `docs/specs/2026-10-11-sagemaker-build-vs-reuse.md` (S9)
- `docs/plans/2026-10-11-m1a-part-b-sagemaker.md`
- earlier skill research: `research/agent-skills/A-aws-sagemaker.md` §2, `research/agent-skills/00-overview.md`

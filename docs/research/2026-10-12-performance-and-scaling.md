# gpubox performance and scaling design (2026-10-12)

**Status:** the human accepted this design and all its recommended answers on 2026-10-12 ([product-decisions](../product-decisions.md)), and approved spikes PS1–PS4 and PS8–PS9. Nothing here is built yet.

It merges four research lenses: SageMaker serving, engine tuning, sizing and recommendation, and other platforms. Each lens was verified against primary sources. It also uses the aws-ai-ml lessons [awsml]. Lens claims the verifiers refuted were dropped, and corrected claims are used in their corrected form.

**The human's direction (binding):** "i want the best performance at much as possible, or the user can choose. so when we deploy on sagemaker for example, we can ask the user to choose the scale and also give them recommendation too. remember to research how to run optimal in sagemaker or any platform" [pd].

**Conventions:**
- `[key]` points to section 11. `(wiki: …)` cites the ml-review library.
- Labels: (opinion) is a design choice. (inferred) is my reasoning. (unverified) means nobody has checked it. (heuristic) is a rule of thumb.
- Prices are us-east-1 SageMaker hosting on-demand rates, from the price list published 2026-10-09 [price].
- No AWS account calls were made for this doc.

## 1. Summary

### Best performance by default

gpubox applies only defaults that don't change outputs.

**Engine settings that waste nothing (section 4):**
- **Ray:** threads match the reserved cores, the event loop isn't blocked, and requests are batched where the app supports it.
- **vLLM:** CUDA graphs and prefix caching stay on, and plan computes the context length. `gpu_memory_utilization` is set explicitly so plan's estimate matches the engine.
- **TEI:** the thread count doesn't oversubscribe the CPU.

**Scaling settings that already fit (keep them):** least-outstanding-requests routing, and the 10-second concurrency metric for target tracking [render].

**A faster wake (section 5).** With the instance still running, an explicit copy update served in 41 s in M0 (g). That was a TEI container. PS1 measured 234 s for today's Ray layout and 63–65 s once the bundle and weights share one S3 prefix with `DataCacheConfig` (section 8.1). M1b's starts on that layout took about 205 s, and spike K2 then dropped the cache (section 8.1). The alarm path took 6.5–7 min [prog]. So the local proxy and `gpubox ui` should wake the app explicitly. The GPU case with the instance still running isn't measured. M0 (c) estimated about 400 s for a vLLM IC start, and PS1 measures it (ML review, finding 12).

**Knobs that change outputs** are opt-in, behind an eval gate (4.6). These are quantization, FP8 KV cache, bf16 or int8 on CPU, and fewer diffusion steps.

### The user chooses the scale

`[scale] preset` picks one of four bundles:

| Preset | Behavior |
|---|---|
| `demo` (the default, today's `idle = "on"`) | scales to zero |
| `warm` | one copy always on |
| `auto` | 1 to N copies, following load |
| `fixed` | N copies |

`goal` (`balanced`, `latency`, `throughput` or `cost`) tunes three things: the instance pick, the engine profile and the scaling target. Each preset maps to concrete SageMaker settings, with EKS and Bedrock equivalents (section 2).

The agent asks one question ("how will this be used?"). It passes the answer to `plan` and doesn't pick a preset itself.

### How the recommendation works

`plan` ranks the options in code. It makes no billed or write AWS call.

**Inputs:**
- Hugging Face Hub metadata
- the staged file sizes
- the instance table
- the quota reads plan already does
- stored bench results

**What plan shows:** 3–4 rows. Each row has the $/h while idle and the $/h at max. It also has the worst case per day, the wait for the first request after idle, and a speed figure.

**Where each number comes from:** every number carries a label: measured in this account, AWS-published, estimate or unknown. One row is marked recommended, with its reasons. The human picks a row at consent, and the pick goes into the plan hash.

**Measurements replace estimates.** `gpubox bench` finds the concurrency knee, then sets the scaling target and max copies from it (section 6).

### Limits today

On the 3-type allowlist, one copy fills one instance (M0 (i)). So every scale-out is an instance launch: about 6 min on CPU, and longer on GPU.

The biggest levers are off the allowlist:
- more CPU cores for vLLM
- CPU instances that hold several copies
- the L40S GPU.

Plan names these as "recommended, not enabled". Widening the allowlist stays the human's call (section 7).

## 2. Scale presets the user picks

### 2.1 Presets

| Preset | For | Copies (min..max) | Scale to zero | First request after idle | Idle cost |
|---|---|---|---|---|---|
| `demo` (default) | demos, internal tools, trying a model | 0..1 | yes | CPU about 6–7 min, GPU about 15 min (measured, 5.1) | $0 |
| `warm` | interactive apps that can't wait | 1..1 | no | no wait | $/h × 1 |
| `auto` | sustained API traffic | 1..N (0..N allowed) | only if min = 0 | no wait at min 1. Each new copy takes about 6 min (M0 (i)) | $/h × min |
| `fixed` | a known busy window, batch work, benchmarks | N..N | no | no wait | $/h × N |

A fifth preset, `scheduled` (warm during set hours, zero otherwise), would come after spike PS9 (opinion). Scheduled actions can set min and max on a schedule [aas-tt]. M0 (f) tried one on a Creating IC, where it had no effect, so PS9 tests one on an InService IC.

### 2.2 Goals

| Goal | AWS's name for it [rec-start][awsml] | Instance pick | Engine profile (section 4) | Target after a bench |
|---|---|---|---|---|
| `balanced` (default) | best price-performance | lowest estimated $ per request. Until there's an estimate, table order | engine defaults | 0.7 × knee |
| `latency` | `ttft-ms` | fastest estimated | small batches, vLLM `interactivity`, and speculative decoding where a head exists (after PS6) | 0.5 × knee |
| `throughput` | `throughput` | lowest estimated $ per token or request at the knee | big batches, vLLM `throughput` | 0.85 × knee |
| `cost` | `cost` | cheapest feasible $/h | engine defaults | 0.85 × knee |

The factors in the last column are opinion:
- **0.5** is AWS's suggested starting SAFETY_FACTOR, but AWS gives it for a requests-per-second target on `InvocationsPerInstance` [loadtest]. Applying it to concurrency per copy is gpubox's extrapolation, and PS8 tests it.
- **The others** follow AWS's advice to set the target "as high as possible with a reasonable buffer" [aas-tt].

### 2.3 SageMaker mapping

| Setting | `demo` | `warm` | `auto` | `fixed` |
|---|---|---|---|---|
| Instance | `instance_type` if set. Otherwise the goal's pick among feasible types | same | same | same |
| IC reservation | CPU: 2 cores + 4096 MB. GPU: 1 core + 512 MB + 1 GPU (the M0 rule, [render]) | same | same | same |
| Copies per instance | 1 on every allowlisted type (measured, M0 (i), (c)) | 1 | 1 (more on bigger types, after PS7) | 1 |
| Scalable target min..max | 0..1 | 1..1 | min..N | N..N |
| `MaxInstanceCount` | 1 | 1 | ceil(N ÷ copies per instance) | same |
| Policies | target tracking + step-scaling wake alarm (today) | target tracking, never below 1. No wake alarm | target tracking at `target`, plus an `InvocationsPerCopy` guard policy (opinion, [as-fast]). Wake alarm only if min = 0 | none |
| Metric | `ConcurrentRequestsPerCopyHighResolution` (10 s) | same | same | n/a |
| Cooldowns, out / in | 60 s / 300 s (today) | same | same | n/a |
| Routing [routing] | `LEAST_OUTSTANDING_REQUESTS` | same | same. `PREFIX_AWARE` opt-in | same |
| Placement | n/a (1 copy) | n/a | `SPREAD` + AZ balance for `latency` once an instance holds more than 1 copy. `BINPACK` otherwise [ic-sched] | `BINPACK` |
| Scale-in policy | `IDLE_RELEASE` (today) | same | same | same |

**Scaling.**
- With several target-tracking policies, the target scales out if any policy says so, and scales in only when all agree. The default IC cooldown is 300 s [aas-tt].
- The high-resolution metric speeds up scale-out only. Scale-in runs at the standard speed [as-policy].
- AWS warns that a policy on concurrency alone can scale in after a sudden drop, and suggests adding an invocations policy as a guard [as-fast].

**Reservations.** An IC reservation is a placement reservation, not a cap (M0). The API calls the CPU field "the number of CPU cores to allocate" and doesn't say whether that means vCPUs or physical cores [ic-req]. PS3 finds out. IC utilization metrics are normalized against the reservation [cw-sm], so gpubox doesn't scale on them.

**`PREFIX_AWARE` routing** needs at least 2 instances.
- **Vendor benchmark** (concurrency not stated) [prefix-blog]:
  - Llama 3.1 70B across 7 ml.p5.48xlarge, with 8k-token shared prefixes: P50 TTFT fell 71–77% and P90 33–37%.
  - Short-context ShareGPT traffic: only 13–16%.
- **When gpubox offers it:** only for LLMs with shared prefixes, when max instances ≥ 2.

**Quotas.** Every instance type's endpoint quota defaults to 0, including c6i, c7i and g6. Two more quotas apply: 4 instances across active endpoints and 4 per endpoint. All three are adjustable [quotas].
- Plan checks all three against the preset's max instances.
- Today `needed` is always 1 [pre].

**Bulk offline work:** use `fixed` and batch on the client. Async endpoints can't target ICs: `InvokeEndpointAsync` has no `InferenceComponentName` (botocore model, per the SageMaker lens). Async stays later.

### 2.4 Default targets per engine (before any bench)

The target is the number of in-flight requests per copy.

| Engine | Target | Why |
|---|---|---|
| Ray app (today's template) | 2 | Ray's own `target_ongoing_requests` default is 2, with `max_ongoing_requests` 5 [ray-as]. Today's 5.0 [render] equals the replica's cap, so it leaves no headroom |
| Ray app with `@serve.batch` (after PS4) | the batch size (8) | with `max_ongoing_requests` 16 so a batch can fill (opinion) |
| TEI | 12 | Baseten's starting point for TEI [baseten] |
| vLLM | min(8, max(1, ⌊0.5 × estimated concurrency at the expected request length⌋)). The expected length is the user's `--context` if given, else min(`max_model_len`, 8192). So the reasoning-model context (3.2) doesn't pull the target to 1 (ML review, finding 9) | the KV estimate (3.2). Together's default in-flight target is 8 [together]. Baseten starts vLLM at 32–128 [baseten], so 8 is conservative on small models |
| Diffusion (Ray CUDA) | 1 | one image per GPU at a time. Baseten starts SDXL at 1 [baseten] |
| Own image | 1 | unknown until a bench |

The target matters only when max > 1. With max 1, it only decides when an idle copy goes to zero.

### 2.5 EKS and Bedrock equivalents

**EKS** (design only. The M4 gate applies):

| Setting | `demo` | `warm` | `auto` | `fixed` |
|---|---|---|---|---|
| Ray Serve | `min_replicas` 0, `downscale_to_zero_delay_s` 900 (if unset, Serve waits `downscale_delay_s`, 600 s [ray-as]) | `min_replicas` 1 | min..max. `target_ongoing_requests` = target. `max_ongoing_requests` = 1.2–1.5 × target [ray-as] | `num_replicas` N |
| First request at zero | Serve holds it through the cold start. No 400 [ray-as] | n/a | n/a | n/a |
| Routing | Power of Two Choices (the default) | same | `PrefixCacheAffinityRouter` (alpha) for LLMs with max > 1. Needs `enable_prefix_caching` [ray-prefix] | same |

Four EKS caveats:
- **Ray Serve LLM** defaults `target_ongoing_requests` to 1e9. A partial user `autoscaling_config` keeps that value (ray-2.59.0 source) [ray-llm-const][ray-dict]. So gpubox always sets it explicitly.
- **Pod GPU affinity** must use `Gt`: Kubernetes rejects `Gte` in pod affinity [k8s-val][karp].
- **At zero**, the head pod keeps running (inferred).
- **Upgrades:** model changes through `serveConfigV2` update in place. RayCluster spec changes create a second cluster [kuberay-svc].

**Bedrock:**
- **Serverless** (`target = "bedrock"`):
  - There are no copies, so the preset doesn't apply. Plan says so.
  - `goal` maps to a service tier [br-tiers][br-price]:
    - `latency` → Priority (+75%)
    - `balanced` → Standard
    - `cost` and `throughput` → Flex (−50%) where it's offered, or Batch.
  - Use a geographic cross-Region profile where the model has one, at standard price [br-cris].
  - Keep `max_tokens` tight on `bedrock-mantle`, which reserves `max_tokens` against input TPM [br-scale].
- **Custom Model Import** (v1.1):
  - **No scale knobs:** Bedrock manages copies itself.
  - **Billing:** per CMU-minute, in 5-minute windows [br-cmi-cost].
  - **Cold start:**
    - Requests can wait up to about 5 min before `ModelNotReadyException` [br-cmi-inv].
    - The pricing page says it scales to zero after 5 idle minutes and restarts in "tens of seconds" [br-price].
    - Plan shows "up to ~5 min".
  - **Tooling:** CMI can't be managed through CloudFormation [br-cmi].

### 2.6 `gpubox.toml` v2: the `[scale]` table

```toml
[scale]                     # optional; replaces idle (setting both is refused) and the M2 max_instances key
preset = "demo"             # demo | warm | auto | fixed
goal = "balanced"           # balanced | latency | throughput | cost
# min = 1                   # copies; auto only (0 allowed: scale to zero with autoscaling)
# max = 3                   # copies; auto and fixed; plan checks three quotas; worst case = max instances x $/h
# target = "auto"           # in-flight requests per copy; auto = latest matching bench x goal factor, else the engine's default in section 2.4
# routing = "auto"          # auto = least-outstanding; prefix-aware: vLLM with >= 2 instances only
```

**Rules:**
- **Back-compat:** `idle = "on"` in a v1 or v2 file loads as `demo`, and `"off"` as `warm`. `init` writes `preset = "demo"`.
- **Allowed keys per preset:** `demo` and `warm` refuse `min` and `max`. `fixed` takes `max` only.
- **Explicit instance:** a top-level `instance_type` wins over the goal's pick. Plan says when the recommender would pick another type.
- **Plan hash:** plan shows the resolved values (min, max, target, routing, and the engine env the goal sets). All of them go into the plan hash.

**When a change applies** (this extends the deployment spec's redeploy table, 7.2 [spec]):

| Change | Path |
|---|---|
| `preset`, `min`, `target`, or `max` within the rendered `MaxInstanceCount` | runtime change, through Application Auto Scaling |
| `max` above `MaxInstanceCount`, or `routing` | new endpoint config (M1a: `down` then deploy, with the outage shown) |
| `goal`, when it changes engine env | new Model (Model swap) |

**CLI:**
- `gpubox plan --scale demo|warm|auto|fixed [--goal G] [--min N] [--max N] [--target N]` overrides the file for one plan. The overrides go into the plan hash.
- `gpubox scale <preset> [...]` writes `[scale]`, then runs plan, consent and a runtime apply.
- `gpubox recommend [--use demo|app|api|batch] [--peak-concurrency N] [--context N] [--slo p95=500ms] [--offline] [--json]` prints the ranked table. It never writes.

**From the user's words to a preset.** The mapping is deterministic, copied from aws-ai-ml's fixed tables [awsml]:

| The user says | Preset | Goal |
|---|---|---|
| demo, try, test, occasional, internal | `demo` | `balanced` |
| always on, a few users, no waiting | `warm` | `balanced` |
| API, production, many users, steady or slowly growing | `auto` | `balanced` |
| spiky, bursts, launches, a campaign | `auto` with `min` sized for the burst, or `fixed` | `latency` |
| fast, low latency, chat | (keep the preset) | `latency` |
| batch, backfill, a known window, benchmark | `fixed` | `throughput` |
| cheapest | (keep the preset) | `cost` |

If the user's word isn't in the table, the agent asks. It must not guess.

**Bursts are faster than scale-out (ML review, finding 7).** On the allowlist, every new copy is a new instance. That takes about 6 min on CPU (M0 (i): 372 s) and 9 min or more on GPU (5.1). Target tracking can follow a ramp slower than that, but not a burst. Requests in a burst queue in the copies that already run, or time out, until the new copy serves.
- **Sizing:** for bursty use, plan sizes `min` to the burst, ⌈burst rps ÷ (goal factor × rps per copy)⌉, and shows what that min costs while idle. Before a bench, it asks for the burst size and labels the result an estimate.
- **Min 1 anyway:** the user can keep min 1. Consent then says "a burst above N in-flight requests waits about 6 min (CPU) or 9+ min (GPU) for new capacity".
- **Ramps:** `auto` with min 1 stays the pick for traffic that grows more slowly than the add-a-copy time.

### 2.7 What consent shows

These lines are added to today's consent text [consent]:

| Line | Content |
|---|---|
| `scale:` | preset, goal, min..max copies, copies per instance, target |
| `cost:` | $/h at min. $/h at max. Worst case per day and per 30 days at max. For `demo`, the cost of one wake cycle. Today's startup-failure bound, (timeout + 5 min) × $/h × max instances [ifc] |
| `timing:` | first request after idle (with its source). Time to add a copy. Idle tail to 0 copies and to 0 instances |
| `ceiling:` | `MaxInstanceCount`, and the three quotas, free and in use |
| `speed:` | measured (with date), AWS-published, estimate, or none |
| `knobs:` | the engine env the goal resolves to. Any quality-changing knob, with its eval status |
| `wake:` | explicit (UI or proxy) or alarm only (5.2) |

Example for `auto` on CPU. The quota numbers are illustrative.

```
gpubox deploy my-app-3fa9c2
  where:    account <test-account>, region us-east-1
  instance: ml.c6i.xlarge   price: $0.204/h (static us-east-1 rate, 2026-10-11)
  scale:    auto, goal balanced: 1 to 3 copies, 1 copy per instance; adds a copy above 2 in-flight requests per copy
  cost:     idle $0.204/h · up to $0.612/h · worst case $14.69/day, $440.64/30 days at 3 copies
            a failing start bills up to $0.36 before gpubox reports it (35 min x $0.612/h)
  timing:   no wait at 1 copy; each new copy is a new instance, ~6 min (M0 (i): 372 s)
  ceiling:  MaxInstanceCount 3 · L-28FF72CA ml.c6i.xlarge: 7 free · 4 per endpoint · 3 free across endpoints
  speed:    none yet (run gpubox bench)
  wake:     n/a (min 1)
```

The same lines for `demo` on GPU:

```
  scale:    demo: 0 to 1 copy; 0 copies after ~13 min idle, instance released after ~25 min (M0 (j))
  cost:     idle $0 · up to $1.1267/h · worst case $27.04/day, $811.22/30 days · one wake cycle ~$0.75
  timing:   first request after idle ~15 min (M0 (j): alarm wake from 0 instances)
```

**Cost of one wake cycle** (inferred: billing is assumed to run from the wake until the instance is released):
- **CPU:** (6.1 + 27.4) min × $0.204/h ≈ $0.11.
- **GPU:** (14.7 + 25.4) min × $1.1267/h ≈ $0.75.

## 3. The recommendation engine at plan

### 3.1 Inputs

Nothing here makes a billed or write AWS call.

| Input | From |
|---|---|
| Weight bytes | the staged file list (plan already lists every file and the total [spec]), else Hub `?expand[]=safetensors` [hf-api]. Never parameters × dtype: Qwen3-8B-FP8 is 9.44 GB because its embeddings and `lm_head` stay bf16 |
| Architecture | Hub `config.json`: layers, KV heads, `head_dim` (else hidden size ÷ heads), `max_position_embeddings`, `tie_word_embeddings` [q8cfg] |
| Engine or image | the engine catalog. An own image gets "unknown" speed |
| Instances | `instances.json`: type, vCPU, memory, GPU model and memory, $/h, quota code [allow]. Add GPU bandwidth and physical cores |
| Quotas | plan's existing read-only Service Quotas and endpoint reads [pre]. `--offline` marks them unknown |
| From the user | preset, goal, context length, peak concurrency, SLO |
| Measurements | the bench store (6.4) and wake records per account |

**Don't use** the Hub's `usedStorage`: it counts git history. Qwen3-0.6B reports 4.5 GB for 1.5 GB of weights [hf-api].

**hf-mem** (MIT) reads only safetensors headers and has an experimental KV estimate [hfmem]. gpubox can copy the method rather than depend on the package (opinion).

### 3.2 Memory estimate

**LLMs on vLLM:**

```
budget        = GPU memory x U                  U = 0.90, set explicitly as SM_VLLM_GPU_MEMORY_UTILIZATION
overhead      = max(1.5 GB, 0.10 x weights)     activations, CUDA graphs, runtime (heuristic; PS5 calibrates)
kv_per_token  = 2 x layers x kv_heads x head_dim x kv_bytes
kv_tokens     = (budget - weights - overhead) / kv_per_token
concurrency   = kv_tokens / max_model_len       full-length sequences at once
feasible      = concurrency >= 1
step_s        = (weights + B x mean_context x kv_per_token) / bandwidth
                                                one decode step for B streams reads the weights once plus every live sequence's KV
per_stream    = 1 / step_s                      ceiling in tok/s; expected 50-70% of it (heuristic)
aggregate     = B x per_stream
```

**Sources for the formulas:**
- the KV formula (wiki: ml-architectures/attention §"KV-Cache Memory Formula")
- the rule that weights plus KV must fit at the target batch (wiki: ml-training/inference-optimization §"10. Performance-Tuning Playbook")
- the KV read per decode step: decode "reads the entire KV-cache for each new token" (wiki: ml-architectures/attention §"Prefill vs Decode"). The wiki's MBU formula counts weight bytes only (wiki: ml-training/inference-optimization §"1. Mental Model: Roofline, Prefill vs Decode, MBU vs MFU"). That's fine at batch 1 with a short context, but not when the KV is full (ML review, finding 1).

**When the KV formula applies (ML review, finding 2).** It holds only for decoder-only models with full attention in every layer. Each layer must have one K and one V per KV head (MHA, MQA, GQA). Qwen3, Llama 3 and Qwen2.5 are examples. gpubox hosts any model, so plan checks `config.json` first. For the cases below, it labels the KV estimate "unknown" instead of computing a wrong one:
- **MLA** (`kv_lora_rank` present: DeepSeek-V2/V3, Kimi-K2). The cache holds a compressed latent per layer, not K and V per head. So the formula overstates it many times over (wiki: ml-architectures/attention §"Multi-Latent Attention (MLA)").
- **Sliding-window or mixed local/global layers** (`sliding_window` in use, or `layer_types`: Gemma 2 and 3, gpt-oss, Mistral 7B). Windowed layers stop growing at W tokens (wiki: ml-architectures/attention §"Sliding Window Attention").
- **Hybrid linear-attention or state-space layers** (Mamba or DeltaNet blocks). Those layers keep a constant state per sequence (wiki: ml-architectures/attention §"Decision Table").
- **Multimodal configs** (`vision_config`, `audio_config`). The encoder's activations and vLLM's multimodal cache aren't in the overhead term [vllm-opt].
- **fp32 checkpoints.** vLLM's `dtype=auto` loads FP32 models at FP16 [vllm-model], so file bytes overstate GPU weights 2×. Here plan halves the weight bytes instead of giving up.

**Missing config fields:**
- No `num_key_value_heads` means MHA, so plan uses `num_attention_heads`.
- No `head_dim` means hidden size ÷ heads, and only then. Qwen3-0.6B shows why this matters: 1024 ÷ 16 = 64, but its `head_dim` is 128 [q06cfg].

**In the unknown cases,** feasibility falls back to the weights rule (weights × 1.5 ≤ GPU memory). vLLM itself refuses to start when one `max_model_len` sequence doesn't fit, which bounds the cost of a wrong guess at one IC start. The row says "KV: unknown, measured at first start", and the log line below fills in the number.

**Why gpubox sets U.** vLLM 0.30 defaults to 0.92 [vllm-cache]. AWS's DLC doc says 0.9 [dlc-vllm-cfg]. The vLLM default was 0.9 until 2026-04-21. Setting U explicitly makes the estimate and the engine agree.

**Context length.** `max_model_len` = min(user context, model maximum, 8192 by default). Otherwise vLLM uses the model maximum, which is 40,960 for Qwen3 (wiki: ml-libraries/vllm §"Gotchas").

**Reasoning models need room to think (ML review, finding 3).** A fixed 8,192 cap changes outputs for thinking models.
- **Why:** Qwen3 thinks by default. Its card recommends 32,768 output tokens for most queries, and 38,912 for hard math and code [q06card]. A request that hits the cap ends with `finish_reason: "length"`, often before the answer.
- **Detection:** the chat template has a thinking switch (`enable_thinking`, `<think>`).
- **Default for those models:** the model maximum where it fits at concurrency ≥ 1. Qwen3-0.6B on an L4 fits about 162k ÷ 40,960 ≈ 4 full sequences at once. vLLM 0.30 can also auto-fit with `--max-model-len auto` [vllm-model].
- **Where it doesn't fit** (Qwen3-8B bf16 on an L4 holds about 24k tokens), plan offers the choices at consent under `knobs:`. Each is quality-affecting and labeled so: a shorter cap, thinking off per request, FP8 weights (eval-gated), or a bigger GPU.
- **Visibility:** `bench` and `status` report the share of `length` finishes.

**If concurrency is below the target,** plan does one of three things:
- lowers `max_model_len`
- suggests an FP8 checkpoint (an eval-gated knob)
- names a bigger GPU.

**Calibration from real runs.** vLLM logs "GPU KV cache size: N tokens, Maximum concurrency for M tokens per request: X" once at startup [vllm-kvlog]. `gpubox logs` reads it. gpubox stores the ratio of measured to estimated per engine × GPU and applies it to later estimates (opinion).

**Other models** keep the M1a rule [allow]:
- **GPU:** weights × 1.5 ≤ GPU memory.
- **CPU:** weights × 1.5 ≤ 0.75 × RAM.
- **Also:** the IC reservation must fit. Copies per instance is the measured value where one exists (1 on all three allowlisted types), else "1 (estimate)".

**Worked examples on ml.g6.xlarge** (L4: 24 GB, 300 GB/s [l4]. U = 0.90. 8,192-token context. bf16 KV unless noted). The arithmetic is mine (opinion). Sizes are from the HF API [hf-api], and the architectures from the configs [q8cfg][q4cfg].

| Model | Weights | KV per token | KV room | Full 8k sequences at once | Decode, 1 stream, short context: ceiling / expected | Decode with the KV full (every sequence at 8k): ceiling per stream / total |
|---|---|---|---|---|---|---|
| Qwen3-0.6B bf16 | 1.50 GB | 112 KiB | ~18.6 GB ≈ 162k tokens | ~20 | ~200 / ~100–140 tok/s | ~15 / ~295 tok/s |
| Qwen3-4B bf16 | 8.04 GB | 144 KiB | ~12.1 GB ≈ 82k tokens | ~10 | ~37 / ~19–26 tok/s | ~15 / ~150 tok/s |
| Qwen3-8B bf16 | 16.38 GB | 144 KiB | ~3.6 GB ≈ 24k tokens | ~3 | ~18 / ~9–13 tok/s | ~15 / ~45 tok/s |
| Qwen3-8B-FP8 | 9.44 GB | 144 KiB | ~10.7 GB ≈ 72k tokens | ~9 | ~32 / ~16–22 tok/s | ~15 / ~130 tok/s |
| Qwen3-8B-FP8 + FP8 KV | 9.44 GB | 72 KiB | ~10.7 GB ≈ 145k tokens | ~18 | same | ~15 / ~265 tok/s |

How to read the decode columns:
- **Ceiling, 1 stream, short context** = bandwidth ÷ weight bytes. Single-stream decode is bound by memory bandwidth (wiki: ml-training/inference-optimization §"1. Mental Model: Roofline, Prefill vs Decode, MBU vs MFU").
- **Ceiling with the KV full** = `step_s` above. With every KV slot in use, one step reads the weights plus the whole KV room. That room is about 20 GB on every row. The step takes (21.6 − 1.5) GB ÷ 300 GB/s ≈ 67 ms. So each stream gets about 15 tok/s at most, whatever the model. The total is about 15 × the sequence count (ML review, finding 1. The arithmetic is mine).
- **One long stream** pays for its KV too. Qwen3-0.6B at an 8k context reads 1.50 + 0.94 GB per step, so its ceiling is about 123 tok/s, not 200.
- **Expected** = 50–70% of the ceiling (heuristic). The wiki calls 70% MBU healthy for a 7B model in FP16 (same section).
- **Plan never shows a ceiling as the expected speed.** It never shows a single-stream speed next to a concurrency figure without the per-stream speed at that concurrency.
- **Small models:** for the 0.6B model, per-step overhead probably matters more than bandwidth at batch 1 (inferred).

**Prefill estimate:** 2 × parameters × input tokens ÷ (dense TFLOPS × 0.4) (heuristic). The wiki calls prefill MFU above 40% healthy (same section).
- L4 has about 121 dense BF16 TFLOPS [l4].
- So a 2k-token prefill takes about 65 ms on the 0.6B model and about 0.7 s on 8B.

**vLLM's CPU rule.** vLLM 0.30 needs at least 2 + N physical cores for N GPUs. One core is for the API server, one for the engine core, and one per GPU worker. Fewer "significantly degrade throughput and latency" [vllm-opt].
- ml.g6.xlarge and ml.g6e.xlarge have 2 physical cores. ml.g6.2xlarge and ml.g6e.2xlarge have 4 [ec2-cpu].
- Plan warns on g6.xlarge and names g6.2xlarge (+$0.095/h) as "recommended, not enabled".
- PS5 measures the real effect.

### 3.3 Feasibility

A row is feasible only when all of these hold:
- the type is on the allowlist
- the model fits (3.2)
- the type has the right accelerator
- the per-type quota has at least max instances free
- the account-wide quota (default 4) and the per-endpoint quota (default 4) also have room [quotas].

Infeasible rows still appear. Each shows its first failing check and the fix: a quota code and URL, or "ask to add this type".

### 3.4 Ranking rules

The rules are deterministic, applied in this order:
1. **Preset:** from the user's words (the 2.6 table). The default is `demo`.
2. **Instance:** the goal's pick among feasible types (2.2). Ties go to table order in `instances.json`.
3. **Rows:** for the chosen instance, show the recommended preset plus the other presets that fit the stated use. Always show `demo` and `warm`. Show `auto` when the user gives a peak. Show a Bedrock row when the model is on Bedrock [pd].
4. **Recommended row:** mark one row "recommended", with up to 3 reasons from a fixed list. The reasons are the stated use, idle cost, wake time, fits with headroom, quota, or a measured knee.
5. **LLMs on Bedrock:** also print the wiki's rule (wiki: ml-training/inference-optimization §"12. Anti-Patterns"). Below about 10M tokens a day, a managed API usually costs less than self-hosting. That rule is framed for an H100 and gives no method, so it's labeled a heuristic.

### 3.5 Evidence labels

Measured numbers override everything below them.

| Label | When | Example |
|---|---|---|
| measured (with date) | a bench or wake record in this account whose keys match (6.4) | "knee 4 concurrent, 4.1 rps" (illustrative) |
| gpubox-measured | spike results per engine × type | "CPU wake ~6–7 min (M0 (b), [prog])" |
| AWS-published | AWS's recommendation job, JumpStart benchmarks [awsml] | |
| estimate | the formulas in 3.2 | "decode ~16–22 tok/s for 1 stream (roofline)" |
| unknown | nothing applies | own images. Non-LLM speed |

A stale measurement, whose keys no longer match, shows as "measured on a different config". It doesn't set the target.

### 3.6 Example `recommend` output (illustrative)

```
scale options for my-app-3fa9c2 (fastino/gliner2-base-v1, ray-cpu, weights 0.83 GB)
fit:   ml.c6i.xlarge ok (needs 1.25 GB of 6.4 GB usable) · ml.c7i.xlarge ok · no GPU needed
quota: L-28FF72CA ml.c6i.xlarge 7 free · 4 per endpoint · 3 free across endpoints · c7i: 0 (L-9A5FC4CF)

preset          instance        copies  $/h idle  $/h max  worst/day  first request after idle
  demo (rec.)   ml.c6i.xlarge   0..1    $0        $0.204   $4.90      ~6-7 min (M0 (b), Task 10); ~$0.11 per wake
  warm          ml.c6i.xlarge   1..1    $0.204    $0.204   $4.90      no wait
  auto 1..3     ml.c6i.xlarge   1..3    $0.204    $0.612   $14.69     no wait; a new copy takes ~6 min (M0 (i))
speed: unknown; run `gpubox bench` after deploy
why demo: you said "demo"; idle costs $0
not enabled: ml.c7i.2xlarge ($0.428/h) may hold 2 copies, so a copy could be added on a running instance (PS7)
```

For an LLM, the fit lines would read like this (an estimate. The vLLM preset waits on the breadth gate):

```
fit (estimate): ml.g6.xlarge L4 24 GB: weights 1.50 GB, KV room ~18.6 GB = ~162k tokens = ~20 requests at 8,192 tokens
  decode ~100-140 tok/s for 1 request with a short context; ~7-10 tok/s each (~150-210 total)
    with all 20 at 8,192 tokens (roofline at 50-70%, KV reads included; not measured)
  warning: vLLM wants >= 3 physical cores; ml.g6.xlarge has 2. ml.g6.2xlarge has 4 (+$0.095/h, not enabled)
```

## 4. Per-engine performance defaults

The principle: settings that don't change outputs are on by default. Settings that change outputs stay off until the user opts in and an eval passes. Two wiki passages back this:
- "Always benchmark on your eval set" (wiki: ml-training/inference-optimization §"4.1 Quantization")
- the "Quantization is free" anti-pattern (§"12. Anti-Patterns").

### 4.1 vLLM

**The image:** AL2023 `vllm:server-sagemaker-cuda-v2.6`, which is vLLM 0.30.0 built from commit ec4a3a5 [dlc-vllm]. The latest upstream is v0.31.0 (2026-10-05). Docs are pinned to the DLC's build.

**The env contract** [dlc-args]:
- Any `SM_VLLM_<NAME>` becomes `--<name>`, and a JSON value passes through as one token.
- A value of `false` drops the flag entirely. So turning off a feature that's on by default needs `SM_VLLM_NO_<FLAG>=true`. gpubox's knob layer writes the right form (opinion).

| Knob | gpubox default | By goal | Expected gain (source) | Risk / gate |
|---|---|---|---|---|
| `SM_VLLM_MAX_MODEL_LEN` | from 3.2 (≤ 8192 unless the user asks. The model maximum for reasoning models where it fits) | | avoids OOM and frees KV for concurrency (wiki: ml-libraries/vllm §"Gotchas") | a cap below the model's output budget cuts answers. For reasoning models it's quality-affecting and shown at consent (3.2) |
| `SM_VLLM_GPU_MEMORY_UTILIZATION` | 0.90 | | the estimate matches the engine | none |
| Prefix caching, chunked prefill | on (vLLM defaults [vllm-args]) | | large with shared prompts. A hit rate above 50% is often the biggest cost lever (wiki: ml-training/inference-optimization §"6.4 KV-Cache Sharing: Prefix Caching / RadixAttention") | none |
| CUDA graphs (`-O2`, the default) | on. Never `enforce_eager` | a "fast wake" option only if PS5 shows it pays | the wiki says 2–3× faster decode for ~30 s of warmup, without a method (wiki: ml-libraries/vllm §"CUDA Graphs vs Eager Mode"). AWS saw graphs add about 28 s end to end on a 70B model [fml] | none. PS5 measures |
| `SM_VLLM_PERFORMANCE_MODE` | `balanced` | `latency` → `interactivity`. `throughput` → `throughput` | `throughput` doubles `max_num_seqs` (256) and `max_num_batched_tokens` (2048) when they're unset [vllm-args] | longer TTFT tail in `throughput` |
| `SM_VLLM_MAX_NUM_BATCHED_TOKENS` | unset | `throughput`: 8192 | the docs advise > 8192 "especially for smaller models on large GPUs" [vllm-opt]. On an L4 it competes with KV memory (opinion) | an explicit value turns off the doubling |
| Speculative decoding (`SM_VLLM_SPECULATIVE_CONFIG`) | off | `latency`: EAGLE-3 when a head exists (e.g. `RedHatAI/Qwen3-8B-speculator.eagle3`). n-gram for edit and RAG work. Dynamic speculation (`num_speculative_tokens_per_batch_size`) to cut drafts at high batch sizes | see the notes below | lossless in theory up to float numerics. vLLM tests greedy equality [vllm-sd]. Gate: a speed check (bench at concurrency 1 and at the target). It also needs greedy equality at concurrency 1 with `VLLM_BATCH_INVARIANT=1`, or agreement no worse than baseline vs baseline (4.6) |
| Quantization (a pre-quantized repo) | off. Plan suggests it when memory-bound | suggested only, never applied by a goal: `throughput`: FP8 W8A8 on Ada (L4, L40S), not on Ampere (A10G) [vllm-quant]. `latency` at low load: W4A16 | FP8: half the memory, "up to a 1.6x improvement in throughput" (vendor, no method) [vllm-fp8]. A study on Llama-3.1 found FP8 "effectively lossless" and W4A16 competitive [quant-study] | **eval gate**: that study covers Llama-3.1 only |
| `SM_VLLM_KV_CACHE_DTYPE=fp8` | off | long-context option | about 2× the KV tokens (3.2) | **eval gate**: scales default to an uncalibrated 1.0 [vllm-kvq]. "reduces quality slightly" (wiki: ml-libraries/vllm §"Gotchas") |
| Tensor parallelism on multi-GPU types | not used when the model fits one GPU. One copy per GPU instead | | vLLM turns off its custom all-reduce on more than 2 PCIe-only GPUs [vllm-ar]. The wiki calls tensor parallelism over PCIe an anti-pattern, framed for 70B (wiki: ml-training/inference-optimization §"12. Anti-Patterns") | none |

**Speculative decoding: the evidence.**
- **vLLM 0.30's own method table:** EAGLE and MTP give "high gain" at low QPS and "medium to high gain" at high QPS. N-gram gives only "low to medium gain" at low QPS [vllm-sd].
- **An independent benchmark** (H100 only) [sdbench]:
  - EAGLE reached 1.96× on Llama-3-70B at batch 1.
  - It reached 1.21× on Llama-3.1-8B at batch 128.
  - These are two different models, so they don't form one curve.
- **Nothing is measured on L4.**

The likely biggest vLLM lever on the allowlist isn't an env knob. It's the CPU starvation on ml.g6.xlarge (3.2), and the fix is an instance change (section 7).

### 4.2 TEI (1.9.4, released 2026-09-15)

| Knob | gpubox default | By goal | Why (source) | Risk |
|---|---|---|---|---|
| `RAYON_NUM_THREADS` | the instance's physical cores, for one copy (2 on c6i/c7i.xlarge). The AWS image bakes in 8 [tei-docker] | | avoids oversubscribing a 4-vCPU host | none. PS11 picks 2 or 4 |
| `MAX_BATCH_TOKENS` | 16384 (TEI default). TEI calls it "one critical control … should be the largest possible until the model is compute bound" [tei-cli] | `throughput` on GPU: raise it | | GPU memory |
| `MAX_CLIENT_BATCH_SIZE`, `MAX_CONCURRENT_REQUESTS`, `AUTO_TRUNCATE` | TEI defaults (32, 512, true), set explicitly [tei-cli] | | | with auto-truncate off, TEI refuses to start when the model's max length exceeds `MAX_BATCH_TOKENS` (per the engine lens) |
| Backend | candle today. ORT if hosting spike 11 shows it's faster. Upstream recommends ONNX on x86 [tei-readme] | | | an embedding equivalence check |
| `POOLING` | never a performance knob. It decides correctness | | | |

### 4.3 Ray Serve on CPU (the GLiNER2 hero and own code)

**What today's template does** [g2]:
- `num_cpus: 1`, while the IC reserves 2 cores.
- Ray sets `OMP_NUM_THREADS` to `num_cpus` [ray-res].
- The DLC runs `ray start --head` without `--num-cpus` [ray-entry].
- `async def __call__` calls the synchronous `extract_entities`.

**Inferred effect:** torch runs on one thread, and requests on a copy run one at a time. PS3 confirms.

| Knob | gpubox default | By goal | Gain (source) | Risk / gate |
|---|---|---|---|---|
| Threads | `num_cpus` = the reserved cores. `torch.set_num_threads` set explicitly in `__init__` | | multi-core use. PyTorch calls `OMP_NUM_THREADS` "the easiest switch" [pt-tune] | none |
| Event loop | call the model with `await asyncio.to_thread(...)`, or use a sync handler | | Serve: "You must avoid blocking operations in your request path" [ray-perf]. Ray 2.59 restarts a replica whose event loop is wedged (watchdog) [ray-const] | none |
| User-code thread | pin `RAY_SERVE_RUN_USER_CODE_IN_SEPARATE_THREAD=1` | | the docs say this default will change. The 2.59 source still uses 1 [ray-const] | none |
| Batching | `@serve.batch(max_batch_size=8, batch_wait_timeout_s=0.01)` with GLiNER2 2.1.0's batch API (`batch_extract`, one schema per text, `batch_size` 8) [gliner2]. `max_ongoing_requests` 16 | `latency`: off | throughput (PS4). Serve's batch defaults are 10 and 0.01 s [ray-batch]. The wiki shows the pattern (wiki: ml-libraries/ray/serve §"Request Batching") | a little added latency. Check outputs match on the examples (padding numerics) |
| `max_ongoing_requests` | 1.2–1.5 × the target (Ray's guidance [ray-as]) | | backpressure without long tails | none |
| bf16 + AMX on c7i | off | a "fast CPU" opt-in | depends on model and batch size [amx]. BigBird latency fell 55–67% at batch 1, 8 and 32. But DialoGPT was 44% slower at batch 1, and Gemma gained only 6%, on 16-vCPU m8i/m7i | **eval gate** (AWS didn't measure accuracy) |
| int8 (ORT or OpenVINO) | off | own code only (GLiNER2 has no export path) | about 2.5× on CPU for a 0.4% accuracy cost, on Sentence Transformers' own models (vendor, 2024) [st] | **eval gate** |

### 4.4 Ray CUDA (diffusion, GPU encoders, own code)

| Knob | gpubox default | By goal | Gain (source) | Risk / gate |
|---|---|---|---|---|
| fp16/bf16 weights | on in templates | | SDXL on an A100 went from 7.36 s in fp32 to 4.63 s in bf16, about 1.6×. SDPA is already PyTorch 2's default [diff-fast] | negligible, per diffusers |
| Batching GPU encoders | `@serve.batch` in templates | | "Single-item encode wastes 90%+ of GPU compute" (wiki: ml-architectures/embeddings §"8. Gotchas") | a little added latency |
| `torch.compile` (regional) | off | `throughput`, after PS12 | 3.31 s → 2.54 s with max-autotune on an A100 [diff-fast]. Regional compilation gives the same speedup with 8–10× less compile time [diff-opt]. Compile time is added to every wake unless a Mega-Cache is staged, which only works with the same PyTorch, Triton and GPU [megacache] | recompiles on new shapes |
| Fewer steps (LCM-LoRA at 4 steps) | off | a "draft quality" opt-in | several times fewer UNet calls [lcm] | **eval gate** plus a license check (SDXL-Turbo is non-commercial [sdxlt]) |
| Long sync calls | `asyncio.to_thread` | | avoids watchdog restarts (4.3) | none |

### 4.5 Own images

gpubox can't change the user's code. Its docs and `doctor` give this guidance instead:
- **Health check:** serve `/ping` honestly, healthy only when the model can serve, as the vLLM DLC does (M0 (j)).
- **Concurrency:** batch inside the server, and size worker threads to the reservation. Tell gpubox the safe concurrency with `[scale] target`, or run `gpubox bench`.
- **Image:** keep it small and pinned. Container caching removes image pulls only on accelerator types [cc-blog].
- **Weights:** load them from `/opt/ml/model`, with no Hub download at wake [spec].
- **Metrics:** expose Prometheus `/metrics` on port 8080 for detailed observability. That's the default path for your own container. `ContainerMetricsConfig` can override it [obs].
- **LLMs:** implement `/v1/chat/completions` and `/ping`. That unlocks SageMaker's OpenAI-compatible IC path and AWS's benchmark job [oai][bench-job].

### 4.6 The eval gate

**What triggers it:** any knob the engine catalog tags as changing outputs. That includes a quantized checkpoint, FP8 KV cache, bf16 or int8 on CPU, fewer steps and sampler changes. Speculative decoding gets the lighter check instead (equivalence plus speed).

**How it runs:**
1. `gpubox bench` stores the response bodies for the example set from the baseline config.
2. A candidate deploy runs the same set.
3. gpubox compares the two, using the rules below.
4. Latency is compared too.

**How the comparison works (ML review, finding 4. Thresholds are opinion):**
- **Set size:** at least 100 requests from the user's traffic or examples, with bootstrap confidence intervals. The wiki calls a 20-example set an anti-pattern. It says about 100 samples detect a 10% difference and about 1,000 detect 3% (wiki: ml-training/llm-evaluation §"Building YOUR Eval Pipeline (Evaluation-Driven Development)", §"Common Anti-Patterns"). With fewer, the gate reports "not enough evidence", and only `--accept-quality-risk` passes the knob.
- **Noise floor first:** run the baseline twice at the same concurrency and compare it with itself. vLLM doesn't promise the same output across runs, because batch composition changes the numerics [vllm-faq]. A candidate fails only when it's worse than that baseline-vs-baseline spread.
- **Lossless knobs** (speculative decoding) are compared at concurrency 1 with `VLLM_BATCH_INVARIANT=1`. That mode is beta, and Qwen3 dense models are on its tested list [vllm-bi].
- **The metric for each output type:**
  - **Labeled examples** (the user supplies expected outputs): the task metric on both configs (exact match, entity F1, accuracy), with the CI of the difference.
  - **LLMs without labels: not greedy exact match.** One flipped token makes the rest of a long output differ. Qwen3's card also says not to decode thinking mode greedily, since it "can lead to performance degradation and endless repetitions" [q06card]. Instead, the candidate scores the baseline's outputs through `prompt_logprobs` [vllm-oai], and gpubox reports per-token agreement and the log-likelihood gap. A pairwise AI judge, run in both orders, is the alternative (wiki: ml-training/llm-evaluation §"Method 5: AI-as-Judge").
  - **Embeddings:** neighbor overlap (recall@10 of the candidate's neighbors against the baseline's) on the request set or the user's corpus, plus per-vector cosine. A cosine of 0.99 alone can still reorder close neighbors (opinion).
  - **NER and extraction:** entity F1 against labels, or else agreement F1 against the baseline. The set needs enough entities that the threshold lies outside the CI.
  - **Own metric:** a metric script the user supplies.

**The rule** (opinion): plan refuses a quality-changing knob unless one of these holds:
- a passing eval with matching keys exists
- the human passes `--accept-quality-risk <knob>`, which goes into the plan hash and shows at consent.

This is the wiki's correctness-before-compression rule (wiki: ml-training/inference-optimization §"4.1 Quantization"). For LLMs, AWS's benchmark job writes per-request outputs (`outputs.json`) that could feed it [bench-job].

## 5. Cold start and wake

### 5.1 What was measured

| Path | Time | Source |
|---|---|---|
| Alarm wake, CPU (instance state not recorded) | 6.1 min | M0 (b) |
| Alarm wake, CPU, instance still running | 6.5–7 min | [prog] (Task 10) |
| Explicit copy update, instance still running | 41 s on TEI (M0 (g)), 234 s on today's Ray layout, 63–65 s with one S3 prefix (PS1) | M0 (g), PS1 |
| Alarm wake, GPU (vLLM, Qwen3-0.6B), from 0 instances | 14.7 min | M0 (j) |
| New IC to InService | Ray CPU 199 s, Ray CUDA 198 s, vLLM 381–397 s | M0 (a), (e), (c), (j) |
| New endpoint to InService | 137 s. Once 27 min on g6 (capacity) | M0 (c), (e) |
| Idle tail: to 0 copies, to 0 instances | CPU 14.7 / 27.4 min. GPU 12.7 / 25.4 min | M0 (b), (j) |

**Where the 880 s GPU wake goes** (inferred):

| Step | Time | How it's estimated |
|---|---|---|
| Alarm detection | 124–229 s with the 60 s alarm, 37–54 s with a 10 s alarm (PS1 (c)) | PS1 |
| New instance | about 2.3 min | M0 (c) |
| IC start | about 6.4 min | M0 (j) |
| Total | ≈ 14.7 min | matches the measured wake |

Detection is the cheapest step to remove.

### 5.2 What gpubox does on SageMaker

| Lever | What | Expected effect | Status and source |
|---|---|---|---|
| **Explicit wake from the proxy and the UI** | On a 400 "no capacity", hold the request, like HF's `X-Scale-Up-Timeout` [hf-as]. Call `UpdateInferenceComponentRuntimeConfig` to set copies to 1, within the consented max. Poll until InService, then forward. Show "waking, ~N min" | CPU, instance still running: about 41 s instead of 6.5–7 min (M0 (g), [prog]). GPU, instance still running: not measured. M0 (c) estimated about 400 s for the vLLM IC start (PS1). From 0 instances: about 8–9 min instead of about 15 on GPU (inferred) | Needs a write, so only a process holding the operator role can do it: the human's terminal or `gpubox ui` (P6 [pd]). An agent's `invoke` keeps the alarm path. Spike PS1 |
| **Faster alarm** | `MetricsConfig.EnableEnhancedMetrics`, `MetricPublishFrequencyInSeconds` 10, and an alarm with a 10 s period | Detection in under a minute (inferred) | Unverified that `NoCapacityInvocationFailures` publishes every 10 s [enh]. A high-resolution alarm costs $0.30 per month against $0.10 [cw-price]. `MetricsConfig` lives on the endpoint config, so changing it needs a new config. PS1 |
| Keep the alarm | the fallback for callers that don't go through gpubox | none | today [render] |
| Scheduled warm windows | scheduled actions set min 1 during set hours | no wait inside the window | PS9 |
| Container caching | automatic for any ECR image, on accelerator types only. On a 17.7 GB LMI image (Qwen3-8B, g6.2xlarge), the image pull went from 333 s to 0 [cc-blog] | Nothing for gpubox to do. M0's GPU wake (2026-10-11) came after the June launch, so it probably already includes caching, if g6.xlarge is covered (unverified) | PS2 reads the breakdown |
| `DataCacheConfig` | caches the image and artifacts on the instance. SageMaker refuses it when the Model has `AdditionalModelDataSources` [render][datacache] | Works for own images whose weights are the primary S3Prefix (spike C [spec]) | Not used: it broke a one-copy Ray update in place (spike K2, 2026-10-18) |
| Weights | safetensors only. `model_files` drops extras. FP8 checkpoints halve the download | a smaller download | [spec] |
| vLLM loading | `--load-format runai_streamer` from the local `/opt/ml/model`, which reads safetensors concurrently [runai] | faster load (not measured) | Unverified that the DLC ships `vllm[runai]`. Streaming from S3 needs credentials in the container, and isolation removes them |
| vLLM compile cache | Stage `VLLM_CACHE_ROOT` as a channel. Set `VLLM_FORCE_AOT_LOAD=1` so a cache miss fails loudly. `--kv-cache-memory-bytes` skips profiling, but only for the same GPU with the same free memory [vllm-opt] | Removes the compile step at wake. AWS's EKS doc measured compile going from 53–80 s to 4–6 s [eks-fast] | a later spike |
| Capacity | Instance pools: up to 5 types in priority order. They work with scale-to-zero IC endpoints. The timeout (300–3600 s) covers only capacity provisioning [pools][hetero] | Addresses the 27 min g6 capacity wait (M0 (e)) | Conflicts with "consent covers exactly one instance type" [ifc]. Question 7 |
| Fast Model Loader | LMI images only [fml] | n/a for gpubox's images | cut |

### 5.3 What to measure

**Detailed observability** is on by default for new endpoint configs, and `render.py` sets no `MetricsConfig`, so gpubox endpoints already have it [obs][ytd].
- It includes a cold-start breakdown: model download, GPU load and container start.
- `status` and `bench --cold` read it.
- Per the docs, the metrics are free. PromQL needs account-level OTel enrichment at $0.50/GB, which gpubox doesn't turn on [obs].

**Per wake, gpubox records:**
- the path (alarm or explicit)
- the instance state (running or released)
- detection time
- when the instance and the IC reached InService
- the first 200
- the phases from detailed observability.

Records are kept per account × type × engine, and consent shows the latest one.

### 5.4 Other targets

**EKS:**
- **At zero:** Serve holds requests rather than refusing them [ray-as].
- **Weights:** Run:ai streaming from S3, with concurrency ceil(GB ÷ 4) and 4 GiB chunks [eks-fast]. On a fresh p5 node, Llama-4-Scout (203 GiB, TP 4) started in about 59 s. That is 25 s for the weights plus 34 s to compile [eks-fast-blog].
  - It took 32 s only with a warm compile cache.
  - Direct streaming (25 s) beat copying to NVMe first (45 s).
  - These are vendor numbers, with no repeats.
- **Cluster-level pieces:** image pulls and NVMe are node-level settings, so an admin owns them [eks-fast]. Streaming also needs S3 credentials in the pod, which M4's identity design decides.

**Bedrock CMI:** retry `ModelNotReadyException` for up to about 5 min [br-cmi-inv].

**HF Inference Endpoints:** HF publishes no wake-from-zero time. The "3–5 min" in its quick start is the first creation of an endpoint [hf-qs]. So there's no wake comparison until gpubox measures one.

## 6. `gpubox bench`

### 6.1 The command

```
gpubox bench [--sweep 1,2,4,8,16,32] [--step 60s] [--warmup 20] [--requests examples/*.json|reqs.jsonl]
             [--slo p95=500ms] [--max-errors 1%] [--stream] [--cold] [--tool builtin|aws] [--json]
```

**`--tool builtin`** (the default) works for any model, because it sends and receives plain bytes.
- It runs closed-loop workers at each step, then one open-loop check (6.2).
- It calls `InvokeEndpoint` or `InvokeEndpointWithResponseStream` with `InferenceComponentName`, plus the `[invoke]` content type and CustomAttributes.
- Following AWS's load-testing practice [lt-blog], retries are off and `max_pool_connections` is at least the concurrency.

**Sample size per step:** at least 100 requests for p50, and at least 200 for p90 or p95 (aws-ai-ml's guidance [awsml]). A step ends at whichever comes later, `--step` or the count.

**`--tool aws`** (vLLM, or images with the OpenAI-compatible API) is optional.
- It runs `CreateAIBenchmarkJob` with NVIDIA AIPerf against the IC. It supports VPC endpoints and writes per-request `outputs.json` [bench-job].
- It needs a role the job can assume (a bootstrap change), and it runs in 7 Regions [rec].

**Later:** SageMaker's OpenAI-compatible IC path, with bearer tokens, lets `vllm bench serve` or GuideLLM call the IC directly. It needs `sagemaker:CallWithBearerToken` on `*` [oai][vllm-bench][guidellm].

### 6.2 Load shape and stop rule

- **Warmup:** 20 requests at concurrency 1, not recorded, so cold start stays out of the numbers.
- **Steps:** each step doubles the concurrency.
- **Stop rule:** stop at the first step where any of these holds:
  - errors exceed `--max-errors`
  - p95 exceeds the SLO
  - doubling the concurrency adds less than 5% rps (Inference Recommender's "flat invocations" idea [ir-lt]).
- **The knee** is the last good step.
- **Requests** come from the user's examples, not synthetic text. Tuning to a benchmark instead of your traffic is an anti-pattern (wiki: ml-training/inference-optimization §"12. Anti-Patterns"). For LLMs, synthetic input and output lengths with a fixed output length are allowed, and labeled as synthetic.

**Caches must not flatter the result (ML review, finding 5).** A step sends 100–200 requests or more, so a handful of examples repeats dozens of times.
- **Why it matters:** vLLM's prefix caching is on by default [vllm-args]. After the first pass, every repeat skips most of its prefill. The wiki calls a hit rate above 50% the biggest cost lever (wiki: ml-training/inference-optimization §"6.4 KV-Cache Sharing: Prefix Caching / RadixAttention"). So a replayed set measures the cache, not the traffic.
- **Defaults** (opinion):
  - Bench reports the count of distinct requests.
  - For engines with a prefix cache, each repeat gets a random nonce at the start of the prompt, which measures the no-sharing case.
  - `--shared-prefix` keeps the user's real system prompt and puts the nonce after it.
  - The result is labeled with its cache mode. Where the engine exposes `vllm:prefix_cache_hits` ÷ `vllm:prefix_cache_queries` [vllm-metrics], bench reports the step's hit rate.
- **Other caches:** an app with its own response cache gets the same nonce treatment.

**LLM lengths are controlled.**
- **Output lengths:** vLLM applies the model's `generation_config.json` by default (wiki: ml-libraries/vllm §"Gotchas"), so Qwen3 samples at temperature 0.6 and output lengths vary from run to run. Bench pins `max_tokens` and sets `ignore_eos` on synthetic sets [vllm-oai]. It records the output-token distribution and reports speed per output token as well as per request.
- **Input lengths** follow the traffic. If it's bimodal (short chat plus long RAG), the set must be too (the same anti-pattern).

**Open-loop check (ML review, finding 6).**
- **The problem:** closed-loop workers wait for each reply before they send again. When the server stalls, they stop sending, so the stall barely shows in the percentiles. This is coordinated omission [wrk2].
- **Closed loop still finds the knee,** because the scaling metric is in-flight requests per copy.
- **The latency verdict comes from an open-loop step:**
  - Poisson arrivals at the rps measured at the chosen target concurrency, and at the stated peak if there is one.
  - Each step runs for at least `--step` and at least 200 requests.
  - Every latency is measured from the request's scheduled send time [wrk2].
  - vLLM's bench (`--request-rate`, `--burstiness`) and GuideLLM (`poisson`) both generate these arrivals [vllm-bench-src][guidellm].
- **If the open-loop p95 at the target misses the SLO,** the target drops one step (opinion).
- **Labels:** consent shows the open-loop p95, and labels closed-loop numbers "closed loop".

### 6.3 Metrics

**Client side:**
- p50, p95, p99 and max latency, never means (wiki: ml-training/inference-optimization §"2. Performance Metrics — What to Actually Track")
- rps
- errors by class: 400 no capacity, 424 loading, 429, 5xx and timeouts
- for streams: TTFT, ITL, output tok/s, and goodput at the SLO.

**Server side** (read-only CloudWatch for each step's window):
- `ModelLatency` p50/p95/p99.
- `OverheadLatency`, average only. It has no percentiles.
- `ConcurrentRequestsPerCopy` Max. Only Min and Max are allowed [cw-sm].
- For vLLM DLCs, detailed observability's TTFT, ITL and KV-cache use [obs].

With the default 60 s period, a 60 s step yields about one datapoint [cw-sm].

**Client health:** warn when the client's CPU is above 80%, or when client latency is far above server latency. A client bottleneck "is mistaken as a SageMaker endpoint error" [lt-blog].

**Derived numbers:**

| Number | Formula | Feeds |
|---|---|---|
| target | ⌊goal factor × knee concurrency⌋, at least 1 | the scaling policy |
| rps per copy | measured at the knee | max copies for a peak |
| max for a stated peak | ⌈peak rps ÷ (factor × rps per copy)⌉, plus 20% (Ray's guidance for max replicas [ray-asg]) | the `[scale] max` suggestion |
| $ per 1k requests | instances × $/h ÷ (rps × 3.6) | ranking for `balanced` and `cost` |
| $ per 1M output tokens | $/h ÷ (tok/s × 3600) × 10⁶ (wiki: ml-training/inference-optimization §"2. Performance Metrics — What to Actually Track") | the Bedrock comparison |
| KV calibration | KV tokens vLLM logged ÷ the estimate | 3.2 |

### 6.4 Spend guard, storage and display

**Spend guard:**
- **At 0 copies,** bench refuses and says to run `gpubox start`, unless `--cold` is set.
- **With max > min,** bench needs one of two options:
  - by default it pins `MaxCapacity` to the current copies for the run, a consented write that's restored afterwards
  - `--let-scale` instead shows "may scale to N copies, up to $X".
- **With `demo` or `warm`** (max 1), no write is needed. Bench only invokes, which fits P6's agent profile (opinion).
- **Plan** shows the instance-minutes and the $ for the run.

**`--cold`:**
- Starts from 0 copies, and optionally from 0 instances.
- Times the span from the first 400 to the first 200.
- Costs one wake cycle: about $0.11 on CPU, about $0.75 on GPU.
- The result is recorded per account.

**Storage:** results go in `.gpubox/bench/<deployment>/<UTC>.json`. Each is keyed by:
- the model sha, the engine or image digest, and the AMI
- the bundle hash, the deps lock hash and the env hash
- the instance type and copies per instance
- the request set's sha256
- the tool and its version.

A result counts as "measured" only while every key matches.

**Display:**
- **Plan rows** show results like "measured 2026-10-.. : knee 4, p95 380 ms, $0.014 per 1k" (an illustrative example).
- **`gpubox ui` gets a Bench tab** with:
  - p50 and p95 latency and rps plotted against concurrency
  - a marker at the knee
  - cost per 1k requests
  - a history list, with stale results badged.
- **`status`** shows the latest result.

## 7. Instance allowlist

Today it has three types: c6i.xlarge, c7i.xlarge and g6.xlarge [allow]. The human keeps it as is until someone asks [pd].

**Types a performance preset would need:**

| Type | $/h | What it adds | For | Evidence needed first |
|---|---|---|---|---|
| ml.g6.2xlarge | 1.222 | the same L4, but 4 physical cores and 32 GiB (vs 2 and 16) [ec2-cpu] | vLLM on one L4 without CPU starvation [vllm-opt], a capacity fallback for g6.xlarge | PS5. Run it on g6.4xlarge, which already has a quota of 50 in the test account (M0 step 0). g6.2xlarge needs a quota request |
| ml.g6e.2xlarge | 2.8026 | L40S: 48 GB, 864 GB/s, about 3× the L4's dense compute, 4 cores [l40s][ec2-cpu] | 8B in bf16 with long context, throughput, faster diffusion | a PS5 extension. g6e.xlarge ($2.6054) has only 2 cores, so it's worse for vLLM |
| ml.c7i.2xlarge | 0.428 | 8 vCPU and 16 GiB, so probably 2 or more copies per instance (inferred) | `auto` on CPU: add a copy on a running instance (the ~41 s path) instead of launching a new one (~6 min) | PS7 (its quota defaults to 0) |

**Not proposed now:**
- **g5 (A10G):** its default driver, 470, needs an AMI override, and it has no FP8 W8A8 [drivers][vllm-quant].
- **g7 and g7e (Blackwell):**
  - They start at $3.15/h and run only on the gpu-4-1 AMI. Ray CUDA hasn't been tested there [drivers][price].
  - AWS's G7e post reports Qwen3-32B at $0.79 per 1M output tokens at concurrency 32, and $0.41 with EAGLE3 (vendor numbers) [g7e].
- **inf2 (Neuron) and Graviton:** both were cut. There are no Ray or TEI arm64 DLCs [host].

**How widening stays the human's decision:**
1. **Plan may show off-list types** as "recommended, not enabled", with the $/h, the reason and the quota code. It never deploys them.
2. **Types are added only to the shipped `instances.json`,** by a maintainer, after a spike passes and the human says yes in `product-decisions.md`. In M1b, no user or agent command adds types.
3. **The optional bootstrap parameter `AllowedInstanceTypes`** makes the list a hard IAM boundary (spec 7.3 [spec]).
4. **Every new type gets the M0 measurements first:** IC placement (copies per instance), wake time and idle tail.

## 8. Spikes

**Rules for every spike:**
- It runs in account <test-account>, tagged `gpubox:app=test-<run>`.
- The harness creates it, and the reaper removes it with a verify sweep.
- Nothing is public.
- Endpoints are deleted right after each test. The `gpubox` stack stays [spec].

**Rates used:** c6i.xlarge $0.204/h, g6.xlarge $1.1267/h, g6.4xlarge $1.654/h.

| # | Question | Setup | Cost | Pass criteria |
|---|---|---|---|---|
| PS1 | Can gpubox wake faster than the alarm? | **CPU:** GLiNER2 on c6i. From 0 copies with the instance still running, and from 0 instances, try three paths: (a) today's alarm. (b) an explicit `UpdateInferenceComponentRuntimeConfig`. (c) enhanced metrics at 10 s with a 10 s-period alarm, on a second endpoint config. **GPU:** (a) and (b) from 0 instances on g6, with Qwen3-0.6B on vLLM. Also (b) from 0 copies with the instance still running (not measured on GPU yet. ML review, finding 12) | ~$0.40 CPU + ~$2.20 GPU | (b) serves within 90 s with the instance running. Every path's phases are recorded. For (c), record whether it works, the metric's real period and the alarm price |
| PS2 | What dominates a GPU wake? | Piggybacks on PS1's GPU half. Read detailed observability's lifecycle metrics. Do two wakes from 0 instances to see whether container caching applies | $0 extra | The breakdown (download, GPU load, container start) is recorded, along with the caching effect from 0 instances |
| PS3 | What does an IC reservation really give? | In a CPU IC and a GPU IC, log `nproc`, `sched_getaffinity`, cgroup `cpu.max` and `memory.max`, `torch.get_num_threads()`, `OMP_NUM_THREADS` and `ray.cluster_resources()` | piggybacks on PS1, ~$0.10 | Answers whether a "core" is a vCPU or a physical core, and whether the reservation is a cap. Confirms whether the GLiNER2 template is single-threaded |
| PS4 | The best GLiNER2 template defaults | On c6i, plus c7i if quota allows: threads {1, 2, 4} × batching {off, 8} × async offload. bf16 on c7i. Use a builtin-bench prototype at concurrency 1–16 | ~$0.85 | Knee and p95 recorded per variant. The default chosen has the best rps with p95 ≤ 2× the single-request latency. bf16's entity F1 must be within 0.5 points of fp32 on a fixed labeled set of at least 100 texts. The bootstrap CI of the difference must also be inside ±0.5 points (4.6). If not, bf16 stays off. Also run the bench-method checks: an open-loop step at the knee's rps (6.2), and the 1–16 sweep three times to measure run-to-run rps noise (~+$0.30) |
| PS5 | vLLM: is the estimator right, and what do CPU cores cost? | Qwen3-0.6B and Qwen3-8B-FP8 on g6.xlarge and g6.4xlarge. `performance-mode` {balanced, throughput} × `-O` {0, 2}. Streaming sweep at concurrency 1–32. ML review additions on the same ICs: per-stream decode at concurrency 1, 4 and 16 with 1k and 8k contexts. Unique vs repeated prompts with prefix caching on. Baseline vs baseline greedy agreement at concurrency 1 and 16, with and without `VLLM_BATCH_INVARIANT=1`. Qwen3-0.6B at `max_model_len` 8192 vs `auto` on a reasoning prompt set | ~$4.70 | KV tokens within 15% of vLLM's log line, or the overhead term gets updated. Decode inside the 50–70% band of the KV-aware `step_s` ceiling (3.2), or the band gets updated. The repeated-prompt inflation, the noise floor and the share of `length` finishes are recorded. IC start time for -O0 vs -O2 recorded. The g6.4xlarge vs g6.xlarge throughput gap recorded, which decides the allowlist question |
| PS6 | Speculative decoding on L4 | PS5's 8B-FP8 with an EAGLE-3 head, n-gram, and dynamic speculation, at concurrency 1, 4 and 16 | ~$1.65 | Adopt it for `latency` only at ≥ 1.3× tok/s at concurrency 1 and no loss at 16 (thresholds are opinion). Greedy outputs must match at concurrency 1 with `VLLM_BATCH_INVARIANT=1`, or agree at least as often as baseline vs baseline (4.6) |
| PS7 | A CPU instance with several copies | c7i.2xlarge (needs quota): how many 2-core + 4096 MB copies place. Time to add a copy on a running instance. 2 copies vs 1 copy with 4 threads | ~$0.45 | Copies per instance and the add-a-copy time are recorded |
| PS8 | How `auto` behaves | c6i: min 1, max 2, target 2. Sustained load, then stop. Add the guard policy. Also MaxInstanceCount 3 with MaxCapacity 1. Run the scale-out twice, with `ScaleOutCooldown` 60 s and 360 s. This shows whether target tracking adds copies while the first new instance is still launching (ML review, finding 11) | ~$0.60 | Time until the second copy serves. Scale-in time. No unplanned instance. The guard policy prevents early scale-in |
| PS9 | Scheduled warm windows | Scheduled actions on an InService IC: min 1 at time T, min 0 at T + 15 min | ~$0.10 (fold into PS8) | Both actions apply |
| PS10 | AWS's benchmark job on a gpubox IC | `CreateAIBenchmarkJob` against PS5's IC, with a test role | ~$0.60 + an unknown job charge | IAM needs, outputs and charges are recorded. Ask the human first (it needs a new role) |
| PS11 | TEI CPU defaults | Hosting spike 11, plus `RAYON_NUM_THREADS` {2, 4} × `MAX_BATCH_TOKENS` | ~$0.20 | Runs when the TEI preset lands (breadth gate) |
| PS12 | Diffusion on L4 | SD 1.5: fp16 + SDPA vs regional compile (cold, then with a Mega-Cache) vs LCM-LoRA at 4 steps | ~$1.15 | Runs with Ray CUDA in M1b |
| PS13 | An instance-pool fallback | A scale-to-zero IC endpoint with pools [g6.xlarge, g6.4xlarge] and per-type IC Specifications | ~$0.60 | The config is accepted. Placement and wake are recorded. Only if the human accepts multi-type consent |

**Critical for M1b:** PS1–PS4 and PS8–PS9, about $4.25 in total (about $3 before the ML review's additions).

### 8.1 Results of PS1–PS4, PS8 and PS9 (2026-10-12)
The CPU half passed for about $4.96 against the $6 cap. The GPU half is blocked: ml.g6.xlarge was refused with InsufficientInstanceCapacity three times, and no instance ever started. The full write-up is [`spikes/2026-10-12-perf-spikes-results.md`](../spikes/2026-10-12-perf-spikes-results.md).

**What it changes (these are rulings. The human's accepted design is unchanged in shape):**
- **The GLiNER2 hero's defaults become `t2-b0-a0` (PS4):** 2 torch threads matching the 2 reserved cores, no batching and no async offload. That gives 6.95 rps at p95 336 ms, against today's 4.98 rps, with outputs equal on all 12 variants (max score difference 8.8e-6).
  - Batching 8 is the `throughput` goal's setting (11.4 rps).
  - Async offload hurt throughput, so it isn't used.
  - Reserving 3 cores gave no gain (PS4b).
- **One S3 prefix for the bundle and weights, plus `DataCacheConfig` (PS1 (d)):** an explicit warm wake falls from 234 s to 63–65 s. Today's layout re-downloads the 834 MB weights on every copy start (133–159 s).
  - **Measured in M1b (2026-10-17/18):** with the cache, every start on a kept instance took about 205 s. A cold first deploy took 222 s. Spike K2 found the cache stops the old copy within seconds of an update in place at one copy. With the cache, 165 of 680 calls failed. Without it, 0 of 698 failed. gpubox keeps the one prefix and renders no `DataCacheConfig`. Why M1b's start is far from PS1 (d)'s 63 s is open (M1b plan, Task 20).
  - This changes the content-addressed `weights/` and `bundles/` layout, and therefore the leases. It's an M1b render task, done before there are users.
- **The 10 s alarm (PS1 (c))** detects in 37–54 s instead of 124–229 s, for deployments that keep traffic wake (P6's `wake = "traffic"` opt-in). The metric is still one datapoint per minute.
- **A stale-alarm hazard:** a wake-alarm datapoint can arrive about 4.5 min late. After a reset to OK it can re-run the +1 step. It can then undo an explicit drain made within about 10 min of a burst of 400s. `gpubox stop` (MaxCapacity 0) and idle scale-to-zero are safe. Explicit drains must also cap MaxCapacity, or disable the alarm action until it settles.
- **What a reservation gives (PS3):** a reserved core is 1 vCPU of hard CFS quota, and memory isn't capped at the reservation. The recommender treats cores as hard CPU caps and memory as placement only.
- **`auto` behaves (PS8):** the second copy serves at 414 s, with no overshoot at a 60 s or 360 s cooldown. Scale-in takes 15.7 min, and the instance is released at 28 min. The `InvocationsPerCopy` guard held 2 copies for 22 min. So `auto` with max > 1 goes into M1b (question 2).
- **Scheduled actions work (PS9):** they applied 1–20 s after their times, and a min-1 action woke a 0-copy IC (first 200 at 224 s). This is the basis for P6's warm window (spike S4).
- **Still open:**
  - the GPU parts of PS1, PS2 and PS3, which rerun when g6 capacity allows
  - bf16 + AMX (c7i quota 0).
  Three capacity failures in about 2 h are evidence for question 7 (instance pools as a GPU fallback).

## 9. Roadmap fit

The M1b order stays the human's [pd][spec]:
1. own code (`init --blank`, vendored deps, Ray CUDA)
2. then `idle` and `doctor`
3. then network isolation
4. then own images.

**Planned for M1b:**

| Item | When | Why there |
|---|---|---|
| `[scale]` with `demo` and `warm` (replacing `idle on/off`), plus the new consent lines | M1b, in the `idle on/off` slot | the same work, in the same slot |
| `auto` and `fixed` with max > 1. This pulls `max_instances` forward from M2: `MaxInstanceCount` and `MaxCapacity` come from max, plan checks three quotas, and targets are set per engine | M1b, right after, if PS8 passes (question 2) | M0 (i) proved 2 instances × 2 copies. It isn't template breadth |
| Ray template defaults (threads, async offload, batching) in the GLiNER2 hero and the `init --blank` skeleton | M1b own-code block, after PS3 and PS4 | own code comes first |
| Recommendation engine v0 (fit, quotas, presets, evidence labels. Non-LLM) and `gpubox recommend` | M1b, with `[scale]` | pure code |
| Explicit wake in the UI and the proxy | M1b, with or after P6 | needs P6's role split |
| The faster-alarm render change | M1b, if PS1 (c) passes | it's an endpoint-config change, so do it before there are users |
| Detailed observability in `status` | M1b (small, read-only) | none |
| `gpubox bench` (builtin), `--cold` and the bench store | end of M1b, or M2 | the hero should be tuned first |

**Later:**

| Item | When | Why there |
|---|---|---|
| vLLM and TEI engine profiles, the LLM KV estimator, and `goal`'s engine effects | with the TEI and vLLM presets (after 8 interviews) | breadth gate |
| The eval gate | with the first quality-changing knob | nothing earlier needs it |
| AWS's benchmark and recommendation jobs | after PS10 and a yes from the human | needs a new role |
| Allowlist additions | after PS5 or PS7 and a yes from the human | the human's rule |
| Instance pools | after question 7 and PS13 | changes the consent model |
| `PREFIX_AWARE`, scheduled windows, async for bulk work | M2 or later | needs multi-instance LLMs. PS9 |
| EKS mapping (2.5) | the M4 gate | gated |
| Bedrock tiers. The CMI wake | the provider target in M2. CMI with LLM fine-tuning, or v1.1 | [pd] |
| M1c training | unchanged | reuses `[env]` and isolation. Doesn't need `[scale]` |

## 10. Questions for the human

1. Are the presets right: `demo` (the default), `warm`, `auto` and `fixed`, plus `goal` = `balanced`, `latency`, `throughput` or `cost`? Or would you prefer other names?
2. Should `[scale] max` (`auto` and `fixed`, more than one copy) move from M2 into M1b?
3. Explicit wake: suppose the deploy's consent said "auto-wake: on". May `gpubox ui` and the proxy then set copies to 1 on a "no capacity" 400 without a new prompt? Agents would keep the slower alarm path.
4. Should quality-changing knobs be opt-in only, behind the eval gate or `--accept-quality-risk`? And may `latency` use speculative decoding after the lighter equivalence and speed check?
5. May plan show off-list types as "recommended, not enabled"? May PS5 and PS7 test g6.4xlarge and c7i.2xlarge? c7i.2xlarge needs a quota request. Adding any type stays your call.
6. Should spikes PS1–PS4 and PS8–PS9 run now (about $4.25 with the ML review's additions, section 8)?
7. Instance pools as a GPU capacity fallback would mean consent lists up to N types, priced at the highest. Allow that, or keep one type per consent?
8. Should PS10 try AWS's benchmark job? It needs a new bootstrap role, and its job charge is unknown.
9. Should the GLiNER2 hero's performance fixes (threads, async offload, batching. Section 4.3) land in M1b (proposed) or in Part B? The template's `threshold` bug, found by fine-tuning spike S3, is a correctness fix and lands in Part B's final fix pass either way.

## 11. Sources

All web sources were fetched or checked by the research lenses or their verifiers between 2026-10-09 and 2026-10-12, unless noted.

**Local** (under `<repo>/`):
- [pd] `docs/product-decisions.md`
- [prog] `docs/progress.md`: Task 10, the alarm-driven wake of 6.5–7 min against 41 s
- M0 (a)–(j), step 0: `docs/spikes/2026-10-11-m0-results.md`
- [spec] `docs/research/2026-10-12-deployment-spec.md`: 2.1–2.2, 7.1–7.3, 8, 9
- [host] `docs/research/2026-10-11-sagemaker-hosting-options.md`
- [awsml] `docs/research/2026-10-12-aws-ai-ml-lessons.md`: 0, 4.1–4.5
- [ifc] `docs/specs/2026-10-11-gpubox-interfaces.md`: 5.8–5.9, "Consent covers exactly one instance type"
- [render] `.worktrees/m1a-part-b/src/gpubox/targets/sagemaker/render.py`
- [allow] `.worktrees/m1a-part-b/src/gpubox/targets/sagemaker/allowlist.py` and `instances.json`
- [pre] `.worktrees/m1a-part-b/src/gpubox/targets/sagemaker/preflight.py`
- [consent] `.worktrees/m1a-part-b/src/gpubox/consent.py`
- [g2] `.worktrees/m1a-part-b/src/gpubox/templates/apps/gliner2/deployment.py`

**Wiki** (ml-review 0.2.2, read 2026-10-12):
- ml-training/inference-optimization:
  - §"1. Mental Model: Roofline, Prefill vs Decode, MBU vs MFU"
  - §"2. Performance Metrics — What to Actually Track"
  - §"4.1 Quantization"
  - §"6.4 KV-Cache Sharing: Prefix Caching / RadixAttention"
  - §"10. Performance-Tuning Playbook"
  - §"12. Anti-Patterns"
- ml-architectures/attention §"KV-Cache Memory Formula"
- ml-architectures/embeddings §"8. Gotchas"
- ml-libraries/vllm §"CUDA Graphs vs Eager Mode", §"Gotchas"
- ml-libraries/ray/serve §"Request Batching"

**AWS: SageMaker APIs and docs:**
- [ic-req] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentComputeResourceRequirements.html
- [ic-sched] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentSchedulingConfig.html
- [routing] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ProductionVariantRoutingConfig.html
- [prefix-blog] https://aws.amazon.com/blogs/machine-learning/reduce-llm-latency-with-prefix-aware-routing-on-amazon-sagemaker-inference/ (2026-09-10)
- [as-policy] https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-add-code-define.html
- [as-fast] https://aws.amazon.com/blogs/machine-learning/amazon-sagemaker-inference-launches-faster-auto-scaling-for-generative-ai-models/ (2024-07-25)
- [aas-tt] https://docs.aws.amazon.com/autoscaling/application/userguide/target-tracking-scaling-policy-overview.html
- [loadtest] https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-scaling-loadtest.html
- [lt-blog] https://aws.amazon.com/blogs/machine-learning/best-practices-for-load-testing-amazon-sagemaker-real-time-inference-endpoints/ (2023-01-10)
- [ir-lt] https://docs.aws.amazon.com/sagemaker/latest/dg/inference-recommender-load-test.html
- [quotas] https://docs.aws.amazon.com/general/latest/gr/sagemaker.html
- [cc-blog] https://aws.amazon.com/blogs/machine-learning/introducing-container-caching-in-amazon-sagemaker-ai-for-faster-model-scaling/ (2026-06-16)
- [datacache] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentDataCacheConfig.html
- [fml] https://aws.amazon.com/blogs/machine-learning/introducing-fast-model-loader-in-sagemaker-inference-accelerate-autoscaling-for-your-large-language-models-llms-part-1/
- [ytd] https://aws.amazon.com/blogs/machine-learning/amazon-sagemaker-inference-2026-year-to-date-launches-in-review/ (2026-09-18)
- [obs] https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch-detailed-observability.html and https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-detailed-observability-getting-started.html
- [cw-sm] https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html
- [enh] https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch-enhanced-metrics.html
- [pools] https://aws.amazon.com/about-aws/whats-new/2026/04/amazon-sagemaker-ai-inf-auto-inst/ (2026-05-01)
- [hetero] https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-heterogeneous.html
- [drivers] https://docs.aws.amazon.com/sagemaker/latest/dg/inference-gpu-drivers.html
- [rec] https://docs.aws.amazon.com/sagemaker/latest/dg/generative-ai-inference-recommendations.html
- [rec-start] https://docs.aws.amazon.com/sagemaker/latest/dg/generative-ai-inference-recommendations-get-started.html
- [bench-job] https://docs.aws.amazon.com/sagemaker/latest/dg/generative-ai-inference-recommendations-benchmark.html
- [oai] https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html

**AWS: prices, instances and other services:**
- [price] https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-east-1/index.csv (published 2026-10-09)
- [cw-price] https://aws.amazon.com/cloudwatch/pricing/ (fetched 2026-10-12: high-resolution alarm $0.30, standard $0.10 per alarm-month)
- [ec2-cpu] https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/cpu-options-supported-instances-values.html
- [g7e] https://aws.amazon.com/blogs/machine-learning/accelerate-generative-ai-inference-on-amazon-sagemaker-ai-with-g7e-instances/
- [amx] https://aws.amazon.com/blogs/compute/accelerate-cpu-based-ai-inference-workloads-using-intel-amx-on-amazon-ec2/ (2026-03-30)
- [eks-fast] https://docs.aws.amazon.com/eks/latest/userguide/ml-inference-fast-model-loading.html
- [eks-fast-blog] https://aws.amazon.com/blogs/containers/fast-model-loading-for-ai-inference-on-amazon-eks/ (2026-09-01)
- [br-tiers] https://docs.aws.amazon.com/bedrock/latest/userguide/service-tiers-inference.html
- [br-price] https://aws.amazon.com/bedrock/pricing/
- [br-cris] https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html
- [br-scale] https://docs.aws.amazon.com/bedrock/latest/userguide/scaling-throughput-best-practices.html
- [br-cmi] https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html
- [br-cmi-inv] https://docs.aws.amazon.com/bedrock/latest/userguide/invoke-imported-model.html
- [br-cmi-cost] https://docs.aws.amazon.com/bedrock/latest/userguide/import-model-calculate-cost.html

**NVIDIA:**
- [l4] https://www.nvidia.com/en-us/data-center/l4/
- [l40s] https://www.nvidia.com/en-us/data-center/l40s/

**vLLM and the AWS vLLM DLC:**
- [vllm-opt] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/configuration/optimization.md
- [vllm-args] https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/engine/arg_utils.py
- [vllm-cache] https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/cache.py
- [vllm-quant] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/quantization/README.md
- [vllm-fp8] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/quantization/llm_compressor/fp8.md
- [vllm-kvq] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/quantization/quantized_kvcache.md
- [vllm-sd] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/speculative_decoding/README.md (method table and "Lossless guarantees", read 2026-10-12)
- [vllm-ar] https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/device_communicators/custom_all_reduce.py
- [vllm-kvlog] https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py
- [vllm-model] https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/config/model.py (`dtype=auto` loads FP32 models at FP16. `max_model_len` -1 or `auto` fits the longest context that fits. Read 2026-10-12)
- [vllm-faq] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/usage/faq.md ("Can the output of a prompt vary across runs in vLLM?")
- [vllm-bi] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/batch_invariance.md (`VLLM_BATCH_INVARIANT=1`, beta. Tested models)
- [vllm-metrics] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/design/metrics.md (`vllm:prefix_cache_hits`, `vllm:prefix_cache_queries`, `vllm:kv_cache_usage_perc`)
- [vllm-oai] https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/protocol.py (`prompt_logprobs`, `ignore_eos`)
- [vllm-bench-src] https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/benchmarks/serve.py (`--request-rate`: Poisson or gamma arrivals. `--burstiness`)
- [runai] https://raw.githubusercontent.com/vllm-project/vllm/v0.30.0/docs/models/extensions/runai_model_streamer.md
- [vllm-bench] https://docs.vllm.ai/en/latest/cli/bench/serve.html
- [dlc-vllm] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm/changelog/index.md
- [dlc-args] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/vllm/sagemaker_args.py
- [dlc-vllm-cfg] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm/configuration.md

**Benchmarks and studies:**
- [quant-study] https://arxiv.org/abs/2411.02355 (v4, 2026-05-26)
- [sdbench] https://specdecode-bench.github.io/ (updated 2026-04-02)
- [guidellm] https://github.com/vllm-project/guidellm (v0.8.1, 2026-10-08)
- [wrk2] https://github.com/giltene/wrk2 (README, the Coordinated Omission section: latency measured from the intended send time)

**TEI:**
- [tei-cli] https://github.com/huggingface/text-embeddings-inference/blob/main/docs/source/en/cli_arguments.md
- [tei-readme] https://github.com/huggingface/text-embeddings-inference/blob/v1.9.4/README.md
- [tei-docker] https://github.com/aws/deep-learning-containers/blob/main/docker/tei/cpu/Dockerfile

**Ray:**
- [ray-res] https://docs.ray.io/en/latest/ray-core/scheduling/resources.html
- [ray-perf] https://docs.ray.io/en/latest/serve/advanced-guides/performance.html
- [ray-batch] https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html
- [ray-as] https://docs.ray.io/en/latest/serve/advanced-guides/advanced-autoscaling.html
- [ray-asg] https://docs.ray.io/en/latest/serve/autoscaling-guide.html
- [ray-const] https://github.com/ray-project/ray/blob/ray-2.59.0/python/ray/serve/_private/constants.py
- [ray-entry] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_entrypoint.sh
- [ray-llm-const] https://github.com/ray-project/ray/blob/ray-2.59.0/python/ray/llm/_internal/serve/constants.py
- [ray-dict] https://github.com/ray-project/ray/blob/ray-2.59.0/python/ray/llm/_internal/common/dict_utils.py
- [ray-prefix] https://docs.ray.io/en/latest/serve/llm/user-guides/prefix-aware-routing.html
- [kuberay-svc] https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/rayservice.html

**Kubernetes and Karpenter:**
- [karp] https://karpenter.sh/docs/concepts/scheduling/
- [k8s-val] https://github.com/kubernetes/kubernetes/blob/master/pkg/apis/core/validation/validation.go

**Models and libraries:**
- [gliner2] https://github.com/fastino-ai/GLiNER2/blob/v2.1.0/gliner2/inference/runtime.py
- [pt-tune] https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html
- [st] https://github.com/UKPLab/sentence-transformers/releases/tag/v3.2.0 (2024-10-10)
- [diff-fast] https://huggingface.co/docs/diffusers/main/en/tutorials/fast_diffusion
- [diff-opt] https://huggingface.co/docs/diffusers/main/en/optimization/fp16
- [megacache] https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
- [lcm] https://huggingface.co/latent-consistency/lcm-lora-sdv1-5
- [sdxlt] https://huggingface.co/stabilityai/sdxl-turbo
- [hf-api] https://huggingface.co/api/models/Qwen/Qwen3-8B?expand[]=safetensors (also Qwen3-0.6B, Qwen3-4B and Qwen3-8B-FP8. Qwen3-4B fetched 2026-10-12: 4,022,468,096 BF16 parameters)
- [q8cfg] https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json
- [q06cfg] https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json (fetched 2026-10-12: 28 layers, 8 KV heads, 16 heads, `head_dim` 128, hidden 1024, `max_position_embeddings` 40,960)
- [q06card] https://huggingface.co/Qwen/Qwen3-0.6B (model card, fetched 2026-10-12: thinking on by default. "DO NOT use greedy decoding" in thinking mode. Recommended output length 32,768, or 38,912 for hard math and code)
- [q4cfg] https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json (fetched 2026-10-12: 36 layers, 8 KV heads, head_dim 128)
- [hfmem] https://github.com/alvarobartt/hf-mem (0.5.6, 2026-09-07)

**Other platforms:**
- [hf-as] https://huggingface.co/docs/inference-endpoints/guides/autoscaling
- [hf-qs] https://huggingface.co/docs/inference-endpoints/quick_start
- [together] https://docs.together.ai/docs/dedicated-endpoints/scaling (fetched 2026-10-12: `inflight_requests`, target 8 when no metric is given)
- [baseten] https://docs.baseten.co/deployment/autoscaling (fetched 2026-10-12: starting concurrency vLLM 32–128, SGLang 32, TEI 12, SDXL 1. Scaling triggers at `target_utilization_percentage`, default 70%, of the concurrency target)

## 12. ML review (2026-10-12)

**How it ran:** the ml-review skill (0.2.2), with its "Reviewing an ML plan" procedure. No AWS calls were made.
- **Wiki pages read in full before citing:** ml-training/inference-optimization, ml-architectures/attention, ml-libraries/vllm, ml-architectures/quantization, ml-training/llm-evaluation, ml-libraries/ray/serve, ml-architectures/embeddings §"8. Gotchas", ml-libraries/triton-inference-server (warmup and batching).
- **Web checks (2026-10-12):**
  - vLLM v0.30.0 sources: `optimization.md`, `arg_utils.py`, `config/cache.py`, `config/model.py`, the spec-decode docs, the FAQ, `batch_invariance.md`, `metrics.md`, `benchmarks/serve.py`, `kv_cache_utils.py` and the completions protocol
  - TEI `cli_arguments.md`
  - the Qwen3-0.6B card and config
  - the Baseten and Together scaling docs
  - Application Auto Scaling target tracking
  - the wrk2 README
  - the GuideLLM README.

**The plan in one paragraph.** gpubox turns on only output-neutral engine defaults: right-sized threads, a free event loop, batching, CUDA graphs, prefix caching and an explicit vLLM memory fraction. Output-changing knobs sit behind an eval gate. The user picks a scale preset (`demo`, `warm`, `auto`, `fixed`) and a goal. Each maps to concrete IC, Application Auto Scaling and engine settings. `plan` ranks 3–4 rows from Hub metadata, file sizes, the instance table, quotas and stored bench results, and labels every number by where it came from. `gpubox bench` replaces the estimates with measurements: a concurrency sweep finds the knee, and the knee sets the scaling target and the max.

**Dimensions reviewed:**
- the memory and KV math, and instance feasibility
- autoscaling metrics and targets for each workload
- quality-affecting defaults and the eval gate
- benchmark method
- cold-start claims
- the speed and cost figures shown to the user.

**Skipped:** the EKS and Bedrock mappings beyond their tables, IAM and security, network isolation, and training (M1c).

### 12.1 Findings, most severe first

**1. HIGH: decode speeds ignored KV reads, and were shown next to KV-full concurrency.** Fixed in 3.2, 3.5 and 3.6.
- **Evidence:** decode "reads the entire KV-cache for each new token" (wiki: ml-architectures/attention §"Prefill vs Decode"). The wiki's MBU formula counts weight bytes only (wiki: ml-training/inference-optimization §"1. Mental Model: Roofline, Prefill vs Decode, MBU vs MFU").
- **The numbers** (from the doc's own inputs. Arithmetic is mine): with ~20 sequences of 8k on Qwen3-0.6B, each step reads about 1.5 GB of weights plus about 18.6 GB of KV. That's about 67 ms at 300 GB/s, so each stream gets at most about 15 tok/s, and 7–10 expected.
- **What the old example implied:** it printed "~20 requests at 8,192 tokens" next to "decode per request ~100–140 tok/s". A reader would infer over 2,000 tok/s in total. The ceiling is about 295.
- **The change:** a `step_s` formula with the KV term. a KV-full column in the worked table. And a rule that plan never shows a single-stream speed beside a concurrency figure.
- **Confidence:** high for the ceilings. The 50–70% band is still a heuristic, and PS5 checks it.

**2. HIGH: the KV formula was applied to every LLM.** Fixed in 3.2.
- **Where it's wrong:**
  - MLA caches a latent (wiki: ml-architectures/attention §"Multi-Latent Attention (MLA)").
  - Sliding-window layers stop growing at W tokens (same page, §"Sliding Window Attention").
  - Linear or state-space layers keep a constant state (§"Decision Table").
  - Multimodal encoders add memory the overhead term doesn't hold.
  - vLLM's `dtype=auto` loads FP32 checkpoints at FP16 [vllm-model].
- **Failure scenario:** plan marks a DeepSeek-V2-Lite (MLA) or Gemma 3 (5:1 local:global) deploy infeasible, or shows a few concurrent requests where vLLM holds many. Plan marks a VLM feasible when its encoder needs more memory. It overstates an FP32 checkpoint 2×. A missing `head_dim` falls back to hidden ÷ heads, which is wrong for Qwen3-0.6B (64 against the real 128 [q06cfg]).
- **The change:** a validity guard. Unknown cases fall back to the weights rule plus vLLM's own startup check, and calibrate from the log line.
- **Confidence:** high on the direction. The size of the error for each model is unmeasured.

**3. HIGH: the default `max_model_len` of 8192 cuts reasoning models short, and it was labeled "none".** Fixed in 3.2 and 4.1.
- **Evidence:** Qwen3 thinks by default, and its card recommends 32,768 output tokens [q06card].
- **Failure scenario:** a hard prompt on the planned Qwen3 template ends with `finish_reason: "length"` inside `<think>`, with no answer. Nothing flags it.
- **The change:**
  - Detect a thinking chat template, and default to the model maximum where it fits. vLLM 0.30 also has `--max-model-len auto` [vllm-model].
  - Where it doesn't fit, show the cut at consent as quality-affecting.
  - Report the share of `length` finishes.
  - Follow-on: the vLLM target formula (2.4) now uses the expected request length, so the longer context doesn't push the target to 1.
- **Confidence:** high on the mechanism. How often 8192 actually cuts answers is unmeasured (PS5).

**4. HIGH: the eval gate as written couldn't tell a regression from noise.** Fixed in 4.6, 4.1, PS4 and PS6.
- **Greedy exact match is the wrong LLM metric.** One flipped token changes the rest of a long output. vLLM outputs vary with batch composition even for the same config [vllm-faq]. Qwen3 warns against greedy decoding in thinking mode [q06card].
- **"The example set" had no minimum size.** The wiki asks for 100–300 examples with bootstrap CIs (wiki: ml-training/llm-evaluation §"Building YOUR Eval Pipeline (Evaluation-Driven Development)", §"Common Anti-Patterns").
- **Failure scenarios:**
  - FP8 against bf16 "fails" on greedy match even with equal quality, so users learn to pass `--accept-quality-risk` and the gate is gone
  - 5 examples "pass" a 3% regression
  - speculative decoding "fails" on baseline nondeterminism alone.
- **The change:** at least 100 examples. a baseline-vs-baseline noise floor. Batch-invariant mode for lossless knobs [vllm-bi]. And a metric for each output type (labels first, then teacher-forced agreement through `prompt_logprobs` [vllm-oai] or a pairwise judge. Neighbor overlap for embeddings. Entity F1 with CIs for NER).
- **Confidence:** high.

**5. HIGH: bench replayed a few examples with prefix caching on, so the measured numbers measured the cache.** Fixed in 6.2.
- **Evidence:** prefix caching is on by default in vLLM [vllm-args]. A hit rate above 50% is the biggest cost lever (wiki: ml-training/inference-optimization §"6.4 KV-Cache Sharing: Prefix Caching / RadixAttention").
- **Failure scenario:** 5 examples × 40 repeats per step give nearly every request a full prefix hit (inferred). TTFT and the knee come out optimistic, and the target is set too high. Then production traffic with unique prompts queues at a concurrency that bench called safe.
- **Uncontrolled output lengths** (vLLM applies `generation_config.json` by default (wiki: ml-libraries/vllm §"Gotchas")) add noise.
- **The change:** a nonce on each repeat by default, a `--shared-prefix` mode, the hit rate reported, `max_tokens` pinned, and speed per output token.
- **Confidence:** high on the direction. PS5 now measures the size.

**6. HIGH: closed loop only, so coordinated omission hid tail latency.** Fixed in 6.1 and 6.2.
- **Evidence:** closed-loop clients stop sending while the server stalls, so "most of the high latency artifacts … will be ignored" [wrk2].
- **Failure scenario:** consent shows a closed-loop p95 at the target. Real (open) arrivals at the same mean concurrency spend part of the time above the target. Stalls then hit every arrival. So the p95 the user gets is higher than the one they approved (inferred).
- **The change:** the closed-loop sweep still finds the knee, since the scaling metric is in-flight requests. The SLO verdict comes from a Poisson step at the target's rps, with latency measured from the scheduled send time [vllm-bench-src][guidellm].
- **Confidence:** high on the mechanism, medium on its size for these workloads.
- **Wiki gap:** no wiki page covers open- vs closed-loop load or coordinated omission.

**7. HIGH: "spiky" mapped to `auto` with min 1, but scale-out takes 6–15 min.** Fixed in 2.6.
- **Evidence:** a new copy is a new instance: 372 s on CPU (M0 (i)), and 9 min or more on GPU (5.1).
- **Failure scenario:** a 3-minute launch burst at 5× traffic is served by one copy. Requests queue or time out, and the second copy arrives after the burst.
- **The change:** a burst row that sizes `min` to the burst. Also a consent warning when the user keeps min 1, and `auto` with min 1 kept for ramps.
- **Confidence:** high.

**8. MEDIUM: 4.1's "By goal" column could read as goals applying quantization.** Fixed: "suggested only, never applied by a goal". It contradicted 1 and 4.6 only by ambiguity, but an implementer would code from that table.

**9. MEDIUM: the vLLM default target is a worst case.**
- **The problem:** ⌊0.5 × full-length concurrency⌋ gives 1 for Qwen3-8B bf16, so a second chat adds a $1.13/h instance. The cap of 8 is low next to Baseten's 32–128 starting point for vLLM, though Together's default is 8 [baseten][together].
- **Partly fixed:** the formula now uses the expected request length (finding 3).
- **Recommended:** let the bench set the target. In the bench, watch `vllm:kv_cache_usage_perc` and preemptions, since preemption recompute is the real cost of over-committing KV [vllm-opt][vllm-metrics].

**10. MEDIUM: the TEI target of 12 is Baseten's GPU starting point.**
- **The problem:** Baseten also scales at 70% of the target, so about 8.4 in flight [baseten]. On a copy with 2 physical cores (c6i.xlarge), 12 in flight probably queues deep (inferred).
- **Recommended:** a separate CPU default (4, opinion) until PS11 measures it, and 8 on GPU.

**11. MEDIUM: a 60 s scale-out cooldown against a 6–9 min add-a-copy time may overshoot.**
- **The problem:** Application Auto Scaling counts the pending capacity only "while the scale-out cooldown period is in effect" [aas-tt]. If the per-copy metric still reads high after 60 s because the new copy isn't serving yet, target tracking may add more (inferred). Whether the metric divides by desired or by serving copies is unverified.
- **Bound:** the consented max caps it, but it's still cost the user didn't expect.
- **Recommended:** PS8 now runs 60 s and 360 s. For `auto`, default the cooldown to the measured add-a-copy time.

**12. MEDIUM: the 41 s explicit wake is a CPU number.** Fixed in 1, 5.2 and PS1.
- **The problem:** GPU with the instance still running isn't measured. M0 (c) estimated about 400 s for a vLLM IC start.
- **The change:** PS1 now measures it (+$0.50).

**13. MEDIUM: bench statistics.**
- **The problems:**
  - p99 from 200 samples rests on 2 tail points, and max on 1
  - there are no repeats or CIs
  - the 5% "flat rps" rule may sit inside run-to-run noise
  - doubling steps leave the knee uncertain within 2×
  - a new concurrency's first seconds include new batch shapes
  - WAN RTT from the user's machine adds to every client number.
- **Recommended:**
  - show p99 only at 1,000 samples or more (else "n/a")
  - bisect once between the last good and the first bad step
  - discard the first 10% of each step, as GuideLLM's warmup does [guidellm]
  - record an RTT baseline at concurrency 1 and the client's Region
  - percentiles, not means (wiki: ml-training/inference-optimization §"2. Performance Metrics — What to Actually Track").
- **Coverage:** PS4 now measures the noise.

**14. MEDIUM: the cost figures flatter.**
- **$ per 1k at the knee** assumes 100% busy. At the target it's 1 ÷ factor higher (+43% at 0.7). For `demo`, the idle tail dominates per-request cost at low volume.
- **The Bedrock comparison** uses $ per 1M output tokens, but Bedrock also bills input tokens. Self-hosting's $/h covers prefill too ("Decode cost ≠ prefill cost", wiki: ml-training/inference-optimization §"2. Performance Metrics — What to Actually Track").
- **Recommended:** show $ per 1k at the target, and compare $ per request at the measured input:output token mix.

**15. MEDIUM: TEI's `AUTO_TRUNCATE=true` (its default) changes outputs silently** for inputs over the model's maximum [tei-cli]. The wiki says most embedders "silently truncate at 512 tokens" (wiki: ml-architectures/embeddings §"8. Gotchas").
- **Recommended:** show the model's maximum input at plan and consent, count truncated inputs in bench, and point to chunking.

**16. MEDIUM: the overhead and prefill terms are static.**
- **Overhead:** max(1.5 GB, 0.1 × weights) doesn't grow with `max_num_batched_tokens`. The `throughput` goal sets 8192, and throughput mode doubles the default [vllm-args].
- **Prefill:** the estimate leaves out attention FLOPs. For Qwen3-0.6B at an 8k prompt, causal attention is about 0.8× the linear FLOPs (≈ 7.7 vs ≈ 9.8 TFLOP. My arithmetic).
- **Recommended:** add both terms, and let PS5 calibrate them.

**17. MEDIUM: the CPU fit ignores copies per instance.** Once PS7 allows more than 1 copy, the rule must be weights × 1.5 × copies ≤ 0.75 × RAM. Each copy's threads must match that copy's reserved cores.

**18. LOW:** the `target` comment read "else 2.4", like a number. Fixed.

**19. LOW: the GPU wake-cycle cost bills the ~6 min of alarm detection,** when there's no instance to bill from 0 instances. That's about $0.11 high. It's labeled inferred.

**20. LOW: the GPU wake breakdown in 5.1 can't confirm itself.** It borrows the CPU detection time and sums to the measured total by construction. PS2 should measure the phases.

**21. LOW: EAGLE-3 heads are trained on the base model.** On a user's fine-tune (M1c), acceptance falls, and below 40% the overhead can outweigh the savings (wiki: ml-training/inference-optimization §"5.1 Speculative Decoding"). The speed check reruns per model sha, which the bench keys already cover.

**22. LOW: 4.3's "check outputs match" for batching should use 4.6's NER agreement metric,** since padding changes numerics.

### 12.2 What I changed in this doc
- **2.4:** the vLLM target uses the expected request length. Baseten's vLLM range was added.
- **2.6:** the "spiky" row was split, with a rule for bursts (finding 7). The `target` comment was reworded.
- **3.2:**
  - the `step_s` decode formula and its sources
  - the KV-formula validity guard and missing-field rules
  - the reasoning-model context rule
  - the KV-full column and the reading notes.
- **3.5 and 3.6:** the speed examples now name the concurrency.
- **4.1:**
  - the `max_model_len` risk
  - the speculative-decoding gate
  - "suggested only, never applied by a goal" on quantization.
- **4.6:** the comparison rules (set size, noise floor, batch invariance, a metric per output type).
- **1 and 5.2:** the 41 s wake labeled CPU. The GPU warm path marked unmeasured.
- **6.1 and 6.2:** cache realism, length control, and the open-loop check.
- **Section 8:**
  - PS1 adds the GPU warm-instance wake (~$2.20 GPU, was ~$1.70)
  - PS4 adds the bench-method checks and a labeled set (~$0.85, was ~$0.55)
  - PS5 adds KV-aware decode, cache inflation, the noise floor and reasoning truncation (~$4.70, was ~$4.20)
  - PS6's equality rule changed
  - PS8 adds the cooldown variants (~$0.60, was ~$0.40)
  - the critical M1b set is now about $4.25 (was about $3).
- **Section 11:** new sources: [vllm-model], [vllm-faq], [vllm-bi], [vllm-metrics], [vllm-oai], [vllm-bench-src], [wrk2], [q06cfg] and [q06card]. Notes on [baseten] and [together].
- **Not changed:** the presets, the goals, the evidence labels, the allowlist stance, the roadmap, and the MEDIUM items 9–11 and 13–17 beyond the notes above.

### 12.3 Questions this review adds for the human
1. **Reasoning LLMs:** default to the model's full context where it fits, or keep 8,192 with a consent warning? Full context costs capacity: Qwen3-0.6B on an L4 drops from ~20 to ~4 full-length requests at once.
2. **The eval gate's minimum:** require 100 or more representative examples, ideally labeled, before a quality-changing knob can pass, with `--accept-quality-risk` as the only bypass?
3. **Bench defaults:** accept an extra open-loop step (about 5–10 more instance-minutes per bench) and nonce-salted prompts by default, so that "measured" means production-like?
4. **Bursty use:** recommend a higher `min` (it costs money while idle), or `min` 1 with the consent warning?

### 12.4 Verdict
The structure is sound: output-neutral defaults first, eval-gated knobs, and measurements over estimates. With the seven HIGH fixes applied, it's ready for the spikes. The MEDIUM items are calibration work for PS4, PS5, PS8 and PS11 before `auto` ships in M1b. **Reviewed:** the memory and KV math and feasibility, scaling metrics and targets, quality-affecting defaults and the eval gate. Also reviewed: bench method, cold-start claims, and the user-facing speed and cost figures. **Skipped:** EKS and Bedrock beyond their tables, IAM and security, network isolation, and training.

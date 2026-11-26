# Performance spikes PS1–PS4, PS8, PS9: results (2026-10-12)

These are real runs in the GPU test account (`<test-account>`, us-east-1), approved by the human ("Run PS1-PS4 and PS8-PS9 now"). The spike rows are in the [performance and scaling design](../research/2026-10-12-performance-and-scaling.md), section 8.
- **Evidence:** `docs/spikes/perf/ps1.json`, `ps3.json`, `ps4.json`, `ps8.json` and `ps9.json`, with the per-request and per-wake records under `docs/spikes/perf/raw/`. Failed attempts are kept as `*-attempt<n>.json`.
- **Teardown:** every run tore down in `finally`, and the reaper confirmed nothing was left ("Cost and cleanup" below).
- **Account information:** account IDs are redacted in every file (`<account-id>`).
- **Harness:** plain boto3 in `tests/spike/perf/`, as in M0. The GLiNER2 app is a copy of the template with env knobs and a PS3 probe. The load tool is `tests/spike/perf/load.py`.
- **The client** ran in us-west-2. The round trip to the us-east-1 runtime was about 75 ms at p50, and it's included in every client latency below. The client used at most 0.02 cores, so it was never the bottleneck.

**Summary**

| Spike | Result | Key number |
|---|---|---|
| PS1 CPU | (b) misses 90 s with today's Ray layout; passes with one S3 prefix | explicit warm wake 234 s today, **63–65 s** with bundle and weights in one prefix |
| PS1 (c) | works | the 10 s alarm detects in 37–54 s (vs 124–229 s); the metric itself stays at 1 datapoint per minute |
| PS1 GPU | **blocked** | ml.g6.xlarge InsufficientInstanceCapacity 3 times (about 38 min each); no instance ever started |
| PS2 | **blocked** (GPU); the CPU breakdown was measured | CPU copy start: 133–159 s of model download for the 834 MB weights channel, about 0 s with one prefix |
| PS3 | CPU answered; GPU blocked | a reserved core is 1 vCPU of hard CFS quota (2 → 1.96 cores burned); memory isn't capped at the reservation; the template runs 1 torch thread, serially |
| PS4 | passed | default `t2-b0-a0` (2 threads, no batching, no offload): **6.95 rps** at p95 336 ms vs the template's 4.98 rps; outputs equal on all 12 variants |
| PS8 | passed | second copy serving at **414 s**; no overshoot with a 60 s or a 360 s cooldown; scale-in 15.7 min; the guard held 22 min |
| PS9 | passed | both scheduled actions applied within 1–20 s; the min-1 action woke a 0-copy IC (first 200 at 224 s) |

Total cost upper bound: **$4.96** against the $6 cap ("Cost and cleanup" below).
- $2.16 of that is the three GPU capacity waits, during which no instance existed (likely $0 billed).
- The CPU work was $2.80.

## PS1: can gpubox wake faster than the alarm?

**Setup (CPU).** The gpubox-shaped GLiNER2 IC on the Ray CPU DLC, on ml.c6i.xlarge:
- 2 cores + 4096 MB, with weights as an `AdditionalModelDataSources` channel, as `render.py` builds it;
- render.py's policies: target tracking at 5.0 on high-resolution concurrency, the +1 step policy, and the 60 s wake alarm on `NoCapacityInvocationFailures`.

Each wake is timed from the first 400 "no capacity" to the first 200, polling every 2–5 s with a cached runtime client (no retries). The phases come from describes every 5 s, the alarm history, and Application Auto Scaling's activities.

| Path | Instance | First 200 | Phases (seconds after the first 400) |
|---|---|---|---|
| (b) explicit `UpdateInferenceComponentRuntimeConfig` | running | **233.5** | update at 0, copy at 200, InService at 220 |
| (a) today's 60 s alarm | running | **437.1** | alarm 168, desired 1 at 172, copy at 395 |
| (b) explicit | released | **373.9** | instance at 114, copy at 344 |
| (a) alarm | released | **717.2** | alarm 200, instance at 391, copy at 675 |
| (c) enhanced metrics + 10 s alarm | running | **298.3** | alarm 54, desired 1 at 57, copy at 247 |
| (c) enhanced metrics + 10 s alarm | released | **438.0** | alarm 37, instance at 184, copy at 414 |
| (d) one S3 prefix + `DataCacheConfig`, explicit | running | **62.7, 64.7** | copy at 58 and 57 |
| (d) one S3 prefix + `DataCacheConfig`, explicit | released | **438.7** | instance at 161, copy at 379 |

**Where the CPU copy start goes.** Detailed observability's lifecycle gauges give this per copy (CloudWatch PromQL, read-only; no OTel enrichment needed):
- **Model download (S3 to instance):** 133–159 s on every copy start with today's layout, warm instance or not. With the bundle and the weights in one primary `S3Prefix` it's 31–200 ms, even for the very first copy.
- **The load phase (pip install, Ray, Serve, model load):** 30–36 s.
- **Container start:** 0.2–6.7 s.

So with today's layout the 834 MB weights channel is fetched again on every wake. On a fresh instance, the 4.7 GB image pull (no container caching on CPU types) takes about as long as the download, so path (d) saves nothing cold.

**Pass criteria, one by one:**
- **"(b) serves within 90 s with the instance running": fails as rendered today (233.5 s), passes with path (d) (62.7 and 64.7 s).** M0 (g)'s 41 s, which the design cites as a CPU Ray app, was in fact a TEI container (`tests/spike/test_g_model_swap.py`).
- **"Every path's phases are recorded": yes.** That's the table above, plus `raw/perf-ps1*-wake-*.json`.
- **(c): it works, but not the way the design assumed.**
  - `MetricsConfig {EnableEnhancedMetrics: true, MetricPublishFrequencyInSeconds: 10}` was accepted (detailed observability came on by default).
  - **The metric's real period:** `NoCapacityInvocationFailures` is still published as one datapoint per minute, under `InferenceComponentName` only.
  - **Detection:** a 10 s-period alarm on it still went to ALARM 37–54 s after the first 400, against 124–229 s for the 60 s alarm.
  - **Flapping:** the alarm flaps ALARM ↔ INSUFFICIENT_DATA every minute and re-runs the +1 step each time, which is harmless at max 1.
  - **Price:** a high-resolution alarm is $0.30 per alarm-month against $0.10 [cw-price].
  - **Unverified:** whether a 10 s alarm detects as fast on an endpoint without enhanced metrics.

**A wake-alarm hazard (found here, then tested in (e)).**
- **The mechanism:** SageMaker's `NoCapacityInvocationFailures` datapoints reach the alarm up to about 4.5 min late (a 17:55 datapoint was evaluated at 17:59:25). After a burst of 400s the alarm stays in ALARM for several minutes; in (e) it went to INSUFFICIENT_DATA about 9 min after the first 200.
- **When it bites:** if anything resets the alarm to OK in that window (here the harness's `SetAlarmState`), a late datapoint makes a fresh OK→ALARM transition, and that re-runs the +1 step.
- **The effect:** in the first CPU run this woke a drained IC at +14.6 s, and its instance could never be released. That run is kept as `ps1-attempt4.json`. Both re-runs observed followed such a transition. None came from an alarm that simply stayed in ALARM.
- **The fix in the harness:** `prepare_wake` disables the alarm's actions while draining, waits 6 min after the last 400, resets the alarm to OK, checks that it stays OK through one more evaluation, then re-enables it. The reset was needed 1–2 times per wake.
- **For gpubox:**
  - `gpubox stop` is safe, because it sets MaxCapacity 0.
  - Idle scale-to-zero after a wake is safe too, per (e).
  - An explicit drain (bench, or a future `stop` that only sets copies) within about 10 min of a 400 burst should keep the scalable target's max at 0 until the alarm leaves ALARM (opinion).

**(e) Scale to zero after an alarm wake** (an addition from the hazard above; GLiNER2 in path (d)'s layout, render.py's policies, `ps1.json` part `cpu-idle-after-alarm-wake`).
- **The alarm wake:** the first 200 came at 307.9 s. The alarm fired at 201 s and the copy came at 249 s, so with (d)'s layout detection dominates.
- **Idle afterwards:** with no traffic, target tracking set 0 copies 431 s after the first 200 (7.2 min; its scale-in alarm was already low before the wake).
- **The wake alarm:** it was still in ALARM then, and went to INSUFFICIENT_DATA 547 s after the first 200.
- **The result:** the copy stayed at 0 for the full 6-min check, and no step re-run came.
- **Not measured:** a second idle tail after a second wake.

**GPU half: blocked by capacity.** Three attempts to create the ml.g6.xlarge endpoint each ended in `InsufficientInstanceCapacity` after 37–39 min: 17:08–17:46, 17:49–18:27 and 18:31–19:10 UTC. No instance ever started (the ledger saw 0 instances throughout). The account's g6.xlarge quota is 1, so the attempts couldn't overlap.
- The test is ready (`tests/spike/perf/test_ps1_gpu.py`): AL2023 vLLM v2.6, the M0 (j) pin, Qwen3-0.6B, `DataCacheConfig` on, and the PS3 probe as a vLLM `--middleware`.
- Not measured: (b) with the instance running, (b) from 0 instances, and (a) from 0 instances, so the GPU explicit-wake number from ML review finding 12 is still open.
- **On the first attempt,** a harness bug staged no weight files. They were added to the run's own prefix before the IC was ever created, then the bug was fixed ("Notes on the runs").

**What it changes:**
1. **The Ray template layout** (`render.py`'s Ray container, spec 3):
   - put the bundle and the weights in one uncompressed `S3Prefix` as the Model's `ModelDataSource`, with no `AdditionalModelDataSources`;
   - then `DataCacheConfig` is accepted.
   - This is what makes the explicit wake fast. It's the design's open item in 5.2 ("For Ray: research staging the bundle and the weights in one prefix"), now measured.
   - **Cost:** content-addressed `weights/` and `bundles/` keys become a per-deployment prefix (an S3 server-side copy, or a manifest-driven layout), and the leases follow. That's opinion, for the spec.
2. **Explicit wake, in the proxy and `gpubox ui` (after P6):** keep it. It beats the alarm in every state: 234 vs 437 s warm and 374 vs 717 s cold today, and 63–65 s warm with (d). Correct the "41 s" in design sections 1 and 5.2: that was TEI.
3. **The faster alarm (5.2):** a 10 s-period wake alarm saves about 2 min per alarm wake for about $0.20 per month more. Adopt it for `demo` (opinion), after one check of whether it needs `EnableEnhancedMetrics` at all.
4. **The wake alarm's missing-data rule:** keep `missing`. (e) shows scale to zero works after a wake. The hazard is only for explicit drains right after a 400 burst; see above.
5. **Timeouts:** the 90 s wake budget is reachable on CPU only from a running instance. From 0 instances, plan for about 6–7 min (explicit) or about 12 min (alarm) on c6i with today's layout.

## PS2: what dominates a GPU wake?

**Blocked:** no g6.xlarge capacity (see PS1). PS2's two wakes from 0 instances, and the container-caching check, weren't run.

**What was settled anyway:**
- **Reading the breakdown works:** detailed observability's lifecycle gauges (`model_download_time`, `gpu_load_time`, `container_start_time`, per IC and per container host; `e2e_duration` per endpoint operation) can be read with a SigV4 PromQL call needing only `cloudwatch:GetMetricData` and `ListMetrics`. No account-level OTel enrichment was needed, so `status` and `bench --cold` can read it read-only (design 5.3).
- **The CPU breakdown** is in PS1.
- **The GPU test** records the same gauges once capacity allows.
- **What the GPU breakdown has to separate:** vLLM captures CUDA graphs during startup, about 30 s of warmup with graphs on (wiki: ml-libraries/vllm §"CUDA Graphs vs Eager Mode"), and its first request can be slow (§"Gotchas"). So PS2 must read `gpu_load_time` and the copy-to-first-200 gap apart, rather than as one IC start.

## PS3: what does an IC reservation really give?

**Setup.** The stdlib probe (`tests/spike/perf/apps/probe/gpubox_probe.py`) ran inside the GLiNER2 replica, plus a burn of 4 spinning processes for 4 s.

**The CPU IC (2 cores + 4096 MB) on ml.c6i.xlarge** (Xeon 8375C: 2 physical cores, 4 logical; thread siblings 0,2):
- **The reservation is a hard cap.** cgroup v1 `cpu.cfs_quota_us` 200000 / `cfs_period_us` 100000, and the 4 spinners got **1.96 cores** in total.
  - `cpuset` and `sched_getaffinity` are all 4 CPUs, so the copy can run on any logical CPU, for at most 2 CPU-seconds per second.
  - PS4b reserved 3 cores: quota 300000, burn 2.95 cores.
  - 4 cores was refused: "not enough hardware resources".
  - **A reserved "core" is one vCPU of CFS time, and 3 is the most one copy can reserve on c6i.xlarge.**
- **Memory isn't capped at the reservation:** `memory.limit_in_bytes` is 6.49 GiB, not 4096 MB.
- **Ray sees the quota:** `ray.cluster_resources()["CPU"]` is 2.0 (3.0 with 3 cores).
- **The template is single-threaded and serial.**
  - `OMP_NUM_THREADS=1` (from `num_cpus: 1`) and `torch.get_num_threads()` = 1.
  - 8 concurrent requests came back in a 0.24 s staircase (0.34 s … 2.05 s).
  - Plain `nproc` reports 1 inside the replica, because GNU `nproc` honors `OMP_NUM_THREADS`; `nproc --all` reports 4.

**The GPU IC: blocked** (no g6 capacity). The probe is staged next to the weights and added with `SM_VLLM_MIDDLEWARE`, an append flag the AL2023 image passes through. It's checked offline against a real Starlette app.

**Pass criteria:**
- **"Is a core a vCPU or a physical core?"** A vCPU of CFS quota: yes.
- **"Is the reservation a cap?"** For CPU yes, for memory no.
- **"Is the GLiNER2 template single-threaded?"** Yes.
- **For the GPU IC:** not answered.

**What it changes:**
- Threads must equal the reserved cores, never more (PS4).
- Keep 2 cores on c6i.xlarge. A third reserved core adds only a hyperthread sibling (PS4b).
- Memory sizing can stay at 4096 MB for placement.

## PS4: the best GLiNER2 template defaults

**Setup.** Twelve variants: threads {1, 2, 4} × batching {off, 8} × async offload {off, on}.
- **Baseline:** `t1-b0-a0` sets no knob, which is exactly today's template.
- **Knobs** (`tests/spike/perf/apps/gliner2`): Ray `num_cpus` = min(threads, 2), and `torch.set_num_threads` set explicitly.
- **Pins:** the same Ray CPU DLC digest and `gliner2[local]==2.1.0` as the template.
- **Instances:** one ml.c6i.xlarge endpoint per variant, benched one at a time.
- **Each bench:**
  1. the equivalence set (24 fixed texts at concurrency 8, against the baseline at concurrency 1);
  2. an RTT probe;
  3. a closed-loop sweep at concurrency 1–16 (warmup 20; at least 200 kept requests and 45 s per step; the first 10% discarded; nonce-salted bodies);
  4. an open-loop Poisson step at the knee's rps (at least 200 requests and 60 s).
- **c7i and bf16: skipped.** The account's ml.c7i.xlarge endpoint quota is 0, and AMX is c7i-only.

| Variant | Single request p50 | Best rps with p95 ≤ 2× single | Peak rps (concurrency) | Open-loop p95 at the knee rps |
|---|---|---|---|---|
| `t1-b0-a0` (today) | 273 ms | 4.98 (c2, p95 415 ms) | 4.98 (c2) | 2.82 s |
| `t1-b0-a1` | 280 ms | 6.59 (c2) | 6.59 (c2) | 15.9 s |
| `t1-b8-a0` | 309 ms | 4.24 (c2) | 9.60 (c16) | 0.66 s |
| `t1-b8-a1` | 312 ms | 4.40 (c2) | 5.59 (c16) | 3.52 s |
| **`t2-b0-a0`** | **199 ms** | **6.95 (c2, p95 336 ms)** | 6.95 (c2) | 12.9 s |
| `t2-b0-a1` | 224 ms | 5.39 (c2) | 5.39 (c2) | 11.9 s |
| `t2-b8-a0` | 234 ms | 5.70 (c2) | **11.44 (c16, p95 1.72 s)** | 0.53 s |
| `t2-b8-a1` | 214 ms | 6.14 (c2) | 6.81 (c16) | 7.04 s |
| `t4-b0-a0` | 323 ms | 3.02 (c1) | 3.13 (c2) | 10.2 s |
| `t4-b0-a1` | 260 ms | 4.67 (c2) | 4.79 (c4) | 17.3 s |
| `t4-b8-a0` | 360 ms | 2.79 (c1) | 6.99 (c16) | 1.00 s |
| `t4-b8-a1` | 386 ms | 2.67 (c1) | 3.35 (c16) | 2.22 s |
| PS4b `r3-t3-b0-a0` (3 cores reserved) | 238 ms | 5.96 (c2) | 5.96 (c2) | 22.3 s |
| PS4b `r3-t3-b8-a0` (3 cores reserved) | 273 ms | 7.80 (c4) | 11.37 (c16) | 0.94 s |

**Pass criteria:**
- **"Knee and p95 recorded per variant": yes.** All 12, plus the two PS4b shapes, in `ps4.json` and `raw/ps4-*`. The knee was concurrency 2 for every variant but the 4-thread ones (concurrency 1), stopped by the 2× SLO.
- **"The default chosen has the best rps with p95 ≤ 2× the single-request latency": `t2-b0-a0`,** at 6.95 rps against 4.98 for today's template (+40%), with the single-request p50 down from 273 to 199 ms. That's client-side and includes about 75 ms of RTT.
- **Outputs: all 12 variants matched the baseline.** On 24 texts and 99 entities, every entity and span was equal and the largest score difference was 8.8e-6 (the limit is 1e-4). Batching changes nothing. A local Ray 2.59 run had matched before any deploy.
- **bf16: not run** (no c7i quota), so it stays off, as the design requires without a passing eval.
- **The open-loop step:** see the bench-method findings below.
- **Run-to-run noise:** `t2-b0-a0` was swept three more times on a fresh endpoint. rps varied 0.7%, 1.4%, 1.7% and 2.5% at concurrency 2, 4, 8 and 16, and the second instance ran about 3% above the first. Concurrency 1 varied 14%, because the first sweep after the 20-request warmup was slow.

**Why** (wiki: ml-training/inference-optimization §"10. Performance-Tuning Playbook", measure first):
- **Threads above the reservation hurt.** Four torch threads under a 2-vCPU CFS quota get throttled every period (3.0 rps, single-request 323 ms). Two threads on the 2 physical cores are the sweet spot. A third reserved core adds only a hyperthread sibling (PS4b: 5.96 rps).
  - This is PyTorch's advice to match intra-op threads to the cores you really have [pt-tune].
  - The wiki doesn't cover CPU threading under cgroup quotas (a wiki gap).
- **Async offload lost in every pairing under load.**
  - `asyncio.to_thread` lets up to `max_ongoing_requests` (5) model calls run at once, each with N torch threads, inside a 2-vCPU quota.
  - The result: oversubscription, falling rps with concurrency, and the worst open-loop tails (12–17 s).
  - The design's reason for it (Ray's event-loop watchdog) didn't show: about 3,000 requests per variant ran with no replica restart.
- **Dynamic batching buys throughput, not latency.** `@serve.batch(8)` reached 11.4 rps (1.65× the default) but adds the batch wait and the batch compute to every request. So under the 2× rule it never wins. This is the dynamic-batching trade in the wiki's table, "flushes on time/size" with bounded latency (wiki: ml-training/inference-optimization §"7.1 Continuous (In-Flight) Batching — The Biggest Win"; ml-libraries/ray/serve §"Request Batching").

**What it changes (design 4.3 and 2.4):**
- **Template default:**
  - `num_cpus` = the reserved cores (2);
  - `torch.set_num_threads(2)`, set in `__init__` and checked again in the calling thread;
  - no batching and no `asyncio.to_thread`.
- **`throughput` goal:** batching 8 with no offload (`t2-b8-a0`), with `max_ongoing_requests` 16 and target 8 (design 2.4).
- **Async offload: drop it as a default.** If an app needs it for long calls, cap concurrent model calls at one (opinion).
- **Never set threads above the reservation.** `doctor` should warn when an own-code app does.
- **The default scaling target for the Ray template stays 2** (design 2.4). The measured knee is 2, so a bench sets `balanced` to ⌊0.7 × 2⌋ = 1.

**Bench-method findings (design 6.2).** Every latency above is a percentile, never a mean (wiki: ml-training/inference-optimization §"2. Performance Metrics — What to Actually Track").
- **An open-loop step at the knee's rps is a saturation test, not an SLO check.**
  - For a serial app the knee's rps is the copy's capacity, so Poisson arrivals at that rate queue without bound. Without batching, the open-loop p95s were 7–64× the closed-loop p95 at the same rps (2.8–22 s).
  - With batching and no offload, the knee's rps sat well below capacity and the open-loop p95 stayed low (0.53–1.0 s, 1.3–2.5× the closed-loop p95).
  - Keep the design's rule (open loop at the target's rps, which is the goal factor × the knee's rps), and never at the knee itself.
- **The 5% "flat rps" rule sits above the measured noise** at concurrency 2 or more (at most 2.5%). Concurrency 1 needs a longer warmup, or its first sweep discarded.
- **The 2× SLO rule penalizes batching by construction.** Report peak rps next to it, as the table does.

## PS8: how `auto` behaves

**Setup.**
- **Endpoint:** a gpubox-shaped GLiNER2 IC (the template: serial, 4.55 rps per copy) on ml.c6i.xlarge, with `MaxInstanceCount` 3.
- **Scaling objects:** a tagged scalable target with min 1; target tracking on `SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution` at 2.0 (scale-in cooldown 300 s); later an `InvocationsPerCopy` guard.
- **Load:** closed-loop concurrency 3. One copy carries 3 in flight, so target tracking wants 2 copies; with two copies each carries 1.5, so a third copy would be an overshoot.
- **MaxCapacity 3 in P1 and P2,** not the row's 2, so that an overshoot could show.

**The alarms Application Auto Scaling created:**
- **Concurrency policy, scale-out:** `Maximum` over 10 s, 3 periods, > 2.0.
- **Concurrency policy, scale-in:** 90 periods of 10 s (15 min), < 1.8.
- **Guard:** `Sum` over 60 s, 3 periods, > 600; and 15 periods, < 540.

| Phase | Result |
|---|---|
| P0, MaxCapacity 1 (bench's pin, 6.4), 5 min of load | scale-out alarm in ALARM after 61 s; desired stayed 1, instances 1, no activity |
| P1, ScaleOutCooldown 60 s | activity at 49 s (desired 2 at 59 s); 2nd instance at 174 s; 2 copies at 391 s; **2nd copy serving at 414 s**; max desired 2 |
| P1 scale-in after the load stops | desired 1 at **943 s** (15.7 min); the extra instance released at **1691 s** (28.2 min) |
| P2, ScaleOutCooldown 360 s | desired 2 at 59 s; 2nd instance at 162 s; 2 copies at 403 s; serving at 415 s; max desired 2 |
| P3, guard (InvocationsPerCopy target 600/min) | fast requests paced at 19 rps (570 per copy per minute); concurrency's scale-in alarm fired at 934 s; **2 copies held for the full 22 min** |
| P3 control, guard deleted, same load | scale-in activity **186 s** later |

**Pass criteria:**
- **"Time until the second copy serves": 414–415 s** (6.9 min), cooldown or not. That's about 50 s to detect, about 2 min for the instance, and about 3.6 min for the copy (the 145 s weights download is in that).
- **"Scale-in time":** 15.7 min to 1 copy, then 12.5 min more until the instance is released.
- **"No unplanned instance": none.**
  - With MaxCapacity 1 (P0), no second copy or instance appeared, even with the scale-out alarm in ALARM and room for 3 instances.
  - With max 3, desired never passed 2, and instances never passed 2.
- **"The guard policy prevents early scale-in": yes.** Concurrency alone wanted 1 copy from 934 s, but the guard held 2 copies until it was deleted. Without it, the scale-in followed within about 3 min.

**ML review finding 11 is answered.**
- **The metric:** `ConcurrentRequestsPerCopy` counts serving copies. It stayed at 3.0 for the whole 6-minute launch, though desired was 2.
- **No overshoot anyway:** Application Auto Scaling kept the one scaling activity `InProgress` until the new copy was InService (49 s → 417 s) and added nothing in the meantime. So the 60 s cooldown caused no overshoot, and the 360 s cooldown changed nothing.

**What it changes:**
- **`auto` passes the M1b gate (question 2).**
- **Keep ScaleOutCooldown 60 s.** There's no need to default it to the add-a-copy time.
- **Target tracking adds a copy about 50 s after concurrency passes the target,** and the copy serves about 6 min later on c6i with today's layout. The burst rule from ML review finding 7 stands: size `min` to the burst.
- **Add the `InvocationsPerCopy` guard to `auto`.**
  - **Target (opinion):** at least twice a copy's measured invocations per minute, so the guard never scales out by itself; it only blocks a scale-in.
  - **When to create it:** together with the concurrency policy. A new guard's own scale-in alarm sat in ALARM for its first 4 min (its first partial minute was below 540).
- **Plan's spend guard:** pinning MaxCapacity holds even with `MaxInstanceCount` above it.
- **Scale-in takes about 16 min to drop a copy and about 28 min to drop its instance.** Consent's "worst case" figures should use these.

## PS9: scheduled warm windows

**Setup.** On PS8's InService IC, after deleting its policies:
1. min 0, max 1, then drain to 0 copies;
2. a scheduled action `at(T)` with min 1, max 1, three minutes ahead;
3. a second one at T + 4 min with min 0, max 1.

**Results:**
- **The min-1 action** applied 1.0 s after T. Application Auto Scaling then set desired copies to 1 (activity cause: "minimum capacity was set to 1"), and the first 200 came **224 s** after T, which is a warm explicit wake.
- **The min-0 action** applied 20 s after its time.
- **Pass criterion "Both actions apply": yes.** M0 (f)'s failed attempt was on a Creating IC.
- **Tags:** Application Auto Scaling tags only scalable targets, and that target was tagged. Scheduled actions and policies can't carry tags.

**What it changes:** the `scheduled` preset (design 2.1) is feasible on SageMaker ICs. Start the window about 4 min before the hour with today's layout, or about 1 min with path (d) (opinion).

## Questions this settles

- **Design question 2 (`auto` in M1b): PS8 passed.**
- **Question 3 (explicit wake):** the measurements support it. Without the layout change, though, the proxy saves about 3.4 min on CPU (437 → 234 s), not "6 min → 41 s".
- **Question 7 (instance pools):** three g6.xlarge capacity failures in about 2 h are evidence for a GPU fallback. The ICE message itself recommends `InstancePools`.
- **Question 9 (the GLiNER2 hero's fixes):**
  - threads = 2;
  - no offload;
  - batching only for `throughput`;
  - the one-prefix layout. That's a render change, so it belongs to the same M1b work.
- **ML review finding 11:** no overshoot; the metric counts serving copies.
- **ML review finding 13:** the run-to-run noise is measured; the 5% rule holds at concurrency 2 or more.
- **Still open:**
  - all of PS2 and the GPU parts of PS1 and PS3 (no capacity);
  - whether the 10 s alarm needs enhanced metrics;
  - bf16 + AMX (c7i quota 0).

## Notes on the runs

- **Harness bug (fixed):** `stage_weights` uploaded only the manifest.
  - **Cause:** it filtered out paths containing `.cache`, and the HF cache lives under `~/.cache`.
  - **Effect:** the first CPU runs never loaded GLiNER2 (`ps1-attempt1/2.json`, `ps4-attempt1.json`, `ps8-attempt1.json`).
  - **Fix:** the filter now looks only below the snapshot root, and staging refuses an empty or weightless manifest. `first_ok` now stops at a "load-failed" answer instead of polling for 15 min.
- **PS8's second attempt** failed at a re-registration: Application Auto Scaling refuses `Tags` on an existing target. Its P0 matched the final run.
- **The stale-alarm problem** cost one CPU run (`ps1-attempt4.json`). It's described in PS1.
- **Overlap:** another session started P6 spikes in the same account at about 18:07 UTC. The stack lock kept the sessions apart, and nothing of theirs was touched.

## Cost and cleanup

**How the cost is counted:** the upper bound bills at least one instance from `CreateEndpoint` until the endpoint is gone, at the design's rates (c6i.xlarge $0.204/h, g6.xlarge $1.1267/h). It's sampled every 20 s by a per-run ledger.
- **Checked against CloudTrail:** every endpoint's `CreateEndpoint` and `DeleteEndpoint` times match the ledger within 17 s, except one. A race in the ledger closed PS4's `v3` entry 0.7 s after creation, so its 19.7 minutes weren't counted. The race is fixed, and the entry was corrected from CloudTrail; the table includes it.

| Spike | Endpoint-minutes | Upper bound |
|---|---|---|
| PS1 CPU (a)/(b) and PS3, including two failed attempts | 138 | $0.47 |
| PS1 (c) | 64 | $0.22 |
| PS1 (d) | 42 | $0.14 |
| PS1 (e) | 30 | $0.10 |
| PS1 GPU, PS2, PS3 GPU (3 capacity waits, no instance) | 115 | $2.16 |
| PS4 (12 variants and the noise sweeps) | 281 | $0.95 |
| PS4b | 32 | $0.11 |
| PS8 and PS9 | 148 | $0.80 |
| **Total** | **850** | **$4.96** |

**Cleanup:**
- `python -m tests.reaper.reap --run <run> --prefix weights/test-<run>/` finds nothing for any of the 16 runs.
- A read-only sweep found no `gpubox-perf-*` endpoint, IC, endpoint config, model, scalable target, scheduled action, alarm, log group or lineage entity, no `test-perf-*` tag, and nothing under `spike/perf-*` or `weights/test-perf-*`.
- The `gpubox` stack is kept (UPDATE_COMPLETE, 0.7-draft).


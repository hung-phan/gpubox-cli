# M1b spikes (results, 2026-10-16)

Decision evidence for M1b tasks, one section per spike. Real runs in the SageMaker test account (`<test-account>`,
us-east-1).

## Spike K: updating a serving one-copy IC (Task 17A, open questions 1 and 2)

**Test:** `tests/spike/test_k_rolling_update.py`. **Record:** `docs/spikes/m1b/rolling.json` (run `m1bk-b469ef`,
passed in 36:38). Every number below cites a field of that record. Times are seconds after the update call
(`phases.<phase>.t_call`) unless stated.

**Setup.** One ml.c6i.xlarge endpoint with `ManagedInstanceScaling` Min 0, Max 2, `IDLE_RELEASE`. One IC with one
copy reserving `render.CPU_IC` (2 cores, 4096 MB, so a second copy needs a second instance, M0 (i)). The pinned TEI CPU
image (`sha256:0c2a795d…`) serves `BAAI/bge-small-en-v1.5` from the `weights/` cache. There are three Models on the
same image and weights:
- v1 uses TEI's default pooling.
- v2 sets `POOLING=mean`, so its vectors differ and every answer shows which version served it (`fingerprints`).
- bad sets `HF_MODEL_ID=/opt/ml/model/does-not-exist`. TEI exits at once and restarts (M0 (f)).

One thread called InvokeEndpoint (SigV4) once a second, with no retries, from the IC's InService to the end. A second
thread described the IC and the endpoint every 5 s (`states`, `documents`). Phases ran in order: A (rolling policy),
B (no `DeploymentConfig`), C (the bad Model). After B the test waited for the idle instance to go, so C started on one
instance.

### Q1: does SageMaker accept the rolling policy on a one-copy IC?
**No.** The call (`phases.A_rolling`) sent `MaximumBatchSize {COPY_COUNT, 1}`, `WaitIntervalInSeconds 120`,
`MaximumExecutionTimeoutInSeconds 1920` (the design's TEI value) and `RollbackMaximumBatchSize {COPY_COUNT, 1}`.
SageMaker refused it in 0.74 s with HTTP 400 `ValidationException`:

> Maximum batch size should be greater than or equal to 5% and less than or equal to 50% of the desired copy count 1,
> when using RollingUpdatePolicy in DeploymentConfig.

The next update (B), sent right after the refusal, was accepted.

**With no `DeploymentConfig`** (`phases.B_default`, v1 to v2), SageMaker accepted the call and ran a blue/green
update through the surge instance:

| step | s after the call |
|---|---|
| IC `Updating` | 1.7 |
| endpoint `Updating`, `DesiredInstanceCount` 2 | 18.1 |
| `CurrentInstanceCount` 2 | 115.3 |
| endpoint `InService` again (the IC still `Updating`) | 131.5 |
| new copy's first log event (`log_streams`, CloudWatch time) | 215.8 |
| last v1 answer, then first v2 answer | 231.2, then 232.2 |
| IC `InService`, `Specification.ModelName` v2 | 476.7 |
| endpoint `Updating`, `DesiredInstanceCount` 1 (idle release) | 1071.7 |
| `CurrentInstanceCount` 1 | 1077.2 |

- `CurrentCopyCount` and `DesiredCopyCount` stayed 1 the whole time. `PlacementStatus` counts copies per instance
  type, not per instance, so it always showed one entry with one copy (`states`).
- Describe kept the **old** Specification (v1) until 476.7 s, although v2 had answered every call from 232.2 s on.
- The finished IC has no `LastDeploymentConfig` (`final_ic`).

### Q2: does the endpoint keep serving through the update?
**Yes.** The window ran from the call to the old instance's release, 1077.2 s (`phases.B_default.traffic`):
- 1077 calls, 1077 answered 200, 0 non-2xx, 0 client errors.
- The longest time without a 200 was 1.0 s, and every 30 s window had at least 30 200s.
- Latency was p50 0.089 s, p99 0.117 s, max 0.348 s.
- v1 gave 232 answers and v2 gave 845. **They never overlapped.** Traffic moved in one step, between two consecutive
  1 s calls (231.2 s and then 232.2 s), about 16 s after the new copy's first log line. That is presumably when
  its `/ping` passed (not observed directly); TEI is ready when it is healthy.

**A second instance launched:** it was asked for at 18.1 s and serving at 115.3 s.

**When the old copy went:** it stopped taking calls at 231.2 s. SageMaker reported the update done at 476.7 s, 245 s
later. The test can't see copies one by one, so whether the old copy stayed as a standby for those 245 s is not
known. Its instance was released at 1077.2 s, 600.5 s after the IC went `InService` (M0 (b) measured 761 s).

### Q3: a new Specification that can't start
`phases.C_bad`: the update ran from v2 to bad with no `DeploymentConfig`, since A was refused. The bad
Specification's two startup timeouts were 300 s.
- **The old copy served the whole time.** From the call to 30 s after the end (630.5 s) there were 631 calls, 631
  200s, all from v2 (the old version), with 0 errors and no gap longer than 1.0 s (`phases.C_bad.traffic`).
- **The bad copy's log** (`bad_copy_lines`) shows `Error: Could not download model artifacts` (a 404 for
  `/opt/ml/model/does-not-exist` on the Hub) at 11:33:16, and again at 11:33:17 after a restart.
- **Steps:**
  - 4.8 s: IC `Updating`.
  - 69.8 s: endpoint `InService`. B's release had left the endpoint `Updating` until then.
  - 91.6 s: `DesiredInstanceCount` 2.
  - 199.8 s: `CurrentInstanceCount` 2.
  - 300.9 s: the bad copy's first log event.
  - 600.0 s: IC `InService`, with `FailureReason` set.
- **Final state** (`final_ic`):
  - `InferenceComponentStatus` `InService`.
  - `Specification` is the old one in full: ModelName v2 and its 900 s `StartupParameters`, not the bad spec's 300 s.
  - `FailureReason` is "The model did not pass the ping health check. Please check CloudWatch logs for this Inference
    Component."
  - Copies are 1 of 1.
  - No IC `Failed` and no endpoint `RollingBack` or `UpdateRollbackFailed` were seen (`events.*_statuses_seen`).
- **How long:** 600 s in total. That is about 200 s to launch the instance, about 100 s until the container started,
  and then about 299 s, which is the bad spec's `ContainerStartupHealthCheckTimeoutInSeconds` (300 s). SageMaker
  waited out the whole timeout, although TEI exited within a second and kept restarting. This is an inference from the
  times; the run did not vary the timeout.
- The failed copy's instance was still up at the end (`state_at_end.inst` 2). Per B, it would have gone about 600 s
  later. The teardown came first.

### Q4: timings and cost
- Endpoint create to `InService`: 136.6 s (`endpoint_s`). IC create to `InService`: 46.2 s (`ic_s`). The first 200
  came 1.0 s after that.
- A: refused in 0.74 s.
- B: 232 s to the switch, 477 s to done, 1077 s to the release.
- C: 600 s to the rollback.
- Teardown: 215.1 s.
- Instance-minutes in each phase window (`phases.*.instance_minutes`):
  - B: 33.96, of which 16.01 were beyond one instance. That is the surge instance's cost per update: about $0.054.
  - C: 17.61, of which 7.10 were beyond one instance. That was cut short by the teardown; with the idle tail it would
    be about 17.
- Whole run (`cost`): 36.2 endpoint minutes and 60.84 instance-minutes observed (63.18 upper bound). That is
  **$0.207** at $0.204/h ($0.215 upper bound), within the $3 cap.

### What it means for the design (zdu-design.md)
- **Batch size: change.**
  - SageMaker checks `MaximumBatchSize` against the desired copy count at the time of the call. At one copy, any
    rolling policy is refused.
  - Send no `DeploymentConfig` when the live IC's `DesiredCopyCount` is 1. Read it from the Describe that `roll()`
    already makes, not from the plan, because scaling moves it.
  - Keep `roll_config` for 2 copies or more. By the error's rule, COPY_COUNT 1 is valid from 2 to 20 copies (50% down
    to 5%). This is not tested.
  - The refusal is a fast 400 that changes nothing. On that exact message, `roll()` can retry once without
    `DeploymentConfig`.
  - Open question 1's fallback is confirmed: SageMaker's default blue/green, with the same one surge instance.
- **The bake interval: change, at one copy.**
  - There is no bake and no time when both versions serve. All traffic moves at once, as soon as the new copy passes
    `/ping`.
  - The plan text "both serve for 2 min, then the old copy goes" is wrong at one copy. Write "the new version takes
    all calls once it is healthy".
  - TEI is fine. vLLM should be too: it listens only when ready (from the design's ml-review notes; not run here).
  - Ray: a Ray copy is healthy about 85 s before its app loads (R67), so after the switch the new copy gives
    still-starting answers, and the old copy can't cover them. Keep `copy-start-errors` in the plan, and say it
    applies to updates at one copy too.
  - `ROLL_BAKE_S = 120` matters only for 2 copies or more. The switch-to-done tail measured here is 245 s.
- **The fallback at one copy: keep.** It had zero downtime for TEI: 1077 of 1077 calls answered, with no gap over
  1 s. `MaxInstanceCount = max copies + 1` was enough.
  - Update the cost model. The surge instance billed **16.0 min** (about $0.054) on ml.c6i.xlarge, not the
    estimated 22 min (about $0.07). The release tail was 600 s, not 761 s. These are figures from one run.
  - A failed start costs more: the surge instance bills for the start, the full startup timeout and the release
    tail. With TEI's 900 s timeout that is about 1.7 + 15 + 10 ≈ 27 min (about $0.09), against 7.1 min observed in C
    before the teardown.
- **Rollback by a second update: keep it for gpubox's smoke failure, and know that SageMaker handles a failed start
  itself.**
  - On a failed start, SageMaker kept the old copy serving and restored the old Specification exactly. The IC ended
    `InService` with `FailureReason` set, and no second update was needed.
  - So `roll_outcome` should read the outcome as follows:
    - `done`: `InService` with the new ModelName.
    - `rolled-back`: `InService` with the old ModelName and a `FailureReason`.
    - Compare the ModelName (or the whole spec). `FailureReason` alone is not enough: it stays on an `InService` IC.
      Whether a later successful update clears it is not tested.
  - The wait bound must change. With no `DeploymentConfig` there is no `MaximumExecutionTimeoutInSeconds`, so
    "2 x MaximumExecutionTimeoutInSeconds" doesn't apply at one copy. Bound the wait by the instance launch plus
    `ic_deadline`, with a margin. For TEI that means expecting the rollback about 20 min after the call.
  - StartWatch's first fatal line comes about 5 min before SageMaker's verdict here. Use it for progress only, as the
    design says.
  - gpubox's own rollback after a failed smoke is another default blue/green update. B shows such an update keeps
    serving, at about 16 min of the surge instance.
- **Status and plan reads during an update.** Describe shows the old Specification until the update ends, though the
  new copy may already take every call. `status.py` should report `updating`, and must not take `ic_spec` during
  `Updating` as the version that serves.
- **Back-to-back updates.** The endpoint is `Updating` during each scale-out and each idle release. C started while
  B's release still held the endpoint `Updating`: its second instance was asked for at 91.6 s, after the endpoint was
  `InService` again at 69.8 s, against 18.1 s in B. No call failed.

### Cleanup
`sm.teardown` in `finally` left nothing (`leftovers: []`, teardown 215.1 s). The sweep afterwards,
`python -m tests.reaper.reap --verify`, reported "verify: no test-* resources left" (found [], left []). The stack and
its caches were untouched.

### Deviations from the brief
- A was refused, so Q2's "during that update" is answered by B: the same v1-to-v2 change with no `DeploymentConfig`.
  C also ran with no `DeploymentConfig` (the test's rule once A is refused). So Q3 measured SageMaker's default
  rollback, not a rolling rollback, and `RollbackMaximumBatchSize` was never in play.
- The bad Specification's two startup timeouts were 300 s, not gpubox's 900 s for TEI, to keep the run short.
- The run ID is `m1bk-<hex>`, not `sm.new_run`'s `m0<item>-<hex>`. The tags and the `gpubox-<run>` names are the
  harness's, and the reaper found the resources by them.
- **Record quirks** (fixed in the test after the run, so a rerun won't have them):
  - `baseline` counted from the IC's create call, 47 s before the first call. So its `window_s`,
    `versions.v1.first_s`, `longest_without_200_s` (47.2) and `fewest_200_in_30s` (0) count time before any call. Its
    61 calls and 61 200s are right.
  - The 8 `watch_errors` are the watch thread's describes after the teardown deleted the IC and the endpoint. Their
    ARN placeholder reads `<arn><account-id>:…`. Neither holds an account ID.
- No rerun.

## Spike K2: the data cache breaks a one-copy Ray update

**Test:** `tests/spike/test_k2_ray_update.py`. **Records:** `docs/spikes/m1b/k2-on.json` (run `m1bk2-48e8d4`) and
`docs/spikes/m1b/k2-off.json` (run `m1bk2-b57f91`), both passed on 2026-10-18. Times are seconds after the update
call (`update.t_call`) unless stated.

**Why.** In Task 20's T2 reruns and in the network-open A/B, the rolling T2's old Ray copy went silent within seconds
of IC Updating, before any surge instance existed. Network isolation was ruled out. K2 tests the IC's
`DataCacheConfig`.

**Setup.** gpubox's own render of a fresh v 3 blank Ray CPU app on ml.c6i.xlarge: the Model, the endpoint config
(MaxInstanceCount 2: one copy plus the surge instance), the endpoint and a one-copy IC (`render.CPU_IC`), with the
rolling T2's load and predict, which answer `[env] VERSION`. There was no scalable target and no hold. The update was
`render.roll_request` to the VERSION=2 Model, with no `DeploymentConfig`. The two arms differed only by the IC's
`DataCacheConfig`: `{"EnableCaching": true}` (on, gpubox's render until now) or none (off). One caller sent a
SigV4 InvokeEndpoint once a second, never retried.

| | cache on | cache off |
|---|---|---|
| Calls in the update window, failed (`update.traffic`) | 680, **165 failed** (164 `InternalFailure` 500s, 1 read timeout) | 698, **0 failed** |
| v1's last answer | 17.6 s | 402.0 s |
| v2's first answer | 449.3 s | 403.0 s |
| Longest time without a 200 | 431.6 s | 1.0 s |
| Second instance up (`update.events.two_instances_s`) | 97.8 s | 108.8 s |
| IC `InService` again | 895.7 s | 638.1 s |
| The old copy's last log line (`last_lines`) | about 19 s: a passing `/ping`, then nothing | its pings go on to its end |
| Cost (`cost`) | 26.1 endpoint min, 42.87 instance-min upper, **$0.146** | 21.9 endpoint min, 35.4 instance-min upper, **$0.120** |

Endpoint create took 136.8 and 136.4 s, and the IC 198.5 and 198.3 s. The first 200 came 1.0 s after `InService` in
both arms.

**Result.** With the cache, SageMaker stops the old copy within about 18 s of the update call and the caller gets 500s
until the new copy serves, about 7 minutes later. Without it, the old copy serves until the new one takes over, with
no gap. The cache bought nothing measured on this path either: the six starts on a kept instance with it took about
205 s, and a cold first deploy's copy took 222 s.

**Ruling (controller, 2026-10-18; the human may reverse it):** gpubox sends `DataCacheConfig {"EnableCaching": false}` on
every IC, at create and at update (none with `AdditionalModelDataSources`). A live IC with the cache on reads as a changed
Specification, so its next deploy updates it away. Task
15's one-prefix layout, leases and prefix release stay. On ml.p4d.24xlarge SageMaker turned the cache on by default for
a vLLM IC that gpubox made without the block (the vLLM T2, 2026-10-18), so omitting it does not turn the cache off;
`EnableCaching: false` does.

**Cleanup.** `sm.teardown` in `finally` left nothing in either arm (`leftovers: []`, teardown 213.5 and 214.7 s).
Total cost about $0.27 (upper bound).

## Spike E: own code with vendored CUDA deps, isolated, on a GPU (Task 9)

**Test:** `tests/spike/m1b/test_e_ray_cuda_vendored.py`. **Record:** `docs/spikes/m1b/e.json` (run `ds-e-3d22ab`,
passed in 52:24). Every number below cites a field of that record.

**Question.** Does a CUDA deps tree (a diffusion library and its non-torch deps), vendored against the Ray CUDA image's
freeze, serve on a GPU with the gpu-3-1 AMI under network isolation, with no pip at start? The answer decides whether
the text-to-image and image-to-image refusals may point at own code on a GPU (Task 9 Step 7).

**Setup.** Everything that gpubox has code for was built with that code:
- The app is gpubox's blank skeleton on the contract runtime (`render_app`), with load and predict written for SD 1.5
  (`tests/spike/m1b/apps/sd15_runtime/`). Its bundle and `contract.json` came from `target.ray_bundle(blank_selection(cfg), …)`:
  58,725 bytes, 42 files (`bundle`).
- The weights are `stable-diffusion-v1-5/stable-diffusion-v1-5` at `451f4fe…`, selected with M0 E's model_files globs
  through `detect(..., patterns=)` and `weights.select(..., patterns=)`. That is 15 files, 2,742,217,630 bytes,
  against 23,629,916,149 for the default selection (`weights`). `ship.weights.stage` staged them in 46.1 s under the
  model_files prefix `…-files-001b57959b723ff9/` of the kept `weights/` cache. This was model_files' first real-AWS
  use.
- The deps were vendored by `vendor.vendor` from `diffusers==0.41.0` and `accelerate==1.15.0` (`GPU_DEPS`, the T1's
  pins) against `images.engine("ray-cuda")`. It shipped accelerate, diffusers, importlib-metadata 9.0.1 and zipp
  4.1.1: 5,336,518 bytes, 1,175 files. The image provides 48 pins, torch 2.10.0 among them (`deps`).
- The env was what render writes for an isolated Ray GPU copy: GPUBOX_GPUS 1, GPUBOX_CPUS 1, PYTHONPATH at the deps
  mount, HF_HUB_OFFLINE 1 and RAY_ENV (`env`).
- The IC reserved `render.default_ic("ml.g6.xlarge")`: 1 core, 512 MB and 1 GPU, with startup timeouts of 900 s
  (`ic_request`).
- The Model (EnableNetworkIsolation), the endpoint configs (InferenceAmiVersion) and the IC were made as the draft 0.7
  spike stack's operator through the ds helpers. The spike stack was created for the run (63.0 s) and deleted after
  it.

**Results.**
- **Instances** (`attempts`):
  - ml.g6.xlarge first. Its live quota was free and the operator created it. After about 38 min it failed: "Unable to
    provision requested ML compute capacity due to InsufficientInstanceCapacity error". It was deleted in 15.4 s.
  - The one retry was on ml.g5.xlarge, as admin (ruling R7). It was InService in 136.6 s.
- **Serving:** IC create to `InService` took **216.0 s** (`ic_s`), against M0 E's 198.4 s (same model, image and AMI,
  on g6, pip at start, not isolated) and spike B's 225.6 s (CPU, another model). The first 200 came 2.4 s later, with
  a 488,640-byte PNG (`png_bytes`).
- **Checks, all true** (`checks`):
  - `pypi_lines` is `[]`;
  - DescribeEndpointConfig reads back `al2-ami-sagemaker-inference-gpu-3-1`;
  - DescribeModel's EnableNetworkIsolation is true;
  - diffusers and accelerate loaded from `/opt/ml/additional-model-data-sources/deps/`;
  - torch `2.10.0+cu128` loaded from the image, with CUDA available.
- **Import time:** the vendored imports took **10.29 s** in `load()` (`import_s`, from the app's own `deps-imported`
  log line).
- **Cost:** the upper bound is $0.94: `endpoint_billed_s` 2857.6 s at each type's rate (`cost_usd_upper_bound`). The
  g6 endpoint never got an instance, so what bills is the g5 time, about 9.5 min, which is about $0.22. That is under
  the $3 cap.

**What it means.** Own code with vendored deps serves on a GPU under isolation, with nothing installed at start. The
image refusals now point at own code on a GPU (`catalog.json`: `task = "custom"`, `instance_type = "ml.g6.xlarge"`,
the diffusion library in `requirements.txt`).

### Limits (Task 20's open questions)
- **The pass was on ml.g5.xlarge (A10G), because ml.g6.xlarge (L4) had no capacity.** So g6 itself is unverified for
  this path: vendored deps, isolation and the contract runtime. M0 E served the same model on g6 with the same image
  and AMI, but with pip at start, no isolation and no runtime.
- **Only pure-Python wheels were tested.** A compiled CUDA extension loaded from the deps channel against the image's
  torch (its rpath and ABI) wasn't tested: no such package had been resolved against the CUDA freeze, so no pin could
  be chosen from evidence. Spike B loaded a vendored `.so` (psutil's) on CPU only.

### Cleanup
`sm.teardown` in `finally` left nothing (`leftovers: []`, `stuck: []`). The spike stack was deleted and its roles were
verified gone. The sweep afterwards, `python -m tests.reaper.reap --verify`, reported "verify: no test-* resources
left" (found [], left []). The gpubox stack was untouched. The model_files weights prefix stays in the kept cache by
design.

### Deviations from the brief and record quirks
- g6 had no capacity, so the run used the g5 fallback, as the brief allows.
- The IC's startup timeouts were 900 s, not render's 1800 s, so that a hang would bill less. `ic_s` doesn't depend on
  them.
- The env also sets `GPUBOX_MODEL_ID` and `GPUBOX_REVISION`, as render does for a model app.
- The run used the ds spikes' `aws_stack` fixture, which never creates or updates the gpubox stack.
- **`pip_word_lines`** (renamed after the run from `pip_lines`, with a `note`): that filter matched any line holding
  "pip", so its 5 lines are diffusers' tqdm "Loading pipeline components" lines. `pypi_lines == []` is the real check.
  The test now records pip's own lines (`pip_log_lines`).
- No rerun.

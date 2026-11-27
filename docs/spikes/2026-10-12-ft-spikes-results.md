# Fine-tuning spikes S0–S3: results (2026-10-12)

These are real runs in the SageMaker test account (<test-account>, us-east-1), for the design in
[the fine-tuning options doc](../research/2026-10-12-finetuning-options.md) (section 5, rows S0–S3). The human approved
them on 2026-10-12 ("Run S0-S3 now; I'll file quota increases if needed"). Evidence for each spike is in
`docs/spikes/ft/*.json`, and a failed attempt is kept as `s1-attempt1.json`. Local smokes run before any AWS spend are in
`s3-local.json`. Every run tore down in `finally`, and the reaper confirmed nothing was left. The draft training IAM
lived in a separate `gpubox-ft-spike` stack, deleted and verified gone at the end of every session
(`spike-stack.json`). The shared `gpubox` stack was used as it was and never changed.

**Decision-relevant summary:** S0 to S3 all passed, for about **$0.14** in total (an upper bound: every job at its billable seconds, and every endpoint from create to delete). The design holds, with five changes:
1. **The training entrypoint:** gpubox must run `train.py` as the container's entrypoint, not through the DLC's toolkit. Under the default entrypoint, SIGTERM never reaches the script.
2. **Trial components:** every training job leaves a tagged Experiments trial component that outlives `DeleteTrainingJob`. `down` has to delete it.
3. **Output layout:** under `CompressionType=NONE` the outputs land at `<S3OutputPath>/<job>/output/model/`.
4. **Train/serve parity:** the training job has to replace the DLC's torch 2.14 with the serving image's torch 2.10.
5. **The serving template's `threshold`:** it's a post-filter on extraction at 0.5. It must go into the decode instead.

## S0: training quotas (read-only): passed
Checked 2026-10-12 06:21 UTC (`s0.json`). Applied values, with quota codes:

| Type | Training (on-demand) | Spot training | Warm pool |
|---|---|---|---|
| ml.c5.xlarge | 30 (L-E2BB44FE) | 20 (L-6FA0D387) | 0 (L-F978BE20) |
| ml.m5.xlarge | 30 (L-CCE2AFA6) | 20 (L-4CEE6BA6) | 0 (L-0BEF44E8) |
| ml.c6i.xlarge | 30 (L-D526E050) | 20 (L-6074B0D4) | 0 (L-75B2C685) |
| ml.g6.xlarge | 1 (L-56AE9D73) | **0** (L-A886A53A) | 1 (L-99881E10) |
| ml.g6.2xlarge | 1 (L-A1025C0C) | **0** (L-BC684567) | 1 (L-8F92321F) |
| ml.g6e.xlarge | 1 (L-1E3225F6) | 1 (L-1DE24427) | 1 (L-BEAEADC8) |

- **Account-wide:**
  - Instances across all training jobs: 30 (L-00C91CB5; AWS default 4). The spot twin: 20 (L-93958082; default 4).
  - Longest training run: 432,000 s (L-33A961FD).
  - Serverless customization jobs: **5** (L-92BDBBEF; AWS default 0).
- **Bedrock:**
  - Imported models: 3 (L-45B04988).
  - Concurrent import jobs: 1 (L-5F098EFA, not adjustable).
  - No-commit PT units: 0 across base models (L-FE44174A) and 0 across custom models (L-BE77399C).
- **What it means:**
  - CPU spot training (S1, S3) needed no quota request. Nothing for the human to file before S1–S3.
  - The account isn't a fresh one: it has c6i training quota (default 0) and serverless 5.
  - GPU **spot** is 0 for g6.xlarge and g6.2xlarge. So S4, S5 and S8 on spot need L-A886A53A or L-BC684567 raised. Their on-demand quotas are 1.

## S1: an isolated script-mode job, vendored deps from channels: passed
Four spot ml.m5.xlarge jobs per run, created by the draft operator role passing `gpubox-ft-spike-train` (`s1.json`; the first run is `s1-attempt1.json`, see below). The image was `pytorch:2.14.0-cpu-amzn2023-sagemaker`, resolved read-only to `sha256:6cc1023a3a99fe323224b04023d19c5013ececc6b442aea570e6ba5eeafaf6fd` (Python 3.12.14, torch 2.14.0+cpu, sagemaker-training 5.1.1, no transformers).

- **Script mode under isolation works.** The toolkit accepts a local `sagemaker_submit_directory=/opt/ml/input/data/code` (a `code` channel) and copies it. No `requirements.txt`, no S3 or PyPI access.
- **Vendored wheels:**
  - `pip download --only-binary=:all:` for cp312 manylinux on this host, uploaded as a `deps` channel.
  - In the job, `pip install --no-index --find-links $SM_CHANNEL_DEPS` took 1.4 s, and the binary wheels (xxhash 3.6.0, orjson 3.11.4) imported.
  - Nothing needed a source build. S3's 238 MB set (48 wheels, torch 2.10.0+cpu included) had no sdist either.
- **No credentials, no network, inside the container:**
  - No `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`, and boto3 finds no credentials.
  - `PutObject` fails with `NoCredentialsError`, and the probe object never appeared in S3.
  - IMDS is unreachable. DNS fails for pypi.org and S3, TCP to 1.1.1.1 fails, and pip can't reach PyPI.
  - The env has `TRAINING_JOB_ARN`, `SAGEMAKER_*` and `SM_*`, and no secrets.
- **Output layout under `CompressionType=NONE`:**
  - `/opt/ml/model/<f>` lands at `<S3OutputPath>/<job>/output/model/<f>`.
  - `/opt/ml/output/data/<f>` lands at `<S3OutputPath>/<job>/output/output/<f>`.
  - `ModelArtifacts.S3ModelArtifacts` is that `.../output/model` *prefix*, not a tarball.
- **Time and money:**
  - Starting (instance provisioning) took 40 s to 4 min and isn't billed.
  - `TrainingTimeInSeconds` runs from the start of Downloading (the 1.1 GB image pull, about 50 s) to the end of Uploading.
  - Spot **billable time was 25–27% of training time** (for example 239 s of training, 61 s billable). Wall time from create to end was 2.4–6.7 min for a script of about 3 min. Each job cost under half a cent.
- **Checkpoint sync, with and without `s3:DeleteObject`:**
  - It syncs `/opt/ml/checkpoints` while the job runs.
  - **Without** DeleteObject, a local delete is silently *not* propagated: `ckpt-1` stayed in S3, and the job still Completed with no error.
  - **With** DeleteObject on `runs/test-ft-*/checkpoints/*`, the delete propagated.
- **SIGTERM (`StopTrainingJob`), the important finding:**
  - Under the DLC's **default entrypoint** (`bash start_with_right_hostname.sh` → toolkit `train` → script), the script **never receives SIGTERM**. The toolkit has no forwarding. The job ended 15–19 s after the stop with nothing saved.
  - With **`ContainerEntrypoint: ["python", "/opt/ml/input/data/code/<script>"]`**, the script (pid 7 under SageMaker's init) got SIGTERM, its handler wrote `sigterm.json`, and that file was uploaded. The job ended Stopped 16–34 s after the stop.
  - The same thing showed locally in Docker, with `pid 1`.
- **Metrics:** `MetricDefinitions` regexes on plain stdout lines (`step=.. loss=..`, `val_f1=..`) appear in `FinalMetricDataList`.
- **What a job leaves behind:**
  - A log stream `<job>/algo-1-<epoch>` in the shared `/aws/sagemaker/TrainingJobs` group. The draft operator's `logs:DeleteLogStream` on `log-stream:gpubox-*` deleted every stream.
  - **One Experiments trial component, `<job>-aws-training-job`**, carrying the job's `gpubox:*` tags, in no trial. **It survives `DeleteTrainingJob`.**
  - No lineage associations: `ListAssociations` on a training-job ARN is a ValidationException.
  - No warm pool (`KeepAlive 0`, `WarmPoolStatus` absent).
- **`DeleteTrainingJob`:**
  - It worked as the operator on every terminal job, and Describe said "not found" 0.5–0.7 s later.
  - But the operator's Describe of a just-deleted job sometimes returns **AccessDenied** instead: the `aws:ResourceTag` condition can't evaluate a deleted resource. A verify must use `ListTrainingJobs` (allowed on `*`) or treat that AccessDenied as gone.
- **Trust:** an `aws:SourceArn` `ArnLike arn:aws:sagemaker:*:<acct>:training-job/gpubox-*` condition, plus `aws:SourceAccount`, works for training jobs. Every job assumed the role. This answers the open item.
- **Attempt 1:** it passed, but its "leftovers []" was wrong. The reaper didn't yet know trial components, and all four were still there. The reaper was extended, they were reaped and verified gone, and S1 was re-run on the final code.

## S2: do the IAM bounds bite?: passed
As the draft operator: one good request (S1's shape, `noop` script, MaxRuntime **exactly at the 3600 s cap**) completed: 137 s wall, 78 s training, 21 s billable. Then 15 bad requests, each differing from the good one in one field (`s2.json`):

| Bad request | Result | Denied action |
|---|---|---|
| MaxRuntime 3601 (cap + 1) | AccessDenied | CreateTrainingJob |
| `EnableNetworkIsolation=false` | AccessDenied | CreateTrainingJob |
| ml.c5.2xlarge (off the list) | AccessDenied | CreateTrainingJob |
| no `gpubox:app` tag (other tags kept) | AccessDenied | AddTags |
| no tags at all | AccessDenied | CreateTrainingJob |
| `gpubox:app` = "" | AccessDenied | AddTags |
| KeepAlive 600 (on-demand) | AccessDenied | CreateTrainingJob |
| KeepAlive absent (on-demand) | AccessDenied | CreateTrainingJob |
| `RemoteDebugConfig.EnableRemoteDebug=true` | AccessDenied | CreateTrainingJob |
| `ServerlessJobConfig`, no instance type | AccessDenied | CreateTrainingJob |
| `InstancePreferences` [m5.xlarge, c5.2xlarge] | AccessDenied | CreateTrainingJob |
| PassRole `gpubox-runtime` | AccessDenied | iam:PassRole |
| PassRole the admin role | AccessDenied | iam:PassRole |
| name outside `gpubox-*` | AccessDenied | AddTags |
| `InstancePreferences` [m5.xlarge, c5.xlarge] (both listed) | **allowed** (informational) | — |

- **No denied request created anything:** Describe said "not found" for each.
- **The one allowed request:** the all-listed preference list started a real job, which was stopped at once and reaped.
- **Instance preference lists:** `sagemaker:InstanceTypes` carries every type in the list. `ForAllValues` refuses any off-list type and admits an all-listed list. Preference lists can't be combined with spot.
- **`aws:RequestTag` on CreateTrainingJob works**, unlike `CreateInferenceComponent` in M0 (h). The good request passed with the condition, and a request with no tags was refused by it.
  - With other tags but no `gpubox:app`, SageMaker reported the AddTags authorization instead. It's refused either way.
- **KeepAlive:** an absent `KeepAlivePeriodInSeconds` fails `NumericEquals sagemaker:KeepAlivePeriod 0` (there's no key). gpubox must keep sending 0 explicitly, as designed.
- **`NumericLessThanEquals` is inclusive:** 3600 passes, 3601 doesn't.
- **Other operator calls:**
  - `UpdateTrainingJob` (not granted): AccessDenied.
  - Describe on another team's job: AccessDenied.
  - `ListTrainingJobs`: allowed.
  - Delete of its own job: allowed.
- **Still unbounded, as the design said:** spot, the image and instance count have no condition keys.

## S3: GLiNER2 LoRA end to end: passed (a plumbing check)
The final run is in `s3.json`; the earlier attempts are `s3-attempt1.json` and `s3-attempt2.json` (see the last bullet). The recipe was written after an `/ml-review` pass. Its 12 findings are in the spike report, and the ones that change the design are below.

- **Recipe:**
  - Base and libraries: `fastino/gliner2-base-v1@f9634218…`, gliner2 2.1.0, peft 0.21.2, transformers 5.19.0, and torch 2.10.0 (+cpu in training, the Ray image's +cu128 in serving).
  - LoRA r=4, alpha=8 on all five module groups: 820,308 trainable of 209.3M parameters (0.39%).
  - `task_lr` 5e-4. Under LoRA, GLiNER2 trains every LoRA parameter at `task_lr`, and `encoder_lr` is unused.
  - Batch 8. 10 epochs with early stopping on val micro-F1 (patience 3), and the best epoch reloaded from disk.
  - Spot ml.c5.xlarge, network-isolated, with the script as the entrypoint (S1). The image's torch 2.14 was replaced by the vendored 2.10.0+cpu.
- **Data (synthetic; host-side split; `provenance: synthetic`):**
  - 812 rows from 58 templates. 50 exact duplicates were dropped, and 13 near-duplicate pairs were found, none across templates. That leaves 762 rows in 58 groups.
  - The group split gives train 544 rows (40 templates), val 105 (9) and test 113 (9).
  - Train shares **nothing** with val or test: 0 texts, 0 doc_ids, 0 groups, 0 mention strings.
  - Test has 29 negatives and 42 / 70 / 14 mentions of ticket_id / sku / tracking_number.
- **Vendored training deps:** 47 cp312 wheels, 248 MB, no sdist. The in-job install (`pip --no-index`, torch 2.14 swapped for 2.10, torchvision and torchaudio removed) took **23–27 s**.
- **Smoke first:**
  - 32 rows, 1 epoch, every phase on slices: **1.87 s per step of 8** on ml.c5.xlarge, 216 s wall, 61 s billable.
  - The full-run estimate was 1,995 s. MaxRuntime was set to 2,993 s (1.5×), a worst case of $0.17.
  - Local Docker gave 6.4 s per step (CPU-quota throttling on a 32-core host), so timing has to come from the real instance.
- **The full job:**
  - Early stopping after epoch 5; val micro-F1 per epoch 0.876, **1.0**, 1.0, 1.0, 0.953, so the best is epoch 2.
  - 340 steps at 1.54 s, 10.5 s of eval per epoch.
  - Phases: install 23 s, baseline 95 s, training 581 s, threshold selection 35 s, test 23 s.
  - **`TrainingTimeInSeconds` 838, billable 273 (33%), 16.7 min from create to end, $0.016.**
  - Logs: 68 plain `step=` lines, 5 `val_micro_f1=` lines, 0 progress-bar lines, and the metrics in `FinalMetricDataList`.
  - The durable best-adapter copy synced to `checkpoints/best-adapter/`.
- **Test, scored once with what val picked:**
  - The base's best zero-shot setup was labels *with descriptions*: val 0.844 at threshold 0.3, against 0.673 with raw labels.
  - The tuned model's threshold was 0.5 (val 1.0 at every threshold).
  - Strict micro-F1 on test: **base 0.906 (P 0.898, R 0.913), tuned 0.992 (P 0.992, R 0.992)**.
  - Base-types slice (person, company and location, never trained; 84 rows): base 0.893, tuned 0.930, so no regression.
  - Paired bootstrap over the 9 test documents: Δ 95% CI [+0.009, +0.180].
- **The gate said `insufficient-evidence`, as it should:**
  - The size floor failed: 9 independent documents (templates) < 50, and tracking_number has 14 < 30 mentions.
  - The bootstrap lower bound, the base-types check and the precision floor passed.
  - `evidence_of_skill: false` (synthetic). The spike deployed anyway, as a plumbing check.
- **Reproducible:** two separate full runs produced a bit-identical adapter (sha256 `da2b40a8…`) and identical eval numbers.
- **Promote and deploy:**
  - The adapter (PEFT format, 3.31 MB) plus `gpubox-run.json`, `eval.json` and `golden.jsonl` were copied to `weights/gpubox-run--<id>/<adapter sha>/`, manifest last.
  - Deployed on ml.c6i.xlarge, one IC (2 cores + 5120 MB), with **two `AdditionalModelDataSources` channels** (`weights` = the base, `adapter` = the promoted prefix). Both mounted.
  - The bundle was 1.7 MB, with 4 cp313 wheels. `pip --no-index` installed exactly accelerate 1.15.0, gliner2 2.1.0, peft 0.21.2 and psutil 7.2.2.
  - Endpoint InService in 121 s, IC in 214 s. Both handles were loaded at InService, and no 503 was seen.
  - The serving versions equal the training lock except Python (3.13 vs 3.12) and the torch build (+cu128 vs +cpu).
- **Golden replay through the IC:** 20 rows × 2 models = 40 requests. Same spans, **max |Δscore| 1.2e-7** (tolerance 1e-3), 0 mismatches, 0 borderline. It took 30 s.
- **Base-sha guard (checked locally):** an adapter whose `gpubox-run.json` names another base gives `load-failed` with the reason.
- **Memory:** two fp32 handles plus Ray use 3.2 GiB (locally, in a 4 GiB container).
- **Teardown:** the reaper took 243 s for the IC, endpoint, config, model, log groups, lineage, training jobs, trial components, log streams and the run's prefixes. Leftovers `[]`. The endpoint cost at most $0.035.
- **Attempts:**
  - Attempt 1 passed, but its serve bundle was 3.0 GB. `pip download` without `--no-deps` pulled the four packages' whole tree, torch 2.7.1 and CUDA included. pip still kept the image's torch 2.10.0, and the replay passed. Fixed with `--no-deps`.
  - Attempt 2 failed before training: "S3 key ... `weights/fastino--gliner2-base-v1/<sha>/` matched no files". A parallel session emptied the shared `weights/` cache, in fact the whole bucket, between staging and the job's download. The final run stages its own base under `weights/test-ft-<run>/` and deletes it at teardown.

## What this changes in the design
1. **Run `train.py` as the container entrypoint** (section 4.4): `AlgorithmSpecification.ContainerEntrypoint = ["python", "/opt/ml/input/data/code/train.py"]`, with the script reading `/opt/ml/input/config/*.json` itself.
   - The toolkit's script mode works under isolation, but it drops SIGTERM.
   - Without the entrypoint, ML review finding 9's handler and `gpubox stop` save nothing.
2. **Trial components** (sections 4.9 and 4.10): SageMaker makes `<job>-aws-training-job` for every job, with the job's tags, and it **outlives `DeleteTrainingJob`**.
   - `down` must delete it. The operator needs `sagemaker:DeleteTrialComponent` (and Describe) on `experiment-trial-component/gpubox-*`, under `aws:ResourceTag/gpubox:app`.
   - Verify a deleted job with `ListTrainingJobs`. Describe can return AccessDenied under the tag condition.
   - The reaper does both now.
3. **Outputs** (section 4.6): files land at `<S3OutputPath>/<job-name>/output/model/`, and `output/data` at `.../output/output/`. Read `S3ModelArtifacts`; it's a prefix.
4. **The training role** (section 4.9):
   - Adopt the `aws:SourceArn` (`training-job/gpubox-*`) and `aws:SourceAccount` trust; it works.
   - Leave out checkpoint `s3:DeleteObject`. Sync just skips deletes, nothing fails, and gliner2-lora never rotates checkpoints there. `finalize` deletes them as the operator.
5. **The operator draft bites as written** (section 4.9; S2's table):
   - Keep sending `KeepAlivePeriodInSeconds=0`, because an absent value is refused.
   - `aws:RequestTag` works for CreateTrainingJob, so no name-scoping fallback is needed.
   - Preference lists are covered by `sagemaker:InstanceTypes`.
6. **Train/serve parity is a lock problem** (sections 4.3 and 4.4):
   - The training lock pins the serving image's versions. On the PyTorch 2.14 DLC that means vendoring torch 2.10.0+cpu (180 of the 248 MB) and removing torchvision and torchaudio. The install takes 23–27 s.
   - Python (3.12 vs 3.13) and the torch builds differ, and the golden replay shows that doesn't matter on CPU fp32 (1.2e-7).
   - The serve layer vendors only what the image lacks: 4 wheels, 1.7 MB, `--no-deps`.
7. **The M1a hero template** (`src/gpubox/templates/apps/gliner2/deployment.py`): its `threshold` is a post-filter on extraction at 0.5, so any threshold below 0.5 does nothing.
   - Pass it into `extract_entities`.
   - Serve the label list (in order) and its descriptions from `gpubox-run.json`. The order is part of GLiNER2's schema prompt.
   - Not changed in this spike.
8. **Measured cost and time** (sections 4.5 and 4.11; ml.c5.xlarge spot, LoRA on every module group):
   - 1.5–1.9 s per step of 8. 544 rows ran 5 epochs before early stopping.
   - The job took 16.7 min wall, 273 s billable, **$0.016**.
   - Spot billable time was 25–36% of `TrainingTimeInSeconds`. That figure includes the image pull (about 50 s for the 1.1 GB CPU image) and the upload; Starting isn't in it.
   - The receipt formula holds.
9. **The shared-object rule for `weights/`** (spec): a prefix that no `gpubox-*` Model references counts as unreferenced, but a *training job* reading it is a reference too.
   - S3 attempt 2 lost its base to another session's cleanup.
   - Until gpubox has a cross-session lease, `train run` should stage or verify the base right before `CreateTrainingJob`, and keep the job's inputs referenced until it ends.
10. **IC sizing for base vs tuned** (section 4.7): two fp32 handles plus Ray use 3.2 GiB, so reserve at least 5 GiB on ml.c6i.xlarge. Both handles load before the IC is InService (214 s).
11. **The gate** (section 4.0): it ran end to end. Its size floor correctly refused a 9-template synthetic test set. The independent unit is the template (doc_id group), not the row.

## Which section 7 questions this settles
- **Q15 (spikes and quotas):** S0–S3 ran, and none needed a quota request. For GPU *spot* training later, file L-A886A53A (ml.g6.xlarge) or L-BC684567 (ml.g6.2xlarge); their on-demand quota is already 1.
- **Q1 (recommendation):** GLiNER2 LoRA on CPU spot ran end to end, through deploy and golden replay, for about $0.05 per run, reproducibly. This supports "yes".
- **Q7 [H-7] (a third role, `gpubox-train`):** it works as drafted. It writes `runs/*` only, and the container gets no credentials under isolation. Recommended without checkpoint DeleteObject.
- **Q10 [H-10] (caps):** the instance allowlist and the runtime cap (inclusive) are enforced, and so are isolation, KeepAlive, remote debug, serverless and preference lists. The 6 h default is far above the measured 17 min.
- **Q11 [H-11] (promoted path):** `weights/gpubox-run--<id>/<sha>/` worked as the IC's second channel.
- **Q12 [H-12] (stop rights):** a stop saves only when `train.py` is the entrypoint (change 1). The job ends Stopped 15–35 s after the call.
- **Q13 [H-13] (teardown defaults):** log streams outlive the job and must be deleted; the drafted `DeleteLogStream` works. The trial component must go too (change 2).
- **Q18 (gate numbers):** the defaults worked. The size floor blocked the synthetic set, as intended.
- **Q5 [H-5] (serverless):** L-92BDBBEF is already 5 here, so S7 needs no quota request. Until serverless is adopted, the `Null sagemaker:InstanceTypes` check keeps serverless requests out.
- **Open items from section 5, settled:**
  - the `CompressionType=NONE` layout (S1);
  - checkpoint DeleteObject (S1);
  - `aws:SourceArn` trust for training jobs (S1);
  - how `sagemaker:InstanceTypes` evaluates preference lists (S2);
  - two data channels on one IC (S3).

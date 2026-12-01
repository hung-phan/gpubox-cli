# Benchmark spike (results, 2026-10-16)

Decision evidence for a future opt-in `gpubox recommend --benchmark` (the human: "Spike it, then add opt-in"). Real
runs in the SageMaker test account (`<test-account>`, us-east-1). Design: `.scratch/sdd/ir-spike-design.md`.

## Spike L: can Inference Recommender or CreateAIBenchmarkJob benchmark a gpubox deployment?

**Test:** `tests/spike/test_l_benchmark_jobs.py`. **Records:** `docs/spikes/m1b/benchmark.json` (run `m1bl-2fbd4a`,
passed in 29:23) and `docs/spikes/m1b/benchmark-run1.json` (run `m1bl-723d62`, passed in 13:19, the first run, which
found two harness bugs; see Deviations). Times are seconds after the run's start (`t_call`, `timeline`) unless
stated. CloudTrail facts marked **(CT)** come from read-only `LookupEvents` calls made after the runs, by event name
and time window, since the test's own lookup (`cloudtrail`) only searches the names of resources IR made, and IR
made none.

**Setup.** The pinned TEI CPU image (`sha256:0c2a795d…`) serving `BAAI/bge-small-en-v1.5` from the `weights/`
cache, as render emits it: one network-isolated Model, weights an uncompressed S3Prefix at `/opt/ml/model`, gpubox's
TEI CPU env (`tei_env`: batch 32, queue 94, `RAYON`/`MKL`/`OMP_NUM_THREADS=2`, CLS pooling). One instance type,
ml.c6i.xlarge; 2 instance slots held throughout. The roles SageMaker assumes came from a per-run CloudFormation stack
`gpubox-test-<run>` tagged `gpubox:app=test-<run>` (`iam.template` in the record): an IR role and a benchmark role,
no AWS-managed policy, endpoint configs and training jobs capped to ml.c6i.xlarge by the InstanceTypes Allow/Deny
pair of `gpubox.yaml`. A watcher thread attributed every endpoint, config, model and training job made during the run
to it only with evidence (`why`), sampled their instances and would have stopped everything past $0.80, 2 instances,
or 120 minutes; it never fired (`watch.aborted` null in both runs).

### Verdict

**No-go for Inference Recommender. CreateAIBenchmarkJob is the only candidate, and it is unproven.**
- **IR can't benchmark gpubox's TEI CPU app on ml.c6i.xlarge.** Its own input check refuses the pairing:
  `INVALID_INPUT : instances provided [ml.c6i.xlarge]are not compatible with image: …/tei-cpu@sha256:0c2a…`
  (A and B1). gpubox can't change that list. IR's role check was also fragile (A, below).
- **CreateAIBenchmarkJob accepted gpubox's template-mode workload.** Its runner is a SageMaker training job in the
  user's account, on an instance type the service picks, and the type isn't ml.c6i.xlarge. Under the spike's
  one-type cap the runner was refused, so C measured nothing.
- **What to do now:** ship `--benchmark` on gpubox's own client-side load (the `REF_IPS` method T2 already uses).
  Revisit C only with a follow-up spike that lets its runner's type through. The cap would then need a second type.

### A: an Advanced IR job on gpubox's Model

- **The role.** IR refused the role 9 times, synchronously (HTTP 400 `ValidationException`, "Provided role ARN cannot
  be assumed and an AWSSecurityTokenServiceException error occurred … statusCode: 403, errorCode: AccessDenied"):
  - run 1: `sts:AssumeRole` from `sagemaker.amazonaws.com`, with `aws:SourceAccount` (a0) and without (a1 at 139 s,
    B1 at 328 s, about 3.4 minutes after the change);
  - run 2: plus `sts:TagSession` and `sts:SetSourceIdentity`, with `aws:SourceAccount` (a0, a1) and without
    (a2, a3), then plus the calling admin role as a principal (a4).
  - Each rung was retried once a minute later (`iam.trust_changes`, `steps.A.attempts[].trust_rung`). Run 2's a5 was
    accepted at 408.7 s: about 3.6 minutes after `aws:SourceAccount` was dropped, and about 90 s after the caller
    principal was added (61 s after a4).
- **(CT) How IR assumes the role.** Every successful AssumeRole of the IR role (run 2, 20 events) was a plain
  `sts:AssumeRole` by `AWSService sagemaker.amazonaws.com`: `roleArn`, `roleSessionName` (`InferenceRecommender`,
  `inference-recommender`, `<job>-<random>`, `Optimus`) and `durationSeconds` 900 (3600 for `Optimus`), with no tags,
  no source identity and no context. The refused attempts left no AssumeRole event in this account. So the session
  actions and the caller principal were not what IR used. The likely reading: `aws:SourceAccount` blocks IR (IR's
  sessions carry it or not, unknown), and IR sees a trust change minutes late. Which of the two refused run 1's
  condition-free a1 and B1 is **unresolved**.
- **(CT) What IR did with the role** before it failed: `sagemaker:DescribeModel` and
  `logs:CreateLogGroup`/`CreateLogStream` only. It never tried to create a model, config or endpoint.
- **The job.** a5 (no `Framework`: IR accepted the job without one) went `PENDING` (416 s), `IN_PROGRESS` (447 s),
  `FAILED` (508 s, 71.4 s after creation) with the `INVALID_INPUT` image/instance refusal above. No IR resource was
  made (`ir_resources` empty; the watcher's attribution found none). So the classic-variant measurement, the
  fidelity ratio, whether isolation and the S3Prefix `ModelDataSource` survive IR's copy, IR's names and tags, and its
  own cleanup are all **unanswered**. The framework ladder never ran: the refusal wasn't about the framework.

### B: IR on gpubox's IC endpoint

- **Deploy.** The endpoint (`ManagedInstanceScaling` Min 0, Max 1) went InService in 136.5 s, and the IC
  (`render.CPU_IC`, data cache on) in 61.4 s. The first 200 took 0.7 s, and scale to zero was armed (`steps.B`).
- **B1.** A's request plus `Endpoints = [that endpoint]`. Accepted synchronously at about 985 s: no refusal for
  autoscaling, `ManagedInstanceScaling` or ICs at submission. It `FAILED` 31 s later with the same `INVALID_INPUT`
  refusal (the request names ml.c6i.xlarge in `EndpointConfigurations`).
- **IR's traffic never reached the IC.** In `steps.B.B1.ic_metrics`, the IC's `Invocations` show only the smoke
  request (1 at 20:11Z). B2 didn't run: B1 wasn't refused for autoscaling.
- **Whether IR can load-test an IC endpoint at all stays unverified.** Its image check comes first.

### C: CreateAIBenchmarkJob on the same IC

- **The workload config was accepted.** It's template mode: the Jinja body `{"inputs": {{ text|tojson }}}`, the
  JMESPath `response_field` `to_string([0][0])`, concurrency 2, 100 requests, 512 input and 1 output tokens, and the
  model's tokenizer from S3.
- **The service translated it as intended.** It wrote `.aiperf-config/<account-id>-<job>/aiperf-config.yaml` under
  the output prefix (`steps.C.outputs.objects`) with endpoint `type: template`, `url: http://localhost:8000` (a proxy
  inside the runner), `body` at the channel's mount, `isl 512`, `osl 1`, `concurrency 2`, `requests 100`. It doesn't
  list a tokenizer.
- **(CT) How the service works.** It assumes the benchmark role as `sagemaker.amazonaws.com` (sessions
  `AIBenchmarkJob-precheck-…` and `AIBenchmarkJob-start-…`, plain `sts:AssumeRole`; the role had no
  `aws:SourceAccount` condition then). Its session policy names exactly what it uses:
  - `sagemaker:CreateTrainingJob`, `DescribeTrainingJob`, `StopTrainingJob`;
  - `DescribeEndpoint`, `DescribeEndpointConfig`, `DescribeModel`, `DescribeInferenceComponent`;
  - `sagemaker:AddTags`, `s3:GetObject`/`ListBucket`/`PutObject`, `secretsmanager:DescribeSecret`;
  - `sagemaker-mlflow:*`, `CallMlflowAppApi`, `DescribeMlflowApp`, `kms:Decrypt`/`GenerateDataKey`;
  - `iam:PassRole` to SageMaker.
- **The runner is a training job in the user's account.** It runs as the role passed to the job.
  - Run 1: `FAILED` about 30 s after the call, "Failed to create SageMaker training job: AccessDeniedException". (CT) The
    cause was `iam:PassRole` on the role itself.
  - Run 2 (`CreateTrainingJob` allowed, capped to ml.c6i.xlarge; `PassRole` on itself): `FAILED` 30 s after the call
    (about 30 s) with the same reason. (CT) The service asked for `training-job/bmk-prod-gpubox-m1bl-2fbd4a-bench-7f9a`, and it
    was denied "with an explicit deny in an identity-based policy": the cap's Deny. So the runner asked for a type
    other than ml.c6i.xlarge, or for none in the `sagemaker:InstanceTypes` key. Which type is **unknown** (a denied
    request isn't recorded).
- **Results: none measured.** No training job ran (`runners` empty; training-job inventory unchanged), so
  - whether AIPerf parses TEI's embedding reply,
  - the runner's cost,
  - and its tags and cleanup

  are unverified. `CreateAIBenchmarkJob` didn't refuse a benchmark target with one IC.

### The design's questions

1. **Inputs.** IR took `ModelName` + `ContainerConfig` with no `Framework`, and with `Endpoints` naming an IC
   endpoint, without a synchronous refusal. Its async check refuses the TEI CPU image on ml.c6i.xlarge. The rest is
   unanswered (no IR resource).
2. **Containers.** gpubox's isolated S3Prefix Model passed submission. Whether IR's copy keeps isolation and
   `ModelDataSource` is unanswered: IR made no copy.
3. **Billing.** Nothing was billed by IR (no endpoint) or by C (no training job). C's runner is a training job in the
   user's account on a type the service picks, so it bills there.
4. **IAM.** IR: plain `sagemaker.amazonaws.com` `sts:AssumeRole` (CT), refused while `aws:SourceAccount` was in the
   trust and for minutes after a change. C: the session policy listed above, plus the runner's own needs as that role.
5. **Outputs.** None: no recommendation, step or client metric was produced (`recommendations`, `steps`,
   `client_metrics` empty).
6. **Limits.** The quotas: parallel AI benchmark jobs 2, parallel AI recommendation jobs 2, ml.c6i.xlarge for endpoint
   usage 8 (`quotas`). No IR-specific quota surfaced.

### What `--benchmark` would need

- **IR: drop it.** None of gpubox's engines on the CPU type passes its image check: TEI CPU was refused, and vLLM on a
  GPU type is untested. It can't name an IC (no field), and a Ray app's `route=` custom attribute has no field either.
- **C: if a follow-up spike proves it.**
  - **IAM: a `gpubox-benchmark` role.**
    - Trusted by `sagemaker.amazonaws.com` (plain `sts:AssumeRole` worked).
    - `CreateTrainingJob`, `DescribeTrainingJob`, `StopTrainingJob` and `AddTags` on
      `training-job/bmk-prod-gpubox-*`, with an InstanceTypes cap set to the runner's type (to be learned).
    - `iam:PassRole` on itself, to SageMaker.
    - The Describes above, and `InvokeEndpoint` (and `WithResponseStream`), on `gpubox-*` endpoints and ICs.
    - S3 read of the inputs and write of the output under one gpubox prefix.
    - Logs in `/aws/sagemaker/TrainingJobs`, `cloudwatch:PutMetricData`, and an ECR pull of the runner image (its
      registry is unknown; the spike allowed any repository in the region).
    - The operator adds `CreateAIWorkloadConfig`, `CreateAIBenchmarkJob`, their Describe, Stop and Delete, and
      `iam:PassRole` on the new role.
  - **Naming.** The runner is `bmk-prod-<benchmark job name>-<4 hex>`, so a `gpubox-*` job gives
    `bmk-prod-gpubox-*`. The service writes `.aiperf-config/<account-id>-<job>/` under the output prefix.
  - **Reaper and teardown.** The reaper's `_classify` ignores `ai-benchmark-job` and `ai-workload-config` ARNs today.
    It would need both kinds, and the `bmk-prod-gpubox-<run>*` training jobs (stopped, deleted, with their trial
    components and streams; whether they carry the job's tags is unknown).
  - **Consent.** The cost is the endpoint's time plus the runner's type × the job's time.
  - **Engines.** The template mode drives any single-IC JSON endpoint: TEI, and vLLM through its OpenAI chat mode.
    Ray apps that need `route=` can't be driven. `--benchmark` would label the row "measured, 1 run".
- **Harness gaps the spike found (any future benchmark test).**
  - Per-run IAM stacks (`gpubox-test-<run>`) aren't a reaper kind; the spike deletes its own and verifies its roles.
  - IR jobs can't be deleted (no API); `a5` and `b1` remain as records, at no cost.
  - IR's log streams are `<job>-<creation time>/execution` in the AWS-managed `/aws/sagemaker/InferenceRecommendationsJobs`
    group, which no reaper sweeps (see Cleanup).

### Cost

| Run | Minutes | Instance-minutes observed (upper) | $ observed (upper) |
|---|---|---|---|
| 1 (`m1bl-723d62`) | 13.1 | 7.86 (10.09) | 0.027 (0.037) |
| 2 (`m1bl-2fbd4a`) | 29.1 | 13.38 (15.54) | 0.045 (0.055) |
| **Total** | 42.2 | 21.24 (25.63) | **0.072 (0.092)** |

- Only this run's IC endpoint billed (ml.c6i.xlarge at $0.204/h, `cost`). IR made no endpoint, and C's runner never
  started.
- S3 and CloudWatch are negligible. The cap was $1.00.

### Cleanup

- **Both runs passed their own checks.** Every IR, benchmark and stack step's teardown succeeded
  (`teardown.errors` absent).
  - `sm.teardown` left nothing (`teardown.leftovers` `[]`).
  - The roles stack was deleted in 21.0 s with its roles verified gone (`roles_stack.roles_left` `[]`).
  - The benchmark job and workload config were deleted.
  - The in-test inventory diff of endpoints, endpoint configs, models, ICs, stacks, AI benchmark jobs, workload
    configs and training jobs found nothing of ours (`inventory_new_ours` `{}`), and nothing new of anyone else's
    (`inventory_new_others_count` all 0).
- **Two empty IR log streams were left, then removed.** The test missed them: IR names its streams
  `<job>-<creation time>/execution`, not `<job>/…`. After run 2 they were deleted by exact name, as admin, and
  verified gone. `ir_stream` in the test now matches IR's names.
  - The IR log group itself (`ir_log_group_existed` false: IR created it in run 2) is an AWS-managed group, now empty,
    an accepted leftover (working rules).
- **The IR job records remain.** IR has no delete API: `gpubox-m1bl-2fbd4a-a5` and `-b1` stay as records
  (`teardown.ir_jobs_kept`).
- **After run 2, `python -m tests.reaper.reap --verify`** said "no test-* resources left" (`found` and `left` empty).
- **A read-only listing (RO profile) before run 1 and after run 2** showed no new endpoint, config, model, IC, stack,
  AI benchmark job, workload config or training job. The only new items are the two IR job records above.

### Deviations from the brief and the design

- **File names follow the brief, not the design.** The test is `test_l_benchmark_jobs.py` and the record
  `docs/spikes/m1b/benchmark.json`. The roles come from a tagged per-run CloudFormation stack, as the brief asks,
  not `iam.create_role` (design step 1). Run id prefix `m1bl-`.
- **One rerun, for two harness bugs fixed after run 1.**
  1. IR refused the role. Run 2 added the trust ladder (`TRUST_RUNGS`, each rung retried once a minute later).
  2. The benchmark role couldn't create or pass the runner's training job. Run 2 added `CreateTrainingJob` (capped
     to ml.c6i.xlarge), its Describe and Stop, and `PassRole` on itself, and the watcher tracked training jobs run as
     that role.
  - Run 2 also stopped at $0.80 rather than $0.85, to keep run 1's spend inside the cap. Run 1's record is kept as
    `benchmark-run1.json`.
- **After run 2, the IR log stream matcher was fixed** (Cleanup). It doesn't change any measurement.
- **The design's ladders were extended**, all with synchronous, unbilled refusals: four framework rungs (one more,
  PYTORCH 2.6) and three trust rungs. Only the trust ladder was used.
- **Not done:** CloudTrail lookups by resource name (the test's `cloudtrail`) found nothing, since IR and C made no
  resource. The facts marked (CT) come from the read-only lookups described at the top.
- **No change to the spike stack or harness modules** (`sm.py`, `conftest.py`, the reaper). The spike-marker pin is
  unchanged: the spike's own endpoint config allows one instance, and `aws_instances(2)` reserves IR's or the
  runner's.

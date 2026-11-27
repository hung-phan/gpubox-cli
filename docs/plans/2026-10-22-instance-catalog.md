# Instance catalog: any SageMaker type when published

**Goal.** Open gpubox's SageMaker instance catalog. Today it has 3 hosting rows and 2 training rows. After this plan it holds every type gpubox can run. One branch, `instance-catalog`, cut from main after `audit-fixes` merges. That branch's Task 3 (finding 10) already deletes `cli.TRAIN_DEFAULT_TYPE`, so this plan doesn't.

**Spec.**
- The research report: `docs/research/2026-10-22-instance-types.md`. Section and item numbers below are the report's. Read the section a task names before you start it.
- The human's decisions: `docs/product-decisions.md`, "Any instance type when published (human, 2026-10-22)".
- The interfaces doc `docs/specs/2026-10-11-gpubox-interfaces.md` (5.8, the error codes) and the design spec's AMI rule (`docs/specs/2026-10-11-gpubox-design.md:114`).

**The decisions, as this plan applies them.**
- **A (Task 10).** The stack's AllowedInstanceTypes and TrainInstanceTypes default to `ml.*`. IAM matches them with StringLike. Each apply's session policy pins the one approved type. The test stack keeps its explicit narrow list.
- **B (Tasks 5 and 8).** Plan picks the cheapest type that fits from every allowed type. `named_only` goes. GPUs below compute capability (CC) 8.0 (g4dn) are used only when named.
- **C (Tasks 11 and 12).** Small LLMs may serve on Graviton CPU through AWS's arm64 vLLM SageMaker CPU image. Neuron and Habana stay out, with a clear refusal.
- **D, E, F (Task 6, and Left out).** No new real-AWS runs. New families are supported in code and labelled untested. Ray CUDA keeps its proven gpu-3-1 AMI where AWS allows it. It takes gpu-4-1 only on p6, g7 and g7e, labelled untested (a worker's ruling).

**Facts (from the report unless marked).**
- botocore 1.43.111 lists 277 hosting types in 50 families: 113 x86 CPU, 94 Graviton, 57 NVIDIA GPU, 13 Neuron and Habana. It lists 225 training types. botocore doesn't check type names, so gpubox must (3.1).
- us-east-1 has 229 Host rates and us-west-2 has 227. 55 of botocore's hosting types have no us-east-1 rate (3.6).
- CC per GPU (3.2):
  - T4 7.5 (g4dn)
  - A10G 8.6 (g5)
  - L4 8.9 (g6)
  - L40S 8.9 (g6e)
  - A100 8.0 (p4d, p4de)
  - H100 and H200 9.0 (p5, p5e, p5en)
  - B200 10.0 (p6-b200)
  - B300 10.3 (p6-b300)
  - RTX PRO 4500 and 6000 12.0 (g7, g7e)
  - V100 7.0 (p3)
- Fit uses EC2's usable GPU memory: 22 / 22 / 44 GiB for g5 / g6 / g6e, not the vendor's 24 / 24 / 48 GB (3.2).
- AMIs per family (3.4):
  - gpu-3-1 (driver 550, CUDA 12.4): p4d, p4de, p5, p5e, p5en, g4dn, g5, g6, g6e.
  - gpu-4-1 (driver 580, CUDA 13.0): every family above, plus ml.p6.*, g7 and g7e.
  - p2 and p3 are in no row. Whether "ml.p6.*" covers the dash names p6-b200 and p6-b300 is unverified.
- Engine rules (section 4, hardware facts, not model rules):
  - Every pinned GPU image needs an amd64 host.
  - vLLM needs CC 7.5 or more.
  - TEI CUDA runs on CC 7.5, 8.0, 8.6, 8.9, 9.0, 10.0 or 12.0. That is a set: it can't run on 10.3 (B300).
  - Ray CUDA runs only where its AMI is allowed.
  - vLLM only: a bf16 checkpoint needs CC 8.0 or more. Below that, an explicit `dtype=bfloat16` is a hard error in vLLM, and under dtype auto vLLM quietly serves fp16. No bf16 rule for TEI, which never serves bf16. FP8 is not refused on g4dn (weight-only Marlin).
- IAM and CloudFormation (6.3):
  - CloudFormation caps one parameter value at 4,096 bytes. The 277 hosting names joined are 4,185 bytes, and the 225 training names 3,547.
  - The operator's inline policy is 10,166 characters today. IAM's limit is 10,240, so it is 74 under (`tests/unit/test_template.py:446-463`). With patterns it measured about 9,002 (lens).
  - IAM's StringLike knows only `*` and `?`.
  - A session policy may be 2,048 characters (`session_policy.py:18`). With the pin it measured 1,713 (us-east-1) and 1,783 (ap-southeast-2) for deploy, and 1,651 for training (lens).
- Test-account endpoint quotas (`docs/working-rules.md`): g6.xlarge 1, g6.4xlarge 50, g6e.xlarge 10, g5.xlarge 4, p4d.24xlarge 61, c6i.xlarge 8.
- **The arm64 vLLM image** (read 2026-10-22 from aws/deep-learning-containers: `docs/vllm/changelog/index.md`, `.github/config/image/vllm/sagemaker-arm64-amzn2023.yml`, `docs/vllm/deployment/sagemaker.md` and `ec2.md`):
  - Repository `vllm-arm64`, tag `server-sagemaker-cpu-v1.0` (floating: `server-sagemaker-cpu`), released 2026-10-01.
  - vLLM `0.30.0+amzn2023.ec4a3a53`. That is the same upstream commit as the old v2.6 GPU pin, so its capability data differs from today's `vllm.json` (vLLM 0.31.1).
  - It builds bf16 kernels for Graviton 3, 4 and 5 ("FEAT_BF16 is present on Graviton 3/4/5").
  - AWS's examples use ml.c7g.4xlarge and ml.c8g.4xlarge, and they omit `InferenceAmiVersion`.
  - `VLLM_CPU_KVCACHE_SPACE` defaults to 40% of host RAM (at least 2 GiB). GPU memory flags have no effect on CPU. GGUF is not supported.
  - The EC2 doc names a public mirror, `public.ecr.aws/deep-learning-containers/vllm-arm64` (tag `server-cpu`). Whether it also carries the SageMaker tag is checked in Task 11.
  - There is no arm64 Ray or TEI image.

**Constraints.**
- Real tests only: no `unittest.mock`, moto, Stubber or monkeypatched AWS. Pure functions get unit tests over fixture rows. A plain function may stand in for a quota reader. Real catalog data comes only from the maintainer scripts' read-only reads.
- AWS is read-only while implementing. That covers pricing:GetProducts, ec2:DescribeInstanceTypes, servicequotas List/Get reads and ecr:DescribeImages, through the identity-pinned read-only session, as `scripts/bump_engines.py` does. On an AWS error, print only the error code. No create, tag or delete until Task 13.
- arm64 images can't run on the x86 dev host. Tests of the Graviton path are unit or offline only, and the Graviton entry is labelled untested.
- No model-specific code. CC, CPU arch and the size of the weights are hardware or sizing facts. `tests/unit/test_no_model_specific_code.py` stays green, and new vendored data goes on its VENDORED list.
- One instance type per consent. A better type the stack or quota blocks is shown as "recommended, not enabled". Consent and the IAM caps stay a security boundary.
- The test stack keeps an explicit narrow list, and tests keep the test account's types and caps.
- No account IDs, ARNs, profiles or digests made up in git. The DLC registry account is the one the lock already uses.
- `make lint` and `make test` pass at each task's end. Every file stays at 95% line and function coverage or more.
- Docs and skill text change in the same task as the code they describe. The main session updates `docs/progress.md` and `docs/product-decisions.md` (D4, D5).
- Make the smallest complete change. Reuse the helpers each task names. Only the main session commits.

---

## Task 1: missing data never crashes (report T1; items 4, 17, 18, 19)

Files: `src/gpubox/targets/sagemaker/allowlist.py` (`load`, `price`), `target.py` (prepare, candidate filter), `train.py:330, :473`, `apply.py:1985`, `src/gpubox/bench.py:167`, `idle.py:115`, `scripts/sagemaker_rates.py:34-35`, their tests, the interfaces doc's error list.
- Add `allowlist.offered(t, region, *, training=False) -> bool`: the type has a rate in that region.
- Plan refuses a named type with no rate in its region with the new code `instance-not-offered`: "<type> is not offered in <region>". The candidate filter drops such types without a word. After that check, every later `price()` call is safe.
- `train.py:330` makes the same refusal. `:473` checks the region as well as the type.
- `load()` reads `endpoint_quota_code` with `.get(..., "")`.
- Lookups of a deployed type (`apply.py:1985`, `bench.py:167`, `idle.py:115`) use `.get()` and treat a missing type as unknown, as `idle_tail_for` (`target.py:65-70`) does.
- `sagemaker_rates.rate_of`: with 0 prices, leave the type out of that region. Still raise on 2 or more.
- **Tests.** `offered("ml.c5.xlarge", "us-east-1")` is False for hosting, since it is a training-only row, and True for training. Plan on a hosting type with no rate is refused `instance-not-offered`. A made-up deployed type gives "unknown" in idle, bench and apply, with no KeyError. `rate_of` drops a 0-price product and raises on 2.
- **Acceptance.** No KeyError path is left from a missing rate or quota code. Today's 3 types behave as before.

## Task 2: short fix texts (report T2; item 12)

Files: `cli.py:568`, `config.py:754, :756`, `target.py:125-133, :1309`, `select.py:483, :697, :898`, `images.py:87`, their tests, the T2 expectations that quote these texts (for example `FITS_GPU_FIX` in `tests/integration/aws/test_t2_preflight_paths.py`).
- Add one pure helper, `allowlist.shortlist(types, n=3)`. It returns the first `n` types in table order. Every fix text that lists types uses it.
- For an unknown name, suggest close matches with `difflib.get_close_matches` (stdlib).
- `images.py:87` stops hard-coding `ml.g6.xlarge`. It says to remove `instance_type` (plan then picks a GPU type that fits) or to name a GPU type.
- `allowed_by_stack`'s `others` (`target.py:285`) can stay: the stack's own list bounds it.
- **Tests.** `shortlist` of 200 made-up names gives 3. `ml.g6.xlarg` suggests `ml.g6.xlarge`. Each listed fix text names at most 3 types.
- **Acceptance.** Today's texts change only where they listed every type or hard-coded one.

## Task 3: quota defaults (report T3; item 11)

Files: `preflight.py:25-33, :207`, `bootstrap.py:161`, `skills/gpubox-deploy/references/setup.md:26`, `tests/integration/aws/test_t2_preflight_paths.py` (the quota-read test).
- `quota_value`: on NoSuchResourceException, read GetAWSDefaultServiceQuota (already granted, `gpubox.yaml:273`), as `account_quota_value` (`preflight.py:155`) does. If both miss, it reads 0. AccessDenied on the applied read still raises. Delete the "shortcut" comment.
- Soften the texts: "most endpoint types default to 0 in a new account" (`preflight.py:207`, `bootstrap.py:161`, setup.md:26).
- **Tests.** The T2 `test_quota_and_describe_reads_take_aws_answers_as_designed` keeps its assertions: a made-up code reads 0 after both reads miss, and AccessDenied raises. It is $0 and runs in Task 13.
- **Acceptance.** Lint and unit tests pass. Text changes only.

## Task 4: freeze the CPU-or-GPU limit (report T4; item 9; section 5 step 4)

Files: `detect/rules.py:159-170` (`accelerator`, `cpu_fits`), `select.py` (`_tei_accelerator`, `cpu_ok`), their tests, the spec line that states the rule.
- Add a named constant: `CPU_AUTO_BYTES`, today's ml.c6i.xlarge limit (8 GiB x `CPU_USABLE`, the 6.44 GB the T2 quotes).
- `accelerator` picks CPU only when the copy's bytes (`allowlist.run_bytes`) fit `CPU_AUTO_BYTES`. A user who names a bigger CPU type still gets it.
- **Tests.** Today's fixtures choose the same accelerator. A model just above the limit goes to the GPU, whatever CPU rows the catalog holds.
- **Acceptance.** No change for today's 3 types. Adding r-family rows in Task 8 can't move a model off the GPU.

## Task 5: fit before quota, lazy quotas, stack split (report T5; items 2, 3; section 5 steps 2-9)

Files: `target.py:1382-1428` (candidates, quota reads, `check_fit`), `:275-294` (`allowed_by_stack`), `:1553-1620` (`row_quotas`, `recommended_rows`), `preflight.py:222-232` (`choose`), `recommend.py:84-134`, their tests, the interfaces doc's plan section.
- The candidate walk, in this order, as one pure function of (candidates, stack list, a quota reader):
  1. The accelerator's types (`of_accelerator`), minus types not offered in the region (Task 1).
  2. Minus types where `engine_problem` (`target.py:1612`, `select_engine` with `instance_type=t`) finds a problem. Task 6 adds the hardware rules to it.
  3. Minus GPUs below CC 8.0 unless named (decision B).
  4. Minus types the weights don't fit: `fit_on` (`target.py:118-120`), or `vllm_gpus` (`:693`) for vLLM.
  5. Rank with today's key (`recommend.py:121-123`): feasible, then the goal's accelerator, then $/h. Ties go to a type gpubox has measured.
  6. Split by the stack: `allowed_by_stack` returns allowed and blocked. A blocked type ranked above the pick becomes the one "recommended, not enabled" row, with `admin_step`. If all are blocked, refuse and name the 3 best.
  7. Read quotas lazily (GetServiceQuota, already granted), in rank order. Stop at the pick plus up to 2 alternatives (about 6 reads at most).
  8. `choose`: an explicit type or the deployed type first, as today.
- The plan records the pick's next 2 alternatives for Task 7. They sit outside the request hash, as the recommendation does (`docs/product-decisions.md:128`).
- The recommender ranks only the walk's survivors (the 4-row cap at `recommend.py:134` stays).
- Keep `named_only` here. Task 8 deletes it.
- **Tests (fixture rows, a plain quota function).**
  - A too-big model skips the small type that has quota and lands on the cheapest type that fits.
  - Quota reads stop after the pick plus 2.
  - A blocked better type is one "recommended, not enabled" row.
  - The deployed type wins.
  - A g4dn-like row (CC 7.5) is skipped unless named.
  - The same inputs give the same reads, so plan and approve render alike.
- **Acceptance.** The existing plan and recommend tests pass unchanged for today's 3 types.

## Task 6: engine rules by hardware (report T6; items 5, 7, 8; section 4)

Files: `src/gpubox/engines.lock.json`, `images.py` (`for_instance`, a new pure `hardware_problem`, `ami_for`), `render.py:504`, `select.py:265-268` (`_gpu_cc`), `sizing.py` or `select.py` (the bf16 rule), `engine_env.py`, `own_image.py:329-345` (`cuda_ami`), `scripts/bump_engines.py`, their tests, the design spec's AMI rule (`:114`), interfaces 5.8.
- **CC sets in the lock.** Each GPU entry gets `"cc"`: the CCs it runs.
  - vllm and huggingface-vllm: 7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 10.3, 12.0. That is AWS's build list without 7.0. 8.6 runs the sm_80 code.
  - tei-cuda: 7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 12.0.
  - ray-cuda: no `cc` field. Its AMI rule covers it.
  - `bump_engines.py propose` keeps `cc` (`lock_edit` touches only changed fields). On a version move, `--write` prints a reminder to re-read the arch list.
- **AMI by family.** One table in `images.py`, AWS's (Facts), with the doc URL in one comment. `ami_for(engine, instance_type)`:
  1. Use the pinned AMI when the family is in its row.
  2. Else, for a CUDA 12 image (ray-cuda), use gpu-4-1 when the family is in gpu-4-1's row: p6-b200, p6-b300, g7, g7e. Label it untested.
  3. Else refuse: "no SageMaker AMI for <family> runs <engine>".
  - `render.py:504` takes the AMI from `ami_for`, not from the lock alone. g6 and p4d keep gpu-3-1 for Ray CUDA.
  - `own_image.cuda_ami` skips gpu-3-1 on families outside its row, with the same table.
- **`hardware_problem(engine, row)`** (pure). It returns the first problem, or None:
  - the host isn't amd64 for a GPU image, or for Ray CPU, TEI CPU or an own image
  - the row's CC is not in the entry's `cc`
  - `ami_for` refuses.
  - `for_instance` and `engine_problem` call it.
- **bf16, vLLM only.** A bf16 checkpoint, CC below 8.0, and no `[engine_args] dtype` is a refusal with the new code `gpu-no-bf16`.
  - The fix says: set `dtype = "float16"` (a quality change), or `"float32"` if vLLM refuses float16 for this model. The other way is to pick a GPU with CC 8.0 or more.
  - Keep the wording generic. Never set `bfloat16` below CC 8.0.
  - Sizing uses the served dtype: 4 bytes per weight for float32 (`sizing.py:28`, `gpu_weights`).
- **TEI on CC 7.5.** Render `USE_FLASH_ATTENTION=false` (4(b)).
- **`_gpu_cc`** reads the highest CC among the candidate GPU types, not the first. Select then refuses only when no type can run the scheme, and the walk drops the types that can't.
- **Tests (fixture rows for g4dn, g5, p5, p6-b300, g7e).**
  - Ray CUDA on p6-b300 and g7e gets gpu-4-1, labelled untested. On g6 it gets gpu-3-1.
  - TEI CUDA is refused on p6-b300.
  - vLLM is never offered below CC 7.5. An own CUDA 12 image on g7e gets gpu-4-1.
  - vLLM on g4dn: bf16 without dtype is refused. With `dtype = "float32"` it sizes at 4 bytes. FP8 is not refused. TEI on g4dn is not refused for bf16, and it renders flash attention off.
  - A unit test holds the AMI table's values to botocore's `ProductionVariantInferenceAmiVersion` enum.
- **Acceptance.** Every render for today's 3 types is byte-for-byte the same.

## Task 7: the apply-time refusal map (report T10; section 5 step 10)

Files: `apply.py` (the CreateEndpointConfig error handling, and where a copy fails to start), its tests.
- Map two errors to a refusal that names the plan's next alternative (Task 5):
  - the ValidationException "The instance type <t> is not supported for an inference component supported endpoint"
  - InsufficientCapacity.
- gpubox deletes nothing at that point (`docs/verification.md:342`).
- **Test.** A pure mapper turns the c7i text from `docs/progress.md:114` into a refusal whose fix names the alternative. It leaves other errors as they are.
- **Acceptance.** Lint and unit tests pass.

## Task 8: the generated catalog, and decision B (report T7; items 1, 6, 13, 20; sections 3.3, 5 step 1, 6.1, 6.2, 7.1, 7.2)

Files: `scripts/sagemaker_rates.py` (grown into the catalog script: `write` and `check`), `src/gpubox/targets/sagemaker/instances.json`, `allowlist.py` (docstring, `cores`, `named_only` and `defaults`), `target.py:138-151` (`named_only_warning` goes, `admin_step` stays), a test-only constant, `tests/spike/conftest.py:76`, `tests/integration/aws/t2.py:97-108`, the unit-test pins (below), `skills/gpubox-deploy/references/deploy-details.md:48-58`, interfaces 5.8 (`:343`, `:353`, `:642`), `README.md`, `docs/verification.md`.
- **Inputs.** All reads are read-only, run by the maintainer, never by a test:
  - The Price List, in bulk: one GetProducts query per region and kind (`TERM_MATCH` on `regionCode`, `CONTAINS` on `usagetype` "Host:ml." or "Train:ml."), for `REGIONS` only (`aws.py:51`). Pick rows by usagetype, not `instanceType` (3.3).
  - EC2 DescribeInstanceTypes on the name without `ml.`, in both regions: arch, `DefaultCores`, GPU name, count and memory, `NeuronInfo`.
  - A hand table of the ~12 GPU models, with CC and `bandwidth_gbs`. The models: T4, A10G, L4, L40S, A100 40/80, H100, H200, B200, B300, RTX PRO 4500, RTX PRO 6000. Each row cites its vendor datasheet. A GPU with no row fails the script.
  - ListAWSDefaultServiceQuotas: codes by name ("<type> for endpoint usage", "... for training job usage", "... for spot training job usage"), and each default that isn't 0. The script fails if the codes differ between regions.
  - SkyPilot's fixes: the p5e/p5en GPU name and the p5.4xlarge GPU count (`oss-study/skypilot sky/catalog/data_fetchers/fetch_aws.py:88-97, :350-370`).
- **Left out, each with its reason in an `excluded` map** (family, or type for the size floor):
  - Neuron and Habana (inf1, inf2, trn1, trn1n, trn2, dl1): "gpubox has no Neuron or Habana engine". Plan uses this reason in its refusal.
  - p6e-gb200: "arm64 Grace host: gpubox has no arm64 GPU image".
  - Graviton 2 (c6g, c6gd, c6gn, m6g, m6gd, r6g, r6gd): "AWS's arm64 vLLM image builds its bf16 kernels for Graviton 3 and later" (worker's ruling, untested).
  - p2 and p3: "no SageMaker GPU AMI, and CUDA 13 dropped Volta".
  - c7i: "SageMaker refuses it for inference components" (`docs/progress.md:114`).
  - CPU types below 4 vCPU or 8 GiB: "below the measured CPU copy shape" (`render.py:51`, an opinion).
  - t2: "burstable" (an opinion).
- **Rows.**
  - Each row has: type, arch, vcpu, `cores`, memory_gib, and gpu {count, model, memory_gb, bandwidth_gbs, compute_capability}.
  - memory_gb is EC2's usable figure in GB, so g6 drops from today's 24 to EC2's 22 GiB.
  - It also has endpoint_quota_code, `default_quota` where it isn't 0, and `tested`: the engine keys gpubox has run on that family. That comes from a hand table: c6i ray-cpu and tei-cpu, g6 vllm, tei-cuda and ray-cuda, p4d vllm and tei-cuda, g5 ray-cuda. `tested` replaces `used_by`.
  - Graviton 3 and later rows (c7g, c8g, m8g, r7gd, r8g, where a region prices them) stay in. Until Tasks 11-12 land, Task 6's rule refuses them for every engine.
  - Sort rows by the us-east-1 rate, then the us-west-2 rate, so `of_accelerator` order is price order.
  - Keep today's rate shape (a per-rate `as_of`), so `price` doesn't change.
  - Training rows: every training type with a Train rate, through the same filter, with training and spot quota codes. `DEFAULT_TRAINING` stays.
- **Decision B.** Delete `named_only` (instances.json, `allowlist.named_only`), `named_only_warning`, and init's `instance-named-only` warning (interfaces `:642`). `defaults()` is every row.
- **The test-only constant** (in `tests/testenv.py`): `TEST_TYPES = ml.c6i.xlarge, ml.g6.xlarge, ml.p4d.24xlarge`, and `TEST_TRAIN_TYPES = ml.c5.xlarge, ml.g6.xlarge`.
  - `wanted_parameters` (`tests/spike/conftest.py:76`) sets AllowedInstanceTypes from it.
  - `llm_instance` (`t2.py:97-108`) accepts only its GPU types.
- **Unit-test pins** move to a sample row or a made-up name (item 20): `test_config.py:104`, `test_multi_gpu.py:47-58`, `test_template.py:602-613`, `test_config_train.py:74`, `test_images.py:72-74`, `test_sagemaker_rates.py:61-66`. `test_sagemaker_preflight.py:180-191`'s off-list example becomes `ml.inf2.xlarge` (excluded).
- **Skill text** (deploy-details.md:48-58), as a plain procedure:
  1. Let plan pick, or name any `ml.*` type.
  2. Relay plan's fit, rate, quota and "not run by gpubox" lines.
  3. Approve one type at a time.
  4. On `instance-not-allowed`, an admin widens the stack's list.
  5. On a quota refusal, relay the code and URL. Don't file it yourself.
- **Tests (7.1, offline, on the committed file).**
  - Every type is in botocore's `ProductionVariantInstanceType` (training: `TrainingInstanceType`).
  - No excluded family appears. Every arm64 row is a Graviton 3+ CPU row.
  - Every GPU row has all five GPU fields. Every row has vcpu, cores and memory_gib.
  - Quota codes are unique and match `L-[0-9A-F]{8}`. Rates are positive, and a type may lack a rate in a region. The rows stay sorted.
  - The golden test: today's GPU fixtures still pick ml.g6.xlarge. The CPU fixtures still pick ml.c6i.xlarge. If the generated rates show a cheaper x86 type that fits, stop and report it to the main session. Such a type would move every CPU default onto a family whose inference-component support is untested.
  - The test stack's parameters still name only `TEST_TYPES`.
- **Acceptance.** `sagemaker_rates.py check` reports no drift. Lint and unit tests pass. The progress note says whether any fit changed with g6's 22 GiB.

## Task 9: D4 and the untested labels (report T8; items 14, 16; section 5 step 10)

Files: `target.py:154-172` (`RECOMMENDED_OFF_LIST` goes), `:532-552` (`cores_warning`), `:61-70` (`idle_tail_for`), `:178-195` (cold start, update downtime, surge), `recommend.py:117`, plan and consent text, their tests, interfaces (`vllm-cpu-cores` at `:632`).
- `cores_warning` reads the row's `cores` (EC2 `DefaultCores`), not `vcpu // 2` (`:535`). g7 and Graviton have 1 thread per core.
- The suggestion is the cheapest catalog type with the same GPU model and at least `CORES_FOR_VLLM` (`:154`) cores: ml.g6.2xlarge at $1.222/h with its real quota code. It shows as enabled when the stack and quota allow it (one more lazy quota read), else as "recommended, not enabled" with the admin step. ml.g6.xlarge stays the cost pick (D4's default, and `V_DECODE` is unmeasured).
- Measured numbers on any other type say "estimate, carried over from <type>", as `recommend.py:117` does.
- A (family, engine key) pair not in the row's `tested` gets "gpubox has not run <engine> on <family>; inference components are untested there", at plan and consent.
- **Tests.** `RECOMMENDED_OFF_LIST` is gone. The warning names ml.g6.2xlarge with $1.222/h and its code. The idle tail on g5 says "estimate, carried over from ml.g6.xlarge". A g5 vLLM plan carries the not-run line, and a g6 one doesn't.
- **Acceptance.** Lint and unit tests pass.

## Task 10: the stack's caps and the session pin (report T9; decision A; section 6.3)

Files: `bootstrap/gpubox.yaml:9, :12, :204, :213, :364` and its version, `target.py:275-294`, `train.py:162-163`, `session_policy.py:79-117`, `bootstrap.py:129` and `--instance-type`, `cli.py:2606-2624`, `tests/unit/test_template.py` (its evaluator, `:446-463`, `:602-604`), `tests/unit/test_session_policy.py`, `tests/spike/conftest.py:76`, setup.md, README (security), the interfaces bootstrap section, `docs/verification.md`.
- **Template.**
  - AllowedInstanceTypes and TrainInstanceTypes default to `ml.*`.
  - `:204` becomes `ForAllValues:StringLike`, and `:213` `ForAnyValue:StringNotLike`. `:364` (training) becomes `ForAllValues:StringLike`.
  - Keep the `Null` guards (`:205, :218, :363`).
  - An admin can still narrow either cap with patterns (`ml.g6.*`).
- **gpubox's own matching.** `allowed_by_stack` and `check_caps` match with `fnmatch.fnmatchcase`, after escaping `[` (IAM knows only `*` and `?`).
- **The session pin.** Each apply's session policy adds a Deny on `sagemaker:CreateEndpointConfig` and `sagemaker:CreateTrainingJob`, with `ForAnyValue:StringNotEquals` on `sagemaker:InstanceTypes` set to the approved type. "One type per approval" then holds in IAM on a wide stack.
- **bootstrap print** prints quota commands only for `--instance-type` (repeatable), with today's two as the example. It no longer prints one per catalog type.
- **The test stack.** `wanted_parameters` also sets TrainInstanceTypes from `TEST_TRAIN_TYPES`, since the template default is now `ml.*`.
- **Docs.** Read and invoke sessions carry no session policy (`aws.py:491-504`). On a wide stack, per-type quotas are the cost ceiling for them. Say so in setup.md and the README.
- **Tests.**
  - The evaluator knows StringLike and StringNotLike.
  - `ml.g6.*` allows `ml.g6.12xlarge` and denies `ml.p5.48xlarge`. `ml.*` allows any ml type. A config with no type is denied. `[` in a type is literal.
  - The pin denies a second type.
  - The operator policy, rendered with `ml.*` and 11 Bedrock ARNs, stays under 10,240. The session policy stays under 2,048 for deploy and training in every region in `REGIONS`.
- **Acceptance.** Lint and unit tests pass. Task 13 runs the $0 IAM checks.

## Task 11: Graviton, the pin and its contract (decision C)

Files: `src/gpubox/engines.lock.json`, `scripts/probe_engines.py`, a new `src/gpubox/engines/vllm-cpu.json`, `src/gpubox/engines/__init__.py` (`vllm`), `images.py` (`FAMILIES`, `variant`, `for_instance`), `own_image.py`, `tests/unit/test_engines_lock.py`, `test_images.py`, `test_probe_engines.py`, `test_no_model_specific_code.py` (VENDORED), interfaces 5.8 and its engine list.
- **The lock entry** `vllm-cpu`:
  - `uri` (the DLC registry's `vllm-arm64` repository at a digest), `tag` `server-sagemaker-cpu-v1.0`, `family` vllm, `version` 0.30.0, `accelerator` cpu, `arch` arm64, `ami` null, and `public_mirror` if a public repository carries the tag.
  - The digest is read at implementation time, read-only, as `bump_engines.py` reads them: anonymous public-ECR reads where the mirror carries the tag, else ecr:DescribeImages. This plan names no digest.
  - Pin the digest the tag names. If it is an index, say so in the lock's `source`.
  - Every other entry is amd64 when `arch` is absent.
  - **Acceptance:** `bump_engines.py check` reports `vllm-cpu` unchanged and present in both regions.
- **Its contract.** `vllm.json` is per pinned image, and this image is vLLM 0.30.0, not 0.31.1. So it gets its own file, probed read-only with `probe_engines.py`:
  - `probe_vllm(lock, key)` takes the lock key. `write` and `check` cover both `vllm` (writes `vllm.json`) and `vllm-cpu` (writes `vllm-cpu.json`). `check` re-seals both.
  - The arm64 image can't run on the x86 dev host. Pull and create it with `--platform linux/arm64`. `docker create` + `docker cp` run no process.
  - `vllm_package_dir` runs `python3` in the image, so for a foreign-platform image, find the package without running it. Try the site-packages directories of the image's Python (3.12 per AWS's build config) with `docker cp`. Stop with a clear message if none has `vllm/`.
  - The probe pulls only from public ECR. If the public mirror lacks the SageMaker tag's digest, stop and report to the main session.
  - The rest of the probe is unchanged: routes, flags, architectures, middleware, env.
- **`engines.vllm(key="vllm")`** reads the file for the lock key (`lru_cache` per key). Callers that know the image (`select_engine` with a type, render, the routes consent shows) pass it. The others keep the default.
- **Image by CPU arch.**
  - `for_instance` picks the variant from the row: "gpu", "cpu" (amd64) or "cpu-arm64".
  - `FAMILIES["vllm"]` gains `"cpu-arm64": "vllm-cpu"`. Ray and TEI have no arm64 variant.
  - Ray CPU or TEI CPU on Graviton is refused `engine-unavailable`: "<engine>'s pinned image is x86 only (linux/amd64); pick an x86 CPU type". An own image on Graviton is refused the same way, because own images are linux/amd64 (`own_image.py:136-153`).
  - vLLM on an x86 CPU type stays `engine-needs-gpu`. Its fix adds "or a Graviton type for a small LLM".
  - The candidate walk (Task 5) drops Graviton for Ray and TEI. So the new rows never move a Ray or TEI pick.
- **Tests (offline).**
  - The lock entry passes `DIGEST_URI` and the lock tests.
  - `probe_engines`' pure readers work on a fixture tree with `--from DIR`. `check` flags a stale `vllm-cpu.json`.
  - `for_instance` on fixture rows gives vllm-cpu on c8g, refuses Ray and TEI there, and keeps x86 picks.
  - `engines.vllm("vllm-cpu").version == "0.30.0"`.
- **Acceptance.** `probe_engines.py check` reports no drift. Lint and unit tests pass. The entry carries the untested label: it is in no row's `tested`.

## Task 12: Graviton, selection, sizing and render (decision C; ml-review)

Files: `select.py` (the vLLM CPU refusal at `:696` and the goal branch beside it), `target.py` (the walk, `check_fit`), `allowlist.py` (`fit` for vllm-cpu) and `sizing.py` (`size_vllm`). Also `render.py` (`CPU_IC`, `gpu_ic` beside it), `engine_env.py`, `preflight.py` (the quota fix), their tests, deploy-details.md and interfaces 5.8.
- **Why the rule is narrow (ml-review).**
  - Decode is memory-bandwidth-bound: each token reads every weight once. So tokens/s is about the effective bandwidth divided by the weight bytes (wiki: ml-training/inference-optimization §1).
  - The L4 has 300 GB/s (`instances.json`). A small Graviton slice reaches tens of GB/s with CPU kernels (heuristic, unmeasured).
  - Batched decode and prefill are compute-bound, and there the L4's tensor cores lead by roughly 10x or more (heuristic).
  - So expect single-stream decode several times slower than a g6.xlarge, and batched throughput far lower. CPU fits small models, few users and a cost goal.
- **When plan uses Graviton for vLLM** (text generation only: chat and completions, while pooling, scoring, multimodal and transcription stay on the GPU):
  1. **Named.** A named Graviton type is used when the model passes `vllm-cpu.json`'s checks and the fit below. Plan warns: "served on CPU: decode is much slower than on a GPU (estimate, not measured)".
  2. **`goal = "cost"`.** Plan picks the cheapest Graviton type that fits, but only when the bytes vLLM serves are at most `CPU_LLM_MAX_BYTES` = 4 GB (about 2B parameters at bf16). This is the pattern D6 uses for TEI on CPU. The constant is a labelled opinion. At about 40 GB/s, 4 GB of weights decodes at about 10 tokens/s for one user (estimate). That is roughly the floor for chat.
  3. **No GPU quota.** No automatic switch. The pick and its image must not depend on a quota read. A silent move to a slow CPU is also the kind of change gpubox doesn't make on its own. Instead, a GPU quota refusal may hit a text-generation model under the cap. Its fix then adds "or set instance_type to <cheapest Graviton type that fits> to serve on Graviton CPU (slower; not run by gpubox)".
  - Under the other goals, vLLM stays on the GPU as today.
- **dtype.**
  - Graviton 3 and later have bf16, and Graviton 2 is excluded (Task 8).
  - A bf16 checkpoint serves as bf16. A float32 checkpoint serves as float32 (`sizing.vllm_dtype` already says so) and sizes at 4 bytes.
  - Any other checkpoint needs an explicit `[engine_args] dtype`: changing it is opt-in (`docs/product-decisions.md:131`).
  - A quantized checkpoint is refused on Graviton, with "pick a GPU type".
- **Fit and memory.**
  - The copy reserves half the vCPUs and half the memory. That is `CPU_IC`'s ratio on ml.c6i.xlarge (2 of 4 cores, 4096 of 8192 MB), which M0 placed. It is carried over and labelled untested.
  - The weights x `FIT_HEADROOM` plus 2 GiB must fit in that half.
  - Render sets `VLLM_CPU_KVCACHE_SPACE` (GiB) to what is left: at least 2, the image's own floor. Then the KV cache stays inside the reservation whether or not SageMaker caps the container at it (an open question, `docs/verification.md:343`).
  - `size_vllm` sizes the max length against that KV space (a new keyword, the KV bytes).
- **Render.**
  - No `InferenceAmiVersion`. Leave out `SM_VLLM_GPU_MEMORY_UTILIZATION` (no effect on CPU) and tensor parallel.
  - Set `OMP_NUM_THREADS` to the reserved cores. That is the oversubscription lesson from TEI (`engine_env.CPU_POOLS`). Untested.
  - Ray CPU and TEI CPU keep `CPU_IC` as today.
- **Docs.** deploy-details.md gains one plain line: "For a small chat model with no GPU quota, name a Graviton type (ml.c8g.*) or set goal = "cost"; it is slower and not run by gpubox."
- **Tests (fixture rows, offline).**
  - goal cost: a 1B bf16 model goes to the cheapest Graviton row that fits, and a 7B one stays on the GPU. goal balanced: the 1B stays on the GPU.
  - A named c8g type is used, with the CPU warning. An fp16 checkpoint there without dtype is refused. A quantized one is refused.
  - The quota refusal's fix names a Graviton type only under the cap.
  - The IC is half the row's vCPUs and memory, the KV space is the remainder, and the env has no GPU keys.
  - `test_no_model_specific_code.py` stays green.
- **Acceptance.** Lint and unit tests pass. The Graviton path is labelled untested at plan and consent.

## Task 13: the branch's end check

- `make lint`, `make test` and the coverage gate pass: every file at 95% or more.
- **The $0 IAM checks.** The caps are a security boundary, so these run against the kept test stack. The `aws_stack` fixture updates it to the branch's template, with the explicit test lists. None starts an instance:
  - `tests/integration/aws/test_t2_p6_instance_cap.py`: the operator's real CreateEndpointConfig. Off-list, mixed and typeless configs are denied. The test creates one on-list config and deletes it at once. Endpoint configs don't bill. Add one case: a stack pattern still denies a type outside it.
  - `tests/spike/ds/test_d_iam_guards.py` (spike D's deny): the simulator, then the same requests for real. Denied creates make nothing, and an allowed one is deleted in `finally`.
  - `tests/integration/aws/test_t2_train_iam.py`: IAM refuses every create, so nothing is made.
  - `tests/integration/aws/test_t2_p6_session_policy.py`: simulator calls and probes that leave nothing. Add the pin case: under an apply's session policy, a CreateEndpointConfig and a CreateTrainingJob of a second type that the test stack allows are denied. If its record check fails because the policy moved, re-run it once with `GPUBOX_SPIKE_RECORD=1` (`docs/verification.md:10`), then review and keep the record.
  - `tests/integration/aws/test_t2_m1b_iam.py` and `test_t2_p6_iam.py`: simulator only. They read the same operator policy.
  - Also $0: `test_t2_preflight_paths.py`'s quota-read test (Task 3).
  - Run: `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 2 --dist loadgroup -m aws <those files>`, then `uv run --group dev --group spike python -m tests.reaper.reap --verify`. The sweep must show nothing left.
- **The skill, by hand.** Try the new deploy-details steps with a real agent (human 2026-10-21: plain procedural skills). Run plan only, in the test account, and never approve.
- **Not run.** The template change makes `tests.t2_select` select every aws test. Whether to run the CPU T2s is the main session's call at the end, as in the audit-fixes plan. No GPU T2.

---

## Left out
- **Neuron (inf, trn) and Habana (dl1).** Excluded with a reason (Task 8). A Neuron engine needs Neuron DLCs, the neuron-2 AMI and compiled models: a large slice (decision C).
- **The paid runs and the probe (decisions D, E, F).** No Ray CUDA T2 on gpu-4-1, no inference-component probe, no GPU smokes on new families, no run of the arm64 image. The report's T12 is dropped. Every new family ships labelled "not run by gpubox".
- **The $0 InstancePools AccessDenied check** (7.3 item 3). gpubox never sends pools, so whether `sagemaker:InstanceTypes` covers them stays open. The main session may add it to Task 13's instance-cap test.
- **Also out:**
  - p6e-gb200 (no arm64 GPU image)
  - Graviton 2 (worker's ruling)
  - vLLM on x86 CPU (no pin)
  - instance pools (one type per consent)
  - a growing CPU IC for Ray and TEI (item 15)
  - new regions (6.4)
  - live price reads
  - an automatic training pick
  - a per-type speed rank for the latency and throughput goals
- **Open questions that stay open (report section 10):**
  - Which families refuse inference components besides c7i.
  - Whether "no rate" means "not sold there".
  - Whether "ml.p6.*" covers p6-b200 and p6-b300.
  - The 7,026-rate count.
  - vLLM on g4dn, and Ray bf16 on T4.
  - The g7 driver (EC2's 595 against gpu-4-1's 580).
  - Ray on gpu-4-1, and vLLM on sm120.
  - The arch lists inside the pinned images.
  - Training-host drivers.
  - Whether quota codes are the same in every region (Task 8's script fails if not).
  - Whether the IAM key covers InstancePools, InstancePreferences, InstanceGroups and the IC's own InstanceType.
  - Disks on NVMe types.
  - Whether the IC's memory reservation caps the container.
  - The cheapest x86 CPU type (Task 8 stops if it moves).
  - Inferentia device counts.
- **New open questions:**
  - Whether the arm64 vLLM image serves on an inference component at all.
  - Its real tokens/s on Graviton.
  - Whether its tag's digest is an index.
  - Whether `CPU_LLM_MAX_BYTES` (4 GB) is the right cap.
